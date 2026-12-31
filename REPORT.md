# 06 Fine-tune: setup spike report (2026-12-13)

Scratch spike, outside any project repo. It answers the three setup risks in the 06 handoff before the real build starts. This becomes the first entry in 06's architecture journal.

**Bottom line:** the plain Hugging Face stack works on the RTX 5060 Ti (Blackwell, sm_120) on native Windows. **Go with the ~4B model (Qwen3-4B-Instruct-2507)**, with one adjustment: add Liger's fused cross-entropy (via `triton-windows`), which lets the 4B train at 4096 tokens inside a 6.5 GiB budget. Unsloth wasn't needed. The Claude arm runs headless and returns schema-valid JSON in about 2 s per call. GGUF → Ollama works too: the adapter merged into the base, the merged model converted to GGUF with llama.cpp's converter, Ollama loaded it, and it answered a held-out toy invoice with exact-match JSON at 141 tokens/s.

## Outcome (2026-12-16)

> **Superseded (2026-12-22):** this table compared arms on different text and used a scorer that marked correct copies of impossible dates wrong. See "Layout-tree reader and a fair head-to-head" and "Run 5" below for the current numbers.
>
> **Current result:** with the same layout-tree text for both arms and the fixed scorer, run 5 scores 98.7% against Claude's 96.9% on the 318 (10 vs 4, p = 0.18), and run 6 (same recipe, five vendors left out) 97.4% against 98.3% on those vendors' 115 invoices (2 vs 3, p = 1.0). No detectable difference on either. Write-up: [WRITEUP.md](WRITEUP.md).

**Fine-tuned Qwen3-4B matches Claude on 03's synthetic invoices, including new layouts and new vendors.** Jon decided this is the result to present; the real-invoice test is documented as the next step, not run.

| Four skill fields (vendor, invoice number, date, total) | Untuned 4B | DocILE only (run 1) | + 03 invoices (run 3 / run 4) | Claude |
|---|---|---|---|---|
| 318 held-out invoices (new templates) | 56.0% → 77.4% with column text | 80.2% | **89.0%** (run 3) | 90.9% (p = 0.43) |
| 115 invoices, new templates *and* new vendors | — | 75.7% | **82.6%** (run 4) | 83.5% (p = 1.0) |

What got it there, in order of effect:
1. **Column-aware OCR text** at inference: the untuned model went from 13 to 81 of 120 multi-column invoices with no training.
2. **Training on invoices like the target** (03's dev split, 10–12 minutes on top of run 1): +7 to +9 points, closing the gap to Claude.
3. **DocILE training** (run 1, about 3 hours): 15% → 46% on DocILE, but only +3 points on 03 once column text is used.

What didn't help: column text during DocILE training (run 2, worse), rescoring DocILE's vendor labels (a few points at most), more epochs (epoch 2 was best).

Local model in use: about 3.6 GB of GPU memory, about 0.5–0.8 invoices per second, no per-invoice cost, data never leaves the machine.

**Limits of the claim:**
- Every test invoice comes from 03's one generator: same field formats, label wording and page styles as training. The result shows generalization to new layouts and vendors *within* that style, not to real-world invoices.
- Matching Claude needed training data like the target. In practice that means labelling a few hundred of a business's own invoices first.
- Claude is still ahead on the hardest layouts (multi-column vendor names: 100 vs 86 of 120 on the full set).

## Next steps and the decisions they drive

**1. Real-invoice test (the main open question).** 150–200 FCC political-ad invoices from 2024–2026 (public records, published after DocILE, so no overlap), DocTR OCR, labelled in our five fields. Pre-fill labels with the local model and correct by hand, so the labelling doesn't favour Claude. About 2 minutes per invoice. Score untuned, run 4 (or a run trained on a separate slice of FCC invoices) and Claude.

| Outcome on real invoices | Decision |
|---|---|
| Fine-tuned within ~3 points of Claude (no significant paired difference) | The local model is the default for invoice extraction: run privately, no per-call cost, with a human review queue for low-confidence answers. Claude only as a fallback. |
| Fine-tuned clearly beats untuned but trails Claude by 5–15 points | A cascade: local model first, Claude (where data may leave the machine) or a person for invoices it flags. Measure what share of invoices the local model can handle alone at Claude-level accuracy. |
| Fine-tuned ≈ untuned on real invoices | 03-style training doesn't transfer: the synthetic generator taught its own formats. Either train on a slice of real target invoices (does a few hundred close the gap?) or use an existing model without fine-tuning. |
| Everything local far below Claude | Use Claude where data can be shared, the untuned local model only where data must stay local, and say so plainly. |

**1b. Can varied synthetic data stand in for real training data?** (Jon's idea, 2026-12-21.) 03's generator has 16 templates, so even "held-out templates" share its house style. Build a high-variance generator: a fresh layout, font, colour scheme, field arrangement and invoicing style for every invoice, from made-up vendors (real invoice styles as structural inspiration only, never copied branding). Then compare training sources on the *same real FCC test set*: untuned, 03's generator, the varied generator, DocILE (local only), and Claude.
- Answers a question people have: how far does synthetic variety get you without real data?
- Yields an adapter trained only on synthetic data, which can be published (DocILE-trained ones can't), so it doubles as the public demo.
- The test must stay real: a varied generator tested on its own output repeats the one-generator limit with more variety.

**2. Greater variance, cheaper checks first.**
- A vendor-disjoint *and* template-disjoint 03 split with several random seeds, to put error bars on the 82.6% vs 83.5% tie.
- Remaining errors: vendor-name truncation on multi-column layouts (a text-step fix, testable without retraining) and the "DOC" prefix on invoice numbers.
- 03's real pipeline uses RapidOCR, not DocTR: rerun the held-out comparison with RapidOCR text before plugging the model into 03.

**3. Deployment check.** Export run 3/4 to GGUF (Q8_0 now, Q4_K_M after building `llama-quantize`) and confirm Ollama reproduces the scores, since that's how it would actually run. Adapters trained on DocILE stay local and unshared, so a public demo would need an adapter trained only on 03's and FCC data.

## 1. Toolchain on the GPU

**Hardware:** RTX 5060 Ti, 8 GB (8151 MiB), driver 610.88 (CUDA 13.3 user-mode driver), compute capability 12.0. Windows 11, Python 3.12.14 via uv 0.12.5.

**Pinned versions** (`pyproject.toml` + `uv.lock` in this folder):

| Package | Version | Note |
|---|---|---|
| torch | 2.14.1+cu130 | from `https://download.pytorch.org/whl/cu130`; arch list includes `sm_120` |
| bitsandbytes | 0.51.0 | NF4 forward/backward OK on sm_120 |
| transformers | 5.27.1 | pass `use_kernels=False` (see failures) |
| peft | 0.22.0 | |
| trl | 1.20.0 | `SFTTrainer` |
| accelerate | 1.16.0 | |
| datasets | 5.2.0 | (pyarrow 26.0.1) |
| triton-windows | 3.9.0.post30 | needed only for Liger; `triton` overridden to non-Windows in `[tool.uv]` |
| liger-kernel | 0.8.6 | fused linear cross-entropy |

**Commands that worked**

```powershell
uv sync --python 3.12                     # pyproject pins torch to the cu130 index
uv run python scripts/check_gpu.py        # CUDA + bf16 matmul + bnb NF4 fwd/bwd
uv run python scripts/make_toy_data.py    # 48 train / 5 test synthetic invoice examples
uv run python scripts/train_qlora.py Qwen/Qwen3-4B-Instruct-2507 runs/Qwen3-4B-Instruct-2507 40
uv run python scripts/probe_fit.py Qwen/Qwen3-4B-Instruct-2507 1024 2048 4096 --liger
```

**Tiny QLoRA loop** (TRL `SFTTrainer`, NF4 + double quant, LoRA r=16/α=32 on all linear layers, batch 4, paged AdamW 8-bit, gradient checkpointing, bf16, 40 steps, toy examples of about 170 tokens; GPU idle otherwise):

| Model | Steps/s (steady) | Time for 40 steps | Peak alloc / reserved | Loss first → last |
|---|---|---|---|---|
| Qwen3-1.7B | 2.85 | 15.2 s | 1.6 / 2.3 GB | 2.28 → 0.23 |
| Qwen3-4B-Instruct-2507 | 1.49 | 27.7 s | 3.0 / 3.2 GB | 1.63 → 0.23 |

The same 1.7B run while Ollama was serving another client on the GPU managed only **0.53 steps/s (5× slower)**. Training runs need the GPU to themselves (see risks).

**Fit probe:** batch 1, random tokens, the same LoRA, optimizer and checkpointing; the process is capped at **6.5 GiB** (`set_per_process_memory_fraction`) so an over-budget run fails with OOM instead of spilling (see failures). Seconds per optimizer step, then peak reserved VRAM:

| Model | Loss | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|
| Qwen3-1.7B | plain | 0.27 s, 3.0 GB | 0.49 s, 4.2 GB | 1.04 s, 6.5 GB | OOM |
| Qwen3-4B-Instruct-2507 | plain | 0.57 s, 4.1 GB | 1.09 s, 5.4 GB | OOM | — |
| Qwen3-4B-Instruct-2507 | Liger fused CE | — | 1.11 s, 3.4 GB | 2.11 s, 4.0 GB | 4.71 s, 5.1 GB |
| Qwen3-8B | Liger fused CE | 1.08 s, 6.5 GB (at the cap) | OOM | — | — |

Throughput is about 950–1,000 training tokens/s for the 4B, both in the probe at 1024–2048 tokens and in the SFT loop (≈680 tokens/step at 1.49 steps/s). With 5,000 examples of about 800 tokens, each epoch takes about 70 minutes; the learning curve's smaller points take minutes. The 1.7B is about 2× faster.

**Largest fit within 6.5 GiB:** the 4B at 4096 tokens with Liger, or at 1024 tokens without it. The 8B's 4-bit weights alone take 5.97 GB, which leaves no room: it trains only at 512 tokens, exactly at the cap.

## 2. GGUF → Ollama

Tested with the toy Qwen3-1.7B adapter. The same path applies to the 4B.

```powershell
# 1. merge the LoRA adapter into the bf16 base (CPU, ~1 min for 1.7B)
$env:CUDA_VISIBLE_DEVICES=""; uv run python scripts/merge_adapter.py Qwen/Qwen3-1.7B runs/qwen3-1.7b/adapter runs/qwen3-1.7b/merged
# 2. convert to GGUF with llama.cpp's converter (shallow clone of ggml-org/llama.cpp, commit 0f8f3d7, 2026-12-13)
$env:PYTHONPATH="tools/llama.cpp/gguf-py"; uv run python tools/llama.cpp/convert_hf_to_gguf.py runs/qwen3-1.7b/merged --outtype q8_0 --outfile runs/qwen3-1.7b/spike-qwen3-1.7b-toy-q8_0.gguf
# 3. import into Ollama (Modelfile: FROM ./spike-qwen3-1.7b-toy-q8_0.gguf + PARAMETER temperature 0)
ollama create spike-qwen3-1.7b-toy:q8_0 -f runs/qwen3-1.7b/Modelfile.q8
```

**Result:** Ollama picked up the chat template from the GGUF on its own. One `/api/chat` call (`think: false`, temperature 0) on a held-out toy invoice returned exact-match JSON:
- 54 output tokens at 141 tokens/s.
- 18.9 s wall time on a cold start, of which 6.3 s was loading the model.
- The output is in `logs/ollama_response.log`.

Sizes: Q8_0 1.83 GB, F16 3.45 GB (from a 3.44 GB bf16 merge).

**Not yet done: Q4_K_M.** The converter writes only f32, f16, bf16 and q8_0 (plus a few ternary types). Ollama refuses to quantize a GGUF at import time ("create-time quantization is only supported for safetensors imports"). So 06's quantization-effect milestone needs llama.cpp's `llama-quantize` binary, either the official prebuilt Windows CUDA release or a local CMake build. For now, Q8_0 vs F16 can be compared without it.

The converter also needs `sentencepiece` installed even for Qwen's BPE tokenizer. Its Qwen path tries SentencePiece first and only falls back to BPE on `FileNotFoundError`, so a missing module crashes it instead (added to the lock).

## 3. Claude arm, headless

Command (one call per example, run from an empty temporary folder so no CLAUDE.md or project settings load):

```powershell
claude -p --output-format json --model sonnet --system-prompt "<extraction prompt>" `
  --tools "" --strict-mcp-config --no-session-persistence `
  [--json-schema '<schema>']  <  ocr_text.txt
```

`--bare` is **not** usable: it accepts only API-key auth, never the subscription's OAuth.

**Output format:** a single JSON object. The fields 06 needs:
- `result`: the text reply.
- `structured_output`: the parsed object when `--json-schema` is used.
- `is_error`, `subtype`, `stop_reason`, `num_turns`.
- `duration_ms`, `duration_api_ms`, `ttft_ms`.
- `usage`: input, output, cache creation and cache read tokens.
- `modelUsage.<model>`: `costUSD`, with `costBasis: "list"`.
- `total_cost_usd`.

Sample envelopes are in `logs/claude_arm_sonnet*.jsonl`.

**Results on 5 toy prompts** (model resolved to `claude-sonnet-5-5`):

| Mode | Exact match | Wall time per call | API time | CLI list-basis cost per call |
|---|---|---|---|---|
| Plain prompt | 0/5* | 1.6–2.0 s | 0.69–0.82 s | $0.017 |
| `--json-schema` | 5/5 | 2.0–3.5 s | 1.16–1.34 s | $0.018–0.020 |

\* Every value was right; only `total` came back as a number instead of a string. A schema fixes that, so use `--json-schema` for the Claude arm. It costs a second internal turn (≈+0.5 s).

**Cost caveat:** every call reports about 4,100 input tokens written to the 1-hour cache, but the prompt itself is about 150 tokens. That is Claude Code's own overhead, and a lean API call wouldn't pay it. The CLI's `total_cost_usd` (about $17–20 per 1,000 invoices) is therefore an **upper bound**, not the API-equivalent figure. A lean API call at Sonnet 5.5 list prices (~150 input + ~60 output tokens) would cost roughly $0.90 per 1,000, or $0.45 with the Batch API. 06 should report the API-equivalent cost from a token count of the bare prompt and output, and show the CLI figure alongside. Measure the overhead once by sending an empty prompt through the same command and subtracting.

**Published API prices** (checked 2026-12-13, platform.claude.com/docs/en/about-claude/pricing), USD per million tokens:

| Model | Input | 5m cache write | 1h cache write | Cache read | Output | Batch in / out |
|---|---|---|---|---|---|---|
| Claude Opus 5.5 | 4.00 | 5.00 | 8.00 | 0.20 | 20.00 | 2.00 / 10.00 |
| Claude Sonnet 5.5 | 2.00 | 2.50 | 4.00 | 0.10 | 10.00 | 1.00 / 5.00 |
| Claude Haiku 5.5 (prompts ≤100K) | 0.10 | 0.125 | 0.20 | 0.01 | 0.50 | 0.05 / 0.25 |

**Open for Jon:** how many `claude -p` calls the plan allows for a real run (the test set × arms × repeats) before any large batch.

## What failed, and the fixes

1. **Hub kernels on by default.** transformers 5.27 sets `use_kernels=True` when the `kernels` package is installed. It then downloaded `kernels-community/liger-kernels` from the Hub and crashed: `No module named 'triton'`. Fix: pass `use_kernels=False` to `from_pretrained`. This also keeps third-party Hub code out of the run.
2. **Windows Application Control blocked a DLL once.** The first import of `pyarrow.dataset` failed: "An Application Control policy has blocked this file" (`_acero`). The same file imported fine minutes later, which fits a one-off reputation check on a newly downloaded binary. If it recurs in 06, a pinned older pyarrow (22–25 all loaded) is the workaround.
3. **Silent VRAM spill.** With no cap, a run asked for 9–20 GB on the 8 GB card. The Windows driver's CUDA sysmem fallback quietly moved the excess into system RAM: no OOM, but 60+ s per step. **Every 06 training run should cap memory** (or turn fallback off in the NVIDIA Control Panel for python.exe), or a too-large config just looks slow instead of failing.
4. **My first probe forgot `model.train()`.** HF skips gradient checkpointing in eval mode, so the early probe numbers were roughly 2× too high. Fixed; the tables above use train mode (as SFTTrainer does).
5. **Liger needs Triton, and `triton` has no Windows wheels.** `liger-kernel` depends on `triton`. The override `triton; sys_platform != 'win32'` plus the `triton-windows` package works. Liger logs two harmless warnings at import (cutedsl and ascend backends unavailable).
6. **The GGUF converter crashed without `sentencepiece`**, even for a BPE tokenizer. Fix: `uv add sentencepiece`.
7. **Ollama's safetensors import doesn't produce GGUF.** `ollama create -q q4_K_M` from a safetensors folder fails ("supported types are int4, int8, nvfp4, mxfp4, mxfp8"). Ollama 0.40 now imports safetensors through its new engine. A GGUF needs llama.cpp's `convert_hf_to_gguf.py` (see §2).

## Risks for 06

- **GPU sharing.** Another local app calls Ollama's `qwen3:4b` (3.2 GB resident, ~97% busy while generating). Training at the same time is 5× slower and short on memory. Schedule training when Ollama is idle, or stop the Ollama model first (Jon's call, since other work uses it).
- **DocILE must never be distributed.** Added 2026-12-14. Jon has DocILE access; its agreement forbids distributing the dataset in any way, and that is a central term. In 06:
  - `data/docile/` stays out of git: gitignore it from the first commit.
  - No DocILE documents, OCR text, labels or excerpts go in the repo, its README, examples, eval logs, the blog or screenshots.
  - No uploads anywhere, including Hugging Face.
  - Publish only aggregate scores.
  - **Decided by Jon, 2026-12-14:**
    - Sending DocILE documents to Claude counts as redistribution to a third party, so it's not allowed. The Claude arm never sees DocILE, and only local models process it.
    - A model or adapter trained on DocILE might count as distribution, so assume it does. The 06 repo shares the code and the process, never the trained weights, adapter or GGUF.
- **GPU over-commit can crash the machine (2026-12-14).**
  - What happened:
    - The first baseline run stalled at 324/500 documents; the system crashed about 24 minutes later.
    - On the resumed run, another local app loaded three Ollama models (`qwen3-vl:4b-instruct`, `qwen3:4b`, `nomic-embed-text`, about 7.1 GB together) while the baseline was running.
    - That left the card at 7.85 of 8 GB used, at which point Windows spills GPU memory into system RAM.
  - Why the cap didn't prevent it: the per-process cap is set from the memory that is free at start, so it cannot stop another process loading models afterwards.
  - Rule for 06: run GPU jobs only when Ollama is idle, or with Jon's OK to unload its models, and watch for other processes taking GPU memory.
  - **The guard never worked until 2026-12-16 16:40.** The chain scripts called `wsl.exe -d Ubuntu -- pkill -f "scripts/(predict_hf|...).py"`. `--` hands the command to bash, which fails on the parentheses, and `2>/dev/null` hid the error. Every "GUARD: stopping" line before then was logged but nothing was killed: at 16:28 run 4's predictions kept running alongside the other app's `qwen3:4b` (7.65 GB used) and finished at 16:35. Fixed by calling `wsl.exe -d Ubuntu -e pkill` (no shell), tested against a dummy WSL process, and a failed pkill is now logged. For 06, the guard needs a test that it actually stops a process, not just that it logs.
- **Windows can block torch's CUDA libraries (2026-12-15).**
  - A Windows application-control policy started blocking `torch\lib\c10_cuda.dll`, so torch could no longer use CUDA on Windows. The same files had loaded on 2026-12-13 and 2026-12-14.
  - Effect: no local GPU inference or training on Windows until this is resolved. The baseline stopped at 444/500 documents.
  - Fix: run the GPU work on Linux binaries, in WSL2 or a Docker container, and leave the Windows policy alone.
  - Chosen: WSL2 (Ubuntu 26.04, already installed). `uv` installed there; the environment lives on the Linux side (`UV_PROJECT_ENVIRONMENT=$HOME/venvs/fine-tune-spike`) and is built from the same `uv.lock`; `triton-windows` is now Windows-only. Qwen3-4B copied into the Ubuntu Hugging Face cache. Verified: torch 2.14.1+cu130 sees the GPU, 22 tests pass, the baseline's last 56 documents ran there. 06 should plan on Linux (WSL2) for GPU work from the start.
- **Budget assumption.** The 6.5 GiB cap assumes about 1.3 GB for the desktop with Ollama unloaded. The desktop alone measured 273 MiB, so there is some headroom.

## Data and evaluation plan for 06 (decided 2026-12-14)

Jon chose option A over two alternatives: scoring each arm on a different set, whose numbers couldn't be compared, and dropping DocILE.
- **Training:** The local model trains on DocILE's annotated train/val set, processed only by local scripts and models.
- **Head-to-head test:** Both arms (fine-tuned local model and Claude) are scored on a separate shared test set that Claude is allowed to process. The main candidate is 03's frozen split (`invoice-processing`, ADR 0007): the test slice plus the held-out templates, 456 pages across clarity × scan. It is synthetic, so a small set of real public invoices would serve as a realism check, for example FCC political-ad invoices from 2024–2026, which postdate DocILE. **OCR, decided 2026-12-14: DocTR everywhere for now.**
- DocILE: use its precomputed DocTR OCR.
- 03's images: run DocTR locally on the GPU.
- One serializer turns word boxes into prompt text for every set.

Rejected for now:
- RapidOCR everywhere. It matches 03's pipeline but means re-running OCR on about 8.7k DocILE pages, roughly 6–7 hours on the CPU.
- Training on both engines' text. Revisit if 06's model is to plug into 03. This also tests whether the local model generalizes beyond DocILE.
- **Local-only score:** The local model is also scored on DocILE's validation split (500 documents). Claude never sees it. DocILE's own `test` set can't be used for this: its labels are withheld and scored only on the competition site.
- **Where DocILE's documents come from** (DocILE paper, arXiv 2302.05658): the annotated set is drawn from two public sources:
  - FCC Public Inspection Files, political-ad invoices and orders from TV and radio stations: 54%.
  - The UCSF Industry Documents Library: 46%.

  All of it is in English, 1–3 pages per document. The split is 5,180 train / 500 validation / 1,000 test.

  RealKIE's FCC invoices come from the same FCC source, so any shared test set drawn from these sources must be checked locally for duplicates of DocILE documents.
- **Reporting:** Publish only aggregate metrics for DocILE. The shared test set can be shown in more detail if its license allows.

### DocILE profile (2026-12-14, aggregates only)

Produced by `scripts/docile_profile.py`, which prints only counts and rates, never document content. Output: `logs/docile_profile.log`.

**Setup.** `docile-benchmark[ocr]` 0.3.4 brought in python-doctr 1.2.0. torchvision first resolved to a CPU-only PyPI build, so it is pinned to the cu130 index at 0.29.1+cu130, the build that matches torch 2.14.1; DocTR on the GPU needs that.

**Sizes.**

| Split | Documents | Pages | Layout clusters | Labels |
|---|---|---|---|---|
| train | 5,180 | 6,759 | 1,003 | Yes |
| val | 500 | 635 | 204 | Yes |
| test | 1,000 | — | — | Withheld (the loader fails with KeyError) |

The documents are 100% English: 53% FCC political-ad files and 47% UCSF. By type: 68% tax invoices, 26% orders.

**Mapping to our schema (train).**

| Our field | DocILE field | Present in | Repeated instances that agree |
|---|---|---|---|
| vendor | `vendor_name` | 87% | 58% (variants or split lines) |
| invoice_number | `document_id` | 84% | 97% |
| date | `date_issue` | 89% | 95% |
| total | `amount_total_gross` (`amount_due` is separate: 93%) | 94% | 86% |
| currency | document metadata (`usd` 79%, `other` = not stated 20%) | 80% | — |

Labelling rules this suggests:
- Missing fields become `null`. Each target field is absent in 6–16% of documents.
- Values are extracted as printed. Code normalises them (ISO dates, cents) before scoring.
- Where a field appears more than once, the scorer accepts any annotated instance.

**Length.** Measured as OCR text only, joined with spaces, using the Qwen3 tokenizer. A layout-aware serializer will add some tokens.

| Percentile | Tokens |
|---|---|
| p50 | 550 |
| p90 | 1,707 |
| p99 | 3,892 |
| max | 7,661 |

77.6% of documents fit in 1,024 tokens, 93.0% in 2,048 and 99.3% in 4,096. So the plain stack's 1,024 limit would drop about a fifth of the data: **use Liger with max_length 4,096**.

### DocILE training and validation sets (2026-12-14)

**Code** (tested with 19 tests in `tests/test_invoice_extract.py`, which use invented values only):
- `scripts/invoice_extract.py`: shared pieces.
  - The serializer: word boxes become lines, ordered top to bottom then left to right, with page markers.
  - The system prompt.
  - Normalisers: amounts to integer cents (US and EU separators, parentheses as negative) and dates to ISO.
  - JSON parsing and scoring.
- `scripts/docile_build.py`: writes `data/docile/derived/train.jsonl`, `val.jsonl` and `val_gold.jsonl`. These are covered by the same no-distribution rule.
- `scripts/score.py`: gold + predictions → aggregate metrics.

**Labelling rules** (Jon, 2026-12-14):
1. Missing fields are `null`.
2. Any annotated instance counts as correct. The training target is the first one in reading order.
3. Values are extracted as printed; the scorer normalises dates and amounts before comparing. Currency comes from the document's metadata as an ISO code, and is `null` when the document doesn't state one.

**Result** (`logs/docile_build.log`):

| | train | val |
|---|---|---|
| Examples | 5,125 (55 over 4,096 tokens dropped) | 500 (kept all; 9 over 4,096) |
| Tokens incl. chat template, p50 / p90 / p99 | 712 / 1,910 / 4,125 | 599 / 1,704 / 4,694 |
| Null targets: vendor / invoice_number / date / total / currency | 12.7% / 16.5% / 11.5% / 6.0% / 20.6% | 11.6% / 23.6% / 13.8% / 7.0% / 26.2% |

- The normalisers parse 99.1% of gold dates and 99.8% of gold totals. Where one fails, the scorer falls back to comparing the text.
- About 14.5% of documents have more than one accepted vendor value.
- **Self-check:** feeding the val targets back as predictions scores 100% on every field, which confirms the target → parse → score path works.

### Baseline: untuned Qwen3-4B-Instruct-2507 on DocILE val (2026-12-15)

- Setup: NF4 4-bit, greedy, `scripts/predict_hf.py`, prompt from `invoice_extract.SYSTEM_PROMPT`. Scored with `scripts/score.py`; result in `logs/score_baseline_qwen3-4b.json`.
- Run history: 324 documents, then a crash (GPU over-commit); 120 more on Windows; the last 56 (the longest) in WSL2 after Windows blocked torch's CUDA libraries (peak 6.14 GiB reserved, 0.32 docs/s).
- Valid JSON 99.8%. **All five fields right: 12.0%** — the number fine-tuning has to beat.

| Field | Correct | Wrong | Missed | Invented | Invalid |
|---|---|---|---|---|---|
| vendor | 37.4% | 45.0% | 9.6% | 7.8% | 0.2% |
| invoice_number | 64.8% | 9.4% | 18.8% | 6.8% | 0.2% |
| date | 70.6% | 10.4% | 11.2% | 7.6% | 0.2% |
| total | 73.0% | 13.6% | 8.4% | 4.8% | 0.2% |
| currency | 65.2% | 0.2% | 11.4% | 23.0% | 0.2% |

- Vendor is the weak field (wrong 45%). Not yet diagnosed: likely the advertiser or agency picked instead of the issuer, or near-miss spellings.
- Currency "invented" (23%) is mostly USD given where the document states no currency; Jon confirmed the rule on 2026-12-15: currency stays null unless the document states one, so fine-tuning has to learn not to default to USD.

### Dev split (2026-12-15)

- `scripts/docile_dev_split.py`, seed 0: 400 dev documents carved out of train, leaving 4,725 for training (900 layouts).
  - **unseen** (200 docs, 102 layouts): whole layout clusters of at most 10 documents, removed from training.
  - **seen** (200 docs): one document each from layouts that keep at least one document in training.
  - Both checks pass: no unseen layout is in training; every seen layout is.
- All tuning decisions use dev only. DocILE val (500) and 03's split are scored once, at the end.

### Run 1: standard QLoRA (2026-12-15)

- `scripts/train_docile.py` in WSL2: rank 16, alpha 32, dropout 0.05, all linear layers; lr 2e-4 cosine, 3% warmup; effective batch 16 (1 × 16 accumulation); max length 4,096; loss on the answer only; Liger; paged 8-bit AdamW. Planned up to 4 epochs, stopping after the first epoch that doesn't lower dev loss (Jon's rule).
- 12.8 s per step, 296 steps per epoch, peak 5.0 GiB. Stopped after epoch 3 (3 h 9 min). Outputs in `data/docile/runs/run1/` (DocILE-derived, never shared).

| Model | Dev loss | All five right: all | unseen layouts | seen layouts | Vendor (unseen) |
|---|---|---|---|---|---|
| untuned | — | 15.5% | 13.5% | 17.5% | 36.5% |
| epoch 1 | 0.0971 | 41.5% | 33.5% | 49.5% | 64.5% |
| **epoch 2** | **0.0928** | **45.8%** | **37.5%** | 54.0% | 67.0% |
| epoch 3 | 0.0976 | 48.0% | 37.0% | 59.0% | 67.5% |

- **Reading:** epoch 3's gain is all on seen layouts (54 → 59%); unseen layouts are flat (37.5 → 37.0%), and dev loss rose while training loss fell to about 0.03. That is the start of memorising layouts, which the unseen part of dev exists to catch. Epoch 4 was not warranted.
- **Kept: epoch 2** (`data/docile/runs/run1/adapter`, the same weights as `checkpoint-592`). Epoch 3 ties it on unseen layouts, the case the head-to-head tests, and memorises more. The 2-point overall gap is within noise (about ±3.5 points on 200 documents).
- The fine-tuned model triples the untuned score (15.5% → 45.8%); the largest remaining gap is unseen layouts (37.5% vs 54% seen), and vendor is still the weakest field there.
- Per-checkpoint scores: `logs/score_dev_*.json`, `logs/compare_dev_run1.jsonl`.

### Vendor errors: untuned vs run 1 (2026-12-15, counts only)

`scripts/vendor_errors.py` puts every wrong vendor answer on dev (400 documents) in the first category that fits, by comparing it with the annotations and the OCR text. It prints counts only. Output: `logs/vendor_errors_dev.jsonl`.

| Vendor answer | Untuned | Epoch 2 (kept) | Epoch 3 |
|---|---|---|---|
| Correct | 150 | 287 | 297 |
| **Wrong: another role** (customer billing / delivery / other name, vendor address) | 52 | 7 | 7 |
| **Wrong: other text in the document**, matching no annotated field | 47 | 7 | 5 |
| **Wrong: right vendor, written differently** | 55 | 37 | 36 |
| · legal suffix or punctuation only ("Acme Inc" vs "ACME") | 6 | 7 | 8 |
| · similar spelling (character similarity ≥ 0.85, e.g. OCR noise) | 23 | 12 | 12 |
| · part of the name (e.g. one line of a two-line name) | 13 | 13 | 9 |
| · the name plus extra text | 13 | 5 | 7 |
| Wrong: not in the document | 1 | 5 | 5 |
| **Invented** (no vendor annotated; answers a name) | 71 | 47 | 36 |
| · text that is in the document | 55 | 30 | 21 |
| · a customer name | 10 | 5 | 4 |
| · not in the document | 6 | 12 | 11 |
| Missed (vendor annotated; answers null) | 24 | 10 | 14 |

Names that appear nowhere in the document: untuned 7, epoch 2 17 (7 of them are vendor names from the training set), epoch 3 16 (5).

- **Fine-tuning fixed the role confusion.** The untuned model's main failure was naming the wrong party: the customer, or another name on the page (99 of 400). Epoch 2 does that 14 times.
- **Most remaining "wrong" answers name the right vendor.** 37 of epoch 2's 56 do, but differ in suffix, spelling or span. 19 of those (suffix or spelling) would count as correct under a name-matching rule that ignores legal suffixes and OCR-level spelling differences.
- **The biggest remaining bucket is "invented": 47 documents (11.8%).** These are documents with no vendor annotated where the model still gives a name, usually text that is in the document. Counts can't say whether these documents truly have no vendor or the annotation is just missing. This bucket is also most of the unseen-layout gap: 31 on unseen layouts against 16 on seen, while correct answers differ by 19 (134 vs 153).
- **A small memorisation signal:** names that appear nowhere in the document rose from 7 to 17. 7 of those are training-set vendor names, produced for a document from another vendor. That's 4% of dev, so not the main problem, but worth tracking in every run.
- **What this means for run 2:** the vendor gap is mostly about *when to answer null* and *how names are matched*, not about recognising layouts. More layout variety (synthetic DocILE) is not the first fix. Two questions come first:
  1. **Labels:** are the "invented" documents labelling gaps? If DocILE often leaves a visible vendor unannotated, training on those null targets teaches the model an inconsistent rule, and scoring penalises correct answers. Jon can check this by looking at the cases locally; Claude can't.
  2. **Scoring:** should vendor match ignore legal suffixes and small spelling differences? This is an eval-definition change. It would apply to both arms and must be fixed before the final test.

### Pilot test: 10 invoices per approved cell (2026-12-15)

A pipeline check of every cell in the 06 comparison, at 10 invoices each. With 10 documents, one invoice is 10 points, so these numbers show only that each cell runs end to end. They are not results.

- **Sets** (`scripts/pilot_build.py`, seed 0):
  - DocILE dev: 5 unseen-layout + 5 seen-layout documents.
  - DocILE val: 10 at random.
  - 03 shared: 10 `heldout_template` invoices from `invoice-processing/.cache/v1-full`, one per clarity × scan cell plus one, covering 7 of the 8 held-out templates.
- **OCR for 03:** DocTR (`ocr_predictor(pretrained=True)`, the call DocILE's own wrapper makes) on the PDFs, in WSL on the GPU. That downloaded `fast_base` and `crnn_vgg16_bn`, about 130 MB, to DocTR's cache. DocTR 1.2's default detector may not be the one DocILE's OCR used in 2023; check before the final run.
- **Arms:**
  - untuned and fine-tuned (`run1/adapter`, epoch 2) via `scripts/pilot_run.sh`;
  - Claude via `scripts/pilot_claude.py`: `claude -p`, Sonnet (resolved to `claude-sonnet-5-5`), the same system prompt and OCR text, no schema. It refuses to run on anything but 03's `inv-` ids.

| All five fields right | Untuned | Fine-tuned | Claude |
|---|---|---|---|
| DocILE dev | 1/10 | 5/10 | — |
| DocILE val | 0/10 | 5/10 | — |
| 03 held-out templates | 6/10 | 7/10 | 9/10 |

- **Every cell ran:** 100% valid JSON in all seven, no out-of-memory errors, peak 4.2 GiB. Claude: 2.0–5.2 s and about $0.021 per invoice at list price (covered by the subscription).
- **A gold bug, fixed:** 03's truth records `currency: USD` even on templates that print neither "USD" nor "$" (2 of the 10). By our rule (null unless printed) the answer there is null. `pilot_build.py` now takes currency only when the rendered page prints the code or symbol. The final shared set needs the same rule.
- **A serialization problem:** all three local-model vendor errors on 03 are on the sidebar layout (typical-06/07). Our line serializer merges rows across columns, so the vendor name is split and interleaved with the bill-to name ("Oakhaven Facilities Larkspur & Pine Studio … Maintenance"). Claude untangles it; the 4B doesn't. The same merging probably happens on multi-column DocILE pages, and it may explain some of the "part of the name" and "other text" vendor errors there. A column-aware serializer (DocTR already returns blocks) is a candidate change for run 2. It changes the input for every arm, so it has to be fixed before any final scoring.
- **Fine-tuning carries over to 03's unseen layouts without hurting them:** 7/10 vs 6/10. That's too few invoices to call a gain.
- **Test hygiene:** the 10 val and 10 shared pilot invoices are part of the final test sets, and the serialization finding came from looking at them. Proposed: leave these 20 invoices out of the final val and shared scores. Their ids are recomputable from `pilot_build.py` with seed 0.
- Outputs: `data/docile/derived/pilot_*` and `preds_pilot_*` (DocILE, never shared); `data/pilot/` (03, synthetic); `logs/score_pilot_*.json`; `logs/pilot_claude_envelopes.jsonl`.

### Run 2: column-aware text (2026-12-15/16) — worse, not kept

**Hypothesis.** The pilot showed every local-model vendor error on 03 was on the sidebar templates, where the row-by-row text step interleaves the two columns. A column-aware text step (`serialize_pages(..., layout="columns")`: split into bands at large vertical gaps, then cut at wide gutters only where the two sides don't share baselines) should keep vendor blocks together and lift vendor accuracy on unseen layouts.

**Setup.** Same documents, split, answers and hyperparameters as run 1; only the prompt text changed (`data/docile/derived_v2/`, built by `scripts/docile_reserialize.py`). The text changed on 51% of training documents and 49% of dev. Run with `scripts/run2_chain.sh` (Ollama guard) and scored with `scripts/run2_score.sh`. 189 minutes of training, 12.8 s/step, peak 5.0 GiB.

**Dev loss** followed run 1 exactly in shape: 0.0970 → 0.0944 → 0.0998, so early stopping ended after epoch 3 and epoch 2 is the best by loss (run 1: 0.0971 → 0.0928 → 0.0976).

| Dev, 400 documents | All five right | Unseen layouts | Seen layouts | Vendor, unseen |
|---|---|---|---|---|
| Untuned, row text | 15.5% | 13.5% | 17.5% | 36.5% |
| Untuned, column text | 15.0% | 14.5% | 15.5% | 37.5% |
| Run 1 epoch 2 (kept) | **45.8%** | **37.5%** | 54.0% | 67.0% |
| Run 2 epoch 1 | 40.3% | 34.5% | 46.0% | 64.5% |
| Run 2 epoch 2 | 42.0% | 33.5% | 50.5% | 68.0% |
| Run 2 epoch 3 | 44.0% | 35.5% | 52.5% | 68.0% |

**Paired on the same documents (epoch 2 vs epoch 2):** 26 documents were fully right only with run 1, 11 only with run 2 (sign test p ≈ 0.02). Vendor: 18 vs 13; invoice number: 18 vs 10. So run 2 is genuinely worse on DocILE, and it did not fix vendor: the vendor gain on unseen layouts is 1 point, within noise. Vendor errors by type barely moved (invented 47 → 41, wrong 56 → 67, mostly "unlabelled text" and span differences). Run 2 also produced one invalid JSON answer, which run 1 never did.

**Reading.** DocILE's vendor errors were not caused by interleaved columns; the vendor diagnosis already pointed at labelling and span rules, and this confirms it. Re-ordering the text cost accuracy elsewhere (invoice number most), probably because cutting at gutters separates some labels from values that the row layout kept on one line. The column step does fix the 03 sidebar text, but it hasn't been tested on 03 yet.

**Decision.** Keep run 1 epoch 2 and the row text for DocILE. The column step stays in the code behind its flag (off by default). Run 2's adapters stay under `data/docile/runs/run2/` (never shared).

### Unlabelled vendors: three automated checks (2026-12-16)

Run 1 epoch 2 named a vendor on 30 dev documents that have no vendor annotated, and in each the name is printed in the OCR text. `scripts/vendor_checks.py` (counts only; tests in `tests/test_vendor_checks.py`) asks of each one: is the label missing, or is the name not the vendor? Log: `logs/vendor_checks_dev_epoch2.jsonl`.

| Check | Result on the 30 |
|---|---|
| 1. Same layout elsewhere | 4 layouts annotate this same name as vendor on other documents; 5 annotate a different vendor; **16 never annotate any vendor name**; 5 are the only document of their layout |
| 2. Other vendor fields | **25 annotate other vendor fields** (24 a vendor address, 7 a tax ID, 5 an email, 5 an order ID) but no vendor name |
| 3. Position | 6 sit just above or inside the vendor address; 1 by the customer's address; 20 away from any address; 3 not located or no address |

**Calibrating check 3** on the training split: where both are annotated, the vendor name sits by the vendor address 90% of the time (3,414 of 3,806), and away from it 10%.

**Combined:** 10 likely missing labels (same name labelled elsewhere in the layout, or right by the vendor address), 3 likely not the vendor, 17 unclear.

**The pattern behind "unclear".** DocILE annotates a vendor address without a vendor name on 386 training documents (7.5%), and whole layouts do it consistently. In those layouts the model's name is usually away from the address, which fits a name printed in a logo or header that annotators left out. Counts can't confirm that without looking at the documents.

**What it means.**
- At most about 10 of the 30 are clear label gaps. Counting them as right would add up to 2.5 points to vendor accuracy and at most 2.5 points to "all five right", so labels are not the main source of vendor errors.
- Most of the rest follow a DocILE convention (no vendor name where the name is not near the address block). The model is penalised for not knowing an annotation habit that 03's invoices and Claude never see.

**Decision (2026-12-16): no rescoring.** Neither skipping ambiguous vendor labels nor ignoring legal suffixes would change the comparison by more than a few points, and both apply equally to every local model. The DocILE scores stay as they are, with this discrepancy noted: DocILE's vendor score understates real vendor accuracy by up to about 4 points (10 label gaps plus 7 suffix-only differences, of 400).

### Head-to-head on 03's held-out templates (2026-12-16)

**Set.** All 318 of 03's `heldout_template` invoices except the 10 used in the pilot (`scripts/heldout_build.py`; 8 templates, about 40 invoices each; DocTR OCR; 80 print no currency, so currency is null for them). Same system prompt and OCR text for all three arms. Local models: `scripts/heldout_local.sh` (untuned 5 min, tuned 7 min, peak 3.7 GiB). Claude: `scripts/pilot_claude.py sonnet heldout`, 318 `claude -p` calls, no errors. Scores: `scripts/heldout_score.py`, `logs/heldout_scores.json`.

| 318 invoices | All five right | Four fields (no currency) | Vendor | Invoice no. | Date | Total | Currency |
|---|---|---|---|---|---|---|---|
| Untuned Qwen3-4B | 43.1% | 56.0% | 63.2% | 95.3% | 97.8% | 94.0% | 74.8% |
| Fine-tuned (run 1, epoch 2) | 64.2% | 64.2% | 72.0% | 96.2% | 97.8% | 95.6% | **100%** |
| Claude (Sonnet) | 68.2% | **90.9%** | **94.0%** | 100% | 97.8% | 99.1% | 75.8% |

All three gave valid JSON on every invoice.

**Currency is a labelling convention, not skill.** Two templates (muddled-07, typical-07) print no currency. Our rule says null; the untuned model and Claude answer "USD", which a reader could fairly call right. Fine-tuning taught the rule (DocILE labels it the same way), which accounts for about 13 of the 21 points fine-tuning adds on "all five". **The four-field column is the fair skill comparison.**

**Four fields, by template** (untuned / tuned / Claude):

| Template | Untuned | Tuned | Claude |
|---|---|---|---|
| clean-06, 07, 08 | 100/119 | 106/119 | 110/119 |
| muddled-07, 08 | 65/79 | 70/79 | 79/79 |
| typical-06, 07, 08 | 13/120 | 28/120 | 100/120 |

**Paired, four fields:** tuned beats untuned on 28 invoices and loses on 2 (p < 0.001); Claude beats tuned on 87 and loses on 2 (p < 0.001).

**Reading.**
- Fine-tuning on DocILE transfers, but modestly: +8 points on the four fields, mostly vendor.
- On clean and muddled templates the tuned 4B is within a few points of Claude.
- The whole gap is the three "typical" templates, the multi-column ones: the local models get 11–23% there, Claude 83%. That is the column-interleaving problem the pilot found. It cost run 2 on DocILE, but it has not been tested on these templates, which is where it was meant to help.

### Fixing multi-column layouts on 03's held-out set (2026-12-16)

The column-aware text step (run 2's `layout="columns"`) applied to the same 318 held-out invoices at inference (`scripts/heldout_build.py columns` -> `data/heldout/heldout_v2.jsonl`). Four skill fields (no currency), with Claude's number unchanged from above:

| Model / text | Four fields | Clean (119) | Muddled (79) | Multi-column "typical" (120) | Vendor |
|---|---|---|---|---|---|
| Untuned, row text | 56.0% | 100 | 65 | 13 | 63.2% |
| Untuned, column text | 77.4% | 100 | 65 | 81 | 87.1% |
| Run 1 adapter, row text | 64.2% | 106 | 70 | 28 | 72.0% |
| Run 2 adapter, column text | 78.9% | 107 | 58 | 86 | 91.5% |
| **Run 1 adapter, column text** | **80.2%** | 106 | 70 | 79 | 89.3% |
| Claude, row text | **90.9%** | 110 | 79 | 100 | 94.0% |

- **Column text is the fix for multi-column layouts:** the untuned model goes from 13 to 81 of 120 on the typical templates without any training, and clean and muddled templates are unchanged (their text barely differs).
- **Run 1's adapter (trained on row text) works best with column text at inference.** Run 2's adapter loses 14 invoice numbers on the muddled templates (it answers null for labels like "DOC"), the same weakness it showed on DocILE; the text in those spots is identical in both layouts, so that loss is the adapter, not the text step.
- **Remaining gap to Claude:** 80.2% vs 90.9%. Paired, Claude is right where run 1 + column text is wrong on 49 invoices, the reverse on 15 (p < 0.001). Of the gap, 21 invoices are on the typical templates and 13 on clean/muddled.

### Run 3: continue run 1 on 03's dev invoices (2026-12-16)

Run 1's adapter, trained further on 03's dev-split invoices in column text (`scripts/o3dev_build.py`, `scripts/run3_chain.sh`, `scripts/run3_heldout.sh`):
- **Data:** 534 dev invoices; 432 train on 13 templates, 102 held aside on 3 (clean-05, muddled-06, typical-05) to choose the epoch.
- **Training:** lr 1e-4, up to 4 epochs. It stopped after epoch 3 in 12 minutes (8.9 s/step, peak 3.3 GiB). Dev loss was 1.8e-4, 6.5e-5 and 6.6e-5.
- **Choosing the epoch:** every epoch got all 102 held-aside invoices fully right, so they can't tell epochs apart. Epoch 2 (checkpoint-54, best dev loss) was chosen before the held-out run. Run 1 on the same held-aside set gets 92.2%.

Held-out 318, column text, four skill fields:

| Model | Four fields | Clean (119) | Muddled (79) | Typical (120) | Vendor | All five |
|---|---|---|---|---|---|---|
| Run 1 adapter | 80.2% | 106 | 70 | 79 | 89.3% | 80.2% |
| **Run 3 adapter** | **89.0%** | 118 | 79 | 86 | 89.0% | **88.4%** |
| Claude (row text) | 90.9% | 110 | 79 | 100 | 94.0% | 68.2% |

- **Run 3 vs Claude: no detectable difference on four fields.** Paired: 17 right only with run 3, 23 only with Claude (p = 0.43). Run 3 is perfect on invoice number, date and total. All five is higher than Claude's only because of the currency convention (Claude answers USD where none is printed).
- **Run 3 vs run 1:** 41 vs 13 (p < 0.001).
- **The remaining gap is vendor on the typical (multi-column) templates:** 86 vs Claude's 100 of 120. Run 3's vendor misses are almost all truncations ("Cinderpath Web" for "Cinderpath Web Studio"): the last word of the name wraps onto its own line in the sidebar. Claude makes the same kind of error, less often (19 misses vs 35).
- **Caveat that limits the claim: 03's generator reuses its vendors across splits.** All 15 vendors in the held-out set also appear in run 3's training invoices (302 of 302 held-out invoices with a vendor). The held-out set tests new *layouts*, not new *vendors*, so run 3 has partly memorised the names it is asked to find. Its 100% on number/date/total also reflects one generator's formats. Run 1's 80.2% is the uncontaminated number, since it never saw 03's data. A claim about real invoices needs a test set with unseen vendors: the FCC 2024–2026 realism set, or a vendor-disjoint split of 03.

### Run 4: vendor-disjoint test (2026-12-16)

Does run 3's result survive when the test vendors were never trained on? (`scripts/run4_build.py`, `scripts/run4_chain.sh`)
- **Vendors held out, fixed by rule before any result:** the 12 vendors with 20+ held-out invoices, sorted, every other one: Bluewren Courier Co., Cinderpath Web Studio, Fernhollow Print Works, Larchmere Bookkeeping, Oakhaven Facilities Maintenance.
- **Training data:** run 3's 03 dev data minus every invoice whose text or answer mentions any of them (they also appear as customers), leaving 258 of 432 training and 59 of 102 dev invoices. Same settings as run 3. It ran all 4 epochs in 10 minutes, and dev loss was still falling, so the last checkpoint (68) was used.
- **Test:** the 115 held-out invoices from those five vendors (new templates *and* new vendors). Four skill fields:

| Model | Four fields | Clean (37) | Muddled (31) | Typical (47) | Vendor |
|---|---|---|---|---|---|
| Run 1 adapter (DocILE only) | 75.7% | 34 | 24 | 29 | 86.1% |
| Run 3 adapter (saw these vendors) | 82.6% | 36 | 31 | 28 | 82.6% |
| **Run 4 adapter (never saw them)** | **82.6%** | 37 | 27 | 31 | 86.1% |
| Claude | 83.5% | 35 | 31 | 30 | 86.1% |

- **The run 3 result holds without the vendor names.** Run 4 vs Claude: 9 right only with run 4, 10 only with Claude (p = 1.0). Run 4 equals run 3 on this subset (4 vs 4), so memorised names weren't what made run 3 match Claude.
- **Run 4's errors:** the vendor name cut short on the multi-column templates (the same truncation Claude makes; "Fernhollow Print" for "Fernhollow Print Works"), and 4 muddled invoice numbers with a stray prefix ("DOFM-06259" for "OFM-06259", from the "DOC" label). Run 3 didn't make that second error with its larger training set.
- **What this does and doesn't show.** On 03's invoices, a 4B local model (run 1's DocILE training, then 10 minutes on 258 synthetic invoices) matches Claude on new layouts and new vendors. But every test invoice still comes from 03's one generator: the same field formats, label wording and page styles as training. The claim for real invoices still needs the FCC realism set.

### Column reader: limits on mixed layouts (2026-12-22)

Jon asked whether column reading copes with a page whose column count changes down the page: a full-width header, then 3 columns, then 2 (one 1-wide, one 2-wide). Probed with constructed word boxes (`scripts/layout_probe.py`, output in `logs/layout_probe.log`; no real documents).

How it works: a recursive XY-cut. The page splits into horizontal bands at whitespace of at least 1.5 word heights, then each band splits at a vertical gutter, **but only if the rows on the two sides don't share baselines** (under 80% aligned). That rule keeps label–value pairs and table rows together.

| Constructed layout | Result |
|---|---|
| Spanning header, 3 columns, then 2; whitespace between blocks; side-by-side blocks offset vertically | Every block stays intact. The header is read first, but the reading order runs down columns across bands ("Notes" comes before "Bill to") |
| Same, with no whitespace between the bands | Vendor and customer interleave line by line ("Acme Widgets Ltd Bill to"), the original failure |
| Whitespace present, but side-by-side blocks share baselines | Read straight across, identical to the plain row reader |

**So the fix is narrower than "multi-column support".** It helps when side-by-side blocks have offset baselines, as on 03's "typical" templates. It does nothing when blocks sit on the same baselines, which is common on real invoices (vendor and bill-to address blocks set in the same type). It also breaks down when bands touch. The 21-point gain is a gain on 03's layouts, not a general layout fix.

Options, if real invoices show the problem: DocTR's own block grouping (its output already has blocks; untested here), giving the model word coordinates, a layout-aware model (LayoutLM-style), or a vision model reading the image.

### Layout-tree reader and a fair head-to-head (2026-12-22)

**Why:** the column reader failed on mixed layouts (section above), and Claude's held-out answers had been made from the straight-across text while the local model read column text. This run fixes the reader, then gives every arm the same text.

**The reader** (`layout="tree"` in `scripts/invoice_extract.py`; tests in `tests/test_layout_tree.py`, 53 passing): a recursive split of the page into bands and columns, so columns can hold rows that hold columns again.
- **Bands** are cut at clear whitespace, at a ruled line or colour edge spanning the region, and where the column structure changes: the ends of the widest gutter, trimmed to rows with words on both sides.
- **Columns** are cut at the widest whitespace gutter, or at a drawn divider. A whitespace gutter needs 3 rows a side, or 2 if it is at least 8 characters wide; a drawn divider needs 1.
- **Tables stay whole:** sides whose rows line up and whose right side is mostly figures, or whose left side is mostly labels, are read straight across.
- **Separators** come from the page image (`find_separators`): runs of colour steps, which catch ruled lines, pale panels, filled bars and boxed fields. On 03 they cost about 0.06 s a page.
- **OCR cache:** DocTR words and separators for 03's dev and held-out invoices are in `data/ocr03/` (`scripts/ocr03_cache.py`, CPU). It reproduces the earlier row text on 317 of 318 held-out invoices.

**Model-free check, dev only** (`scripts/layout_check.py`): the share of invoices where the name gets a line of its own.

| | Rows | Columns | Tree |
|---|---|---|---|
| 03 dev, vendor (534) | 25.5% | 54.9% | **81.3%** |
| 03 dev, customer (534) | 31.1% | 35.4% | **86.3%** |
| DocILE val, vendor (442 real invoices; rates only) | 36.0% | 41.9% | **53.2%** |

The reader was designed on the unit cases and 03's dev templates; the held-out set was scored once.

**Held-out, 318 invoices, four fields** (scored before the date fix in "Run 5" below, which raises Claude's tree score to 96.9%; `logs/heldout_scores_run5.json`; vendor-disjoint 115 in `logs/heldout_scores_run5_vd.json`):

| Arm | Text | 318 | 115 vendor-disjoint |
|---|---|---|---|
| Untuned 4B | columns | 77.4% | — |
| Untuned 4B | tree | 61.0% | — |
| Run 3 | columns | 89.0% | 82.6% |
| Run 3 | tree | 88.1% | 81.7% |
| Claude Sonnet 5.5 | rows (earlier) | 90.9% | 83.5% |
| Claude Sonnet 5.5 | tree | **94.7%** | **95.7%** |

- **Claude gained from the tree text** (19 vs 7 invoices, p = 0.03) and is now clearly ahead of run 3 on the same text: 36 vs 15 on 318 (p = 0.005), 19 vs 3 on the vendor-disjoint 115 (p = 0.001). **The earlier "statistically tied" result came from giving Claude harder text and does not hold.**
- **Run 3 didn't gain** (it was trained on column text). 33 of its 35 vendor misses are one pattern: on templates typical-06/07/08 the vendor name wraps onto a second line ("Cinderpath Web" / "Studio"), and run 3 answers with the first line only. Claude joins the two lines. This is a line-wrap problem, not a reading-order one; run 3's training templates have no wrapped names.
- **The untuned model lost 16 points** on tree text, all on invoice numbers in muddled-07/08 (66 invoices): it answers "DOC CED-05220", taking the label with the number, now that they share a line. Run 3 doesn't make this mistake (2 misses).
- **Run 4 on tree text is incomplete** (23 of 318): Ollama loaded a model and the guard stopped it.

### Run 5: tree text with wrapped names, and a scorer fix (2026-12-22)

**Why:** run 3's main loss on tree text was vendor names wrapped onto two lines (section above). Run 5 trains on the same text the arms now read, with wrapped names in the training data.

**Training** (`scripts/o3dev_tree_build.py`, tests in `tests/test_wrap_names.py`; `scripts/run5_chain.sh`): run 3's recipe (continue run 1's adapter, LR 1e-4, same 432 training and 102 epoch-choice invoices from 03's dev templates), with two changes:
- the text comes from the OCR cache read by the layout-tree reader;
- in training examples only, the vendor name (132 invoices) and the customer name (169) are split onto two lines at a random word boundary, in 40% of the invoices where the name sits on a line of its own. Customer names are wrapped too, so a wrapped name is not itself a sign of the vendor.

All four epochs got all 102 dev invoices right; epoch 3 (`data/o3dev_tree/runs/run5/checkpoint-81`) had the lowest dev loss and was kept, the rule run 3 used. About 15 minutes of training. The held-out run was stopped once by the Ollama guard and resumed.

**Scorer fix** (`normalize_date` in `scripts/invoice_extract.py`; test `test_impossible_dates_compare_by_their_printed_parts`). 03 prints some dates that don't exist ("September 31, 2026", "02/29/2026"). The prompt asks for dates as printed; the scorer turned dates into calendar dates to compare them, failed on these, and fell back to comparing raw text, so a correct copy in the printed format was marked wrong. It now compares an impossible date by its year, month and day. This affected 7 of Claude's answers and a few of the untuned model's; every score below uses the fixed scorer. Rescored, the original head-to-head (run 3 on column text vs Claude on row text) was 89.0% vs 93.1%, 11 vs 24 invoices (p = 0.04), not a tie; on the vendor-disjoint 115, run 4 vs Claude was 82.6% vs 86.1% (7 vs 11, p = 0.48).

**Held-out, 318 invoices, four fields, fixed scorer** (`logs/heldout_scores_final.json`, `logs/heldout_scores_rescored.json`):

| Arm | Text | 318 |
|---|---|---|
| Untuned 4B | rows / columns / tree | 57.5% / 79.6% / 63.2% |
| Run 3 | columns / tree | 89.0% / 88.1% |
| Run 4 | columns | 88.1% |
| **Run 5** | tree | **98.7%** |
| Claude Sonnet 5.5 | rows / tree | 93.1% / **96.9%** |

- **Run 5 vs Claude, same text: 10 invoices only run 5 got right, 4 only Claude did (p = 0.18). No detectable difference.** Before the scorer fix it read 98.7% vs 94.7% (p = 0.007); the difference was mostly the scorer.
- **Run 5 fixed wrapped names:** 98 of 98 wrapped vendor names right (run 3: 64; Claude: 98). Run 5 vs run 3: 35 vs 1 (p < 0.001).
- **Claude's 10 remaining losses to run 5:** 6 invoices that print only a monogram ("BC") and no vendor name, where Claude gives the monogram and the label is null; 2 where OCR split the name ("LARCHM ERE BOOKKEEPING") and Claude copied it; 2 totals OCR read as "$964-32". Run 5 learned 03's conventions for these from its labels.
- **Run 5's 4 misses:** 3 invoice numbers it left null on muddled-07, 1 total it gave where none is labelled.

**Limits of run 5's result:**
- **Every one of the 15 held-out vendors is also in run 5's training data**, so joining a wrapped name, the OCR-split name and the monogram cases may partly be recall of names it has seen. The vendor-disjoint test is the check for this, and run 5's recipe hasn't had one. With the fixed scorer, on the 115 invoices from vendors run 4 never saw, Claude scores **98.3%** against run 4's **82.6%** (20 vs 2, p < 0.001, column text for run 4): **on new vendors the fine-tuned model is still well behind.**
- **The wrapped-name change was designed after looking at held-out errors.** It is generic (it wraps names on training invoices and uses no held-out names or layouts), but the 318 is no longer an untouched test for it. 03's own test split can't stand in: it uses the same 16 layouts as training.
- Everything is still one generator's synthetic invoices.

### Run 6: run 5's recipe on new vendors (2026-12-22)

**Why:** every held-out vendor was in run 5's training data, so its wins could be recall of names. Run 6 repeats run 5's recipe without any invoice that mentions one of run 4's five held-out vendors (`scripts/run6_build.py`, same rule as run 4: 258 training and 59 dev invoices remain), then scores the 115 held-out invoices from those vendors (`scripts/run6_chain.sh`; epoch 3, `checkpoint-51`, by lowest dev loss; 10 minutes of training).

**115 invoices, new layouts and new vendors, four fields, fixed scorer** (`logs/heldout_scores_run6_vd.json`):

| Arm | Text | 115 |
|---|---|---|
| Run 4 | columns | 82.6% |
| **Run 6** | tree | **97.4%** |
| **Claude Sonnet 5.5** | tree | **98.3%** |

- **Run 6 vs Claude: 2 vs 3 invoices (p = 1.0). No detectable difference on vendors and layouts it never saw.**
- **Vendor: 115 of 115**, wrapped names included. So joining wrapped names is learned, not recalled. Run 6 vs run 4: 17 vs 0.
- **Run 6's 3 misses** are invoice numbers on muddled-07/08 where it took one or two letters of the "DOC" label with the number ("DOFM-06319").
- **Claude's 2 misses** are monogram-only invoices where it gives the monogram as the vendor.

This answers the question run 5 left open. The remaining limits are the ones above: the wrapped-name change was designed after looking at held-out errors, and every invoice comes from one generator.

### Rules-only baseline: OCR text plus hand-written rules, no model (2026-12-22)

**Why:** every rung so far had a language model in it. This asks what OCR plus ordinary code gets, so the model's contribution can be read per field.

**The rules** (`scripts/rules_baseline.py`, tests in `tests/test_rules_baseline.py`, 21 passing): invoice number, date and total from common labels ("Invoice No", "Date of issue", "Amount due"), on the same line or the next, with fallbacks (an id-shaped token, the largest amount); the vendor as the first name-like line near the top, skipping monograms, address lines and the name after a "Bill to" label, joined with the next line only when that line is a bare business suffix ("Co."). Currency from an ISO code or symbol. Designed on 03's 534 dev invoices only (67.6% there after about an hour of general fixes), then run once on the held-out set, on the same layout-tree text as the models.

**318 held-out invoices** (`logs/heldout_scores_rules.json`; 115 vendor-disjoint in `logs/heldout_scores_rules_vd.json`):

| Arm | Four fields | Vendor | Invoice no. | Date | Total |
|---|---|---|---|---|---|
| **Rules only** | **63.2%** | 67.0% | 100% | 100% | 93.4% |
| Untuned 4B, same text | 63.2% | 87.1% | 77.7% | 100% | 95.6% |
| Run 5 | 98.7% | 100% | 99.1% | 100% | 99.7% |
| Claude Sonnet 5.5 | 96.9% | 97.5% | 100% | 100% | 99.4% |

On the vendor-disjoint 115: rules 60.9%, run 6 97.4%, Claude 98.3%.

- **Rules tie the untuned model overall** (64 invoices each that only one gets right; difference 0.0, −6.9 to +6.9), but on different fields: rules get every labelled invoice number and date right, where the untuned model took the label with the number on two layouts.
- **The vendor is what rules can't do.** 90 of their 105 vendor misses are names wrapped onto two lines on typical-06/07/08, cut to the first line; the rest are monogram-only invoices and other text. This is the same failure run 3 had, and what run 5's training fixed.
- **So the model's job is the unlabelled, layout-dependent field.** Labelled fields are nearly solved by rules once the text is in reading order; the fine-tune's gain over rules (+35.5 points, +30.2 to +40.9) is mostly vendor names and totals without a clear label.

### Pilot on 30 real invoices (2026-12-28)

**Set.** 20 invoices from Florida community development district meeting packets (one per vendor, drawn at random from 37) and 10 from the FCC's public files (one per TV station). All TV invoices come from the same billing software. The invoices stay on one machine. Rules filled in first guesses, a person checked every label, and accepted vendor variants were fixed before any model was scored. Bank numbers, emails, phone numbers and staff names were removed, and every arm read the same layout-tree text.

| Four fields right | All 30 (95% interval) | District (20) | TV (10) | Without total (30) |
|---|---|---|---|---|
| Rules, no model | 6 (10-37%) | 5 | 1 | - |
| Untuned 4B | 12 (25-58%) | 11 | 1 | 16 |
| Run 5 | 20 (49-81%) | 16 | 4 | 26 |
| Claude Sonnet 5.5 | 25 (66-93%) | 17 | 8 | 26 |

Paired: run 5 beats untuned 9 to 1 (p = 0.02). Claude beats run 5 5 to 0 (p = 0.06), too few invoices to settle.

**Net or gross.** Five of run 5's ten misses are TV invoices where it gave the gross total and the label is the net amount due. Run 5 did what it was trained to do: DocILE's `total` is `amount_total_gross`. The prompt says only "total", so this is a definition the models were never given, not a reading error. Claude chose net on 9 of 10. If gross were also accepted, run 5 would score 25 and Claude 26; that was worked out after seeing the answers, so it isn't the result.

**Other misses.**
- Garbled handwriting (`cdd-01`, `cdd-10`): run 5 wrote plausible but wrong dates (2021-12-26, 2023-06-26), and Claude copied the garble or left it blank. A made-up date is harder to catch in review.
- Run 5 also misread one clear date, left one law firm's name blank and gave 0.00 for one TV total.
- Claude: one vendor differs only in spacing, one includes logo text, one total is gross.

**First run discarded.** `predict_hf.py` always dropped the last message, which in earlier sets was the answer. These rows carry no answer, so it dropped the invoice and both local models returned all nulls. It now drops only an assistant message (`tests/test_predict_prompt.py`). Earlier sets all end with an answer and are unaffected.

**What it doesn't show.** 30 invoices, one state's service vendors, one TV billing system, mostly single pages.

### Pilot, second wording: gross total and amount due (2026-12-28)

Same 30 invoices, same redacted text. The prompt now asks for `gross_total` and `amount_due` separately and defines each (`scripts/real_pilot_both.py`). The wording was written once, after seeing the first run's errors, so this is a development result, not a test. No model was retrained.

| All five fields right (vendor, number, date, both amounts) | All 30 | District (20) | TV (10) | Gross total | Amount due |
|---|---|---|---|---|---|
| Untuned 4B | 16 | 11 | 5 | 26 | 28 |
| Run 5 | 25 | 15 | 10 | 29 | 29 |
| Claude Sonnet 5.5 | 25 | 17 | 8 | 29 | 29 |

- Paired: run 5 and Claude each win 3 (p = 1.0); run 5 beats untuned 11 to 2 (p = 0.02).
- Every model got both amounts right on all 10 TV invoices. The first run's gross/net errors came from the undefined field.
- Run 5 filled two fields it was never trained on. It lost one district vendor it had right before (`cdd-05`).
- Still wrong for run 5: two made-up dates on garbled handwriting, one misread date, two blank vendors, and one invoice whose amounts OCR lost. Clearer amounts don't touch these.
- DocILE labels both amounts on 4,777 of its 5,180 training documents, and they differ on 1,130, so retraining on both stays possible if a fresh set shows a need.

### Final test on 60 new real invoices (2026-12-29)

**Set.** 52 invoices from new district packets, every usable new vendor found and none from the pilot, plus 8 TV invoices from stations not in the pilot. 61 were labelled by a person and one was marked unusable. Labels, accepted vendor names, prompt and redacted text were all fixed before any model ran. The prompt is the pilot's second wording, unchanged. All 60 Claude calls succeeded.

| All five fields right | All 60 (95% interval) | District (52) | TV (8) | Vendor | Number | Date | Gross | Due |
|---|---|---|---|---|---|---|---|---|
| Untuned 4B | 42 (57-80%) | 35 | 7 | 51 | 57 | 60 | 53 | 57 |
| Run 5 | 44 (61-83%) | 38 | 6 | 48 | 56 | 58 | 58 | 58 |
| Claude Sonnet 5.5 | 57 (86-98%) | 49 | 8 | 57 | 60 | 60 | 60 | 60 |

- **Claude is clearly ahead of run 5:** 13 to 0 (p = 0.0002). The pilot's 25-25 tie did not hold up.
- **Fine-tuning shows no detectable gain over the untuned model:** 8 to 6 (p = 0.79). The pilot's 11 to 2 did not hold up either.
- **Vendor names are the main gap.** Run 5 misses 12. It left 4 blank that it read (`test-14`, `-26`, `-37`, `-42`); neither other model left any blank. It also named the customer once (`test-21`). It got 8 vendors wrong that the untuned model got right. I first suspected DocILE's blank vendor labels; the stage check below doesn't support that.
- **Amounts lean run 5's way:** gross total 58 against 53 for untuned (6 to 1, p = 0.13).
- **One failure is memory, not reading.** Run 5 ran out of GPU memory on `test-59`, the longest invoice (6 pages), and again when retried alone. It counts as wrong. Without that invoice: untuned 41, run 5 44, Claude 56 of 59.
- **Strict spelling doesn't explain it.** Accepting five near-miss spellings for every model, picked after seeing the answers: untuned 44, run 5 47, Claude 58; Claude against run 5 is still 11 to 0 (p = 0.001).
- **All three of Claude's misses are vendor names OCR garbled or lost.** Claude read text only; it was not tested on the page images.
- **Date check:** no model gave a wrong date here (run 5 left one blank), so it had nothing to catch. It raised no false alarms.

**What it doesn't show.** One state's service and utility vendors, few handwritten invoices, and 7 of the 8 TV invoices appear to share the pilot's billing system. Only the TV invoices have two different amounts.

### Which training stage hurt? (2026-12-29)

Runs 1, 3 and 6 on the same 60 real invoices, prompt and text. **Diagnosis only:** the 60 had already been studied, so these are not new test scores.

| All five fields right of 60 | All | All but vendor | Vendor | Vendors left blank |
|---|---|---|---|---|
| Untuned 4B | 42 | 48 | 51 | 0 |
| Run 1 (DocILE only) | 48 | 56 | 50 | 1 |
| Run 3 (+ synthetic, column text) | 46 | 54 | 50 | 5 |
| Run 5 (+ synthetic, layout-tree text, wrapped names) | 44 | 54 | 48 | 4 |
| Run 6 (run 5's recipe, fewer vendors) | 45 | 53 | 49 | 1 |

"Left blank" leaves out `test-59`, where every fine-tuned model ran out of memory and the untuned one didn't.

- **No stage clearly broke vendor names.** All five models get 48 to 51. Each fine-tune fixes some names and breaks others.
- **DocILE's blank labels aren't the obvious cause.** 651 of its 5,125 training documents have no vendor label, but run 1, trained only on those, left one name blank. More blanks appear after the synthetic stage in runs 3 and 5, though not in run 6. 14 of the 432 synthetic training invoices (9 of run 6's 258) have a blank vendor, so that doesn't explain the difference either.
- **The synthetic stage didn't help on real invoices.** It added 16 points on the synthetic set (82.4% to 98.7%). Here, runs 3, 5 and 6 are 2 to 4 invoices below run 1, too few to call a loss (run 5 against run 1: 2 to 6, p = 0.29).
- **DocILE may have helped with everything except names,** 56 against 48. That is 9 to 1 (p = 0.02), but it's one of many comparisons made after the fact, so treat it as a lead. Overall run 1 beats the untuned model 10 to 4, which could be chance (p = 0.18).
- **Mistakes a new generator should cover:** the customer named as the vendor (`test-21`, `-25`), extra text joined to the name (`-14`, `-17`, `-61`), a logo OCR garbled (`-37`, `-52`), a partner brand (`-50`), and an account number given as the invoice number (`-06`, `-25`).

## Recommendation for 06's model size

**Go: Qwen3-4B-Instruct-2507**, the same family and size as Ollama's `qwen3:4b` (that tag is the 2507 refresh, with a 262K context). Use the instruct variant, not thinking, for extraction.
- Plain stack: fits up to 1024 tokens. That's enough if invoice prompt + JSON stays under ~1K tokens. Check 03's token lengths first.
- **Adjust:** add Liger fused cross-entropy (+`triton-windows`) as the default. 4096 tokens fit with ~1.4 GB spare, at no cost in speed at 1024.
- Fallback: Qwen3-1.7B if the cascade needs a faster local model. It trains about 2× faster.
- Not 8B on this card. It fits only 512-token examples with no margin, so the result would hinge on memory rather than the model.

## Files

- `scripts/`: `check_gpu.py`, `make_toy_data.py`, `train_qlora.py`, `probe_fit.py`, `claude_arm.py`, `merge_adapter.py`
- `logs/`: training logs, probe outputs, Claude envelopes
- `runs/`: adapters and the merged 1.7B model. Local only; nothing was uploaded.
- `tools/llama.cpp/`: shallow clone, used only for `convert_hf_to_gguf.py`
- Ollama model `spike-qwen3-1.7b-toy:q8_0` (1.8 GB, toy). Remove when done: `ollama rm spike-qwen3-1.7b-toy:q8_0`
- Hugging Face cache: Qwen3-1.7B, Qwen3-4B-Instruct-2507 and Qwen3-8B (about 27 GB in `~/.cache/huggingface/hub`). The 8B can be deleted; 06 doesn't need it.

## Part 2 preparation: a "needs human review" check (2026-12-29)

**Rule:** a field goes to a person when it is blank or its value isn't printed in the invoice text (`scripts/review_check.py`). Measured on answers already saved for the 90 real invoices (30 pilot, 60 final test). The rule was written after those invoices had been studied, so these are development figures, not a test.

| 90 real invoices | Sent to a person | Wrong invoices caught | Wrong invoices missed | Right among those not sent |
|---|---|---|---|---|
| Untuned 4B | 14 | 12 of 32 | 20 | 56 of 76 (74%) |
| Run 5 | 18 | 15 of 21 | 6 | 66 of 72 (92%) |
| Claude Sonnet 5.5 | 8 | 4 of 8 | 4 | 78 of 82 (95%) |

- Fine-tuning's clearest gain here is in mistakes that can be caught: run 5's are mostly blanks or text that isn't on the page, while the untuned model's are mostly a wrong name that is on the page.
- "Caught" means at least one field on a wrong invoice was flagged. On an invoice with several wrong fields, a person looking only at the flagged one could miss another.
- What still gets through is mostly vendor names: 19 for the untuned model, 5 for run 5 and 5 for Claude.
- Invoices that genuinely have no number are flagged too.

## Part 2 preparation: realism check on 200 new synthetic invoices (2026-12-29)

**Question:** does the untuned model make the same kinds of mistakes on the new generator's invoices as on real ones? Same prompt and scorer, local GPU, seeds 5000-5199. The 90 real invoices had already been studied.

| Untuned 4B, share of invoices | 90 real | 200 synthetic |
|---|---|---|
| All five fields right | 58 (64%) | 104 (52%), p = 0.055 |
| Vendor: a different name (customer, agency, garbled text) | 13% | 13% |
| Vendor: right name with words added or missing | 6% | 8% |
| Invoice number wrong | 7% | 10% |
| Date wrong | 2% | 4% |
| Gross total left blank | 8% | 14% |
| Gross total is another amount | 3% | 5% |
| Amount due left blank | 6% | 1% |

- **Mostly passes:** the main mistakes match in kind, and wrong vendor names match in rate. The synthetic set looks somewhat harder.
- **TV invoices don't match:** on real ones the model names the ad agency as the vendor (5 of 18). It never did on the 23 synthetic ones.
- **Professional letters are the hardest synthetic kind** (6 of 27 right).
- **Answer key corrected after the first scoring:** station owners printed under the station name now count as fair vendors, as they did on a real invoice. That changed 10 answer keys and moved the score from 99 to 104.
- Most dates scored as lost had stray punctuation added by OCR, such as "MARCH: 23, 2026".

### Recheck after fixing the generator (fresh 200, seeds 6000-6199): fails one of five marks

Changes: the ad agency made as visible as the station, some handwritten amounts, fewer single totals labelled "Amount Due", firm types on professional letters. The pass marks were set before the run.

| Untuned 4B | Pass mark | 90 real | Recheck | Met |
|---|---|---|---|---|
| All five fields right | 54-74% | 64% | 52% (103) | **No** |
| Vendor: a different name | 8-19% | 13% | 14% | Yes |
| Gross total left blank | at most 12% | 8% | 9.5% | Yes |
| Amount due left blank | at least 2% | 6% | 4.5% | Yes |
| TV agency named as the vendor | at least once | 5 of 18 | 3 of 31 | Yes |

**Why it scored low (found afterwards):** OCR lost at least one answer on 30 of the 200 (15%), against 4 of the 90 real ones (4%). Four fonts whose digits vary in height (Corbel, Georgia, Candara, Constantia) are the clearest cause: they lost an answer on 24 of 92 invoices across both sets, against 27 of 308 for all other fonts. In those fonts OCR often reads "5,393.65" as "5,393-65", which happens on none of the real invoices. Faxed and poor scans were also hard: 36 of 95 fully right across both sets. With OCR losses left out, the model gets 59% right on the recheck and 67% on the real set.

The 2,200 training invoices were not generated.

### Second recheck (fresh 200, seeds 8000-8199): misses the same mark

Changes: the four misread fonts dropped, and faxed or poor scans cut from 25% to 12% of pages. Same five pass marks.

| Untuned 4B | Pass mark | 90 real | Second recheck | Met |
|---|---|---|---|---|
| All five fields right | 54-74% | 64% | 50% (100) | **No** |
| Vendor: a different name | 8-19% | 13% | 14.5% | Yes |
| Gross total left blank | at most 12% | 8% | 12.0% | Yes, just |
| Amount due left blank | at least 2% | 6% | 3.0% | Yes |
| TV agency named as the vendor | at least once | 5 of 18 | 6 of 26 | Yes |

- **The OCR explanation was not enough.** The two changes didn't raise the score, and with OCR losses left out the model still gets only 55% here, against 67% on the real set.
- **The three sets agree:** 104, 103 and 100 of 200. The generator is consistently harder for the untuned model than the real invoices are.
- **Ordinary invoices carry the gap:** leaving out TV and utility bills, 78 of 146 (53%) are right, against 43 of 65 real ones (66%). Utility bills are hard in both (7 of 28 synthetic, 3 of 7 real; the real ones were picked out by keyword).

Tuning of the realism check stopped here, as agreed beforehand. The 2,200 invoices were not generated.

### Decision: generate the training set despite the missed mark (2026-12-30)

Jon chose to go ahead after two rechecks missed the "all five fields right" mark. The mistakes match real ones in kind, and the real question is whether training on these invoices helps on the 90 real ones (untuned 58, run 5 69). If the trained model doesn't beat 58, the generator wasn't good enough.

**Changed after the last recheck:** names were built from 50 surnames, 38 towns, 12 streets and 48 kinds of work, so each surname would have appeared on 31-60 of 2,000 invoices. Jon suggested Faker. Surnames (800), first names (400) and streets (600) now come from it with a fixed seed, town names are 700 new combinations, and there are 29 trades with many more line items. Faker's company names, phone numbers and web addresses are not used. The realism check has not been rerun on this version.

### Part 2 training set (2026-12-30)

2,000 training invoices (seeds 20000-21999) and 200 for choosing the checkpoint (seeds 40000-40199), local only.

| | Training | Checking |
|---|---|---|
| Rendered | 2,000 | 200 |
| Left out: over 4,096 tokens, so the answer would be cut off | 123 | 17 |
| Left out: extra blank vendors (2% cap) | 34 | 0 |
| **Rows** | **1,843** | **183** |

- The training rows name 1,793 different vendors, and none matches a labelled vendor on the 90 real invoices. One checking vendor also appears in training.
- Nearly all the left-out long invoices are TV schedules, so the longest TV invoices are not practised.
- Median length is 1,042 characters (real 1,193), and the longest tenth starts at 2,798 (real 9,018).

### Part 2, round 1: both new models on the 90 studied real invoices (2026-12-30)

Model A: original Qwen3-4B trained on the 1,843 synthetic invoices (lr 2e-4). Model B: the same data on top of run 1's DocILE adapter (lr 1e-4). Both stopped after epoch 3 and kept epoch 2 (dev loss 0.0088 and 0.0083). About 80 minutes each.

| All five fields right | All 90 | Pilot (30) | Later test (60) | District (72) | TV (18) | Vendor right |
|---|---|---|---|---|---|---|
| Untuned | 58 | 16 | 42 | 46 | 12 | 71 |
| Run 1 (DocILE only) | 74 | 25 | 49 | 57 | 17 | 78 |
| Run 5 (part 1's best) | 70 | 25 | 45 | 53 | 17 | 77 |
| **Model A** | **80** | 25 | 55 | 63 | 17 | 84 |
| **Model B** | **81** | 27 | 54 | 63 | 18 | 86 |
| Claude Sonnet 5.5 | 82 | 25 | 57 | 66 | 16 | 84 |

Paired wins: A 25-3 untuned (p < 0.001), B 23-0 untuned (p < 0.001), A 14-4 run 5 (p = 0.03), B 13-2 run 5 (p = 0.007), B 8-1 run 1 (p = 0.04), B 3-2 A (p = 1.0), Claude 6-4 A (p = 0.75), Claude 5-4 B (p = 1.0). P-values are not corrected for the number of comparisons.

Review check (blank or unprinted answers go to a person):

| | Sent | Wrong caught | Wrong missed |
|---|---|---|---|
| Untuned | 14 | 12 of 32 | 20 |
| Run 5 | 17 | 14 of 20 | 6 |
| Model A | 11 | 5 of 10 | 5 |
| Model B | 11 | 6 of 9 | 3 |
| Claude | 8 | 4 of 8 | 4 |

**Not a final score.** The generator was designed by studying these 90 invoices, so they favour models A and B. No real invoice number is a training answer, and the only real vendor names found in the training text are chance matches with a Faker surname and a town name; shared wording is generic invoice phrasing and table headings copied in kind (such as the TV "Ad-ID, Rate, Type" columns). The layouts and naming habits were still modelled on this set.

**Long-invoice fix:** `predict_hf.py` now reads a prompt that doesn't fit in memory in pieces. Runs 1 and 5 had scored a blank on `test-59` because of the crash; with the fix both get it right (run 5: 44 to 45 of 60). The original one-shot result, 44 of 60, stays the recorded part 1 score.

### Final test rules, fixed before any invoice was collected (2026-12-30)

- **Frozen:** model A (`a1/checkpoint-232`, sha256 `70d559bca32ee2dc`), model B (`b1/checkpoint-232`, `56f6f6beb2b918ff`), the two-amount prompt, the scoring rules and the review check. No more tuning rounds.
- **Models:** untuned, A, B, run 5 (for reference) and Claude Sonnet 5.5, each once, on the same redacted OCR text.
- **Main question:** does model A beat the untuned model on "all five fields right" (paired sign test, p < 0.05), and how far is it behind Claude? Everything else is secondary.
- **Invoices:** at least 100, mostly from outside Florida, at most one per company, and no company from the 90 already used. From each source file, the first clear invoice from each new company is taken in page order, so easy ones aren't picked.
- **Labels:** checked by Jon from the page image, starting from the rules baseline's guesses, never a model's. They are fixed before any model runs.
- **Unusable pages** (not an invoice, or unreadable to a person) are dropped before any model runs, and counted.

## Final test set (collected 2026-12-30, before any model ran)

104 invoices, 145 pages, one per company, from public government meeting packets: 60 Texas (49 from one county), 24 California, 10 Florida, 5 Michigan, 4 Kentucky, 1 Utah. None of the companies is among the 90 invoices used earlier.

Taken as the first clear invoice of each new company in page order. Left out, with reasons recorded: quotes, receipts, statements and pay applications; two law-firm bills about named people; bills from private individuals; one bill with no vendor name on it; and one company sharing its name with an earlier vendor.

Known skew: heavy on engineering, legal and other professional firms billing local government, and on one Texas county, so many share a customer. Few utility bills. The files, labels and text stay on this machine.

Labelling rule for earlier balances, fixed before any model ran: when an invoice adds an old balance and prints one combined figure to pay, both that figure and this invoice's own charge count as the amount due, for every model. Gross total is this invoice's own charge. A side list of other unpaid invoices changes neither.

**Change made before any model ran (2026-12-30): 40 invoices, not at least 100.** Labelling 104 took too long. The set is the first 10 in order, which Jon had already worked through (all from one Texas county), plus 30 drawn at random from the 55 outside that county (seed 20261230) and one more (seed 20261231), drawn because Jon had marked invoice 10 unusable. Invoice 10 looked readable, so it went back to him, and he kept it. That makes 41. The other invoices are unused.

Jon labelled the first 10, and Claude Code suggested fixes to 7 of them. For the other 31 and invoice 10, Claude Code drafted the labels from the page images, without any model's answers, for Jon to check and correct. He changed one of those 32 drafts. Claude Sonnet 5.5 is one of the models tested, so its score may be flattered; the comparison between our model and the untuned one is less exposed. With 40 invoices the test can show a large gap but not a small one, and cannot show a tie with Claude.

## Part 2 final test: model A shows no detectable gain (2026-12-30)

Five models, one run each, on the same redacted OCR text of 41 new real invoices. Answers, models, prompt and scorer were locked first. `scripts/final_test_score.py`; the invoices, labels and answers stay local.

| | All five right | 95% range | Vendor | Number | Date | Gross total | Amount due |
|---|---|---|---|---|---|---|---|
| Untuned 4B | 23 (56%) | 41-70% | 33 | 38 | 38 | 35 | 40 |
| Run 5 (part 1) | 27 (66%) | 51-78% | 31 | 35 | 40 | 40 | 40 |
| **Model A** (Qwen + new synthetic) | **26 (63%)** | 48-76% | 32 | 35 | 37 | 41 | 41 |
| **Model B** (DocILE + new synthetic) | **31 (76%)** | 61-86% | 36 | 35 | 39 | 41 | 41 |
| Claude Sonnet 5.5 | 37 (90%) | 77-96% | 39 | 39 | 40 | 41 | 41 |

| Pair | Only the first right | Only the second right | p |
|---|---|---|---|
| **A, untuned (the main question)** | 8 | 5 | **0.58** |
| Claude, A | 11 | 0 | 0.001 |
| B, untuned | 10 | 2 | 0.039 |
| Claude, B | 7 | 1 | 0.070 |
| B, A | 6 | 1 | 0.125 |
| A, run 5 | 3 | 4 | 1.0 |

**Against the plan:** this is the row "no detectable gain, but B gains", which the plan said would mean real documents matter more than synthetic ones. The evidence for that is modest: B's gain is one of six comparisons, with no correction, and A against B is not a detectable difference.

- **The 90-invoice result did not carry over.** A scored 80 of 90 there and 63% here. The generator was designed from those 90, which is the likely reason. The pilot's tie with Claude went the same way.
- **Amounts did carry over.** A and B got both amounts right on all 41; the untuned model missed the gross total on 6.
- **Vendor and invoice number did not.** A named the customer on 2 invoices, added stray words to the name on 4, and gave the wrong or a differently spaced invoice number on 6.
- **Review check:** it caught 5 of A's 15 wrong invoices, 2 of B's 10 and none of Claude's 4. It was much more useful on the 90. Most wrong answers here are printed on the page, so the check cannot see them.
- **Spacing and hyphens:** the locked scorer marks "12345.001-2" wrong against "12345.001 - 2" (invented example). Ignoring punctuation and spacing in vendor and number, chosen after seeing the answers, gives untuned 25, run 5 29, A 28, B 33, Claude 38. No conclusion changes (A against untuned: p = 0.55).

**Limits:** 41 invoices cannot rule out a modest gain for A. Ten come from one Texas county. Claude Code drafted 32 of the labels and suggested fixes to 7 more, which may flatter Claude. One vendor name is garbled in the OCR, so no model could match it.

As the rules say, there is no more tuning against this test.

## Follow-up: does a larger model help? (rule fixed 2026-12-30, before the run)

**Question:** is the limit our training or the 4B model itself? An untrained Qwen3-8B runs once on the 90 studied real invoices, with the same prompt, text, 4-bit setup and scorer as the untrained 4B.

| Untrained 8B, all five fields right | Decision |
|---|---|
| 74 of 90 or more (the DocILE-only 4B's score) | Consider one training run on the 8B, if it fits in 8 GB |
| Below 74 | Stop. At 63-73 it may continue only as a learning exercise |

**Not a pure size comparison:** the 4B is the newer 2507 instruct release, and there is no 8B version of it. Qwen3-8B is the earlier hybrid model, so its thinking mode is switched off to match. These invoices have been studied, so the result can guide a decision but is not a final score. The 41-invoice test is not used.

### Result: the untrained 8B gets 44 of 90, so we stop (2026-12-30)

| Untrained, all five fields right | All 90 | The 80 the 8B could run | Those 80, copied label words removed |
|---|---|---|---|
| Qwen3-4B-2507 | 58 | 50 | 51 |
| **Qwen3-8B** | **44** | 44 | 57 |

- **Below the mark of 74,** so there is no 8B training run.
- **Memory:** 10 invoices, all TV, ran out of memory and count as wrong. The 6.5 GB cap left no room even when reading in pieces, and training needs more memory than this.
- **Extra words:** the 8B often copies the label with the value ("Invoice # 12345"), which the scorer counts as wrong. Removing label words from numbers and dates was decided after seeing the answers.
- **Neither changes the decision:** with label words removed and all 10 failures counted as right, the 8B would reach 67.
- **8B against 4B on the 80 it could run:** 9 to 15 as scored (p = 0.31), and 12 to 6 with label words removed (p = 0.24). Neither is a detectable difference.
- **What this doesn't show:** how a trained 8B would do. Training fixes habits like copied labels, so an untrained score may undersell it. The 8B is also an older release than the 4B.
