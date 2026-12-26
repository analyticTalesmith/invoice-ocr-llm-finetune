# Deployment of Small Fine-Tuned LLMs, Local/Frontier Routing, and Fine-Tuning Tooling

Research date: 2026-12-21. Context: learner fine-tuned Qwen3-4B (TRL + PEFT + Liger, 8 GB RTX 5060 Ti, WSL2), merged the adapter, converted to GGUF with llama.cpp, and served it in Ollama.

Verification legend: **[fetched]** means the page was opened this session and the content confirmed. **[search]** means it was seen only in search results or snippets. **[not verified]** means a well-known URL that was not opened this session; check it before citing.

## Quantization for inference: GGUF quant types, imatrix, AWQ/GPTQ/NF4, measured quality loss, evaluating a quantized fine-tune

### Takeaway
On llama.cpp's own LLaMA-3-8B scoreboard, Q8_0 is effectively lossless (mean KLD 0.0014). Q5_K_M is very close (KLD 0.011, +0.057 PPL). Q4_K_M is the usual size/quality sweet spot (KLD 0.031, +0.175 PPL; 0.028 with an imatrix), but only about 92% of tokens keep the same top choice. Below 4 bits, loss rises steeply. For a 4B model the size savings are small in absolute terms, so Q5_K_M or Q8_0 is a reasonable default on 8 GB. Evaluate with KLD against the F16 GGUF plus your own task eval, not perplexity alone.

### Cited Findings
- **Resource: "llama.cpp quantize README"** (ggml-org/llama.cpp, living doc) [fetched]. It is the canonical list of GGUF quant types, with bits per weight, size and speed for Llama-3.1-8B. Bits per weight: Q8_0 8.50 (7.95 GiB), Q6_K 6.56 (6.14 GiB), Q5_K_M 5.70 (5.33 GiB), Q4_K_M 4.89 (4.58 GiB), IQ4_XS 4.46 (4.17 GiB), Q3_K_M 4.00, Q2_K 3.16, F16 16.0 (14.96 GiB). Token-generation speed at 128 tokens: F16 29.2 t/s, Q8_0 50.9, Q5_K_M 67.2, Q4_K_M 71.9 (hardware not stated). Memory and disk needs are "currently the same"; an 8B model at Q4_K_M takes 4.9 GB against 32.1 GB at full precision. The README warns that requantizing an already-quantized model "can severely reduce quality"; quantize from 16- or 32-bit. `--imatrix` reduces accuracy loss. Level: intermediate. — [llama.cpp quantize README](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md)
- **Resource: "llama.cpp perplexity README"** (ggml-org, living doc; the scoreboard was run on revision f364eb6f with 1x RTX 4090) [fetched]. It is the best primary source for quality loss per quant and for how to measure it with `--kl-divergence-base` / `--kl-divergence` on Wikitext-2. LLaMA 3 8B results, given as ΔPPL vs FP16 / mean KLD:
  - q8_0: 0.0027 / 0.0014
  - q6_K: 0.022 / 0.0055
  - q5_K_M: 0.057 / 0.0108
  - q4_K_M: 0.175 / 0.0313 without imatrix; 0.151 / 0.0282 with a Wikitext imatrix
  - q4_K_S: 0.269 / 0.043 without imatrix; 0.178 / 0.032 with imatrix
  - iq4_XS (imatrix): 0.228 / 0.036
  - q3_K_M: 0.657 / 0.102 without imatrix; 0.503 / 0.084 with imatrix
  - q2_K: 3.52 / 0.445 without imatrix; 2.42 / 0.332 with imatrix
  - iq1_S: 54.5 / 2.25

  "Same top token" rate: q8_0 97.7%, q6_K 96.0%, q4_K_M 91.9%, q2_K 71.1%. Caveats from the README: perplexity is not comparable across models or tokenizers, or with numbers from other projects. Using more imatrix tokens showed "no consistent improvement". — [llama.cpp perplexity README](https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md)
- **Supporting data (older): Mistral-7B KLD table** in a gist by Artefact2 (2024) [search]. With a wiki.train imatrix: Q4_K_M KLD 0.0075 at 4.83 bpw; Q5_K_M 0.0043 at 5.67 bpw. The absolute values differ from the LLaMA-3 table, which illustrates that quant sensitivity depends on the model. LLaMA 3 is widely reported as more sensitive to quantization than Llama 2 or Mistral; compare the Llama-2/3 section in the perplexity README. — [Artefact2 gist](https://gist.github.com/Artefact2/b5f810600771265fc1e39442288e8ec9); [llama.cpp PR #4739 (imatrix/KLD discussion, Jan 2024)](https://github.com/ggerganov/llama.cpp/pull/4739)
- **Resource: Kurtic et al., "'Give Me BF16 or Give Me Death'? Accuracy-Performance Trade-Offs in LLM Quantization"** (Neural Magic/Red Hat and others; arXiv Nov 2024; ACL 2025) [search]. It is the most comprehensive 2024–2025 evaluation of formats used in vLLM, run on the Llama-3.1 family:
  - FP8 (W8A8-FP) is "effectively lossless".
  - Tuned INT8 (W8A8-INT) loses about 1–3%.
  - INT4 weight-only (W4A16, made with GPTQ) is "more competitive than expected".
  - W4A16 is most cost-efficient for synchronous or single-user serving; W8A8 wins under continuous batching.

  Level: advanced. — [arXiv 2411.02355](https://arxiv.org/abs/2411.02355); [ACL Anthology 2025.acl-long.1304](https://aclanthology.org/2025.acl-long.1304)
- **Background papers** [not verified]:
  - GPTQ (Frantar et al., 2022): [arXiv 2210.17323](https://arxiv.org/abs/2210.17323)
  - AWQ (Lin et al., 2023; MLSys 2024 best paper): [arXiv 2306.00978](https://arxiv.org/abs/2306.00978)
  - QLoRA / NF4 (Dettmers et al., 2023): [arXiv 2305.14314](https://arxiv.org/abs/2305.14314)

  These are older than 2024 but remain the foundational references. bitsandbytes NF4 is mainly a training-time format (QLoRA). For GGUF/Ollama inference it is not used.
- **Learning path: Labonne's LLM Course quantization section** [fetched]. It covers base techniques, GGUF with llama.cpp, GPTQ and AWQ, and SmoothQuant/ZeroQuant. It includes Colab notebooks for 8-bit, 4-bit GPTQ, GGUF with llama.cpp, and ExLlamaV2. Free. — [mlabonne/llm-course](https://github.com/mlabonne/llm-course)

### Inferences
- For the learner's 4B model: Q8_0 is about 4.3 GB and Q4_K_M about 2.5 GB (scaling the 8B bpw figures). Both fit in 8 GB with room for KV cache, so there is little reason to go below Q5_K_M unless context length or concurrency demands it.
- Fine-tunes are usually more fragile under quantization than generic perplexity suggests, because the learned behaviour can be a small weight delta. The robust evaluation protocol:
  1. Run `llama-perplexity --kl-divergence` of each quant against the merged F16 GGUF, on text from the fine-tune's own domain rather than Wikitext.
  2. Rerun the task-level eval (exact-match or field-level F1 on the held-out test set) for F16, Q8_0, Q5_K_M and Q4_K_M.
  3. Build the imatrix from in-domain calibration text.
- **Where sources disagree:** the llama.cpp README reports that imatrix size makes little difference, while community practice often treats imatrix as essential below Q4. Both hold: the imatrix matters much more at Q3/Q2 (q2_K KLD 0.445 vs 0.332) than at Q5+ (it is not even listed there).

### Gaps
- I found no published measurements specifically for Qwen3-4B GGUF quant levels. Primary data is for Llama-3 8B and Mistral 7B.
- I found no rigorous study of quantization loss on fine-tuned (vs base/instruct) small models from 2025–2026; this is an evidence gap.
- I did not fetch the AWQ, GPTQ or QLoRA papers, or the bitsandbytes docs, this session.

## Serving options and when to use each (Ollama, llama.cpp server, vLLM, SGLang, TGI, LM Studio) and multi-LoRA serving

### Takeaway
For a single user on 8 GB, Ollama, llama-server or LM Studio (all llama.cpp/GGUF-based) are right. vLLM or SGLang are for throughput, concurrency and multi-LoRA on Linux/WSL with enough VRAM. Hugging Face TGI is in maintenance mode, and HF itself now recommends vLLM/SGLang, so it should not be learned as a primary tool.

### Cited Findings
- **Resource: "LoRA Adapters", vLLM docs** (vllm-project, living doc) [fetched via GitHub source; the docs.vllm.ai URL returned 429]. It covers:
  - Startup: `--enable-lora` with `--lora-modules name=path`; clients select an adapter via the `model` field.
  - `max_loras` sets the number of concurrently active adapters.
  - `max_lora_rank` should be set to the largest rank actually used; larger values waste memory.
  - `max_cpu_loras` sets the size of the CPU-side adapter cache.
  - Runtime load/unload via `/v1/load_lora_adapter` and `/v1/unload_lora_adapter` requires `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`, which the docs flag as a security risk outside trusted environments.
  - LoRAResolver plugins can pull adapters from local dirs or the HF Hub.
  - Limitation: enabling `lm_head` LoRA disables `prompt_logprobs` for the whole deployment, which matters if logprobs are used for cascade confidence.

  Level: intermediate. — [vLLM docs/features/lora.md](https://github.com/vllm-project/vllm/blob/main/docs/features/lora.md) (rendered at https://docs.vllm.ai/en/latest/features/lora.html)
- **TGI maintenance mode** [search]. The TGI README carries a caution banner: maintenance mode, accepting only minor bug fixes and docs. It recommends vLLM, SGLang, llama.cpp and MLX instead. Third-party blogs date this to 11 Dec 2025 and claim the repo was archived in March 2026; that claim is unverified. — [TGI README (raw)](https://raw.githubusercontent.com/huggingface/text-generation-inference/main/README.md); [TGI docs](https://huggingface.co/docs/text-generation-inference/index); [Spheron blog (third-party, vendor)](https://www.spheron.network/blog/migrate-tgi-to-vllm-sglang-2026/)
- **Inference topics in Labonne's LLM Course** [fetched]. The "LLM Engineer" part has "Inference optimization" (Flash Attention, KV cache, speculative decoding) and "Deploying LLMs" (local, demo, server, edge) sections that link out to vLLM, TGI, llama.cpp and others. It is a good map, but the links should be checked for currency (e.g., TGI). — [mlabonne/llm-course](https://github.com/mlabonne/llm-course)
- **Kurtic et al. on serving setup** [search]. The best quant format depends on the setup: W4A16 for low-concurrency/synchronous serving, W8A8 for high-concurrency continuous batching on vLLM. — [arXiv 2411.02355](https://arxiv.org/abs/2411.02355)
- **Official docs to read** [not verified this session; standard URLs]:
  - [Ollama: Importing a model (GGUF, Safetensors adapters, Modelfile)](https://docs.ollama.com/import)
  - [llama.cpp server README (llama-server, OpenAI-compatible, `--lora` hot adapters)](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
  - [SGLang docs](https://docs.sglang.ai/)
  - [LoRAX (Predibase) — multi-LoRA serving](https://github.com/predibase/lorax)
  - [LM Studio docs](https://lmstudio.ai/docs)

### Inferences
- Decision rule:
  - Ollama: simplest local use, one model, GGUF, the learner's current path.
  - llama-server: the same engine with more knobs (grammar or JSON-schema constrained output, `--lora` adapters applied at runtime to a GGUF base, KV-cache quant).
  - LM Studio: GUI exploration on Windows natively.
  - vLLM: many concurrent requests or many LoRA adapters on one base (HF safetensors base plus PEFT adapters; no GGUF needed).
  - SGLang: prefix-heavy or agentic workloads.
  - TGI: legacy only.
- Multi-LoRA is an alternative to "merge then GGUF". Keep one base model and swap adapters per request. With vLLM on an 8 GB card, a 4B BF16 base (about 8 GB of weights) will not fit. It would need an AWQ/GPTQ/FP8 base, or the llama.cpp `--lora` route.
- If cascade escalation relies on token logprobs: vLLM and llama-server expose them. Check Ollama's current logprob support before designing around it; it was not verified here.

### Gaps
- I did not fetch the Ollama, llama-server, SGLang, LoRAX or LM Studio docs this session; the URLs are standard but unconfirmed.
- I found no rigorous, well-documented 2025–2026 head-to-head throughput benchmark of Ollama vs llama-server vs vLLM on consumer GPUs. Blog benchmarks exist but are vendor- or single-run-based.
- LoRAX's current maintenance status after Predibase's acquisition (by Rubrik, 2025) is not verified.

## Cascades and routing between a small local model and a frontier model

### Takeaway
FrugalGPT (2023) established the cascade idea: try cheap models first and escalate when a learned scorer says the answer is unreliable. It reported up to 98% cost reduction at GPT-4-level quality on its benchmarks. RouteLLM (2024) showed pre-generation routers trained on preference data cut cost by 35–85% while keeping 95% of GPT-4 quality. 2026 work says the deciding factor is how well the confidence signal separates right from wrong answers. A cheap pre-generation router can beat a cascade because cascades always pay for the small model first.

### Cited Findings
- **Resource: Chen, Zaharia, Zou, "FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance"** (Stanford, arXiv May 2023; pre-2024 but foundational, not outdated conceptually) [fetched]. It defines three strategies: prompt adaptation, LLM approximation and LLM cascade. The cascade with a learned answer scorer matches GPT-4 with "up to 98% cost reduction", or gives +4% accuracy at equal cost. Level: intermediate. — [arXiv 2305.05176](https://arxiv.org/abs/2305.05176)
- **Resource: Ong et al., "RouteLLM: Learning to Route LLMs with Preference Data"** (LMSYS/UC Berkeley/Anyscale; arXiv June 2024, rev. Feb 2025; ICLR 2025) [fetched]. Routers decide before generation between a strong and a weak model, trained on Chatbot Arena preference data plus augmentation. Routers transfer when the model pair is swapped. — [arXiv 2406.18665](https://arxiv.org/abs/2406.18665)
- **Resource: LMSYS blog, "RouteLLM: An Open-Source Framework for Cost-Effective LLM Routing"** (1 July 2024) [fetched]. Router types: similarity-weighted ranking, matrix factorization, BERT classifier and causal-LLM classifier. Cost reductions vs GPT-4-only while keeping 95% of GPT-4 quality: MT Bench over 85%, MMLU 45%, GSM8K 35%. The matrix-factorization router hit 95% of GPT-4 quality with 26% of calls sent to GPT-4. Code: [lm-sys/RouteLLM](https://github.com/lm-sys/RouteLLM). Level: beginner–intermediate. — [LMSYS blog](https://lmsys.org/blog/2024-07-01-routellm/)
- **Resource: Moslem, "Dynamic Model Routing and Cascading for Efficient LLM Inference: A Survey"** (arXiv 2603.04445, 2026) [search]. It covers RL routing, uncertainty/confidence-based routing and sequential cascades. It notes that production systems combine a classifier router with threshold-based escalation. — [arXiv 2603.04445](https://arxiv.org/html/2603.04445)
- **Bouchard, "Is Escalation Worth It? On the Depth of LLM Cascades"** (arXiv 2605.06350; ICML 2026 listing) [search]. Gains from cascade depth depend on how well the confidence score discriminates. A lightweight pre-generation router can beat the best cascade policy on several datasets, because cascades pay the cheap model's cost first. — [arXiv 2605.06350](https://arxiv.org/abs/2605.06350); [ICML 2026](https://icml.cc/virtual/2026/75267)
- **Confidence signals in practice** [search]:
  - arXiv 2602.22090 (2026) escalates from the smallest model when "probability-of-truth" / "P(I know)" confidence is low, tested on LLaMA and Qwen. — [arXiv 2602.22090](https://arxiv.org/html/2602.22090v1)
  - A Khan Academy preprint (arXiv 2604.19781) finds that verbalized confidence from small models enables near-large-model accuracy at much lower cost, but confidence discrimination is the bottleneck. — [arXiv 2604.19781](https://arxiv.org/pdf/2604.19781)
- **Practitioner overview: "Routing LLM calls: predict the model, or verify the answer?"** (Stanford blog, shuhuiq) [search]. It frames the router-vs-cascade distinction and looks like a good readable entry point, but was not opened. — [Stanford blog](https://web.stanford.edu/~shuhuiq/blog/review-routing-cascades.html)

### Inferences
- For a fine-tuned extraction model, the cheapest escalation signals are:
  1. Token-level logprobs or mean/min probability over the generated fields.
  2. Structural validity (JSON-schema failure leads to escalation).
  3. Self-consistency across a few samples.
  4. Verbalized confidence, which is the weakest according to the 2026 papers.

  Calibrate the threshold on a held-out set by plotting accuracy against the escalation rate, as RouteLLM does with cost vs quality curves.
- **Where sources disagree:** FrugalGPT and cascade papers favour post-generation verification, while RouteLLM and Bouchard show pre-generation routing can be cheaper. With a local model, the small model's "cost" is mostly latency rather than money, which favours cascades more than in the API-only setting these papers assume. This is an inference, not a sourced finding.

### Gaps
- I found no source quantifying cascades where the small model is local (zero marginal cost) rather than a cheaper API.
- The 2026 arXiv papers were seen only via search; their headline numbers were not extracted.
- I found no well-documented cost/latency analysis with concrete local-GPU latency figures.

## Fine-tuning tooling comparison (TRL, PEFT, Unsloth, Axolotl, torchtune, LLaMA-Factory, Liger)

### Takeaway
On one consumer GPU, Unsloth is the consensus fastest and lowest-memory option, and now runs natively on Windows. TRL + PEFT (the learner's stack) is the reference API that the others wrap. Axolotl suits config-driven and multi-GPU work. LLaMA-Factory offers a web UI and can use Unsloth as a backend. Liger is a kernel layer, not a framework. torchtune is no longer actively developed, so a learner should skip it.

### Cited Findings
- **Resource: "Unsloth Requirements"** (Unsloth docs, now at unsloth.ai/docs; the old docs.unsloth.ai URL redirects) [fetched]. Minimum VRAM, QLoRA 4-bit vs LoRA 16-bit: 3B 3.5 GB vs 8 GB; 7B 5 GB vs 19 GB; 8B 6 GB vs 22 GB; 14B 8.5 GB vs 33 GB; 70B 41 GB vs 164 GB.
  - Windows: Unsloth Studio "works directly on Windows without WSL" (Python 3.11 up to but not including 3.14, plus VS Build Tools 2022).
  - WSL follows the Linux requirements: CUDA 12.4+ recommended, 12.8+ for Blackwell, which applies to the RTX 5060 Ti.

  Level: beginner. — [Unsloth Requirements](https://unsloth.ai/docs/get-started/beginner-start-here/unsloth-requirements)
- **Resource: Liger-Kernel README** (LinkedIn) [fetched]. Triton kernels claim +20% multi-GPU throughput and -60% memory (LLaMA-3-8B, 8×A100, FSDP). HF models run out of memory at 4K context vs 16K with Liger. Alignment-loss kernels (DPO/ORPO, etc.) claim up to 80% memory savings. Integrated with the HF Trainer, TRL SFTTrainer (since v0.10.1), Axolotl and LLaMA-Factory. Technical report: [arXiv 2410.10989](https://arxiv.org/pdf/2410.10989) (Oct 2024). Note: all benchmarks are on A100 multi-GPU, not consumer cards. — [linkedin/Liger-Kernel](https://github.com/linkedin/Liger-Kernel)
- **torchtune status** [search]. The torchtune README says the project is no longer actively maintained; development wound down in 2025 (see issue #2883, "The future of torchtune"). The last release listed by directories is v0.6.1 (7 April 2025). — [torchtune README](https://raw.githubusercontent.com/meta-pytorch/torchtune/main/README.md)
- **Comparisons** (third-party; treat as rough) [search]:
  - Unsloth is fastest on one GPU but has limited multi-GPU support. LLaMA-Factory has a beginner web UI and can use an Unsloth backend. Axolotl has the most comprehensive multi-GPU support but heavier YAML setup. — [MarkTechPost, "Unsloth vs Axolotl vs TRL vs LLaMA-Factory" (22 Jul 2026)](https://www.marktechpost.com/2026/07/22/unsloth-vs-axolotl-vs-trl-vs-llama-factory-a-fine-tuning-framework-comparison-on-speed-vram-and-multi-gpu/)
  - [Spheron blog: axolotl vs unsloth vs torchtune](https://www.spheron.network/blog/axolotl-vs-unsloth-vs-torchtune/)
  - Older but well-documented W&B report by Leonard Lin (augmxnt, 2024) on RTX 4090: torchtune vs axolotl vs unsloth. The search summary claims Unsloth was 23.4% faster than torch-compiled with 17.7% less memory; this was not verified on the page. — [W&B train-bench report](https://wandb.ai/augmxnt/train-bench/reports/torchtune-vs-axolotl-vs-unsloth-Trainer-Comparison--Vmlldzo4MzU3NTAx)
- **Official docs to read** [not verified this session]:
  - [TRL docs](https://huggingface.co/docs/trl)
  - [PEFT docs](https://huggingface.co/docs/peft)
  - [Axolotl docs](https://docs.axolotl.ai/)
  - [LLaMA-Factory GitHub](https://github.com/hiyouga/LLaMA-Factory)

### Inferences
- The learner's TRL + PEFT + Liger stack is a sound "learn the primitives" choice. Unsloth would likely fit larger models (e.g., an 8B with QLoRA at about 6 GB) or longer context on the same 8 GB card, and it has a built-in GGUF export that replaces the manual merge → convert → quantize steps.
- The Liger headline numbers come from 8×A100. Its benefit on a single 8 GB card is mostly memory (longer sequences), and the measured gain there is unknown.

### Gaps
- I found no rigorous benchmark on an 8 GB Blackwell consumer card (RTX 5060 Ti) for any of these frameworks.
- I did not verify the WSL2-specific gotchas (e.g., pinned memory and filesystem performance on /mnt/c) from a primary source.

## Best end-to-end courses and tutorials

### Takeaway
The best free spine is Maxime Labonne's "LLM Course" (GitHub; covers fine-tuning, quantization and deployment, with notebooks) plus the Hugging Face LLM Course chapter 11 (SFT/LoRA with TRL, which matches the learner's stack). The LLM Engineer's Handbook (Packt) is paid. The DeepLearning.AI "Finetuning Large Language Models" short course is introductory and dates from 2023.

### Cited Findings
- **Resource: "LLM Course" by Maxime Labonne** (GitHub, Apache-2.0, about 86k stars; no explicit last-updated date) [fetched]. It has three parts: Fundamentals, LLM Scientist (SFT with LoRA/QLoRA, preference alignment with DPO/GRPO/PPO, evaluation, quantization with GGUF/GPTQ/AWQ, merging) and LLM Engineer (running LLMs, RAG, agents, inference optimization, deployment, security). Colab notebooks include fine-tuning Llama 3.1 with Unsloth, ORPO, QLoRA, Axolotl, GGUF quantization, GPTQ, ExLlamaV2 and LLM AutoEval. Some notebooks date from 2023–2024 (e.g., Llama 2 and Mistral-7B), so expect API drift in TRL. Free. — [mlabonne/llm-course](https://github.com/mlabonne/llm-course)
- **Resource: "LLM Engineer's Handbook"** (Paul Iusztin & Maxime Labonne, Packt, 2024) [fetched: the course page links to it as paid; "The LLM course will always stay free"]. It covers an end-to-end LLM application build and deployment. Paywalled. — linked from [mlabonne/llm-course](https://github.com/mlabonne/llm-course)
- **Resource: Hugging Face LLM Course, Chapter 11** (Hugging Face, 2025) [search]. Chat templates, SFT with TRL's SFTTrainer, LoRA via PEFT, merging LoRA adapters, and evaluation. Free. Level: beginner–intermediate. It directly matches the learner's workflow. — [HF LLM Course ch. 11](https://huggingface.co/learn/llm-course/en/chapter11/1)
- **Resource: DeepLearning.AI "Finetuning Large Language Models"** (Sharon Zhou/Lamini, 2023) [search]. Intermediate level, 1h35m, 9 videos, 6 code examples. Covers why and when to fine-tune, instruction fine-tuning and data prep. It uses the Lamini platform and predates the current TRL/PEFT tooling, so treat it as a conceptual intro only. Pricing: free tier historically, with a graded assignment for PRO users. — [DeepLearning.AI course page](https://www.deeplearning.ai/short-courses/finetuning-large-language-models)
- **Unsloth notebooks and docs** [fetched: requirements page only]. The Unsloth docs hub at unsloth.ai/docs hosts the beginner guides and the free Colab/Kaggle notebook catalogue. — [Unsloth docs](https://unsloth.ai/docs/get-started/beginner-start-here/unsloth-requirements)

### Inferences
- Suggested order for this learner:
  1. HF LLM Course ch. 11 to formalize what they already did.
  2. The Labonne course quantization section and GGUF notebook.
  3. The llama.cpp perplexity README to evaluate their own quants.
  4. vLLM's LoRA docs for multi-adapter serving.
  5. The RouteLLM blog, then FrugalGPT, for cascades.
- The Handbook is the only paid item and is optional; the free course covers the same topic map.

### Gaps
- I did not verify whether DeepLearning.AI has a newer (2025–2026) fine-tuning short course; I found none in search.
- I did not verify Philipp Schmid's blog posts (e.g., "How to fine-tune open LLMs in 2025") this session, though they are commonly recommended.
- I did not confirm the exact HF LLM Course chapter 11 publication date or the Handbook's second-edition status.
