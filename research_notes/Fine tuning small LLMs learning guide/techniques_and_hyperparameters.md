# Fine-tuning techniques and hyperparameter practice for small open LLMs (1B–14B)

Research date: 2026-12-21. Learner context: QLoRA (4-bit, r=16, answer-only loss) on Qwen3-4B with TRL on an 8 GB GPU, then continued the same adapter on a smaller target-like dataset at a lower LR.

Verification legend: **[V]** = page fetched this session and content confirmed; **[S]** = seen in search results only (URL/title confirmed, content not read in full); **[K]** = canonical arXiv ID cited from prior knowledge, not fetched this session (writer should spot-check).

## Q1. Full fine-tuning vs LoRA vs QLoRA vs DoRA (and other PEFT variants)

### Takeaway
The 2025 consensus (Thinking Machines "LoRA Without Regret") is that LoRA applied to **all layers, especially MLP**, with an LR about **10x** the full-FT LR matches full fine-tuning on small-to-medium SFT datasets and on RL. It falls behind only when the dataset's information content exceeds adapter capacity, e.g. continued pretraining on billions of tokens (Biderman et al. 2024). QLoRA trades about 1/3 less memory for about 40% more time. DoRA is a drop-in improvement with no inference overhead.

### Resource list (core reading)

| # | Title | URL | Author / org | Date | Teaches | Level | Why read it |
|---|---|---|---|---|---|---|---|
| 1 | LoRA: Low-Rank Adaptation of Large Language Models | https://arxiv.org/abs/2106.09685 [K] | Hu et al. (Microsoft) | Jun 2021 (foundational, older) | The W + (α/r)·BA formulation, zero-init B, no inference latency after merge | Intermediate (paper) | The original method. Read sections 4 and 7. |
| 2 | QLoRA: Efficient Finetuning of Quantized LLMs | https://arxiv.org/abs/2305.14314 [V] | Dettmers, Pagnoni, Holtzman, Zettlemoyer | 23 May 2023 (foundational) | NF4 data type, double quantization, paged optimizers | Intermediate | Explains exactly what the learner's 4-bit setup does |
| 3 | DoRA: Weight-Decomposed Low-Rank Adaptation | https://arxiv.org/abs/2402.09353 [V] | Liu et al. (NVIDIA / HKUST) | Feb 2024, ICML 2024 Oral | Splits weight into magnitude and direction, applies LoRA to direction | Intermediate | The most-cited LoRA successor. One flag (`use_dora=True`) in PEFT. |
| 4 | LoRA Learns Less and Forgets Less | https://arxiv.org/abs/2405.09673 [V] | Biderman, Portes, ... Frankle, Blakeney, Cunningham (Databricks/Mosaic + Columbia) | May 2024; TMLR Aug 2024 | LoRA vs full FT on code and math, for both IFT and CPT. Forgetting, rank of updates. | Intermediate–advanced | The key paper on the learning/forgetting trade-off. Ends with best practices. |
| 5 | LoRA Without Regret | https://thinkingmachines.ai/blog/lora/ [V] | John Schulman et al., Thinking Machines Lab ("Connectionism" blog) | 29 Sep 2025 | When LoRA equals full FT: LR ratio, layer choice, batch size, RL at rank 1, capacity | Intermediate | The most practical and current LoRA guidance. Reconciles #4 with practice. Free. |
| 6 | Practical Tips for Finetuning LLMs Using LoRA | https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms [V] | Sebastian Raschka (Ahead of AI) | 19 Nov 2023 | Hundreds of controlled LoRA/QLoRA experiments on a 7B model | Beginner–intermediate | Concrete ablations with memory and time numbers. Free. |
| 7 | Improving LoRA: Implementing DoRA from Scratch | https://magazine.sebastianraschka.com/p/lora-and-dora-from-scratch [S] | Sebastian Raschka | Feb 2024 | PyTorch implementation of LoRA and DoRA layers | Intermediate (code) | Builds intuition by coding it yourself |
| 8 | How to fine-tune open LLMs in 2025 with Hugging Face | https://www.philschmid.de/fine-tune-llms-in-2025 [V] | Philipp Schmid | 20 Dec 2024 | End-to-end TRL recipe: QLoRA vs Spectrum, packing, Liger, DeepSpeed, eval harness | Intermediate | A complete modern pipeline with real hyperparameters |
| 9 | Efficient Fine-Tuning with LoRA: A Guide to Optimal Parameter Selection for LLMs | https://www.databricks.com/blog/efficient-fine-tuning-lora-guide-llms [S] | Avinash Sooriyarachchi (Databricks) | 30 Aug 2023 | QLoRA parameter sweeps (r, alpha, target modules) on a 5k subset | Beginner | Older but readable. Specific values not verified. |
| — | LoRA insights (Lightning AI) | https://lightning.ai/pages/community/lora-insights/ [unverified] | Sebastian Raschka (Lightning AI) | 2023 | Appears to be the same experiment series as #6 | — | The URL now redirects (302 to platform.lightning.ai) and did not render. **Prefer #6**, which is the same author's free, stable version. |

Other PEFT variants worth naming (papers not fetched this session):
- rsLoRA, https://arxiv.org/abs/2312.03732 [K]: scales by α/√r instead of α/r. Exposed as `use_rslora`. The Unsloth guide [V] describes it as optional ("scales alpha by 1/sqrt(r) instead of 1/r").
- LoRA+, https://arxiv.org/abs/2402.12354 [K]: uses a higher LR for B than for A. Thinking Machines [V] could not beat standard defaults and says LoRA+ is a different point in the same 2-D hyperparameter space.
- Spectrum: trains only high-SNR layers. Schmid [V] shows it beating QLoRA by about 4 points on GSM8K.

### Cited Findings
- QLoRA introduces NF4, double quantization and paged optimizers. It fine-tunes a 65B model on one 48 GB GPU. Its Guanaco models reach 99.3% of ChatGPT on the Vicuna benchmark after about 24 h on one GPU. The authors trained more than 1,000 models across 8 instruction datasets. — [QLoRA arXiv](https://arxiv.org/abs/2305.14314)
- In Raschka's ablations, QLoRA cut memory from 21.33 GB to 14.18 GB (−33%) but raised training time from 1.85 h to 2.79 h (+39%). — [Raschka, Practical Tips](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms)
- Full FT of a 7B model needed at least 2 GPUs (36.66 GB each, 3.5 h) and scored worse than the best LoRA run in Raschka's setup, likely from overfitting or untuned hyperparameters. — [Raschka](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms)
- Unsloth: QLoRA reduces VRAM about 4x vs 16-bit LoRA. 16-bit LoRA is "slightly faster and slightly more accurate". — [Unsloth LoRA Hyperparameters Guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide)
- DoRA splits each weight into magnitude and direction and applies LoRA to the direction. It "consistently outperforms LoRA" on LLaMA, LLaVA and VL-BART tasks, with no extra inference overhead. — [DoRA arXiv](https://arxiv.org/abs/2402.09353)
- "LoRA Learns Less and Forgets Less": in standard low-rank settings LoRA "substantially underperforms" full FT on code and math. This holds for both IFT (about 100K pairs) and CPT (20B tokens). LoRA forgets less than weight decay or dropout as regularizers, keeps generations more diverse, and full FT learns perturbations with rank 10–100x higher than typical LoRA. — [Biderman et al.](https://arxiv.org/abs/2405.09673)
- "LoRA Without Regret": on small-to-medium SFT datasets (Tulu3, OpenThoughts3), LoRA performs the same as full FT. Low-rank LoRA falls off the curve only once it runs out of capacity. LoRA uses slightly more than 2/3 of full FT's FLOPs per step. — [Thinking Machines](https://thinkingmachines.ai/blog/lora/)
- Layer choice: attention-only LoRA underperforms MLP-only, and adding attention to MLP adds nothing. Attention-only at r=256 (0.25B params) loses to MLP-only at r=128 (0.24B params) on Llama-3.1-8B. — [Thinking Machines](https://thinkingmachines.ai/blog/lora/)
- Applying LoRA to all layers raised trainable params from 4.19M to 20.28M and memory from 14.18 GB to 16.62 GB, and "noticeably" improved results. — [Raschka](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms)
- LoRA tolerates large batches worse than full FT, and higher rank does not close this gap. — [Thinking Machines](https://thinkingmachines.ai/blog/lora/)
- Spectrum (30% of layers by SNR, 1 epoch) scored 58% on GSM8K vs about 54% for QLoRA on Llama-3.1-8B (21 vs 18 min on 8x L4). The post's own eval section later reports 54% for Spectrum, an internal inconsistency. — [Schmid 2025](https://www.philschmid.de/fine-tune-llms-in-2025)

### Inferences
- **Disagreement to teach explicitly:** Biderman et al. (2024) say LoRA "substantially underperforms" full FT. Thinking Machines (2025) says LoRA "performs the same". The two are reconcilable. Biderman used typical low ranks, often attention-focused configs, and large data (20B-token CPT). Thinking Machines tuned the LR separately for LoRA (about 10x) and used all layers. The lesson: LoRA's gap is mostly about capacity and configuration, and shows up mainly at CPT-scale data.
- For the learner's 8 GB / 4B setup, QLoRA is the right default. Full FT of 4B (about 16 GB of bf16 weights plus optimizer states) will not fit. DoRA is the cheapest "try next" variant, but expect slower training.

### Gaps
- I did not verify DoRA's numeric gains, or DoRA+QLoRA speed overhead, from a primary source.
- The Lightning AI "LoRA insights" page did not render, so its date and content are unverified.
- The Databricks post's specific recommended values were not retrieved.

## Q2. SFT vs continued pretraining vs preference tuning (DPO, ORPO, KTO, GRPO/RL)

### Takeaway
SFT teaches format and behaviour from prompt→answer pairs, and is what most business extraction and classification tasks need. Continued pretraining (CPT) on raw domain text adds vocabulary and knowledge, but needs far more data and is where LoRA is weakest. Preference tuning (DPO/KTO/ORPO) shapes choices between acceptable outputs. RL with verifiable rewards (GRPO) improves tasks with a checkable answer and needs very little adapter capacity.

### Resource list

| Title | URL | Author / org | Date | Teaches | Level | Why |
|---|---|---|---|---|---|---|
| TRL SFT Trainer docs | https://huggingface.co/docs/trl/main/en/sft_trainer [V] | Hugging Face | living doc (checked Dec 2026) | SFT loss, prompt-completion vs conversational formats, `assistant_only_loss`, `completion_only_loss`, packing, PEFT, continuing a PeftModel | Beginner–intermediate | The exact tool the learner used. Defaults are listed. |
| HF LLM Course, "Supervised Fine-Tuning" chapter (Chat Templates, SFT, LoRA, Evaluation) | https://huggingface.co/learn/llm-course/chapter11/1 [V] | Hugging Face | 2025 | Chat templates, SFT, LoRA, evaluation | Beginner | Free structured course. Chapter 12 covers GRPO/reasoning (linked from Labonne as https://huggingface.co/learn/llm-course/en/chapter12/5). |
| LLM Course (GitHub) | https://github.com/mlabonne/llm-course [V] | Maxime Labonne | continuously updated | Roadmap: post-training datasets, SFT (rank 16–128, alpha 1–2x rank), preference alignment (DPO, GRPO, PPO), with curated links | Beginner→advanced | Best free curriculum map. Use it as the textbook skeleton. |
| Fine-tune Llama 3 with ORPO | https://mlabonne.github.io/blog/posts/2024-04-19_Fine_tune_Llama_3_with_ORPO.html [S, linked from course] | Maxime Labonne | 19 Apr 2024 | ORPO: single-stage SFT plus preference | Intermediate | Hands-on ORPO |
| Fine-tune Mistral-7b with DPO | https://mlabonne.github.io/blog/posts/Fine_tune_Mistral_7b_with_DPO.html [S, linked] | Maxime Labonne | 2024 | DPO walkthrough | Intermediate | Hands-on DPO |
| Preference Tuning LLMs with Direct Preference Optimization Methods | https://huggingface.co/blog/pref-tuning [V] | Rasul, Beeching, Tunstall, von Werra, Sanseviero (HF) | 18 Jan 2024 | Empirical DPO vs IPO vs KTO, beta sweeps | Intermediate | Real beta numbers. Shows hyperparameters are model-specific. |
| LLM Training: RLHF and Its Alternatives | https://magazine.sebastianraschka.com/p/llm-training-rlhf-and-its-alternatives [S, linked from course] | Sebastian Raschka | 2023 | RLHF pipeline vs DPO and others | Beginner–intermediate | Conceptual overview |
| Illustrating RLHF | https://huggingface.co/blog/rlhf [S, linked] | Hugging Face | 2022 (older) | RLHF basics | Beginner | Background |
| DPO paper: Direct Preference Optimization | https://arxiv.org/abs/2305.18290 [K] | Rafailov et al. | May 2023 | Preference learning without a reward model | Advanced | Foundational |
| ORPO: Monolithic Preference Optimization without Reference Model | https://arxiv.org/abs/2403.07691 [K] | Hong, Lee, Thorne | Mar 2024 | Combines SFT and preference in one loss, no reference model | Advanced | Memory-friendly on small GPUs (no reference model) |
| KTO: Model Alignment as Prospect Theoretic Optimization | https://arxiv.org/abs/2402.01306 [K] | Ethayarajh et al. | Feb 2024 | Learns from unpaired good/bad labels | Advanced | Fits business thumbs-up/down data |
| DeepSeekMath (introduces GRPO) | https://arxiv.org/abs/2402.03300 [K] | Shao et al. (DeepSeek) | Feb 2024 | GRPO: PPO without a critic, using group-relative advantages | Advanced | Origin of GRPO |
| Unsloth Continued Pretraining docs | https://unsloth.ai/docs/basics/continued-pretraining [S] and blog https://unsloth.ai/blog/contpretraining [S] | Unsloth | Jun 2024 (blog) | CPT with LoRA: train `embed_tokens` and `lm_head`, decoupled embedding LR | Intermediate | Practical CPT recipe |
| Don't Stop Pretraining | https://arxiv.org/abs/2004.10964 [K] | Gururangan et al. | 2020 (foundational, older) | Domain- and task-adaptive pretraining | Intermediate | The original case for domain adaptation |

### Cited Findings
- The SFT loss is token-level cross-entropy over non-masked tokens. For prompt-completion datasets, TRL computes loss on the completion only by default (`completion_only_loss=None`, which becomes True). `assistant_only_loss=True` needs `{% generation %}` tags, which TRL auto-patches for Qwen3. — [TRL SFT docs](https://huggingface.co/docs/trl/main/en/sft_trainer)
- Unsloth says training on completions only "can add about 1% accuracy". — [Unsloth guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide)
- Schmid says to fine-tune only after checking prompting and existing models. Valid reasons include consistent task performance, output style and format control, domain terminology, reducing hallucinations, latency via smaller specialized models, and enforcing guidelines. — [Schmid 2025](https://www.philschmid.de/fine-tune-llms-in-2025)
- HF's preference-tuning study (Zephyr-7B, OpenHermes-2.5-Mistral-7B, MT-Bench) found the best beta was 0.01 for all methods on Zephyr. On OpenHermes it was 0.6 for DPO, 0.3 for KTO and 0.01 for IPO. They conclude DPO is most robust, and KTO is attractive because it needs no paired data. An addendum notes the IPO implementation was buggy and that after the fix IPO roughly matched DPO, so the post's body and summary are partly inconsistent. — [HF pref-tuning blog](https://huggingface.co/blog/pref-tuning)
- Unsloth recommends LR 5e-6 for RL methods (DPO, GRPO) vs 2e-4 for LoRA SFT. — [Unsloth guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide)
- In RL, LoRA matches full FT even at rank 1, because policy-gradient RL absorbs about 1 bit per episode. Rank-1 LoRA on Llama-3.1-8B has about 3M params vs about 320k bits of information in their MATH run. — [Thinking Machines](https://thinkingmachines.ai/blog/lora/)
- CPT with LoRA: add `lm_head` and `embed_tokens` to the targets. The example uses LR 5e-5 with `embedding_learning_rate` 5e-6 (2–10x smaller). — [Unsloth CPT docs](https://unsloth.ai/docs/basics/continued-pretraining) (search snippet); contradicted in direction by [RedWhale arXiv 2408.11294](https://arxiv.org/pdf/2408.11294), which used a *higher* LR for newly initialized embeddings (setups differ).
- LoRA underperforms most clearly in CPT (20B tokens). — [Biderman et al.](https://arxiv.org/abs/2405.09673)
- Labonne's course has a "Preference alignment" module covering rejection sampling, DPO, reward models, GRPO and PPO, and says "Always prioritize data quality over parameter optimization." — [mlabonne/llm-course](https://github.com/mlabonne/llm-course)

### Inferences
- For a business document-extraction task (the learner's case), SFT with answer-only loss is the primary tool. CPT is worth it only with a large unlabeled domain corpus and a vocabulary gap. DPO or KTO help when there are graded or preferred outputs (e.g. human corrections). GRPO fits when outputs can be scored automatically (e.g. exact-match fields), and rank can stay low there.
- ORPO and KTO avoid either a reference model or paired data, which suits an 8 GB GPU and business feedback data.

### Gaps
- DPO, ORPO, KTO and DeepSeekMath abstracts were not fetched this session. IDs are from prior knowledge.
- I did not fetch a dedicated current TRL GRPO page or HF course chapter 12, so GRPO hyperparameter numbers are missing.

## Q3. Distillation from larger models

### Takeaway
Two flavours. **Offline / sequence-level distillation** means a teacher generates labels or rationales, then you run ordinary SFT on them. This is most common, and works with any API teacher. **Logit / on-policy distillation** (GKD) matches the teacher's token distribution on the student's own samples. It needs teacher logits, so the teacher must share the tokenizer and be locally runnable.

### Resource list

| Title | URL | Author / org | Date | Teaches | Level | Why |
|---|---|---|---|---|---|---|
| TRL GKD Trainer docs | https://huggingface.co/docs/trl/main/en/gkd_trainer [V] | Hugging Face (Rasul, Tunstall) | living doc | On-policy distillation, generalized JSD, `lmbda`, `beta`, `seq_kd` | Intermediate | Runnable implementation and clear knob explanations |
| On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes (GKD) | https://huggingface.co/papers/2306.13649 (arXiv 2306.13649) [V via TRL docs] | Agarwal et al. (Google DeepMind) | Jun 2023 | Train–inference mismatch, on-policy KD | Advanced | The theory behind the TRL trainer |
| Distilling Step-by-Step! | https://arxiv.org/abs/2305.02301 [K] | Hsieh et al. (Google) | May 2023 | Using teacher rationales as extra supervision lets small models beat larger ones with less data | Intermediate | Classic teacher-label distillation for small models |
| Labonne LLM course, "Post-training datasets" section (synthetic data, distilabel, rejection sampling) | https://github.com/mlabonne/llm-course [V] | Maxime Labonne | ongoing | Generating and filtering teacher data | Beginner–intermediate | Practical synthetic data pipeline. Links Argilla distilabel. |

### Cited Findings
- GKD trains the student on its own generated sequences with teacher feedback, fixing the train–inference distribution mismatch. Divergence is generalized JSD: `beta`=0 means forward KL, 1 means reverse KL. `lmbda` is the fraction of on-policy student data (0 = supervised, 1 = fully on-policy). `seq_kd=True` means SFT on teacher-generated outputs. Defaults: lmbda 0.5, beta 0.5, temperature 0.9, max_new_tokens 128. The authors found higher on-policy fractions work better, and the optimal beta is task-dependent. — [TRL GKD docs](https://huggingface.co/docs/trl/main/en/gkd_trainer)
- The TRL GKD trainer is under `trl.experimental`. — [TRL GKD docs](https://huggingface.co/docs/trl/main/en/gkd_trainer)
- Labonne's course lists synthetic data generation, data enhancement (rejection sampling, CoT, personas) and quality filtering (dedup, decontamination, reward models) as core post-training data skills, and points to distilabel, NeMo-Curator and Semhash. It does not have a distillation section as such. — [mlabonne/llm-course](https://github.com/mlabonne/llm-course)

### Inferences
- For the learner, the practical route is offline distillation: a large teacher labels unlabeled target-like docs, then QLoRA SFT. GKD needs a same-tokenizer teacher (e.g. Qwen3-14B/32B teaching Qwen3-4B), which won't fit alongside the student on 8 GB.
- This project's data rules (from user memory) forbid sending DocILE content to external APIs. Any teacher-labelling of DocILE data would have to use a local teacher.

### Gaps
- I found no vetted 2024–2026 practitioner guide dedicated to teacher-label distillation for small models. Distilling Step-by-Step was not fetched.
- I did not verify Thinking Machines' "On-Policy Distillation" post (if it exists, late 2025). Worth a check.

## Q4. Multi-stage / sequential fine-tuning, continuing an adapter, catastrophic forgetting

### Takeaway
Continuing a LoRA adapter on a second dataset is officially supported in TRL: load the `PeftModel` with `is_trainable=True` and pass it without `peft_config`. Forgetting is real at 1B–7B scale. The main mitigations are LoRA itself (forgets less than full FT), a lower LR and fewer steps in stage 2, **replaying a slice of stage-1 data**, and evaluating on both the stage-1 and stage-2 eval sets after each stage.

### Resource list

| Title | URL | Author / org | Date | Teaches | Level | Why |
|---|---|---|---|---|---|---|
| An Empirical Study of Catastrophic Forgetting in LLMs During Continual Fine-tuning | https://arxiv.org/abs/2308.08747 [V] | Luo, Yang, Meng, Li, Zhou, Zhang | Aug 2023; v5 Jan 2025 | Measuring forgetting of domain knowledge, reasoning and reading comprehension in 1B–7B models | Intermediate | Directly in the learner's model-size range |
| LoRA Learns Less and Forgets Less | https://arxiv.org/abs/2405.09673 [V] | Biderman et al. | 2024 | Forgetting is lower for LoRA. Measure source-domain retention. | Intermediate | Gives the forgetting measurement method |
| TRL SFT docs, "Train adapters with PEFT" (continue a PeftModel) | https://huggingface.co/docs/trl/main/en/sft_trainer [V] | HF | living | `AutoPeftModelForCausalLM.from_pretrained(..., is_trainable=True)` | Beginner | Exactly the learner's stage-2 workflow |
| Unsloth guide, overfitting section (alpha scaling and weight averaging) | https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide [V] | Unsloth | undated | Post-hoc fixes: scale alpha by 0.5, average with base | Beginner | Cheap forgetting and overfit knobs |

### Cited Findings
- Catastrophic forgetting is "generally observed" in LLMs from 1B to 7B during continual instruction tuning, and gets more severe with scale in that range. Decoder-only BLOOMZ forgets less than encoder-decoder mT0. General instruction tuning beforehand helps reduce later forgetting. — [Luo et al.](https://arxiv.org/abs/2308.08747)
- LoRA reduces forgetting more than weight decay or dropout, and preserves out-of-domain performance better than full FT. — [Biderman et al.](https://arxiv.org/abs/2405.09673)
- To continue training an adapter: load it with `AutoPeftModelForCausalLM.from_pretrained(path, is_trainable=True)` and pass it to `SFTTrainer` without `peft_config`. — [TRL SFT docs](https://huggingface.co/docs/trl/main/en/sft_trainer)
- Raschka saw arithmetic ability drop after LoRA on Alpaca, which has no arithmetic examples. Advice: include examples of every task you care about. — [Raschka](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms)
- Recent preprints report that "even minimal replay significantly stabilizes" LoRA continual learning. Adaptive replay scheduling (MSSR, arXiv 2603.09892) and LoRA variants (SECURA 2502.18168, I-LoRA) are active research. A Dec 2025 study (arXiv 2512.18934) examines how FP16/INT8/INT4 quantization and replay buffer size interact with forgetting in LLaMA-3.1-8B + LoRA. — [arXiv 2603.09892](https://arxiv.org/html/2603.09892v1), [arXiv 2502.18168](https://arxiv.org/pdf/2502.18168v3), [arXiv 2512.18934](https://arxiv.org/pdf/2512.18934.pdf) (search snippets only; single-study preprints)
- Post-hoc mitigation: scale LoRA alpha by about 0.5 at inference, or average the weights with the base model. — [Unsloth guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide)

### Inferences
- Detection protocol for the learner: keep a frozen eval set from stage 1 (DocILE-like) and one from stage 2 (target-like). Score base, after stage 1 and after stage 2 on both, plus a small general-capability probe. A drop on stage-1 eval after stage 2 is forgetting. Gains on stage 2 with stable stage 1 is successful specialization.
- Mitigations, in order of cost: lower LR or fewer steps in stage 2 (what the learner did), mix 10–30% stage-1 data into stage 2 (replay, ratio is a judgment call and not sourced), use separate adapters per stage, or merge stage-1 into the base and then train a fresh adapter.

### Gaps
- I found no authoritative practitioner guide with a numeric recommendation for stage-2 LR ratio or replay fraction. Treat any specific number as an experiment, not a rule.
- I did not read the full text of the 2025–2026 replay preprints.

## Q5. Hyperparameters and the iterative experiment loop

### Takeaway
Start from the well-attested defaults: LoRA/QLoRA LR about 2e-4 (about 10x the full-FT LR), r=16–32, alpha = r or 2r, all linear layers, 1–3 epochs, effective batch 8–16, warmup 5–10%, cosine or linear schedule, weight decay 0–0.01. Then change one thing at a time based on train vs eval loss and an error analysis of actual outputs.

### Rules of thumb (with sources)

| Knob | Recommendation | Source |
|---|---|---|
| LR (LoRA/QLoRA SFT) | 2e-4 start; range 2e-4 → 5e-6 | [Unsloth](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide) |
| LR (LoRA SFT, TRL tip) | ≈1e-4 for adapters (TRL's SFTConfig default of 2e-5 is meant for full FT) | [TRL SFT docs](https://huggingface.co/docs/trl/main/en/sft_trainer) |
| LR ratio LoRA:full FT | about 10x (fit across 14 Llama/Qwen models: 9.8x); about 15x for runs under ~100 steps (anecdotal) | [Thinking Machines](https://thinkingmachines.ai/blog/lora/) |
| LR vs rank | Optimal LR changes by less than 2x from r=4 to r=512 (with α/r scaling) | [Thinking Machines](https://thinkingmachines.ai/blog/lora/) |
| LR (DPO/GRPO) | 5e-6 | [Unsloth](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide) |
| LR (CPT with LoRA) | 5e-5 body; embeddings 5e-6 (2–10x lower) | [Unsloth CPT docs](https://unsloth.ai/docs/basics/continued-pretraining) (snippet) |
| Rank r | 16 or 32 (options 8–128) | [Unsloth](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide) |
| Rank r | typically 16–128 | [Labonne](https://github.com/mlabonne/llm-course) |
| Rank in RL | rank 1 can suffice | [Thinking Machines](https://thinkingmachines.ai/blog/lora/) |
| Alpha | = r or 2r | [Unsloth](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide); [Labonne](https://github.com/mlabonne/llm-course) |
| Alpha | 2r good at r=8, but at r=256 alpha=128 (0.5x) beat alpha=512 | [Raschka](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms) |
| Alpha | fixed α=32 regardless of r (standard 1/r parametrization) | [Thinking Machines](https://thinkingmachines.ai/blog/lora/) |
| Alpha (recipe) | r=16, α=16 | [Schmid](https://www.philschmid.de/fine-tune-llms-in-2025) |
| Target modules | all linear: q,k,v,o,gate,up,down | [Unsloth](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide); [Schmid](https://www.philschmid.de/fine-tune-llms-in-2025) ("all-linear"); [Thinking Machines](https://thinkingmachines.ai/blog/lora/) (MLP essential) |
| Epochs | 1–3; >3 gives diminishing returns and overfitting | [Unsloth](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide) |
| Epochs | 2 epochs hurt vs 1 on Alpaca (50k) and LIMA (1k) | [Raschka](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms) |
| Epochs | Spectrum 3 epochs (60%) > 1 epoch (58%) on GSM8K | [Schmid](https://www.philschmid.de/fine-tune-llms-in-2025) |
| Batch | per-device 2 × grad-accum 8 = 16 effective; range 4–16 | [Unsloth](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide) |
| Batch | LoRA penalized more than full FT at large batch; prefer smaller | [Thinking Machines](https://thinkingmachines.ai/blog/lora/) |
| Batch (recipe) | 8 × 2 = 16 | [Schmid](https://www.philschmid.de/fine-tune-llms-in-2025) |
| Warmup | 5–10% of steps | [Unsloth](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide); Schmid uses ratio 0.1 |
| Scheduler | linear or cosine (Unsloth); constant (Schmid recipe); cosine matters for SGD, little for AdamW (Raschka) | as cited |
| Weight decay | 0.01 (up to 0.1) | [Unsloth](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide) |
| LoRA dropout | 0 to 0.1 | [Unsloth](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide) |
| Seq length / packing | max_length 1024 (TRL default); packing on (default strategy "bfd", best-fit decreasing) | [TRL SFT docs](https://huggingface.co/docs/trl/main/en/sft_trainer); [Schmid](https://www.philschmid.de/fine-tune-llms-in-2025) |
| Data quality | 1k LIMA matched or beat 50k Alpaca at r=256 | [Raschka](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms) |
| Optimizer | AdamW vs SGD: negligible memory difference at r=8 (14.18 vs 14.15 GB); matters at r=256 (17.86 vs 14.46 GB) | [Raschka](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms) |

TRL SFTConfig defaults worth knowing (TRL main docs, Dec 2026): learning_rate 2e-5, num_train_epochs 3, per_device_train_batch_size 8, linear scheduler, warmup 0, weight_decay 0, max_grad_norm 1.0, gradient_checkpointing True, bf16 True, max_length 1024, packing False, packing_strategy "bfd", loss_type "nll" (a "dft" alternative exists). — [TRL SFT docs](https://huggingface.co/docs/trl/main/en/sft_trainer). **Note:** the 2e-5 default is about 10x too low for LoRA, per TRL's own tip and Thinking Machines.

### Diagnosing from loss curves (the loop)
- Overfitting sign: training loss below about 0.2. Fixes: lower LR, cut epochs to 1–3, raise weight decay (0.01–0.1), raise LoRA dropout (0.1), larger effective batch, more or better data, early stopping on eval loss, alpha ×0.5 post-hoc, average with base. — [Unsloth](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide)
- Underfitting fixes: raise LR for short runs (or lower it for long ones), add epochs while watching validation loss, increase rank and alpha, use more relevant data, use batch size 1 for more aggressive updates. — [Unsloth](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide)
- TRL logs `loss`, `entropy`, `mean_token_accuracy`, `grad_norm` and `learning_rate`. Watch grad_norm spikes for instability and entropy collapse for overconfidence. — [TRL SFT docs](https://huggingface.co/docs/trl/main/en/sft_trainer)
- Labonne lists monitoring loss curves and gradient norms as core SFT skills. — [mlabonne/llm-course](https://github.com/mlabonne/llm-course)
- LoRA learning curves are nearly identical across ranks early in training. A low-rank run diverging later (plateauing above the high-rank curve) signals a capacity limit, so raise r. — [Thinking Machines](https://thinkingmachines.ai/blog/lora/)
- Runs are very consistent across seeds, so differences of a point or two between configs may be real. Still verify with repeats. — [Raschka](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms)
- Schmid's loop: decide fine-tune vs prompt, then run a QLoRA baseline, try an alternative method (Spectrum), and evaluate with lm-eval-harness on a held-out benchmark. — [Schmid](https://www.philschmid.de/fine-tune-llms-in-2025)

### Where sources disagree
1. **Alpha:** α=2r (Unsloth, Labonne, Raschka at r=8) vs α=r (Schmid; Unsloth also allows it) vs fixed α=32 (Thinking Machines) vs α=0.5r being best at high rank (Raschka). These are not contradictory once you see that α/r and LR are coupled. Changing α is effectively changing the LR. (Thinking Machines: variants are "different points in the same two-dimensional hyperparameter space".)
2. **Epochs:** Raschka found >1 epoch hurt, Unsloth says 1–3, Schmid's 3 epochs helped. The right answer depends on dataset size and quality. Small, high-quality sets tolerate more epochs, and early stopping on eval loss settles it.
3. **LoRA ≈ full FT?** Biderman (no, it learns less) vs Thinking Machines (yes, with the right LR, all layers and enough capacity). See Q1.
4. **Embedding LR in CPT:** lower (Unsloth) vs higher for newly initialized tokens (RedWhale).
5. **Default LR:** TRL SFTConfig default 2e-5 (full-FT oriented) vs TRL tip 1e-4 vs Unsloth and Schmid 2e-4 for LoRA.
6. **Batch size:** Unsloth says increase batch to fight overfitting, while Thinking Machines shows LoRA is penalized at large batch. These operate at different scales (16 vs hundreds or thousands), but are worth flagging.

### Inferences
- The learner's r=16, answer-only, QLoRA setup matches mainstream defaults. A sensible next-experiment sequence is: (1) confirm all-linear targets, especially MLP; (2) LR sweep around 1e-4 / 2e-4 / 4e-4; (3) r=32 if eval loss plateaus while train loss keeps falling slowly; (4) epochs chosen by eval-loss early stopping; (5) only then try DoRA or a larger rank.
- With an 8 GB GPU, packing plus max_length sized to the 95th-percentile example length is the main throughput lever.

### Gaps
- No source gave a principled loss target for extraction or answer-only tasks beyond Unsloth's "<0.2 suggests overfitting" heuristic. That threshold depends on the task and loss masking, so treat it with caution.
- The Lightning AI "LoRA insights" article and Databricks numbers were not verified (see Q1).
- I found no authoritative source on choosing max_length or packing effects on answer-only loss quality. TRL documents the mechanics only.
