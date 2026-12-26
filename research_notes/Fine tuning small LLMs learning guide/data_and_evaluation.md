# Training Data and Evaluation Practice for Fine-Tuning Small LLMs on Business Tasks

Scope: building fine-tuning datasets (size, synthetic data, labeling, label noise) and evaluating fine-tuned models honestly (splits, leakage, loss vs task metrics, statistics, error analysis). Each URL below was fetched during this research and checked against the description, unless marked "NOT FETCHED". Today: 2026-12-21.

## Resource catalog (vetted)

| # | Exact title | URL | Author / org | Date | Teaches | Level | Why read | Cost |
|---|---|---|---|---|---|---|---|---|
| 1 | AI Evals: Everything You Need to Know (the evals FAQ) | https://hamel.dev/blog/posts/evals-faq/ | Hamel Husain and Shreya Shankar | Published 2026-09-18, modified 2026-11-28 (as shown on page) | Error analysis, binary pass/fail labels, LLM judges, train/dev/test splits for judges, review cadence | Beginner to intermediate | The most concrete numeric rules on looking at data and on validating judges | Free |
| 2 | Your AI Product Needs Evals | https://hamel.dev/blog/posts/evals/ | Hamel Husain | 2024-03-29 | Three levels of evals (unit tests, human/model eval, A/B); reusing eval infrastructure to synthesize, filter and curate fine-tuning data | Beginner | Shows how evals and fine-tuning data share one pipeline | Free |
| 3 | Who Validates the Validators? Aligning LLM-Assisted Evaluation of LLM Outputs with Human Preferences | https://arxiv.org/abs/2404.12272 | Shreya Shankar, J.D. Zamfirescu-Pereira, Björn Hartmann, Aditya G. Parameswaran, Ian Arawjo | 2024-04-18 | "Criteria drift": you can't fully define grading criteria before seeing outputs | Intermediate (research paper, readable) | Explains why rubrics and labels must change as you review data | Free |
| 4 | Task-Specific LLM Evals that Do & Don't Work | https://eugeneyan.com/writing/evals | Eugene Yan | 2024 (not checked: confirmed through search results only, full page not fetched) | Evals for classification/extraction (ROC/PR, class distributions), summarization, translation; why n-gram/embedding-similarity evals fail | Intermediate | Most directly relevant to extraction/classification | Free |
| 5 | Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations | https://arxiv.org/abs/2411.00640 (HTML: https://arxiv.org/html/2411.00640) | Evan Miller (Anthropic) | 2024-11-01 | Standard errors, clustered SEs, paired differences, power analysis for evals | Intermediate (needs basic stats) | The standard reference for comparing two models on the same test set | Free |
| 6 | 12. Common pitfalls and recommended practices (Data leakage section) | https://scikit-learn.org/stable/common_pitfalls.html | scikit-learn | Living doc (v1.10.0 at fetch time) | Never fit on test data; split before preprocessing; pipelines | Beginner | Short and concrete, with a demonstration that leakage inflates accuracy | Free |
| 7 | 3.1 Cross-validation, section 3.1.2.4 "Cross-validation iterators for grouped data" and 3.1.2.6 "Cross-validation of time series data" | https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data | scikit-learn | Living doc | GroupKFold, StratifiedGroupKFold, LeaveOneGroupOut, GroupShuffleSplit, TimeSeriesSplit | Beginner | The direct fix for the learner's vendor-name test leak | Free |
| 8 | Leakage and the Reproducibility Crisis in ML-based Science | https://reproducible.cs.princeton.edu/ (paper: arXiv 2207.07048) | Sayash Kapoor and Arvind Narayanan (Princeton) | Patterns, 2023 (FOUNDATIONAL, pre-2024); site table updated May 2024 | Taxonomy of 8 leakage types | Intermediate | Shows leakage is widespread: 41 papers across 30 fields found errors that affect 648 papers | Free |
| 9 | LIMA: Less Is More for Alignment | https://arxiv.org/abs/2305.11206 | Zhou, Liu, Xu, Iyer, Sun, Mao, Ma, Efrat, Yu, Yu, Zhang, Ghosh, Lewis, Zettlemoyer, Levy (Meta et al.) | 2023-05-18 (FOUNDATIONAL) | 1,000 curated examples are enough for instruction-following | Intermediate | The canonical "quality over quantity" citation | Free |
| 10 | Supervised fine-tuning (OpenAI API guide) | https://developers.openai.com/api/docs/guides/supervised-fine-tuning (old URL platform.openai.com/docs/guides/supervised-fine-tuning redirects here) | OpenAI | Fetched 2026-12; page marked archived | Vendor guidance on dataset size and running evals | Beginner | Official numbers. Note: the page says self-serve fine-tuning shuts down on 2026-12-15, so it is now historical guidance | Free |
| 11 | Synthetic data: save money, time and carbon with open source | https://huggingface.co/blog/synthetic-data-save-costs | Moritz Laurer (Hugging Face) | 2024-02-16 | Teacher LLM labels data, small student model trains on it; cost/latency comparison; license point | Beginner to intermediate | A complete teacher-student worked example with numbers and honest caveats | Free |
| 12 | Introducing the Synthetic Data Generator - Build Datasets with Natural Language | https://huggingface.co/blog/synthetic-data-generator | Hugging Face / Argilla | ~Dec 2024 (NOT FETCHED; search snippet only) | distilabel-based tool that generates classification/chat datasets, then Argilla review | Beginner | Hands-on route to programmatic synthetic data | Free |
| 13 | How to build a custom text classifier without days of human labeling | https://huggingface.co/blog/sdiazlor/custom-text-classifier-ai-human-feedback | Sara Han Díaz (Argilla/HF) | ~2024 (NOT FETCHED; search snippet only) | LLM pre-labeling (distilabel ArgillaLabeller), human review in Argilla, SetFit training | Beginner | A model-assisted labeling workflow from start to finish | Free |
| 14 | Self-Instruct: Aligning Language Models with Self-Generated Instructions | https://arxiv.org/abs/2212.10560 | Yizhong Wang et al. (UW / AI2) | 2022-12-20, rev. 2023-05-25 (FOUNDATIONAL) | Bootstrapping instructions from seeds, filtering invalid and redundant samples | Intermediate | The original synthetic-instruction recipe | Free |
| 15 | The Curse of Recursion: Training on Generated Data Makes Models Forget | https://arxiv.org/abs/2305.17493 | Shumailov, Shumaylov, Zhao, Gal, Papernot, Anderson | 2023-05-27, rev. 2024-04-14 | Model collapse: the tails of the distribution disappear | Intermediate | The key warning about recursive synthetic data. The Nature 2024 version is "AI models collapse when trained on recursively generated data", https://www.nature.com/articles/s41586-024-07566-y (URL redirected to a login during fetch, so the page was not checked) | Free (arXiv) |
| 16 | Is Model Collapse Inevitable? Breaking the Curse of Recursion by Accumulating Real and Synthetic Data | https://arxiv.org/abs/2404.01413 | Gerstgrasser, Schaeffer, et al. (Stanford et al.) | 2024-04-01 | Collapse happens when data is replaced, not when it is accumulated | Intermediate | Necessary counterpoint to #15 | Free |
| 17 | Confident Learning: Estimating Uncertainty in Dataset Labels | https://arxiv.org/abs/1911.00068 | Curtis Northcutt, Lu Jiang, Isaac Chuang | 2019; JAIR 2021 (FOUNDATIONAL) | Estimating the joint distribution of noisy and true labels; pruning and ranking label errors | Intermediate to advanced | The theory behind cleanlab | Free |
| 18 | Text Classification with Noisy Labels (cleanlab tutorial) | https://docs.cleanlab.ai/stable/tutorials/clean_learning/text.html | Cleanlab | Living doc | find_label_issues with cross-validated out-of-sample probabilities on Banking77 | Beginner | Hands-on label-noise detection for text classification | Free |
| 19 | AI Engineering: Building Applications with Foundation Models | https://www.oreilly.com/library/view/ai-engineering/9781098166298/ (URL returned 403 to the fetcher, NOT VERIFIED) | Chip Huyen (O'Reilly) | Late 2024 / early 2025 (from memory, unverified) | From memory, unverified: chapters on evaluation methodology, evaluating AI systems, finetuning, dataset engineering | Intermediate | A book-length treatment that ties data and evals together | PAID (book); O'Reilly subscription |
| 20 | Terms of Use (OpenAI, rest of world) | https://openai.com/policies/row-terms-of-use/ | OpenAI | Effective 2026-01-01 | Restriction on using outputs for competing models | — | Licensing of teacher outputs | Free |
| 21 | Commercial Terms of Service (Anthropic) | https://www.anthropic.com/legal/commercial-terms | Anthropic | Effective 2025-06-17 | Section D.4 use restrictions | — | Licensing of teacher outputs | Free |

---

## Q1. How much data does a narrow-task fine-tune need, and quality vs quantity?

### Takeaway
Sources agree on starting small (tens to low thousands of examples) and putting quality first. OpenAI's guide says to start at 50 well-crafted examples, and LIMA used 1,000 curated examples. A practical student model for classification used about 1.8k teacher-labeled examples. No source gives a universal number. The guidance is to add data only when evals show it helps.

### Cited Findings
- OpenAI: "The minimum number of examples you can provide for fine-tuning is 10." "We recommend starting with 50 well-crafted demonstrations and evaluating the results." It says improvements appear with "50–100 examples" but that the right number "varies greatly." — [OpenAI supervised fine-tuning guide](https://developers.openai.com/api/docs/guides/supervised-fine-tuning)
- OpenAI says to "Only invest in fine-tuning after setting up evals" and to compare against the base model on held-out examples ("Use examples you left out of the training data"). The page is now archived: it says self-serve fine-tuning shuts down on December 15, 2026. — [OpenAI guide](https://developers.openai.com/api/docs/guides/supervised-fine-tuning)
- LIMA fine-tuned a 65B LLaMa on 1,000 curated prompt/response pairs with plain supervised loss and no RLHF. Its responses were equivalent to or preferred over GPT-4's in 43% of cases, Bard's in 58% and DaVinci003's in 65%. The abstract says "almost all knowledge in large language models is learned during pretraining." — [LIMA, arXiv 2305.11206](https://arxiv.org/abs/2305.11206)
- Teacher-student example: Mixtral-8x7B labeled 1,811 financial_phrasebank sentences. A ~0.13B RoBERTa-base trained on them reached 94% accuracy (0.94 macro F1), matching Mixtral with CoT and self-consistency (94.0%) and, per the author, GPT-4. Zero-shot Mixtral reached 91.6%. Training took under 15 minutes and under $1. — [Laurer, HF blog 2024](https://huggingface.co/blog/synthetic-data-save-costs)
- Hamel: once an eval system exists, use the same tools to synthesize inputs, filter them with assertions or critique models, and curate traces for fine-tuning data. He says fine-tuning suits "syntax, style, and rules", while RAG suits context and facts. — [Your AI Product Needs Evals](https://hamel.dev/blog/posts/evals/)

### Inferences
- LIMA is about general instruction-following on a 65B model, not narrow extraction on a small model. Treat it as evidence that curation matters, not as a sample-size rule for small models. Small models have less pretrained capability, so they may need more examples for the same task.
- A good protocol is a learning curve: train on 100, 250, 500, 1k and so on, and plot task accuracy with confidence intervals (see Q5). If the curve has flattened, quality and diversity are the next levers, not volume.

### Gaps
- I found no authoritative numeric rule for "examples per field" or "examples per document template" for extraction fine-tunes of small (1–8B) models.

---

## Q2. Synthetic data: generation, diversity, limits, and licensing

### Takeaway
The standard pattern is teacher LLM generation or labeling, then automated filtering, then human review. Self-Instruct, distilabel and HF's Synthetic Data Generator are the main references. Its weak points are limited diversity and the gap between synthetic and real data. Model collapse happens when synthetic data replaces real data, and the literature says accumulating real plus synthetic data avoids it. The major closed providers' terms restrict using outputs to train competing models. Open-weight teachers with permissive licenses avoid that question.

### Cited Findings
- Self-Instruct: the model generates instructions, inputs and outputs from seeds, then invalid and redundant samples are filtered out. Applied to GPT-3 it gave a 33% absolute gain on Super-NaturalInstructions, close to InstructGPT-001, and remained about 5% behind it on expert-written novel tasks. — [Self-Instruct, arXiv 2212.10560](https://arxiv.org/abs/2212.10560)
- HF Synthetic Data Generator: builds classification or chat datasets from a natural-language prompt. Pipelines are built on distilabel and produce about 50 samples/min for text classification and 20/min for chat. Curated data can then be exported to the Hub for fine-tuning. — [HF blog (snippet)](https://huggingface.co/blog/synthetic-data-generator)
- Laurer found mistakes and ambiguous cases in the LLM labels and says synthetic labels must be validated. He also notes that human expert labels are an imperfect gold standard. — [HF blog](https://huggingface.co/blog/synthetic-data-save-costs)
- Model collapse: training on model-generated content causes "irreversible defects", and the tails of the original distribution disappear. This was shown in VAEs, GMMs and LLMs. — [Shumailov et al., arXiv 2305.17493](https://arxiv.org/abs/2305.17493)
- Counterpoint: collapse happens when each generation's synthetic data replaces the real data. If synthetic data accumulates alongside the real data, collapse is avoided, and theory gives bounded test error. — [Gerstgrasser et al., arXiv 2404.01413](https://arxiv.org/abs/2404.01413)
- Using evals to filter synthetic data: Level 1 assertions and Level 2 critique models remove bad synthetic examples before training. — [Hamel, Your AI Product Needs Evals](https://hamel.dev/blog/posts/evals/)
- **Licensing:** OpenAI's terms forbid you to "Use Output to develop models that compete with OpenAI" (effective 2026-01-01). — [OpenAI Terms](https://openai.com/policies/row-terms-of-use/)
- Anthropic's Commercial Terms D.4 say a customer may not "access the Services to build a competing product or service, including to train competing AI models … except as expressly approved by Anthropic" (effective 2025-06-17). — [Anthropic Commercial Terms](https://www.anthropic.com/legal/commercial-terms)
- Laurer argues that the Apache-2.0 license of Mixtral (an open-weight model) makes its outputs usable for commercial training, unlike OpenAI's business terms. — [HF blog](https://huggingface.co/blog/synthetic-data-save-costs)

### Inferences
- For a programmatic invoice or document generator with limited variety, these remedies follow from the sources. Accumulate real and synthetic data rather than replacing real data with synthetic. Filter with code assertions. Measure diversity explicitly, for example with ROUGE or embedding near-duplicate rates in the style of Self-Instruct's dedup. Above all, evaluate only on real held-out data so that the gap between synthetic and real data is visible.
- "Competing model" is not defined in the excerpts I read. Whether a narrow in-house extractor "competes" is a legal question. The provider restrictions above are verbatim, but how they apply to a small business task model is unresolved.

### Gaps
- I did not fetch distilabel's own docs (distilabel.argilla.io), so the persona-based and evol-instruct diversity techniques are not verified here.
- I found no quantitative study of the gap between synthetic and real data specific to document extraction.

---

## Q3. Labeling workflows, model-assisted pre-labeling bias, and label noise

### Takeaway
LLM pre-labeling plus human review in Argilla is the documented low-cost workflow. Pre-labels still need validation. Label noise in a real dataset can be found with confident learning (cleanlab), which requires out-of-sample predicted probabilities. Criteria drift means label definitions will change as you review data.

### Cited Findings
- Workflow: distilabel's ArgillaLabeller auto-labels data, humans review in Argilla, and a SetFit classifier trains on the result. The authors report that SetFit beat zero-shot Llama-3.1-8B, especially in the few-shot setting. — [HF/Argilla blog (snippet)](https://huggingface.co/blog/sdiazlor/custom-text-classifier-ai-human-feedback)
- Criteria drift: "users need criteria to grade outputs, but grading outputs helps users define criteria". Some criteria depend on the specific outputs observed. — [Shankar et al. 2024](https://arxiv.org/abs/2404.12272)
- Confident learning assumes class-conditional noise and estimates the joint distribution of noisy and true labels, then prunes and ranks likely errors. It found 645 ImageNet "missile" images mislabeled as "projectile", and cleaning gave moderate accuracy gains. — [Northcutt et al., JAIR 2021](https://arxiv.org/abs/1911.00068)
- cleanlab's `find_label_issues` uses cross-validation to get out-of-sample predicted probabilities. If the model isn't compatible, compute them yourself with CV and pass `pred_probs`. The tutorial uses Banking77 with Transformer embeddings and logistic regression. — [cleanlab text tutorial](https://docs.cleanlab.ai/stable/tutorials/clean_learning/text.html)
- Use binary pass/fail labels rather than 1–5 Likert scales, which make adjacent points subjective, need more samples and invite middle scores. — [Husain & Shankar evals FAQ](https://hamel.dev/blog/posts/evals-faq/)

### Inferences
- Pre-labeling bias risk: if the same LLM family pre-labels data and later judges or teaches, its systematic errors become "ground truth", and humans reviewing pre-filled labels may accept them (anchoring). Mitigations: have humans label a blind subset with no pre-labels, and measure agreement against the pre-labels. I found no source in this pass that quantifies the anchoring effect.
- For extraction (field values, not classes), cleanlab's classification tooling applies per field or per token-label. Alternatively, flag disagreements between the model's predictions and the gold label on held-out folds for manual review.

### Gaps
- No verified source measured how much LLM pre-labeling biases human annotators. Inter-annotator agreement guidance (Cohen's kappa thresholds) was not covered in this pass.

---

## Q4. Splits, leakage, contamination, overfitting, and loss vs task metrics

### Takeaway
Hold out by group (vendor, template, time) whenever samples share a generating source. Random splits overstate generalization to unseen vendors. Never fit or select anything on the test set. Training and validation loss are an imperfect proxy for task accuracy, so track task metrics on a held-out dev set during training.

### Cited Findings
- scikit-learn grouped CV: "The i.i.d. assumption is broken if the underlying generative process yields groups of dependent samples… we need to ensure that all the samples in the validation fold come from groups that are not represented at all in the paired training fold." Splitters: GroupKFold, StratifiedGroupKFold (keeps class balance; greedy; prefer GroupKFold if class distributions are similar across groups), LeaveOneGroupOut, GroupShuffleSplit. `train_test_split` cannot handle groups, so use GroupShuffleSplit indices for a grouped train/test split. — [scikit-learn CV docs](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data)
- Time series: shuffled splits leak future information, so use TimeSeriesSplit (train on the past, test on the next fold). — [scikit-learn CV docs](https://scikit-learn.org/stable/modules/cross_validation.html)
- Leakage rule: "never call fit on the test data"; split before preprocessing. In the demo, feature selection on the full data gives ~0.76 accuracy on random targets (chance ~0.5). Splitting first gives ~0.5. — [scikit-learn common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)
- Kapoor & Narayanan's leakage taxonomy (8 types) includes "lack of clean separation of training and test set," "features which are not legitimate," and "test set not drawn from the distribution of interest." Errors were found in 41 papers from 30 fields, affecting 648 papers. — [Princeton reproducibility site](https://reproducible.cs.princeton.edu/)
- Overfitting signal for judges and prompts: if test scores fall well below dev scores, suspect overfitting. Suggested judge split is train ~10–20% (may go in the prompt), dev ~40–45%, test ~40–45%, with 30–50 Pass and 30–50 Fail examples in each of dev and test. — [Husain & Shankar evals FAQ](https://hamel.dev/blog/posts/evals-faq/)
- Loss vs task metrics: EvoLM reports near-zero Pearson correlation between validation perplexity and downstream accuracy across post-trained variants, and warns that perplexity alone can misdirect training decisions. — [EvoLM, arXiv 2506.16029](https://arxiv.org/pdf/2506.16029) (preprint; seen only in a search summary)
- Contrary evidence: a 2026 post-training preprint finds validation loss ranks judged quality well within matched model/dataset groups (Spearman −0.38 to −0.88). — [arXiv 2609.01244](https://arxiv.org/pdf/2609.01244) (preprint; seen only in a search summary). Sources disagree. Loss tracks quality within controlled comparisons but can diverge across recipes and hyperparameters.

### Inferences
- The learner's vendor leak is exactly the grouped-data case: use vendor as `groups` (GroupShuffleSplit or GroupKFold), and consider template and time as further group keys. Report random-split and group-split scores side by side. The gap between them measures how much the model memorizes vendors.
- Why loss misleads on extraction (reasoning, not sourced): token cross-entropy averages over every output token, including predictable JSON keys and boilerplate. One wrong digit in a total barely moves the loss but fails exact-match on that field. Loss also rewards calibrated probabilities, while greedy-decoded accuracy depends only on the argmax.
- Contamination check for synthetic or teacher data: dedup train against test with exact and near-duplicate matching (normalized strings, n-gram overlap) on entities such as vendor names, not just whole documents.

### Gaps
- I found no single practitioner guide verified in this pass that targets "loss vs task metric for small-LLM SFT." The academic evidence is mostly pretraining or post-training preprints from search snippets.
- No Kaggle leakage guide was fetched.

---

## Q5. Statistical comparison of two models on one test set; small test sets

### Takeaway
Report the mean ± SE (CLT-based) and n. For comparing two models on the same items, use a paired analysis of per-item differences, with clustered SEs when items come in groups such as documents or vendors. Run a power analysis before trusting small differences. Small test sets produce wide intervals: detecting a 3-point difference needs about 1,000 questions.

### Cited Findings
- Miller's five recommendations: (1) compute SEs via the CLT rather than the bootstrap, unless the sampling scheme or estimator is complex; (2) use clustered SEs for related groups of questions; (3) reduce variance by resampling answers and by using next-token probabilities; (4) analyze paired per-question differences when comparing models; (5) use power analysis. — [Adding Error Bars to Evals](https://arxiv.org/html/2411.00640)
- Formulas: binary SE = √(p(1−p)/n). 95% CI = mean ± 1.96·SE. Paired SE = √(SE_A² + SE_B² − 2·SE_A·SE_B·Corr). — [Miller 2024](https://arxiv.org/html/2411.00640)
- Numbers: a correlation of 0.5 between models cuts variance by 1/3. Clustered SEs can be more than 3× the naive SEs (DROP: 1.34 vs 0.44). Detecting a 3-point difference at 80% power and α = 0.05 needs about 969 independent questions, and he suggests at least 1,000 for new evals. With n = 198, going from K = 1 to K = 10 samples per question cuts the minimum detectable effect from 13.2% to 7.5%. He also advises against lowering temperature just to reduce variance. — [Miller 2024](https://arxiv.org/html/2411.00640)
- Report SE in parentheses beside each mean, along with n (and number of clusters). For model comparisons, report pairwise differences, their SEs and score correlations. — [Miller 2024](https://arxiv.org/html/2411.00640)

### Inferences
- Worked example from Miller's formula: at 80% accuracy with n = 200, SE = √(0.8·0.2/200) ≈ 2.8 pp, so the 95% CI is about ±5.5 pp. A 3-point gap between two fine-tunes on 200 documents is not distinguishable without pairing.
- Disagreement on the bootstrap: Miller prefers the CLT for simple means, but the bootstrap stays useful for complex metrics such as per-field F1 or micro/macro F1. A cluster bootstrap that resamples documents or vendors matches his clustering advice.
- For extraction, cluster by document, because fields within one document are correlated. Cluster by vendor too if several documents share a vendor.
- McNemar's test is the classical paired test for two classifiers on the same items. No fetched source here covered it, so add a source before citing it.

### Gaps
- No verified source in this pass on McNemar's test or on permutation tests for LLM comparisons.

---

## Q6. Error analysis as the driver of the next experiment

### Takeaway
Husain, Shankar and Yan converge on this loop: look at many real outputs, write open-ended notes, cluster them into failure modes, then build targeted checks (code assertions first, LLM judges only where needed). Use those failure counts, not aggregate loss, to choose the next data or training change.

### Cited Findings
- Start with error analysis, not infrastructure. Spend "30 minutes manually reviewing 20-50 LLM outputs whenever you make significant changes." Start with ~100 diverse traces and annotate at least the first 30 yourself. Review at least 100 traces, and stop at "theoretical saturation", when new traces reveal no new failure modes. In production, review at least 100 fresh traces per 2–4-week cycle, plus 10–20 per week focused on outliers. — [Husain & Shankar evals FAQ](https://hamel.dev/blog/posts/evals-faq/)
- Prefer code-based checks when a deterministic rule exists. Use one LLM judge per failure mode, label 100–200 examples per failure mode (at least 50 Pass and 50 Fail when debugging a judge), and measure the judge by TPR/TNR against human labels. — [evals FAQ](https://hamel.dev/blog/posts/evals-faq/)
- Read a lot of data, build simple domain-specific viewers, write many tests and update them as failures surface. Treat pass rate as a product decision, and for imbalanced classes measure precision and recall rather than raw agreement. — [Your AI Product Needs Evals](https://hamel.dev/blog/posts/evals/)
- Yan: off-the-shelf evals "barely correlate with application-specific performance and aren't discriminative enough". For classification and extraction, use ROC/PR curves (threshold-free) and inspect class distributions. N-gram and embedding-similarity metrics fail because positive and negative score distributions overlap too much. — [Eugene Yan, Task-Specific LLM Evals](https://eugeneyan.com/writing/evals) (from search snippets; full page not fetched)
- Criteria drift supports iterating on the error taxonomy rather than fixing it upfront. — [Shankar et al. 2024](https://arxiv.org/abs/2404.12272)

### Inferences
- For a fine-tune, error analysis should produce a per-field confusion or error table (for example: date format wrong, total off by tax, vendor name truncated). Each category then points to an action: add targeted real examples, fix label noise (check against cleanlab-flagged items), add generator variety for that template, or change the output schema.
- Note the evals FAQ's own caveat: its train/dev/test numbers apply to judge prompts and evaluators, not to fine-tuning data.

### Gaps
- Chip Huyen's "AI Engineering" chapter contents and dates were not verified (O'Reilly returned 403). The GitHub companion repo (chiphuyen/aie-book) was not checked.
- Eugene Yan's essay was read only through search snippets. His other eval posts, such as on LLM-as-judge, were not reviewed.
