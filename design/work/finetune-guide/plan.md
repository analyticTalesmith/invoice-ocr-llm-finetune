# Plan: "Train Small Models, Then Measure Like a Scientist" (PDF textbook)

Source: `reports/Fine tuning small LLMs learning guide.md`. All content kept; nothing invented except the self-check questions, which are drawn from each chapter's own text.

## Brief
- **Kind:** mini textbook / study guide. **Reader:** Jon, an I/O psychologist turned AI engineer, studying fine-tuning after his Qwen3-4B invoice project.
- **Use:** read through once in order, then look up a rule of thumb or a resource; likely read on screen, sometimes printed.
- **First ten minutes:** knows the three spine resources and the chapter path, and can find the runbook.

## Opening: designed front matter
Title page, a short "how to use this book" page, contents. Reason: it's a kept study book read in chapters and returned to, so a title page and contents earn their place; chapter openers are plain (number, title, one-line lede), no graphics.

## Trim and type
- **US Letter, 8.5 × 11 in** (Jon prints at home on letter paper): text block 6 in wide, inner margin 1.1 in for binding or hole-punching, outer 1.4 in; 11 pt body with generous leading so the long line stays readable.
- Body: TeX Gyre Pagella (Palatino-style serif) via LuaLaTeX + `microtype`; code and tool names in a monospace; headings in the same serif, bold.
- Ink: black, three grays, one dark blue accent used only with a label or rule, so everything prints in black.

## Order
1. Front matter: title page; How to use this book (verification labels, dates); the three spine resources.
2. Part I — Decide: Ch. 1 When to fine-tune · Ch. 2 Choosing a model.
3. Part II — Measure and prepare: Ch. 3 Evaluation · Ch. 4 Data.
4. Part III — Train: Ch. 5 LoRA, QLoRA, DoRA · Ch. 6 SFT, preference tuning, RL, distillation · Ch. 7 Two-stage training and forgetting · Ch. 8 Hyperparameters and the experiment loop.
5. Part IV — Ship: Ch. 9 Quantization, serving, cascades · Ch. 10 Tooling.
6. Back matter (reference): A. Where sources disagree or have gone stale · B. One-page decision runbook (landscape page) · C. Self-check answers · Conclusion as the afterword · Index.

Each chapter: lede → body → **Go deeper** (its resources as entries: title, link, what it teaches, level, cost, verification, why) → **Self-check** (3 questions; answers in Appendix C).

## Callouts (each has one job, told apart by label and shape, not colour)
- **Your project** (left rule + label): the "Tie to your project" notes, connecting the idea to the invoice work.
- **Rule of thumb** (boxed, square corners): a number worth remembering.
- **Disagreement** (dashed box): where sources conflict and how to resolve it.
- **Stale** (box with a heavy top rule): something outdated as of late 2026.

## Figures
None new. The hyperparameter table (Ch. 8) and the runbook (App. B) are the reference tables.

## Length
About 35–50 pages at US Letter.

## Index
Terms a reader would look up: LoRA, QLoRA, DoRA, learning rate, rank, alpha, leakage, GroupKFold, paired comparison, clustered SE, catastrophic forgetting, replay, distillation, GKD, DPO, GRPO, quantization, Q4_K_M, Q8_0, imatrix, cascade, router, Unsloth, TRL, vLLM, Ollama, etc.
