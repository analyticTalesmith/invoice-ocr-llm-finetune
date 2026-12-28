# Do we have to pay for tokens? A 4B model on a gaming GPU vs Claude for invoice extraction

*2026-12-22. Series project 06. Built with Claude Code. Numbers come from `evidence/evidence.json` and [REPORT.md](REPORT.md).*

## Summary

I fine-tuned a 4-billion-parameter open model on an 8 GB consumer GPU to pull five fields from invoices (vendor, invoice number, date, total, currency) and compared it with Claude on invoices it had never seen, with both models reading exactly the same text.

- **On 318 invoices with unseen layouts, the fine-tuned model got all four key fields right on 98.7% of them, against Claude Sonnet 5.5's 96.9%.** Out of the box it got 57.5%. The paired difference is +1.9 points (95% interval −0.3 to +4.1): no detectable difference.
- **On 115 invoices from vendors *and* layouts it had never seen, a model trained the same way scored 97.4% against Claude's 98.3%** (difference −0.9 points, interval −5.2 to +2.6).
- **Much of the gain came from how the page becomes text,** not from training: reading multi-column pages by column added 22 points to the untuned model. The final layout-tree reader lifted Claude, but helped the 4B only once it was trained on that text.
- It runs locally in about 4 GB of GPU memory, at about 21 minutes per 1,000 invoices, with no per-invoice charge and no data leaving the machine. Claude costs about $3.40 per 1,000 invoices as plain API calls at list price ($1.69 with the Batch API).
- **The limits:** every test invoice comes from one synthetic generator; the intervals here are narrower than the true uncertainty, because the invoices share only 8 layouts; and the last fix was designed after looking at the held-out errors. Whether this holds on real invoices is the next experiment; its decision rules are in "What I'd do next".

![318 held-out invoices](evidence/ladder.png)

## The problem

A business that extracts invoice data with a frontier model pays for every document and sends vendor names, prices and bank details to a third party. A small open model avoids both, but out of the box it is far behind: 57.5% against Claude's 96.9% here.

So this is a build-or-buy question: **can a small local model close that gap, what does it take, and when is it not worth it?** "Not worth it, use the API" had to be an acceptable answer, so the experiment was set up to show that too.

## Results

| Four key fields correct, 318 invoices with unseen layouts | Rate | 95% interval |
|---|---|---|
| Rules only, no model (OCR text + hand-written rules) | 63.2% | 57.8–68.3 |
| Untuned Qwen3-4B, plain text | 57.5% | 52.1–62.9 |
| Untuned, column-aware text | 79.6% | 74.8–83.6 |
| Untuned, layout-tree text (the text run 5 and Claude read) | 63.2% | 57.8–68.3 |
| Fine-tuned on DocILE (5,180 real business documents) | 82.4% | 77.8–86.2 |
| + 432 invoices like the target | 89.0% | 85.1–92.0 |
| **+ layout-tree text, names wrapped in training (run 5)** | **98.7%** | 96.8–99.5 |
| Claude Sonnet 5.5, same layout-tree text | 96.9% | 94.3–98.3 |

**The rows don't all read the same text.** The DocILE and "+ 432 invoices" rows read column-aware text; run 5 and Claude read layout-tree text. On layout-tree text the untuned model drops from 79.6% to 63.2%, because invoice labels and numbers now share a line and it often takes the label too. So on the text the final model reads, the untuned model starts at 63.2%.

**Read the intervals as minimums.** They treat each invoice as independent, but the 318 invoices come from 8 layouts (the 115 below from 5 vendors), and invoices that share a layout tend to fail together. The true uncertainty is larger.

**Why not just OCR plus rules?** OCR only reads; it doesn't know which words are the vendor or the total. Hand-written rules (common labels such as "Invoice No" and "Amount due", and the first name-like line for the vendor), designed on dev invoices and run once on the same text, got 63.2%: every invoice number and date right, but only 67% of vendor names. 90 of their 105 vendor misses were names wrapped onto two lines. So once the text is in reading order, rules handle labelled fields, and the model earns its place on the unlabelled, layout-dependent ones.

**Why paired comparisons.** Both models answered the same 318 invoices, so the fair question is how often each is right where the other is wrong: 10 invoices right only with the fine-tune, 4 only with Claude (sign test p = 0.18). The bootstrap interval on that paired difference (−0.3 to +4.1 points) says the fine-tune is at most a fraction of a point behind on this set and possibly a few points ahead. The claim is "no detectable difference", not "better".

**The fair test.** Every vendor in the held-out set also appears in training, so the model could simply recall names. So I retrained the same recipe without five vendors and tested only on their invoices:

![115 invoices, unseen vendors and layouts](evidence/vendor_disjoint.png)

The model that never saw those vendors got every vendor name right and scored 97.4% against Claude's 98.3% (2 invoices right only with it, 3 only with Claude). With 115 invoices the interval is wider (−5.2 to +2.6 points).

**Where each still slips.** Run 5 missed 4 of the 318: it left three invoice numbers blank on one cluttered layout and gave one total where none is labelled. Run 6, the model that never saw the test vendors, missed 3 of its 115: invoice numbers on two cluttered layouts, where it mixed letters of the "DOC" label into the number ("DOFM-06319"). Claude's are mostly 03's labelling conventions: invoices that print only a monogram ("BC") and no vendor name, where Claude gives the monogram and the label is empty, and totals OCR read as "$964-32", which Claude copies as printed. The fine-tune learned those conventions from its training labels; a sentence in Claude's prompt might teach them too.

**Cost and speed.**

| | Fine-tuned 4B (local) | Claude Sonnet 5.5 |
|---|---|---|
| Per 1,000 invoices | ~21 min of GPU time, ≤ 0.07 kWh | ~$3.38 at list price ($1.69 batch) |
| Per invoice | ~1.3 s average in batches (single-invoice latency not measured) | 3.0 s median (4.6 s p90), one call at a time |
| Memory / data | About 4 GB GPU; stays on the machine | Sent to the API |
| One-time cost | ~3.5 h of training on a consumer GPU | None |

The local speed is from run 6, timed over its 115 invoices. Run 5 was stopped and resumed, so it has no timing for the full set; its 160 longest invoices averaged 1.6 s each.

The Claude figure is the plain API equivalent at Sonnet 5.5 list prices: about 620 input tokens and 210 output tokens per invoice, thinking included. The calls actually went through `claude -p` on an existing subscription, which adds about 4,500 tokens of Claude Code's own overhead to every call; at list price that version comes to about $23 per 1,000, so that figure is an upper bound, not what an API integration would pay. The overhead was measured as the intercept of input tokens against prompt length across all 318 calls. **So cost is not the main argument at this scale:** at a few dollars per 1,000 invoices, the ~3.5 h of training pays for itself only at high volume. The stronger reasons to run locally are that no invoice data leaves the machine and nothing depends on a vendor's API.

## How it works

![Pipeline](evidence/pipeline.png)

Invoice PDF → DocTR OCR (local GPU) → word boxes and ruled lines → **layout-tree text** → prompt → Qwen3-4B-Instruct (4-bit) + LoRA adapter → JSON → normalise dates and amounts → score. The Claude arm gets the same prompt and the same text through headless `claude -p`.

Three choices mattered:
1. **How the page becomes text.** OCR returns words with positions. Reading straight across a two-column page interleaves the vendor block with the customer block. Splitting the page into columns took the untuned model up 22 points with no training. That simple split still failed on mixed layouts, so I replaced it with a recursive one: the page is cut into bands, the bands into columns, and so on, at whitespace, at ruled lines and colour edges found in the page image, and where the column structure changes, while tables and label–value rows stay whole. It puts the vendor name on a line of its own on 81% of dev invoices (straight across: 26%, simple columns: 55%), and on 53% of DocILE's real invoices (36% and 42%).
2. **QLoRA on 8 GB.** A 4-bit base model with a rank-16 adapter, loss on the answer only, and a fused cross-entropy kernel (Liger) so 4,096-token documents fit in about 5 GB.
3. **Two training stages.** Broad real data first (DocILE, 189 minutes), then a short pass on invoices like the target (about 15 minutes). The first stage taught the task: 15.5% → 45.8% on DocILE's own dev set. The second closed the gap to Claude, once its training text matched what the model reads at test time and included vendor names wrapped onto two lines.

![Training and dev loss](evidence/loss_curves.png)

## Decisions

- **Baselines before training.** The untuned score (and the untuned score with better text) defined what training had to beat. Without it, the text fixes would have been credited to fine-tuning. A rules-only rung, added last, shows what needs a model at all.
- **A shared test set Claude is allowed to see.** DocILE's licence forbids redistribution, which I read as forbidding sending it to a third-party API. So Claude never saw DocILE, and the head-to-head ran on synthetic invoices from my earlier invoice project instead. It turned out to be the better design: it also tests whether training transfers to a different source.
- **Held-out layouts, then held-out vendors.** A random split would have let the model see every layout in training. Holding out whole templates tests new layouts; holding out vendors tests whether the model reads names or remembers them.
- **The same text for both arms.** Every comparison in the headline gives both models the same OCR text and prompt. The first head-to-head didn't (see "What failed").
- **Choosing epochs.** On DocILE, epoch 3 beat epoch 2 by 2 points overall, all of it on layouts seen in training, while dev loss rose, so I kept epoch 2. On 03's invoices every epoch got every dev invoice right, so the epoch with the lowest dev loss was kept.
- **"Null" is an answer; four fields for the headline.** When a field isn't printed, the right answer is null. Claude fills in "USD" when no currency is printed, which drops its all-five score to 75.5% against the fine-tune's 98.7%. That's a labelling convention rather than skill, so the headline uses the other four fields.
- **Not rescoring the noisy labels.** I measured how many vendor "errors" on DocILE were really missing labels (at most 2.5 points), recorded it, and left the scorer alone.
- **Stopping here.** The real-invoice test is scoped with decision rules rather than run.

## Running it for $0

- Training and local inference on the existing GPU; Claude through an existing subscription (about 650 calls in all); nothing uploaded to model hubs.
- **Sharing an 8 GB GPU** with a local AI assistant that loads its own models: GPU jobs run only when it's idle, and a guard stops them when it loads a model (after a crash, and after a bug; see below). Prediction runs save as they go, so a stopped run resumes where it left off.
- **Licence as a guardrail.** DocILE documents, labels and anything trained on them stay on the machine; only aggregate scores are published. Analysis scripts print counts, never content. A public demo would need an adapter trained without DocILE.

## What failed

- **The first head-to-head didn't give both models the same text.** Claude ran once, on the straight-across text, before the column fix existed; the local model's 89.0% used column text and Claude's 90.9% didn't. It read as a tie (p = 0.43); rescored with the fixed date scorer below, Claude was ahead even on that harder text (93.1%, 24 vs 11 invoices, p = 0.04). Found when computing the cost from the saved prompts. Given the same text, Claude went to 96.9% and was clearly ahead of that model (37 vs 9 invoices). The tie came back only after the next two fixes.
- **The scorer marked correct answers wrong.** 03 prints some dates that don't exist ("September 31, 2026"). The prompt asks for dates as printed; the scorer turned dates into calendar dates to compare them, failed on these, and fell back to raw text, so Claude's faithful copies were wrong and the fine-tune's ISO answers were right. Before the fix the final comparison read 98.7% vs 94.7% (p = 0.007), a win that was mostly the scorer. Found by reading every one of Claude's misses. Lesson: read the errors before believing a gap.
- **The last fix was designed by looking at the test set.** Run 3's remaining vendor misses were names wrapped onto two lines on three held-out layouts. The change (wrapping some names in the training text) is generic and uses no held-out names or layouts, but the 318 invoices are no longer an untouched test of it. 03's own test split couldn't stand in: it reuses the training layouts. The vendor-disjoint retrain is the stronger check.
- **Column text as training input made things worse, at first.** Run 2 trained on column-aware text and scored 42.0% against run 1's 45.8% on DocILE (26 vs 11 documents, p ≈ 0.02): splitting columns separated some labels from their values. The same text helped at inference. The layout-tree reader keeps label–value rows together, and training on it worked (run 5). Lesson: a fix in one place isn't automatically a fix everywhere.
- **The simple column fix was narrower than it looked.** Probing it with constructed layouts showed it separated side-by-side blocks only when their baselines were offset, and interleaved bands with no whitespace between them. That led to the layout-tree reader.
- **The test set leaked vendors.** 03's generator reuses its 16 vendors across every split, so all 15 test vendors were in training. Caught by asking "what has the model already seen?" The vendor-disjoint retrains showed the leak hadn't driven the result.
- **A machine crash.** Training while the local assistant loaded models filled the card (7.85 of 8 GB). The machine crashed, most likely because Windows starts spilling GPU memory into system RAM at that point. A per-process memory cap couldn't prevent it, because it's set from what's free at start.
- **The safety guard that only logged.** The guard meant to stop GPU jobs ran `wsl.exe -- pkill …`, which handed the pattern to a shell that choked on the parentheses; the error was suppressed. Every "stopping jobs" message stopped nothing. Found when a run finished alongside the assistant at 7.65 of 8 GB. Fixed (`wsl.exe -e`), tested against a dummy process, and failures are now logged. Lesson: test that a safety check *acts*, not that it logs.
- **Where Claude Code was wrong, and how I caught it.** It quoted the held-out set as 336 invoices (318 after removing the pilot). It credited all of fine-tuning's gain on one comparison to the currency convention (it was about 13 of 21 points). It wrote the guard above. And it planned to use 03's test split as an untouched final test before noticing it reuses the training layouts. Each was caught by checking a number against the data or watching what a job actually did.

## What I'd do next

1. **Test on real invoices.** 150–200 public FCC political-ad invoices from 2024–2026, labelled by having the local model pre-fill and a person correct (so the labels don't favour Claude).

   | Result on real invoices | Decision |
   |---|---|
   | Fine-tune within ~3 points of Claude | Local model by default; a review queue for low-confidence answers |
   | 5–15 points behind | Local first; Claude or a person for invoices it flags; measure the escalation rate |
   | No better than untuned | Synthetic training didn't transfer; train on real target invoices or skip fine-tuning |
   | Far behind | Claude where data may be shared; local only where it must stay private |

2. **Synthetic variety vs real data.** A generator that gives every invoice its own layout, fonts and colours, compared with the 16-template generator and DocILE as training sources on the same real test set. It also yields a publishable adapter trained only on synthetic data.
3. **Tighter error bars and an untouched test:** several random vendor- and template-disjoint splits, and fresh templates nothing has been tuned on.
4. **Give Claude the conventions.** One or two sentences on monograms and OCR-garbled amounts in the shared prompt, to see how much of Claude's remaining gap is instructions rather than reading.
5. **Ship it:** export to GGUF, confirm Ollama reproduces the scores, then run it in shadow inside the invoice pipeline before letting it act.
