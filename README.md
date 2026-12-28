# invoice-ocr-llm-finetune

A 4-billion-parameter open model, fine-tuned on an 8 GB consumer GPU, reads invoices about as accurately as Claude Sonnet 5.5 on synthetic test data, and the invoice data never leaves the machine. This repo holds the training and evaluation code, the measured results and what failed along the way.

## Result

QLoRA fine-tuning took Qwen3-4B-Instruct-2507 from 63.2% to 98.7% accurate on 318 synthetic invoices whose layouts it never saw in training.

**Accurate** means all four fields (vendor, invoice number, date and total) are right on an invoice. One wrong field fails the whole invoice. Dates and amounts are normalised before comparing, so formatting differences don't count as errors.

| All four fields right | 318 invoices, unseen layouts | 115 invoices, unseen layouts and vendors |
|---|---|---|
| Hand-written rules, no model | 63.2% | 60.9% |
| Qwen3-4B, untuned | 63.2% | not run |
| Qwen3-4B, fine-tuned | **98.7%** | **97.4%** |
| Claude Sonnet 5.5 | 96.9% | 98.3% |

In this table, the models and the rules read the same OCR text. Both gaps between the fine-tuned model and Claude are too small to tell apart from chance (paired differences: +1.9 points, 95% interval −0.3 to +4.1; −0.9 points, interval −5.2 to +2.6).

![Results on 318 held-out invoices](evidence/ladder.png)

## Read the numbers with these limits

- **Synthetic data only.** Every test invoice comes from one invoice generator. Real invoices are the next test.
- **The untuned baseline depends on how the page becomes text.** On the text the final model reads, untuned Qwen3-4B scores 63.2%. On a simpler column-by-column text it scores 79.6%.
- **The 318 are not an untouched test.** The last change to the training data was designed after looking at errors on them. The 115-invoice run, with five vendors removed from training, is the stronger check.
- **Intervals are too narrow.** The 318 invoices share only 8 layouts, so the true uncertainty is larger than published.
- **Two training stages.** The model was first trained on [DocILE](https://docile.rossum.ai/) (real business documents), then on 432 synthetic invoices like the target (258 for the unseen-vendor run).

The synthetic invoices come from the generator in my invoice-processing project, which the charts and notes call "03".

## What's here

- [WRITEUP.md](WRITEUP.md): the write-up, with results, decisions and what failed.
- [REPORT.md](REPORT.md): the full lab notebook, run by run.
- [evidence/](evidence/): charts, the pipeline diagram and `evidence.json` (every headline number with its interval).
- [scripts/](scripts/) and [tests/](tests/): the pipeline, scorer, training and evaluation code.
- [reports/](reports/): a learning guide to fine-tuning small LLMs, written alongside the spike.

## What is not here, and why

- **No model weights.** Every adapter in this project descends from a first run trained on [DocILE](https://docile.rossum.ai/), whose licence forbids redistribution. The trained models stay on the machine they were trained on.
- **No DocILE data,** nor anything derived from it: documents, labels, OCR text, predictions or per-document logs. Scripts that touch DocILE print only aggregate counts.
- **No 03 invoices or OCR caches.** They come from the generator in the invoice-processing project.

`.gitignore` is an allowlist, and `tests/test_repo_guard.py` fails if git ever tracks a weight file, a checkpoint, a dataset or archive, anything under `data/`, `runs/`, `logs/` or `tools/`, or a file over 10 MB.

## Running it

To reproduce, you need your own DocILE access (request it from the dataset's authors), the invoice generator (not included here) and an NVIDIA GPU with 8 GB. `uv sync`, then see REPORT.md for each step's command. The tests run without any data: `uv run pytest` (tests that need data are skipped or use invented examples).

## Licence

MIT; see [LICENSE](LICENSE). It covers this repo's code and documents, not DocILE or the Qwen model, which have their own terms.
