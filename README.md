# invoice-ocr-llm-finetune

Can a 4B model on an 8 GB consumer GPU match Claude at pulling vendor, invoice number, date and total out of invoices? This spike fine-tuned Qwen3-4B-Instruct-2507 with QLoRA and compared it with Claude Sonnet 5.5, with both reading the same OCR text.

**Result:** on 03's synthetic invoices, the fine-tuned model got all four fields right on 98.7% of 318 invoices with layouts it never saw (Claude: 96.9%), and 97.4% of 115 invoices whose vendors it never saw either (Claude: 98.3%). Neither difference is statistically detectable. The invoices share only 8 layouts, so the true uncertainty is larger than the published intervals. One synthetic generator; real invoices are the next test.

- [WRITEUP.md](WRITEUP.md): the write-up, with results, decisions and what failed.
- [REPORT.md](REPORT.md): the full lab notebook, run by run.
- [evidence/](evidence/): charts, the pipeline diagram and `evidence.json` (every headline number with its interval).
- [scripts/](scripts/) and [tests/](tests/): the pipeline, scorer, training and evaluation code.
- [reports/](reports/): a learning guide to fine-tuning small LLMs, written alongside the spike.

## What is not here, and why

- **No model weights.** Every adapter in this project descends from a first run trained on [DocILE](https://docile.rossum.ai/), whose licence forbids redistribution. The trained models stay on the machine they were trained on.
- **No DocILE data,** nor anything derived from it: documents, labels, OCR text, predictions or per-document logs. Scripts that touch DocILE print only aggregate counts.
- **No 03 invoices or OCR caches.** They come from the separate invoice-processing project's generator.

`.gitignore` is an allowlist, and `tests/test_repo_guard.py` fails if git ever tracks a weight file, a checkpoint, a dataset or archive, anything under `data/`, `runs/`, `logs/` or `tools/`, or a file over 10 MB.

## Running it

To reproduce, you need your own DocILE access (request it from the dataset's authors), 03's invoice generator and an NVIDIA GPU with 8 GB. `uv sync`, then see REPORT.md for each step's command. The tests run without any data: `uv run pytest` (tests that need data are skipped or use invented examples).

## Licence

MIT; see [LICENSE](LICENSE). It covers this repo's code and documents, not DocILE or the Qwen model, which have their own terms.
