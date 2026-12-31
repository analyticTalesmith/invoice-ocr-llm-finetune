# invoice-ocr-llm-finetune

Can a 4B model on an 8 GB consumer GPU match Claude at pulling vendor, invoice number, date and total out of invoices? This spike fine-tuned Qwen3-4B-Instruct-2507 with QLoRA and compared it with Claude Sonnet 5.5, with both reading the same OCR text.

**Result: it matched Claude on synthetic invoices, but not on real ones.**

| All key fields right | Untuned 4B | Fine-tuned 4B | Claude Sonnet 5.5 |
|---|---|---|---|
| 318 synthetic invoices, layouts it never saw | 63.2% | **98.7%** | 96.9% |
| 60 real invoices, never seen by any model | 70% (42) | **73% (44)** | **95% (57)** |

On the real invoices, Claude got 13 right that the fine-tune missed, and the fine-tune got none that Claude missed (p = 0.0002). The fine-tune was not detectably better than the untuned model (8 to 6, p = 0.79). Vendor names were the main gap. A synthetic benchmark made the model look ready when it wasn't.

**Part 2: more realistic synthetic invoices didn't detectably fix that.** I built a new generator modelled on the real invoices, trained two new models on 1,843 of its invoices, and tested them once on 41 more real ones:

| All five fields right | 41 new real invoices | 95% interval |
|---|---|---|
| Untuned 4B | 23 (56%) | 41–70% |
| Model A: original Qwen + new synthetic invoices | 26 (63%) | 48–76% |
| Model B: DocILE model + new synthetic invoices | 31 (76%) | 61–86% |
| Claude Sonnet 5.5 | 37 (90%) | 77–96% |

Model A against the untuned model was the main question: 8 wins to 5, p = 0.58. The test is small, so it can't rule out a modest gain, and it doesn't show that a small model can't do this task.

The two rows aren't scored the same way: the synthetic one checks four fields, and the real one checks five (it splits the total into gross total and amount due). [WRITEUP.md](WRITEUP.md) has the limits of both tests.

- [WRITEUP.md](WRITEUP.md): the write-up, with results, decisions and what failed.
- [REPORT.md](REPORT.md): the full lab notebook, run by run.
- [evidence/](evidence/): charts, the pipeline diagram and `evidence.json` (every headline number from the synthetic tests, with its interval).
- [scripts/](scripts/) and [tests/](tests/): the pipeline, scorer, training and evaluation code.
- [reports/](reports/): a learning guide to fine-tuning small LLMs, written alongside the spike.

## What is not here, and why

- **No model weights.** Every adapter except part 2's model A descends from a first run trained on [DocILE](https://docile.rossum.ai/), whose licence forbids redistribution. Model A never saw DocILE, but it isn't published either: it showed no detectable gain, and I haven't checked the licences that would apply. The trained models stay on the machine they were trained on.
- **No DocILE data,** nor anything derived from it: documents, labels, OCR text, predictions or per-document logs. Scripts that touch DocILE print only aggregate counts.
- **No real invoices,** nor their labels, text or individual answers. They come from public records (local government meeting packets from several US states and the FCC's Public Inspection Files), but only scores and a few short examples are published here.
- **No 03 invoices or OCR caches.** They come from the separate invoice-processing project's generator.

`.gitignore` is an allowlist, and `tests/test_repo_guard.py` fails if git ever tracks a weight file, a checkpoint, a dataset or archive, anything under `data/`, `runs/`, `logs/` or `tools/`, or a file over 10 MB.

## Running it

To reproduce, you need your own DocILE access (request it from the dataset's authors), 03's invoice generator and an NVIDIA GPU, because the scripts use CUDA. I used an RTX 5060 Ti with 8 GB. That was enough to train, but one six-page invoice ran out of memory, so more helps. `uv sync`, then see REPORT.md for each step's command. The tests run without any data: `uv run pytest` (tests that need data are skipped or use invented examples).

## Licence

MIT; see [LICENSE](LICENSE). It covers this repo's code and documents, not DocILE or the Qwen model, which have their own terms.
