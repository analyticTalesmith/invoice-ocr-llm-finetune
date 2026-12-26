# 06 Fine-tune: inbox

Items to triage when the 06 repo exists. These are not commitments.

## Closed: distill from DocILE's unlabeled set

- **Added:** 2026-12-14
- **Closed:** 2026-12-14
- **Idea:** Have Claude label documents from DocILE's ~1M unlabeled set, then train the local model on those labels.
- **Why closed:** Jon ruled that sending DocILE documents to Claude is redistribution to a third party, which the DocILE agreement forbids. Distillation would need Claude to see the documents, so it can't happen on DocILE. See "Risks for 06" in REPORT.md.
- **Still open:** A local model could do the labeling instead, for example a larger model run through Ollama. Revisit only if early runs show the model is short of data.
