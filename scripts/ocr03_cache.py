"""OCR cache for 03's synthetic invoices: DocTR words and drawn separators, per page.

Covers the dev and heldout_template splits (03's test split is left alone). Writes one file per
invoice to data/ocr03/<id>.json:
  {"id", "pages": [{"words": [[text, left, top, right, bottom], ...],
                    "separators": [[axis, pos, start, end], ...]}]}
in page-relative coordinates. Reruns skip invoices already cached. Prints counts only.
03's invoices are synthetic and may be shared and sent to Claude.

usage: python scripts/ocr03_cache.py [cuda|cpu]
  cpu leaves the GPU to whatever else is using it (slower).
"""
import json
import sys
from pathlib import Path

from invoice_extract import Separator, Word, find_separators
from pilot_build import V1

OUT = Path("data/ocr03")
SPLITS = {"dev", "heldout_template"}


def ocr_invoice(model, pdf_path):
    """DocTR words and separators for each page of one PDF."""
    from doctr.io import DocumentFile
    images = DocumentFile.from_pdf(pdf_path.read_bytes())
    export = model(images).export()
    pages = []
    for image, page in zip(images, export["pages"]):
        words = [[w["value"], *w["geometry"][0], *w["geometry"][1]]
                 for block in page["blocks"] for line in block["lines"] for w in line["words"]
                 if w["value"].strip()]
        separators = [[s.axis, s.pos, s.start, s.end] for s in find_separators(image)]
        pages.append({"words": words, "separators": separators})
    return pages


def load(invoice_id):
    """(pages of Words, pages of Separators) for one cached invoice."""
    record = json.loads((OUT / f"{invoice_id}.json").read_text(encoding="utf-8"))
    pages = [[Word(*w) for w in page["words"]] for page in record["pages"]]
    separators = [[Separator(*s) for s in page["separators"]] for page in record["pages"]]
    return pages, separators


def main():
    from doctr.models import ocr_predictor
    import torch

    OUT.mkdir(parents=True, exist_ok=True)
    truths = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(V1.glob("inv-*.json"))]
    todo = [t for t in truths if t["split"] in SPLITS and not (OUT / f"{t['id']}.json").exists()]
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    model = ocr_predictor(pretrained=True).to(torch.device("cuda:0" if device == "cuda" else "cpu"))
    separators = 0
    for n, truth in enumerate(todo, 1):
        pages = ocr_invoice(model, V1 / f"{truth['id']}.pdf")
        separators += sum(len(p["separators"]) for p in pages)
        (OUT / f"{truth['id']}.json").write_text(json.dumps({"id": truth["id"], "pages": pages}), encoding="utf-8")
        if n % 100 == 0:
            print(json.dumps({"done": n, "of": len(todo)}), flush=True)
    print(json.dumps({"cached": len(list(OUT.glob("*.json"))), "new": len(todo),
                      "separators_per_new_invoice": round(separators / max(len(todo), 1), 1)}))


if __name__ == "__main__":
    main()
