"""OCR a folder of real invoices (FOLDER/pages/*.pdf) and pre-fill labels with the rules baseline.

Rules, not a model, pre-fill the labels, so neither side of the comparison writes its own answer key.
The invoices stay on this machine; prints counts only.

usage: python scripts/real_pilot_ocr.py FOLDER [cuda|cpu]
"""
import json
import sys
from pathlib import Path

from invoice_extract import Separator, Word, serialize_pages
from ocr03_cache import ocr_invoice
from rules_baseline import extract

def main():
    root = Path(sys.argv[1])
    from doctr.models import ocr_predictor
    import torch

    model = ocr_predictor(pretrained=True).to(torch.device("cuda:0" if sys.argv[2:] == ["cuda"] else "cpu"))
    (root / "ocr").mkdir(exist_ok=True)
    prefill = {}
    for pdf in sorted((root / "pages").glob("*.pdf")):
        cache = root / "ocr" / f"{pdf.stem}.json"
        if not cache.exists():
            cache.write_text(json.dumps(ocr_invoice(model, pdf)), encoding="utf-8")
        pages = json.loads(cache.read_text(encoding="utf-8"))
        text = serialize_pages([[Word(*w) for w in p["words"]] for p in pages], "tree",
                               [[Separator(*s) for s in p["separators"]] for p in pages])
        prefill[pdf.stem] = extract(text)
    (root / "prefill.json").write_text(json.dumps(prefill, indent=1), encoding="utf-8")
    filled = {f: sum(bool(v.get(f)) for v in prefill.values()) for f in next(iter(prefill.values()))}
    print(json.dumps({"invoices": len(prefill), "prefilled": filled}))


if __name__ == "__main__":
    main()
