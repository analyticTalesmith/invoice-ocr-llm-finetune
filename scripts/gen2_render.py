"""Render part 2 synthetic invoices to PDFs, some of them scanned badly.

Each invoice is printed by the installed Edge browser, then either kept as a clean PDF or turned
into page images with scan damage. Writes OUT/pages/<id>.pdf, OUT/thumbs/<id>.png (first page) and
OUT/labels.json. Everything in them is invented.

usage: python scripts/gen2_render.py OUT COUNT [SEED]
"""
import json
import random
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import pypdfium2
from PIL import Image

from gen2_content import make_invoice, weighted
from gen2_page import page_html

EDGE = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
SCANS = {"clean": 53, "light": 35, "fax": 7, "poor": 5}
WORKERS = 6
PDFIUM = Lock()  # pypdfium2 isn't thread-safe


def print_pdf(page, pdf, profile):
    subprocess.run([EDGE, "--headless", "--disable-gpu", f"--user-data-dir={profile}", "--no-pdf-header-footer", "--no-first-run",
                    f"--print-to-pdf={pdf.resolve()}", page.resolve().as_uri()], check=True, capture_output=True, timeout=90)


def page_images(pdf, dpi=170):
    with PDFIUM:
        document = pypdfium2.PdfDocument(pdf)
        try:
            return [document[k].render(scale=dpi / 72).to_pil().convert("RGB") for k in range(len(document))]
        finally:
            document.close()


def scan(image, kind, rng):
    """Damage one page image the way a scanner or fax does."""
    noise = np.random.default_rng(rng.getrandbits(32))
    pixels = np.asarray(image).astype(np.float32)
    height, width = pixels.shape[:2]
    turn = cv2.getRotationMatrix2D((width / 2, height / 2), rng.uniform(-1.4, 1.4), rng.uniform(0.96, 1.0))
    pixels = cv2.warpAffine(pixels, turn, (width, height), borderValue=(255, 255, 255), flags=cv2.INTER_CUBIC)
    if kind == "fax":
        grey = cv2.cvtColor(np.clip(pixels, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        grey = cv2.GaussianBlur(grey, (0, 0), 0.7) + noise.normal(0, 22, grey.shape)
        black = np.where(grey > rng.uniform(140, 185), 255, 0).astype(np.uint8)
        black[noise.random(black.shape) < 0.0004] = 0
        return Image.fromarray(black).convert("RGB")
    strength = 1 if kind == "light" else 2.2
    pixels = cv2.GaussianBlur(pixels, (0, 0), 0.45 * strength) + noise.normal(0, 4 * strength, pixels.shape)
    shade = np.linspace(0, rng.uniform(4, 22) * strength, width, dtype=np.float32)
    pixels -= (shade if rng.random() < 0.5 else shade[::-1])[None, :, None]
    if kind == "poor":
        pixels = 128 + (pixels - 128) * rng.uniform(0.6, 0.85) + 14
        pixels[:, rng.randrange(width)] *= 0.55
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def main():
    out, count, seed = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    for folder in ("html", "raw", "pages", "thumbs"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    jobs, labels = [], {}
    for k in range(count):
        name, rng = f"syn-{seed + k}", random.Random(seed + k)
        invoice = make_invoice(rng)
        (out / "html" / f"{name}.html").write_text(page_html(invoice, rng), encoding="utf-8")
        labels[name] = invoice["labels"] | {"kind": invoice["kind"], "scan": weighted(rng, SCANS), "customer": invoice["customer"]["name"]}
        jobs.append((name, rng))

    def finish(job, profile):
        name, rng = job
        raw, final = out / "raw" / f"{name}.pdf", out / "pages" / f"{name}.pdf"
        print_pdf(out / "html" / f"{name}.html", raw, profile)
        images = page_images(raw)
        if labels[name]["scan"] == "clean":
            final.write_bytes(raw.read_bytes())
        else:
            images = [scan(image, labels[name]["scan"], rng) for image in images]
            images[0].save(final, save_all=True, append_images=images[1:], resolution=170)
        labels[name]["pages"] = len(images)
        images[0].resize((780, 1010)).save(out / "thumbs" / f"{name}.png")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp, ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(lambda k: [finish(job, f"{temp}/{k}") for job in jobs[k::WORKERS]], range(WORKERS)))
    (out / "labels.json").write_text(json.dumps(labels, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"invoices": count, "pages": sum(label["pages"] for label in labels.values())}))


if __name__ == "__main__":
    main()
