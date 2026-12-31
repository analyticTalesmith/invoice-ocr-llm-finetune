"""Label-checking page for a folder of real invoices, served on this machine only (http://127.0.0.1:8765).

Shows each invoice beside the rules baseline's guesses; every save writes FOLDER/labels.json.

usage: python scripts/real_pilot_label.py FOLDER
"""
import json
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(sys.argv[1])
LABELS = ROOT / "labels.json"
PAGE = Path(__file__).with_suffix(".html")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def invoices():
    """[{id, images}] in a stable order; one image per page."""
    images = sorted((ROOT / "pages").glob("*.png"), key=lambda p: [int(n) for n in re.findall(r"\d+", p.stem)])
    return [{"id": pdf.stem, "images": [i.name for i in images if re.fullmatch(rf"{pdf.stem}(-\d+)?", i.stem)]}
            for pdf in sorted((ROOT / "pages").glob("*.pdf"))]


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, kind="application/json", status=200):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        image = re.fullmatch(r"/img/([a-z]+-\d+(?:-\d+)?\.png)", self.path)
        if self.path == "/":
            self.reply(PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/data":
            self.reply(json.dumps({"invoices": invoices(), "prefill": read_json(ROOT / "prefill.json"),
                                   "labels": read_json(LABELS)}).encode())
        elif image and (ROOT / "pages" / image[1]).exists():
            self.reply((ROOT / "pages" / image[1]).read_bytes(), "image/png")
        else:
            self.reply(b"{}", status=404)

    def do_POST(self):
        # Requiring JSON makes a browser refuse posts from other sites' pages.
        if self.path != "/save" or self.headers.get("Content-Type") != "application/json":
            return self.reply(b"{}", status=400)
        sent = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        labels = read_json(LABELS)
        labels[sent["id"]] = sent["label"]
        temporary = LABELS.with_suffix(".tmp")
        temporary.write_text(json.dumps(labels, indent=1, ensure_ascii=False), encoding="utf-8")
        temporary.replace(LABELS)
        self.reply(b'{"saved": true}')

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
