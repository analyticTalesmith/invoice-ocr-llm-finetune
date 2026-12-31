"""Build a real-invoice set's prompts from cached OCR, with private details removed.

usage: python scripts/real_pilot_build.py [FOLDER]   (default data/real_pilot)

Every model reads the same redacted layout-tree text. Bank numbers, emails, phone numbers and people's
names come out; FOLDER/names.txt (local only) lists what those rules miss: a name
per line, or any other text, a tab and the tag to put in its place.
Invoices that labels.json skips or doesn't list are left out. Writes FOLDER/pilot.jsonl and preview.txt (what
would be sent to Claude). Prints counts only.
"""
import json
import re
import sys
from pathlib import Path

from invoice_extract import SYSTEM_PROMPT, Separator, Word, serialize_pages

EMAIL = re.compile(r"\S+@\S+")
PHONE = re.compile(r"(?<![\w-])(?:\+?1[ .-]?)?(?:\(\d{3}\):? ?|\d{3}[ .-])\d{3}[ .-]?\d{4}(?![\w-])"
                   r"|(?<=\+1)\d{10}\b|\+1\d{10}\b|(?<![\w-])(?:813|863|727|352|407|321|941)\d{7}(?![\w-])")
BANK_LINE = re.compile(r"\b(?:routing|ABA|ACH|EFT|wire|swift|bank)\b", re.IGNORECASE)
ACCOUNT_LINE = re.compile(r"\bacc(?:oun)?t\b", re.IGNORECASE)
PIN = re.compile(r"(\b(?:PIN|Security Code)\b[^\d]{0,40})\d{4}\b")
PERSON_LABEL = re.compile(r"(\b(?:attention|attn|account executive)\b\W*)"
                          r"(?!accounts? payable)([A-Z][\w'.-]+(?: [A-Z][\w'.-]+){1,2})", re.IGNORECASE)


def redact(text, names):
    """`text` without emails, phone numbers, bank numbers or people's names."""
    for entry in names:
        name, _, tag = entry.partition("\t")
        text = re.sub(r"\s+".join(map(re.escape, name.split())), tag or "[name]", text, flags=re.IGNORECASE)
    text = PIN.sub(r"\1[pin]", text)
    lines, raw = [], text.split("\n")
    for i, line in enumerate(raw):
        beside_bank = ACCOUNT_LINE.search(line) and BANK_LINE.search("\n".join(raw[max(i - 1, 0):i + 2]))
        line = PHONE.sub("[phone]", EMAIL.sub("[email]", line))
        if BANK_LINE.search(line) or beside_bank:
            line = re.sub(r"(?<![\w-])\d{5,17}(?![\w-])", "[bank number]", line)
        lines.append(PERSON_LABEL.sub(_drop_person, line))
    return "\n".join(lines)


def _drop_person(match):
    words = match[2].split()
    kept = " ".join(words[2:]) if len(words) > 2 else ""  # "Pat Jones Deal": the third word may be a label
    return f"{match[1]}[name]{' ' + kept if kept else ''}"


def main(root):
    names = [n for n in (root / "names.txt").read_text(encoding="utf-8").splitlines() if n.strip()]
    labels = json.loads((root / "labels.json").read_text(encoding="utf-8"))
    rows, counts = [], {}
    for path in sorted((root / "ocr").glob("*.json")):
        if path.stem not in labels or labels[path.stem].get("skipped"):
            continue
        pages = json.loads(path.read_text(encoding="utf-8"))
        text = redact(serialize_pages([[Word(*w) for w in p["words"]] for p in pages], "tree",
                                      [[Separator(*s) for s in p["separators"]] for p in pages]), names)
        for tag in re.findall(r"\[(?:name|phone|email|bank number|account number|case number|pin)\]", text):
            counts[tag] = counts.get(tag, 0) + 1
        rows.append({"id": path.stem, "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                                                   {"role": "user", "content": text}]})
    (root / "pilot.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (root / "preview.txt").write_text("\n\n".join(f"===== {r['id']} =====\n{r['messages'][1]['content']}" for r in rows),
                                      encoding="utf-8")
    print(json.dumps({"invoices": len(rows), "removed": counts}))


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "data/real_pilot"))
