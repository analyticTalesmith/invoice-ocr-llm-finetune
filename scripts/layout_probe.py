"""Probe the column reader on constructed layouts. Word boxes only; no real documents."""
import sys
sys.path.insert(0, "scripts")
from invoice_extract import Word, serialize_pages

H, CW = 10, 6  # word height, char width (px)

def block(x, y, lines, lh=14):
    out = []
    for i, line in enumerate(lines):
        cx = x
        for t in line.split():
            out.append(Word(t, cx, y + i * lh, cx + CW * len(t), y + i * lh + H))
            cx += CW * (len(t) + 1)
    return out

hdr = ["INVOICE Acme Widgets Ltd INV-1042 Date 2026-03-01"]
three = [["Acme Widgets Ltd", "1 Mill Lane", "Leeds LS1"],
         ["Bill to", "Pine Studio", "9 Oak Road"],
         ["Ship to", "Pine Studio Depot", "4 Elm Way"]]
two = [["Notes", "Pay in 30 days", "Bank 12-34-56"],
       ["Total due USD 2,482.83", "Tax 0.00", "Subtotal 2,482.83"]]

def page(gap, offset_right=0, lh=14):
    w = block(0, 0, hdr)
    y = H + gap
    for i, b in enumerate(three):
        w += block(i * 220, y + (offset_right * i), b, lh)
    y += 3 * lh + gap
    w += block(0, y, two[0], lh) + block(220, y + offset_right, two[1], lh)  # 1-wide + 2-wide
    return w

cases = {
    "spanning header, 3 cols, 2 cols; clear gaps between bands; columns offset": page(gap=20, offset_right=5),
    "same, but no whitespace between bands": page(gap=3, offset_right=5),
    "clear gaps, but side-by-side blocks share baselines": page(gap=20, offset_right=0),
}
for name, words in cases.items():
    print(f"\n== {name}")
    print(serialize_pages([words], layout="columns"))
