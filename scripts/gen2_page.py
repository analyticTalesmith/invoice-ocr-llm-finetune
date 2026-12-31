"""Lays out one part 2 synthetic invoice as a US Letter HTML page.

There are no fixed templates. Each page picks its own fonts, colours, header, party blocks, tables,
totals, notes and marks, so two invoices share a layout only by chance.
"""
import re
from datetime import timedelta
from html import escape

from gen2_content import digits, format_date, money, person, phone
from gen2_lists import PLACES

SANS = ["Arial", "Calibri", "Segoe UI", "Verdana", "Tahoma", "Trebuchet MS", "Franklin Gothic Medium", "Bahnschrift"]
SERIF = ["Times New Roman", "Cambria", "Palatino Linotype", "Sylfaen"]
MONO = ["Courier New", "Consolas", "Lucida Console"]
DISPLAY = ["Impact", "Arial Black", "Segoe Script", "Gabriola", "Bahnschrift", "Trebuchet MS", "Verdana", "Cambria", "Comic Sans MS"]
FIRM_LINES = {"law": ["Attorneys at Law", "ATTORNEYS AT LAW", "Counselors at Law"], "engineering": ["Engineers - Surveyors - Planners", "Consulting Engineers"],
              "accounting": ["Certified Public Accountants", "CPAs and Advisors"], "management": ["Association Management", "Property Management Services"]}
HAND = ["Ink Free", "Segoe Print", "Segoe Script", "MV Boli"]
ACCENTS = ["#1f4e79", "#2e7d32", "#8b1e1e", "#444", "#000", "#00695c", "#6a3d9a", "#b35900", "#0b7fab", "#5b6b2f", "#a3123f", "#37474f"]
SHAPES = ['<circle cx="30" cy="30" r="26" fill="{a}"/><path d="M14 38 Q30 8 46 38 Z" fill="{b}"/>',
          '<path d="M30 3 L55 13 V32 Q53 50 30 58 Q7 50 5 32 V13 Z" fill="{a}"/><path d="M18 30 l9 10 l16 -20" stroke="{b}" stroke-width="6" fill="none"/>',
          '<path d="M30 4 Q58 26 30 56 Q2 26 30 4 Z" fill="{a}"/><path d="M30 14 V54" stroke="{b}" stroke-width="3"/>',
          '<path d="M30 4 C44 24 50 32 50 40 A20 18 0 0 1 10 40 C10 32 16 24 30 4 Z" fill="{a}"/>',
          '<path d="M30 3 L54 17 V43 L30 57 L6 43 V17 Z" fill="none" stroke="{a}" stroke-width="6"/><circle cx="30" cy="30" r="9" fill="{b}"/>',
          '<rect x="4" y="4" width="52" height="52" fill="{a}"/><path d="M12 46 L26 18 L36 36 L42 26 L50 46 Z" fill="{b}"/>',
          '<path d="M4 34 Q17 20 30 34 T56 34" stroke="{a}" stroke-width="7" fill="none"/><path d="M4 48 Q17 34 30 48 T56 48" stroke="{b}" stroke-width="5" fill="none"/>',
          '<path d="M34 2 L10 34 H28 L22 58 L50 24 H32 Z" fill="{a}"/>']

NOTICES = ["Our mailing address has changed. Please update your records.", "We never change our bank details by email. Call us if you get such a request.", "Prices for materials went up on the first of the month.", "Offices close at noon on the day before a holiday.",
           "Certificates of insurance are sent on request.", "Quotes are good for thirty days.", "A copy of this document was sent to the property manager.", "Keep pets indoors for two hours after treatment.", "We are hiring. Ask your technician about open positions.",
           "Return unused parts within fifteen days for credit, less a restocking fee.", "Please report damage within 48 hours of the visit.", "Paper copies cost $3.00 each starting next quarter."]
WORK_NOTES = ["Checked in with the front desk on arrival.", "Two locations could not be reached because of parked cars.", "Replaced worn parts and tested twice.", "Readings were within the normal range.", "Left a door tag at the entry.",
              "Customer asked for a quote on the remaining items.", "Cleared debris from the drain near the north gate.", "Found minor damage from the last storm; photos on file.", "Equipment is near the end of its service life.",
              "Will return next week to finish the back section.", "Used 3.5 units at a rate of 2 per 1,000 sq ft.", "No access to the pump room; key 14 did not work."]
TERMS = ["Payment is due by the date shown above unless another date has been agreed in writing.", "Balances left unpaid after thirty days accrue interest at the highest rate the law allows, up to 18% a year.",
         "The customer agrees to pay reasonable collection costs, including attorney fees, if an unpaid balance goes to collection.", "Materials remain the property of the seller until this invoice is paid in full.",
         "Any dispute about the work described here must be raised in writing within ten business days of the invoice date.", "Returned checks are subject to a $35.00 fee.", "Prices exclude permits, taxes and disposal unless they are listed.",
         "The seller is not responsible for delays caused by weather, shortages or restricted access to the property.", "Changes to the scope of work require a signed change order and may affect the price.",
         "Our liability is limited to the amount paid for the services on this invoice.", "Please send tax exemption certificates to our billing office before the due date."]

BILL_FACTS = ["An estimated reading is used when our staff cannot reach the meter. The next actual reading corrects any difference.", "Fuel charges pass through what we pay for fuel, with no markup.", "The base charge covers meters, billing and upkeep and is owed even when nothing is used.",
              "If you smell gas or see a downed line, leave the area first and then call the emergency number.", "Pay by phone, by mail, online or at the front counter on weekdays from 8 to 5.", "Payments made after the due date may carry a late fee and will show on the next bill.",
              "A deposit may be required to restore service after disconnection.", "Rates changed on the first of the year. A full schedule is available at our office.", "To dispute a bill, write to us before the due date and pay the part you agree with.",
              "Payment assistance is available for customers who qualify.", "Trees near lines are trimmed every three years. We leave a notice before work begins."]


def page_html(inv, rng):
    look = _look(rng, inv["kind"])
    body = {"utility": _utility, "tv": _tv, "letter": _letter}.get(inv["kind"], _form)(inv, rng, look)
    return f"<!doctype html><html><head><meta charset='utf-8'><style>{_css(look)}{_handwriting(rng) if inv['handwritten'] else ''}</style></head><body>{body}{_marks(inv, rng)}</body></html>"


def _handwriting(rng):
    """Style that turns every amount into pen on a printed form."""
    return f"/*handwritten*/tr:not(.bar)>td.n,p b{{font:{rng.choice([14, 17, 20])}pt '{rng.choice(HAND)}'!important;color:{rng.choice(['#222', '#1a2f8a', '#444'])};transform:rotate({rng.uniform(-5, 4):.1f}deg)}}"


def _look(rng, kind):
    family = rng.choice(rng.choices([SANS, SERIF, MONO], weights=[62, 33, 5] if kind != "letter" else [35, 62, 3])[0])
    plain = rng.random() < 0.4
    look = {"font": family, "head_font": family if rng.random() < 0.7 else rng.choice(SANS + SERIF), "size": rng.choice([9, 9.5, 10, 10.5, 11, 12]) - (1 if family in ("Verdana", "Courier New") else 0),
            "accent": "#000" if plain else rng.choice(ACCENTS), "shade": rng.choice(["#e4e4e4", "#d0d0d0", "#f1f1f1", "#cfe0ee", "#dfead9", "#fff"]) if not plain else rng.choice(["#ddd", "#bbb", "#fff"]),
            "leading": rng.choice([1.15, 1.25, 1.35, 1.5]), "title": rng.choice([18, 22, 26, 32]), "gap": rng.choice([8, 14, 20, 30]), "margin": rng.choice([0.35, 0.5, 0.65, 0.8]),
            "table": rng.choice(["grid", "rules", "shaded", "dark", "bare", "zebra", "tall"]), "upper": rng.random() < 0.3}
    if rng.random() < {"tv": 0.75, "simple": 0.12, "utility": 0.5, "trade": 0.28}.get(kind, 0.24):
        look |= {"dense": True, "size": rng.choice([6.5, 7, 7, 7.5, 8]), "leading": rng.choice([1.05, 1.12, 1.2]), "gap": rng.choice([4, 6, 9]), "margin": rng.choice([0.3, 0.35, 0.45]), "title": rng.choice([13, 16, 20])}
    return look


def _sender(v, rng, look, logo_chance=0.6):
    """(logo, name and address), printing the vendor's name where its `where` says."""
    has_logo = v["where"] == "logo" or bool(v["logo"]) or (v["where"] == "usual" and rng.random() < logo_chance)
    spell = v["where"] == "usual" and (bool(v["logo"]) or not has_logo or " dba " in v["name"] or rng.random() < 0.55)
    return _logo(v, rng, look) if has_logo else "", _vendor_text(v, rng, spell)


def _payee(v):
    """Name and address that payments go to."""
    return _lines([v["name"].split(" dba ")[0] if v["remit_name"] is None else v["remit_name"]] + v["remit"])


def _footer(v, rng):
    if v["where"] != "foot":
        return ""
    return f"<div class='{rng.choice(['c', '', 'c small'])}' style='margin-top:{rng.choice([20, 60, 120])}px;border-top:1px solid #777;padding-top:5px'>{escape(v['name'])} {rng.choice(['|', '-', '•'])} {v['phone']} {rng.choice(['', '| ' + v['web']])}</div>"


def _css(k):
    dark = f"background:{k['accent']};color:#fff"
    head = {"dark": dark, "grid": f"background:{k['shade']};border:1px solid #333", "tall": f"background:{k['shade']};border:1px solid #333", "shaded": f"background:{k['shade']}",
            "zebra": f"background:{k['shade']}", "rules": "border-bottom:2px solid #333", "bare": ""}[k["table"]]
    cell = {"grid": "border:1px solid #555", "tall": "border-left:1px solid #333;border-right:1px solid #333", "rules": "border-bottom:1px solid #bbb", "dark": "border-bottom:1px solid #ddd"}.get(k["table"], "")
    return f"""@page{{size:8.5in 11in;margin:{k['margin']}in}}*{{box-sizing:border-box}}
body{{margin:0;position:relative;font:{k['size']}pt/{k['leading']} '{k['font']}',sans-serif;color:#111;-webkit-print-color-adjust:exact}}
.row{{display:flex;justify-content:space-between;gap:24px;margin-bottom:{k['gap']}px}}.title{{font-family:'{k['head_font']}';font-size:{k['title']}pt;color:{k['accent']};line-height:1.1}}
table{{border-collapse:collapse}}td,th{{padding:3px 7px;vertical-align:top;text-align:left}}.items{{width:100%;margin-bottom:{k['gap']}px}}.items th{{{head};{'text-transform:uppercase;font-size:88%' if k['upper'] else ''}}}
.items td{{{cell}}}.items tr{{break-inside:avoid}}{'.items tr:nth-child(even) td{background:#f0f0f0}' if k['table'] == 'zebra' else ''}{'.items{border:1px solid #333}' if k['table'] == 'tall' else ''}
.n{{text-align:right!important;white-space:nowrap}}.lab{{font-weight:bold}}.bar{{{dark};padding:3px 8px;font-weight:bold}}.box{{border:1px solid #444;padding:6px 9px}}.cells td,.cells th{{border:1px solid #444;text-align:center}}.cells th{{background:{k['shade']}}}
.vn{{font-weight:bold;font-size:115%}}.small{{font-size:82%}}.c{{text-align:center}}.r{{text-align:right}}.gap{{margin-bottom:{k['gap']}px}}.abs{{position:absolute;white-space:nowrap}}.keep{{break-inside:avoid}}"""


def _lines(parts):
    return "<br>".join(escape(str(p)) for p in parts if p)


def _logo(v, rng, look):
    """A made-up logo: a shape, a wordmark in a display face, or both."""
    a, b = look["accent"] if look["accent"] != "#000" else rng.choice(ACCENTS), rng.choice(["#fff", "#f2c14e", "#9ad0ec", "#c5e1a5"])
    mark = f'<svg width="{rng.choice([44, 56, 72])}" viewBox="0 0 60 60">{rng.choice(SHAPES).format(a=a, b=b)}</svg>'
    words = v["logo"] or v["name"].split(" dba ")[-1]
    face = f"font-family:'{rng.choice(DISPLAY)}';color:{a};line-height:1;font-size:{rng.choice([15, 18, 22, 26]) if len(words) < 30 else 14}pt;font-weight:{rng.choice([400, 700])};letter-spacing:{rng.choice([-1, 0, 0, 2])}px"
    if rng.random() < 0.3 and " " in words:
        cut = words.index(" ")
        text = f"{escape(words[:cut])}<br><span style='font-size:62%'>{escape(words[cut + 1:])}</span>"
    else:
        text = escape(words)
    tag = f"<div style='font:italic 7pt Arial;letter-spacing:0'>{escape(v['note'] or v['tagline'])}</div>" if v["note"] or rng.random() < 0.35 else ""
    word = f"<div style=\"{face}\">{text}{tag}</div>"
    if rng.random() < 0.15:
        word = f"<div style='background:{a};padding:9px 14px;border-radius:{rng.choice([0, 6, 18])}px'>{word.replace('color:' + a, 'color:#fff')}</div>"
    return f"<div style='display:flex;align-items:center;gap:9px;max-width:4in'>{mark if rng.random() < 0.72 else ''}{word}</div>"


def _vendor_text(v, rng, name=True):
    title = escape(v["name"] + (f" {v['store']}" if v.get("store") else ""))
    contact = rng.sample([rng.choice(["", "Tel ", "Phone: "]) + v["phone"], v["email"], v["web"]], rng.randint(0, 3))
    if rng.random() < 0.2:
        contact.append(f"License {v['license']}")
    if rng.random() < 0.2:
        contact.append(f"Tax ID {v['tax_id']}")
    joined = [" | ".join(contact)] if contact and rng.random() < 0.3 else contact
    if v.get("dept"):
        contact.insert(0, v["dept"])
    return "<div>" + (f"<span class='{rng.choice(['vn', 'vn', 'lab', ''])}'>{title}</span><br>" if name else "") + _lines(v["address"] + joined) + "</div>"


def _buyer(inv, rng, look):
    c, label = inv["customer"], inv["words"]["bill_to"]
    who = [c["name"], c["care_of"], c["attention"]]
    if c["manager_first"]:
        who = [c["attention"], c["care_of"][4:], rng.choice(["", "For: ", "RE: "]) + c["name"]]
    elif rng.random() < 0.25:
        who = [c["attention"], c["name"], c["care_of"]]
    text, style = _lines(who + c["address"]), rng.choice(["plain", "plain", "box", "bar", "inline"])
    if style == "inline":
        return f"<div><span class='lab'>{escape(label)}</span> {text}</div>"
    head = f"<div class='{'bar' if style == 'bar' else 'lab'}'>{escape(label)}</div>" if label else ""
    return f"<div style='min-width:2.6in'>{head}<div class='{'box' if style == 'box' else ''}'>{text}</div></div>"


def _site(inv, rng):
    label = rng.choice(["Ship To", "Service Address:", "Job Address", "Work Location", "Property", "Service At:"])
    return f"<div><div class='lab'>{label}</div>{_lines([inv['customer']['name'].split(' - ')[0]] + inv['customer']['site'])}</div>"


def _facts(inv, rng):
    """(label, value) pairs for the invoice's details, with distractors mixed in."""
    w = inv["words"]
    must = ([(w["number"], inv["number"])] if inv["number"] else []) + [(w["date"], inv["date"])]
    if rng.random() < 0.35:
        must.reverse()
    maybe = [(w["due"], inv["due_date"], 0.55), ("Terms", rng.choice(["Net 30", "Net 15", "Due on receipt", "Upon Receipt", "Net 10"]), 0.4), (rng.choice(["Customer #", "Account #", "Account Number:", "Customer ID", "Client No."]), inv["account"], 0.18),
             (rng.choice(["P.O. No.", "PO #", "P.O. Number"]), rng.choice(["", "", digits(rng, 6)]), 0.3), (rng.choice(["Order #", "Work Order", "Job #", "Project No."]), digits(rng, 6), 0.18),
             (rng.choice(["Rep", "Sales Rep", "Technician"]), person(rng), 0.12)]
    return must + [(label, value) for label, value, chance in maybe if rng.random() < chance]


def _details(inv, rng, look):
    facts, style = _facts(inv, rng), rng.choice(["pairs", "pairs", "across", "stacked", "banner", "lines", "boxes"])
    e = [(escape(a), escape(b)) for a, b in facts]
    if style == "pairs":
        align = rng.choice(["r", ""])
        return "<table>" + "".join(f"<tr><td class='lab {align}'>{a}</td><td class='{align}'>{b}</td></tr>" for a, b in e) + "</table>"
    if style == "across":
        rows = [e[k:k + 3] for k in range(0, len(e), 3)]
        return "".join("<table class='cells'><tr>" + "".join(f"<th>{a or '&nbsp;'}</th>" for a, _ in r) + "</tr><tr>" + "".join(f"<td>{b or '&nbsp;'}</td>" for _, b in r) + "</tr></table>" for r in rows)
    if style == "stacked":
        return "<div class='r'>" + "".join(f"<div class='small' style='background:{look['shade']};padding:1px 8px;text-align:center'>{a}</div><div class='c'>{b}</div>" for a, b in e) + "</div>"
    if style == "banner":
        return f"<div style='min-width:2.7in'><div class='bar'>{' '.join(e[0])}</div>" + "".join(f"<div style='display:flex;justify-content:space-between;gap:20px;padding:2px 8px;background:#f3f3f3'><span>{a}</span><span>{b}</span></div>" for a, b in e[1:]) + "</div>"
    if style == "boxes":
        return "<div>" + "".join(f"<div class='box c' style='margin-bottom:-1px'>{b if not a or rng.random() < 0.2 else a + ' ' + b}</div>" for a, b in e) + "</div>"
    return "<div>" + "<br>".join(f"{a} {b}" for a, b in e) + "</div>"


def _header(inv, rng, look):
    """Vendor, title, details and buyer in one of many arrangements."""
    v = inv["vendor"]
    title = f"<div class='title'>{rng.choice(['INVOICE', 'INVOICE', 'Invoice', 'Invoice', 'Invoice', 'invoice', 'Service Invoice', 'Work Order / Invoice', 'Statement', 'BILL'])}</div>" if rng.random() < 0.85 else ""
    logo, sender = _sender(v, rng, look)
    details, buyer, site = _details(inv, rng, look), _buyer(inv, rng, look), _site(inv, rng) if rng.random() < 0.3 else ""
    pick = rng.choices(range(8), weights=[24, 14, 16, 5, 14, 5, 14, 5])[0]
    if pick == 7:
        look["low_vendor"] = f"<div class='row' style='margin-top:24px'>{sender}{logo}</div>"
        return f"<div class='row'>{title}{details}</div><div class='row'>{buyer}{site}</div>"
    if pick == 0:
        return f"<div class='row'><div>{logo}{sender}</div><div class='r'>{title}{details}</div></div><div class='row'>{buyer}{site}</div>"
    if pick == 1:
        return f"<div class='c gap'><div style='display:inline-block'>{logo}</div>{sender}</div><div class='row'><div>{title}{buyer}</div>{details}</div>"
    if pick == 2:
        return f"<div class='row'><div>{title}{sender}</div>{logo}</div><div class='row' style='background:{look['shade']};padding:12px'>{buyer}{site}</div><div class='gap'>{details}</div>"
    if pick == 3:
        return f"<div class='row'>{details}<div>{title}</div></div><div class='row'>{buyer}<div>{logo}{sender}</div></div>"
    if pick == 4:
        return f"<div class='row'>{title}{logo}</div><div class='row'>{sender}{buyer}{details}</div>"
    if pick == 5:
        return f"<div class='row'>{buyer}<div>{title}{details}</div></div><div class='row'><div><span class='lab'>{rng.choice(['From', 'Remit to:', 'Please make checks payable to:', 'Vendor'])}</span>{logo}{sender}</div>{site}</div>"
    return f"<div class='row'><div>{logo or sender}</div><div class='r'>{sender if logo else ''}</div></div><div class='bar gap'>{title.replace('title', 'x') or '&nbsp;'}</div><div class='row'>{buyer}{details}</div>"


def _items(inv, rng, look):
    s = inv["symbol"] if rng.random() < 0.75 else ""
    decimals = "" if any(isinstance(x["qty"], float) for x in inv["lines"]) else rng.choice(["", "", ".00", ".0"])
    cols = [("Description", lambda x: x["text"], "detail")]
    if rng.random() < 0.6:
        cols.append((rng.choice(["Qty", "Quantity", "Hours", "Units"]), lambda x: f"{x['qty']}{decimals}", "n"))
        if rng.random() < 0.85:
            cols.append((rng.choice(["Rate", "Unit Price", "Price", "Price Each"]), lambda x: money(x["price"], s), "n"))
    if rng.random() < 0.2:
        cols.insert(0, (rng.choice(["Item", "SKU", "Code", "Task"]), lambda x: x["code"], ""))
    if rng.random() < 0.25:
        cols.insert(0, (rng.choice(["Date", "Service Date", "Serviced"]), lambda x: format_date(x["day"], inv["date_style"]), ""))
    if rng.random() < 0.12:
        cols.append(("Tax", lambda x: rng.choice(["", "N"]), "n"))
    cols.append((rng.choice(["Amount", "Total", "Ext. Price", "Line Total", "Cost"]), lambda x: money(x["amount"], s), "n"))
    head = "".join(f"<th class='{c}'>{name}</th>" for name, _, c in cols)
    rows = "".join("<tr>" + "".join(f"<td class='{c}'>{escape(str(get(x)))}{'<br>' + escape(x['detail']) if c == 'detail' else ''}</td>" for _, get, c in cols) + "</tr>" for x in inv["lines"])
    if len(inv["lines"]) > 18 and rng.random() < 0.5:
        head = f"<th colspan='{len(cols)}'>{rng.choice(['Continued', 'Invoice detail', 'Account'])} {inv['number'] or inv['account']} &nbsp; {inv['date']}</th></tr><tr>" + head
    if len(inv["lines"]) < 9 and (look["table"] == "tall" or rng.random() < (0.4 if look.get("dense") else 0.15)):
        rows += ("<tr>" + "<td>&nbsp;</td>" * len(cols) + "</tr>") * rng.randint(4, 30 if look.get("dense") else 22)
    return f"<table class='items'><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>"


def _totals(inv, rng, look):
    w, s, rows = inv["words"], inv["symbol"], []
    if inv["tax"] or inv["adjustments"] or rng.random() < 0.4:
        rows.append((rng.choice(["Subtotal", "Sub-Total", "SUBTOTAL"]), money(inv["subtotal"], s)))
        if inv["tax"] or rng.random() < 0.5:
            rows.append((rng.choice(["Tax", "Sales Tax", "Sales Tax (7.5%)" if not inv["tax"] else "State & local tax"]), money(inv["tax"], s)))
    if inv["adjustments"]:
        rows += [(w["gross"], money(inv["gross"], s))] + [(label, money(cents, s)) for label, cents in inv["adjustments"]] + [(w["due_total"], money(inv["due"], s))]
    else:
        rows.append((w["one_total"], money(inv["due"], s)))
        if rng.random() < 0.2:
            rows += [("Payments/Credits", money(0, s)), ("Balance Due", money(inv["due"], s))]
    style = rng.choice(["right", "right", "right", "grid", "bar", "prose"])
    if style == "prose" and len(rows) == 1:
        return f"<p>{rng.choice(['Please remit', 'The amount due for the services above is', 'Total for this invoice:'])} <b>{rows[0][1]}</b>.</p>"
    last = len(rows) - 1
    body = "".join(f"<tr class='{'bar' if style == 'bar' and k == last else ''}' style='{'font-weight:bold;font-size:112%' if k == last else ''}'><td>{escape(a)}</td><td class='n'>{b}</td></tr>" for k, (a, b) in enumerate(rows))
    return f"<div class='keep gap' style='display:flex;justify-content:{rng.choice(['flex-end', 'flex-end', 'flex-end', 'center'])}'><table class='{'cells' if style == 'grid' else ''}'>{body}</table></div>"


def _remit(inv, rng):
    v = inv["vendor"]
    return f"<div class='gap'><span class='lab'>{rng.choice(['Remit To:', 'Please remit payment to:', 'Mail payments to:', 'Make checks payable to:'])}</span><br>{_payee(v)}</div>"


def _notes(inv, rng, look):
    v, parts = inv["vendor"], []
    if v["remit_name"] or rng.random() < 0.4:
        parts.append(_remit(inv, rng))
    if rng.random() < 0.14:
        cells = [money(inv["due"], ""), "0.00", "0.00", "0.00", money(inv["due"], "")]
        parts.append("<table class='cells gap'><tr>" + "".join(f"<th>{h}</th>" for h in ("Current", "31-60 Days", "61-90 Days", "Over 90", "Balance")) + "</tr><tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr></table>")
    if inv["kind"] == "letter" and look.get("dense"):
        parts.append(_extras(inv, rng, look))
    choices = ["Thank you for your business!", "A finance charge of 1.5% per month applies to balances over 30 days.", f"Questions about this invoice? Call {v['phone']}.", "Please include the invoice number on your check.",
               f"To pay by ACH: routing 000000000, acct. {digits(rng, 9)}.", "All work is complete. We appreciate the opportunity to serve you." if inv["kind"] in ("trade", "simple") else "Please direct billing questions to our office.", f"State license {v['license']}.",
               "This invoice is subject to the terms and conditions of the service agreement between the parties. Claims must be made in writing within ten days.", f"Visit {v['web']} to pay online."]
    parts += [f"<div class='{rng.choice(['small', 'c', '', 'c small'])}'>{escape(t)}</div>" for t in rng.sample(choices, rng.choice([0, 1, 1, 2, 3]))]
    if rng.random() < 0.15:
        parts.append("<div class='small' style='margin-top:14px'><b>Terms and conditions</b><br>" + " ".join(rng.sample(TERMS, rng.randint(4, len(TERMS)))) + "</div>")
    parts.append(_footer(v, rng))
    return "".join(parts)


def _form(inv, rng, look):
    about = f"<div class='gap'>{rng.choice(['Project:', 'RE:', 'Job:', 'For services at'])} {escape(rng.choice(PLACES))} {rng.choice(['Clubhouse', 'Phase 2', 'Main Entrance', 'Building C', 'common areas'])}</div>" if rng.random() < 0.2 else ""
    parent = f"<div class='small'>A publication of {escape(inv['vendor']['parent'])}</div>" if inv["kind"] == "newspaper" and inv["vendor"]["parent"] else ""
    if inv["kind"] == "simple":
        look["table"] = "bare"
    top = _header(inv, rng, look)
    if look.get("dense"):
        top += _bands(inv, rng, look)
        about += _work_notes(inv, rng) if inv["kind"] != "newspaper" else ""
        look["low_vendor"] = look.get("low_vendor", "") + _extras(inv, rng, look) + (_sign_off(rng) if inv["kind"] != "newspaper" else "")
    return top + parent + about + _items(inv, rng, look) + _totals(inv, rng, look) + look.get("low_vendor", "") + _notes(inv, rng, look)


def _extras(inv, rng, look):
    """The blocks that crowd real invoices: other open bills, contacts, ways to pay, notices and a payment slip."""
    v, day, style = inv["vendor"], inv["day"], inv["date_style"]

    def open_bills():
        rows = "".join(f"<tr><td>{digits(rng, 6)}</td><td>{format_date(day - timedelta(days=rng.randint(20, 160)), style)}</td><td class='n'>{money(rng.randint(3000, 900000), '')}</td><td>{rng.choice(['Open', 'Paid', 'In review', 'Partial'])}</td></tr>" for _ in range(rng.randint(2, 9)))
        return f"<b>{rng.choice(['Recent activity', 'Other invoices', 'Open items'])} (not included in this invoice)</b><table class='cells'><tr><th>Reference</th><th>Dated</th><th>Amount</th><th>Status</th></tr>{rows}</table>"

    def contacts():
        desks = rng.sample(["Billing", "Dispatch", "After hours", "Claims", "New service", "Safety office", "Fax", "Parts counter", "Collections", "Human resources"], rng.randint(4, 8))
        return "<b>Contact us</b><table>" + "".join(f"<tr><td>{d}</td><td>{phone(rng)}</td><td>{rng.choice(['', 'ext. ' + digits(rng, 3), person(rng)])}</td></tr>" for d in desks) + "</table>"

    def ways_to_pay():
        ways = ["Check: write the invoice number on the memo line.", "Card: a 3% fee applies to payments by credit card.", f"ACH: routing 000000000, acct. {digits(rng, 10)}, send remittance by email.", "In person: weekdays 8:30 to 4:30, closed for lunch.",
                "Autopay: sign the form on the back and attach a voided check.", "Overnight mail: use the street address, not the PO box."]
        return "<b>Ways to pay</b>" + "".join(f"<div>&bull; {w}</div>" for w in rng.sample(ways, rng.randint(3, 6)))

    def notices():
        return f"<b>{rng.choice(['Important notices', 'Please read', 'Messages'])}</b><br>" + "<br>".join(rng.sample([n for n in NOTICES if inv["kind"] in ("trade", "simple") or not re.search("pets|parts|damage|technician|materials", n)], rng.randint(3, 6)))

    def coding():
        rows = "".join(f"<tr><td>{digits(rng, 3)}-{digits(rng, 5)}-{digits(rng, 4)}</td><td>{rng.choice(['Operations', 'Repairs', 'Grounds', 'Admin', 'Reserve', 'Capital'])}</td><td>&nbsp;</td><td>&nbsp;</td></tr>" for _ in range(rng.randint(2, 6)))
        return f"<b>For customer use</b><table class='cells'><tr><th>GL code</th><th>Fund</th><th>Approved by</th><th>Date</th></tr>{rows}</table>"

    blocks = [make() for make in rng.sample([open_bills, contacts, ways_to_pay, notices, coding], rng.choice([1, 1, 2, 2, 3, 4]))]
    out = ""
    for k in range(0, len(blocks), 2):
        pair = "".join(f"<div class='{rng.choice(['box', ''])}' style='flex:1'>{b}</div>" for b in blocks[k:k + 2])
        out += f"<div class='row keep'>{pair}</div>"
    if v["where"] == "usual" and rng.random() < 0.45:
        buyer = inv["customer"]
        out += (f"<div class='keep' style='border-top:1px dashed #555;margin-top:12px;padding-top:6px'><div class='c'>{rng.choice(['Detach here and mail with your payment', 'Cut along this line. Keep the top part for your records.', 'PAYMENT SLIP'])}</div>"
                f"<div class='row'><div>{_lines([buyer['name'], buyer['care_of']] + buyer['address'])}</div><div>{_payee(v)}</div><table class='cells'><tr><th>{inv['words']['due']}</th><td>{inv['due_date']}</td></tr>"
                f"<tr><th>Amount Due</th><td>{money(inv['due'], inv['symbol'])}</td></tr><tr><th>Amount enclosed</th><td>&nbsp;</td></tr></table></div></div>")
    return out


def _bands(inv, rng, look):
    """Rows of small labelled boxes, many of them empty, as on printed service forms."""
    known = {"Order": digits(rng, 6), "Route": str(rng.randint(1, 60)), "Arrived": f"{rng.randint(7, 11)}:{rng.randint(10, 59)} AM", "Left": f"{rng.randint(1, 5)}:{rng.randint(10, 59)} PM", "Tech": person(rng), "Ordered by": person(rng),
             "Last visit": format_date(inv["day"] - timedelta(days=rng.randint(28, 95)), inv["date_style"]), "Work done": format_date(inv["day"] - timedelta(days=rng.randint(1, 9)), inv["date_style"]),
             "Next visit": format_date(inv["day"] + timedelta(days=rng.randint(20, 90)), inv["date_style"]), "Branch": rng.choice(PLACES), "Terms": rng.choice(["Net 30", "On receipt"]), "Ship via": rng.choice(["Our truck", "Ground", "Pickup"]),
             "Unit": digits(rng, 4), "Zone": rng.choice("ABCDEF"), "Permit": digits(rng, 5), "Gate": "", "Map": "", "PO": "", "Weather": rng.choice(["Clear", "Rain", "Wind 5 mph"]), "Crew": str(rng.randint(1, 6)), "Freight": "Prepaid", "Dept": "", "Tax code": rng.choice(["EX", "NT", "01"])}
    names = rng.sample(list(known), rng.randint(8, 20))
    width, out = rng.randint(4, 7), ""
    for k in range(0, len(names), width):
        row = names[k:k + width]
        out += "<table class='cells' style='width:100%'><tr>" + "".join(f"<th>{n}</th>" for n in row) + "</tr><tr>" + "".join(f"<td>{escape(known[n]) if rng.random() < 0.75 else '&nbsp;'}</td>" for n in row) + "</tr></table>"
    return out + f"<div style='height:{look['gap'] + 4}px'></div>"


def _work_notes(inv, rng):
    boxes = rng.sample(["Interior", "Exterior", "Common areas", "Parking", "Entry", "Pump room", "Roof", "Fence line", "Office", "Restrooms", "Playground", "Mail kiosk"], rng.randint(4, 10))
    ticks = " &nbsp; ".join(f"[{rng.choice(['X', ' ', ' '])}] {b}" for b in boxes)
    notes = " ".join(rng.sample(WORK_NOTES, rng.randint(2, 6)))
    return f"<div class='box gap'><b>{rng.choice(['Areas covered', 'Locations', 'Site checklist'])}</b> {ticks}<br><b>{rng.choice(['Notes', 'Comments', 'Work performed'])}</b> {notes}</div>"


def _sign_off(rng):
    lines = "".join(f"<div style='flex:1;border-top:1px solid #333;margin-top:28px'>{t}</div>" for t in rng.choice([["Customer signature", "Date"], ["Technician", "Accepted by", "Date"], ["Print name", "Signature"]]))
    left, right = (" ".join(rng.sample(TERMS, rng.randint(2, 5))) for _ in range(2))
    side = f"<div class='abs' style='left:-0.22in;top:5in;font-size:5pt;transform:rotate(-90deg);transform-origin:left top'>Form {digits(rng, 4)} rev. {rng.randint(1, 12)}/{rng.randint(10, 24)}</div>" if rng.random() < 0.4 else ""
    return f"<div class='row keep'>{lines}</div><div class='row small keep'><div style='flex:1'>{left}</div><div style='flex:1'>{right}</div></div>{side}"


def _letter(inv, rng, look):
    v, c, w = inv["vendor"], inv["customer"], inv["words"]
    align = rng.choice(["c", "c", "", "r"])
    logo, sender = _sender(v, rng, look, 0.2)
    cue = f"<div class='lab'>{rng.choice(FIRM_LINES[v['field']])}</div>" if rng.random() < 0.6 else ""
    masthead = f"<div class='{align}' style='margin-bottom:28px'>{logo}{sender}{cue}</div>"
    number = f"{escape(w['number'])} {escape(inv['number'])}" if inv["number"] else ""
    facts = f"<div>{escape(w['date'] if rng.random() < 0.5 else '')} {escape(inv['date'])}<br>{number}<br>{'Client: ' + inv['account'] if rng.random() < 0.25 else ''}</div>"
    buyer = f"<div>{rng.choice(['', '', '<b>Bill To:</b><br>', '<b>Client:</b><br>', 'To: '])}{_lines([c['name'], c['care_of'], c['attention']] + c['address'])}</div>"
    opener = f"<p>{rng.choice(['For professional services rendered through', 'Professional services through', 'Services for the period ending'])} {format_date(inv['day'] - timedelta(days=5), inv['date_style'])}</p>"
    title = f"<div class='title c gap'>{rng.choice(['INVOICE', 'Invoice', 'STATEMENT FOR SERVICES'])}</div>" if rng.random() < 0.6 else ""
    if rng.random() < 0.4:
        table = "".join(f"<div style='display:flex;margin:5px 0'><span>{k}. {escape(x['text'])}</span><span style='flex:1;border-bottom:1px dotted #333;margin:0 4px 4px'></span><span>{money(x['amount'], inv['symbol'])}</span></div>" for k, x in enumerate(inv["lines"], 1))
    else:
        table = _items(inv, rng, look)
    return masthead + f"<div class='row'>{buyer}{facts}</div>" + title + opener + table + _totals(inv, rng, look) + _notes(inv, rng, look)


def _label_grid(pairs, rng):
    """Labels beside their values, or in a separate column so OCR reads all the labels first."""
    if rng.random() < 0.5:
        return "<table>" + "".join(f"<tr><td class='lab'>{escape(a)}</td><td>{escape(b)}</td></tr>" for a, b in pairs) + "</table>"
    column = lambda parts: "".join(f"<div>{escape(p) or '&nbsp;'}</div>" for p in parts)  # noqa: E731
    return f"<div style='display:flex;gap:{rng.choice([14, 28, 44])}px'><div class='lab'>{column(a for a, _ in pairs)}</div><div>{column(b for _, b in pairs)}</div></div>"


def _tv(inv, rng, look):
    v, w, s = inv["vendor"], inv["words"], inv["symbol"]
    candidate = f"{rng.choice(['Friends of', 'Citizens for', 'Committee to Elect'])} {person(rng)}"
    station = f"<div>{_logo(v, rng, look) if rng.random() < 0.5 else ''}<span class='{rng.choice(['vn', 'vn', ''])}'>{escape(v['name'])}</span><br>{_lines([v['parent']] + v['address'] + ['Main: ' + v['phone']])}</div>"
    facts = [(w["number"] or "Invoice #", inv["number"] or "")] * bool(inv["number"]) + [(w["date"] or "Invoice Date", inv["date"]), ("Invoice Month", inv["day"].strftime("%B %Y")), ("Order #", digits(rng, 7)), ("Advertiser", candidate),
             ("Account Executive", person(rng)), ("Billing Type", "Cash"), ("Flight Dates", f"{format_date(inv['day'] - timedelta(days=29), inv['date_style'])} - {inv['date']}")]
    again = f"<tr><td colspan='9'>{escape(v['name'])} &nbsp; {inv['number'] or ''} &nbsp; {inv['date']} &nbsp; {escape(candidate)}</td></tr>" if len(inv["lines"]) > 20 and rng.random() < 0.7 else ""
    grid = _label_grid(facts, rng)
    if rng.random() < 0.6:
        codes = [("Property", v["call"]), ("Sales Office", rng.choice(PLACES)), ("Sales Region", rng.choice(["National", "Local"])), ("Agency Code", digits(rng, 4)), ("Advertiser Code", digits(rng, 5)),
                 ("Billing Calendar", "Broadcast"), ("Special Handling", ""), ("Deal #", ""), ("Alt Order #", digits(rng, 8)), ("Agency Ref", digits(rng, 5)), ("Product", rng.choice(["Candidate", "Issue", "POL"]))]
        codes = _label_grid(rng.sample(codes, rng.randint(5, len(codes))), rng)
    else:
        codes = ""
    to = _lines([inv["agency"], "Attention: " + rng.choice(["Accounts Payable", person(rng)])] + inv["customer"]["address"])
    agency = f"<div class='{rng.choice(['box', ''])}'><span class='lab'>{rng.choice(['Billing Address:', 'Billing Address:', 'Bill To:', 'Send Billing To:'])}</span><br><span style='font-size:{rng.choice([100, 115, 130])}%'>{to}</span></div>"
    payee = f"<div class='box'><span class='lab'>{rng.choice(['Send Payment To:', 'Remit To:', 'Remit Address:'])}</span><br>{_payee(v)}</div>"
    slot = rng.random() < 0.5
    rows = "".join(f"<tr><td>{k}</td><td>{escape(v['name'])}</td><td>{x['day']:%m/%d/%y}</td><td>{rng.randint(5, 11)}:{rng.randint(0, 59):02} {rng.choice(['AM', 'PM'])}</td><td>{escape(x['text'])}{f"<br>{rng.choice(['M-F', 'Sa-Su', 'M-Su'])} {rng.randint(5, 11)}a-{rng.randint(1, 11)}p, wk of {x['day'] - timedelta(days=x['day'].weekday()):%m/%d/%y}" if slot else ''}</td><td>:30</td><td>{x['code']}{digits(rng, 5)}H</td><td class='n'>{money(x['amount'], s)}</td><td>NM</td></tr>"
                   for k, x in enumerate(inv["lines"], 1))
    spots = f"<table class='items small'><thead>{again}<tr><th>#</th><th>Ch</th><th>Date</th><th>Time</th><th>Description</th><th>Len</th><th>Ad-ID</th><th class='n'>Rate</th><th>Type</th></tr></thead><tbody>{rows}</tbody></table>"
    label, cents = inv["adjustments"][0]
    sums = f"<div class='keep' style='display:flex;justify-content:flex-end'><table><tr><td>Total Spots</td><td class='n'>{len(inv['lines'])}</td></tr><tr class='lab'><td>{w['gross']}</td><td class='n'>{money(inv['gross'], s)}</td></tr><tr><td>{label}</td><td class='n'>{money(cents, s)}</td></tr><tr class='lab'><td>{w['due_total']}</td><td class='n'>{money(inv['due'], s)}</td></tr></table></div>"
    if rng.random() < 0.4:  # payment address first, agency above the station
        blocks = [f"<div class='row'>{payee}{grid}</div>", f"<div class='row'>{agency}{station}{codes}</div>"]
    else:
        blocks = [f"<div class='row'>{station}{grid}</div>", f"<div class='row'>{agency}{payee}{codes}</div>"]
    return "".join(blocks) + spots + sums + f"<p class='small'>Air times shown are taken from station records.{' Payment terms 30 days.' if rng.random() < 0.5 else ''}</p>"


def _utility(inv, rng, look):
    v, c, w, s = inv["vendor"], inv["customer"], inv["words"], inv["symbol"]
    logo, sender = _sender(v, rng, look, 0.9)
    account = [(rng.choice(["Account Number", "Account #:", "Account No."]), inv["account"]), (w["date"] or "Bill Date", inv["date"]), (w["due"], inv["due_date"])]
    if inv["number"]:
        account.insert(rng.randint(0, 2), (w["number"], inv["number"]))
    if rng.random() < 0.6:
        account.append(("Service period", f"{format_date(inv['day'] - timedelta(days=33), inv['date_style'])} - {format_date(inv['day'] - timedelta(days=3), inv['date_style'])}"))
    if rng.random() < 0.4:
        facts = "<table class='items'><tr>" + "".join(f"<th>{escape(a)}</th>" for a, _ in account) + "</tr><tr>" + "".join(f"<td>{escape(b)}</td>" for _, b in account) + "</tr></table>"
    else:
        facts = "<table class='gap'>" + "".join(f"<tr><td class='lab'>{escape(a)}</td><td>{escape(b)}</td></tr>" for a, b in account) + "</table>"
    usage = ""
    if v["unit"] and rng.random() < 0.7:
        start = rng.randint(200, 90000)
        used = rng.randint(4, 2400)
        usage = f"<table class='cells gap small'><tr><th>Meter #</th><th>Previous</th><th>Current</th><th>Days</th><th>Usage ({v['unit']})</th></tr><tr><td>{digits(rng, 8)}</td><td>{start}</td><td>{start + used}</td><td>30</td><td>{used}</td></tr></table>"
    paid = money(rng.randint(2000, 90000), s)
    rows = [(x["text"], money(x["amount"], s)) for x in inv["lines"]] + ([("Utility tax", money(inv["tax"], s))] if inv["tax"] else [])
    if rng.random() < 0.6 and not inv["adjustments"]:
        rows = [("Previous balance", paid), ("Payment received - thank you", "-" + paid)] + rows
    rows += [(w["gross"], money(inv["gross"], s))] + [(label, money(cents, s)) for label, cents in inv["adjustments"]] + [(w["one_total"] if not inv["adjustments"] else w["due_total"], money(inv["due"], s))]
    charges = "<table class='items'>" + "".join(f"<tr style='{'font-weight:bold' if k == len(rows) - 1 else ''}'><td>{escape(a)}</td><td class='n'>{b}</td></tr>" for k, (a, b) in enumerate(rows)) + "</table>"
    news = f"<div class='box small' style='width:2.3in'><b>{rng.choice(['News and information', 'Message center', 'Save water, save money'])}</b><br>{rng.choice(['Go paperless and never miss a bill. Enroll online today.', 'Watering is limited to one day per week. See our website for your day.', 'Our office is closed on public holidays. For emergencies call ' + phone(rng) + '.'])}</div>"
    middle = f"<div class='row'><div style='flex:1'>{usage}{charges}</div>{news if rng.random() < 0.55 else ''}</div>"
    draft = f"<div class='bar gap'>Autopay is on. We will charge your bank account on {escape(inv['due_date'])}</div>" if rng.random() < 0.25 else ""
    stub = (f"<div class='keep' style='border-top:2px dashed #666;margin-top:26px;padding-top:12px'><div class='small c'>Please return this portion with your payment</div><div class='row'><div>{_lines([c['name'], c['care_of']] + c['address'])}</div>"
            f"<div>{_payee(v)}</div><table class='cells'><tr><th>Account</th><td>{inv['account']}</td></tr><tr><th>{w['due']}</th><td>{inv['due_date']}</td></tr><tr><th>Amount Due</th><td>{money(inv['due'], s)}</td></tr></table></div>"
            f"<div class='r' style=\"font-family:'Lucida Console'\">{digits(rng, 12)}{inv['due']:010}</div></div>") if v["remit_name"] or rng.random() < 0.75 else ""
    more = _bill_details(inv, rng, look) if rng.random() < 0.6 else ""
    if rng.random() < 0.3:
        dots = "".join(f"M{x} {y}h1v1h-1z" for x in range(21) for y in range(21) if rng.random() < 0.5)
        middle += f"<svg width='66' viewBox='0 0 21 21'><path d='{dots}'/></svg> <span class='small'>Scan to pay</span>"
    top = f"<div class='row'><div>{logo}{sender}</div><div>{_lines([c['name'], c['care_of']] + c['address'])}</div></div>"
    bill = f"<div class='title gap'>{rng.choice(['Utility Bill', 'Account Summary', 'Your bill', 'Statement', 'UTILITY BILL'])}</div>"
    return top + bill + draft + facts + middle + stub + more + _footer(v, rng)


def _bill_details(inv, rng, look):
    """The back of a utility bill: past usage, rates, how to pay and definitions."""
    unit, month = inv["vendor"]["unit"] or "units", inv["day"].replace(day=1)
    past = []
    for _ in range(rng.choice([6, 12, 13])):
        past.append(f"<tr><td>{month:%b %y}</td><td>{rng.randint(27, 34)}</td><td>{rng.randint(3, 2600)}</td><td class='n'>{money(rng.randint(2000, 90000), '')}</td></tr>")
        month = (month - timedelta(days=1)).replace(day=1)
    history = f"<table class='cells small'><tr><th>Month</th><th>Days</th><th>{unit}</th><th>Billed</th></tr>{''.join(past)}</table>"
    rates = "".join(f"<tr><td>{escape(x['text'])}</td><td>{rng.randint(1, 900)} @ {rng.uniform(0.01, 9):.5f}</td><td class='n'>{money(x['amount'], '')}</td></tr>" for x in inv["lines"])
    facts = "".join(f"<p style='margin:3px 0'>{t}</p>" for t in rng.sample(BILL_FACTS, rng.randint(4, len(BILL_FACTS))))
    new_page = "break-before:page" if rng.random() < 0.6 else "margin-top:14px"
    return f"<div style='{new_page}'><div class='bar gap'>{rng.choice(['Billing details', 'Understanding your bill', 'Service details'])} - {inv['account']}</div><div class='row'><div>{history}</div><div style='flex:1'><table class='items'>{rates}</table>{facts}</div></div></div>"


def _marks(inv, rng):
    """What people add after an invoice arrives: received stamps, coding notes, initials, packet pages."""
    out, seen = [], inv["day"] + timedelta(days=rng.randint(2, 20))
    if rng.random() < 0.2:
        left, top = rng.uniform(1, 4.5), rng.uniform(5.2, 8.6)
        if rng.random() < 0.5:
            out.append(f"<div class='abs' style='left:{left}in;top:{top}in;border:2px solid #000;border-radius:9px;padding:5px 9px;background:#fff;font:italic bold 11pt Arial'>RECEIVED<br><span style='font-size:9.5pt'>By {escape(person(rng))} at {rng.choice(['8', '9', '10', '11'])}:{rng.randint(10, 59)} am, {seen:%b %d, %Y}</span></div>")
        else:
            ink = rng.choice(["#b3202a", "#6b3fa0", "#1c3f94"])
            out.append(f"<div class='abs c' style='left:{left}in;top:{top}in;border:3px double {ink};color:{ink};opacity:.7;padding:6px 16px;font:bold 14pt Courier New;transform:rotate({rng.uniform(-9, 9):.1f}deg)'>{rng.choice(['RECEIVED', 'RECEIVED', 'PAID', 'ENTERED'])}<br>{format(seen, '%b %d %Y').upper()}</div>")
    if rng.random() < 0.16:
        x, y = rng.uniform(0.6, 4), rng.uniform(5.5, 8.4)
        note = rng.choice(["ok to pay", "Approved", "Landscape maint.", "see contract", "pool - monthly", "split w/ phase 2", "Repairs + Maint."])
        out.append(f"<div class='abs' style=\"left:{x}in;top:{y}in;color:{rng.choice(['#222', '#1a2f8a'])};font:{rng.choice([15, 18, 21])}pt '{rng.choice(HAND)}';transform:rotate({rng.uniform(-7, 4):.1f}deg)\">{note}<br>{digits(rng, 3)}.{digits(rng, 3)}.{digits(rng, 5)}<br>{seen.month}-{seen.day}-{seen:%y}</div>")
        curve = " ".join(f"{k * 16 + rng.randint(-14, 14)} {rng.randint(2, 62)}" for k in range(1, 13))
        out.append(f"<svg class='abs' style='left:{x + 1.5}in;top:{y + 0.6}in' width='220' height='70'><path d='M4 {rng.randint(20, 50)} C{curve}' fill='none' stroke='#222' stroke-width='1.6' stroke-linejoin='round'/></svg>")
    if rng.random() < 0.25:
        spot = rng.choice(["right:0;top:-0.2in", "left:3.4in;top:9.9in", "right:0.2in;top:9.9in"])
        out.append(f"<div class='abs' style='{spot};font:9pt {rng.choice(['Arial', 'Times New Roman'])}'>{rng.choice(['Agenda Page ', 'Page ', '', 'Packet p. '])}{rng.randint(12, 390)}</div>")
    return "".join(out)
