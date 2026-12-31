"""What a part 2 synthetic invoice says: fictional names, amounts, wording and labels.

`make_invoice(rng)` returns one invoice as plain data. gen2_page turns it into a page.
All names, addresses and numbers are invented; phones use 555 and sites use .example.
Amounts are integer cents. Labels hold each answer exactly as the page prints it.
"""
from datetime import date, timedelta

from gen2_lists import FIRST, MORE_ITEMS, MORE_TRADES, PLACES, STREETS, SURNAMES

KINDS = {"trade": 44, "simple": 16, "letter": 14, "utility": 10, "newspaper": 6, "tv": 14}

MODIFIERS = ("Summit Coastal BluePeak Evergreen Tri-County Allied Precision Reliable Pinnacle Suncrest Ironclad NorthStar Premier "
             "Heritage Clearview A-1 Titan Beacon Patriot Greenleaf Riverbend Everbright Lakeside Magnolia RedLine ProLine "
             "QuickFix Sterling Gulfwind Prairie").split()
STATES = [("Florida", "FL", "339"), ("Georgia", "GA", "318"), ("Texas", "TX", "788"), ("Ohio", "OH", "456"), ("Oregon", "OR", "979"),
          ("North Carolina", "NC", "289"), ("Arizona", "AZ", "865"), ("Pennsylvania", "PA", "196"), ("Colorado", "CO", "816"),
          ("Michigan", "MI", "499"), ("Tennessee", "TN", "385"), ("New York", "NY", "149")]

# Trade -> (name endings, line items as (description, low, high) in dollars)
TRADES = {
    "landscape": (["Landscaping", "Lawn & Landscape", "Grounds Maintenance", "Landscape Services"],
                  [("Monthly landscape maintenance", 900, 9500), ("Mulch installation - pine bark, per yard", 40, 75), ("Palm trimming", 35, 90),
                   ("Irrigation repair - replace 1 in. valve", 85, 340), ("Sod replacement, per pallet", 280, 460), ("Annual flower rotation", 350, 1900)]),
    "ponds": (["Aquatics", "Lake Management", "Pond & Waterway Services", "Aquatic Weed Management"],
              [("Monthly waterway treatment", 400, 4100), ("Fountain pump service", 150, 900), ("Algae treatment - Pond 4", 90, 600), ("Shoreline debris removal", 120, 700)]),
    "pool": (["Pools", "Pool Service", "Pool & Spa Care"],
             [("Commercial pool service, per visit", 95, 180), ("Chemical delivery - chlorine", 60, 420), ("Replace filter grids", 240, 780), ("Tile soap, per gal", 40, 80)]),
    "pest": (["Pest Control", "Exterminating", "Pest Solutions", "Termite & Pest"],
             [("Quarterly pest control", 85, 240), ("Rodent station monitoring", 45, 160), ("Fire ant treatment", 120, 900)]),
    "security": (["Security", "Lock & Safe", "Alarm Systems", "Access Control"],
                 [("Monthly monitoring", 35, 190), ("Guard patrol hours", 24, 38), ("Access card, each", 4, 12), ("Camera service call", 125, 390)]),
    "hvac": (["Heating & Air", "Mechanical", "Air Conditioning", "Climate Control"],
             [("Preventive maintenance visit", 129, 480), ("Capacitor replacement", 140, 310), ("Refrigerant R-410A, per lb", 60, 130), ("After-hours labor", 110, 210)]),
    "electric": (["Electric", "Electrical Contractors", "Lighting", "Power & Light Services"],
                 [("Replace pole light ballast", 160, 480), ("Service call - tripped breaker", 95, 260), ("LED retrofit, per fixture", 70, 230)]),
    "janitorial": (["Janitorial", "Cleaning Co.", "Building Services", "Facility Care"],
                   [("Regular janitorial service", 320, 2400), ("Window cleaning - exterior", 150, 900), ("Restroom supplies", 25, 260), ("Carpet extraction", 120, 680)]),
    "it": (["Technologies", "IT Group", "Network Solutions", "Data Systems"],
           [("Managed support, per seat", 45, 135), ("Email hosting", 6, 22), ("On-site network troubleshooting", 95, 175), ("Annual web hosting", 200, 1500)]),
    "supply": (["Supply", "Hardware", "Industrial Supply", "Office Products"],
               [("Copy paper, case", 38, 62), ("Nitrile gloves, box", 9, 24), ("Contractor bags, 42 gal", 18, 39), ("LED lamp 60W equiv.", 3, 11), ("Pallet delivery", 45, 180)]),
    "paver": (["Pavers", "Concrete & Masonry", "Paving", "Hardscapes"],
              [("Sidewalk grinding, per joint", 28, 60), ("Reset sunken pavers", 350, 2600), ("Asphalt patch", 280, 3100), ("Drain removal and replacement", 700, 3900)]),
    "tree": (["Tree Service", "Tree Care", "Arbor Specialists"],
             [("Remove fallen oak", 600, 3200), ("Stump grinding", 90, 420), ("Crown reduction", 250, 1300)]),
}
TRADES = {name: (endings, items + MORE_ITEMS.get(name, [])) for name, (endings, items) in TRADES.items()} | MORE_TRADES
PROFESSIONS = {
    "law": (["P.A.", "LLP", "PLLC", "Law Group"],
            [("Review agenda and prepare for board meeting", 90, 420), ("Telephone conference regarding easement", 60, 310), ("Draft resolution and transmit same", 120, 760),
             ("Attend regular meeting", 300, 1400)]),
    "engineering": (["Engineering", "Consulting Engineers", "Civil & Survey"],
                    [("Principal engineer hours", 180, 260), ("CAD technician hours", 85, 125), ("Site inspection - stormwater", 300, 1700), ("Reimbursable expenses", 15, 240)]),
    "accounting": (["& Associates", "CPA Group", "Certified Public Accountants"],
                   [("Audit progress billing", 1500, 9000), ("Annual arbitrage report", 400, 700), ("Preparation of year-end schedules", 250, 1900)]),
    "management": (["Management Services", "Community Management", "District Services"],
                   [("Management fee", 1800, 5200), ("Accounting services", 650, 1900), ("Website maintenance", 60, 150), ("Records storage", 25, 90), ("Postage and copies", 4, 190)]),
}
UTILITIES = [("Water", "Kgal", ["Base charge - water", "Water usage tier 1", "Sewer base charge", "Reclaimed water", "Stormwater fee"]),
             ("Electric", "kWh", ["Daily basic service charge", "Energy charge", "Fuel charge", "Storm protection charge", "Franchise fee"]),
             ("Communications", "", ["Business internet 500", "Voice line", "Business TV", "Taxes, fees and surcharges"]),
             ("Gas", "therms", ["Customer charge", "Distribution charge", "Gas supply", "Gross receipts tax"]),
             ("Waste Services", "", ["8 yd dumpster service", "Recycling pickup", "Fuel and environmental fee"])]

COUNTED = ("per ", "each", "hours", "case", "box", "labor", "bags", "lamp")
DETAILS = ["Completed as scheduled. Photos and notes sent to the manager.", "Includes delivery and cleanup.", "Per approved proposal.", "Recurring charge under the annual agreement.",
           "Requested by the site manager. Two people on site, work finished the same day.", "Work continued from the previous visit. A follow-up is recommended next quarter; a separate proposal will be sent for approval.",
           "Rate per the agreement on file, adjusted at renewal.", "Covered for ninety days from the date of service."]

LEGAL_WORK = ["Review", "Draft", "Revise", "Telephone conference regarding", "Email to manager regarding", "Research", "Prepare comments on", "Attend meeting on", "Finalize", "Analyze"]
LEGAL_MATTERS = ["easement agreement", "pond bank restoration contract", "budget resolution", "public hearing notice", "insurance certificate", "conveyance of common area", "vendor default letter", "records request",
                 "board vacancy procedure", "parking and towing policy", "assessment methodology", "minutes and agenda package", "bid protest deadline", "encroachment on tract", "website accessibility terms"]
COINED = [a + b for a in "Brask Dunv Quell Torv Yarn Zelk Plov Murk Fenn Orsk Halv Drim".split() for b in "ora era ix ano ley est wick ium".split()]

NUMBER_LABELS = ["Invoice #", "Invoice #", "Invoice No.", "Invoice Number", "Invoice Number:", "Invoice #:", "Invoice:", "Invoice no.:", "INVOICE NO", "Inv. No.",
                 "INV #", "Invoice ID", "Ref.", "Reference No.", "Document No.", "Inv#", "INVOICE", "Statement No.", "Number", ""]
BILL_LABELS = ["Bill Number:", "Invoice Number:", "Statement Number", "Bill No."]
DATE_LABELS = ["Date", "Date", "Invoice Date", "Invoice Date:", "Date:", "DATE", "Issued", "Billing Date", "Date of invoice", "Inv. Date", ""]
DUE_LABELS = ["Due Date", "Due", "Payment due", "DUE DATE", "Pay by"]
BILL_TO = ["Bill To", "BILL TO:", "Bill to", "Sold To", "Customer", "Invoice To", "RECIPIENT:", "Billed to", "Client", "Attention:", ""]
TOTALS_ONE = ["Total", "TOTAL", "Total", "TOTAL", "Invoice Total", "Total Amount", "Invoice Total:", "Total Due", "Amount Due", "Balance Due", "Invoice Total", "Grand Total", "Total:", "AMOUNT DUE THIS INVOICE", "Please pay", "Current Amount Due", "Total (USD)"]
AGENCIES = ["Media LLC", "Media Buying", "Communications", "Media", "Media Group", "Strategies LLC", "Buying LLC", "Political Media, Inc.", "Advertising"]
GROSS_LABELS = ["Total", "Invoice Total", "TOTAL", "Grand Total", "Total charges"]
DUE_TOTALS = ["Balance Due", "Amount Due", "BALANCE DUE", "Total Due", "Amount now due"]
DATE_STYLES = [("{m:02}/{d:02}/{y}", 22), ("{m}/{d}/{y}", 18), ("{m:02}/{d:02}/{yy:02}", 14), ("{m}/{d}/{yy:02}", 6), ("{mon} {d}, {y}", 12), ("{abbr} {d:02}, {y}", 8),
               ("{m:02}-{d:02}-{yy:02}", 4), ("{y}-{m:02}-{d:02}", 5), ("{d} {abbr} {y}", 4), ("{mon} {d:02} {y}", 3), ("{d:02}-{abbr}-{y}", 3), ("{MON} {d}, {y}", 3)]


def money(cents, symbol="$"):
    sign = "-" if cents < 0 else ""
    return f"{sign}{symbol}{abs(cents) // 100:,}.{abs(cents) % 100:02}"


def format_date(day, style):
    return style.format(m=day.month, d=day.day, y=day.year, yy=day.year % 100, mon=day.strftime("%B"), abbr=day.strftime("%b"), MON=day.strftime("%B").upper())


def weighted(rng, weights):
    return rng.choices(list(weights), weights=list(weights.values()))[0]


def digits(rng, n):
    return "".join(rng.choice("0123456789") for _ in range(n))


def person(rng):
    return f"{rng.choice(FIRST)} {rng.choice(SURNAMES)}"


def phone(rng):
    area = rng.randint(201, 989)
    return rng.choice(["({a}) 555-{n}", "{a}-555-{n}", "{a}.555.{n}"]).format(a=area, n=f"01{digits(rng, 2)}")


def address(rng, po_box=0.25):
    state = rng.choice(STATES)
    street = f"PO Box {digits(rng, rng.randint(3, 6))}" if rng.random() < po_box else f"{rng.randint(12, 19800)} {rng.choice(STREETS)}"
    lines = [street]
    if "PO Box" not in street and rng.random() < 0.35:
        suite = f"{rng.choice(['Suite', 'Ste', 'Unit', '#'])} {rng.randint(2, 980)}"
        lines = [f"{street}, {suite}"] if rng.random() < 0.6 else [street, suite]
    city = rng.choice(PLACES)
    name = state[0] if rng.random() < 0.25 else state[1]
    return lines + [f"{city}{rng.choice([', ', ', ', ' '])}{name} {state[2]}{digits(rng, 2)}{'-' + digits(rng, 4) if rng.random() < 0.15 else ''}"]


def business_name(rng, endings):
    ending, surname, place, modifier = rng.choice(endings), rng.choice(SURNAMES), rng.choice(PLACES), rng.choice(MODIFIERS)
    if rng.random() < 0.3:
        return rng.choice([f"{surname[0]}&{rng.choice(SURNAMES)[0]} {ending}", f"{surname[0]}-{rng.choice(['TRIM', 'LINE', 'MARK', 'PLUS'])} {ending}", f"{rng.choice(COINED)} {ending}", rng.choice(COINED), f"{modifier} {rng.randint(2, 99)} {ending}",
                           f"{rng.choice(FIRST)}'s {ending}", f"{rng.choice(['Complete', 'Total', 'All About', 'Simply', 'Your'])} {ending}", f"{rng.choice(COINED)}{rng.choice('XYZ')}{rng.randint(2, 9)}"])
    core = rng.choice([f"{surname} {ending}", f"{surname} & Sons {ending}", f"{modifier} {ending}", f"{modifier} {surname} {ending}", f"{place} {ending}",
                       f"{surname}'s {ending}", f"{modifier} {place} {ending}", f"{surname} {rng.choice(SURNAMES)} {ending}"])
    return core.replace("& Sons &", "&")


def other_names(rng, kind, name, parent):
    """How else the page refers to the vendor, and where its own name is printed.

    `logo` is different text in the logo. `remit_name` is who gets paid ("" prints only an address).
    `where` is "logo" or "foot" when the name is printed only there, and `code` then replaces the name in
    its web address. `also` lists every other fair answer for the vendor.
    """
    words = name.replace(",", "").replace("&", " ").split()
    initials = "".join(w[0] for w in words if w[0].isalnum() and w.lower() not in ("of", "the", "dba")).upper()
    trading = kind != "tv" and " dba " not in name
    where = rng.choices(["usual", "logo", "foot"], weights=[82, 11, 7])[0] if trading else "usual"
    logo, also = None, name.split(" dba ") if " dba " in name else []
    if trading and where == "usual" and len(words) > 1:
        short = " ".join(words[2:4] if name.lower().startswith("city of") else words[1:3] if words[0].lower() == "the" else words[:2] if " ".join(words[:2]).title() in PLACES else words[:1])
        roll = rng.random()
        if roll < 0.22 and len(short) > 3:
            logo = short
        elif roll < 0.34 and len(initials) > 1:
            logo = ".".join(initials) + "." if rng.random() < 0.3 else initials
    legal = parent or rng.choice([f"{rng.choice(SURNAMES)} Holdings, LLC", f"{rng.choice(MODIFIERS)} {rng.choice(SURNAMES)} Enterprises, Inc.", f"{rng.choice(SURNAMES)} {rng.choice(SURNAMES)} Corp."])
    remit_name = legal if rng.random() < 0.26 else "" if where != "usual" else name[:18].strip() if len(name) > 26 and rng.random() < 0.15 else None
    owner = parent if kind == "tv" else None  # printed under the station's name
    also += [n for n in dict.fromkeys((logo, remit_name, owner)) if n and n != name]
    return {"logo": logo, "remit_name": remit_name, "where": where, "code": initials + digits(rng, 3) if where != "usual" else None, "also": also}


def vendor(rng, kind):
    """The business that sent the invoice. `name` is its most prominent printed name and the label."""
    suffix = rng.choice(["", "", ", Inc.", " LLC", ", LLC", " Inc", " Co."])
    parent = brand_note = None
    if kind == "utility":
        service, unit, charges = rng.choice(UTILITIES)
        place = rng.choice(PLACES)
        name = rng.choice([f"City of {place}", f"{place} County Utilities", f"{place} {service}", f"{rng.choice(MODIFIERS)} {place} {service}", f"{rng.choice(SURNAMES)} {service}", f"{place} {service} Cooperative, Inc."])
        parent = f"{rng.choice(MODIFIERS)} {rng.choice(SURNAMES)} Holdings" if rng.random() < 0.3 else None
        items = [(c, 6, 420) for c in charges]
        extra = {"unit": unit, "service": service, "dept": rng.choice(["Utility Billing Department", "Customer Service Division", "Office of Revenue Collection"]) if rng.random() < 0.3 else None}
    elif kind == "newspaper":
        name = f"{rng.choice(['The ', ''])}{rng.choice(PLACES)} {rng.choice(['Courier', 'Observer', 'Ledger', 'Gazette', 'Tribune-News', 'Business Journal', 'Today'])}"
        parent = f"{rng.choice(SURNAMES)} Media Group" if rng.random() < 0.6 else None
        items = [("Legal notice - " + t, 38, 520) for t in ("Notice of regular meeting", "Notice of public hearing", "Request for proposals", "Notice of budget adoption")]
        extra = {}
    elif kind == "tv":
        call = rng.choice("WK") + rng.choice("QXZ") + rng.choice("AEIOU") + rng.choice("BDFGJKLQVXZ") + rng.choice("BDFGKMPTVX")  # real call signs have at most four letters
        name = call + rng.choice(["-TV", "", " TV", "-DT"])
        parent = f"{rng.choice(SURNAMES)} Broadcasting{rng.choice([', Inc.', ' LLC', ' Group'])}" if rng.random() < 0.7 else None
        items = [(t, 60, 4200) for t in ("Early News @ 5a", "Morning Show 7a-9a", "News at Noon", "Evening News 6p", "Late News 11p", "Weekend Movie", "Sports Saturday", "Prime Drama 9p")]
        extra = {"call": call}
    elif kind == "letter":
        field = rng.choice(list(PROFESSIONS))
        endings, items = PROFESSIONS[field]
        names = rng.sample(SURNAMES, 3)
        name = (rng.choice([f"{names[0]}, {names[1]} & {names[2]}, {rng.choice(endings)}", f"{names[0]} {names[1]} {names[2]}{rng.choice(['', ' ' + rng.choice(endings), ' ' + rng.choice(endings)])}", f"{names[0]} & {names[1]}, {rng.choice(endings)}"])
                if field == "law" else f"{names[0]} {rng.choice(endings)}" + (suffix if rng.random() < 0.4 else ""))
        extra = {"field": field}
    else:
        trade = rng.choice(list(TRADES))
        endings, items = TRADES[trade]
        name = business_name(rng, endings)
        roll = rng.random()
        if roll < 0.08:
            name = f"{person(rng)} dba {name}" if rng.random() < 0.4 else f"{rng.choice(SURNAMES)} Enterprises LLC dba {name}"
        elif roll < 0.14:
            name = f"{name} of {rng.choice(PLACES)}"
        else:
            name += suffix
        if rng.random() < 0.12:
            brand_note = rng.choice([f"A {rng.choice(MODIFIERS)} {rng.choice(SURNAMES)} Company", f"Authorized {rng.choice(MODIFIERS)} Dealer", f"A division of {rng.choice(SURNAMES)} Group"])
        extra = {"trade": trade, "store": f"#{rng.randint(12, 480)}" if rng.random() < 0.06 else None}
    if rng.random() < 0.12 and kind not in ("letter", "tv"):
        name = name.upper()
    names = other_names(rng, kind, name, parent)
    site = "".join(c for c in (names["code"] or name).lower().split(" dba ")[-1] if c.isalnum())[:22] + ".example"
    return {"name": name, **names, "parent": parent, "note": brand_note, "address": address(rng), "remit": address(rng, 0.7), "phone": phone(rng), "web": "www." + site,
            "email": rng.choice(["billing", "office", "ar", "accounts", "info"]) + "@" + site, "tax_id": f"00-{digits(rng, 7)}", "license": rng.choice("CEGH") + rng.choice("ABCF") + "C" + digits(rng, 7),
            "tagline": rng.choice(["Family owned since 1987", "Licensed • Bonded • Insured", "Quality you can count on", "Serving three counties", "Done right the first time", "Your comfort is our business"]),
            "items": items, **extra}


def customer(rng, vendor_name):
    """Who pays. About a third look like vendors themselves."""
    place, roll = rng.choice(PLACES), rng.random()
    if roll < 0.32:
        name = f"{place} {rng.choice(SURNAMES) + ' ' if rng.random() < 0.6 else ''}{rng.choice(['CDD', 'Community Development District', 'HOA', 'Homeowners Association', 'Condominium Assoc.', 'POA'])}"
    elif roll < 0.62:
        name = business_name(rng, rng.choice(list(TRADES.values()))[0]) + rng.choice(["", " LLC", ", Inc."])
    elif roll < 0.8:
        name = f"{rng.choice(SURNAMES)} {rng.choice(['Property Management', 'Medical Group', 'Dental', 'Holdings LLC', 'Realty', 'Hospitality Partners', 'Brewing Co.'])} - {place}"
    elif roll < 0.92:
        name = f"{place} {rng.choice(['Elementary School', 'Parish', 'Public Library', 'Town Hall', 'Charter Academy', 'Fire Rescue'])} {rng.choice(['', 'Annex', 'District ' + digits(rng, 2), 'Office'])}".strip()
    else:
        name = person(rng)
    if name.lower() == vendor_name.lower():
        name += " Office"
    care_of = f"{rng.choice(['c/o', 'C/O', 'c/o'])} {rng.choice(SURNAMES)} {rng.choice(['Management', 'Community Services', '& Company', 'Realty Group'])}" if rng.random() < 0.28 else None
    attention = rng.choice(["Accounts Payable", "Attn: Accounts Payable", f"Attn: {person(rng)}"]) if rng.random() < 0.2 else None
    return {"name": name, "manager_first": bool(care_of) and rng.random() < 0.4, "care_of": care_of, "attention": attention, "address": address(rng), "site": address(rng, 0)}


def invoice_number(rng, day, vendor_name):
    initials = "".join(w[0] for w in vendor_name.split() if w[0].isalpha())[:3].upper()
    return rng.choice([lambda: str(rng.randint(101, 9999)), lambda: str(rng.randint(10000, 999999)), lambda: digits(rng, 8).replace("0", "4", 1), lambda: f"INV{digits(rng, 6)}",
                       lambda: f"INV-{digits(rng, 5)}", lambda: f"{initials}-{digits(rng, 5)}", lambda: f"{day.year}-{digits(rng, 3)}", lambda: f"{day:%y}-{digits(rng, 5)}{rng.choice('ABHR')}",
                       lambda: f"{digits(rng, 6)}{rng.choice(['-1', '-b', 'B', '-R'])}", lambda: f"{day:%m%d%Y}", lambda: f"{digits(rng, 7)}-{rng.randint(1, 4)}", lambda: f"{rng.choice('SRN')}-{digits(rng, 6)}"])()


def timesheet(rng, day):
    """A law firm's time entries: long narratives billed in tenths of an hour."""
    lines, serviced = [], day - timedelta(days=rng.randint(24, 32))
    for _ in range(rng.choice([6, 10, 18, 30, 48])):
        serviced = min(serviced + timedelta(days=rng.choice([0, 0, 1, 2])), day - timedelta(days=1))
        text = "; ".join(f"{rng.choice(LEGAL_WORK)} {rng.choice(LEGAL_MATTERS)}{rng.choice(['', '', f' for {rng.choice(PLACES)}'])}" for _ in range(rng.randint(1, 4)))
        tenths, price = rng.randint(1, 32), rng.choice([18500, 24500, 32500, 39000])
        lines.append({"text": text, "qty": tenths / 10, "price": price, "amount": price * tenths // 10, "code": "".join(rng.sample("ABCDEGHJKLMRSTW", 3)), "day": serviced, "detail": ""})
    return lines


def line_items(rng, kind, choices, day):
    if kind == "tv":
        count = rng.choice([10, 24, 45, 80, 120, 170])
    elif kind == "utility":
        count = rng.randint(3, len(choices))
    else:
        count = rng.choices([1, 2, 3, 4, 6, 9, 14, 26, 45], weights=[32, 20, 14, 10, 9, 6, 5, 3, 1])[0]
    lines, order = [], rng.sample(choices, len(choices))
    detailed = kind in ("trade", "simple", "letter") and rng.random() < 0.3
    for k in range(count):
        text, low, high = (choices if kind == "utility" else order)[k % len(choices)]
        counted = any(word in text for word in COUNTED)
        serviced = day - timedelta(days=rng.randint(1, 29))
        if kind not in ("tv", "utility") and (k >= len(choices) or rng.random() < 0.3):
            text += rng.choice([f" - {rng.choice(PLACES)}", f" - {serviced:%b %Y}, no. {rng.randint(1, 99)}", f" ({serviced.month}/{serviced.day}) #{rng.randint(10, 99)}", f" - ticket {digits(rng, 5)}"])
        price = rng.randint(low * 100, high * 100)
        if kind in ("trade", "simple", "newspaper") and rng.random() < 0.6:
            price = round(price, -2)
        qty = 1 if not counted else rng.choices([1, 2, 3, 5, 8, 12, 24], weights=[50, 14, 9, 8, 7, 6, 6])[0]
        lines.append({"text": text, "qty": qty, "price": price, "amount": qty * price, "code": rng.choice("ABKPRS") + digits(rng, 4), "day": serviced,
                      "detail": rng.choice(DETAILS) if detailed and rng.random() < 0.6 else ""})
    return lines


def adjustments(rng, kind, gross):
    """What separates the invoice total from the amount due, as (label, cents)."""
    if kind == "tv":
        return [(rng.choice(["Agency Commission", "Less Agency Commission", "Agency Commission 15%"]), -round(gross * 0.15))]
    if kind == "utility" and rng.random() < 0.35:
        return [("Previous balance" if rng.random() < 0.7 else "Past due amount", rng.randint(900, 60000))] + ([("Late fee", rng.randint(300, 2500))] if rng.random() < 0.3 else [])
    if kind in ("trade", "simple", "letter") and rng.random() < 0.13:
        return [(rng.choice(["Payments/Credits", "Deposit received", "Less deposit", "Credit applied", "Amount paid"]), -round(gross * rng.choice([0.1, 0.25, 0.3, 0.5])))]
    return []


def make_invoice(rng):
    kind = weighted(rng, KINDS)
    seller = vendor(rng, kind)
    buyer = customer(rng, seller["name"])
    day = date(2023, 1, 3) + timedelta(days=rng.randint(0, 1400))
    style = weighted(rng, dict(DATE_STYLES))
    number = None if rng.random() < (0.2 if kind == "utility" else 0.03) else invoice_number(rng, day, seller["name"])
    lines = timesheet(rng, day) if seller.get("field") == "law" and rng.random() < 0.6 else line_items(rng, kind, seller["items"], day)
    subtotal = sum(line["amount"] for line in lines)
    tax = round(subtotal * rng.choice([0.06, 0.065, 0.07, 0.075, 0.0825])) if kind in ("trade", "simple", "utility") and rng.random() < 0.3 else 0
    gross = subtotal + tax
    extra = adjustments(rng, kind, gross)
    due = gross + sum(cents for _, cents in extra)
    symbol = "" if rng.random() < 0.14 else "$"
    spell = lambda cents: money(cents, symbol)  # noqa: E731
    return {
        "kind": kind, "vendor": seller, "customer": buyer, "number": number, "lines": lines, "subtotal": subtotal, "tax": tax, "gross": gross, "adjustments": extra, "due": due,
        "symbol": symbol, "date": format_date(day, style), "due_date": format_date(day + timedelta(days=rng.choice([0, 10, 15, 30, 30, 45])), style), "date_style": style, "day": day,
        "account": rng.choice([digits(rng, 7), digits(rng, 10), f"{digits(rng, 4)}-{digits(rng, 5)}", f"C{digits(rng, 4)}"]),
        "agency": f"{rng.choice(SURNAMES)} {rng.choice(AGENCIES)}" if kind == "tv" else None,
        "handwritten": kind in ("trade", "simple", "letter") and not extra and rng.random() < 0.09,
        "words": {"number": rng.choice(BILL_LABELS if kind == "utility" else NUMBER_LABELS), "date": rng.choice(DATE_LABELS), "due": rng.choice(DUE_LABELS), "bill_to": rng.choice(BILL_TO),
                  "one_total": rng.choice(TOTALS_ONE), "gross": "Gross Total" if kind == "tv" else rng.choice(["Current charges", "Total current charges"]) if kind == "utility" else rng.choice(GROSS_LABELS),
                  "due_total": rng.choice(["Net Amount Due", "Net Due"]) if kind == "tv" else rng.choice(DUE_TOTALS)},
        "labels": {"vendor": seller["name"], "invoice_number": number, "vendor_also": seller["also"], "date": format_date(day, style), "gross_total": spell(gross), "amount_due": spell(due), "currency": "USD"},
    }
