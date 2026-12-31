"""Large word lists for the part 2 generator, so no name or line item turns up often enough to memorise.

Surnames, first names and streets come from Faker with a fixed seed (its version is pinned in uv.lock), so the
same seed always makes the same invoices. Faker's company names, phone numbers and web addresses are not used:
its companies all follow three patterns, and its numbers and sites could belong to someone.
"""
import random
import re

from faker import Faker

_fake = Faker("en_US")
_fake.seed_instance(606)
_pick = random.Random(606)


def _unique(make, count):
    """`count` different values in the order they first appear."""
    seen = {}
    while len(seen) < count:
        seen[make()] = None
    return list(seen)


FIRST = _unique(_fake.first_name, 400)
STREETS = _unique(lambda: re.sub(r"\b(Street|Road|Drive|Avenue|Lane|Court|Boulevard|Parkway)$", lambda m: _pick.choice([m[0], {"Street": "St", "Road": "Rd", "Drive": "Dr", "Avenue": "Ave", "Lane": "Ln", "Court": "Ct", "Boulevard": "Blvd", "Parkway": "Pkwy"}[m[0]]]), _fake.street_name()), 600)

_FRONT = ("Alder Amber Aspen Birch Bent Black Blue Bramble Bright Cedar Clear Copper Coral Crane Cypress Deer Dogwood Eagle Elder Elm Emerald Fallow Fern Flint Fox Glen Golden Grand Gray Harbor "
          "Hazel Heron Hickory Hidden High Holly Iron Juniper Kestrel Lake Larkspur Laurel Long Lost Maple Marsh Meadow Mill Misty Moss North Oak Osprey Otter Palmetto Pebble Pine Quail Raven Red "
          "River Rocky Sage Salt Sandy Shady Silver South Spring Stone Summer Sun Swan Sweet Tall Timber Turtle Twin Valley Walnut West White Wild Willow Wind Winter Wood Yellow").split()
_BACK = ("Bay Bend Bluff Branch Bridge Brook Cove Creek Crossing Dale Falls Farms Field Ford Forest Glade Grove Harbor Haven Heights Hills Hollow Isle Junction Knoll Lake Lakes Landing Mill "
         "Oaks Park Pass Point Pointe Pond Preserve Ranch Reserve Ridge River Run Shores Springs Station Terrace Trace Trail Trails Vale Valley View Village Vista Walk Woods").split()
PLACES = _unique(lambda: _pick.choice([f"{_pick.choice(_FRONT)} {_pick.choice(_BACK)}"] * 3 + [_fake.last_name() + _pick.choice(["ville", "ton", "burg", " Springs", " Park"])]), 700)

# Surnames that are also town words, or well-known company names, are left out.
_NOT_NAMES = set(_FRONT) | set(_BACK) | {"Duke", "Ford", "Wells", "Chase", "Dell", "Sears", "Service", "Page", "Hall"}
SURNAMES = _unique(lambda: next(n for n in iter(_fake.last_name, None) if n not in _NOT_NAMES), 800)

# Trade -> (name endings, line items as (description, low, high) in dollars). Merged with TRADES in gen2_content.
MORE_TRADES = {
    "roof": (["Roofing", "Roofing & Sheet Metal", "Roof Repair"], [("Tile roof leak repair", 350, 2400), ("Replace pipe boot flashing", 120, 380), ("Roof inspection with photos", 175, 600), ("Shingle repair, per bundle", 90, 180), ("Gutter reattachment", 85, 420)]),
    "paint": (["Painting", "Painting & Waterproofing", "Coatings"], [("Pressure wash and paint monument wall", 600, 4800), ("Repaint clubhouse doors", 240, 1300), ("Exterior paint, per gal", 38, 82), ("Stucco patch and prime", 180, 950), ("Curb numbering", 90, 700)]),
    "plumb": (["Plumbing", "Plumbing & Drain", "Backflow Services"], [("Annual backflow test", 45, 140), ("Clear clogged main line", 180, 690), ("Replace flush valve", 95, 310), ("Water heater replacement", 900, 2700), ("Repair hose bib", 80, 210)]),
    "fence": (["Fence", "Fence & Gate", "Gate Systems"], [("Replace vinyl fence panel", 95, 290), ("Gate operator repair", 210, 1400), ("Chain link repair, per ft", 14, 38), ("Loop detector replacement", 260, 780), ("Gate arm, each", 60, 190)]),
    "signs": (["Signs", "Sign & Graphics", "Printing"], [("No fishing sign, each", 28, 75), ("Vinyl banner", 65, 240), ("Street sign post and blade", 180, 620), ("Business cards, per 500", 35, 90), ("Budget booklet printing", 120, 880)]),
    "catering": (["Catering", "Coffee Service", "Vending"], [("Coffee and tea refill", 35, 190), ("Lunch for staff training", 110, 640), ("Holiday event dessert table", 180, 900), ("Bottled water, per 5 gal", 6, 12), ("Equipment rental - brewer", 20, 60)]),
    "events": (["Entertainment", "Party Rentals", "Events"], [("Bounce house rental", 180, 520), ("DJ service, three hours total", 250, 700), ("Tent 20x20 with setup", 300, 860), ("Folding chair, each", 1, 4), ("Holiday lighting installation", 900, 9800)]),
    "fitness": (["Fitness Repair", "Fitness Equipment", "Gym Services"], [("Treadmill belt replacement", 220, 640), ("Quarterly equipment inspection", 125, 390), ("Cable machine repair", 110, 480), ("Seat pad, each", 45, 130), ("Trip charge", 50, 110)]),
    "insurance": (["Insurance", "Risk Advisors", "Insurance Agency"], [("Property policy renewal", 2400, 21000), ("General liability installment", 700, 5200), ("Bond premium", 100, 650), ("Workers compensation audit adjustment", 80, 1400), ("Broker fee", 75, 400)]),
    "waste": (["Hauling", "Disposal", "Portable Services"], [("Roll-off dumpster, 20 yd", 320, 640), ("Portable restroom, monthly", 85, 210), ("Bulk trash pickup", 90, 480), ("Disposal fee, per ton", 48, 92), ("Pet waste station service", 60, 520)]),
    "courier": (["Courier", "Freight", "Logistics", "Moving & Storage"], [("Same-day delivery", 24, 140), ("Storage unit, monthly", 70, 260), ("Freight - liftgate delivery", 85, 460), ("Fuel surcharge", 6, 58), ("Packing labor", 38, 65)]),
    "auto": (["Auto Repair", "Tire & Auto", "Fleet Service"], [("Oil and filter change", 48, 120), ("Golf cart battery set", 620, 1400), ("Brake pads and rotors", 260, 740), ("Shop supplies", 8, 45), ("Diagnostic time", 95, 180)]),
    "wildlife": (["Wildlife Services", "Animal Control", "Trapping"], [("Feral hog trapping, monthly", 650, 2100), ("Trap setup and removal", 95, 450), ("Nuisance bird deterrent", 140, 980), ("Snake removal", 90, 240)]),
    "lab": (["Laboratories", "Environmental Testing", "Analytical"], [("Water sample - coliform", 28, 75), ("Nutrient panel, per sample", 60, 185), ("Field sampling trip", 90, 310), ("Soil compaction test", 120, 420), ("Report preparation", 75, 350)]),
    "staff": (["Staffing", "Lifeguards", "Recruiting"], [("Lifeguard hours", 19, 34), ("Pool attendant hours", 16, 26), ("Temporary clerk hours", 21, 38), ("Background screening", 25, 90), ("Holiday premium", 60, 420)]),
    "flood": (["Restoration", "Water Damage Repair", "Remediation"], [("Emergency water extraction", 420, 2800), ("Dehumidifier rental, per day", 55, 110), ("Mold treatment", 300, 2600), ("Remove and reset baseboard", 150, 900)]),
    "glass": (["Glass", "Window & Door", "Mirror & Glass"], [("Replace insulated glass unit", 210, 860), ("Door closer adjustment", 75, 190), ("Storefront door repair", 180, 920), ("Screen replacement", 30, 85)]),
}

# Extra line items for trades that already exist in gen2_content.
MORE_ITEMS = {
    "landscape": [("Fertilization - St. Augustine turf", 280, 2600), ("Hedge trimming, additional visit", 120, 780), ("Replace broken spray heads", 65, 310), ("Storm debris cleanup", 250, 3400), ("Plant material - liriope, per tray", 18, 44), ("Wet check, monthly", 90, 460), ("Remove dead shrubs", 110, 640)],
    "ponds": [("Triploid grass carp stocking", 300, 2200), ("Water quality testing", 75, 340), ("Midge fly control", 180, 1100), ("Replace fountain light", 120, 520), ("Littoral shelf planting", 400, 3600)],
    "pool": [("Muriatic acid, per gal", 5, 14), ("Leak detection", 250, 650), ("Pump motor replacement", 480, 1650), ("Pool tile repair", 120, 800), ("Stabilizer, 50 lb", 85, 190)],
    "pest": [("Termite bond renewal", 180, 1200), ("Mosquito misting service", 85, 420), ("Bee removal", 150, 520), ("Bait station refill", 30, 95), ("Lawn insect treatment", 95, 480)],
    "security": [("Rekey cylinder", 18, 55), ("Replace key fob reader", 240, 890), ("DVR hard drive replacement", 190, 460), ("Off-duty officer detail", 160, 740), ("Fire alarm inspection", 180, 650), ("Panic bar repair", 130, 510)],
    "hvac": [("Clean condenser coil", 95, 290), ("Thermostat replacement", 140, 420), ("Drain line flush", 75, 180), ("Blower motor replacement", 380, 1150), ("Filter 20x20x1", 6, 22)],
    "electric": [("Install GFCI outlet", 110, 260), ("Replace photocell", 75, 210), ("Trace underground fault", 180, 940), ("Bucket truck, half day", 280, 690), ("Panel labeling", 90, 340), ("Breaker 20A", 14, 48)],
    "janitorial": [("Deep clean kitchen", 140, 560), ("Paper towels, per case", 28, 64), ("Porter service", 180, 1500), ("Strip and wax floors", 240, 1700), ("Post-event cleanup", 85, 380), ("Trash liners", 18, 72)],
    "it": [("Laptop setup", 95, 260), ("Domain renewal", 14, 48), ("Backup storage, monthly", 25, 180), ("Firewall replacement", 340, 1700), ("ADA document remediation", 120, 1400), ("Phone system support", 45, 320)],
    "supply": [("Toner cartridge, black", 48, 190), ("Hex bolt 3/8 in., per 50", 9, 31), ("Padlock, keyed alike", 11, 34), ("Safety vest", 8, 26), ("Extension cord 50 ft", 22, 58), ("Marking paint, per can", 6, 13), ("Clipboard", 2, 9), ("Folding table 6 ft", 48, 130)],
    "paver": [("Curb repair", 240, 1800), ("Pressure wash pavers", 150, 1300), ("ADA ramp replacement", 900, 5200), ("Paver sealing", 380, 4100), ("Speed hump installation", 700, 2900)],
    "tree": [("Remove hanging limb", 120, 540), ("Tree risk assessment", 150, 700), ("Root barrier installation", 260, 1500), ("Deadwood oaks along main road", 400, 5400), ("Haul off debris", 80, 520)],
}
