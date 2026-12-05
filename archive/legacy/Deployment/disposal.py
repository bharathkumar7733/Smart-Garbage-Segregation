"""
General disposal guidance for the six classes.

Aligned with India's Solid Waste Management (SWM) Rules, 2026 four-stream source
segregation framework (wet, dry, sanitary, special care). Local collection
practice differs, so users should follow their municipality's instructions.
Note: Because the classifier outputs only six material classes, items belonging
to wet, sanitary, or special care streams must be verified manually.
"""

GUIDANCE = {
    "cardboard": {
        "stream": "Dry waste (recyclable)",
        "steps": [
            "Remove tape, plastic film, staples, and food residue.",
            "Flatten boxes and keep them clean and dry.",
        ],
        "caution": (
            "Heavily oily, wet, or food-soaked cardboard (such as greasy pizza boxes) "
            "is usually not recyclable with dry paper/cardboard."
        ),
    },
    "glass": {
        "stream": "Dry waste (recyclable)",
        "steps": [
            "Empty and rinse bottles and jars.",
            "Keep metal or plastic lids separate.",
        ],
        "caution": (
            "Wrap broken glass, label it clearly, and hand it safely to the collector. "
            "Ceramics, mirrors, and Pyrex/ovenware do not go with container glass; "
            "bulbs and tube lights are special care waste."
        ),
    },
    "metal": {
        "stream": "Dry waste (recyclable)",
        "steps": [
            "Empty and rinse cans and tins.",
            "Tuck sharp lids inside the can or wrap edges safely.",
        ],
        "caution": (
            "Batteries and electronics are special care waste. Do not burn or puncture "
            "aerosol cans, and check local rules for paint or solvent tins."
        ),
    },
    "paper": {
        "stream": "Dry waste (recyclable)",
        "steps": [
            "Keep paper clean and dry.",
            "Remove plastic windows, spiral bindings, or covers where possible.",
        ],
        "caution": (
            "Used tissues, greasy/wet paper, thermal receipts, and plastic-laminated or "
            "waxed paper cups are generally not recyclable with clean paper."
        ),
    },
    "plastic": {
        "stream": "Dry waste (recyclability depends on the resin and format)",
        "steps": [
            "Empty, rinse, and dry bottles and rigid containers.",
            "Compress bottles to save bin space.",
        ],
        "caution": (
            "Do not burn plastic. Multi-layer wrappers/films may need separate dry-waste "
            "handling, and containers that held chemicals, pesticides, or oils are "
            "special care waste."
        ),
    },
    "trash": {
        "stream": "Check manually: mixed / non-recyclable (or uncertain) waste",
        "steps": [
            "Inspect first and separate any clean recyclable paper, plastic, metal, glass, or cardboard.",
            "Put food and organic leftovers in wet waste.",
            "Hand over remaining non-recyclable dry rejects as your local collector instructs.",
        ],
        "caution": (
            "The model does not separately classify wet, sanitary, or special care waste: "
            "batteries, bulbs, e-waste, and medicines are special care waste; diapers and "
            "sanitary pads are sanitary waste and must be wrapped separately."
        ),
    },
}

UNCERTAIN_STEPS = [
    "Check the item yourself before putting it in any bin.",
    "Try again with one object, good light, and a plain background.",
    "Keep sharp, chemical, medical, sanitary, or electronic items apart from recyclables.",
]


def get_guidance(label):
    return GUIDANCE[label.lower()]
