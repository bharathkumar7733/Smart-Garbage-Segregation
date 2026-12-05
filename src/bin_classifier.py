"""Independent waste category -> degradable / non-degradable bin decision layer."""

BIN_MAPPING = {
    "food": "degradable",
    "paper": "degradable",
    "cardboard": "degradable",
    "plastic": "non-degradable",
    "glass": "non-degradable",
    "metal": "non-degradable",
    "trash": "non-degradable",
}

LOW_CONFIDENCE_MESSAGE = "Unable to identify this item confidently. Please check it manually."

DISPOSAL_INSTRUCTIONS = {
    "food": "Put the food waste into the degradable bin.",
    "paper": "Put clean, dry paper into the degradable bin.",
    "cardboard": "Flatten clean, dry cardboard and put it into the degradable bin.",
    "plastic": "Empty and rinse plastic containers, then put them into the non-degradable bin.",
    "glass": "Empty, rinse, and carefully place glass items into the non-degradable bin.",
    "metal": "Empty and rinse metal cans or tins, then put them into the non-degradable bin.",
    "trash": "Put non-recyclable general waste into the non-degradable bin.",
}

UNCERTAIN_GUIDANCE = (
    "Do not sort an uncertain item automatically. Inspect the material first, keep electrical, "
    "hazardous, or soiled items out of clean recyclables, or try another photo in bright lighting."
)

SPECIAL_CARE_WARNING = (
    "E-waste (extension sockets, cables, earbuds, appliances), batteries, light bulbs, "
    "chemicals, medicines, and sanitary waste require separate hazardous/special-care disposal "
    "and do not belong in ordinary bins."
)

MUNICIPAL_NOTICE = "Always follow your local municipal waste segregation rules if they differ."


def get_bin(category: str) -> str:
    """Map one of the seven waste categories to 'degradable' or 'non-degradable'."""
    key = category.strip().lower()
    if key not in BIN_MAPPING:
        raise ValueError(f"Unknown waste category: {category!r}")
    return BIN_MAPPING[key]


def recommend_disposal(category: str, confidence: float, threshold: float) -> dict:
    """
    Build a bin recommendation dictionary from predicted category and confidence.
    Suppresses bin assignment whenever confidence < threshold.
    """
    key = category.strip().lower()
    bin_key = get_bin(key)
    conf = float(confidence)
    thresh = float(threshold)
    is_confident = conf >= thresh

    if not is_confident:
        return {
            "category": key,
            "confidence": conf,
            "threshold": thresh,
            "confident": False,
            "bin_key": None,
            "recommended_bin": None,
            "warning": LOW_CONFIDENCE_MESSAGE,
            "instruction": UNCERTAIN_GUIDANCE,
            "special_care_warning": SPECIAL_CARE_WARNING,
            "municipal_notice": MUNICIPAL_NOTICE,
        }

    return {
        "category": key,
        "confidence": conf,
        "threshold": thresh,
        "confident": True,
        "bin_key": bin_key,
        "recommended_bin": bin_key.upper(),
        "warning": None,
        "instruction": DISPOSAL_INSTRUCTIONS[key],
        "special_care_warning": SPECIAL_CARE_WARNING,
        "municipal_notice": MUNICIPAL_NOTICE,
    }
