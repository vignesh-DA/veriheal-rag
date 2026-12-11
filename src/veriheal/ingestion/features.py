import re


def extract_features(text):
    return {
        "numbers": re.findall(r"(?<!\w)[-−]?\d[\d,]*(?:\.\d+)?", text),
        "units": sorted(
            set(re.findall(r"[$£€₹%]|\b(?:USD|INR|million|billion|percent)\b", text, re.IGNORECASE))
        ),
        "entities": sorted(set(re.findall(r"\b[A-Z][A-Z0-9&]{1,12}\b", text))),
        "negation": sorted(
            set(re.findall(r"\b(?:not|no|never|prohibited|except)\b", text.lower()))
        ),
    }
