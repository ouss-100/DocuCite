import math


def keywords_of(value) -> list[str]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    return [k.strip().lower() for k in str(value).split("|") if k.strip()]


def is_hit(chunks: list[dict], expected_source, expected_keywords) -> bool:
    kws = keywords_of(expected_keywords)
    for c in chunks:
        if expected_source and c["source"] != expected_source:
            continue
        text = c["text"].lower()
        if not kws or any(k in text for k in kws):
            return True
    return False
