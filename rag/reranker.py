from functools import lru_cache
from . import config
from sentence_transformers import CrossEncoder

@lru_cache(maxsize=1)
def get_model():
    return CrossEncoder(config.RERANK_MODEL)


def rerank(question: str, candidates: list[dict], k: int) -> list[dict]:
    if not candidates:
        return []
    scores = get_model().predict(
        [(question, c["text"]) for c in candidates], show_progress_bar=False
    )
    for c, s in zip(candidates, scores):
        c["rerank_score"] = round(float(s), 4)
    return sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)[:k]
