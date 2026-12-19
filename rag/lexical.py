import re
import unicodedata
from . import vectorstore

_state: dict = {"count": -1, "bm25": None, "chunks": []}


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.findall(r"\w+", text)


def invalidate() -> None:
    _state.update(count=-1, bm25=None, chunks=[])


def _ensure_index() -> None:
    n = vectorstore.count()
    if _state["bm25"] is not None and _state["count"] == n:
        return
    from rank_bm25 import BM25Okapi

    chunks = vectorstore.get_all()
    _state.update(
        count=n,
        chunks=chunks,
        bm25=BM25Okapi([tokenize(c["text"]) for c in chunks]) if chunks else None,
    )


def search(query: str, k: int) -> list[dict]:
    _ensure_index()
    tokens = tokenize(query)
    if _state["bm25"] is None or not tokens:
        return []
    scores = _state["bm25"].get_scores(tokens)
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [
        {**_state["chunks"][i], "bm25": round(float(scores[i]), 4)}
        for i in order
        if scores[i] > 0
    ]
