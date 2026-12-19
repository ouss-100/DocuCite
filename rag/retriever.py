from . import config, embeddings, lexical, reranker, vectorstore


class IndexNotBuiltError(RuntimeError):
    pass


def rrf_fuse(rankings: list[list[dict]], k_rrf: int = config.RRF_K) -> list[dict]:
    fused: dict[str, dict] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            entry = fused.setdefault(hit["id"], {**hit, "rrf": 0.0})
            entry.update({k: v for k, v in hit.items() if k not in entry})
            entry["rrf"] += 1.0 / (k_rrf + rank)
    return sorted(fused.values(), key=lambda h: h["rrf"], reverse=True)


def retrieve(
    question: str,
    k: int = config.TOP_K,
    hybrid: bool = config.HYBRID_ENABLED,
    rerank: bool = config.RERANK_ENABLED,
) -> list[dict]:
    if vectorstore.count() == 0:
        raise IndexNotBuiltError("L'index est vide : lancez `python ingest.py`.")

    n = max(k, config.CANDIDATES) if (hybrid or rerank) else k
    qvec = embeddings.embed_query(question)
    hits = vectorstore.search(qvec, n)

    if hybrid:
        lex = lexical.search(question, n)
        known = {h["id"] for h in hits}
        missing = [h["id"] for h in lex if h["id"] not in known]
        cos = vectorstore.cosine_scores(missing, qvec)  # chunks trouvés seulement par BM25
        for h in lex:
            if h["id"] in cos:
                h["score"] = cos[h["id"]]
        hits = rrf_fuse([hits, lex])

    hits = reranker.rerank(question, hits[:n], k) if rerank else hits[:k]

    for rank, h in enumerate(hits, start=1):
        h["rank"] = rank
    return hits
