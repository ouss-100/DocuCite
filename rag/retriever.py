from . import config, embeddings, vectorstore


class IndexNotBuiltError(RuntimeError):
    pass


def retrieve(question: str, k: int = config.TOP_K) -> list[dict]:
    if vectorstore.count() == 0:
        raise IndexNotBuiltError("L'index est vide : lancez `python ingest.py`.")
    hits = vectorstore.search(embeddings.embed_query(question), k)
    for rank, h in enumerate(hits, start=1):
        h["rank"] = rank
    return hits
