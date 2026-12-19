import chromadb
from . import config


def _client():
    return chromadb.PersistentClient(path=str(config.CHROMA_DIR))


def get_collection():
    return _client().get_or_create_collection(
        name=config.COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )


def reset_collection():
    client = _client()
    try:
        client.delete_collection(config.COLLECTION_NAME)
    except Exception:
        pass
    return client.get_or_create_collection(
        name=config.COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )


def add_chunks(collection, chunks: list[dict], embeddings: list[list[float]], batch: int = 500):
    for i in range(0, len(chunks), batch):
        part = chunks[i : i + batch]
        collection.add(
            ids=[c["id"] for c in part],
            documents=[c["text"] for c in part],
            metadatas=[c["metadata"] for c in part],
            embeddings=embeddings[i : i + batch],
        )


def count() -> int:
    return get_collection().count()


def get_all() -> list[dict]:
    res = get_collection().get(include=["documents", "metadatas"])
    return [
        {"id": i, "text": t, "source": m["source"], "page": m["page"]}
        for i, t, m in zip(res["ids"], res["documents"], res["metadatas"])
    ]


def cosine_scores(ids: list[str], query_embedding: list[float]) -> dict[str, float]:
    """Cosinus requête/chunk pour des ids donnés (embeddings normalisés -> produit scalaire)."""
    if not ids:
        return {}
    res = get_collection().get(ids=ids, include=["embeddings"])
    return {
        i: round(float(sum(a * b for a, b in zip(vec, query_embedding))), 4)
        for i, vec in zip(res["ids"], res["embeddings"])
    }


def search(query_embedding: list[float], k: int) -> list[dict]:
    res = get_collection().query(
        query_embeddings=[query_embedding],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for id_, text, meta, dist in zip(
        res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        hits.append(
            {
                "id": id_,
                "text": text,
                "source": meta["source"],
                "page": meta["page"],
                "score": round(1.0 - dist, 4),
            }
        )
    return hits
