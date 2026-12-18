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


def search(query_embedding: list[float], k: int) -> list[dict]:
    res = get_collection().query(
        query_embeddings=[query_embedding],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append(
            {
                "text": text,
                "source": meta["source"],
                "page": meta["page"],
                "score": round(1.0 - dist, 4),
            }
        )
    return hits
