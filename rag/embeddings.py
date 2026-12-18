from functools import lru_cache
from . import config


@lru_cache(maxsize=1)
def get_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(config.EMBED_MODEL)


def _is_e5() -> bool:
    return "e5" in config.EMBED_MODEL.lower()


def embed_passages(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    prefix = "passage: " if _is_e5() else ""
    vecs = get_model().encode(
        [prefix + t for t in texts],
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vecs.tolist()


def embed_query(question: str) -> list[float]:
    prefix = "query: " if _is_e5() else ""
    vec = get_model().encode([prefix + question], normalize_embeddings=True, show_progress_bar=False)
    return vec[0].tolist()
