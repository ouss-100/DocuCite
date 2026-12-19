import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

CORPUS_DIR = ROOT / "corpus"
CHROMA_DIR = ROOT / "chroma_db"
COLLECTION_NAME = "rag_corpus"

MIN_PAGE_CHARS = 80
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
MIN_CHUNK_CHARS = 40

EMBED_MODEL = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small")

TOP_K = 4

def _flag(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


OCR_ENABLED = _flag("OCR_ENABLED", "1")
OCR_DPI = int(os.getenv("OCR_DPI", "200"))

HYBRID_ENABLED = _flag("HYBRID_ENABLED", "1")
RERANK_ENABLED = _flag("RERANK_ENABLED", "1")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
CANDIDATES = int(os.getenv("CANDIDATES", "20"))
RRF_K = 60

MIN_SCORE = float(os.getenv("MIN_SCORE", "0.78"))

GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")


def get_groq_key() -> str | None:
    return os.getenv("GROQ_API_KEY")
