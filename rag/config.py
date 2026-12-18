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

MIN_SCORE = float(os.getenv("MIN_SCORE", "0.78"))

GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")


def get_groq_key() -> str | None:
    return os.getenv("GROQ_API_KEY")
