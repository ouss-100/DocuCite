
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config


def chunk_pages(
    pages: list[dict],
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
    )
    chunks = []
    for p in pages:
        for i, text in enumerate(splitter.split_text(p["text"])):
            if len(text.strip()) < config.MIN_CHUNK_CHARS:
                continue
            chunks.append(
                {
                    "id": f"{p['source']}::p{p['page']}::c{i}",
                    "text": text,
                    "metadata": {
                        "source": p["source"],
                        "page": int(p["page"]),
                        "chunk_index": i,
                    },
                }
            )
    return chunks
