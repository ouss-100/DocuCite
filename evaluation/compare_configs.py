import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation"))

import chromadb  
import pandas as pd  

from common import is_hit  
from rag import chunking, embeddings, loader  

CONFIGS = [(500, 80), (900, 150), (1300, 200)]  
KS = (1, 3, 5)


def build_index(pages, size, overlap):
    chunks = chunking.chunk_pages(pages, chunk_size=size, chunk_overlap=overlap)
    vecs = embeddings.embed_passages([c["text"] for c in chunks])
    col = chromadb.EphemeralClient().create_collection(
        f"cmp_{size}_{overlap}", metadata={"hnsw:space": "cosine"}
    )
    for i in range(0, len(chunks), 500):
        part = chunks[i : i + 500]
        col.add(
            ids=[c["id"] for c in part],
            documents=[c["text"] for c in part],
            metadatas=[c["metadata"] for c in part],
            embeddings=vecs[i : i + 500],
        )
    return col, len(chunks)


def search(col, question, k):
    res = col.query(
        query_embeddings=[embeddings.embed_query(question)],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    return [
        {"text": t, "source": m["source"], "page": m["page"], "score": 1 - d}
        for t, m, d in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]


def main():
    questions = pd.read_csv(ROOT / "evaluation" / "questions.csv")
    pages = loader.load_corpus()
    rows = []
    for size, overlap in CONFIGS:
        print(f"Config chunk_size={size}, overlap={overlap} ...")
        col, n = build_index(pages, size, overlap)
        hits = {k: [] for k in KS}
        in_scores, out_scores = [], []
        for _, q in questions.iterrows():
            found = search(col, q["question"], max(KS))
            if q["type"] == "dans_corpus":
                in_scores.append(found[0]["score"])
                for k in KS:
                    hits[k].append(is_hit(found[:k], q["expected_source"], q["expected_keywords"]))
            else:
                out_scores.append(found[0]["score"])
        row = {"chunk_size": size, "overlap": overlap, "n_chunks": n}
        for k in KS:
            row[f"hit@{k}"] = round(sum(hits[k]) / len(hits[k]), 2)
        row["score_min_dans_corpus"] = round(min(in_scores), 3)
        row["score_max_hors_corpus"] = round(max(out_scores), 3) if out_scores else None
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "evaluation" / "compare.csv", index=False)
    print("\n" + df.to_string(index=False))
    print(
        "\nLecture : choisissez la config avec le meilleur hit@3/hit@5 ; "
        "MIN_SCORE doit être entre score_max_hors_corpus et score_min_dans_corpus."
    )


if __name__ == "__main__":
    main()
