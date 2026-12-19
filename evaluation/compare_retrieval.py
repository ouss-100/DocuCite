import sys
import time
from pathlib import Path
import pandas as pd  
from common import is_hit  
from rag import retriever  


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation"))

MODES = {
    "dense": dict(hybrid=False, rerank=False),
    "hybrid": dict(hybrid=True, rerank=False),
    "dense+rerank": dict(hybrid=False, rerank=True),
    "hybrid+rerank": dict(hybrid=True, rerank=True),
}
KS = (1, 3, 5)


def first_hit_rank(chunks, source, keywords) -> int | None:
    for i in range(1, len(chunks) + 1):
        if is_hit(chunks[i - 1 : i], source, keywords):
            return i
    return None


def main():
    questions = pd.read_csv(ROOT / "evaluation" / "questions.csv")
    in_corpus = questions[questions["type"] == "dans_corpus"]
    out_corpus = questions[questions["type"] != "dans_corpus"]
    kmax = max(KS)
    retriever.retrieve("warmup", kmax, hybrid=True, rerank=True)

    rows = []
    for name, opts in MODES.items():
        print(f"Mode {name} ...")
        hits = {k: [] for k in KS}
        rr, times, in_scores, out_scores = [], [], [], []
        for _, q in in_corpus.iterrows():
            t0 = time.time()
            found = retriever.retrieve(q["question"], kmax, **opts)
            times.append(time.time() - t0)
            for k in KS:
                hits[k].append(is_hit(found[:k], q["expected_source"], q["expected_keywords"]))
            rank = first_hit_rank(found, q["expected_source"], q["expected_keywords"])
            rr.append(1 / rank if rank else 0.0)
            in_scores.append(max(c["score"] for c in found))
        for _, q in out_corpus.iterrows():
            found = retriever.retrieve(q["question"], kmax, **opts)
            out_scores.append(max(c["score"] for c in found))

        row = {"mode": name}
        for k in KS:
            row[f"hit@{k}"] = round(sum(hits[k]) / len(hits[k]), 2)
        row[f"MRR@{kmax}"] = round(sum(rr) / len(rr), 3)
        row["latence_s"] = round(sum(times) / len(times), 2)
        row["score_min_dans_corpus"] = round(min(in_scores), 3)
        row["score_max_hors_corpus"] = round(max(out_scores), 3) if out_scores else None
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "evaluation" / "compare_retrieval.csv", index=False)
    print("\n" + df.to_string(index=False))
    print(
        "\nLecture : comparez hit@k et MRR entre modes ; vérifiez que MIN_SCORE reste entre "
        "score_max_hors_corpus et score_min_dans_corpus (le cosinus dense est conservé dans tous les modes)."
    )


if __name__ == "__main__":
    main()
