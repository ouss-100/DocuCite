import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation"))

import pandas as pd  

from common import is_hit  
from rag.pipeline import ask  


def main():
    df = pd.read_csv(ROOT / "evaluation" / "questions.csv")
    rows = []
    for _, r in df.iterrows():
        res = ask(r["question"])  
        in_corpus = r["type"] == "dans_corpus"
        rows.append(
            {
                "id": r["id"],
                "type": r["type"],
                "question": r["question"],
                "reponse_attendue": r["reponse_attendue"],
                "reponse_systeme": res["answer"],
                "suffisant": res["sufficient"],
                "top_score": res["top_score"],
                "sources": "; ".join(f"{s['source']} p.{s['page']}" for s in res["sources"]),
                "hit_at_k": is_hit(res["chunks"], r["expected_source"], r["expected_keywords"]) if in_corpus else "",
                "refus_correct": (res["sufficient"] if in_corpus else not res["sufficient"]),
                "latence_s": res["latency_s"],
                "reponse_correcte": "",
                "sources_correctes": "",
            }
        )
        print(f"[{r['id']}] score={res['top_score']:.3f} suffisant={res['sufficient']} hit={rows[-1]['hit_at_k']}")
        time.sleep(2)  
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "evaluation" / "results.csv", index=False, encoding="utf-8-sig")

    inside = out[out["type"] == "dans_corpus"]
    outside = out[out["type"] == "hors_corpus"]
    print("\n=== Résumé ===")
    print(f"Hit@k (dans le corpus)         : {inside['hit_at_k'].astype(bool).mean():.0%}")
    print(f"Réponses données (dans corpus) : {inside['suffisant'].mean():.0%}")
    print(f"Refus corrects (hors corpus)   : {(~outside['suffisant']).mean():.0%}")
    print(f"Score min dans corpus = {inside['top_score'].min():.3f} | score max hors corpus = {outside['top_score'].max():.3f}")
    print("-> un bon MIN_SCORE se place entre ces deux valeurs.")
    print(f"Résultats écrits dans {ROOT / 'evaluation' / 'results.csv'} (compléter les 2 colonnes manuelles)")


if __name__ == "__main__":
    main()
