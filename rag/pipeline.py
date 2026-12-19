import re
import time
from . import config, generator, retriever

INSUFFICIENT_MSG = (
    "Les documents du corpus ne contiennent pas assez d'information "
    "pour répondre à cette question."
)
HISTORY_TURNS = 3  


def _unique_sources(chunks: list[dict]) -> list[dict]:
    seen, out = set(), []
    for c in chunks:
        key = (c["source"], c["page"])
        if key not in seen:
            seen.add(key)
            out.append({"source": c["source"], "page": c["page"], "snippet": c["text"], "score": c["score"]})
    return out


def ask(
    question: str,
    k: int = config.TOP_K,
    min_score: float = config.MIN_SCORE,
    history: list[dict] | None = None,
    hybrid: bool = config.HYBRID_ENABLED,
    rerank: bool = config.RERANK_ENABLED,
) -> dict:
    t0 = time.time()

    
    standalone = question
    if history:
        try:
            standalone = generator.rewrite_question(question, history[-HISTORY_TURNS:])
        except generator.LLMError:
            standalone = question  

    chunks = retriever.retrieve(standalone, k, hybrid=hybrid, rerank=rerank)
    top_score = max((c["score"] for c in chunks), default=0.0)

    result = {
        "question": question,
        "standalone_question": standalone,
        "answer": INSUFFICIENT_MSG,
        "sufficient": False,
        "sources": [],
        "chunks": chunks,
        "prompt": None,
        "top_score": top_score,
    }

    
    if top_score >= min_score:
        answer, prompt = generator.generate(standalone, chunks)
        result["prompt"] = prompt
        
        if generator.INSUFFICIENT_TOKEN not in answer:
            cited = sorted({int(n) for n in re.findall(r"\[S(\d+)\]", answer) if 1 <= int(n) <= len(chunks)})
            used = [chunks[i - 1] for i in cited] or chunks
            result.update(answer=answer, sufficient=True, sources=_unique_sources(used))

    result["latency_s"] = round(time.time() - t0, 2)
    return result
