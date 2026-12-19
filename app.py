import streamlit as st
from rag import config, vectorstore
from rag.generator import LLMError
from rag.ingestion import run_ingestion
from rag.pipeline import ask

st.set_page_config(page_title="Assistant documentaire RAG", page_icon="📚", layout="wide")

if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.header("Paramètres")
    k = st.slider("Nombre de chunks (Top-k)", 1, 10, config.TOP_K)
    min_score = st.slider(
        "Seuil de similarité minimal", 0.0, 1.0, config.MIN_SCORE, 0.01,
        help="Si le meilleur chunk est sous ce seuil, le système répond que l'information est insuffisante.",
    )
    use_memory = st.toggle(
        "Questions de suivi", value=True,
        help="Reformule la question en question autonome à partir des derniers échanges (1 appel LLM en plus).",
    )
    hybrid = st.toggle(
        "Recherche hybride", value=config.HYBRID_ENABLED,
        help="Combine la recherche sémantique et BM25 (mots-clés exacts) par fusion RRF.",
    )
    rerank = st.toggle(
        "Reranking", value=config.RERANK_ENABLED,
        help="Un cross-encoder réordonne les candidats (plus précis, un peu plus lent).",
    )
    diagnostic = st.toggle("Mode diagnostic", value=False, help="Affiche les chunks récupérés, leurs scores et le prompt.")
    st.divider()
    st.caption(f"LLM : `{config.GROQ_MODEL}` (Groq)")
    st.caption(f"Embeddings : `{config.EMBED_MODEL}`")
    if rerank:
        st.caption(f"Reranker : `{config.RERANK_MODEL}`")
    n_chunks = vectorstore.count()
    st.caption(f"Index : {n_chunks} chunks")
    if st.button("(Re)construire l'index"):
        with st.spinner("Indexation en cours..."):
            stats = run_ingestion(log=lambda m: None)
        st.success(f"{stats['documents']} documents, {stats['chunks']} chunks ({stats['seconds']} s)")
        st.rerun()
    if st.button("Effacer l'historique"):
        st.session_state.history = []
        st.rerun()


def render_assistant(res: dict, diagnostic: bool):
    if res.get("standalone_question") and res["standalone_question"] != res["question"]:
        st.caption(f"🔎 Question reformulée : *{res['standalone_question']}*")

    if res["sufficient"]:
        st.markdown(res["answer"])
        st.markdown("**Sources :** " + " · ".join(f"`{s['source']}` p. {s['page']}" for s in res["sources"]))
        with st.expander("Passages utilisés comme preuve"):
            for s in res["sources"]:
                st.markdown(f"**`{s['source']}` — page {s['page']}**")
                st.markdown("> " + s["snippet"].replace("\n", "\n> "))
    else:
        st.warning(res["answer"])
    st.caption(f"Meilleur score : {res['top_score']:.3f} · {res['latency_s']} s")

    if diagnostic:
        with st.expander(f"Chunks récupérés ({len(res['chunks'])})", expanded=True):
            for c in res["chunks"]:
                st.markdown(f"**#{c['rank']}** · `{c['source']}` p. {c['page']} · cosinus **{c['score']:.3f}**"
                    + (f" · rerank **{c['rerank_score']:.3f}**" if "rerank_score" in c else "")
                    + (f" · BM25 **{c['bm25']:.2f}**" if "bm25" in c else ""))
                st.text(c["text"])
                st.divider()
        if res["prompt"]:
            with st.expander("Prompt envoyé au LLM"):
                st.code(res["prompt"], language="text")


st.title("📚 Assistant documentaire (RAG)")
st.caption("Posez une question : la réponse est générée uniquement à partir du corpus, avec ses sources.")

if n_chunks == 0:
    st.warning("L'index est vide. Placez vos documents dans `corpus/` puis cliquez sur « (Re)construire l'index ».")
    st.stop()

for turn in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        render_assistant(turn, diagnostic)

question = st.chat_input("Votre question...")
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Recherche et génération..."):
                res = ask(
                    question,
                    k=k,
                    min_score=min_score,
                    hybrid=hybrid,
                    rerank=rerank,
                    history=st.session_state.history if use_memory else None,
                )
        except LLMError as e:
            st.error(str(e))
            st.stop()
        render_assistant(res, diagnostic)
    st.session_state.history.append(res)
