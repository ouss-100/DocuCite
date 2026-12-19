import time
from . import chunking, embeddings, lexical, loader, vectorstore

def run_ingestion(log=print) -> dict:
    t0 = time.time()
    log("1-2. Chargement et nettoyage des documents...")
    pages = loader.load_corpus()
    n_docs = len({p["source"] for p in pages})
    log(f"     {n_docs} document(s), {len(pages)} page(s) exploitables")

    log("3. Découpage en chunks avec métadonnées...")
    chunks = chunking.chunk_pages(pages)
    log(f"     {len(chunks)} chunks")

    log("4. Calcul des embeddings (premier lancement : téléchargement du modèle)...")
    vectors = embeddings.embed_passages([c["text"] for c in chunks])

    log("5. Indexation dans ChromaDB...")
    collection = vectorstore.reset_collection()
    vectorstore.add_chunks(collection, chunks, vectors)

    lexical.invalidate()

    stats = {
        "documents": n_docs,
        "pages": len(pages),
        "chunks": len(chunks),
        "seconds": round(time.time() - t0, 1),
    }
    log(f"Terminé : {stats}")
    return stats
