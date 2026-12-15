import json
import os
import numpy as np
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

HELP_CENTER_PATH = "data/help_center.json"
CHROMA_PATH = "chroma_store"
COLLECTION_NAME = "policies_partD"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_policies():
    with open(HELP_CENTER_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def build_index():
    docs = load_policies()
    model = SentenceTransformer(EMBED_MODEL)

    ids, indexed_strings, metadatas, raw_texts = [], [], [], []
    for d in docs:
        doc_id = d["doc_id"]
        text = d["text"]
        indexed = f"{doc_id}: {text}"
        category = doc_id.split("-")[1] if "-" in doc_id else "unknown"
        ids.append(doc_id)
        indexed_strings.append(indexed)
        raw_texts.append(text)
        metadatas.append({"category": category})

    # Lengths (for chunking justification in report)
    max_raw = max(len(t) for t in raw_texts)
    max_idx = max(len(s) for s in indexed_strings)
    print(f"Longest policy text alone: {max_raw} chars")
    print(f"Longest indexed string '<doc_id>: <text>': {max_idx} chars")

    # Recursive character splitter chunk_size=300 -> one chunk per doc either way
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0)
    raw_counts = [len(splitter.split_text(t)) for t in raw_texts]
    idx_counts = [len(splitter.split_text(s)) for s in indexed_strings]
    assert all(c == 1 for c in raw_counts), f"raw split >1: {raw_counts}"
    assert all(c == 1 for c in idx_counts), f"indexed split >1: {idx_counts}"
    print(f"All {len(docs)} documents remain 1 chunk each (chunk_size=300) for both raw and indexed strings.")

    emb = model.encode(indexed_strings, normalize_embeddings=True, show_progress_bar=False)
    emb = np.asarray(emb, dtype=np.float32)
    dim = emb.shape[1]
    norms = np.linalg.norm(emb, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6), "Embeddings not unit length"
    print(f"Vector dimension: {dim}; unit-length assertion passed (atol=1e-6).")

    client = chromadb.PersistentClient(
        path=CHROMA_PATH,
        settings=Settings(anonymized_telemetry=False),
    )
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        ids=ids,
        documents=indexed_strings,
        embeddings=emb.tolist(),
        metadatas=metadatas,
    )

    print(f"Collection count: {collection.count()}")

    # Metadata-filtered query example: only refund policies (category RF)
    q = "refund policy for cancelled order"
    q_emb = model.encode([q], normalize_embeddings=True)[0]
    res = collection.query(
        query_embeddings=[q_emb.tolist()],
        n_results=3,
        where={"category": "RF"},
    )
    print("\nMetadata-filtered query (where category='RF'):")
    for i, doc_id in enumerate(res["ids"][0]):
        dist = res["distances"][0][i]
        print(f"  {doc_id}  distance={dist:.4f}  similarity={1-dist:.4f}")


if __name__ == "__main__":
    build_index()