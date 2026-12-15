import re
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())

class DenseRetriever:
    def __init__(self, collection, model):
        self.collection = collection
        self.model = model
    def retrieve(self, query: str, k: int = 10) -> list[str]:
        q_emb = self.model.encode([query], normalize_embeddings=True)[0]
        res = self.collection.query(query_embeddings=[q_emb.tolist()], n_results=k)
        return res["ids"][0]

class BM25Retriever:
    def __init__(self, docs: list[dict]):
        self.doc_ids = [d["doc_id"] for d in docs]
        corpus = [f"{d['doc_id']}: {d['text']}" for d in docs]
        self.bm25 = BM25Okapi([tokenize(c) for c in corpus])
    def retrieve(self, query: str, k: int = 10) -> list[str]:
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        return [self.doc_ids[i] for i in order[:k] if scores[i] > 0]

class HybridRetriever:
    def __init__(self, dense: DenseRetriever, bm25: BM25Retriever, k_rrf: int = 60):
        self.dense, self.bm25, self.k_rrf = dense, bm25, k_rrf
    def retrieve(self, query: str, k: int = 10) -> list[str]:
        dense_ids = self.dense.retrieve(query, k=10)
        bm25_ids = self.bm25.retrieve(query, k=10)
        scores = {}
        for rank, doc_id in enumerate(dense_ids, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (self.k_rrf + rank)
        for rank, doc_id in enumerate(bm25_ids, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (self.k_rrf + rank)
        return sorted(scores.keys(), key=lambda d: -scores[d])[:k]

class CrossEncoderRetriever:
    def __init__(self, hybrid: HybridRetriever, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.hybrid = hybrid
        self.doc_texts = {}
        try:
            self.reranker = CrossEncoder(model_name)
            self.available = True
        except Exception as e:
            print(f"[retrieval] CrossEncoder unavailable ({type(e).__name__}); row (d)=row (c).")
            self.reranker = None
            self.available = False
    def set_doc_texts(self, docs: list[dict]):
        for d in docs:
            self.doc_texts[d["doc_id"]] = f"{d['doc_id']}: {d['text']}"
    def retrieve(self, query: str, k: int = 10) -> list[str]:
        candidates = self.hybrid.retrieve(query, k=10)
        if not self.available:
            return candidates[:k]
        pairs = [(query, self.doc_texts[c]) for c in candidates if c in self.doc_texts]
        if not pairs:
            return candidates[:k]
        scores = self.reranker.predict(pairs)
        ranked = sorted(zip(candidates, scores), key=lambda x: -float(x[1]))
        return [c for c, _ in ranked[:k]]