from rank_bm25 import BM25Okapi
import numpy as np
from src.embedder import embed_query

class BM25Retriever:
    def __init__(self):
        self.bm25 = None
        self.chunks = []
        self.sources = []

    def index(self, chunks: list, sources: list):
        self.chunks = chunks
        self.sources = sources
        tokenized = [c.lower().split() for c in chunks]
        self.bm25 = BM25Okapi(tokenized)

    def search(self, query: str, top_k: int = 10) -> list:
        tokens = query.lower().split()
        scores = self.bm25.get_scores(tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [{'text': self.chunks[i], 'source': self.sources[i], 'score': float(scores[i])} for i in top_indices]

def dense_search(query: str, collection, top_k: int = 10) -> list:
    vec = embed_query(query)
    results = collection.query(
        query_embeddings=[vec],
        n_results=top_k,
        include=['documents', 'metadatas', 'distances']
    )
    return [
        {'text': d, 'source': m['source'], 'distance': dist}
        for d, m, dist in zip(results['documents'][0], results['metadatas'][0], results['distances'][0])
    ]

def reciprocal_rank_fusion(result_lists: list, k: int = 60) -> list:
    rrf_scores = {}
    chunk_data = {}
    for result_list in result_lists:
        for rank, result in enumerate(result_list, start=1):
            text = result['text']
            rrf_scores[text] = rrf_scores.get(text, 0.0) + (1.0 / (k + rank))
            if text not in chunk_data:
                chunk_data[text] = result
    sorted_texts = sorted(rrf_scores.keys(), key=lambda t: rrf_scores[t], reverse=True)
    merged = []
    for text in sorted_texts:
        result = dict(chunk_data[text])
        result['rrf_score'] = round(rrf_scores[text], 6)
        merged.append(result)
    return merged

def hybrid_search(query: str, collection, bm25_retriever, top_k: int = 5) -> list:
    bm25_results = bm25_retriever.search(query, top_k=10)
    dense_results = dense_search(query, collection, top_k=10)
    merged = reciprocal_rank_fusion([bm25_results, dense_results])
    return merged[:top_k]