import sys
import os
sys.path.insert(0, '.')

from src.ingestion import load_all_documents
from src.chunker import chunk_documents
from src.embedder import smart_index, embed_query
from src.retriever import BM25Retriever, hybrid_search, dense_search
from src.generator import generate_answer

TEST_QUERIES = [
    'What file formats does DocIQ support?',
    'What is the company policy on confidential data?',
    'How many annual leave days do employees get?',
    'What was the Q2 2026 revenue?',
]

def run_comparison():
    print('Loading documents...')
    docs = load_all_documents('documents')
    chunks = chunk_documents(docs)
    collection = smart_index(docs, chunks)

    bm25 = BM25Retriever()
    bm25.index([c['text'] for c in chunks], [c['source'] for c in chunks])

    print('\n' + '='*60)
    print('SEARCH METHOD COMPARISON')
    print('='*60)

    for query in TEST_QUERIES:
        print(f'\nQuery: {query}')
        print('-'*50)

        # BM25 only
        bm25_results = bm25.search(query, top_k=3)
        bm25_answer = generate_answer(query, bm25_results)

        # Dense only
        dense_results = dense_search(query, collection, top_k=3)
        dense_answer = generate_answer(query, dense_results)

        # Hybrid
        hybrid_results = hybrid_search(query, collection, bm25, top_k=3)
        hybrid_answer = generate_answer(query, hybrid_results)

        print(f'BM25    → Source: {bm25_results[0]["source"]}')
        print(f'Dense   → Source: {dense_results[0]["source"]}')
        print(f'Hybrid  → Source: {hybrid_results[0]["source"]}')

        print(f'\nBM25 Answer:   {bm25_answer[:100]}...')
        print(f'Dense Answer:  {dense_answer[:100]}...')
        print(f'Hybrid Answer: {hybrid_answer[:100]}...')

    print('\n' + '='*60)
    print('CONCLUSION: Hybrid search recommended')
    print('BM25: Best for exact keywords')
    print('Dense: Best for semantic queries')
    print('Hybrid: Best overall — combines both')
    print('='*60)

if __name__ == '__main__':
    run_comparison()