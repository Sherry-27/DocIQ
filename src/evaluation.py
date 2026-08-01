import os
import google.generativeai as genai
from dotenv import load_dotenv
import re

load_dotenv()
genai.configure(api_key=os.getenv('GEMINI_API_KEY'))

MODEL = 'gemini-1.5-flash'

def _judge(prompt: str) -> float:
    model = genai.GenerativeModel(MODEL)
    response = model.generate_content(prompt)
    matches = re.findall(r'\d+\.\d+|\d+', response.text.strip())
    if not matches:
        return 0.0
    return max(0.0, min(1.0, float(matches[0])))

def faithfulness(question: str, answer: str, chunks: list) -> float:
    context = '\n\n'.join(c['text'] for c in chunks)
    prompt = f'''Score FAITHFULNESS from 0.0 to 1.0.
Every claim in the answer must be supported by the context.

CONTEXT: {context}
QUESTION: {question}
ANSWER: {answer}

Output ONLY a float between 0.0 and 1.0.
Score:'''
    return _judge(prompt)

def context_recall(question: str, chunks: list, ground_truth: str) -> float:
    context = '\n\n'.join(c['text'] for c in chunks)
    prompt = f'''Score CONTEXT RECALL from 0.0 to 1.0.
Does the context contain enough info to answer the ground truth?

QUESTION: {question}
GROUND TRUTH: {ground_truth}
CONTEXT: {context}

Output ONLY a float between 0.0 and 1.0.
Score:'''
    return _judge(prompt)

TEST_CASES = [
    {
        'question': 'What file formats does DocIQ support?',
        'ground_truth': 'DocIQ supports PDF, DOCX, and TXT file formats.'
    },
    {
        'question': 'What is the company policy on sharing confidential data?',
        'ground_truth': 'Employees must not share confidential data with external AI services.'
    },
    {
        'question': 'How many annual leave days do employees get?',
        'ground_truth': 'Employees get 20 annual leave days per calendar year.'
    },
    {
        'question': 'What was the total revenue in Q2 2026?',
        'ground_truth': 'Total revenue was $3.2 million in Q2 2026.'
    },
]

def run_evaluation(retrieve_fn, generate_fn):
    print('\n=== DocIQ RAGAS Evaluation ===\n')
    faith_scores = []
    recall_scores = []

    for case in TEST_CASES:
        chunks = retrieve_fn(case['question'])
        answer = generate_fn(case['question'], chunks)
        f = faithfulness(case['question'], answer, chunks)
        r = context_recall(case['question'], chunks, case['ground_truth'])
        faith_scores.append(f)
        recall_scores.append(r)
        print(f'Q: {case["question"][:50]}')
        print(f'  Faithfulness: {f:.2f} | Context Recall: {r:.2f}\n')

    avg_f = sum(faith_scores) / len(faith_scores)
    avg_r = sum(recall_scores) / len(recall_scores)

    print('=' * 40)
    print(f'Avg Faithfulness:    {avg_f:.4f} (threshold: 0.70)')
    print(f'Avg Context Recall:  {avg_r:.4f} (threshold: 0.70)')
    print(f'PASS: {avg_f >= 0.70 and avg_r >= 0.70}')
    print('=' * 40)
    return {'faithfulness': avg_f, 'context_recall': avg_r}

if __name__ == '__main__':
    import sys
    sys.path.insert(0, '.')
    from src.embedder import get_collection, smart_index
    from src.retriever import BM25Retriever, hybrid_search
    from src.generator import generate_answer
    from src.ingestion import load_all_documents
    from src.chunker import chunk_documents

    docs = load_all_documents('documents')
    chunks = chunk_documents(docs)
    collection = smart_index(docs, chunks)
    bm25 = BM25Retriever()
    bm25.index([c['text'] for c in chunks], [c['source'] for c in chunks])

    retrieve = lambda q: hybrid_search(q, collection, bm25, top_k=5)
    run_evaluation(retrieve, generate_answer)