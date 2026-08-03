import os
import json
import hashlib
import chromadb
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv(override=True)
genai.configure(api_key=os.getenv('GEMINI_API_KEY'))

EMBED_MODEL = 'models/gemini-embedding-001'
CHROMA_DIR = 'data/chroma_store'
HASH_FILE = 'data/doc_hashes.json'
COLLECTION_NAME = 'dociq_documents'

def embed_text(text: str) -> list:
    result = genai.embed_content(model=EMBED_MODEL, content=text, task_type='RETRIEVAL_DOCUMENT')
    return result['embedding']

def embed_query(text: str) -> list:
    result = genai.embed_content(model=EMBED_MODEL, content=text, task_type='RETRIEVAL_QUERY')
    return result['embedding']

def get_collection():
    os.makedirs(CHROMA_DIR, exist_ok=True)
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return client.get_or_create_collection(COLLECTION_NAME)

def load_hashes() -> dict:
    if not os.path.exists(HASH_FILE):
        return {}
    with open(HASH_FILE, 'r') as f:
        return json.load(f)

def save_hashes(hashes: dict):
    os.makedirs('data', exist_ok=True)
    with open(HASH_FILE, 'w') as f:
        json.dump(hashes, f, indent=2)

def file_hash(path: str) -> str:
    with open(path, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()

def index_chunks(chunks: list, source: str, collection):
    existing = collection.get(where={'source': source})
    if existing['ids']:
        collection.delete(ids=existing['ids'])

    ids = [c['id'] for c in chunks]
    embeddings = [embed_text(c['text']) for c in chunks]
    texts = [c['text'] for c in chunks]
    metas = [{'source': c['source']} for c in chunks]

    collection.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metas)
    print(f'Indexed {len(chunks)} chunks for {source}')

def smart_index(docs: list, chunks: list):
    collection = get_collection()
    saved_hashes = load_hashes()
    current_hashes = {}

    for doc in docs:
        current_hash = file_hash(doc['path'])
        current_hashes[doc['filename']] = current_hash

        if saved_hashes.get(doc['filename']) == current_hash:
            print(f'SKIP: {doc["filename"]} (unchanged)')
        else:
            print(f'INDEX: {doc["filename"]} (new or modified)')
            doc_chunks = [c for c in chunks if c['source'] == doc['filename']]
            index_chunks(doc_chunks, doc['filename'], collection)

    save_hashes(current_hashes)
    total = collection.count()
    print(f'Index ready: {total} total chunks')
    return collection