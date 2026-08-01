import os
import sys
import uuid
import json
import google.generativeai as genai
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional, List
from dotenv import load_dotenv
import uvicorn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ingestion import load_all_documents
from src.chunker import chunk_documents
from src.embedder import smart_index, embed_query, get_collection
from src.retriever import BM25Retriever, hybrid_search
from src.generator import generate_answer, stream_answer
from src.database import init_db, save_turn, get_history, list_sessions, delete_session
from src.auth import AuthMiddleware, RateLimitMiddleware, generate_key, load_keys

load_dotenv()
genai.configure(api_key=os.getenv('GEMINI_API_KEY'))

app = FastAPI(title='DocIQ Enterprise Assistant', version='1.0.0', description='Production-oriented RAG prototype for enterprise document intelligence.')

app.add_middleware(RateLimitMiddleware)
app.add_middleware(AuthMiddleware)

app.mount('/static', StaticFiles(directory='ui'), name='static')

DOCS_FOLDER = 'documents'
collection = None
bm25 = None
total_chunks = 0

@app.get('/')
def serve_ui():
    return FileResponse('ui/index.html')

@app.post('/admin/keys')
def create_key(label: str, admin_secret: str):
    expected = os.getenv('ADMIN_SECRET', 'dociq-admin-2026')
    if admin_secret != expected:
        raise HTTPException(status_code=403, detail='Invalid admin secret.')
    key = generate_key(label)
    return {'key': key, 'label': label, 'warning': 'Save this key — it will not be shown again.'}

@app.get('/admin/keys')
def list_keys(admin_secret: str):
    expected = os.getenv('ADMIN_SECRET', 'dociq-admin-2026')
    if admin_secret != expected:
        raise HTTPException(status_code=403, detail='Invalid admin secret.')
    return load_keys()

@app.on_event('startup')
async def startup():
    global collection, bm25, total_chunks
    init_db()
    docs = load_all_documents(DOCS_FOLDER)
    chunks = chunk_documents(docs)
    collection = smart_index(docs, chunks)
    total_chunks = collection.count()
    bm25 = BM25Retriever()
    bm25.index([c['text'] for c in chunks], [c['source'] for c in chunks])
    print(f'DocIQ ready: {total_chunks} chunks indexed')

class ChatRequest(BaseModel):
    question: str
    session_id: Optional[str] = None

class SourceInfo(BaseModel):
    source: str
    preview: str
    rrf_score: Optional[float] = None

class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceInfo]
    session_id: str
    turn_number: int

class IngestRequest(BaseModel):
    filename: str
    content: str

@app.get('/health')
def health():
    return {'status': 'ok', 'service': 'DocIQ Enterprise Assistant', 'version': '1.0.0', 'chunks_indexed': total_chunks, 'total_sessions': len(list_sessions())}

@app.post('/query', response_model=ChatResponse)
def query(request: ChatRequest):
    global total_chunks
    session_id = request.session_id or str(uuid.uuid4())
    history = get_history(session_id)
    try:
        chunks = hybrid_search(request.question, collection, bm25, top_k=5)
        if not chunks:
            raise HTTPException(status_code=404, detail='No relevant documents found.')
        answer = generate_answer(request.question, chunks)
        save_turn(session_id, request.question, answer)
        sources = [SourceInfo(source=c['source'], preview=c['text'][:150], rrf_score=c.get('rrf_score')) for c in chunks]
        return ChatResponse(answer=answer, sources=sources, session_id=session_id, turn_number=len(history)+1)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post('/query/stream')
def query_stream(request: ChatRequest):
    session_id = request.session_id or str(uuid.uuid4())
    try:
        chunks = hybrid_search(request.question, collection, bm25, top_k=5)
        if not chunks:
            def err():
                yield f'data: {json.dumps({"error": "No relevant documents found."})}\n\n'
                yield f'data: {json.dumps({"done": True})}\n\n'
            return StreamingResponse(err(), media_type='text/event-stream')

        question_cap = request.question
        session_cap = session_id
        full_answer = []

        def generate():
            for event in stream_answer(question_cap, chunks):
                try:
                    data = json.loads(event.replace('data: ', '').strip())
                    if 'token' in data:
                        full_answer.append(data['token'])
                    if data.get('done'):
                        save_turn(session_cap, question_cap, ''.join(full_answer))
                        yield f'data: {json.dumps({"done": True, "session_id": session_cap})}\n\n'
                        return
                except Exception:
                    pass
                yield event

        return StreamingResponse(generate(), media_type='text/event-stream', headers={'Cache-Control': 'no-cache'})
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post('/ingest')
def ingest(request: IngestRequest):
    global total_chunks
    from src.chunker import chunk_text
    from src.embedder import index_chunks
    chunks_text = chunk_text(request.content)
    chunks = [{'id': f'{request.filename}_c{i}', 'text': t, 'source': request.filename} for i, t in enumerate(chunks_text)]
    index_chunks(chunks, request.filename, collection)
    bm25.index(
        bm25.chunks + [c['text'] for c in chunks],
        bm25.sources + [request.filename] * len(chunks)
    )
    total_chunks += len(chunks)
    return {'filename': request.filename, 'chunks_added': len(chunks), 'total_chunks': total_chunks}

@app.get('/sessions')
def sessions():
    return list_sessions()

@app.get('/session/{session_id}')
def get_session(session_id: str):
    history = get_history(session_id)
    if not history:
        raise HTTPException(status_code=404, detail='Session not found.')
    return {'session_id': session_id, 'turns': len(history), 'history': history}

@app.delete('/session/{session_id}')
def remove_session(session_id: str):
    deleted = delete_session(session_id)
    if deleted == 0:
        raise HTTPException(status_code=404, detail='Session not found.')
    return {'deleted': deleted, 'session_id': session_id}

if __name__ == '__main__':
    uvicorn.run('api.main:app', host='0.0.0.0', port=8000, reload=False)