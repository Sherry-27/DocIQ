# DocIQ — Enterprise Document Intelligence

A production-oriented RAG prototype that enables employees to query company documents in natural language with cited answers.

## Stack
- Embeddings: Google Gemini
- Vector Store: ChromaDB (persistent)
- Retrieval: Hybrid BM25 + Dense + RRF
- Generation: Gemini 1.5 Flash (streaming)
- Backend: FastAPI + SQLite
- Auth: API key + rate limiting
- Deploy: Docker

## Setup
```bash
pip install -r requirements.txt
echo "GEMINI_API_KEY=your_key" > .env
python -m api.main
```

## Docker
```bash
docker compose up -d
```

## API Endpoints
- GET /health
- POST /query
- POST /query/stream
- POST /ingest
- GET /sessions
- GET /session/{id}
- DELETE /session/{id}
- POST /admin/keys