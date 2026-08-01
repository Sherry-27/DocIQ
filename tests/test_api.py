import sys
import os
import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def make_app():
    with patch('google.generativeai.configure'), \
         patch('google.generativeai.GenerativeModel') as MockModel, \
         patch('chromadb.PersistentClient') as MockChroma, \
         patch('src.embedder.smart_index') as MockIndex, \
         patch('src.database.init_db'), \
         patch('src.retriever.BM25Retriever'):
        mock_response = MagicMock()
        mock_response.text = 'DocIQ is an enterprise RAG system. [Source: product_manual.txt]'
        MockModel.return_value.generate_content.return_value = mock_response
        mock_col = MagicMock()
        mock_col.count.return_value = 25
        mock_col.query.return_value = {
            'documents': [['DocIQ supports PDF, DOCX, and TXT formats.']],
            'metadatas': [[{'source': 'product_manual.txt'}]],
            'distances': [[0.15]],
        }
        MockChroma.return_value.get_or_create_collection.return_value = mock_col
        MockIndex.return_value = mock_col
        from api.main import app
        return app

app = make_app()
client = TestClient(app)

def test_health():
    r = client.get('/health')
    assert r.status_code == 200
    assert r.json()['status'] == 'ok'

def test_query_requires_question():
    r = client.post('/query', json={})
    assert r.status_code == 422

def test_query_returns_answer():
    r = client.post('/query', json={'question': 'What is DocIQ?'})
    assert r.status_code == 200
    assert 'answer' in r.json()
    assert 'session_id' in r.json()

def test_query_no_key_returns_401():
    r = client.post('/query', json={'question': 'test'}, headers={'X-API-Key': 'wrong'})
    assert r.status_code == 401

def test_session_not_found():
    r = client.get('/session/nonexistent')
    assert r.status_code == 404

def test_ingest_requires_fields():
    r = client.post('/ingest', json={'filename': 'test.txt'})
    assert r.status_code == 422