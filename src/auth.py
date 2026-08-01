import os
import secrets
import hashlib
import json
from pathlib import Path
from datetime import datetime
from typing import Optional
from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

KEYS_FILE = Path('data/api_keys.json')
PUBLIC_PATHS = {'/health', '/docs', '/openapi.json', '/', '/redoc', '/admin/keys'}

def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()

def load_keys() -> dict:
    if not KEYS_FILE.exists():
        return {}
    return json.loads(KEYS_FILE.read_text())

def _save_keys(keys: dict):
    KEYS_FILE.parent.mkdir(parents=True, exist_ok=True)
    KEYS_FILE.write_text(json.dumps(keys, indent=2))

def generate_key(label: str) -> str:
    raw = 'dociq-' + secrets.token_urlsafe(32)
    keys = load_keys()
    keys[_hash(raw)] = {'label': label, 'created_at': datetime.utcnow().isoformat(), 'requests': 0}
    _save_keys(keys)
    return raw

def validate_key(raw: str) -> Optional[dict]:
    h = _hash(raw)
    keys = load_keys()
    if h not in keys:
        return None
    keys[h]['requests'] += 1
    _save_keys(keys)
    return keys[h]

class AuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        if request.url.path in PUBLIC_PATHS:
            return await call_next(request)
        raw = request.headers.get('X-API-Key')
        if not raw:
            return JSONResponse(status_code=401, content={'detail': 'Missing X-API-Key header.'})
        meta = validate_key(raw)
        if meta is None:
            return JSONResponse(status_code=401, content={'detail': 'Invalid or revoked API key.'})
        request.state.api_key_label = meta['label']
        return await call_next(request)

import time
from collections import defaultdict, deque

_rate_log: dict = defaultdict(deque)
RATE_LIMIT = 20
RATE_WINDOW = 60

class RateLimitMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        if request.url.path in PUBLIC_PATHS:
            return await call_next(request)
        client = getattr(request.state, 'api_key_label', request.client.host if request.client else 'unknown')
        now = time.time()
        log = _rate_log[client]
        while log and log[0] < now - RATE_WINDOW:
            log.popleft()
        if len(log) >= RATE_LIMIT:
            retry = int(log[0] + RATE_WINDOW - now) + 1
            return JSONResponse(status_code=429, content={'detail': f'Rate limit exceeded.', 'retry_after': retry}, headers={'Retry-After': str(retry)})
        log.append(now)
        return await call_next(request)