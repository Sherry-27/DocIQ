import sqlite3
import os
from typing import List, Dict

DB_PATH = 'data/dociq.db'

def get_connection():
    os.makedirs('data', exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_connection()
    conn.execute('''
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            timestamp DATETIME DEFAULT (datetime('now'))
        )
    ''')
    conn.execute('CREATE INDEX IF NOT EXISTS idx_session ON conversations (session_id)')
    conn.commit()
    conn.close()
    print(f'Database initialised: {DB_PATH}')

def save_turn(session_id: str, question: str, answer: str):
    conn = get_connection()
    conn.execute('INSERT INTO conversations (session_id, question, answer) VALUES (?, ?, ?)', (session_id, question, answer))
    conn.commit()
    conn.close()

def get_history(session_id: str) -> List[Dict]:
    conn = get_connection()
    rows = conn.execute('SELECT question, answer, timestamp FROM conversations WHERE session_id = ? ORDER BY id ASC', (session_id,)).fetchall()
    conn.close()
    return [{'question': r['question'], 'answer': r['answer'], 'timestamp': r['timestamp']} for r in rows]

def list_sessions() -> List[Dict]:
    conn = get_connection()
    rows = conn.execute('''
        SELECT session_id, COUNT(*) as turns, MIN(timestamp) as started, MAX(timestamp) as last_active
        FROM conversations GROUP BY session_id ORDER BY last_active DESC
    ''').fetchall()
    conn.close()
    return [dict(r) for r in rows]

def delete_session(session_id: str) -> int:
    conn = get_connection()
    cursor = conn.execute('DELETE FROM conversations WHERE session_id = ?', (session_id,))
    count = cursor.rowcount
    conn.commit()
    conn.close()
    return count