import sqlite3
from pathlib import Path
from typing import Dict, Any, List

DB_PATH = Path(__file__).parent / "frauds.db"

def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        '''
        CREATE TABLE IF NOT EXISTS frauds (
            id TEXT PRIMARY KEY,
            time_ind INTEGER,
            transac_type TEXT,
            amount REAL,
            src_acc TEXT,
            dst_acc TEXT,
            proba REAL,
            prediction INTEGER,
            status TEXT DEFAULT 'new',
            created_at TEXT
        )
        '''
    )
    conn.commit()
    conn.close()

def insert_fraud(rec: Dict[str, Any]):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        '''
        INSERT INTO frauds (id, time_ind, transac_type, amount, src_acc, dst_acc, proba, prediction, status, created_at)
        VALUES (:id, :time_ind, :transac_type, :amount, :src_acc, :dst_acc, :proba, :prediction, :status, :created_at)
        ''',
        rec
    )
    conn.commit()
    conn.close()

def list_frauds(limit: int = 100, status: str = None) -> List[Dict[str, Any]]:
    conn = get_conn()
    cur = conn.cursor()
    if status:
        cur.execute("SELECT * FROM frauds WHERE status = ? ORDER BY created_at DESC LIMIT ?", (status, limit))
    else:
        cur.execute("SELECT * FROM frauds ORDER BY created_at DESC LIMIT ?", (limit,))
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows