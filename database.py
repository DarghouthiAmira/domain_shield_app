import sqlite3
import os
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app_history.db")

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS domain_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            domain TEXT NOT NULL,
            risk_score REAL NOT NULL,
            status TEXT NOT NULL,
            entropy REAL NOT NULL,
            analyzed_at TEXT NOT NULL
        )
    """)
    cursor.execute("DROP TABLE IF EXISTS scans")
    conn.commit()
    conn.close()

def save_analysis(domain: str, risk_score: float, status: str, entropy: float):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    analyzed_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute(
        "INSERT INTO domain_logs (domain, risk_score, status, entropy, analyzed_at) VALUES (?, ?, ?, ?, ?)",
        (domain, risk_score, status, entropy, analyzed_at)
    )
    conn.commit()
    conn.close()

def get_history(limit: int = 50):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id, domain, risk_score, status, entropy, analyzed_at FROM domain_logs ORDER BY id DESC LIMIT ?",
        (limit,)
    )
    rows = cursor.fetchall()
    conn.close()
    return rows

def delete_multiple_analyses(record_ids: list[int]):
    if not record_ids:
        return
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    placeholders = ",".join("?" for _ in record_ids)
    cursor.execute(f"DELETE FROM domain_logs WHERE id IN ({placeholders})", record_ids)
    conn.commit()
    conn.close()