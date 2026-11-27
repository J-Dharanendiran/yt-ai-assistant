"""SQLite-backed history for previously analyzed videos."""
from __future__ import annotations
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).resolve().parents[2] / "data" / "history.db"


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_history() -> None:
    with _connect() as connection:
        connection.execute("""CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL,
            source_label TEXT NOT NULL, video_url TEXT, summary_json TEXT NOT NULL,
            chunks_json TEXT NOT NULL, transcript_text TEXT NOT NULL,
            created_at TEXT NOT NULL, is_favorite INTEGER NOT NULL DEFAULT 0
        )""")


def save_analysis(*, title: str, source_label: str, video_url: str | None,
                  summary: dict, chunks: list[dict], transcript_text: str) -> int:
    initialize_history()
    created_at = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    with _connect() as connection:
        cursor = connection.execute(
            "INSERT INTO analyses (title, source_label, video_url, summary_json, chunks_json, transcript_text, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (title, source_label, video_url, json.dumps(summary, ensure_ascii=False),
             json.dumps(chunks, ensure_ascii=False), transcript_text, created_at),
        )
        return int(cursor.lastrowid)


def list_analyses(search: str = "", favorites_only: bool = False) -> list[dict]:
    initialize_history()
    clauses, values = [], []
    if search.strip():
        clauses.append("(title LIKE ? OR source_label LIKE ?)")
        term = f"%{search.strip()}%"
        values.extend([term, term])
    if favorites_only:
        clauses.append("is_favorite = 1")
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with _connect() as connection:
        rows = connection.execute(
            f"SELECT id, title, source_label, video_url, created_at, is_favorite FROM analyses {where} ORDER BY id DESC", values
        ).fetchall()
    return [dict(row) for row in rows]


def get_analysis(analysis_id: int) -> dict | None:
    initialize_history()
    with _connect() as connection:
        row = connection.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
    if row is None:
        return None
    item = dict(row)
    item["summary"] = json.loads(item.pop("summary_json"))
    item["chunks"] = json.loads(item.pop("chunks_json"))
    return item


def toggle_favorite(analysis_id: int) -> None:
    with _connect() as connection:
        connection.execute("UPDATE analyses SET is_favorite = CASE is_favorite WHEN 1 THEN 0 ELSE 1 END WHERE id = ?", (analysis_id,))


def delete_analysis(analysis_id: int) -> None:
    with _connect() as connection:
        connection.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,))


def history_stats() -> dict:
    initialize_history()
    with _connect() as connection:
        row = connection.execute("SELECT COUNT(*) AS total, SUM(is_favorite) AS favorites FROM analyses").fetchone()
    return {"total": int(row["total"] or 0), "favorites": int(row["favorites"] or 0)}
