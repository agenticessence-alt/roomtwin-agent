"""SQLite-backed session and message memory for RoomTwin Agent."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SessionMemory:
    """Persistent conversation memory using stdlib sqlite3 with strict connection cleanup."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL DEFAULT '',
                    tool_calls TEXT,
                    tool_call_id TEXT,
                    name TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_session_id
                    ON messages(session_id, id);
                """
            )

    def ensure_session(self, session_id: str, title: str = "") -> dict[str, Any]:
        """Ensure a session row exists and return its metadata."""
        now = _utc_now()
        clean_title = (title or "").strip()[:120]
        with self._connect() as conn:
            row = conn.execute(
                "SELECT session_id, title, created_at, updated_at FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO sessions (session_id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                    (session_id, clean_title, now, now),
                )
                return {
                    "session_id": session_id,
                    "title": clean_title,
                    "created_at": now,
                    "updated_at": now,
                }

            existing_title = row["title"]
            if clean_title and not existing_title:
                conn.execute(
                    "UPDATE sessions SET title = ?, updated_at = ? WHERE session_id = ?",
                    (clean_title, now, session_id),
                )
                return {
                    "session_id": row["session_id"],
                    "title": clean_title,
                    "created_at": row["created_at"],
                    "updated_at": now,
                }

            return {
                "session_id": row["session_id"],
                "title": existing_title,
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }

    def append_message(
        self,
        session_id: str,
        role: str,
        content: str = "",
        tool_calls: Optional[list[dict[str, Any]]] = None,
        tool_call_id: Optional[str] = None,
        name: Optional[str] = None,
    ) -> int:
        """Append a message to a session and return its inserted integer row ID."""
        now = _utc_now()
        content_str = "" if content is None else str(content)
        tool_calls_json = json.dumps(tool_calls, ensure_ascii=False) if tool_calls is not None else None
        auto_title = content_str.strip().splitlines()[0][:64] if role == "user" and content_str.strip() else ""

        with self._connect() as conn:
            row = conn.execute(
                "SELECT session_id, title FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO sessions (session_id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                    (session_id, auto_title, now, now),
                )
            else:
                new_title = row["title"] or auto_title
                conn.execute(
                    "UPDATE sessions SET title = ?, updated_at = ? WHERE session_id = ?",
                    (new_title, now, session_id),
                )

            cursor = conn.execute(
                """
                INSERT INTO messages (session_id, role, content, tool_calls, tool_call_id, name, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, role, content_str, tool_calls_json, tool_call_id, name, now),
            )
            return int(cursor.lastrowid)

    def get_messages(self, session_id: str, limit: int = 40) -> list[dict[str, Any]]:
        """Fetch up to `limit` most recent messages for a session in chronological order."""
        safe_limit = max(1, int(limit))
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, session_id, role, content, tool_calls, tool_call_id, name, created_at
                FROM (
                    SELECT id, session_id, role, content, tool_calls, tool_call_id, name, created_at
                    FROM messages
                    WHERE session_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                )
                ORDER BY id ASC
                """,
                (session_id, safe_limit),
            ).fetchall()

        result: list[dict[str, Any]] = []
        for row in rows:
            parsed_calls: Optional[list[dict[str, Any]]] = None
            if row["tool_calls"]:
                try:
                    parsed_calls = json.loads(row["tool_calls"])
                except json.JSONDecodeError:
                    parsed_calls = None
            result.append(
                {
                    "id": int(row["id"]),
                    "session_id": row["session_id"],
                    "role": row["role"],
                    "content": row["content"],
                    "tool_calls": parsed_calls,
                    "tool_call_id": row["tool_call_id"],
                    "name": row["name"],
                    "created_at": row["created_at"],
                }
            )
        return result

    def list_sessions(self, limit: int = 20) -> list[dict[str, Any]]:
        """List recent sessions ordered by most recently updated."""
        safe_limit = max(1, int(limit))
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    s.session_id,
                    s.title,
                    s.created_at,
                    s.updated_at,
                    COUNT(m.id) AS message_count
                FROM sessions s
                LEFT JOIN messages m ON m.session_id = s.session_id
                GROUP BY s.session_id
                ORDER BY s.updated_at DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()

        return [
            {
                "session_id": row["session_id"],
                "title": row["title"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "message_count": int(row["message_count"]),
            }
            for row in rows
        ]

    def clear_session(self, session_id: str) -> None:
        """Delete all messages and the session record for `session_id`."""
        with self._connect() as conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
