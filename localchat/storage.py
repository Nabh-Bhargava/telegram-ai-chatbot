import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Usage:
    prompt_tokens: int = 0
    reply_tokens: int = 0
    replies: int = 0
    last_context: int = 0  # tokens in the context after the latest reply


SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at REAL NOT NULL,
    summarized INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages (chat_id, id);
CREATE TABLE IF NOT EXISTS summaries (
    chat_id INTEGER PRIMARY KEY,
    text TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS usage (
    chat_id INTEGER PRIMARY KEY,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    reply_tokens INTEGER NOT NULL DEFAULT 0,
    replies INTEGER NOT NULL DEFAULT 0,
    last_context INTEGER NOT NULL DEFAULT 0
);
"""


class Storage:
    """All saved data lives here. No Telegram or Ollama code."""

    def __init__(self, path):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.executescript(SCHEMA)
        self._db.commit()

    # ---------- messages ----------

    def add_message(self, chat_id: int, role: str, content: str) -> int:
        with self._db:
            cur = self._db.execute(
                "INSERT INTO messages (chat_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                (chat_id, role, content, time.time()),
            )
        return cur.lastrowid

    def get_active_messages(self, chat_id: int) -> list[dict]:
        """Messages not yet folded into the summary, oldest first."""
        rows = self._db.execute(
            "SELECT role, content FROM messages WHERE chat_id = ? AND summarized = 0 ORDER BY id",
            (chat_id,),
        ).fetchall()
        return [{"role": role, "content": content} for role, content in rows]

    # ---------- summary ----------

    def get_summary(self, chat_id: int) -> str:
        row = self._db.execute(
            "SELECT text FROM summaries WHERE chat_id = ?", (chat_id,)
        ).fetchone()
        return row[0] if row else ""

    def set_summary(self, chat_id: int, text: str) -> None:
        with self._db:
            self._db.execute(
                "INSERT INTO summaries (chat_id, text) VALUES (?, ?) "
                "ON CONFLICT(chat_id) DO UPDATE SET text = excluded.text",
                (chat_id, text),
            )

    # ---------- usage ----------

    def get_usage(self, chat_id: int) -> Usage:
        row = self._db.execute(
            "SELECT prompt_tokens, reply_tokens, replies, last_context FROM usage WHERE chat_id = ?",
            (chat_id,),
        ).fetchone()
        return Usage(*row) if row else Usage()

    def save_usage(self, chat_id: int, usage: Usage) -> None:
        with self._db:
            self._db.execute(
                "INSERT INTO usage (chat_id, prompt_tokens, reply_tokens, replies, last_context) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(chat_id) DO UPDATE SET "
                "prompt_tokens = excluded.prompt_tokens, reply_tokens = excluded.reply_tokens, "
                "replies = excluded.replies, last_context = excluded.last_context",
                (chat_id, usage.prompt_tokens, usage.reply_tokens, usage.replies, usage.last_context),
            )

    # ---------- deleting ----------

    def reset_chat(self, chat_id: int) -> None:
        """/reset: delete history and summary, keep lifetime totals."""
        with self._db:
            self._db.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))
            self._db.execute("DELETE FROM summaries WHERE chat_id = ?", (chat_id,))
            self._db.execute("UPDATE usage SET last_context = 0 WHERE chat_id = ?", (chat_id,))

    def forget_chat(self, chat_id: int) -> None:
        """/forget: delete everything, including lifetime totals."""
        with self._db:
            self._db.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))
            self._db.execute("DELETE FROM summaries WHERE chat_id = ?", (chat_id,))
            self._db.execute("DELETE FROM usage WHERE chat_id = ?", (chat_id,))

    def close(self) -> None:
        self._db.close()