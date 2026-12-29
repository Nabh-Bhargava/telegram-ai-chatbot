"""SQLite storage: conversations, messages, summaries, usage, settings, vectors and topics.
One file (data/chat.db). Each conversation owns its messages, summary, per-chat usage,
message vectors and (in topic mode) its Telegram topic link. Deleting a conversation
removes all of them through ON DELETE CASCADE. Lifetime totals live in their own row
and are only wiped by forget_all().
"""
from __future__ import annotations


import sqlite3
import time
from array import array
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


PLACEHOLDER_NAME = "New chat"
FALLBACK_TITLE_CHARS = 30
SCHEMA_VERSION = 4
ACTIVE_KEY = "active_conversation_id"


_SCHEMA = [
    """CREATE TABLE IF NOT EXISTS conversations (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        name        TEXT    NOT NULL DEFAULT 'New chat',
        name_locked INTEGER NOT NULL DEFAULT 0,
        created_at  REAL    NOT NULL,
        updated_at  REAL    NOT NULL,
        model       TEXT    NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS messages (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
        role            TEXT    NOT NULL,
        content         TEXT    NOT NULL,
        created_at      REAL    NOT NULL,
        summarized      INTEGER NOT NULL DEFAULT 0
    )""",
    "CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id, id)",
    """CREATE TABLE IF NOT EXISTS message_embeddings (
        message_id INTEGER PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
        model      TEXT    NOT NULL,
        dims       INTEGER NOT NULL,
        vector     BLOB    NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS summaries (
        conversation_id INTEGER PRIMARY KEY REFERENCES conversations(id) ON DELETE CASCADE,
        text            TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS usage (
        conversation_id INTEGER PRIMARY KEY REFERENCES conversations(id) ON DELETE CASCADE,
        prompt_tokens   INTEGER NOT NULL DEFAULT 0,
        reply_tokens    INTEGER NOT NULL DEFAULT 0,
        replies         INTEGER NOT NULL DEFAULT 0,
        last_context    INTEGER NOT NULL DEFAULT 0
    )""",
    """CREATE TABLE IF NOT EXISTS lifetime_usage (
        id            INTEGER PRIMARY KEY CHECK (id = 1),
        prompt_tokens INTEGER NOT NULL DEFAULT 0,
        reply_tokens  INTEGER NOT NULL DEFAULT 0,
        replies       INTEGER NOT NULL DEFAULT 0
    )""",
    "INSERT OR IGNORE INTO lifetime_usage (id) VALUES (1)",
    """CREATE TABLE IF NOT EXISTS settings (
        key   TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )""",
    # Step 4b: one Telegram topic per conversation, and each topic belongs to one chat.
    """CREATE TABLE IF NOT EXISTS conversation_topics (
        conversation_id   INTEGER PRIMARY KEY REFERENCES conversations(id) ON DELETE CASCADE,
        chat_id           INTEGER NOT NULL,
        message_thread_id INTEGER NOT NULL,
        stale             INTEGER NOT NULL DEFAULT 0,
        fail_count        INTEGER NOT NULL DEFAULT 0,
        UNIQUE (chat_id, message_thread_id)
    )""",
]


@dataclass
class Usage:
    prompt_tokens: int = 0
    reply_tokens: int = 0
    replies: int = 0
    last_context: int = 0


@dataclass
class Conversation:
    id: int
    name: str
    name_locked: bool
    created_at: float
    updated_at: float
    model: str


@dataclass
class TopicLink:
    conversation_id: int
    chat_id: int
    message_thread_id: int
    stale: bool
    fail_count: int


def fallback_title(text: str) -> str:
    """First ~30 characters of a message, used when no model title is available.
    Returns "" for blank text."""
    flat = " ".join(text.split())
    return flat[:FALLBACK_TITLE_CHARS].rstrip()


def _create_schema(conn: sqlite3.Connection) -> None:
    for statement in _SCHEMA:
        conn.execute(statement)


def _to_conversation(row: sqlite3.Row) -> Conversation:
    return Conversation(
        id=row["id"],
        name=row["name"],
        name_locked=bool(row["name_locked"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        model=row["model"],
    )


def _to_topic(row: sqlite3.Row) -> TopicLink:
    return TopicLink(
        conversation_id=row["conversation_id"],
        chat_id=row["chat_id"],
        message_thread_id=row["message_thread_id"],
        stale=bool(row["stale"]),
        fail_count=row["fail_count"],
    )


class Storage:
    def __init__(self, path: str | Path, default_model: str):
        self.path = Path(path)
        self.default_model = default_model
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # isolation_level=None: we control transactions ourselves (see _tx)
        self._conn = sqlite3.connect(self.path, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._migrate()
        self.active_conversation()  # guarantees there is always an active chat

    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield self._conn
        except BaseException:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
            raise
        else:
            self._conn.execute("COMMIT")

    # ------------------------------------------------------------------
    # Migration
    # ------------------------------------------------------------------

    def _migrate(self) -> None:
        version = self._conn.execute("PRAGMA user_version").fetchone()[0]
        if version >= SCHEMA_VERSION:
            return
        if self._has_messages_table():
            self._backup()  # keep a copy of existing data before any upgrade
        if self._has_legacy_layout():
            self._migrate_legacy()
        else:
            # Covers new databases and older schema versions. Every statement uses
            # IF NOT EXISTS, so existing tables and messages are left alone.
            with self._tx() as c:
                _create_schema(c)
                c.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def _has_messages_table(self) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'messages'").fetchone()
        return row is not None

    def _has_legacy_layout(self) -> bool:
        columns = [row[1] for row in self._conn.execute("PRAGMA table_info(messages)")]
        return "chat_id" in columns

    def _backup(self) -> None:
        backup_path = self.path.with_name(self.path.name + ".bak")
        if backup_path.exists():
            backup_path = self.path.with_name(f"{self.path.name}.bak-{int(time.time())}")
        dest = sqlite3.connect(backup_path)
        try:
            self._conn.backup(dest)
        finally:
            dest.close()

    def _migrate_legacy(self) -> None:
        """Move the Step 7 single-chat tables into one conversation per old chat_id."""
        now = time.time()
        with self._tx() as c:
            for table in ("messages", "summaries", "usage"):
                c.execute(f"ALTER TABLE {table} RENAME TO {table}_old")
            _create_schema(c)
            chat_ids = [row[0] for row in c.execute(
                "SELECT chat_id FROM messages_old "
                "UNION SELECT chat_id FROM summaries_old "
                "UNION SELECT chat_id FROM usage_old ORDER BY 1")]
            for number, chat_id in enumerate(chat_ids, start=1):
                first_user = c.execute(
                    "SELECT content FROM messages_old "
                    "WHERE chat_id = ? AND role = 'user' ORDER BY id LIMIT 1",
                    (chat_id,)).fetchone()
                span = c.execute(
                    "SELECT MIN(created_at), MAX(created_at) FROM messages_old WHERE chat_id = ?",
                    (chat_id,)).fetchone()
                name = (fallback_title(first_user[0]) if first_user else "") or f"Chat {number}"
                cur = c.execute(
                    "INSERT INTO conversations (name, name_locked, created_at, updated_at, model) "
                    "VALUES (?, 0, ?, ?, ?)",
                    (name, span[0] or now, span[1] or now, self.default_model))
                conv_id = cur.lastrowid
                c.execute(
                    "INSERT INTO messages (id, conversation_id, role, content, created_at, summarized) "
                    "SELECT id, ?, role, content, created_at, summarized "
                    "FROM messages_old WHERE chat_id = ?",
                    (conv_id, chat_id))
                c.execute(
                    "INSERT INTO summaries (conversation_id, text) "
                    "SELECT ?, text FROM summaries_old WHERE chat_id = ?",
                    (conv_id, chat_id))
                c.execute(
                    "INSERT INTO usage (conversation_id, prompt_tokens, reply_tokens, replies, last_context) "
                    "SELECT ?, prompt_tokens, reply_tokens, replies, last_context "
                    "FROM usage_old WHERE chat_id = ?",
                    (conv_id, chat_id))
            totals = c.execute(
                "SELECT COALESCE(SUM(prompt_tokens), 0), COALESCE(SUM(reply_tokens), 0), "
                "COALESCE(SUM(replies), 0) FROM usage_old").fetchone()
            c.execute(
                "UPDATE lifetime_usage SET prompt_tokens = ?, reply_tokens = ?, replies = ? WHERE id = 1",
                tuple(totals))
            if chat_ids:
                newest = c.execute(
                    "SELECT id FROM conversations ORDER BY updated_at DESC, id DESC LIMIT 1").fetchone()
                c.execute(
                    "INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)",
                    (ACTIVE_KEY, str(newest[0])))
            for table in ("messages", "summaries", "usage"):
                c.execute(f"DROP TABLE {table}_old")
            c.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    # ------------------------------------------------------------------
    # Settings and conversations
    # ------------------------------------------------------------------

    def get_setting(self, key: str) -> str | None:
        row = self._conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def set_setting(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)", (key, value))

    def _active_id(self) -> int | None:
        value = self.get_setting(ACTIVE_KEY)
        return int(value) if value is not None else None

    def get_conversation(self, conversation_id: int) -> Conversation | None:
        row = self._conn.execute(
            "SELECT * FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
        return _to_conversation(row) if row else None

    def list_conversations(self) -> list[Conversation]:
        """Most recently used first."""
        rows = self._conn.execute(
            "SELECT * FROM conversations ORDER BY updated_at DESC, id DESC").fetchall()
        return [_to_conversation(row) for row in rows]

    def active_conversation(self) -> Conversation:
        """The active chat. Falls back to the newest chat, or creates "New chat" if none exist."""
        active_id = self._active_id()
        if active_id is not None:
            conv = self.get_conversation(active_id)
            if conv is not None:
                return conv
        existing = self.list_conversations()
        if existing:
            self.set_active(existing[0].id)
            return existing[0]
        return self.create_conversation()

    def create_conversation(
        self,
        name: str | None = None,
        model: str | None = None,
        activate: bool = True,
    ) -> Conversation:
        """A name given here is locked. Without one the chat is "New chat" and can be auto-named."""
        now = time.time()
        clean = (name or "").strip()
        title = clean or PLACEHOLDER_NAME
        locked = 1 if clean else 0
        with self._tx():
            cur = self._conn.execute(
                "INSERT INTO conversations (name, name_locked, created_at, updated_at, model) "
                "VALUES (?, ?, ?, ?, ?)",
                (title, locked, now, now, model or self.default_model))
            new_id = cur.lastrowid
            if activate:
                self._conn.execute(
                    "INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)",
                    (ACTIVE_KEY, str(new_id)))
        return self.get_conversation(new_id)

    def set_active(self, conversation_id: int) -> Conversation:
        conv = self.get_conversation(conversation_id)
        if conv is None:
            raise LookupError(f"No conversation with id {conversation_id}")
        self.set_setting(ACTIVE_KEY, str(conversation_id))
        return conv

    def rename_conversation(self, conversation_id: int, name: str) -> None:
        """A manual rename locks the name so auto-naming never overwrites it."""
        self._conn.execute(
            "UPDATE conversations SET name = ?, name_locked = 1 WHERE id = ?",
            (name.strip(), conversation_id))

    def set_auto_name(self, conversation_id: int, name: str) -> bool:
        """Set an automatic title, but only if the user hasn't named the chat.
        Returns True if the name was written."""
        cur = self._conn.execute(
            "UPDATE conversations SET name = ? WHERE id = ? AND name_locked = 0",
            (name.strip(), conversation_id))
        return cur.rowcount > 0

    def set_model(self, conversation_id: int, model: str) -> None:
        self._conn.execute(
            "UPDATE conversations SET model = ? WHERE id = ?", (model, conversation_id))

    def delete_conversation(self, conversation_id: int) -> Conversation:
        """Delete one chat and everything in it. Returns the chat that is active afterwards:
        the most recently used one, or a fresh "New chat" if none are left."""
        if self.get_conversation(conversation_id) is None:
            raise LookupError(f"No conversation with id {conversation_id}")
        with self._tx():
            if self._active_id() == conversation_id:
                self._conn.execute("DELETE FROM settings WHERE key = ?", (ACTIVE_KEY,))
            self._conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
        return self.active_conversation()

    def forget_all(self) -> Conversation:
        """Delete every chat, summary, vector, topic link and total. Leaves one empty "New chat"."""
        with self._tx():
            self._conn.execute("DELETE FROM conversations")
            self._conn.execute("DELETE FROM settings WHERE key = ?", (ACTIVE_KEY,))
            self._conn.execute(
                "UPDATE lifetime_usage SET prompt_tokens = 0, reply_tokens = 0, replies = 0 WHERE id = 1")
        return self.active_conversation()

    # ------------------------------------------------------------------
    # Topic links (Step 4b): which Telegram topic belongs to which chat
    # ------------------------------------------------------------------

    def link_topic(self, conversation_id: int, chat_id: int, message_thread_id: int) -> None:
        """Connect a conversation to a Telegram topic. Raises sqlite3.IntegrityError if the
        topic already belongs to a conversation, or this conversation already has a topic."""
        self._conn.execute(
            "INSERT INTO conversation_topics (conversation_id, chat_id, message_thread_id) "
            "VALUES (?, ?, ?)",
            (conversation_id, chat_id, message_thread_id))

    def get_topic(self, conversation_id: int) -> TopicLink | None:
        row = self._conn.execute(
            "SELECT * FROM conversation_topics WHERE conversation_id = ?",
            (conversation_id,)).fetchone()
        return _to_topic(row) if row else None

    def find_topic_conversation(self, chat_id: int, message_thread_id: int) -> int | None:
        row = self._conn.execute(
            "SELECT conversation_id FROM conversation_topics "
            "WHERE chat_id = ? AND message_thread_id = ?",
            (chat_id, message_thread_id)).fetchone()
        return row["conversation_id"] if row else None

    def list_topics(self) -> list[TopicLink]:
        rows = self._conn.execute(
            "SELECT * FROM conversation_topics ORDER BY conversation_id").fetchall()
        return [_to_topic(row) for row in rows]

    def set_topic_state(self, conversation_id: int, stale: bool, fail_count: int) -> None:
        """Used by stale-topic handling (Step 4b-7)."""
        self._conn.execute(
            "UPDATE conversation_topics SET stale = ?, fail_count = ? WHERE conversation_id = ?",
            (1 if stale else 0, fail_count, conversation_id))

    def relink_topic(self, conversation_id: int, message_thread_id: int) -> None:
        """Point a chat at a new Telegram topic, used when its old topic was deleted.
        Clears the stale flag and the failure count. Raises sqlite3.IntegrityError if
        another chat already uses that topic."""
        self._conn.execute(
            "UPDATE conversation_topics SET message_thread_id = ?, stale = 0, fail_count = 0 "
            "WHERE conversation_id = ?",
            (message_thread_id, conversation_id))

    # ------------------------------------------------------------------
    # Messages and summaries (per conversation)
    # ------------------------------------------------------------------

    def add_message(self, conversation_id: int, role: str, content: str) -> None:
        now = time.time()
        with self._tx():
            self._conn.execute(
                "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                (conversation_id, role, content, now))
            self._conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))

    def message_count(self, conversation_id: int) -> int:
        return self._conn.execute(
            "SELECT COUNT(*) FROM messages WHERE conversation_id = ?",
            (conversation_id,)).fetchone()[0]

    def get_active_messages(self, conversation_id: int) -> list[dict]:
        """Messages not yet folded into the summary, oldest first."""
        rows = self._conn.execute(
            "SELECT role, content FROM messages "
            "WHERE conversation_id = ? AND summarized = 0 ORDER BY id",
            (conversation_id,)).fetchall()
        return [{"role": row["role"], "content": row["content"]} for row in rows]

    def get_active_rows(self, conversation_id: int) -> list[dict]:
        """Like get_active_messages, but with each message's id (needed for folding)."""
        rows = self._conn.execute(
            "SELECT id, role, content FROM messages "
            "WHERE conversation_id = ? AND summarized = 0 ORDER BY id",
            (conversation_id,)).fetchall()
        return [{"id": row["id"], "role": row["role"], "content": row["content"]} for row in rows]

    def fold_messages(self, conversation_id: int, last_message_id: int, summary: str) -> None:
        """Save a new summary and mark messages up to last_message_id as folded.
        Folded messages stay in the database; they are only left out of the prompt."""
        with self._tx():
            self._conn.execute(
                "INSERT INTO summaries (conversation_id, text) VALUES (?, ?) "
                "ON CONFLICT(conversation_id) DO UPDATE SET text = excluded.text",
                (conversation_id, summary))
            self._conn.execute(
                "UPDATE messages SET summarized = 1 WHERE conversation_id = ? AND id <= ?",
                (conversation_id, last_message_id))

    def reset_conversation(self, conversation_id: int) -> None:
        """Clear this chat's messages, vectors and summary. Keeps its name, topic and usage totals."""
        with self._tx():
            self._conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
            self._conn.execute("DELETE FROM summaries WHERE conversation_id = ?", (conversation_id,))
            self._conn.execute(
                "UPDATE usage SET last_context = 0 WHERE conversation_id = ?", (conversation_id,))

    def get_summary(self, conversation_id: int) -> str | None:
        row = self._conn.execute(
            "SELECT text FROM summaries WHERE conversation_id = ?", (conversation_id,)).fetchone()
        return row["text"] if row else None

    def set_summary(self, conversation_id: int, text: str) -> None:
        self._conn.execute(
            "INSERT INTO summaries (conversation_id, text) VALUES (?, ?) "
            "ON CONFLICT(conversation_id) DO UPDATE SET text = excluded.text",
            (conversation_id, text))

    # ------------------------------------------------------------------
    # Message vectors (for finding older messages by meaning)
    # ------------------------------------------------------------------

    def save_embedding(self, message_id: int, model: str, vector: list[float]) -> None:
        """Store one message's vector as compact float32 bytes."""
        blob = array("f", vector).tobytes()
        self._conn.execute(
            "INSERT OR REPLACE INTO message_embeddings (message_id, model, dims, vector) "
            "VALUES (?, ?, ?, ?)",
            (message_id, model, len(vector), blob))

    def load_embeddings(self, conversation_id: int, model: str) -> list[tuple[int, list[float]]]:
        """(message_id, vector) for every message in this chat embedded with this model.
        Summarized messages are included, because they can still be relevant."""
        rows = self._conn.execute(
            "SELECT e.message_id, e.vector FROM message_embeddings e "
            "JOIN messages m ON m.id = e.message_id "
            "WHERE m.conversation_id = ? AND e.model = ? ORDER BY e.message_id",
            (conversation_id, model)).fetchall()
        result = []
        for row in rows:
            vector = array("f")
            vector.frombytes(row["vector"])
            result.append((row["message_id"], list(vector)))
        return result

    def messages_without_embedding(self, conversation_id: int, model: str) -> list[dict]:
        """Messages in this chat that have no vector for this model yet.
        Blank messages are skipped, since there is nothing to embed."""
        rows = self._conn.execute(
            "SELECT m.id, m.content FROM messages m "
            "LEFT JOIN message_embeddings e ON e.message_id = m.id AND e.model = ? "
            "WHERE m.conversation_id = ? AND e.message_id IS NULL AND TRIM(m.content) <> '' "
            "ORDER BY m.id",
            (model, conversation_id)).fetchall()
        return [{"id": row["id"], "content": row["content"]} for row in rows]

    # ------------------------------------------------------------------
    # Usage (informational only, no limits)
    # ------------------------------------------------------------------

    def get_usage(self, conversation_id: int) -> Usage:
        row = self._conn.execute(
            "SELECT prompt_tokens, reply_tokens, replies, last_context FROM usage "
            "WHERE conversation_id = ?", (conversation_id,)).fetchone()
        if row is None:
            return Usage()
        return Usage(row["prompt_tokens"], row["reply_tokens"], row["replies"], row["last_context"])

    def save_usage(self, conversation_id: int, usage: Usage) -> None:
        self._conn.execute(
            "INSERT INTO usage (conversation_id, prompt_tokens, reply_tokens, replies, last_context) "
            "VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(conversation_id) DO UPDATE SET "
            "prompt_tokens = excluded.prompt_tokens, reply_tokens = excluded.reply_tokens, "
            "replies = excluded.replies, last_context = excluded.last_context",
            (conversation_id, usage.prompt_tokens, usage.reply_tokens, usage.replies, usage.last_context))

    def record_usage(
        self,
        conversation_id: int,
        prompt_tokens: int,
        reply_tokens: int,
        context: int | None = None,
        is_reply: bool = True,
    ) -> Usage:
        """Add one generation to this chat's totals and to the lifetime totals.
        Title generations pass is_reply=False (tokens count, reply count does not)
        and leave context=None (context used does not change)."""
        reply_inc = 1 if is_reply else 0
        with self._tx():
            current = self.get_usage(conversation_id)
            new = Usage(
                prompt_tokens=current.prompt_tokens + prompt_tokens,
                reply_tokens=current.reply_tokens + reply_tokens,
                replies=current.replies + reply_inc,
                last_context=current.last_context if context is None else context,
            )
            self.save_usage(conversation_id, new)
            self._conn.execute(
                "UPDATE lifetime_usage SET prompt_tokens = prompt_tokens + ?, "
                "reply_tokens = reply_tokens + ?, replies = replies + ? WHERE id = 1",
                (prompt_tokens, reply_tokens, reply_inc))
        return new

    def get_lifetime_usage(self) -> Usage:
        row = self._conn.execute(
            "SELECT prompt_tokens, reply_tokens, replies FROM lifetime_usage WHERE id = 1").fetchone()
        return Usage(row["prompt_tokens"], row["reply_tokens"], row["replies"], 0)