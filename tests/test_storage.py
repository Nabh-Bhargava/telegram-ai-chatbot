"""Tests for localchat/storage.py: conversations, isolation, deletes, migration."""

import sqlite3
import time

import pytest

from localchat.storage import (
    PLACEHOLDER_NAME,
    SCHEMA_VERSION,
    Storage,
    Usage,
    fallback_title,
)

MODEL = "llama3.2:3b"

LEGACY_SCHEMA = """
CREATE TABLE messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at REAL NOT NULL,
    summarized INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX idx_messages_chat ON messages(chat_id, id);
CREATE TABLE summaries (chat_id INTEGER PRIMARY KEY, text TEXT NOT NULL);
CREATE TABLE usage (
    chat_id INTEGER PRIMARY KEY,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    reply_tokens INTEGER NOT NULL DEFAULT 0,
    replies INTEGER NOT NULL DEFAULT 0,
    last_context INTEGER NOT NULL DEFAULT 0
);
"""


def make_legacy_db(path, chats):
    """Build a Step 7 style database.
    chats = {chat_id: {"messages": [(role, content, summarized)],
                       "summary": str or None,
                       "usage": (prompt, reply, replies, last_context) or None}}"""
    conn = sqlite3.connect(path)
    conn.executescript(LEGACY_SCHEMA)
    base = 1_700_000_000.0
    for chat_id, data in chats.items():
        for i, (role, content, summarized) in enumerate(data["messages"]):
            conn.execute(
                "INSERT INTO messages (chat_id, role, content, created_at, summarized) "
                "VALUES (?, ?, ?, ?, ?)",
                (chat_id, role, content, base + i, summarized))
        if data.get("summary"):
            conn.execute("INSERT INTO summaries (chat_id, text) VALUES (?, ?)",
                         (chat_id, data["summary"]))
        if data.get("usage"):
            conn.execute("INSERT INTO usage VALUES (?, ?, ?, ?, ?)", (chat_id, *data["usage"]))
    conn.commit()
    conn.close()


def raw(path, sql, args=()):
    """Read straight from the file, bypassing Storage."""
    conn = sqlite3.connect(path)
    try:
        return conn.execute(sql, args).fetchall()
    finally:
        conn.close()


@pytest.fixture
def store(tmp_path):
    s = Storage(tmp_path / "chat.db", default_model=MODEL)
    yield s
    s.close()


# ----- creating, switching, renaming -----

def test_fresh_database_starts_with_one_active_new_chat(store):
    conv = store.active_conversation()
    assert conv.name == PLACEHOLDER_NAME
    assert conv.name_locked is False
    assert conv.model == MODEL
    assert len(store.list_conversations()) == 1


def test_create_switch_and_missing_chat(store):
    first = store.active_conversation()
    second = store.create_conversation()
    assert store.active_conversation().id == second.id  # new chat becomes active
    store.set_active(first.id)
    assert store.active_conversation().id == first.id
    with pytest.raises(LookupError):
        store.set_active(9999)


def test_named_conversation_is_locked(store):
    conv = store.create_conversation(name="Work notes")
    assert conv.name == "Work notes"
    assert conv.name_locked is True


def test_rename_locks_the_name(store):
    conv = store.active_conversation()
    store.rename_conversation(conv.id, "Ideas")
    renamed = store.get_conversation(conv.id)
    assert renamed.name == "Ideas"
    assert renamed.name_locked is True


def test_auto_name_never_overwrites_a_locked_name(store):
    locked = store.create_conversation(name="Mine")
    assert store.set_auto_name(locked.id, "Generated title") is False
    assert store.get_conversation(locked.id).name == "Mine"

    auto = store.create_conversation()
    assert store.set_auto_name(auto.id, "Colour preference") is True
    updated = store.get_conversation(auto.id)
    assert updated.name == "Colour preference"
    assert updated.name_locked is False


def test_most_recently_used_chat_is_listed_first(store):
    a = store.active_conversation()
    b = store.create_conversation()
    time.sleep(0.01)
    store.add_message(a.id, "user", "hello")
    assert store.list_conversations()[0].id == a.id
    assert store.list_conversations()[1].id == b.id


# ----- title fallback -----

def test_fallback_title_takes_first_30_characters():
    assert fallback_title("  Hello   there\nfriend  ") == "Hello there friend"
    result = fallback_title("word " * 20)
    assert len(result) <= 30
    assert result.startswith("word word")
    assert not result.endswith(" ")
    assert fallback_title("   ") == ""


# ----- isolation -----

def test_conversations_are_isolated(store):
    a = store.active_conversation()
    b = store.create_conversation()
    store.add_message(a.id, "user", "A: my dog is Rex")
    store.add_message(b.id, "user", "B: I like jazz")
    store.set_summary(a.id, "summary A")
    store.record_usage(a.id, 10, 20, context=30)

    assert [m["content"] for m in store.get_active_messages(a.id)] == ["A: my dog is Rex"]
    assert [m["content"] for m in store.get_active_messages(b.id)] == ["B: I like jazz"]
    assert store.get_summary(b.id) is None
    assert store.get_usage(b.id) == Usage()
    assert store.get_usage(a.id).last_context == 30


def test_usage_bookkeeping_for_replies_and_titles(store):
    conv = store.active_conversation()
    store.record_usage(conv.id, 31, 406, context=104)            # a normal reply
    store.record_usage(conv.id, 12, 8, is_reply=False)            # a title generation

    chat = store.get_usage(conv.id)
    assert (chat.prompt_tokens, chat.reply_tokens, chat.replies, chat.last_context) == (43, 414, 1, 104)
    life = store.get_lifetime_usage()
    assert (life.prompt_tokens, life.reply_tokens, life.replies) == (43, 414, 1)


# ----- /reset vs /forget vs /forget all -----

def test_reset_empties_the_chat_but_keeps_name_and_totals(store):
    conv = store.create_conversation(name="Recipes")
    store.add_message(conv.id, "user", "pasta?")
    store.add_message(conv.id, "assistant", "yes")
    store.set_summary(conv.id, "talked about food")
    store.record_usage(conv.id, 31, 406, context=500)
    lifetime_before = store.get_lifetime_usage()

    store.reset_conversation(conv.id)

    assert store.message_count(conv.id) == 0
    assert store.get_summary(conv.id) is None
    assert store.get_usage(conv.id).last_context == 0
    assert store.get_usage(conv.id).reply_tokens == 406      # per-chat totals kept
    assert store.get_lifetime_usage() == lifetime_before     # lifetime kept
    still_there = store.get_conversation(conv.id)
    assert still_there.name == "Recipes"
    assert still_there.name_locked is True


def test_forget_one_chat_removes_only_its_data(store):
    keep = store.active_conversation()
    doomed = store.create_conversation(name="Doomed")
    store.add_message(keep.id, "user", "keep me")
    store.add_message(doomed.id, "user", "delete me")
    store.set_summary(doomed.id, "old summary")
    store.record_usage(doomed.id, 5, 5, context=10)

    active = store.delete_conversation(doomed.id)

    assert store.get_conversation(doomed.id) is None
    assert raw(store.path, "SELECT COUNT(*) FROM messages WHERE conversation_id = ?", (doomed.id,))[0][0] == 0
    assert raw(store.path, "SELECT COUNT(*) FROM summaries WHERE conversation_id = ?", (doomed.id,))[0][0] == 0
    assert raw(store.path, "SELECT COUNT(*) FROM usage WHERE conversation_id = ?", (doomed.id,))[0][0] == 0
    assert [m["content"] for m in store.get_active_messages(keep.id)] == ["keep me"]
    assert active.id == keep.id  # active moved to the most recently used chat


def test_deleting_the_only_chat_creates_an_empty_new_chat(store):
    only = store.active_conversation()
    store.add_message(only.id, "user", "hi")
    fresh = store.delete_conversation(only.id)
    assert fresh.id != only.id
    assert fresh.name == PLACEHOLDER_NAME
    assert store.message_count(fresh.id) == 0
    assert len(store.list_conversations()) == 1


def test_forget_all_wipes_everything(store):
    a = store.active_conversation()
    b = store.create_conversation(name="Second")
    store.add_message(a.id, "user", "x")
    store.add_message(b.id, "user", "y")
    store.set_summary(a.id, "s")
    store.record_usage(a.id, 10, 10, context=20)

    fresh = store.forget_all()

    assert [c.id for c in store.list_conversations()] == [fresh.id]
    assert fresh.name == PLACEHOLDER_NAME
    assert store.message_count(fresh.id) == 0
    assert raw(store.path, "SELECT COUNT(*) FROM messages")[0][0] == 0
    assert raw(store.path, "SELECT COUNT(*) FROM summaries")[0][0] == 0
    assert store.get_lifetime_usage() == Usage()


# ----- migration from the Step 7 database -----

def test_migration_keeps_every_message_summary_and_total(tmp_path):
    path = tmp_path / "chat.db"
    make_legacy_db(path, {
        111: {
            "messages": [
                ("user", "My favourite colour is blue", 0),
                ("assistant", "Noted!", 0),
                ("user", "an old message", 1),
            ],
            "summary": "User likes blue.",
            "usage": (31, 406, 1, 104),
        }
    })

    store = Storage(path, default_model=MODEL)
    conv = store.active_conversation()

    assert conv.name == "My favourite colour is blue"
    assert conv.name_locked is False
    assert [m["content"] for m in store.get_active_messages(conv.id)] == [
        "My favourite colour is blue", "Noted!"]
    assert store.get_summary(conv.id) == "User likes blue."
    chat = store.get_usage(conv.id)
    assert (chat.prompt_tokens, chat.reply_tokens, chat.replies, chat.last_context) == (31, 406, 1, 104)
    life = store.get_lifetime_usage()
    assert (life.prompt_tokens, life.reply_tokens, life.replies) == (31, 406, 1)
    store.close()

    rows = raw(path, "SELECT content, summarized FROM messages WHERE conversation_id = ? ORDER BY id",
               (conv.id,))
    assert rows == [("My favourite colour is blue", 0), ("Noted!", 0), ("an old message", 1)]
    assert raw(path, "PRAGMA user_version")[0][0] == SCHEMA_VERSION


def test_migration_writes_a_backup_and_falls_back_to_chat_1(tmp_path):
    path = tmp_path / "chat.db"
    make_legacy_db(path, {111: {"messages": [("assistant", "hi there", 0)],
                                "summary": None, "usage": None}})
    store = Storage(path, default_model=MODEL)
    assert store.active_conversation().name == "Chat 1"  # no user message to title from
    store.close()

    backup = tmp_path / "chat.db.bak"
    assert backup.exists()
    assert raw(backup, "SELECT COUNT(*) FROM messages")[0][0] == 1
    assert "chat_id" in [row[1] for row in raw(backup, "PRAGMA table_info(messages)")]


def test_migration_of_an_empty_old_database(tmp_path):
    path = tmp_path / "chat.db"
    make_legacy_db(path, {})
    store = Storage(path, default_model=MODEL)
    conv = store.active_conversation()
    assert conv.name == PLACEHOLDER_NAME
    assert store.message_count(conv.id) == 0
    store.close()


def test_migration_splits_old_chat_ids_and_runs_only_once(tmp_path):
    path = tmp_path / "chat.db"
    make_legacy_db(path, {
        111: {"messages": [("user", "alpha question", 0)], "summary": None, "usage": None},
        222: {"messages": [("assistant", "greeting", 0), ("user", "beta question", 0)],
              "summary": None, "usage": None},
    })

    store = Storage(path, default_model=MODEL)
    assert sorted(c.name for c in store.list_conversations()) == ["alpha question", "beta question"]
    assert store.active_conversation().name == "beta question"  # most recently used
    store.close()

    again = Storage(path, default_model=MODEL)  # reopening must not migrate twice
    assert len(again.list_conversations()) == 2
    again.close()