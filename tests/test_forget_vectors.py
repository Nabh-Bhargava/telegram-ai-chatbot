import sqlite3

from localchat.storage import Storage
from localchat.vector_index import index_pending

MODEL = "test-model"


def fake_embed(texts):
    return [[1.0, 0.0] for _ in texts]


def vector_rows(path) -> int:
    """How many vectors are in the database right now, across all chats."""
    conn = sqlite3.connect(path)
    try:
        return conn.execute("SELECT COUNT(*) FROM message_embeddings").fetchone()[0]
    finally:
        conn.close()


def make_indexed_chat(store):
    conv = store.active_conversation()
    store.add_message(conv.id, "user", "hello there")
    store.add_message(conv.id, "assistant", "hi, how can I help")
    assert index_pending(store, conv.id, model=MODEL, embed_fn=fake_embed) == 2
    assert vector_rows(store.path) == 2
    return conv


def test_reset_deletes_vectors(tmp_path):
    store = Storage(tmp_path / "chat.db", MODEL)
    conv = make_indexed_chat(store)
    store.reset_conversation(conv.id)
    assert vector_rows(store.path) == 0


def test_forget_chat_deletes_vectors(tmp_path):
    store = Storage(tmp_path / "chat.db", MODEL)
    conv = make_indexed_chat(store)
    store.delete_conversation(conv.id)
    assert vector_rows(store.path) == 0


def test_forget_all_deletes_vectors(tmp_path):
    store = Storage(tmp_path / "chat.db", MODEL)
    make_indexed_chat(store)
    store.forget_all()
    assert vector_rows(store.path) == 0