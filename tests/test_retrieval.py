import sqlite3

from localchat import recall
from localchat.storage import Storage
from localchat.vector_index import index_pending

MODEL = "test-model"


def fake_embed(texts):
    # Texts containing "cat" point one way, everything else points the other way.
    return [[1.0, 0.0] if "cat" in text else [0.0, 1.0] for text in texts]


def mark_summarized(path, content):
    """Pretend the message was folded into the summary."""
    conn = sqlite3.connect(path)
    try:
        conn.execute("UPDATE messages SET summarized = 1 WHERE content = ?", (content,))
        conn.commit()
    finally:
        conn.close()


def test_only_summarized_messages_are_searched(tmp_path):
    store = Storage(tmp_path / "chat.db", MODEL)
    conv = store.active_conversation()
    store.add_message(conv.id, "user", "my cat is Biscuit")
    store.add_message(conv.id, "user", "cat facts for today")
    index_pending(store, conv.id, model=MODEL, embed_fn=fake_embed)
    mark_summarized(store.path, "my cat is Biscuit")

    found = recall.find_relevant(store, conv.id, [1.0, 0.0], MODEL)
    assert found == [("user", "my cat is Biscuit")]


def test_nothing_is_searched_before_a_summary(tmp_path):
    store = Storage(tmp_path / "chat.db", MODEL)
    conv = store.active_conversation()
    store.add_message(conv.id, "user", "my cat is Biscuit")
    index_pending(store, conv.id, model=MODEL, embed_fn=fake_embed)

    assert recall.summarized_messages(store.path, conv.id) == {}
    assert recall.find_relevant(store, conv.id, [1.0, 0.0], MODEL) == []


def test_other_chats_are_never_searched(tmp_path):
    store = Storage(tmp_path / "chat.db", MODEL)
    mine = store.active_conversation()
    other = store.create_conversation(name="Other", model=MODEL, activate=False)
    store.add_message(mine.id, "user", "my cat is Biscuit")
    store.add_message(other.id, "user", "cat in another chat")
    index_pending(store, mine.id, model=MODEL, embed_fn=fake_embed)
    index_pending(store, other.id, model=MODEL, embed_fn=fake_embed)
    mark_summarized(store.path, "my cat is Biscuit")
    mark_summarized(store.path, "cat in another chat")

    found = recall.find_relevant(store, mine.id, [1.0, 0.0], MODEL)
    assert found == [("user", "my cat is Biscuit")]


def test_vectors_from_another_model_are_ignored(tmp_path):
    store = Storage(tmp_path / "chat.db", MODEL)
    conv = store.active_conversation()
    store.add_message(conv.id, "user", "my cat is Biscuit")
    index_pending(store, conv.id, model=MODEL, embed_fn=fake_embed)
    mark_summarized(store.path, "my cat is Biscuit")

    assert recall.find_relevant(store, conv.id, [1.0, 0.0], "some-other-model") == []


def test_weak_matches_are_dropped(tmp_path):
    store = Storage(tmp_path / "chat.db", MODEL)
    conv = store.active_conversation()
    store.add_message(conv.id, "user", "my cat is Biscuit")
    index_pending(store, conv.id, model=MODEL, embed_fn=fake_embed)
    mark_summarized(store.path, "my cat is Biscuit")

    # A question about something unrelated scores 0, which is below MIN_SCORE.
    assert recall.find_relevant(store, conv.id, [0.0, 1.0], MODEL) == []