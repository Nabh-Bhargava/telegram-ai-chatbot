"""Step 15: storing vectors, deleting them with their chats, and upgrading from version 2."""

import pytest

from localchat.storage import Storage


def make_store(tmp_path):
    return Storage(tmp_path / "chat.db", "llama3.2:3b")


def add_message(store, conversation_id, text):
    """Add a message and return its id."""
    store.add_message(conversation_id, "user", text)
    return store.get_active_rows(conversation_id)[-1]["id"]


def count_vectors(store):
    return store._conn.execute("SELECT COUNT(*) FROM message_embeddings").fetchone()[0]


def test_vector_round_trip_keeps_values(tmp_path):
    store = make_store(tmp_path)
    conv = store.active_conversation()
    message_id = add_message(store, conv.id, "hello")
    store.save_embedding(message_id, "model-a", [0.25, -1.5, 3.0])

    loaded = store.load_embeddings(conv.id, "model-a")
    assert [mid for mid, _ in loaded] == [message_id]
    assert loaded[0][1] == pytest.approx([0.25, -1.5, 3.0])


def test_vectors_from_another_model_are_not_returned(tmp_path):
    store = make_store(tmp_path)
    conv = store.active_conversation()
    message_id = add_message(store, conv.id, "hello")
    store.save_embedding(message_id, "model-a", [1.0, 2.0])

    assert store.load_embeddings(conv.id, "model-b") == []
    assert len(store.load_embeddings(conv.id, "model-a")) == 1


def test_deleting_a_conversation_deletes_its_vectors(tmp_path):
    store = make_store(tmp_path)
    doomed = store.active_conversation()
    keeper = store.create_conversation(name="Keep")
    store.save_embedding(add_message(store, doomed.id, "bye"), "m", [1.0])
    store.save_embedding(add_message(store, keeper.id, "stay"), "m", [1.0])

    store.delete_conversation(doomed.id)

    assert count_vectors(store) == 1
    assert len(store.load_embeddings(keeper.id, "m")) == 1


def test_reset_deletes_vectors_but_keeps_the_chat(tmp_path):
    store = make_store(tmp_path)
    conv = store.active_conversation()
    store.save_embedding(add_message(store, conv.id, "hello"), "m", [1.0])

    store.reset_conversation(conv.id)

    assert count_vectors(store) == 0
    assert store.get_conversation(conv.id) is not None


def test_forget_all_deletes_every_vector(tmp_path):
    store = make_store(tmp_path)
    conv = store.active_conversation()
    store.save_embedding(add_message(store, conv.id, "hello"), "m", [1.0])
    store.create_conversation(name="Second")

    store.forget_all()

    assert count_vectors(store) == 0


def test_version_2_database_is_upgraded_and_keeps_messages(tmp_path):
    path = tmp_path / "chat.db"
    store = Storage(path, "llama3.2:3b")
    conv = store.active_conversation()
    store.add_message(conv.id, "user", "remember this")

    # Make the file look like a version 2 database, from before Step 15.
    store._conn.execute("DROP TABLE message_embeddings")
    store._conn.execute("PRAGMA user_version = 2")
    store.close()

    upgraded = Storage(path, "llama3.2:3b")
    version = upgraded._conn.execute("PRAGMA user_version").fetchone()[0]
    assert version == 3
    assert upgraded.get_active_messages(conv.id)[0]["content"] == "remember this"

    message_id = upgraded.get_active_rows(conv.id)[0]["id"]
    upgraded.save_embedding(message_id, "m", [0.5])  # the new table works
    assert len(upgraded.load_embeddings(conv.id, "m")) == 1
    upgraded.close()