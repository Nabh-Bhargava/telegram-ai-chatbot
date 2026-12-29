import sqlite3

import pytest

from localchat.storage import Storage


def make_store(tmp_path):
    return Storage(tmp_path / "chat.db", "llama3.2:3b")


def test_relink_points_chat_at_new_topic(tmp_path):
    store = make_store(tmp_path)
    conv = store.create_conversation(name="Films", model="llama3.2:3b", activate=False)
    store.link_topic(conv.id, 555, 42)
    store.set_topic_state(conv.id, stale=True, fail_count=3)

    store.relink_topic(conv.id, 99)

    link = store.get_topic(conv.id)
    assert link.message_thread_id == 99
    assert link.stale is False
    assert link.fail_count == 0
    assert store.find_topic_conversation(555, 99) == conv.id
    assert store.find_topic_conversation(555, 42) is None


def test_relink_refuses_a_topic_used_by_another_chat(tmp_path):
    store = make_store(tmp_path)
    first = store.create_conversation(name="Films", model="llama3.2:3b", activate=False)
    second = store.create_conversation(name="Music", model="llama3.2:3b", activate=False)
    store.link_topic(first.id, 555, 42)
    store.link_topic(second.id, 555, 99)

    with pytest.raises(sqlite3.IntegrityError):
        store.relink_topic(first.id, 99)

    assert store.find_topic_conversation(555, 42) == first.id