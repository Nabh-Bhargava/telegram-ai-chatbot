import sqlite3

import pytest

from localchat import topics
from localchat.storage import SCHEMA_VERSION, Storage

MODEL = "test-model"


def test_route_finds_the_linked_conversation():
    assert topics.route({(100, 7): 3}, 100, 7) == 3


def test_route_without_a_thread_is_none():
    assert topics.route({(100, 7): 3}, 100, None) is None


def test_route_unknown_thread_is_none_not_the_active_chat():
    assert topics.route({(100, 7): 3}, 100, 8) is None


def test_route_also_checks_the_chat_id():
    assert topics.route({(100, 7): 3}, 999, 7) is None


def test_link_and_find(tmp_path):
    store = Storage(tmp_path / "chat.db", MODEL)
    conv = store.active_conversation()
    store.link_topic(conv.id, 100, 7)
    assert store.find_topic_conversation(100, 7) == conv.id
    link = store.get_topic(conv.id)
    assert (link.chat_id, link.message_thread_id, link.stale, link.fail_count) == (100, 7, False, 0)


def test_a_topic_belongs_to_one_chat_only(tmp_path):
    store = Storage(tmp_path / "chat.db", MODEL)
    first = store.active_conversation()
    second = store.create_conversation(name="Second", model=MODEL, activate=False)
    store.link_topic(first.id, 100, 7)
    with pytest.raises(sqlite3.IntegrityError):
        store.link_topic(second.id, 100, 7)


def test_a_conversation_has_at_most_one_topic(tmp_path):
    store = Storage(tmp_path / "chat.db", MODEL)
    conv = store.active_conversation()
    store.link_topic(conv.id, 100, 7)
    with pytest.raises(sqlite3.IntegrityError):
        store.link_topic(conv.id, 100, 8)


def test_deleting_a_conversation_removes_its_topic_link(tmp_path):
    store = Storage(tmp_path / "chat.db", MODEL)
    conv = store.active_conversation()
    store.link_topic(conv.id, 100, 7)
    store.delete_conversation(conv.id)
    assert store.find_topic_conversation(100, 7) is None


def test_forget_all_removes_topic_links(tmp_path):
    store = Storage(tmp_path / "chat.db", MODEL)
    conv = store.active_conversation()
    store.link_topic(conv.id, 100, 7)
    store.forget_all()
    assert store.list_topics() == []


def test_topic_state_can_be_updated(tmp_path):
    store = Storage(tmp_path / "chat.db", MODEL)
    conv = store.active_conversation()
    store.link_topic(conv.id, 100, 7)
    store.set_topic_state(conv.id, stale=True, fail_count=2)
    link = store.get_topic(conv.id)
    assert link.stale is True
    assert link.fail_count == 2


def test_upgrade_from_version_3_keeps_data_and_backs_up(tmp_path):
    path = tmp_path / "chat.db"
    store = Storage(path, MODEL)
    conv = store.active_conversation()
    store.add_message(conv.id, "user", "hello")
    store.close()

    # Turn the database back into a version 3 one (no topic table yet).
    conn = sqlite3.connect(path)
    conn.execute("DROP TABLE conversation_topics")
    conn.execute("PRAGMA user_version = 3")
    conn.commit()
    conn.close()

    store = Storage(path, MODEL)
    assert store.message_count(conv.id) == 1  # the message survived
    store.link_topic(conv.id, 100, 7)  # the new table exists now
    assert (tmp_path / "chat.db.bak").exists()  # copy made before the upgrade

    conn = sqlite3.connect(path)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    conn.close()