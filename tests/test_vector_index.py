"""giving every message a vector, using a fake embedder."""

import pytest

from localchat import vector_index
from localchat.embeddings import EMBED_MODEL, EmbedError
from localchat.storage import Storage
from localchat.vector_index import index_pending


def make_store(tmp_path):
    return Storage(tmp_path / "chat.db", "llama3.2:3b")


def fake_embed(texts):
    return [[float(len(text)), 1.0] for text in texts]


def fill(store, conv_id, texts):
    for text in texts:
        store.add_message(conv_id, "user", text)


def test_every_message_gets_a_vector(tmp_path):
    store = make_store(tmp_path)
    conv = store.active_conversation()
    fill(store, conv.id, ["one", "two", "three"])

    saved = index_pending(store, conv.id, embed_fn=fake_embed)

    assert saved == 3
    assert len(store.load_embeddings(conv.id, EMBED_MODEL)) == 3


def test_second_run_embeds_nothing(tmp_path):
    store = make_store(tmp_path)
    conv = store.active_conversation()
    fill(store, conv.id, ["one", "two"])
    index_pending(store, conv.id, embed_fn=fake_embed)

    calls = []
    assert index_pending(store, conv.id, embed_fn=lambda t: calls.append(t) or fake_embed(t)) == 0
    assert calls == []


def test_only_new_messages_are_embedded(tmp_path):
    store = make_store(tmp_path)
    conv = store.active_conversation()
    fill(store, conv.id, ["one", "two"])
    index_pending(store, conv.id, embed_fn=fake_embed)

    fill(store, conv.id, ["three"])
    assert index_pending(store, conv.id, embed_fn=fake_embed) == 1


def test_blank_messages_are_skipped(tmp_path):
    store = make_store(tmp_path)
    conv = store.active_conversation()
    fill(store, conv.id, ["   ", "hello"])

    assert index_pending(store, conv.id, embed_fn=fake_embed) == 1


def test_failed_batch_keeps_earlier_batches(tmp_path, monkeypatch):
    monkeypatch.setattr(vector_index, "BATCH_SIZE", 2)
    store = make_store(tmp_path)
    conv = store.active_conversation()
    fill(store, conv.id, ["a", "b", "c", "d"])

    calls = {"n": 0}

    def flaky(texts):
        calls["n"] += 1
        if calls["n"] == 2:
            raise EmbedError("Ollama stopped")
        return fake_embed(texts)

    with pytest.raises(EmbedError):
        index_pending(store, conv.id, embed_fn=flaky)

    # the first batch of two was saved; the other two are still waiting
    assert len(store.messages_without_embedding(conv.id, EMBED_MODEL)) == 2


def test_long_messages_are_cut_before_embedding(tmp_path):
    store = make_store(tmp_path)
    conv = store.active_conversation()
    fill(store, conv.id, ["x" * 10_000])
    seen = []

    def record(texts):
        seen.extend(len(t) for t in texts)
        return fake_embed(texts)

    index_pending(store, conv.id, embed_fn=record)
    assert seen == [vector_index.MAX_CHARS]


def test_summarized_messages_are_still_indexed(tmp_path):
    store = make_store(tmp_path)
    conv = store.active_conversation()
    fill(store, conv.id, ["old one", "old two", "newer"])
    last_old = store.get_active_rows(conv.id)[1]["id"]
    store.fold_messages(conv.id, last_old, "summary text")

    assert index_pending(store, conv.id, embed_fn=fake_embed) == 3