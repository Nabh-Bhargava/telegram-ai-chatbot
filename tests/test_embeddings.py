"""Step 14: embeddings through Ollama, with the network faked."""

import httpx
import pytest

from localchat import embeddings
from localchat.embeddings import EmbedError, cosine, embed


def fake_post(status, data=None):
    def post(url, json=None, timeout=None):
        return httpx.Response(status, json=data, request=httpx.Request("POST", url))

    return post


def test_embed_returns_one_vector_per_text(monkeypatch):
    seen = {}

    def post(url, json=None, timeout=None):
        seen["url"] = url
        seen["json"] = json
        data = {"embeddings": [[0.1, 0.2], [0.3, 0.4]]}
        return httpx.Response(200, json=data, request=httpx.Request("POST", url))

    monkeypatch.setattr(embeddings.httpx, "post", post)
    vectors = embed(["hello", "world"])

    assert vectors == [[0.1, 0.2], [0.3, 0.4]]
    assert seen["json"] == {"model": embeddings.EMBED_MODEL, "input": ["hello", "world"]}
    assert seen["url"].endswith("/api/embed")


def test_no_texts_means_no_request(monkeypatch):
    def should_not_be_called(*args, **kwargs):
        raise AssertionError("embed() should not call Ollama for an empty list")

    monkeypatch.setattr(embeddings.httpx, "post", should_not_be_called)
    assert embed([]) == []


def test_unreachable_ollama_is_friendly(monkeypatch):
    def no_connection(*args, **kwargs):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(embeddings.httpx, "post", no_connection)
    with pytest.raises(EmbedError, match="can't reach Ollama"):
        embed(["hello"])


def test_missing_model_says_how_to_fix_it(monkeypatch):
    monkeypatch.setattr(embeddings.httpx, "post", fake_post(404))
    with pytest.raises(EmbedError, match="ollama pull nomic-embed-text"):
        embed(["hello"])


def test_unexpected_answer_is_caught(monkeypatch):
    monkeypatch.setattr(embeddings.httpx, "post", fake_post(200, {"embeddings": [[0.1]]}))
    with pytest.raises(EmbedError, match="unexpected"):
        embed(["one", "two"])


def test_identical_vectors_score_one():
    assert cosine([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)


def test_opposite_vectors_score_minus_one():
    assert cosine([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)


def test_perpendicular_vectors_score_zero():
    assert cosine([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_zero_vector_scores_zero_instead_of_crashing():
    assert cosine([0.0, 0.0], [1.0, 2.0]) == 0.0