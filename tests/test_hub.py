"""Tests for the Hugging Face search, using fake HTTP responses."""

import httpx
import pytest

from localchat import hub


class FakeResponse:
    def __init__(self, data, status_code=200):
        self._data = data
        self.status_code = status_code
        self.request = httpx.Request("GET", hub.HF_API)

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                "error", request=self.request, response=httpx.Response(self.status_code)
            )


def test_search_parses_results(monkeypatch):
    fake = [
        {"id": "bartowski/Llama-3.2-3B-Instruct-GGUF", "downloads": 500, "likes": 9},
        {"id": "someone/tiny-gguf"},
    ]
    monkeypatch.setattr(hub.httpx, "get", lambda *a, **k: FakeResponse(fake))

    results = hub.search_models("llama")

    assert results[0] == {
        "id": "bartowski/Llama-3.2-3B-Instruct-GGUF",
        "downloads": 500,
        "likes": 9,
    }
    assert results[1] == {"id": "someone/tiny-gguf", "downloads": 0, "likes": 0}


def test_search_sends_gguf_filter(monkeypatch):
    seen = {}

    def fake_get(url, params=None, timeout=None):
        seen["params"] = params
        return FakeResponse([])

    monkeypatch.setattr(hub.httpx, "get", fake_get)
    hub.search_models("qwen", limit=3)

    assert seen["params"]["search"] == "qwen"
    assert seen["params"]["filter"] == "gguf"
    assert seen["params"]["limit"] == 3


def test_network_error_becomes_friendly_message(monkeypatch):
    def broken(*args, **kwargs):
        raise httpx.ConnectError("no internet")

    monkeypatch.setattr(hub.httpx, "get", broken)

    with pytest.raises(hub.HubError, match="can't reach Hugging Face"):
        hub.search_models("llama")


def test_server_error_becomes_friendly_message(monkeypatch):
    monkeypatch.setattr(hub.httpx, "get", lambda *a, **k: FakeResponse([], status_code=503))

    with pytest.raises(hub.HubError, match="503"):
        hub.search_models("llama")


def test_format_results_lists_models():
    text = hub.format_results([{"id": "a/b-GGUF", "downloads": 1234, "likes": 0}])
    assert "1. a/b-GGUF (1,234 downloads)" in text


def test_format_results_handles_empty_list():
    assert "No GGUF models found" in hub.format_results([])