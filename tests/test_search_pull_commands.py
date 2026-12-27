"""Tests for the /search and /pull chat commands, with the network and downloads faked."""

import asyncio
from types import SimpleNamespace

from localchat import engine as engine_module
from localchat import hub, pulling
from localchat.channels.base import Channel, Message
from localchat.context import GB
from localchat.engine import ChatEngine
from localchat.storage import Storage

OWNER = 1
CHAT = 100


class FakeChannel(Channel):
    def __init__(self):
        self.sent = []
        self.edits = []
        self._next_id = 1

    async def run(self, handler):
        pass

    async def send(self, chat_id, text, footer=""):
        self.sent.append(text)
        self._next_id += 1
        return self._next_id

    async def send_choices(self, chat_id, text, choices):
        self.sent.append(text)
        return 0

    async def edit(self, chat_id, message_id, text, footer=""):
        self.edits.append(text)

    async def typing(self, chat_id):
        pass


def make_engine(tmp_path):
    channel = FakeChannel()
    config = SimpleNamespace(owner_id=OWNER, num_ctx_override=None)
    store = Storage(tmp_path / "chat.db", "llama3.2:3b")
    return ChatEngine(channel, object(), config, store), channel


def command(name, args=""):
    return Message(
        user_id=OWNER,
        chat_id=CHAT,
        text=f"/{name} {args}".strip(),
        is_command=True,
        command=name,
        args=args,
        button=None,
    )


def test_search_without_words_shows_usage(tmp_path):
    engine, channel = make_engine(tmp_path)
    asyncio.run(engine.handle(command("search")))
    assert "Use /search" in channel.sent[-1]


def test_search_shows_results(tmp_path, monkeypatch):
    monkeypatch.setattr(
        hub,
        "search_models",
        lambda query, limit=5: [{"id": "owner/Model-GGUF", "downloads": 42, "likes": 0}],
    )
    engine, channel = make_engine(tmp_path)
    asyncio.run(engine.handle(command("search", "model")))
    assert "owner/Model-GGUF" in channel.sent[-1]


def test_search_network_error_is_friendly(tmp_path, monkeypatch):
    def broken(query, limit=5):
        raise hub.HubError("I can't reach Hugging Face.")

    monkeypatch.setattr(hub, "search_models", broken)
    engine, channel = make_engine(tmp_path)
    asyncio.run(engine.handle(command("search", "model")))
    assert "can't reach Hugging Face" in channel.sent[-1]


def test_pull_refuses_model_too_big_and_never_downloads(tmp_path, monkeypatch):
    monkeypatch.setattr(
        hub, "list_gguf_files", lambda repo: [{"path": "m-Q4_K_M.gguf", "size": 9 * GB}]
    )
    monkeypatch.setattr(engine_module, "get_total_ram", lambda: 8 * GB)
    downloads = []
    monkeypatch.setattr(
        pulling, "pull_model", lambda name, on_progress=None: downloads.append(name)
    )
    engine, channel = make_engine(tmp_path)
    asyncio.run(engine.handle(command("pull", "owner/Big-GGUF")))
    assert "won't download" in channel.sent[-1]
    assert downloads == []


def test_pull_runs_in_background_and_reports_done(tmp_path, monkeypatch):
    monkeypatch.setattr(
        hub, "list_gguf_files", lambda repo: [{"path": "m-Q4_K_M.gguf", "size": 2 * GB}]
    )
    monkeypatch.setattr(engine_module, "get_total_ram", lambda: 8 * GB)

    def fake_pull(name, on_progress=None):
        on_progress(50)
        on_progress(100)

    monkeypatch.setattr(pulling, "pull_model", fake_pull)
    engine, channel = make_engine(tmp_path)

    async def scenario():
        await engine.handle(command("pull", "owner/Model-GGUF"))
        await engine._pull_task  # wait for the background download to finish

    asyncio.run(scenario())
    assert any("Ready." in text for text in channel.sent)
    assert engine._pulling is False