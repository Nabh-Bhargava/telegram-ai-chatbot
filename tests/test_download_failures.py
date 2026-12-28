"""Step 12: failures while looking up, checking and downloading models.

Nothing here touches the real internet, Ollama or your disk.
"""

import asyncio
from types import SimpleNamespace

import httpx
import ollama
import pytest

from localchat import engine as engine_module
from localchat import hub, pulling
from localchat.channels.base import Channel, Message
from localchat.context import GB
from localchat.engine import ChatEngine
from localchat.owner import Owner, OwnerInfo
from localchat.pulling import PullError
from localchat.storage import Storage

OWNER = 1
CHAT = 100
FILES = [{"path": "m-Q4_K_M.gguf", "size": 2 * GB}]


def fake_http(status_code):
    """Pretend httpx.get returned this HTTP status."""

    def get(*args, **kwargs):
        request = httpx.Request("GET", "https://huggingface.co/api/models")
        return httpx.Response(status_code, request=request)

    return get


# ---------- Hugging Face unreachable or failing ----------


def test_hf_unreachable_during_plan(monkeypatch):
    def no_network(*args, **kwargs):
        raise httpx.ConnectError("no internet")

    monkeypatch.setattr(hub.httpx, "get", no_network)
    with pytest.raises(PullError, match="can't reach Hugging Face"):
        pulling.plan_download("owner/Model-GGUF", 8 * GB)


def test_hf_timeout_during_plan(monkeypatch):
    def too_slow(*args, **kwargs):
        raise httpx.ReadTimeout("took too long")

    monkeypatch.setattr(hub.httpx, "get", too_slow)
    with pytest.raises(PullError, match="can't reach Hugging Face"):
        pulling.plan_download("owner/Model-GGUF", 8 * GB)


def test_hf_model_not_found_is_friendly(monkeypatch):
    monkeypatch.setattr(hub.httpx, "get", fake_http(404))
    with pytest.raises(PullError, match="couldn't find that model"):
        pulling.plan_download("owner/Missing-GGUF", 8 * GB)


def test_hf_server_error_is_friendly(monkeypatch):
    monkeypatch.setattr(hub.httpx, "get", fake_http(500))
    with pytest.raises(PullError, match="500"):
        pulling.plan_download("owner/Model-GGUF", 8 * GB)


def test_repo_without_gguf_is_refused(monkeypatch):
    def no_gguf(*args, **kwargs):
        return httpx.Response(
            200,
            json=[{"type": "file", "path": "README.md", "size": 10}],
            request=httpx.Request("GET", "https://huggingface.co"),
        )

    monkeypatch.setattr(hub.httpx, "get", no_gguf)
    with pytest.raises(PullError, match="no GGUF files"):
        pulling.plan_download("owner/Text-Only", 8 * GB)


# ---------- Ollama failures ----------


def test_model_not_found_in_ollama(monkeypatch):
    def missing(name, stream=False):
        raise ollama.ResponseError("pull model manifest: file does not exist", 404)

    monkeypatch.setattr(pulling.ollama, "pull", missing)
    with pytest.raises(PullError, match="couldn't find that model"):
        pulling.pull_model("hf.co/owner/Nope-GGUF:Q4_K_M")


def test_other_ollama_error_is_friendly(monkeypatch):
    def broken(name, stream=False):
        raise ollama.ResponseError("disk I/O error", 500)

    monkeypatch.setattr(pulling.ollama, "pull", broken)
    with pytest.raises(PullError, match="could not download"):
        pulling.pull_model("hf.co/owner/Model-GGUF:Q4_K_M")


def test_interrupted_after_progress_says_so(monkeypatch):
    def cut_off(name, stream=False):
        yield {"digest": "sha256:a", "total": 100, "completed": 40}
        raise httpx.ReadError("connection lost")

    monkeypatch.setattr(pulling.ollama, "pull", cut_off)
    seen = []
    with pytest.raises(PullError, match="interrupted"):
        pulling.pull_model("hf.co/owner/Model-GGUF:Q4_K_M", on_progress=seen.append)
    assert seen == [40]  # progress shown before the cut is kept


def test_connection_lost_before_any_progress_blames_ollama(monkeypatch):
    def refused(name, stream=False):
        raise ConnectionError("refused")

    monkeypatch.setattr(pulling.ollama, "pull", refused)
    with pytest.raises(PullError, match="can't reach Ollama"):
        pulling.pull_model("hf.co/owner/Model-GGUF:Q4_K_M")


# ---------- Disk space ----------


def test_check_disk_refuses_when_space_is_short():
    with pytest.raises(PullError, match="free on disk"):
        pulling.check_disk(2 * GB, 2 * GB)


def test_check_disk_counts_the_safety_margin():
    # a 2 GB model needs about 2 x 1.2 + 1 = 3.4 GB free
    with pytest.raises(PullError):
        pulling.check_disk(2 * GB, int(3.3 * GB))
    pulling.check_disk(2 * GB, int(3.5 * GB))  # enough, no exception


def test_check_disk_allows_when_space_is_plenty():
    pulling.check_disk(2 * GB, 50 * GB)


def test_plan_download_refuses_when_disk_is_full(monkeypatch):
    monkeypatch.setattr(hub, "list_gguf_files", lambda repo: FILES)
    with pytest.raises(PullError, match="free on disk"):
        pulling.plan_download("owner/Model-GGUF", 8 * GB, free_disk=1 * GB)


# ---------- Chat commands, end to end with fakes ----------


class FakeChannel(Channel):
    def __init__(self):
        self.sent = []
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
        pass

    async def typing(self, chat_id):
        pass


def make_engine(tmp_path):
    channel = FakeChannel()
    config = SimpleNamespace(num_ctx_override=None)
    store = Storage(tmp_path / "chat.db", "llama3.2:3b")
    owner = Owner(tmp_path / "owner.json")
    owner.save(OwnerInfo(user_id=OWNER, label="Test owner"))
    return ChatEngine(channel, object(), config, store, owner=owner), channel


def pull_command(args="owner/Model-GGUF"):
    return Message(
        user_id=OWNER,
        chat_id=CHAT,
        text=f"/pull {args}".strip(),
        is_command=True,
        command="pull",
        args=args,
        button=None,
    )


def use_8gb_machine(monkeypatch):
    monkeypatch.setattr(hub, "list_gguf_files", lambda repo: FILES)
    monkeypatch.setattr(engine_module, "get_total_ram", lambda: 8 * GB)


def test_hf_unreachable_in_chat_is_friendly(tmp_path, monkeypatch):
    def broken(repo):
        raise hub.HubError("I can't reach Hugging Face. Check your internet connection.")

    monkeypatch.setattr(hub, "list_gguf_files", broken)
    engine, channel = make_engine(tmp_path)
    asyncio.run(engine.handle(pull_command()))
    assert "can't reach Hugging Face" in channel.sent[-1]
    assert engine._pulling is False


def test_disk_full_stops_pull_before_download(tmp_path, monkeypatch):
    use_8gb_machine(monkeypatch)
    monkeypatch.setattr(pulling, "free_disk_bytes", lambda: 1 * GB)
    downloads = []
    monkeypatch.setattr(
        pulling, "pull_model", lambda name, on_progress=None: downloads.append(name)
    )
    engine, channel = make_engine(tmp_path)
    asyncio.run(engine.handle(pull_command()))
    assert "free on disk" in channel.sent[-1]
    assert downloads == []
    assert engine._pulling is False


def test_interrupted_download_can_be_retried(tmp_path, monkeypatch):
    use_8gb_machine(monkeypatch)
    attempts = []

    def flaky_pull(name, on_progress=None):
        attempts.append(name)
        if len(attempts) == 1:
            on_progress(30)
            raise PullError(pulling.INTERRUPTED)
        on_progress(100)

    monkeypatch.setattr(pulling, "pull_model", flaky_pull)
    engine, channel = make_engine(tmp_path)

    async def scenario():
        await engine.handle(pull_command())
        await engine._pull_task
        assert engine._pulling is False  # the lock is released after a failure
        await engine.handle(pull_command())
        await engine._pull_task

    asyncio.run(scenario())
    assert len(attempts) == 2
    assert any("interrupted" in text for text in channel.sent)
    assert any("Ready." in text for text in channel.sent)


def test_unexpected_crash_is_caught_and_lock_released(tmp_path, monkeypatch):
    use_8gb_machine(monkeypatch)

    def crash(name, on_progress=None):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(pulling, "pull_model", crash)
    engine, channel = make_engine(tmp_path)

    async def scenario():
        await engine.handle(pull_command())
        await engine._pull_task

    asyncio.run(scenario())
    assert any("The download failed" in text for text in channel.sent)
    assert not any("secret internal detail" in text for text in channel.sent)
    assert engine._pulling is False


def test_second_pull_is_refused_while_one_runs(tmp_path, monkeypatch):
    use_8gb_machine(monkeypatch)
    engine, channel = make_engine(tmp_path)
    engine._pulling = True  # pretend a download is already running
    asyncio.run(engine.handle(pull_command()))
    assert "already running" in channel.sent[-1]


def test_pull_without_a_name_shows_usage(tmp_path):
    engine, channel = make_engine(tmp_path)
    asyncio.run(engine.handle(pull_command(args="")))
    assert "Use /pull owner/model-name" in channel.sent[-1]


def test_pull_with_a_bad_name_is_friendly(tmp_path):
    engine, channel = make_engine(tmp_path)
    asyncio.run(engine.handle(pull_command(args="llama")))
    assert "Use the form owner/model-name" in channel.sent[-1]
    assert engine._pulling is False