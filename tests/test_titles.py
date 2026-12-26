import asyncio

import pytest

from localchat.channels.base import Message
from localchat.config import Config
from localchat.engine import ChatEngine
from localchat.llm import Chunk, LLMError
from localchat.storage import Storage
from localchat.titles import TitleNamer

FIRST = "My favourite colour is blue"


class FakeLLM:
    def __init__(self, error=None, hang=False, events=None):
        self.error, self.hang = error, hang
        self.events = [] if events is None else events
        self.calls = 0

    async def stream_chat(self, model, messages, num_ctx, max_tokens=None):
        self.calls += 1
        is_title = max_tokens is not None
        self.events.append("title generation" if is_title else "reply generation")
        if self.error:
            raise self.error
        if self.hang:
            await asyncio.sleep(30)
        yield Chunk(text="Colour Preference" if is_title else "Noted!")
        yield Chunk(done=True, prompt_tokens=12, reply_tokens=4)


class FakeChannel:
    def __init__(self, events):
        self.events = events

    async def typing(self, chat_id):
        pass

    async def send(self, chat_id, text, footer=""):
        self.events.append("sent")
        return 1

    async def edit(self, chat_id, message_id, text, footer=""):
        self.events.append("edited")


@pytest.fixture
def store(tmp_path):
    s = Storage(tmp_path / "chat.db", "llama3.2:3b")
    yield s
    s.close()


def name_after(store, llm, timeout=60, during=None):
    """Run the namer on a chat that has one message and return the chat's name."""
    conv = store.active_conversation()
    store.add_message(conv.id, "user", FIRST)
    namer = TitleNamer(llm, store, timeout)

    async def go():
        namer.start(conv.id, 4096)
        if during:
            await during(namer, conv)
        await namer.wait()

    asyncio.run(go())
    return store.get_conversation(conv.id).name


def test_title_is_set_and_tokens_are_counted(store):
    assert name_after(store, FakeLLM()) == "Colour Preference"
    conv = store.active_conversation()
    usage = store.get_usage(conv.id)
    assert (usage.prompt_tokens, usage.reply_tokens, usage.replies, usage.last_context) == (12, 4, 0, 0)


def test_locked_name_is_not_generated(store):
    conv = store.active_conversation()
    store.rename_conversation(conv.id, "Mine")
    llm = FakeLLM()
    assert name_after(store, llm) == "Mine"
    assert llm.calls == 0


def test_rename_during_generation_wins(store):
    async def rename(namer, conv):
        store.rename_conversation(conv.id, "Mine")

    assert name_after(store, FakeLLM(), during=rename) == "Mine"


def test_model_error_uses_fallback(store):
    assert name_after(store, FakeLLM(error=LLMError("off"))) == FIRST


def test_timeout_uses_fallback(store):
    assert name_after(store, FakeLLM(hang=True), timeout=0.05) == FIRST


def test_cancel_before_it_starts_uses_fallback(store):
    async def stop(namer, conv):
        await namer.stop()

    assert name_after(store, FakeLLM(hang=True), during=stop) == FIRST


def test_cancel_while_running_uses_fallback(store):
    async def stop(namer, conv):
        await asyncio.sleep(0.05)
        await namer.stop()

    assert name_after(store, FakeLLM(hang=True), during=stop) == FIRST


def test_title_starts_only_after_the_reply_is_sent(store, tmp_path):
    events = []
    config = Config(None, "llama3.2:3b", 4096, tmp_path, tmp_path / "chat.db", "INFO", 42)
    engine = ChatEngine(FakeChannel(events), FakeLLM(events=events), config, store)

    async def go():
        await engine.handle(Message(42, 1, "hi there"))
        events.append("handler returned")
        await engine.titles.wait()

    asyncio.run(go())
    assert events == [
        "reply generation", "sent", "edited", "handler returned", "title generation"]