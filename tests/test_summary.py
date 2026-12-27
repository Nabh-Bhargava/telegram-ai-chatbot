import asyncio

import pytest

from localchat import memory
from localchat.channels.base import Message
from localchat.config import Config
from localchat.engine import ChatEngine
from localchat.llm import Chunk, LLMError
from localchat.storage import Storage

OWNER = 42


class FakeChannel:
    def __init__(self):
        self.sent = []

    async def typing(self, chat_id):
        pass

    async def send(self, chat_id, text, footer=""):
        self.sent.append(text)
        return len(self.sent)

    async def edit(self, chat_id, message_id, text, footer=""):
        pass

    async def send_choices(self, chat_id, text, choices):
        self.sent.append(text)
        return len(self.sent)


class FakeLLM:
    def __init__(self, fail_summary=False):
        self.fail_summary = fail_summary
        self.summary_calls = 0
        self.reply_prompts = []

    async def list_models(self):
        return [{"name": "llama3.2:3b", "size": 2_000_000_000}]

    async def stream_chat(self, model, messages, num_ctx, max_tokens=None):
        if messages[0]["content"] == memory.SUMMARY_SYSTEM:
            self.summary_calls += 1
            if self.fail_summary:
                raise LLMError("off")
            yield Chunk(text="Summary text")
            yield Chunk(done=True, prompt_tokens=50, reply_tokens=20)
            return
        self.reply_prompts.append(messages)
        yield Chunk(text="Reply")
        yield Chunk(done=True, prompt_tokens=5, reply_tokens=2)


@pytest.fixture
def make_bot(tmp_path):
    stores = []

    def make(fail_summary=False):
        # num_ctx 1000 keeps the numbers small: folding starts at 750 tokens
        config = Config(None, "llama3.2:3b", 1000, tmp_path, tmp_path / "chat.db", "INFO", OWNER)
        store = Storage(config.db_path, config.default_model)
        stores.append(store)
        llm, channel = FakeLLM(fail_summary), FakeChannel()
        return ChatEngine(channel, llm, config, store), store, llm, channel

    yield make
    for store in stores:
        store.close()


def long_chat(store):
    # A named chat, so auto-naming doesn't run during the test.
    conv = store.create_conversation(name="Long")
    for i in range(10):
        role = "user" if i % 2 == 0 else "assistant"
        store.add_message(conv.id, role, f"{i} " + "x" * 296)
    return conv


def send(engine, text):
    asyncio.run(engine.handle(Message(OWNER, 1, text)))


def test_long_chat_is_folded_and_reply_sees_the_summary(make_bot):
    engine, store, llm, channel = make_bot()
    conv = long_chat(store)

    send(engine, "new question")

    assert llm.summary_calls == 1
    assert store.get_summary(conv.id) == "Summary text"
    assert len(store.get_active_rows(conv.id)) == 5  # 3 newest old + question + reply
    assert store.message_count(conv.id) == 12        # nothing was deleted
    prompt = llm.reply_prompts[-1]
    assert "Summary text" in prompt[1]["content"]
    assert prompt[-1]["content"] == "new question"


def test_short_chat_is_not_summarized(make_bot):
    engine, store, llm, channel = make_bot()
    conv = store.create_conversation(name="Short")
    store.add_message(conv.id, "user", "hi")
    store.add_message(conv.id, "assistant", "hello")

    send(engine, "how are you")

    assert llm.summary_calls == 0
    assert store.get_summary(conv.id) is None


def test_failed_summary_keeps_messages_and_still_replies(make_bot):
    engine, store, llm, channel = make_bot(fail_summary=True)
    conv = long_chat(store)

    send(engine, "new question")

    assert store.get_summary(conv.id) is None
    assert store.message_count(conv.id) == 12
    assert any("Reply" in text for text in channel.sent)
    assert any("couldn't update the summary" in text for text in channel.sent)