import asyncio

import pytest

from localchat.channels.base import Message
from localchat.config import Config
from localchat.engine import ChatEngine
from localchat.llm import Chunk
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
    async def list_models(self):
        return [{"name": "llama3.2:3b", "size": 2_000_000_000}]

    async def stream_chat(self, model, messages, num_ctx, max_tokens=None):
        yield Chunk(text="Reply")
        yield Chunk(done=True, prompt_tokens=5, reply_tokens=2)


@pytest.fixture
def bot(tmp_path):
    config = Config(None, "llama3.2:3b", None, tmp_path, tmp_path / "chat.db", "INFO", OWNER)
    store = Storage(config.db_path, config.default_model)
    engine = ChatEngine(FakeChannel(), FakeLLM(), config, store)
    yield engine, store
    store.close()


def run(engine, text="", command="", args=""):
    msg = Message(OWNER, 1, text, is_command=bool(command), command=command, args=args)
    asyncio.run(engine.handle(msg))


def test_flat_mode_uses_the_active_chat(bot):
    engine, store = bot
    active = store.create_conversation(name="Active")  # becomes the active chat
    run(engine, text="hello")
    assert [m["content"] for m in store.get_active_messages(active.id)] == ["hello", "Reply"]


def test_reply_goes_to_the_chat_chosen_for_the_message(bot):
    engine, store = bot
    active = store.create_conversation(name="Active")
    target = store.create_conversation(name="Target")
    store.set_active(active.id)
    # Pretend routing picked a different chat than the active one.
    engine._current_conversation = lambda msg: store.get_conversation(target.id)

    run(engine, text="hello")

    assert [m["content"] for m in store.get_active_messages(target.id)] == ["hello", "Reply"]
    assert store.get_active_messages(active.id) == []


def test_commands_act_on_the_chosen_chat(bot):
    engine, store = bot
    keep = store.create_conversation(name="Keep")
    clear = store.create_conversation(name="Clear")
    store.add_message(keep.id, "user", "keep me")
    store.add_message(clear.id, "user", "clear me")
    engine._current_conversation = lambda msg: store.get_conversation(clear.id)

    run(engine, command="reset")

    assert store.message_count(clear.id) == 0
    assert store.message_count(keep.id) == 1