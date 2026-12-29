import asyncio
from types import SimpleNamespace

from localchat.channels.base import Channel, Message
from localchat.engine import ChatEngine
from localchat.owner import OwnerInfo
from localchat.storage import Storage


class FakeChannel(Channel):
    def __init__(self, topics_enabled=True):
        self.topics_enabled = topics_enabled
        self.bot_username = "testbot"
        self.renamed = []  # (chat_id, thread_id, name)
        self.sent = []

    def run(self, handler):
        pass

    async def send(self, chat_id, text, footer="", thread_id=None):
        self.sent.append((chat_id, text, thread_id))
        return 1

    async def send_choices(self, chat_id, text, choices, thread_id=None):
        self.sent.append((chat_id, text, thread_id))
        return 1

    async def edit(self, chat_id, message_id, text, footer=""):
        pass

    async def typing(self, chat_id, thread_id=None):
        pass

    async def rename_topic(self, chat_id, thread_id, name):
        self.renamed.append((chat_id, thread_id, name))


class FakeOwner:
    def load(self):
        return OwnerInfo(user_id=1001, label="Nabh")

    def save(self, info):
        pass


class FakeTitleLLM:
    def __init__(self, text):
        self.text = text

    async def stream_chat(self, model, messages, num_ctx, max_tokens=None):
        yield SimpleNamespace(text=self.text, done=False, prompt_tokens=0, reply_tokens=0)
        yield SimpleNamespace(text="", done=True, prompt_tokens=5, reply_tokens=3)


def make_engine(tmp_path, channel):
    store = Storage(tmp_path / "chat.db", "llama3.2:3b")
    engine = ChatEngine(
        channel,
        None,
        SimpleNamespace(num_ctx_override=None),
        store,
        owner=FakeOwner(),
        public_key=None,
    )
    # Set after construction: the shared test wrapper doesn't pass embed_fn through.
    engine.embed_fn = lambda texts: [[0.0] for _ in texts]
    return engine, store


def command(name, args, thread_id):
    return Message(
        user_id=1001,
        chat_id=555,
        text=f"/{name} {args}".strip(),
        is_command=True,
        command=name,
        args=args,
        thread_id=thread_id,
    )


def test_rename_in_topic_renames_the_topic(tmp_path):
    channel = FakeChannel()
    engine, store = make_engine(tmp_path, channel)
    conv = store.create_conversation(name="Old", model="llama3.2:3b", activate=False)
    store.link_topic(conv.id, 555, 42)

    asyncio.run(engine.handle(command("rename", "Films", thread_id=42)))

    assert store.get_conversation(conv.id).name == "Films"
    assert channel.renamed == [(555, 42, "Films")]


def test_flat_mode_does_not_touch_topics(tmp_path):
    channel = FakeChannel(topics_enabled=False)
    engine, store = make_engine(tmp_path, channel)

    asyncio.run(engine.handle(command("rename", "Films", thread_id=None)))

    assert store.active_conversation().name == "Films"
    assert channel.renamed == []


def test_auto_name_renames_the_topic(tmp_path):
    channel = FakeChannel()
    engine, store = make_engine(tmp_path, channel)
    conv = store.create_conversation(name=None, model="llama3.2:3b", activate=False)
    store.link_topic(conv.id, 555, 42)
    engine.titles.llm = FakeTitleLLM("Films talk")

    asyncio.run(engine.titles._run(conv.id, conv.model, "Tell me about films", 4096))

    new_name = store.get_conversation(conv.id).name
    assert len(channel.renamed) == 1
    assert channel.renamed == [(555, 42, new_name)]


def test_locked_name_is_not_renamed(tmp_path):
    channel = FakeChannel()
    engine, store = make_engine(tmp_path, channel)
    conv = store.create_conversation(name=None, model="llama3.2:3b", activate=False)
    store.link_topic(conv.id, 555, 42)
    store.rename_conversation(conv.id, "Mine")  # you named it, so auto-naming must not touch it
    engine.titles.llm = FakeTitleLLM("Films talk")

    asyncio.run(engine.titles._run(conv.id, conv.model, "Tell me about films", 4096))

    assert store.get_conversation(conv.id).name == "Mine"
    assert channel.renamed == []