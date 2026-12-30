import asyncio
from types import SimpleNamespace

from localchat.channels.base import Message
from localchat.engine import ChatEngine
from localchat.owner import OwnerInfo
from localchat.storage import Storage
from localchat.topic_errors import TopicGone

CHAT_ID = 7
MODEL = "llama3.2:3b"


class FakeChannel:
    """Pretends to be Telegram. Threads in `gone` are deleted topics.
    Like real Telegram, typing actions to a deleted topic are accepted silently."""

    def __init__(self):
        self.topics_enabled = True
        self.bot_username = "testbot"
        self.gone = set()  # topic ids that Telegram says no longer exist
        self.fail_create = False  # True makes creating a topic fail
        self.created = []  # (new topic id, name) for each topic created
        self.sent = []  # (thread_id, text) for each message sent
        self.next_id = 500
        self.message_count = 0

    async def send(self, chat_id, text, footer="", thread_id=None):
        if thread_id in self.gone:
            raise TopicGone(thread_id)
        self.sent.append((thread_id, text))
        self.message_count += 1
        return self.message_count

    async def typing(self, chat_id, thread_id=None):
        return None  # accepted even for a deleted topic, as in real Telegram

    async def check_topic(self, chat_id, thread_id, name):
        if thread_id in self.gone:
            raise TopicGone(thread_id)

    async def create_topic(self, chat_id, name):
        if self.fail_create:
            raise RuntimeError("Telegram refused to create the topic")
        self.next_id += 1
        self.created.append((self.next_id, name))
        return self.next_id

    async def rename_topic(self, chat_id, thread_id, name):
        return None


def make_engine(tmp_path, channel):
    store = Storage(tmp_path / "chat.db", MODEL)
    engine = ChatEngine(
        channel, llm=None, config=SimpleNamespace(num_ctx_override=None), store=store
    )
    engine._owner_info = OwnerInfo(user_id=1, label="Test")  # skip the passkey step
    return engine, store


def run(coro):
    return asyncio.run(coro)


def command(command_name, args="", thread_id=None):
    return Message(
        user_id=1,
        chat_id=CHAT_ID,
        text=f"/{command_name} {args}".strip(),
        is_command=True,
        command=command_name,
        args=args,
        thread_id=thread_id,
    )


def test_switch_makes_a_new_topic_for_a_missing_one(tmp_path):
    channel = FakeChannel()
    engine, store = make_engine(tmp_path, channel)
    conv = store.create_conversation(name="Music", model=MODEL)
    store.link_topic(conv.id, CHAT_ID, 10)
    channel.gone.add(10)

    run(engine._cmd_switch(command("switch", "Music"), None))

    assert channel.created == [(501, "Music")]
    link = store.get_topic(conv.id)
    assert link.message_thread_id == 501
    assert link.stale is False
    assert link.fail_count == 0
    assert "https://t.me/testbot/501" in channel.sent[-1][1]


def test_switch_keeps_a_live_topic(tmp_path):
    channel = FakeChannel()
    engine, store = make_engine(tmp_path, channel)
    conv = store.create_conversation(name="Music", model=MODEL)
    store.link_topic(conv.id, CHAT_ID, 10)

    run(engine._cmd_switch(command("switch", "Music"), None))

    assert channel.created == []
    assert store.get_topic(conv.id).message_thread_id == 10
    assert "https://t.me/testbot/10" in channel.sent[-1][1]


def test_failed_recovery_is_shown_in_chats(tmp_path):
    channel = FakeChannel()
    channel.fail_create = True
    engine, store = make_engine(tmp_path, channel)
    conv = store.create_conversation(name="Music", model=MODEL)
    store.link_topic(conv.id, CHAT_ID, 10)
    channel.gone.add(10)

    run(engine._cmd_switch(command("switch", "Music"), None))
    assert store.get_topic(conv.id).stale is True

    run(engine._cmd_chats(command("chats"), None))
    assert "topic missing" in channel.sent[-1][1]


def test_three_failures_in_a_row_turn_topic_mode_off(tmp_path):
    channel = FakeChannel()
    channel.fail_create = True
    engine, store = make_engine(tmp_path, channel)
    convs = []
    for i, thread in enumerate([10, 11, 12]):
        conv = store.create_conversation(name=f"Chat {i}", model=MODEL)
        store.link_topic(conv.id, CHAT_ID, thread)
        channel.gone.add(thread)
        convs.append(conv)

    for conv in convs:
        assert run(engine._recover_topic(CHAT_ID, conv)) is None

    assert engine._flat_fallback is True
    assert engine._topics_on() is False
    notices = [text for _, text in channel.sent if "Topics are now off" in text]
    assert len(notices) == 1


def test_success_resets_the_failure_count(tmp_path):
    channel = FakeChannel()
    channel.fail_create = True
    engine, store = make_engine(tmp_path, channel)
    conv = store.create_conversation(name="Music", model=MODEL)
    store.link_topic(conv.id, CHAT_ID, 10)
    channel.gone.add(10)

    run(engine._recover_topic(CHAT_ID, conv))
    run(engine._recover_topic(CHAT_ID, conv))
    assert engine._topic_streak == 2

    channel.fail_create = False
    assert run(engine._recover_topic(CHAT_ID, conv)) == 501
    assert engine._topic_streak == 0
    assert engine._flat_fallback is False


def test_message_to_a_deleted_topic_is_answered_in_a_new_one(tmp_path):
    channel = FakeChannel()
    engine, store = make_engine(tmp_path, channel)
    conv = store.create_conversation(name="Music", model=MODEL)
    store.link_topic(conv.id, CHAT_ID, 10)
    channel.gone.add(10)

    replied = []

    async def fake_reply(msg, conv):
        # Stands in for the real reply, which needs Ollama.
        await engine.channel.send(msg.chat_id, "answer", thread_id=msg.thread_id)
        replied.append((msg.thread_id, conv.name))

    engine._reply = fake_reply
    run(engine.handle(Message(user_id=1, chat_id=CHAT_ID, text="hello", thread_id=10)))

    assert replied == [(501, "Music")]
    assert store.get_topic(conv.id).message_thread_id == 501
    assert channel.created == [(501, "Music")]


def test_retry_that_also_fails_does_not_crash(tmp_path):
    channel = FakeChannel()
    engine, store = make_engine(tmp_path, channel)
    conv = store.create_conversation(name="Music", model=MODEL)
    store.link_topic(conv.id, CHAT_ID, 10)
    channel.gone.update({10, 501})  # the new topic is gone too

    replied = []

    async def fake_reply(msg, conv):
        await engine.channel.send(msg.chat_id, "answer", thread_id=msg.thread_id)
        replied.append(msg.thread_id)

    engine._reply = fake_reply
    # Must finish without raising.
    run(engine.handle(Message(user_id=1, chat_id=CHAT_ID, text="hello", thread_id=10)))

    assert replied == []