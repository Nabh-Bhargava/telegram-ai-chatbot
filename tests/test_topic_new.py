import asyncio
from types import SimpleNamespace

from localchat.channels.base import Message
from localchat.engine import ChatEngine
from localchat.owner import Owner, OwnerInfo
from localchat.storage import Storage

OWNER = 1001
CHAT = 555


class FakeChannel:
    """Topic-mode channel with no network: records what would have been sent."""

    topics_enabled = True
    bot_username = "testbot"

    async def check_topic(self, chat_id, thread_id, name):
        return None  # the topic exists in these tests

    def __init__(self):
        self.sent = []  # (chat_id, text, thread_id)
        self.topics = []  # (chat_id, name)
        self.next_thread = 77
        self.fail_create = False

    async def send(self, chat_id, text, footer="", thread_id=None):
        self.sent.append((chat_id, text, thread_id))
        return len(self.sent)

    async def send_choices(self, chat_id, text, choices, thread_id=None):
        self.sent.append((chat_id, text, thread_id))
        return len(self.sent)

    async def edit(self, chat_id, message_id, text, footer=""):
        pass

    async def typing(self, chat_id, thread_id=None):
        pass

    async def create_topic(self, chat_id, name):
        if self.fail_create:
            raise RuntimeError("no rights to create topics")
        self.topics.append((chat_id, name))
        return self.next_thread

    async def delete_topic(self, chat_id, thread_id):
        pass

    def run(self, handler):
        pass


def make_engine(tmp_path, channel):
    store = Storage(tmp_path / "chat.db", "llama3.2:3b")
    owner = Owner(tmp_path / "owner.json")
    owner.save(OwnerInfo(user_id=OWNER, label="Nabh"))
    config = SimpleNamespace(num_ctx_override=None)
    return ChatEngine(channel, llm=None, config=config, store=store, owner=owner)


def record_replies(engine):
    """Replace the AI reply with a recorder, so these tests need no model."""
    replied = []

    async def fake_reply(msg, conv):
        replied.append((msg.thread_id, conv.id))

    engine._reply = fake_reply
    return replied


def new_command(args="", thread_id=None):
    return Message(
        user_id=OWNER,
        chat_id=CHAT,
        text=f"/new {args}".strip(),
        is_command=True,
        command="new",
        args=args,
        thread_id=thread_id,
    )


def test_new_in_main_chat_creates_topic_and_linked_chat(tmp_path):
    channel = FakeChannel()
    engine = make_engine(tmp_path, channel)

    asyncio.run(engine.handle(new_command("Music")))

    assert channel.topics == [(CHAT, "Music")]
    # a message sent in the new topic is routed to the new chat
    inside = Message(user_id=OWNER, chat_id=CHAT, text="hi", thread_id=77)
    conv = engine._current_conversation(inside)
    assert conv is not None
    assert conv.name == "Music"
    # the welcome message went into the new topic
    assert any(thread == 77 for _, _, thread in channel.sent)


def test_new_without_name_names_topic_like_the_chat(tmp_path):
    channel = FakeChannel()
    engine = make_engine(tmp_path, channel)

    asyncio.run(engine.handle(new_command()))

    inside = Message(user_id=OWNER, chat_id=CHAT, text="hi", thread_id=77)
    conv = engine._current_conversation(inside)
    assert channel.topics[0][1] == conv.name


def test_failed_topic_creation_leaves_no_chat_behind(tmp_path):
    channel = FakeChannel()
    channel.fail_create = True
    engine = make_engine(tmp_path, channel)
    before = len(engine.store.list_conversations())

    asyncio.run(engine.handle(new_command("Music")))

    assert len(engine.store.list_conversations()) == before
    assert engine.store.list_topics() == []
    assert any("couldn't create a topic" in text for _, text, _ in channel.sent)


def test_text_in_empty_topic_creates_linked_chat_and_replies(tmp_path):
    channel = FakeChannel()
    engine = make_engine(tmp_path, channel)
    replied = record_replies(engine)
    before = len(engine.store.list_conversations())

    message = Message(user_id=OWNER, chat_id=CHAT, text="hi", thread_id=55)
    asyncio.run(engine.handle(message))

    assert len(engine.store.list_conversations()) == before + 1
    links = engine.store.list_topics()
    assert [(link.chat_id, link.message_thread_id) for link in links] == [(CHAT, 55)]
    assert replied == [(55, links[0].conversation_id)]
    assert channel.topics == []  # no extra topic was created


def test_new_inside_empty_topic_names_it_without_making_another_topic(tmp_path):
    channel = FakeChannel()
    engine = make_engine(tmp_path, channel)

    asyncio.run(engine.handle(new_command("Music", thread_id=55)))

    assert channel.topics == []
    inside = Message(user_id=OWNER, chat_id=CHAT, text="hi", thread_id=55)
    conv = engine._current_conversation(inside)
    assert conv is not None
    assert conv.name == "Music"


def test_second_message_in_same_topic_uses_the_same_chat(tmp_path):
    channel = FakeChannel()
    engine = make_engine(tmp_path, channel)
    replied = record_replies(engine)

    asyncio.run(engine.handle(Message(user_id=OWNER, chat_id=CHAT, text="hi", thread_id=55)))
    asyncio.run(engine.handle(Message(user_id=OWNER, chat_id=CHAT, text="again", thread_id=55)))

    assert len(replied) == 2
    assert replied[0][1] == replied[1][1]