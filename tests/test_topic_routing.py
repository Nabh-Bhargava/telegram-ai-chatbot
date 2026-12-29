import asyncio
from types import SimpleNamespace

from localchat.channels.base import Message
from localchat.engine import ChatEngine
from localchat.owner import Owner, OwnerInfo
from localchat.storage import Storage

MODEL = "test-model"
OWNER_ID = 42


class FakeChannel:
    def __init__(self, topics_enabled):
        self.topics_enabled = topics_enabled
        self.sent = []  # (chat_id, text, thread_id)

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

    def run(self, handler):
        pass


def make_engine(tmp_path, topics_enabled):
    store = Storage(tmp_path / "chat.db", MODEL)
    owner = Owner(tmp_path / "owner.json")
    owner.save(OwnerInfo(user_id=OWNER_ID, label="Test"))
    channel = FakeChannel(topics_enabled)
    config = SimpleNamespace(num_ctx_override=None)
    engine = ChatEngine(channel, llm=None, config=config, store=store, owner=owner)
    return engine, store, channel


def text_msg(chat_id, thread_id, text="hello"):
    return Message(user_id=OWNER_ID, chat_id=chat_id, text=text, thread_id=thread_id)


def command_msg(chat_id, thread_id, command):
    return Message(
        user_id=OWNER_ID, chat_id=chat_id, text=f"/{command}",
        is_command=True, command=command, thread_id=thread_id,
    )


def test_flat_mode_uses_the_active_chat(tmp_path):
    engine, store, _ = make_engine(tmp_path, topics_enabled=False)
    active = store.active_conversation()
    assert engine._current_conversation(text_msg(5, 9)).id == active.id


def test_topic_mode_routes_to_the_linked_chat(tmp_path):
    engine, store, _ = make_engine(tmp_path, topics_enabled=True)
    store.active_conversation()
    linked = store.create_conversation(name="Biology", model=MODEL, activate=False)
    store.link_topic(linked.id, 5, 9)
    assert engine._current_conversation(text_msg(5, 9)).id == linked.id


def test_topic_mode_never_uses_the_active_chat(tmp_path):
    engine, store, _ = make_engine(tmp_path, topics_enabled=True)
    store.active_conversation()  # an active chat exists
    assert engine._current_conversation(text_msg(5, 9)) is None  # unlinked topic
    assert engine._current_conversation(text_msg(5, None)) is None  # main chat


def test_topic_is_matched_per_chat(tmp_path):
    engine, store, _ = make_engine(tmp_path, topics_enabled=True)
    linked = store.active_conversation()
    store.link_topic(linked.id, 5, 9)
    # Same topic number in a different chat must not match.
    assert engine._current_conversation(text_msg(6, 9)) is None


def test_main_chat_text_gets_a_hint_not_an_answer(tmp_path):
    engine, store, channel = make_engine(tmp_path, topics_enabled=True)
    asyncio.run(engine.handle(text_msg(5, None)))
    assert len(channel.sent) == 1
    _, text, thread_id = channel.sent[0]
    assert "topic" in text.lower()
    assert thread_id is None
    assert store.message_count(store.active_conversation().id) == 0


def test_help_works_in_the_main_chat_in_topic_mode(tmp_path):
    engine, store, channel = make_engine(tmp_path, topics_enabled=True)
    asyncio.run(engine.handle(command_msg(5, None, "help")))
    assert "/search" in channel.sent[0][1]


def test_chat_commands_are_refused_outside_a_topic(tmp_path):
    engine, store, channel = make_engine(tmp_path, topics_enabled=True)
    asyncio.run(engine.handle(command_msg(5, None, "reset")))
    assert "inside one of your chat topics" in channel.sent[0][1]


def test_flat_mode_replies_have_no_thread(tmp_path):
    engine, store, channel = make_engine(tmp_path, topics_enabled=False)
    asyncio.run(engine.handle(command_msg(5, 9, "help")))
    assert channel.sent[0][2] is None


def test_topic_mode_reply_goes_into_the_same_topic(tmp_path):
    engine, store, channel = make_engine(tmp_path, topics_enabled=True)
    asyncio.run(engine.handle(command_msg(5, 9, "help")))
    assert channel.sent[0][2] == 9