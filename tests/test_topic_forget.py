import asyncio

from localchat.channels.base import Message
from tests.test_topic_new import CHAT, OWNER, FakeChannel, make_engine


class RecordingChannel(FakeChannel):
    """Like FakeChannel, but remembers which topics were deleted."""

    def __init__(self):
        super().__init__()
        self.deleted_topics = []  # (chat_id, thread_id)
        self.fail_delete = False

    async def delete_topic(self, chat_id, thread_id):
        if self.fail_delete:
            raise RuntimeError("no rights to delete topics")
        self.deleted_topics.append((chat_id, thread_id))


def command(name, args="", thread_id=None):
    return Message(
        user_id=OWNER,
        chat_id=CHAT,
        text=f"/{name} {args}".strip(),
        is_command=True,
        command=name,
        args=args,
        thread_id=thread_id,
    )


def make_linked_chat(engine, name, thread_id):
    conv = engine.store.create_conversation(name=name, model="llama3.2:3b")
    engine.store.link_topic(conv.id, CHAT, thread_id)
    return conv


def test_forget_in_topic_asks_first_and_deletes_nothing(tmp_path):
    channel = RecordingChannel()
    engine = make_engine(tmp_path, channel)
    conv = make_linked_chat(engine, "Music", 55)

    asyncio.run(engine.handle(command("forget", thread_id=55)))

    _, text, thread = channel.sent[-1]
    assert "its topic" in text
    assert thread == 55  # the question is asked inside the topic
    assert engine.store.get_conversation(conv.id) is not None
    assert channel.deleted_topics == []


def test_forget_confirmed_in_topic_deletes_chat_and_topic(tmp_path):
    channel = RecordingChannel()
    engine = make_engine(tmp_path, channel)
    conv = make_linked_chat(engine, "Music", 55)

    asyncio.run(engine.handle(command("forget", thread_id=55)))
    asyncio.run(engine.handle(command("forget", "confirm", thread_id=55)))

    assert channel.deleted_topics == [(CHAT, 55)]
    assert engine.store.get_conversation(conv.id) is None
    assert engine.store.list_topics() == []
    _, text, thread = channel.sent[-1]
    assert "Deleted" in text
    assert thread is None  # the result goes to the main chat, because the topic is gone


def test_chat_is_removed_even_if_topic_delete_fails(tmp_path):
    channel = RecordingChannel()
    channel.fail_delete = True
    engine = make_engine(tmp_path, channel)
    conv = make_linked_chat(engine, "Music", 55)

    asyncio.run(engine.handle(command("forget", thread_id=55)))
    asyncio.run(engine.handle(command("forget", "confirm", thread_id=55)))

    assert engine.store.get_conversation(conv.id) is None
    _, text, _ = channel.sent[-1]
    assert "couldn't delete" in text


def test_forget_all_from_main_chat_deletes_every_topic(tmp_path):
    channel = RecordingChannel()
    engine = make_engine(tmp_path, channel)
    make_linked_chat(engine, "Music", 55)
    make_linked_chat(engine, "Films", 56)

    asyncio.run(engine.handle(command("forget", "all")))
    asyncio.run(engine.handle(command("forget", "all confirm")))

    assert sorted(channel.deleted_topics) == [(CHAT, 55), (CHAT, 56)]
    assert engine.store.list_topics() == []
    names = [c.name for c in engine.store.list_conversations()]
    assert "Music" not in names and "Films" not in names


def test_reset_in_topic_clears_messages_and_keeps_topic(tmp_path):
    channel = RecordingChannel()
    engine = make_engine(tmp_path, channel)
    conv = make_linked_chat(engine, "Music", 55)
    engine.store.add_message(conv.id, "user", "hi")
    engine.store.add_message(conv.id, "assistant", "hello")

    asyncio.run(engine.handle(command("reset", thread_id=55)))

    assert engine.store.message_count(conv.id) == 0
    link = engine.store.get_topic(conv.id)
    assert link is not None and link.message_thread_id == 55
    assert channel.deleted_topics == []