import asyncio

from localchat.channels.base import Message
from tests.test_topic_new import CHAT, OWNER, FakeChannel, make_engine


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


def test_chats_in_topic_mode_lists_linked_chats_as_links(tmp_path):
    channel = FakeChannel()
    engine = make_engine(tmp_path, channel)
    make_linked_chat(engine, "Music", 55)
    engine.store.create_conversation(name="Films", model="llama3.2:3b")  # no topic

    asyncio.run(engine.handle(command("chats")))

    _, text, _ = channel.sent[-1]
    assert "Music: https://t.me/testbot/55" in text
    assert "Films" not in text


def test_chats_in_topic_mode_says_so_when_no_topics(tmp_path):
    channel = FakeChannel()
    engine = make_engine(tmp_path, channel)

    asyncio.run(engine.handle(command("chats")))

    _, text, _ = channel.sent[-1]
    assert "No chats with a topic yet" in text


def test_switch_in_topic_mode_sends_link_and_keeps_active_chat(tmp_path):
    channel = FakeChannel()
    engine = make_engine(tmp_path, channel)
    make_linked_chat(engine, "Music", 55)
    active_before = engine.store.active_conversation().id

    asyncio.run(engine.handle(command("switch", "music")))

    _, text, _ = channel.sent[-1]
    assert "https://t.me/testbot/55" in text
    assert engine.store.active_conversation().id == active_before


def test_switch_to_chat_without_topic_explains(tmp_path):
    channel = FakeChannel()
    engine = make_engine(tmp_path, channel)
    engine.store.create_conversation(name="Films", model="llama3.2:3b")

    asyncio.run(engine.handle(command("switch", "films")))

    _, text, _ = channel.sent[-1]
    assert "has no topic" in text


def test_forget_is_still_refused_in_topic_mode(tmp_path):
    channel = FakeChannel()
    engine = make_engine(tmp_path, channel)
    make_linked_chat(engine, "Music", 55)

    asyncio.run(engine.handle(command("forget", thread_id=55)))

    _, text, _ = channel.sent[-1]
    assert "next step" in text