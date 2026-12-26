import asyncio

import pytest

from localchat.channels.base import Message
from localchat.config import Config
from localchat.confirmations import Confirmations
from localchat.engine import ChatEngine
from localchat.storage import Storage

OWNER = 42


class FakeChannel:
    def __init__(self):
        self.sent = []
        self.choices = []

    async def send(self, chat_id, text, footer=""):
        self.sent.append(text)
        return len(self.sent)

    async def send_choices(self, chat_id, text, choices):
        self.sent.append(text)
        self.choices = choices
        return len(self.sent)


def make_engine(tmp_path, owner=OWNER):
    config = Config(None, "llama3.2:3b", None, tmp_path, tmp_path / "chat.db", "INFO", owner)
    store = Storage(config.db_path, config.default_model)
    channel = FakeChannel()
    return ChatEngine(channel, None, config, store), channel, store


def send(engine, command, args="", user=OWNER, button=""):
    msg = Message(user, 1, "", is_command=bool(command), command=command, args=args, button=button)
    asyncio.run(engine.handle(msg))


@pytest.fixture
def bot(tmp_path):
    engine, channel, store = make_engine(tmp_path)
    yield engine, channel, store
    store.close()


def test_confirmation_works_once():
    confirmations = Confirmations()
    pending = confirmations.ask(1, 5, now=100)
    assert confirmations.take(1, now=101, token=pending.token) == pending
    assert confirmations.take(1, now=102, token=pending.token) is None


def test_confirmation_expires():
    confirmations = Confirmations()
    confirmations.ask(1, 5, now=100)
    assert confirmations.take(1, now=161) is None


def test_mismatched_confirmation_does_nothing():
    confirmations = Confirmations()
    pending = confirmations.ask(1, None, now=100)
    assert confirmations.take(2, now=101) is None
    assert confirmations.take(1, now=101, token=pending.token + 1) is None
    assert confirmations.take(1, now=101, is_all=False) is None
    assert confirmations.take(1, now=101, is_all=True) == pending


def test_other_users_are_ignored(bot):
    engine, channel, store = bot
    send(engine, "new", "Intruder", user=999)
    assert channel.sent == []
    assert len(store.list_conversations()) == 1


def test_nobody_gets_in_without_owner_id(tmp_path):
    engine, channel, store = make_engine(tmp_path, owner=None)
    send(engine, "help")
    assert channel.sent == []
    store.close()


def test_forget_deletes_only_after_confirmation(bot):
    engine, channel, store = bot
    doomed = store.create_conversation(name="Doomed")
    send(engine, "forget")
    assert store.get_conversation(doomed.id) is not None
    send(engine, "forget", "confirm")
    assert store.get_conversation(doomed.id) is None


def test_button_deletes_the_chat_that_was_asked_about(bot):
    engine, channel, store = bot
    first = store.active_conversation()
    doomed = store.create_conversation(name="Doomed")
    send(engine, "forget")
    store.set_active(first.id)  # switching must not change the target
    send(engine, "", button=channel.choices[0][1])
    assert store.get_conversation(doomed.id) is None
    assert store.get_conversation(first.id) is not None


def test_cancel_keeps_data(bot):
    engine, channel, store = bot
    chat = store.create_conversation(name="Keep")
    send(engine, "forget")
    delete_button, cancel_button = channel.choices[0][1], channel.choices[1][1]
    send(engine, "", button=cancel_button)
    send(engine, "", button=delete_button)
    assert store.get_conversation(chat.id) is not None


def test_forget_all_also_removes_backups(bot, tmp_path):
    engine, channel, store = bot
    store.create_conversation(name="One")
    store.record_usage(store.active_conversation().id, 5, 5)
    (tmp_path / "chat.db.bak").write_text("old")
    send(engine, "forget", "all")
    send(engine, "forget", "all confirm")
    assert [c.name for c in store.list_conversations()] == ["New chat"]
    assert store.get_lifetime_usage().reply_tokens == 0
    assert not (tmp_path / "chat.db.bak").exists()