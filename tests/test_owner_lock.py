"""Tests for the owner lock: only the claimed owner gets answers."""

import asyncio
from types import SimpleNamespace

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from localchat import passkeys
from localchat.channels.base import Channel, Message
from localchat.engine import ChatEngine
from localchat.owner import Owner
from localchat.storage import Storage

OWNER_ID = 1
STRANGER_ID = 2
CHAT = 100

PRIVATE = Ed25519PrivateKey.generate()
PUBLIC = PRIVATE.public_key()


class FakeChannel(Channel):
    def __init__(self):
        self.sent = []
        self._next_id = 1

    async def run(self, handler):
        pass

    async def send(self, chat_id, text, footer=""):
        self.sent.append(text)
        self._next_id += 1
        return self._next_id

    async def send_choices(self, chat_id, text, choices):
        self.sent.append(text)
        return 0

    async def edit(self, chat_id, message_id, text, footer=""):
        pass

    async def typing(self, chat_id):
        pass


def cmd(user_id, name, args=""):
    return Message(
        user_id=user_id,
        chat_id=CHAT,
        text=f"/{name} {args}".strip(),
        is_command=True,
        command=name,
        args=args,
        button=None,
    )


def plain(user_id, body):
    return Message(
        user_id=user_id,
        chat_id=CHAT,
        text=body,
        is_command=False,
        command=None,
        args="",
        button=None,
    )


def make_engine(tmp_path, channel=None):
    channel = channel or FakeChannel()
    config = SimpleNamespace(num_ctx_override=None)
    store = Storage(tmp_path / "chat.db", "llama3.2:3b")
    owner = Owner(tmp_path / "owner.json")
    engine = ChatEngine(channel, object(), config, store, owner=owner, public_key=PUBLIC)
    return engine, channel, store, owner


def run(engine, *messages):
    async def go():
        for message in messages:
            await engine.handle(message)

    asyncio.run(go())


def valid_passkey(label="Nabh"):
    return passkeys.make_passkey(label, PRIVATE)


def test_first_valid_start_claims_ownership(tmp_path):
    engine, channel, store, owner = make_engine(tmp_path)
    run(engine, cmd(OWNER_ID, "start", valid_passkey()))
    assert owner.load().user_id == OWNER_ID
    assert owner.load().label == "Nabh"
    assert "Welcome, Nabh" in channel.sent[-1]


def test_wrong_passkey_does_not_claim(tmp_path):
    engine, channel, store, owner = make_engine(tmp_path)
    run(engine, cmd(STRANGER_ID, "start", "lc1.abc.def"))
    assert owner.load() is None
    assert "isn't valid" in channel.sent[-1]


def test_start_without_passkey_asks_for_one(tmp_path):
    engine, channel, store, owner = make_engine(tmp_path)
    run(engine, cmd(STRANGER_ID, "start"))
    assert owner.load() is None
    assert "This bot is private" in channel.sent[-1]


def test_before_owner_normal_message_is_ignored(tmp_path):
    engine, channel, store, owner = make_engine(tmp_path)
    run(engine, plain(STRANGER_ID, "hello"))
    assert channel.sent == []
    assert store.message_count(store.active_conversation().id) == 0


def test_owner_gets_answers(tmp_path):
    engine, channel, store, owner = make_engine(tmp_path)
    run(engine, cmd(OWNER_ID, "start", valid_passkey()), cmd(OWNER_ID, "help"))
    assert "Chats:" in channel.sent[-1]


def test_stranger_is_ignored_after_claim(tmp_path):
    engine, channel, store, owner = make_engine(tmp_path)
    run(engine, cmd(OWNER_ID, "start", valid_passkey()))
    sent_before = len(channel.sent)
    run(engine, cmd(STRANGER_ID, "help"))
    assert len(channel.sent) == sent_before


def test_stranger_with_valid_passkey_cannot_take_over(tmp_path):
    engine, channel, store, owner = make_engine(tmp_path)
    run(engine, cmd(OWNER_ID, "start", valid_passkey("Nabh")))
    run(engine, cmd(STRANGER_ID, "start", valid_passkey("Friend")))
    assert owner.load().user_id == OWNER_ID


def test_owner_survives_restart(tmp_path):
    engine, channel, store, owner = make_engine(tmp_path)
    run(engine, cmd(OWNER_ID, "start", valid_passkey()))

    # a new engine (like restarting the bot) reads the same owner file
    channel2 = FakeChannel()
    engine2 = ChatEngine(
        channel2, object(), SimpleNamespace(num_ctx_override=None), store,
        owner=owner, public_key=PUBLIC,
    )
    run(engine2, cmd(STRANGER_ID, "help"))
    assert channel2.sent == []
    run(engine2, cmd(OWNER_ID, "help"))
    assert "Chats:" in channel2.sent[-1]


def test_owner_survives_forget_all(tmp_path):
    engine, channel, store, owner = make_engine(tmp_path)
    run(engine, cmd(OWNER_ID, "start", valid_passkey()))
    store.forget_all()
    assert owner.load().user_id == OWNER_ID