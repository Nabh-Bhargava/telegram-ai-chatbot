import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from telegram.error import BadRequest

from localchat.channels.telegram_channel import TelegramChannel


def make_channel():
    """A channel whose Telegram bot is a fake: no network calls."""
    channel = TelegramChannel("123456:TEST-TOKEN")
    channel._app = SimpleNamespace(bot=AsyncMock())
    return channel


def test_create_topic_returns_thread_id():
    channel = make_channel()
    bot = channel._app.bot
    bot.create_forum_topic.return_value = SimpleNamespace(message_thread_id=42)

    thread_id = asyncio.run(channel.create_topic(777, "Music"))

    assert thread_id == 42
    bot.create_forum_topic.assert_awaited_once_with(chat_id=777, name="Music")


def test_create_topic_cuts_long_names_to_128_characters():
    channel = make_channel()
    bot = channel._app.bot
    bot.create_forum_topic.return_value = SimpleNamespace(message_thread_id=1)

    asyncio.run(channel.create_topic(777, "x" * 300))

    name = bot.create_forum_topic.await_args.kwargs["name"]
    assert len(name) == 128


def test_delete_topic_calls_telegram():
    channel = make_channel()
    bot = channel._app.bot

    asyncio.run(channel.delete_topic(777, 42))

    bot.delete_forum_topic.assert_awaited_once_with(chat_id=777, message_thread_id=42)


def test_delete_topic_ignores_topic_already_gone():
    channel = make_channel()
    channel._app.bot.delete_forum_topic.side_effect = BadRequest("Topic not found")

    asyncio.run(channel.delete_topic(777, 42))  # must not raise


def test_delete_topic_raises_other_errors():
    channel = make_channel()
    channel._app.bot.delete_forum_topic.side_effect = BadRequest("Not enough rights")

    with pytest.raises(BadRequest):
        asyncio.run(channel.delete_topic(777, 42)) 