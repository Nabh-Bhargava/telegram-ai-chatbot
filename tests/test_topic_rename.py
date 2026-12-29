import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from telegram.error import BadRequest

from localchat.channels.telegram_channel import TelegramChannel


def make_channel():
    channel = TelegramChannel("123:test-token")
    channel._app = SimpleNamespace(bot=AsyncMock())
    return channel


def test_rename_topic_calls_telegram():
    channel = make_channel()
    asyncio.run(channel.rename_topic(777, 42, "Films"))
    channel._app.bot.edit_forum_topic.assert_awaited_once_with(
        chat_id=777, message_thread_id=42, name="Films"
    )


def test_rename_cuts_long_names():
    channel = make_channel()
    asyncio.run(channel.rename_topic(777, 42, "x" * 300))
    name = channel._app.bot.edit_forum_topic.await_args.kwargs["name"]
    assert len(name) == 128


def test_rename_ignores_missing_topic():
    channel = make_channel()
    channel._app.bot.edit_forum_topic.side_effect = BadRequest("Message thread not found")
    asyncio.run(channel.rename_topic(777, 42, "Films"))  # must not raise


def test_rename_ignores_unchanged_name():
    channel = make_channel()
    channel._app.bot.edit_forum_topic.side_effect = BadRequest("Topic_not_modified")
    asyncio.run(channel.rename_topic(777, 42, "Films"))  # must not raise


def test_rename_raises_other_errors():
    channel = make_channel()
    channel._app.bot.edit_forum_topic.side_effect = BadRequest(
        "Not enough rights to manage topics"
    )
    with pytest.raises(BadRequest):
        asyncio.run(channel.rename_topic(777, 42, "Films"))