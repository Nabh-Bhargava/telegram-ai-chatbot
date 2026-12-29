"""Topic routing (Step 4b): decide which chat a Telegram message belongs to.

Pure functions only: no Telegram calls and no database access. The engine reads the
links from storage, builds the map, and passes it in. That keeps this easy to test.
"""
from __future__ import annotations

from collections.abc import Iterable

TopicMap = dict  # {(chat_id, message_thread_id): conversation_id}


def topics_active(mode: str, threaded_mode_on: bool) -> bool:
    """Whether topic mode is used. 'on' and 'off' override BotFather; 'auto' follows it."""
    if mode == "on":
        return True
    if mode == "off":
        return False
    return threaded_mode_on


def build_map(links: Iterable) -> TopicMap:
    """Turn stored topic links (anything with chat_id, message_thread_id and
    conversation_id) into the lookup table used by route()."""
    return {(link.chat_id, link.message_thread_id): link.conversation_id for link in links}


def route(topic_map: TopicMap, chat_id: int, message_thread_id: int | None) -> int | None:
    """The conversation id for this message, or None.

    None means the message has no topic, or the topic is unknown. It never falls
    back to the globally active chat. The caller decides what to do with None."""
    if message_thread_id is None:
        return None
    return topic_map.get((chat_id, message_thread_id))