from __future__ import annotations

import re

from .storage import PLACEHOLDER_NAME, Conversation, fallback_title

TITLE_MAX_CHARS = 40
TITLE_MAX_WORDS = 6
TITLE_MAX_TOKENS = 20  # internal cap for title generation only, never for replies
LABEL_NAME_CHARS = 30
RENAME_USAGE = "Use /rename <new name>  or  /rename <number> | <new name>"

_QUOTES = "\"'`*_\u201c\u201d\u2018\u2019 "
_TRAILING = _QUOTES + ".,;:!?-"


class ConversationError(Exception):
    """The message is safe to show to the user."""


# ----- titles -----

def title_messages(first_message: str) -> list[dict]:
    return [
        {"role": "system", "content": (
            "You write short chat titles. Reply with only a title of 3 to 6 words "
            "for the user's message. No quotes, no punctuation at the end. "
            "Do not answer the message.")},
        {"role": "user", "content": f"Message:\n{first_message[:500]}\n\nTitle:"},
    ]


def clean_title(raw: str) -> str:
    """Tidy up model output. Returns "" if nothing usable is left."""
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if not lines:
        return ""
    # skip a preamble such as "Here is a title:"
    title = lines[1] if len(lines) > 1 and lines[0].endswith(":") else lines[0]
    title = re.sub(r"^[#>\-*\s]+", "", title)
    title = re.sub(r"^title\s*\**\s*:\s*", "", title, flags=re.IGNORECASE)
    title = title.lstrip(_QUOTES).rstrip(_TRAILING)

    words = title.split()[:TITLE_MAX_WORDS]
    while len(words) > 1 and len(" ".join(words)) > TITLE_MAX_CHARS:
        words.pop()
    return " ".join(words)[:TITLE_MAX_CHARS].rstrip(_TRAILING)


def choose_title(model_output: str | None, first_message: str) -> str:
    """Model title if usable, else the start of the first message."""
    return (clean_title(model_output or "")
            or fallback_title(first_message)
            or PLACEHOLDER_NAME)


def needs_title(conv: Conversation) -> bool:
    return not conv.name_locked and conv.name == PLACEHOLDER_NAME


# ----- finding and renaming -----

def find_conversation(query: str, listed: list[Conversation]) -> Conversation:
    """Find by list number, exact name, or a unique part of a name."""
    query = " ".join(query.split())
    if not query:
        raise ConversationError("Tell me which chat: /switch <number or name>")

    if query.isdecimal() and 1 <= int(query) <= len(listed):
        return listed[int(query) - 1]

    wanted = query.casefold()
    matches = [c for c in listed if c.name.casefold() == wanted]
    if not matches:
        matches = [c for c in listed if wanted in c.name.casefold()]

    if len(matches) == 1:
        return matches[0]
    if matches:
        raise ConversationError(
            f"More than one chat matches \"{query}\". Use its number from /chats.")
    raise ConversationError(f"I can't find a chat called \"{query}\". See /chats.")


def parse_rename(args: str) -> tuple[int | None, str]:
    """"new name" gives (None, name). "2 | new name" gives (2, name)."""
    args = args.strip()
    number = None
    if "|" in args:
        left, args = (part.strip() for part in args.split("|", 1))
        if not left.isdecimal() or int(left) < 1:
            raise ConversationError(RENAME_USAGE)
        number = int(left)
    name = " ".join(args.split())
    if not name:
        raise ConversationError(RENAME_USAGE)
    return number, name


# ----- /chats -----

def time_ago(then: float, now: float) -> str:
    seconds = max(0, int(now - then))
    if seconds < 60:
        return "just now"
    if seconds < 3600:
        return f"{seconds // 60} min ago"
    if seconds < 86400:
        return f"{seconds // 3600} h ago"
    if seconds < 172800:
        return "yesterday"
    return f"{seconds // 86400} days ago"


def chat_label(number: int, conv: Conversation, active_id: int, now: float) -> str:
    """One line of the /chats list, also used as the button text."""
    name = conv.name
    if len(name) > LABEL_NAME_CHARS:
        name = name[:LABEL_NAME_CHARS - 1].rstrip() + "\u2026"
    marker = "\u2705 " if conv.id == active_id else ""
    return f"{marker}{number}. {name} \u00b7 {time_ago(conv.updated_at, now)}"