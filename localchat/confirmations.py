"""Pending confirmations for delete commands. No I/O, so it is easy to test."""

from __future__ import annotations

import secrets
from dataclasses import dataclass

TIMEOUT_SECONDS = 60


@dataclass(frozen=True)
class Pending:
    token: int
    chat_id: int
    conversation_id: int | None  # None means "everything"
    expires_at: float

    @property
    def is_all(self) -> bool:
        return self.conversation_id is None


class Confirmations:
    def __init__(self):
        self._pending: Pending | None = None

    def ask(self, chat_id: int, conversation_id: int | None, now: float) -> Pending:
        """A new question replaces any older one."""
        self._pending = Pending(
            secrets.randbelow(10**9), chat_id, conversation_id, now + TIMEOUT_SECONDS
        )
        return self._pending

    def take(
        self, chat_id: int, now: float, token: int | None = None, is_all: bool | None = None
    ) -> Pending | None:
        """Use up the matching question. None if there is none or it expired."""
        pending = self._pending
        if pending is None or pending.chat_id != chat_id:
            return None
        if token is not None and pending.token != token:
            return None
        if is_all is not None and pending.is_all != is_all:
            return None
        self._pending = None
        return pending if now <= pending.expires_at else None