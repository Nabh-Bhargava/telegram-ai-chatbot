"""Folds old messages into a running summary, per conversation."""

from __future__ import annotations

import asyncio
import logging

from . import memory
from .storage import Conversation

log = logging.getLogger(__name__)

WARNING = (
    "I couldn't update the summary of older messages just now, so the start of this "
    "chat may be partly forgotten. Your message is still answered."
)


class Summarizer:
    def __init__(self, llm, store, timeout: float = memory.SUMMARY_TIMEOUT):
        self.llm = llm
        self.store = store
        self.timeout = timeout

    async def fold_if_full(
        self, conv: Conversation, num_ctx: int, system: str, new_text: str
    ) -> str | None:
        """Summarize this chat if its prompt is nearly full.
        Returns a message for the user if something went wrong, otherwise None."""
        summary = self.store.get_summary(conv.id)
        rows = self.store.get_active_rows(conv.id)
        used = memory.prompt_tokens(system, summary, rows, new_text)
        if not memory.needs_summary(used, num_ctx):
            return None
        count = memory.split_for_summary(rows, num_ctx)
        if count == 0:
            return None

        folded = rows[:count]
        try:
            new_summary = await asyncio.wait_for(
                self._generate(conv, summary, folded, num_ctx), self.timeout
            )
        except Exception as e:  # never let a summary problem stop the reply
            log.warning("Summary failed for conversation %d: %s", conv.id, e)
            return WARNING
        if not new_summary:
            log.warning("Summary came back empty for conversation %d", conv.id)
            return WARNING

        self.store.fold_messages(conv.id, folded[-1]["id"], new_summary)
        log.info("Folded %d messages into the summary of conversation %d", count, conv.id)
        return None

    async def _generate(self, conv, old_summary, folded, num_ctx) -> str:
        text = ""
        async for chunk in self.llm.stream_chat(
            conv.model,
            memory.summary_messages(old_summary, folded),
            num_ctx,
            max_tokens=memory.SUMMARY_MAX_TOKENS,
        ):
            text += chunk.text
            if chunk.done:
                self.store.record_usage(
                    conv.id, chunk.prompt_tokens, chunk.reply_tokens, is_reply=False
                )
        return text.strip()