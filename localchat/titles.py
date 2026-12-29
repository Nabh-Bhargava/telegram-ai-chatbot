from __future__ import annotations


import asyncio
import logging
from typing import Awaitable, Callable


from .conversations import TITLE_MAX_TOKENS, choose_title, needs_title, title_messages
from .llm import LLMError


log = logging.getLogger(__name__)


TITLE_TIMEOUT = 60  # seconds



class TitleNamer:
    def __init__(
        self,
        llm,
        store,
        timeout: float = TITLE_TIMEOUT,
        on_named: Callable[[int, str], Awaitable[None]] | None = None,
    ):
        self.llm = llm
        self.store = store
        self.timeout = timeout
        self.on_named = on_named  # called with (conversation id, new title) after a title is saved
        self._task: asyncio.Task | None = None
        self._job: tuple[int, str] | None = None  # (conversation id, first message)


    def start(self, conversation_id: int, num_ctx: int) -> None:
        conv = self.store.get_conversation(conversation_id)
        if conv is None or not needs_title(conv):
            return
        first = next(
            (m["content"] for m in self.store.get_active_messages(conv.id) if m["role"] == "user"),
            "",
        )
        self._job = (conv.id, first)
        self._task = asyncio.create_task(self._run(conv.id, conv.model, first, num_ctx))


    async def wait(self) -> None:
        if self._task is not None:
            await asyncio.wait([self._task])


    async def stop(self) -> None:
        """Cancel a running title. That chat gets the fallback title instead."""
        task, job = self._task, self._job
        self._task = self._job = None
        if task is None:
            return
        task.cancel()  # does nothing if it already finished
        await asyncio.wait([task])
        await self._apply(job[0], None, job[1])


    async def _run(self, conversation_id: int, model: str, first: str, num_ctx: int) -> None:
        output = None
        try:
            output = await asyncio.wait_for(
                self._generate(conversation_id, model, first, num_ctx), self.timeout
            )
        except asyncio.TimeoutError:
            log.warning("Title generation timed out")
        except LLMError as e:
            log.warning("Title generation failed: %s", e)
        except Exception:
            log.exception("Title generation failed")
        await self._apply(conversation_id, output, first)


    async def _generate(self, conversation_id: int, model: str, first: str, num_ctx: int) -> str:
        text = ""
        # Same num_ctx as the chat, so Ollama doesn't have to reload the model
        async for chunk in self.llm.stream_chat(
            model, title_messages(first), num_ctx, max_tokens=TITLE_MAX_TOKENS
        ):
            text += chunk.text
            if chunk.done:
                self.store.record_usage(
                    conversation_id, chunk.prompt_tokens, chunk.reply_tokens, is_reply=False
                )
        return text


    async def _apply(self, conversation_id: int, output: str | None, first: str) -> None:
        conv = self.store.get_conversation(conversation_id)
        if conv is None or not needs_title(conv):
            return  # deleted, renamed by you, or already titled
        title = choose_title(output, first)
        if self.store.set_auto_name(conversation_id, title):
            log.info("Title set for conversation %d", conversation_id)
            if self.on_named is not None:
                try:
                    await self.on_named(conversation_id, title)
                except Exception:
                    log.exception("Could not pass the new title on")