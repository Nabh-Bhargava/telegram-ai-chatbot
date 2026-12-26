import logging
from dataclasses import dataclass
from typing import AsyncIterator

import httpx
import ollama

log = logging.getLogger(__name__)


class LLMError(Exception):
    """An error whose message is safe to show to the user."""


@dataclass
class Chunk:
    text: str = ""
    done: bool = False
    prompt_tokens: int = 0
    reply_tokens: int = 0


class OllamaLLM:
    def __init__(self):
        self._client = ollama.AsyncClient()

    async def stream_chat(
        self, model: str, messages: list[dict], num_ctx: int, max_tokens: int | None = None
    ) -> AsyncIterator[Chunk]:
        options = {"num_ctx": num_ctx}
        if max_tokens is not None:
            options["num_predict"] = max_tokens  # only used for chat titles
        try:
            stream = await self._client.chat(
                model=model,
                messages=messages,
                stream=True,
                options=options,
            )
            async for part in stream:
                yield Chunk(
                    text=part.message.content or "",
                    done=bool(part.done),
                    prompt_tokens=part.prompt_eval_count or 0,
                    reply_tokens=part.eval_count or 0,
                )
        except (ConnectionError, httpx.TransportError) as e:
            log.error("Cannot reach Ollama: %s", e)
            raise LLMError(
                "I can't reach Ollama. Open the Ollama app and try again."
            ) from e
        except ollama.ResponseError as e:
            log.error("Ollama error %s: %s", e.status_code, e.error)
            if e.status_code == 404:
                raise LLMError(
                    f"The model '{model}' is not installed. "
                    f"Run: ollama pull {model}"
                ) from e
            raise LLMError(f"Ollama returned an error: {e.error}") from e

    async def list_models(self) -> list[dict]:
        try:
            response = await self._client.list()
        except (ConnectionError, httpx.TransportError) as e:
            log.error("Cannot reach Ollama: %s", e)
            raise LLMError(
                "I can't reach Ollama. Open the Ollama app and try again."
            ) from e
        return [{"name": m.model, "size": m.size or 0} for m in response.models]