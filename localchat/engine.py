import logging
import time

from .channels.base import Channel, Message
from .config import Config
from .llm import LLMError, OllamaLLM

log = logging.getLogger(__name__)

SYSTEM_PROMPT = "You are a helpful assistant. Keep answers clear and concise."
EDIT_INTERVAL = 1.5  # seconds between edits while streaming
TG_LIMIT = 4000  # Telegram allows 4096 characters per message

HELP_TEXT = (
    "Commands:\n"
    "/models - list installed models\n"
    "/use <model> - switch model, e.g. /use llama3.2:3b\n"
    "/reset - forget this conversation\n"
    "/help - show this message\n\n"
    "Anything else you type is sent to the AI."
)


class ChatEngine:
    def __init__(self, channel: Channel, llm: OllamaLLM, config: Config):
        self.channel = channel
        self.llm = llm
        self.model = config.default_model
        self.num_ctx = config.num_ctx_override or 4096
        self.history: dict[int, list[dict]] = {}  # chat_id -> messages

    async def handle(self, msg: Message) -> None:
        if msg.is_command:
            await self._command(msg)
        else:
            await self._reply(msg)

    # ---------- commands ----------

    async def _command(self, msg: Message) -> None:
        handlers = {
            "start": self._cmd_start,
            "help": self._cmd_help,
            "reset": self._cmd_reset,
            "models": self._cmd_models,
            "use": self._cmd_use,
        }
        handler = handlers.get(msg.command)
        if handler is None:
            await self.channel.send(
                msg.chat_id, f"Unknown command /{msg.command}. Send /help to see what I can do."
            )
            return
        try:
            await handler(msg)
        except LLMError as e:
            await self.channel.send(msg.chat_id, f"⚠️ {e}")

    async def _cmd_start(self, msg: Message) -> None:
        await self.channel.send(
            msg.chat_id,
            f"Hi! I'm a chatbot running on your own laptop.\n"
            f"Current model: {self.model}\n\n{HELP_TEXT}",
        )

    async def _cmd_help(self, msg: Message) -> None:
        await self.channel.send(msg.chat_id, HELP_TEXT)

    async def _cmd_reset(self, msg: Message) -> None:
        self.history.pop(msg.chat_id, None)
        await self.channel.send(msg.chat_id, "Done. I've forgotten this conversation.")

    async def _cmd_models(self, msg: Message) -> None:
        models = await self.llm.list_models()
        if not models:
            await self.channel.send(
                msg.chat_id, "No models installed yet. On your laptop run: ollama pull llama3.2:3b"
            )
            return
        lines = []
        for m in models:
            mark = "▶ " if m["name"] == self.model else "   "
            lines.append(f"{mark}{m['name']} ({m['size'] / 1e9:.1f} GB)")
        await self.channel.send(
            msg.chat_id, "Installed models:\n" + "\n".join(lines) + "\n\nSwitch with /use <name>"
        )

    async def _cmd_use(self, msg: Message) -> None:
        name = msg.args.strip()
        if not name:
            await self.channel.send(msg.chat_id, f"Current model: {self.model}\nUsage: /use <model>")
            return
        installed = {m["name"] for m in await self.llm.list_models()}
        if name not in installed and f"{name}:latest" in installed:
            name = f"{name}:latest"
        if name not in installed:
            await self.channel.send(
                msg.chat_id,
                f"⚠️ '{name}' is not installed. Send /models to see what you have.",
            )
            return
        self.model = name
        log.info("Model switched to %s", name)
        await self.channel.send(msg.chat_id, f"Now using {name}.")

    # ---------- chat ----------

    async def _safe_edit(self, chat_id: int, message_id: int, text: str) -> None:
        try:
            await self.channel.edit(chat_id, message_id, text)
        except Exception as e:  # a failed mid-stream edit is not worth crashing for
            log.debug("Edit skipped: %s", e)

    async def _reply(self, msg: Message) -> None:
        chat_id = msg.chat_id
        history = self.history.setdefault(chat_id, [])
        history.append({"role": "user", "content": msg.text})
        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history

        await self.channel.typing(chat_id)
        sent_id = None
        text = ""
        last_edit = 0.0
        stats = None

        try:
            async for chunk in self.llm.stream_chat(self.model, messages, self.num_ctx):
                text += chunk.text
                if chunk.done:
                    stats = chunk
                if not text.strip():
                    continue
                now = time.monotonic()
                if sent_id is None:
                    sent_id = await self.channel.send(chat_id, text[:TG_LIMIT])
                    last_edit = now
                elif now - last_edit >= EDIT_INTERVAL:
                    await self._safe_edit(chat_id, sent_id, text[:TG_LIMIT])
                    last_edit = now
        except LLMError as e:
            history.pop()  # forget the question that failed
            await self.channel.send(chat_id, f"⚠️ {e}")
            return

        if not text.strip():
            history.pop()
            await self.channel.send(chat_id, "⚠️ The model returned an empty reply. Try again.")
            return

        history.append({"role": "assistant", "content": text})

        # Final text: the first part replaces the streamed message, the rest follows.
        parts = [text[i : i + TG_LIMIT] for i in range(0, len(text), TG_LIMIT)]
        await self._safe_edit(chat_id, sent_id, parts[0])
        for extra in parts[1:]:
            await self.channel.send(chat_id, extra)

        if stats:
            log.info(
                "Reply done: model=%s prompt_tokens=%d reply_tokens=%d",
                self.model, stats.prompt_tokens, stats.reply_tokens,
            )