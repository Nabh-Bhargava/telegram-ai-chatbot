import logging
import time

from .channels.base import Channel, Message
from .config import Config
from .context import FALLBACK_CTX, choose_num_ctx, get_total_ram
from .llm import LLMError, OllamaLLM
from .storage import Storage, Usage

log = logging.getLogger(__name__)

SYSTEM_PROMPT = "You are a helpful assistant. Keep answers clear and concise."
EDIT_INTERVAL = 1.5  # seconds between edits while streaming
TG_LIMIT = 3500  # Telegram allows 4096 characters per message; the rest is room for the footer

HELP_TEXT = (
    "Commands:\n"
    "/models - list installed models\n"
    "/use <model> - switch model, e.g. /use llama3.2:3b\n"
    "/reset - forget this conversation (totals are kept)\n"
    "/forget - delete everything, including totals\n"
    "/usage - show token usage\n"
    "/help - show this message\n\n"
    "Anything else you type is sent to the AI."
)


class ChatEngine:
    def __init__(self, channel: Channel, llm: OllamaLLM, config: Config, store: Storage):
        self.channel = channel
        self.llm = llm
        self.store = store
        self.model = config.default_model
        self.num_ctx_override = config.num_ctx_override
        self.num_ctx = config.num_ctx_override or FALLBACK_CTX
        self._ctx_model = None  # model the context size was last computed for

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
            "forget": self._cmd_forget,
            "usage": self._cmd_usage,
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
        self.store.reset_chat(msg.chat_id)  # history and summary go, totals stay
        await self.channel.send(msg.chat_id, "Done. I've forgotten this conversation.")

    async def _cmd_forget(self, msg: Message) -> None:
        if msg.args.strip().lower() != "confirm":
            await self.channel.send(
                msg.chat_id,
                "This permanently deletes the chat history, summary and usage totals.\n"
                "To continue, send: /forget confirm",
            )
            return
        self.store.forget_chat(msg.chat_id)
        await self.channel.send(msg.chat_id, "Everything has been deleted.")

    async def _cmd_usage(self, msg: Message) -> None:
        await self._update_ctx()
        u = self.store.get_usage(msg.chat_id)
        await self.channel.send(
            msg.chat_id,
            f"Model: {self.model}\n"
            f"Replies: {u.replies}\n"
            f"Prompt tokens: {u.prompt_tokens:,}\n"
            f"Reply tokens: {u.reply_tokens:,}\n"
            f"Total tokens: {u.prompt_tokens + u.reply_tokens:,}\n"
            f"Context now: {u.last_context:,} / {self.num_ctx:,} "
            f"({u.last_context * 100 // self.num_ctx}%)\n\n"
            "There is no limit. This is just for information.",
        )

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

    async def _update_ctx(self) -> None:
        if self._ctx_model == self.model:
            return
        if self.num_ctx_override:
            self.num_ctx = self.num_ctx_override
            self._ctx_model = self.model
            return
        try:
            sizes = {m["name"]: m["size"] for m in await self.llm.list_models()}
        except LLMError:
            return  # keep the current value; the chat will show the real error
        size = sizes.get(self.model, 0)
        ram = get_total_ram()
        self.num_ctx = choose_num_ctx(ram, size) if size else FALLBACK_CTX
        self._ctx_model = self.model
        log.info(
            "Context size set to %d for %s (model %.1f GB, RAM %.1f GB)",
            self.num_ctx, self.model, size / 1e9, ram / 1e9,
        )

    def _footer(self, stats, usage: Usage) -> str:
        return (
            f"{self.model} · {stats.reply_tokens:,} reply · "
            f"{usage.prompt_tokens + usage.reply_tokens:,} total used · "
            f"ctx {usage.last_context:,}/{self.num_ctx:,}"
        )

    async def _safe_edit(self, chat_id: int, message_id: int, text: str, footer: str = "") -> None:
        try:
            await self.channel.edit(chat_id, message_id, text, footer)
        except Exception as e:  # a failed mid-stream edit is not worth crashing for
            log.debug("Edit skipped: %s", e)

    async def _reply(self, msg: Message) -> None:
        await self._update_ctx()
        chat_id = msg.chat_id
        history = self.store.get_active_messages(chat_id)
        messages = (
            [{"role": "system", "content": SYSTEM_PROMPT}]
            + history
            + [{"role": "user", "content": msg.text}]
        )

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
            # nothing was saved, so the failed question is simply not in the history
            await self.channel.send(chat_id, f"⚠️ {e}")
            return

        if not text.strip():
            await self.channel.send(chat_id, "⚠️ The model returned an empty reply. Try again.")
            return

        # Save the exchange only after a successful reply.
        self.store.add_message(chat_id, "user", msg.text)
        self.store.add_message(chat_id, "assistant", text)

        footer = ""
        if stats:
            usage = self.store.get_usage(chat_id)
            usage.prompt_tokens += stats.prompt_tokens
            usage.reply_tokens += stats.reply_tokens
            usage.replies += 1
            usage.last_context = stats.prompt_tokens + stats.reply_tokens
            self.store.save_usage(chat_id, usage)
            footer = self._footer(stats, usage)
            log.info(
                "Reply done: model=%s prompt_tokens=%d reply_tokens=%d",
                self.model, stats.prompt_tokens, stats.reply_tokens,
            )

        # The footer goes on the last part of the reply.
        parts = [text[i : i + TG_LIMIT] for i in range(0, len(text), TG_LIMIT)]
        if len(parts) == 1:
            await self._safe_edit(chat_id, sent_id, parts[0], footer)
        else:
            await self._safe_edit(chat_id, sent_id, parts[0])
            for extra in parts[1:-1]:
                await self.channel.send(chat_id, extra)
            await self.channel.send(chat_id, parts[-1], footer)