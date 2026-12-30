import asyncio
import logging
import threading
import time
from pathlib import Path
from . import hub, passkeys, pulling, recall, topics
from .channels.base import Channel, Message
from .config import Config
from .confirmations import TIMEOUT_SECONDS, Confirmations, Pending
from .context import FALLBACK_CTX, GB, choose_num_ctx, get_total_ram
from .conversations import ConversationError, chat_label, find_conversation, parse_rename
from .embeddings import EMBED_MODEL, embed
from .llm import LLMError, OllamaLLM
from .owner import Owner, OwnerInfo
from .storage import Conversation, Storage, Usage
from .summary import Summarizer
from .titles import TitleNamer
from .topic_errors import TopicGone
from .vector_index import index_pending

log = logging.getLogger(__name__)

SYSTEM_PROMPT = "You are a helpful assistant. Keep answers clear and concise."
EDIT_INTERVAL = 1.5  # seconds between edits while streaming
TG_LIMIT = 3500  # Telegram allows 4096 characters per message; the rest is room for the footer
CHATS_PER_PAGE = 20  # only how many buttons are shown at once, not a limit on chats
FALLBACK_AFTER = 3  # failed topic recoveries in a row before topic mode is switched off
EXPIRED = "That confirmation expired or was already used. Send /forget or /forget all again."
PRIVATE_TEXT = "This bot is private. Send /start followed by your passkey."

# Commands that also work outside a topic (in the main chat, or in an empty topic).
GLOBAL_COMMANDS = {"start", "help", "search", "pull", "models", "chats", "switch"}

GENERAL_HINT = (
    "Chats live in topics. Open a topic to talk to the AI. "
    "Commands like /help, /search and /pull work here."
)
CHAT_ONLY = "That command works inside one of your chat topics. Open a topic and try again."
TOPIC_FAILED = (
    "⚠️ I couldn't create a topic. Check that Threaded Mode is on in BotFather "
    "(Bot Settings, Threads Settings)."
)
TOPIC_DELETE_FAILED = (
    "\n⚠️ I couldn't delete its topic in Telegram. You can delete that topic by hand."
)
TOPIC_FALLBACK = (
    "⚠️ Topics are now off until the bot restarts. Telegram failed to make a topic "
    f"{FALLBACK_AFTER} times in a row, so messages now go to your active chat in the main chat. "
    "Check that Threaded Mode is on in BotFather (Bot Settings, Threads Settings), "
    "then restart the bot."
)
HELP_TEXT = (
    "Chats:\n"
    "/new [name] - start a new chat\n"
    "/chats - list chats, tap one to switch\n"
    "/switch <number or name> - switch chat\n"
    "/rename <name> - rename this chat\n"
    "/rename <number> | <name> - rename another chat\n"
    "/reset - empty this chat (totals are kept)\n"
    "/forget - delete this chat\n"
    "/forget all - delete all chats and totals\n\n"
    "Models:\n"
    "/search <words> - find models on Hugging Face\n"
    "/pull <owner/model> - download a model (size checked first)\n"
    "/models - list installed models\n"
    "/use <model> - change this chat's model\n\n"
    "Other:\n"
    "/usage - show token usage\n"
    "/help - show this message\n\n"
    "Anything else you type is sent to the AI."
)


def short(name: str, limit: int = 30) -> str:
    return name if len(name) <= limit else name[: limit - 1].rstrip() + "…"


def _moved(msg: Message, thread_id: int) -> Message:
    """The same message, pointed at a different topic."""
    return Message(
        user_id=msg.user_id,
        chat_id=msg.chat_id,
        text=msg.text,
        is_command=msg.is_command,
        command=msg.command,
        args=msg.args,
        button=msg.button,
        thread_id=thread_id,
    )


class ChatEngine:
    def __init__(
        self,
        channel: Channel,
        llm: OllamaLLM,
        config: Config,
        store: Storage,
        owner: Owner | None = None,
        public_key=None,
        embed_fn=None,
    ):
        self.channel = channel
        self.llm = llm
        self.store = store
        self.num_ctx_override = config.num_ctx_override
        self.num_ctx = config.num_ctx_override or FALLBACK_CTX
        self.embed_fn = embed_fn or embed  # tests pass a fake one
        self._ctx_model = None  # model the context size was last computed for
        self._shown_ids: list[int] = []  # order of the last /chats list
        self._confirmations = Confirmations()
        self._pulling = False  # True while a model download is running
        self._pull_task = None
        self._index_lock = threading.Lock()  # one indexing run at a time
        self._index_tasks: set = set()  # keeps background tasks from being dropped
        # Topic recovery: failures in a row, and whether topic mode was switched off.
        self._topic_streak = 0
        self._flat_fallback = False
        # When a title is saved, the chat's Telegram topic gets the same name.
        self.titles = TitleNamer(llm, store, on_named=self._sync_topic_name)
        self.summarizer = Summarizer(llm, store)
        # Owner lock state. public_key is None in normal use (loaded when needed).
        self.owner = owner or Owner()
        self._owner_info: OwnerInfo | None = self.owner.load()
        self._public_key = public_key

    async def handle(self, msg: Message) -> None:
        # Owner lock: this must stay first, before any processing.
        if self._owner_info is None:
            # No owner yet: the only thing allowed is /start with a valid passkey.
            if msg.is_command and msg.command == "start":
                await self._claim(msg)
            else:
                log.warning("Ignored a message from user id %d (no owner yet)", msg.user_id)
            return
        if msg.user_id != self._owner_info.user_id:
            log.warning("Ignored a message from user id %d (not the owner)", msg.user_id)
            return
        # The chat is decided once here, then passed on explicitly. None means no chat
        # (topic mode only: the main chat, or an empty topic not linked to a chat yet).
        conv = self._current_conversation(msg)
        try:
            await self._dispatch(msg, conv)
        except TopicGone:
            await self._retry_in_new_topic(msg, conv)

    async def _dispatch(self, msg: Message, conv: Conversation | None) -> None:
        """Send one message to the right handler. Used for the first try and for a retry."""
        if msg.button:
            await self._button(msg, conv)
        elif msg.is_command:
            await self._command(msg, conv)
        elif conv is None and msg.thread_id is None:
            # Main chat in topic mode: chats are started with /new, not by typing here.
            await self._no_chat(msg, GENERAL_HINT)
        elif conv is None:
            # An empty topic (for example from Telegram's New Thread) becomes a chat now.
            conv = self._adopt_topic(msg)
            await self._reply(msg, conv)
        else:
            await self._reply(msg, conv)

    def _topics_on(self) -> bool:
        """True when this bot is running in topic mode (decided at startup by the channel,
        and switched off for the rest of the run after repeated topic failures)."""
        if self._flat_fallback:
            return False
        return bool(getattr(self.channel, "topics_enabled", False))

    def _current_conversation(self, msg: Message) -> Conversation | None:
        """Which chat this message belongs to.
        Flat mode: the active chat. Topic mode: the chat linked to the message's topic,
        or None. Topic mode never falls back to the active chat."""
        if not self._topics_on():
            return self.store.active_conversation()
        conv_id = topics.route(
            topics.build_map(self.store.list_topics()), msg.chat_id, msg.thread_id
        )
        if conv_id is None:
            return None
        return self.store.get_conversation(conv_id)

    def _thread_kw(self, thread_id: int | None) -> dict:
        """Extra argument that keeps a reply in the same topic. Empty in flat mode,
        so flat-mode calls look exactly as they did before topics."""
        if thread_id is None or not self._topics_on():
            return {}
        return {"thread_id": thread_id}

    def _where(self, msg: Message) -> dict:
        return self._thread_kw(msg.thread_id)

    async def _no_chat(self, msg: Message, text: str) -> None:
        await self.channel.send(msg.chat_id, text, **self._where(msg))

    # ---------- topic recovery ----------

    def _mark_stale(self, conv_id: int) -> None:
        """Record that a chat's topic is missing. /chats shows this."""
        link = self.store.get_topic(conv_id)
        fails = (link.fail_count if link else 0) + 1
        self.store.set_topic_state(conv_id, stale=True, fail_count=fails)

    async def _recover_topic(self, chat_id: int, conv: Conversation) -> int | None:
        """Topic mode: the chat's topic is gone. Make a new one with the chat's name and
        point the chat at it. Returns the new topic id, or None if Telegram refused."""
        self._mark_stale(conv.id)
        log.warning("The topic for chat %d is gone. Making a new one.", conv.id)
        try:
            thread_id = await self.channel.create_topic(chat_id, conv.name)
        except Exception:
            log.exception("Could not make a new topic for chat %d", conv.id)
            self._topic_streak += 1
            if self._topic_streak >= FALLBACK_AFTER and not self._flat_fallback:
                self._flat_fallback = True
                log.warning(
                    "Topic mode is off until restart: %d topic failures in a row",
                    self._topic_streak,
                )
                await self.channel.send(chat_id, TOPIC_FALLBACK)
            return None
        self._topic_streak = 0
        self.store.relink_topic(conv.id, thread_id)
        log.info("Chat %d now uses new topic %d", conv.id, thread_id)
        await self.channel.send(
            chat_id, f"The topic for \"{conv.name}\" was missing, so I made a new one."
        )
        return thread_id

    async def _retry_in_new_topic(self, msg: Message, conv: Conversation | None) -> None:
        """A message reached a topic that is gone. Make a new topic, then answer there."""
        if conv is None:
            log.warning("A message reached a topic that no longer exists, and has no chat")
            return
        thread_id = await self._recover_topic(msg.chat_id, conv)
        if thread_id is None:
            await self.channel.send(
                msg.chat_id,
                f"⚠️ The topic for \"{conv.name}\" is gone, and I couldn't make a new one. "
                "Check that Threaded Mode is on in BotFather. Use /chats to see which "
                "chats need a topic.",
            )
            return
        try:
            await self._dispatch(_moved(msg, thread_id), conv)
        except TopicGone:
            log.warning("The new topic for chat %d is also missing; giving up", conv.id)

    async def _topic_ready(self, chat_id: int, conv: Conversation) -> bool:
        """Topic mode: check that the chat's topic still exists, and make a new one if not.
        The check renames the topic to the chat's current name, which changes nothing when
        the names already match. Telegram answers Topic_id_invalid for a deleted topic."""
        link = self.store.get_topic(conv.id)
        if link is None:
            return False
        try:
            await self.channel.check_topic(chat_id, link.message_thread_id, conv.name)
        except TopicGone:
            return await self._recover_topic(chat_id, conv) is not None
        if link.stale:
            self.store.set_topic_state(conv.id, stale=False, fail_count=0)
        return True

    # ---------- owner claim (passkeys) ----------

    async def _claim(self, msg: Message) -> None:
        passkey = msg.args.strip()
        if not passkey:
            await self.channel.send(msg.chat_id, PRIVATE_TEXT)
            return
        public_key = self._public_key or passkeys.load_public_key()
        try:
            label = passkeys.verify_passkey(passkey, public_key)
        except passkeys.PasskeyError as e:
            # Never log the passkey itself, only who tried.
            log.warning("Rejected a passkey from user id %d", msg.user_id)
            await self.channel.send(msg.chat_id, f"⚠️ {e} Check it and send /start <passkey> again.")
            return
        self._owner_info = OwnerInfo(user_id=msg.user_id, label=label)
        self.owner.save(self._owner_info)
        log.info("Owner claimed by %s (user id %d)", label, msg.user_id)
        await self.channel.send(
            msg.chat_id, f"Welcome, {label}! You now own this bot.\n\n{HELP_TEXT}"
        )

    # ---------- commands and buttons ----------

    async def _command(self, msg: Message, conv: Conversation | None) -> None:
        handlers = {
            "start": self._cmd_start,
            "help": self._cmd_help,
            "new": self._cmd_new,
            "chats": self._cmd_chats,
            "switch": self._cmd_switch,
            "rename": self._cmd_rename,
            "reset": self._cmd_reset,
            "forget": self._cmd_forget,
            "usage": self._cmd_usage,
            "models": self._cmd_models,
            "use": self._cmd_use,
            "search": self._cmd_search,
            "pull": self._cmd_pull,
        }
        handler = handlers.get(msg.command)
        if handler is None:
            await self.channel.send(
                msg.chat_id,
                f"Unknown command /{msg.command}. Send /help to see what I can do.",
                **self._where(msg),
            )
            return
        # In topic mode /new works without a chat: it is how new chats are started there.
        new_in_topics = self._topics_on() and msg.command == "new"
        # /forget all works from the main chat too, since it deletes everything.
        forget_all = msg.command == "forget" and msg.args.lower().split()[:1] == ["all"]
        if (
            conv is None
            and msg.command not in GLOBAL_COMMANDS
            and not new_in_topics
            and not forget_all
        ):
            await self._no_chat(msg, CHAT_ONLY)
            return
        try:
            await handler(msg, conv)
        except (ConversationError, LLMError) as e:
            await self.channel.send(msg.chat_id, f"⚠️ {e}", **self._where(msg))

    async def _button(self, msg: Message, conv: Conversation | None) -> None:
        action, _, value = msg.button.partition(":")
        if not value.isdecimal():
            return
        if conv is None and action not in ("confirm", "cancel"):
            await self._no_chat(msg, CHAT_ONLY)
            return
        if action == "switch":
            target = self.store.get_conversation(int(value))
            if target is None:
                await self.channel.send(msg.chat_id, "⚠️ That chat no longer exists. See /chats.")
                return
            await self._switch_to(msg.chat_id, target)
        elif action == "page":
            await self._show_chats(msg.chat_id, conv.id, int(value))
        elif action in ("confirm", "cancel"):
            pending = self._confirmations.take(msg.chat_id, time.monotonic(), token=int(value))
            if pending is None:
                await self.channel.send(msg.chat_id, EXPIRED)
            elif action == "cancel":
                await self.channel.send(msg.chat_id, "Cancelled. Nothing was deleted.")
            else:
                await self._delete(msg.chat_id, pending)

    async def _cmd_start(self, msg: Message, conv: Conversation | None) -> None:
        if conv is None:
            await self.channel.send(msg.chat_id, HELP_TEXT, **self._where(msg))
            return
        await self.channel.send(
            msg.chat_id,
            f"Hi! I'm a chatbot running on your own laptop.\n"
            f"Current chat: {conv.name}\nModel: {conv.model}\n\n{HELP_TEXT}",
            **self._where(msg),
        )

    async def _cmd_help(self, msg: Message, conv: Conversation | None) -> None:
        await self.channel.send(msg.chat_id, HELP_TEXT, **self._where(msg))

    async def _cmd_new(self, msg: Message, conv: Conversation | None) -> None:
        name = " ".join(msg.args.split())
        if self._topics_on():
            if conv is None and msg.thread_id is not None:
                # /new inside an empty topic names that topic instead of making another one.
                new = self._adopt_topic(msg, name)
                await self.channel.send(
                    msg.chat_id,
                    f"Started a new chat: {new.name}\nSend a message here to talk to the AI.",
                    thread_id=msg.thread_id,
                )
                return
            await self._new_topic_chat(msg, name)
            return
        new = self.store.create_conversation(name=name or None, model=conv.model)
        await self.channel.send(msg.chat_id, f"Started a new chat: {new.name}", **self._where(msg))

    def _adopt_topic(self, msg: Message, name: str = "") -> Conversation:
        """Topic mode: an empty topic becomes a chat. Used when someone types in, or uses
        /new in, a topic that is not linked to any chat yet (for example one made with
        Telegram's New Thread). Nothing here awaits, so two messages can't race."""
        model = self.store.active_conversation().model
        new = self.store.create_conversation(name=name or None, model=model)
        self.store.link_topic(new.id, msg.chat_id, msg.thread_id)
        log.info("Linked topic %d to new chat %d", msg.thread_id, new.id)
        return new

    async def _new_topic_chat(self, msg: Message, name: str) -> None:
        """Topic mode: create a chat, create a Telegram topic for it, and link the two."""
        where = self._where(msg)
        # Only the model is copied from the active chat. Routing never uses the active chat.
        model = self.store.active_conversation().model
        new = self.store.create_conversation(name=name or None, model=model)
        try:
            thread_id = await self.channel.create_topic(msg.chat_id, new.name)
        except Exception:
            log.exception("Could not create a topic for chat %d", new.id)
            self.store.delete_conversation(new.id)  # no topic, so no chat either
            await self.channel.send(msg.chat_id, TOPIC_FAILED, **where)
            return
        self.store.link_topic(new.id, msg.chat_id, thread_id)
        log.info("Created chat %d in topic %d", new.id, thread_id)
        await self.channel.send(
            msg.chat_id,
            f"Started a new chat: {new.name}\nSend a message here to talk to the AI.",
            thread_id=thread_id,
        )
        await self.channel.send(
            msg.chat_id, f"Created \"{new.name}\". It is in your topic list.", **where
        )

    def _listed(self) -> list[Conversation]:
        """Chats in the order last shown, so numbers stay the same."""
        convs = self.store.list_conversations()
        by_id = {c.id: c for c in convs}
        shown = [by_id.pop(i) for i in self._shown_ids if i in by_id]
        return shown + list(by_id.values())

    def _topic_url(self, link) -> str | None:
        """Link that opens a topic: https://t.me/<bot username>/<topic id>."""
        username = getattr(self.channel, "bot_username", None)
        if not username:
            return None
        return f"https://t.me/{username}/{link.message_thread_id}"

    async def _list_topic_chats(self, msg: Message, active_id: int | None) -> None:
        """Topic mode: list chats that have a topic, each as a link that opens it."""
        links = {link.conversation_id: link for link in self.store.list_topics()}
        convs = [c for c in self._listed() if c.id in links][:CHATS_PER_PAGE]
        self._shown_ids = [c.id for c in convs]
        if not convs:
            await self.channel.send(
                msg.chat_id, "No chats with a topic yet. Send /new Name to start one.",
                **self._where(msg),
            )
            return
        lines = []
        for number, conv in enumerate(convs, start=1):
            mark = "▶ " if conv.id == active_id else ""
            link = links[conv.id]
            if link.stale:
                state = f"topic missing, send /switch {number} to fix it"
            else:
                state = self._topic_url(link) or "open its topic in your sidebar"
            lines.append(f"{number}. {mark}{conv.name}: {state}")
        await self.channel.send(
            msg.chat_id,
            "Your chats (tap a link to open its topic):\n\n" + "\n".join(lines),
            **self._where(msg),
        )

    async def _show_chats(
        self, chat_id: int, active_id: int, start: int = 0, thread_id: int | None = None
    ) -> None:
        if start == 0:
            self._shown_ids = [c.id for c in self.store.list_conversations()]
        convs = self._listed()
        now = time.time()
        end = start + CHATS_PER_PAGE
        choices = [
            (chat_label(number, conv, active_id, now), f"switch:{conv.id}")
            for number, conv in enumerate(convs[start:end], start=start + 1)
        ]
        if end < len(convs):
            choices.append(("Older chats ▸", f"page:{end}"))
        await self.channel.send_choices(
            chat_id, "Your chats (tap to switch):", choices, **self._thread_kw(thread_id)
        )

    async def _cmd_chats(self, msg: Message, conv: Conversation | None) -> None:
        if self._topics_on():
            await self._list_topic_chats(msg, conv.id if conv else None)
            return
        await self._show_chats(msg.chat_id, conv.id, thread_id=msg.thread_id)

    async def _switch_to(self, chat_id: int, conv: Conversation) -> None:
        self.store.set_active(conv.id)
        count = self.store.message_count(conv.id)
        await self.channel.send(chat_id, f"Switched to: {conv.name}\n{count} messages · {conv.model}")

    async def _cmd_switch(self, msg: Message, conv: Conversation | None) -> None:
        target = find_conversation(msg.args, self._listed())
        if self._topics_on():
            # Topics replace switching: /switch sends the link to that chat's topic.
            link = self.store.get_topic(target.id)
            if link is None:
                await self.channel.send(
                    msg.chat_id,
                    f"\"{target.name}\" has no topic, so there is nothing to open. "
                    "Send /new Name to start a chat with a topic.",
                    **self._where(msg),
                )
                return
            # Check the topic is still there (and fix it if not) before sending the link.
            if not await self._topic_ready(msg.chat_id, target):
                await self.channel.send(
                    msg.chat_id,
                    f"I couldn't open a topic for \"{target.name}\". Check that Threaded Mode "
                    "is on in BotFather, then try again.",
                    **self._where(msg),
                )
                return
            link = self.store.get_topic(target.id)
            url = self._topic_url(link) or f"open the topic named \"{target.name}\" in your sidebar"
            await self.channel.send(
                msg.chat_id, f"Open \"{target.name}\" here: {url}", **self._where(msg)
            )
            return
        await self._switch_to(msg.chat_id, target)

    async def _cmd_rename(self, msg: Message, conv: Conversation) -> None:
        number, name = parse_rename(msg.args)
        if number is None:
            target = conv
        else:
            convs = self._listed()
            if number > len(convs):
                raise ConversationError(f"There's no chat number {number}. See /chats.")
            target = convs[number - 1]
        self.store.rename_conversation(target.id, name)
        await self._sync_topic_name(target.id, name)
        await self.channel.send(
            msg.chat_id, f"Renamed \"{target.name}\" to \"{name}\".", **self._where(msg)
        )

    async def _cmd_reset(self, msg: Message, conv: Conversation) -> None:
        await self.titles.stop()
        self.store.reset_conversation(conv.id)  # also clears the summary
        await self.channel.send(
            msg.chat_id, f"Done. \"{conv.name}\" is now empty.", **self._where(msg)
        )

    # ---------- delete ----------

    async def _cmd_forget(self, msg: Message, conv: Conversation | None) -> None:
        words = msg.args.lower().split()
        if words in (["confirm"], ["all", "confirm"]):
            pending = self._confirmations.take(
                msg.chat_id, time.monotonic(), is_all=words[0] == "all"
            )
            if pending is None:
                await self.channel.send(msg.chat_id, EXPIRED, **self._where(msg))
            else:
                await self._delete(msg.chat_id, pending)
            return
        topic_mode = self._topics_on()
        if not words:
            target = conv.id
            if topic_mode:
                warning = f"Permanently delete the chat \"{conv.name}\", its messages and its topic?"
            else:
                warning = f"Permanently delete the chat \"{conv.name}\" and its messages?"
        elif words == ["all"]:
            target = None
            if topic_mode:
                warning = "Permanently delete ALL chats, their topics, summaries and usage totals?"
            else:
                warning = "Permanently delete ALL chats, summaries and usage totals?"
        else:
            raise ConversationError("Use /forget or /forget all")
        pending = self._confirmations.ask(msg.chat_id, target, time.monotonic())
        await self.channel.send_choices(
            msg.chat_id,
            f"{warning}\nThis expires in {TIMEOUT_SECONDS} seconds.",
            [("Delete", f"confirm:{pending.token}"), ("Cancel", f"cancel:{pending.token}")],
            **self._where(msg),
        )

    async def _remove_topic(self, link) -> bool:
        """Topic mode: delete the Telegram topic for a chat. Returns False if Telegram refused.
        The chat is still removed locally either way, so a failure never leaves half a delete."""
        try:
            await self.channel.delete_topic(link.chat_id, link.message_thread_id)
            return True
        except Exception:
            log.exception("Could not delete topic %d", link.message_thread_id)
            return False

    async def _sync_topic_name(self, conv_id: int, name: str) -> None:
        """Topic mode: give the chat's Telegram topic the same name as the chat.
        Never raises: a failed rename must not break the chat."""
        if not self._topics_on():
            return
        link = self.store.get_topic(conv_id)
        if link is None:
            return
        try:
            await self.channel.rename_topic(link.chat_id, link.message_thread_id, name)
        except Exception:
            log.exception("Could not rename topic %d", link.message_thread_id)

    async def _delete(self, chat_id: int, pending: Pending) -> None:
        await self.titles.stop()
        # Results are sent to the main chat (no topic): the topic being deleted can't hold them.
        if pending.is_all:
            topic_failures = 0
            if self._topics_on():
                for link in self.store.list_topics():
                    if not await self._remove_topic(link):
                        topic_failures += 1
            self.store.forget_all()
            # database backups also contain old messages
            for backup in self.store.path.parent.glob(self.store.path.name + ".bak*"):
                backup.unlink(missing_ok=True)
            self._shown_ids = []
            text = "Everything has been deleted."
            if topic_failures:
                text += (
                    f"\n⚠️ {topic_failures} topic(s) couldn't be deleted in Telegram. "
                    "You can delete them by hand."
                )
            await self.channel.send(chat_id, text)
            return
        conv = self.store.get_conversation(pending.conversation_id)
        if conv is None:
            await self.channel.send(chat_id, "⚠️ That chat no longer exists.")
            return
        topic_ok = True
        if self._topics_on():
            link = self.store.get_topic(conv.id)
            if link is not None:
                topic_ok = await self._remove_topic(link)
        now_active = self.store.delete_conversation(conv.id)
        if self._topics_on():
            text = f"Deleted \"{conv.name}\" and its topic."
            if not topic_ok:
                text += TOPIC_DELETE_FAILED
        else:
            text = f"Deleted \"{conv.name}\". You are now in \"{now_active.name}\"."
        await self.channel.send(chat_id, text)

    # ---------- info and models ----------

    async def _cmd_usage(self, msg: Message, conv: Conversation) -> None:
        await self._update_ctx(conv.model)
        u = self.store.get_usage(conv.id)
        total = self.store.get_lifetime_usage()
        await self.channel.send(
            msg.chat_id,
            f"This chat: {conv.name}\n"
            f"Model: {conv.model}\n"
            f"Replies: {u.replies}\n"
            f"Tokens: {u.prompt_tokens + u.reply_tokens:,} "
            f"({u.prompt_tokens:,} prompt, {u.reply_tokens:,} reply)\n"
            f"Context now: {u.last_context:,} / {self.num_ctx:,} "
            f"({u.last_context * 100 // self.num_ctx}%)\n\n"
            f"All chats:\n"
            f"Replies: {total.replies}\n"
            f"Tokens: {total.prompt_tokens + total.reply_tokens:,}\n\n"
            "There is no limit. This is just for information.",
            **self._where(msg),
        )

    async def _cmd_models(self, msg: Message, conv: Conversation | None) -> None:
        models = await self.llm.list_models()
        if not models:
            await self.channel.send(
                msg.chat_id,
                "No models installed yet. On your laptop run: ollama pull llama3.2:3b",
                **self._where(msg),
            )
            return
        current = conv.model if conv else None
        lines = []
        for m in models:
            mark = "▶ " if m["name"] == current else "   "
            lines.append(f"{mark}{m['name']} ({m['size'] / 1e9:.1f} GB)")
        await self.channel.send(
            msg.chat_id,
            "Installed models:\n" + "\n".join(lines) + "\n\nSwitch with /use <name>",
            **self._where(msg),
        )

    async def _cmd_use(self, msg: Message, conv: Conversation) -> None:
        name = msg.args.strip()
        if not name:
            await self.channel.send(
                msg.chat_id, f"Current model: {conv.model}\nUsage: /use <model>", **self._where(msg)
            )
            return
        installed = {m["name"] for m in await self.llm.list_models()}
        if name not in installed and f"{name}:latest" in installed:
            name = f"{name}:latest"
        if name not in installed:
            await self.channel.send(
                msg.chat_id,
                f"⚠️ '{name}' is not installed. Send /models to see what you have.",
                **self._where(msg),
            )
            return
        self.store.set_model(conv.id, name)
        log.info("Model for conversation %d set to %s", conv.id, name)
        await self.channel.send(msg.chat_id, f"This chat now uses {name}.", **self._where(msg))

    # ---------- Hugging Face: search and pull ----------

    async def _cmd_search(self, msg: Message, conv: Conversation | None) -> None:
        query = " ".join(msg.args.split())
        if not query:
            raise ConversationError("Use /search <words>, for example: /search llama 3.2 3b")
        try:
            # the lookup is a blocking network call, so run it in a worker thread
            results = await asyncio.to_thread(hub.search_models, query)
        except hub.HubError as e:
            await self.channel.send(msg.chat_id, f"⚠️ {e}", **self._where(msg))
            return
        await self.channel.send(msg.chat_id, hub.format_results(results), **self._where(msg))

    async def _cmd_pull(self, msg: Message, conv: Conversation | None) -> None:
        target = msg.args.strip()
        if not target:
            raise ConversationError(
                "Use /pull owner/model-name, for example: /pull bartowski/Llama-3.2-3B-Instruct-GGUF"
            )
        where = self._where(msg)
        if self._pulling:
            await self.channel.send(
                msg.chat_id,
                "A download is already running. Wait for it to finish, then try again.",
                **where,
            )
            return
        self._pulling = True
        try:
            plan = await asyncio.to_thread(pulling.plan_download, target, get_total_ram())
            progress_id = await self.channel.send(
                msg.chat_id,
                f"Downloading {plan.repo_id} ({plan.size_bytes / GB:.1f} GB).\nProgress: 0%",
                **where,
            )
        except pulling.PullError as e:
            self._pulling = False
            await self.channel.send(msg.chat_id, f"⚠️ {e}", **where)
            return
        except BaseException:
            self._pulling = False
            raise
        # The download continues in the background; chats keep working meanwhile.
        self._pull_task = asyncio.create_task(
            self._run_pull(msg.chat_id, plan, progress_id, where)
        )

    async def _run_pull(
        self, chat_id: int, plan: pulling.Plan, progress_id: int, where: dict | None = None
    ) -> None:
        extra = where or {}
        loop = asyncio.get_running_loop()

        def on_progress(percent: int) -> None:
            # Called from the download thread, so hand the edit back to the event loop.
            asyncio.run_coroutine_threadsafe(
                self._safe_edit(
                    chat_id,
                    progress_id,
                    f"Downloading {plan.repo_id} ({plan.size_bytes / GB:.1f} GB).\n"
                    f"Progress: {percent}%",
                ),
                loop,
            )

        try:
            await asyncio.to_thread(pulling.pull_model, plan.ollama_name, on_progress)
        except pulling.PullError as e:
            await self.channel.send(chat_id, f"⚠️ {e}", **extra)
        except Exception:
            log.exception("Download failed for %s", plan.ollama_name)
            await self.channel.send(
                chat_id, "⚠️ The download failed. The error was saved to the log file.", **extra
            )
        else:
            log.info("Downloaded model %s", plan.ollama_name)
            await self._safe_edit(chat_id, progress_id, f"Downloaded {plan.repo_id}.")
            await self.channel.send(
                chat_id,
                f"Ready. Send /models to see it, then /use {plan.ollama_name} "
                "to switch this chat to it.",
                **extra,
            )
        finally:
            self._pulling = False

    # ---------- chat ----------

    async def _update_ctx(self, model: str) -> None:
        if self._ctx_model == model:
            return
        if self.num_ctx_override:
            self.num_ctx = self.num_ctx_override
            self._ctx_model = model
            return
        try:
            sizes = {m["name"]: m["size"] for m in await self.llm.list_models()}
        except LLMError:
            return  # keep the current value; the chat will show the real error
        size = sizes.get(model, 0)
        ram = get_total_ram()
        self.num_ctx = choose_num_ctx(ram, size) if size else FALLBACK_CTX
        self._ctx_model = model
        log.info(
            "Context size set to %d for %s (model %.1f GB, RAM %.1f GB)",
            self.num_ctx, model, size / 1e9, ram / 1e9,
        )

    def _footer(self, conv: Conversation, stats, usage: Usage) -> str:
        total = self.store.get_lifetime_usage()
        return (
            f"{short(conv.name)} · {conv.model} · {stats.reply_tokens:,} reply · "
            f"{total.prompt_tokens + total.reply_tokens:,} total used · "
            f"ctx {usage.last_context:,}/{self.num_ctx:,}"
        )

    async def _safe_edit(self, chat_id: int, message_id: int, text: str, footer: str = "") -> None:
        try:
            await self.channel.edit(chat_id, message_id, text, footer)
        except Exception as e:  # a failed mid-stream edit is not worth crashing for
            log.debug("Edit skipped: %s", e)

    async def _recall(self, conv: Conversation, question: str) -> str | None:
        """Older messages that match the new question, ready for the prompt.
        Only summarized messages are searched; the rest are already in the prompt.
        Never raises: if search fails, the reply simply goes ahead without it."""
        try:
            if not recall.summarized_messages(self.store.path, conv.id):
                return None
            vectors = await asyncio.to_thread(self.embed_fn, [question])
            found = recall.find_relevant(self.store, conv.id, vectors[0], EMBED_MODEL)
        except Exception as e:
            log.warning("Skipped looking up older messages: %s", e)
            return None
        if not found:
            return None
        log.info("Added %d older messages to the prompt", len(found))
        return recall.format_recall(found)

    def _start_indexing(self, conv_id: int, model: str) -> None:
        """Embed the new messages in a background thread, after the reply is sent."""
        task = asyncio.create_task(asyncio.to_thread(self._index_worker, conv_id, model))
        self._index_tasks.add(task)
        task.add_done_callback(self._index_tasks.discard)

    def _index_worker(self, conv_id: int, model: str) -> None:
        # Runs in a worker thread. SQLite connections can't be shared between threads,
        # so this opens its own connection to the same database file.
        with self._index_lock:
            try:
                store = Storage(self.store.path, model)
                count = index_pending(store, conv_id, embed_fn=self.embed_fn)
                if count:
                    log.info("Indexed %d new messages for conversation %d", count, conv_id)
            except Exception:
                log.exception("Indexing failed; it will be tried again after the next reply")

    async def _reply(self, msg: Message, conv: Conversation) -> None:
        await self.titles.stop()  # your message always wins over a title
        await self._update_ctx(conv.model)
        chat_id = msg.chat_id
        where = self._where(msg)
        # Fold old messages into the summary first, if the chat is nearly full.
        await self.channel.typing(chat_id, **where)
        warning = await self.summarizer.fold_if_full(conv, self.num_ctx, SYSTEM_PROMPT, msg.text)
        if warning:
            await self.channel.send(chat_id, f"⚠️ {warning}", **where)
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        summary = self.store.get_summary(conv.id)
        if summary:
            messages.append({
                "role": "system",
                "content": f"Summary of the earlier part of this chat:\n{summary}",
            })
        recalled = await self._recall(conv, msg.text)
        if recalled:
            messages.append({"role": "system", "content": recalled})
        messages += self.store.get_active_messages(conv.id)
        messages.append({"role": "user", "content": msg.text})
        await self.channel.typing(chat_id, **where)
        sent_id = None
        text = ""
        last_edit = 0.0
        stats = None
        try:
            async for chunk in self.llm.stream_chat(conv.model, messages, self.num_ctx):
                text += chunk.text
                if chunk.done:
                    stats = chunk
                if not text.strip():
                    continue
                now = time.monotonic()
                if sent_id is None:
                    sent_id = await self.channel.send(chat_id, text[:TG_LIMIT], **where)
                    last_edit = now
                elif now - last_edit >= EDIT_INTERVAL:
                    await self._safe_edit(chat_id, sent_id, text[:TG_LIMIT])
                    last_edit = now
        except LLMError as e:
            # nothing was saved, so the failed question is simply not in the history
            await self.channel.send(chat_id, f"⚠️ {e}", **where)
            return
        if not text.strip():
            await self.channel.send(
                chat_id, "⚠️ The model returned an empty reply. Try again.", **where
            )
            return
        # Save the exchange only after a successful reply.
        self.store.add_message(conv.id, "user", msg.text)
        self.store.add_message(conv.id, "assistant", text)
        footer = ""
        if stats:
            usage = self.store.record_usage(
                conv.id,
                stats.prompt_tokens,
                stats.reply_tokens,
                context=stats.prompt_tokens + stats.reply_tokens,
            )
            footer = self._footer(conv, stats, usage)
            log.info(
                "Reply done: conversation=%d model=%s prompt_tokens=%d reply_tokens=%d",
                conv.id, conv.model, stats.prompt_tokens, stats.reply_tokens,
            )
        # The footer goes on the last part of the reply.
        parts = [text[i : i + TG_LIMIT] for i in range(0, len(text), TG_LIMIT)]
        if len(parts) == 1:
            await self._safe_edit(chat_id, sent_id, parts[0], footer)
        else:
            await self._safe_edit(chat_id, sent_id, parts[0])
            sent_parts = 1
            try:
                for extra in parts[1:-1]:
                    await self.channel.send(chat_id, extra, **where)
                    sent_parts += 1
                await self.channel.send(chat_id, parts[-1], footer, **where)
            except TopicGone:
                # The exchange is already saved, so the reply must not run again.
                # Send the rest to the main chat instead.
                log.warning("The topic went missing during a long reply; sending the rest to the main chat")
                self._mark_stale(conv.id)
                rest = "".join(parts[sent_parts:])
                await self.channel.send(
                    chat_id,
                    "The topic for this chat went missing during the reply. The rest is here:\n\n"
                    + rest,
                    footer,
                )
        self._start_indexing(conv.id, conv.model)  # background: new messages get vectors
        self.titles.start(conv.id, self.num_ctx)  # runs after the reply is sent