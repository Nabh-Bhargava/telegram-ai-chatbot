import html
import logging

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatAction, ParseMode
from telegram.error import BadRequest, Conflict, NetworkError
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from ..topic_errors import TopicGone
from ..topics import topics_active
from .base import Channel, Handler, Message

log = logging.getLogger(__name__)

TOPIC_NAME_LIMIT = 128  # Telegram's maximum topic name length


def _thread_kwargs(thread_id: int | None) -> dict:
    """Extra argument for Telegram calls: only added when a topic is given."""
    return {} if thread_id is None else {"message_thread_id": thread_id}


def _is_gone(err: BadRequest, thread_id: int | None) -> bool:
    """True when Telegram says the topic a message was sent to no longer exists."""
    text = str(err).lower()
    if thread_id is None:
        return False
    return "thread not found" in text or "topic_id_invalid" in text


class TelegramChannel(Channel):
    def __init__(self, token: str, topics_mode: str = "auto"):
        self.topics_mode = topics_mode
        self.topics_enabled = False  # decided at startup, see _after_start
        self.bot_username: str | None = None  # used for topic links
        self._app = Application.builder().token(token).post_init(self._after_start).build()

    async def _after_start(self, app: Application) -> None:
        """Runs once when the bot starts: read the bot's settings from Telegram."""
        me = await app.bot.get_me()
        self.bot_username = me.username
        threaded = bool(getattr(me, "has_topics_enabled", False))
        self.topics_enabled = topics_active(self.topics_mode, threaded)
        log.info(
            "Topics mode setting: %s. Threaded Mode in BotFather: %s. Topics active: %s",
            self.topics_mode,
            "on" if threaded else "off",
            "yes" if self.topics_enabled else "no",
        )
        if self.topics_mode == "on" and not threaded:
            log.warning(
                "TOPICS_MODE is on, but Threaded Mode is off in BotFather. "
                "Turn it on in BotFather (Bot Settings, Threads Settings) for topics to appear."
            )

    def run(self, handler: Handler) -> None:
        async def on_update(update: Update, context: ContextTypes.DEFAULT_TYPE):
            msg = update.effective_message
            user = update.effective_user
            if not msg or not msg.text or not user:
                return
            text = msg.text
            command, args = "", ""
            is_command = text.startswith("/")
            if is_command:
                head, _, args = text[1:].partition(" ")
                command = head.split("@")[0].lower()
                args = args.strip()
            thread_id = msg.message_thread_id if msg.is_topic_message else None
            await handler(
                Message(
                    user_id=user.id,
                    chat_id=msg.chat_id,
                    text=text,
                    is_command=is_command,
                    command=command,
                    args=args,
                    thread_id=thread_id,
                )
            )

        async def on_button(update: Update, context: ContextTypes.DEFAULT_TYPE):
            query = update.callback_query
            try:
                await query.answer()  # stops the button's loading spinner
            except BadRequest:
                pass  # tapped while the bot was busy, too old to answer
            if not query.data or not query.message:
                return
            sent_in = query.message
            thread_id = sent_in.message_thread_id if sent_in.is_topic_message else None
            await handler(
                Message(
                    user_id=query.from_user.id,
                    chat_id=sent_in.chat.id,
                    text="",
                    button=query.data,
                    thread_id=thread_id,
                )
            )

        self._app.add_handler(MessageHandler(filters.TEXT, on_update))
        self._app.add_handler(CallbackQueryHandler(on_button))
        self._app.add_error_handler(self._on_error)
        log.info("Telegram channel started. Press Ctrl+C to stop.")
        self._app.run_polling()

    @staticmethod
    def _html(text: str, footer: str) -> str:
        # Escape the model's text so characters like < and & can't break the formatting
        return f"{html.escape(text)}\n\n<i>{html.escape(footer)}</i>"

    async def send(
        self, chat_id: int, text: str, footer: str = "", thread_id: int | None = None
    ) -> int:
        extra = _thread_kwargs(thread_id)
        try:
            if footer:
                sent = await self._app.bot.send_message(
                    chat_id=chat_id,
                    text=self._html(text, footer),
                    parse_mode=ParseMode.HTML,
                    **extra,
                )
            else:
                sent = await self._app.bot.send_message(chat_id=chat_id, text=text, **extra)
        except BadRequest as e:
            if _is_gone(e, thread_id):
                raise TopicGone(thread_id) from e
            raise
        return sent.message_id

    async def send_choices(
        self, chat_id: int, text: str, choices: list[tuple[str, str]], thread_id: int | None = None
    ) -> int:
        keyboard = InlineKeyboardMarkup(
            [[InlineKeyboardButton(label, callback_data=data)] for label, data in choices]
        )
        try:
            sent = await self._app.bot.send_message(
                chat_id=chat_id, text=text, reply_markup=keyboard, **_thread_kwargs(thread_id)
            )
        except BadRequest as e:
            if _is_gone(e, thread_id):
                raise TopicGone(thread_id) from e
            raise
        return sent.message_id

    async def edit(self, chat_id: int, message_id: int, text: str, footer: str = "") -> None:
        # Telegram can't move an existing message, so edits don't take a thread id.
        try:
            if footer:
                await self._app.bot.edit_message_text(
                    chat_id=chat_id,
                    message_id=message_id,
                    text=self._html(text, footer),
                    parse_mode=ParseMode.HTML,
                )
            else:
                await self._app.bot.edit_message_text(
                    chat_id=chat_id, message_id=message_id, text=text
                )
        except BadRequest as e:
            if "not modified" not in str(e).lower():
                raise

    async def typing(self, chat_id: int, thread_id: int | None = None) -> None:
        try:
            await self._app.bot.send_chat_action(
                chat_id=chat_id, action=ChatAction.TYPING, **_thread_kwargs(thread_id)
            )
        except BadRequest as e:
            if _is_gone(e, thread_id):
                raise TopicGone(thread_id) from e
            raise

    async def check_topic(self, chat_id: int, thread_id: int, name: str) -> None:
        """Raise TopicGone if Telegram no longer has this topic. Otherwise rename the topic
        to `name` (nothing changes when the name already matches).
        Typing actions don't fail for deleted topics, so this call is the check."""
        try:
            await self._app.bot.edit_forum_topic(
                chat_id=chat_id, message_thread_id=thread_id, name=name[:TOPIC_NAME_LIMIT]
            )
        except BadRequest as e:
            text = str(e).lower()
            if "not modified" in text or "not_modified" in text:
                return  # the topic exists and already has this name
            if "topic_id_invalid" in text or "thread not found" in text:
                raise TopicGone(thread_id) from e
            raise

    async def create_topic(self, chat_id: int, name: str) -> int:
        topic = await self._app.bot.create_forum_topic(
            chat_id=chat_id, name=name[:TOPIC_NAME_LIMIT]
        )
        return topic.message_thread_id

    async def delete_topic(self, chat_id: int, thread_id: int) -> None:
        try:
            await self._app.bot.delete_forum_topic(
                chat_id=chat_id, message_thread_id=thread_id
            )
        except BadRequest as e:
            text = str(e).lower()
            if "not found" in text or "invalid" in text:
                # Already deleted (for example by hand in Telegram): nothing left to do.
                log.info("Topic %s was already gone: %s", thread_id, e)
                return
            raise

    async def rename_topic(self, chat_id: int, thread_id: int, name: str) -> None:
        try:
            await self._app.bot.edit_forum_topic(
                chat_id=chat_id, message_thread_id=thread_id, name=name[:TOPIC_NAME_LIMIT]
            )
        except BadRequest as e:
            text = str(e).lower()
            if "not modified" in text or "not_modified" in text:
                return  # Telegram already has this name
            if "not found" in text or "invalid" in text:
                # The topic was deleted by hand: nothing to rename.
                log.info("Topic %s is gone, so it was not renamed: %s", thread_id, e)
                return
            raise

    async def _on_error(self, update, context: ContextTypes.DEFAULT_TYPE):
        err = context.error
        if isinstance(err, Conflict):
            log.error("Another copy of this bot is running with the same token. Stop it.")
            return
        if isinstance(err, NetworkError):
            log.warning("Network problem with Telegram: %s. Retrying automatically.", err)
            return
        log.error("Unhandled error", exc_info=err)
        if isinstance(update, Update) and update.effective_message:
            await update.effective_message.reply_text(
                "Sorry, something went wrong. The error was saved to the log file."
            )