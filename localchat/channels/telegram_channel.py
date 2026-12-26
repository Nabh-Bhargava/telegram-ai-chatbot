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

from .base import Channel, Handler, Message

log = logging.getLogger(__name__)


class TelegramChannel(Channel):
    def __init__(self, token: str):
        self._app = Application.builder().token(token).build()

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
            await handler(
                Message(
                    user_id=user.id,
                    chat_id=msg.chat_id,
                    text=text,
                    is_command=is_command,
                    command=command,
                    args=args,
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
            await handler(
                Message(
                    user_id=query.from_user.id,
                    chat_id=query.message.chat.id,
                    text="",
                    button=query.data,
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

    async def send(self, chat_id: int, text: str, footer: str = "") -> int:
        if footer:
            sent = await self._app.bot.send_message(
                chat_id=chat_id, text=self._html(text, footer), parse_mode=ParseMode.HTML
            )
        else:
            sent = await self._app.bot.send_message(chat_id=chat_id, text=text)
        return sent.message_id

    async def send_choices(self, chat_id: int, text: str, choices: list[tuple[str, str]]) -> int:
        keyboard = InlineKeyboardMarkup(
            [[InlineKeyboardButton(label, callback_data=data)] for label, data in choices]
        )
        sent = await self._app.bot.send_message(chat_id=chat_id, text=text, reply_markup=keyboard)
        return sent.message_id

    async def edit(self, chat_id: int, message_id: int, text: str, footer: str = "") -> None:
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

    async def typing(self, chat_id: int) -> None:
        await self._app.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)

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