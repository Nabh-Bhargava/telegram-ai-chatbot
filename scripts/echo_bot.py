import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

import ollama
from dotenv import load_dotenv
from telegram import Update
from telegram.error import Conflict, NetworkError
from telegram.ext import Application, ContextTypes, MessageHandler, filters

load_dotenv()
TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
LOG_FILE = Path(__file__).resolve().parent.parent / "logs" / "bot.log"

log = logging.getLogger("echo_bot")


class RedactingFormatter(logging.Formatter):
    """Hides the bot token from every log line, including tracebacks."""

    def format(self, record):
        text = super().format(record)
        return text.replace(TOKEN, "<TOKEN>") if TOKEN else text


def setup_logging():
    LOG_FILE.parent.mkdir(exist_ok=True)
    formatter = RedactingFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    handlers = [
        logging.StreamHandler(),
        RotatingFileHandler(LOG_FILE, maxBytes=1_000_000, backupCount=3, encoding="utf-8"),
    ]
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for handler in handlers:
        handler.setFormatter(formatter)
        root.addHandler(handler)
    # httpx logs URLs that contain the token
    logging.getLogger("httpx").setLevel(logging.WARNING)


def check_ollama():
    try:
        names = [m.model for m in ollama.list().models]
        log.info("Ollama is running. Models: %s", ", ".join(names) or "none")
    except Exception as e:
        log.warning("Ollama is not reachable (%s). Start the Ollama app.", e)


async def echo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text
    log.info("Message received (%d chars)", len(text))
    if text.lower() == "crash":  # temporary, to test the error handler
        raise RuntimeError("Test crash")
    await update.message.reply_text(f"You said: {text}")


async def on_error(update, context: ContextTypes.DEFAULT_TYPE):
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


def main():
    setup_logging()
    if not TOKEN:
        raise SystemExit("TELEGRAM_BOT_TOKEN is missing. Add it to .env")
    check_ollama()
    app = Application.builder().token(TOKEN).build()
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, echo))
    app.add_error_handler(on_error)
    log.info("Bot started. Press Ctrl+C to stop.")
    app.run_polling()


if __name__ == "__main__":
    main()