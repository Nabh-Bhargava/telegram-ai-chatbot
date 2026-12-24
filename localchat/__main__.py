import logging

from .channels.base import Message
from .channels.telegram_channel import TelegramChannel
from .config import load_config
from .logging_setup import setup_logging

log = logging.getLogger("localchat")


def main():
    config = load_config()
    setup_logging(config)
    if not config.telegram_token:
        raise SystemExit("TELEGRAM_BOT_TOKEN is missing. Add it to .env")

    channel = TelegramChannel(config.telegram_token)

    async def handler(msg: Message):
        log.info("Message from user %s (%d chars)", msg.user_id, len(msg.text))
        if msg.is_command:
            await channel.send(msg.chat_id, f"Command /{msg.command} (args: {msg.args!r})")
        else:
            await channel.send(msg.chat_id, f"You said: {msg.text}")

    channel.run(handler)


if __name__ == "__main__":
    main()