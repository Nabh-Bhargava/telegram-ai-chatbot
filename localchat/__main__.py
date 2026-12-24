import logging

from .channels.telegram_channel import TelegramChannel
from .config import load_config
from .engine import ChatEngine
from .llm import OllamaLLM
from .logging_setup import setup_logging

log = logging.getLogger("localchat")


def main():
    config = load_config()
    setup_logging(config)
    if not config.telegram_token:
        raise SystemExit("TELEGRAM_BOT_TOKEN is missing. Add it to .env")

    channel = TelegramChannel(config.telegram_token)
    engine = ChatEngine(channel, OllamaLLM(), config)
    log.info("Starting with model %s, context %d", engine.model, engine.num_ctx)
    channel.run(engine.handle)


if __name__ == "__main__":
    main()