import logging

from .channels.telegram_channel import TelegramChannel
from .config import load_config
from .engine import ChatEngine
from .llm import OllamaLLM
from .logging_setup import setup_logging
from .storage import Storage

log = logging.getLogger("localchat")


def main():
    config = load_config()
    setup_logging(config)
    if not config.telegram_token:
        raise SystemExit("TELEGRAM_BOT_TOKEN is missing. Add it to .env")

    store = Storage(config.db_path, config.default_model)
    channel = TelegramChannel(config.telegram_token, topics_mode=config.topics_mode)
    engine = ChatEngine(channel, OllamaLLM(), config, store)
    log.info("Starting with default model %s, database %s", config.default_model, config.db_path)
    channel.run(engine.handle)


if __name__ == "__main__":
    main()