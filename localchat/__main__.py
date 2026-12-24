import logging

from .config import load_config
from .logging_setup import setup_logging


def main():
    config = load_config()
    setup_logging(config)
    log = logging.getLogger("localchat")
    log.info("Config loaded. Default model: %s", config.default_model)
    log.info("Token present: %s", bool(config.telegram_token))
    log.info("Context override: %s", config.num_ctx_override)


if __name__ == "__main__":
    main()