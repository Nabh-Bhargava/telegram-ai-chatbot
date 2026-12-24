import logging
from logging.handlers import RotatingFileHandler

from .config import Config


class RedactingFormatter(logging.Formatter):
    """Replaces secrets (like the bot token) in every log line."""

    def __init__(self, fmt: str, secrets: list):
        super().__init__(fmt)
        self._secrets = [s for s in secrets if s]

    def format(self, record):
        text = super().format(record)
        for secret in self._secrets:
            text = text.replace(secret, "<SECRET>")
        return text


def setup_logging(config: Config) -> None:
    config.log_dir.mkdir(exist_ok=True)
    formatter = RedactingFormatter(
        "%(asctime)s %(levelname)s %(name)s: %(message)s",
        secrets=[config.telegram_token],
    )
    handlers = [
        logging.StreamHandler(),
        RotatingFileHandler(
            config.log_dir / "bot.log",
            maxBytes=1_000_000,
            backupCount=3,
            encoding="utf-8",
        ),
    ]
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(config.log_level)
    for handler in handlers:
        handler.setFormatter(formatter)
        root.addHandler(handler)
    # httpx logs URLs that contain the token
    logging.getLogger("httpx").setLevel(logging.WARNING)