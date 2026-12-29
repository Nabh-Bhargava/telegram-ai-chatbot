import os
from dataclasses import dataclass
from pathlib import Path


from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


TOPICS_MODES = ("auto", "on", "off")


@dataclass(frozen=True)
class Config:
    telegram_token: str | None
    default_model: str
    num_ctx_override: int | None
    log_dir: Path
    db_path: Path
    log_level: str
    owner_id: int | None
    topics_mode: str = "auto"


def _int_or_none(name: str) -> int | None:
    value = os.getenv(name, "").strip()
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        raise SystemExit(f"{name} in .env must be a whole number, got: {value!r}")


def parse_topics_mode(value: str) -> str:
    """auto (default), on or off. Anything else stops the bot with a clear message."""
    mode = (value or "").strip().lower() or "auto"
    if mode not in TOPICS_MODES:
        raise SystemExit(f"TOPICS_MODE in .env must be auto, on or off, got: {value!r}")
    return mode


def load_config() -> Config:
    return Config(
        telegram_token=os.getenv("TELEGRAM_BOT_TOKEN") or None,
        default_model=os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
        num_ctx_override=_int_or_none("NUM_CTX"),
        log_dir=ROOT / "logs",
        db_path=ROOT / "data" / "chat.db",
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        owner_id=_int_or_none("OWNER_ID"),
        topics_mode=parse_topics_mode(os.getenv("TOPICS_MODE", "auto")),
    )