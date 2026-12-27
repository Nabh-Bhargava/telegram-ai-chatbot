"""Remember who owns this bot.

The owner is saved in data/owner.json, separate from the chat database,
so /forget all does not remove the owner.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "owner.json"


@dataclass
class OwnerInfo:
    user_id: int
    label: str


class Owner:
    def __init__(self, path: Path | None = None):
        # Looked up at call time, so tests can redirect DEFAULT_PATH.
        self.path = Path(path) if path is not None else DEFAULT_PATH

    def load(self) -> OwnerInfo | None:
        if not self.path.exists():
            return None
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return OwnerInfo(user_id=int(data["user_id"]), label=str(data["label"]))
        except (OSError, ValueError, KeyError, TypeError):
            log.warning("The owner file %s is unreadable, so the bot has no owner yet", self.path)
            return None

    def save(self, info: OwnerInfo) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {"user_id": info.user_id, "label": info.label}
        self.path.write_text(json.dumps(data), encoding="utf-8")