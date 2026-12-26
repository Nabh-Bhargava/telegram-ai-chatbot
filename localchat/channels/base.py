from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Awaitable, Callable


@dataclass(frozen=True)
class Message:
    """A message or button press from a user, in a channel-independent form."""

    user_id: int
    chat_id: int
    text: str
    is_command: bool = False
    command: str = ""
    args: str = ""
    button: str = ""  # data of a tapped button, e.g. "switch:3"


Handler = Callable[[Message], Awaitable[None]]


class Channel(ABC):
    """What the chat engine needs from any front end."""

    @abstractmethod
    def run(self, handler: Handler) -> None:
        """Start listening. Call handler(message) for every incoming message."""

    @abstractmethod
    async def send(self, chat_id: int, text: str, footer: str = "") -> int:
        """Send a message and return its id. The footer is shown in small italics."""

    @abstractmethod
    async def send_choices(self, chat_id: int, text: str, choices: list[tuple[str, str]]) -> int:
        """Send a message with one button per (label, data) pair."""

    @abstractmethod
    async def edit(self, chat_id: int, message_id: int, text: str, footer: str = "") -> None:
        """Replace the text of a message already sent (used for streaming)."""

    @abstractmethod
    async def typing(self, chat_id: int) -> None:
        """Show a 'typing...' indicator."""