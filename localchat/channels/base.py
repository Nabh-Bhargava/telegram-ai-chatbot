from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Awaitable, Callable


@dataclass(frozen=True)
class Message:
    """A message from a user, in a channel-independent form."""

    user_id: int
    chat_id: int
    text: str
    is_command: bool = False
    command: str = ""
    args: str = ""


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
    async def edit(self, chat_id: int, message_id: int, text: str, footer: str = "") -> None:
        """Replace the text of a message already sent (used for streaming)."""

    @abstractmethod
    async def typing(self, chat_id: int) -> None:
        """Show a 'typing...' indicator."""