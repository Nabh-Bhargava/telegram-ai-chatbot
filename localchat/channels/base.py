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
    thread_id: int | None = None  # Telegram topic the message was sent in, if any


Handler = Callable[[Message], Awaitable[None]]


class Channel(ABC):
    """What the chat engine needs from any front end."""

    @abstractmethod
    def run(self, handler: Handler) -> None:
        """Start listening. Call handler(message) for every incoming message."""

    @abstractmethod
    async def send(self, chat_id: int, text: str, footer: str = "", thread_id: int | None = None) -> int:
        """Send a message and return its id. The footer is shown in small italics.
        thread_id puts the message into a topic; None means the main chat."""

    @abstractmethod
    async def send_choices(
        self, chat_id: int, text: str, choices: list[tuple[str, str]], thread_id: int | None = None
    ) -> int:
        """Send a message with one button per (label, data) pair."""

    @abstractmethod
    async def edit(self, chat_id: int, message_id: int, text: str, footer: str = "") -> None:
        """Replace the text of a message already sent (used for streaming)."""

    @abstractmethod
    async def typing(self, chat_id: int, thread_id: int | None = None) -> None:
        """Show a 'typing...' indicator."""

    async def create_topic(self, chat_id: int, name: str) -> int:
        """Create a topic in the chat and return its thread id.
        Channels without topics don't need to override this."""
        raise NotImplementedError("This channel does not support topics.")

    async def delete_topic(self, chat_id: int, thread_id: int) -> None:
        """Delete a topic and its messages. Channels without topics don't need to override this."""
        raise NotImplementedError("This channel does not support topics.")

    async def rename_topic(self, chat_id: int, thread_id: int, name: str) -> None:
        """Give an existing topic a new name. Channels without topics don't need to override this."""
        raise NotImplementedError("This channel does not support topics.")