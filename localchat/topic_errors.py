"""Errors about Telegram topics that other parts of the bot need to recognise."""


class TopicGone(Exception):
    """Telegram says a topic no longer exists, for example because it was deleted by hand."""

    def __init__(self, thread_id: int):
        super().__init__(f"Topic {thread_id} no longer exists")
        self.thread_id = thread_id