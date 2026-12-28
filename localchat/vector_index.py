"""Give every saved message a vector, so older messages can be found by meaning.

Vectors come from the embedding model through Ollama (see embeddings.py).
Messages are embedded in small batches. A message that already has a vector for
the current model is never embedded again.
"""

import logging
from typing import Callable

from .embeddings import EMBED_MODEL, embed
from .storage import Storage

log = logging.getLogger(__name__)

BATCH_SIZE = 16
MAX_CHARS = 4000  # longer messages are cut before embedding; the model reads only so much


def index_pending(
    store: Storage,
    conversation_id: int,
    model: str = EMBED_MODEL,
    embed_fn: Callable[[list[str]], list[list[float]]] = embed,
) -> int:
    """Embed the messages in this chat that have no vector yet. Returns how many were saved.
    Batches already saved stay saved if a later batch fails; the error is raised to the caller."""
    pending = store.messages_without_embedding(conversation_id, model)
    saved = 0
    for start in range(0, len(pending), BATCH_SIZE):
        batch = pending[start : start + BATCH_SIZE]
        texts = [message["content"][:MAX_CHARS] for message in batch]
        vectors = embed_fn(texts)
        for message, vector in zip(batch, vectors):
            store.save_embedding(message["id"], model, vector)
        saved += len(batch)
    if saved:
        log.info("Indexed %d messages in conversation %d", saved, conversation_id)
    return saved