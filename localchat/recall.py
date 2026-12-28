"""Find older messages that match a new question (Step 16).

Only messages that were summarized are searched. Every other message is already
in the prompt word for word, so there is no need to look it up again.
"""

import sqlite3

from .embeddings import cosine

TOP_K = 3  # how many older messages to add to the prompt at most
MIN_SCORE = 0.5  # cosine similarity; unrelated text scores about 0.3 to 0.4
MAX_CHARS = 400  # per recalled message, to keep the prompt small


def rank(query_vec, candidates, top_k=TOP_K, min_score=MIN_SCORE):
    """candidates is a list of (message_id, vector).
    Returns (score, message_id) pairs, best first, only those at or above min_score."""
    scored = [(cosine(query_vec, vec), message_id) for message_id, vec in candidates]
    scored = [(score, message_id) for score, message_id in scored if score >= min_score]
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[:top_k]


def summarized_messages(db_path, conversation_id) -> dict:
    """Summarized messages in one chat, keyed by message id: {id: (role, content)}."""
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            "SELECT id, role, content FROM messages "
            "WHERE conversation_id = ? AND summarized = 1",
            (conversation_id,),
        ).fetchall()
    finally:
        conn.close()
    return {message_id: (role, content) for message_id, role, content in rows}


def find_relevant(store, conversation_id, query_vec, model) -> list:
    """Return (role, content) for the older messages that best match the question."""
    texts = summarized_messages(store.path, conversation_id)
    if not texts:
        return []
    candidates = [
        (message_id, vec)
        for message_id, vec in store.load_embeddings(conversation_id, model)
        if message_id in texts
    ]
    return [texts[message_id] for _, message_id in rank(query_vec, candidates)]


def format_recall(found) -> str:
    """The text added to the prompt as a system message."""
    lines = []
    for role, content in found:
        who = "You said" if role == "user" else "The assistant said"
        text = " ".join(content.split())
        if len(text) > MAX_CHARS:
            text = text[: MAX_CHARS - 1].rstrip() + "…"
        lines.append(f"- {who}: {text}")
    return (
        "Possibly relevant earlier messages from this chat "
        "(use them only if they help):\n" + "\n".join(lines)
    )