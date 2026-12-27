"""Summarize-when-full decisions. Pure functions, no I/O, easy to test."""

from __future__ import annotations

TRIGGER_FRACTION = 0.75   # summarize when the prompt reaches this share of the context
KEEP_FRACTION = 0.40      # after folding, keep about this share verbatim
SUMMARY_MAX_TOKENS = 400  # internal cap for the summary call only, never for replies
SUMMARY_TIMEOUT = 120     # seconds

SUMMARY_SYSTEM = (
    "You maintain a running summary of a conversation between a user and an assistant. "
    "Merge the earlier summary (if any) with the new messages into one updated summary. "
    "Keep names, facts, preferences, decisions and open questions. "
    "Write plain text, under 200 words, with no preamble."
)


def estimate_tokens(text: str) -> int:
    """Rough estimate of about 3 characters per token. Deliberately high,
    so the prompt is more likely to be folded early than to overflow."""
    return len(text) // 3 + 1


def _row_tokens(content: str) -> int:
    return estimate_tokens(content) + 4  # a few tokens of overhead per message


def prompt_tokens(system: str, summary: str | None, rows: list[dict], new_text: str) -> int:
    total = estimate_tokens(system) + 4 + _row_tokens(new_text)
    if summary:
        total += _row_tokens(summary)
    total += sum(_row_tokens(r["content"]) for r in rows)
    return total


def needs_summary(used_tokens: int, num_ctx: int) -> bool:
    return used_tokens >= TRIGGER_FRACTION * num_ctx


def split_for_summary(rows: list[dict], num_ctx: int) -> int:
    """How many of the oldest messages to fold. The newest messages are kept
    within KEEP_FRACTION of the context, and at least the last two are always kept."""
    budget = KEEP_FRACTION * num_ctx
    kept_tokens = 0
    keep_from = len(rows)
    for i in range(len(rows) - 1, -1, -1):
        cost = _row_tokens(rows[i]["content"])
        kept_so_far = len(rows) - i - 1
        if kept_tokens + cost > budget and kept_so_far >= 2:
            break
        kept_tokens += cost
        keep_from = i
    return keep_from


def summary_messages(old_summary: str | None, folded: list[dict]) -> list[dict]:
    lines = [
        f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}" for m in folded
    ]
    body = ""
    if old_summary:
        body += f"Earlier summary:\n{old_summary}\n\n"
    body += "New messages:\n" + "\n".join(lines) + "\n\nUpdated summary:"
    return [
        {"role": "system", "content": SUMMARY_SYSTEM},
        {"role": "user", "content": body},
    ]