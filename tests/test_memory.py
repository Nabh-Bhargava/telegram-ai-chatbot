from localchat import memory


def rows(count, size=300):
    return [
        {"id": i + 1, "role": "user" if i % 2 == 0 else "assistant", "content": "x" * size}
        for i in range(count)
    ]


def test_longer_text_is_more_tokens():
    assert memory.estimate_tokens("a" * 300) > memory.estimate_tokens("a" * 30)


def test_summary_starts_at_75_percent():
    assert not memory.needs_summary(749, 1000)
    assert memory.needs_summary(750, 1000)


def test_split_keeps_the_newest_messages():
    # 10 messages of about 105 tokens each; the newest ~400 tokens are kept
    assert memory.split_for_summary(rows(10), 1000) == 7


def test_split_always_keeps_at_least_two_messages():
    # budget is tiny, but the last two messages are never folded
    assert memory.split_for_summary(rows(3), 200) == 1


def test_short_chat_folds_nothing():
    assert memory.split_for_summary(rows(2), 1000) == 0


def test_summary_prompt_includes_the_old_summary():
    msgs = memory.summary_messages("Old facts", [{"role": "user", "content": "hi"}])
    assert msgs[0]["content"] == memory.SUMMARY_SYSTEM
    assert "Old facts" in msgs[1]["content"]
    assert "User: hi" in msgs[1]["content"]


def test_prompt_estimate_counts_the_summary():
    without = memory.prompt_tokens("sys", None, rows(2), "new")
    with_summary = memory.prompt_tokens("sys", "a" * 300, rows(2), "new")
    assert with_summary > without