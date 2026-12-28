from localchat import recall


def test_rank_orders_best_first_and_limits():
    query = [1.0, 0.0]
    candidates = [(1, [0.0, 1.0]), (2, [1.0, 0.0]), (3, [0.6, 0.8]), (4, [0.9, 0.1])]
    ranked = recall.rank(query, candidates, top_k=2, min_score=0.0)
    assert [message_id for _, message_id in ranked] == [2, 4]


def test_rank_drops_weak_matches():
    query = [1.0, 0.0]
    candidates = [(1, [0.0, 1.0]), (2, [0.6, 0.8])]
    ranked = recall.rank(query, candidates, min_score=0.5)
    assert [message_id for _, message_id in ranked] == [2]


def test_rank_with_no_candidates_returns_empty():
    assert recall.rank([1.0, 0.0], []) == []


def test_format_labels_roles_and_trims_long_text():
    found = [("user", "hello " * 200), ("assistant", "Hi there")]
    text = recall.format_recall(found)
    lines = text.splitlines()
    assert "You said:" in text
    assert "The assistant said: Hi there" in text
    assert lines[1].endswith("…")
    assert len(lines[1]) <= recall.MAX_CHARS + 20