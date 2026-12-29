import pytest

from localchat.config import parse_topics_mode


def test_default_is_auto():
    assert parse_topics_mode("") == "auto"
    assert parse_topics_mode("   ") == "auto"


def test_on_and_off_are_accepted_in_any_case():
    assert parse_topics_mode("on") == "on"
    assert parse_topics_mode("OFF") == "off"


def test_unknown_value_stops_with_a_clear_message():
    with pytest.raises(SystemExit, match="TOPICS_MODE"):
        parse_topics_mode("sometimes")