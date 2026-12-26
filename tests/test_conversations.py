import pytest

from localchat.conversations import (
    ConversationError,
    chat_label,
    choose_title,
    clean_title,
    find_conversation,
    needs_title,
    parse_rename,
    time_ago,
)
from localchat.storage import Conversation


def conv(id, name, locked=False, updated=1000.0):
    return Conversation(id, name, locked, 1000.0, updated, "llama3.2:3b")


CHATS = [conv(7, "Python setup help"), conv(3, "Exam study plan"), conv(5, "Python homework")]


def test_clean_title_removes_quotes_labels_and_punctuation():
    assert clean_title('"Favourite Colour Chat."') == "Favourite Colour Chat"
    assert clean_title("**Title:** Python Setup Help") == "Python Setup Help"
    assert clean_title("Here is a title:\nExam Study Plan") == "Exam Study Plan"


def test_clean_title_limits_length():
    assert clean_title("one two three four five six seven eight") == "one two three four five six"
    long = "Understanding electromagnetic interference troubleshooting procedures"
    assert clean_title(long) == "Understanding electromagnetic"
    assert len(clean_title("x" * 100)) == 40


def test_title_falls_back_when_model_gives_nothing():
    assert choose_title(None, "How do I learn Python?") == "How do I learn Python?"
    assert choose_title('"..."', "Hello there") == "Hello there"
    assert choose_title("", "   ") == "New chat"


def test_only_unnamed_new_chats_need_a_title():
    assert needs_title(conv(1, "New chat")) is True
    assert needs_title(conv(1, "New chat", locked=True)) is False
    assert needs_title(conv(1, "Exam study plan")) is False


def test_find_by_number_and_name():
    assert find_conversation("2", CHATS).id == 3
    assert find_conversation("python SETUP help", CHATS).id == 7
    assert find_conversation("exam", CHATS).id == 3


@pytest.mark.parametrize("query", ["", "python", "cooking", "9"])
def test_find_reports_problems(query):
    with pytest.raises(ConversationError):
        find_conversation(query, CHATS)


def test_parse_rename():
    assert parse_rename("  My   notes ") == (None, "My notes")
    assert parse_rename("2 | Lab report") == (2, "Lab report")


@pytest.mark.parametrize("args", ["", "| name", "two | name", "2 |", "0 | name"])
def test_parse_rename_rejects_bad_format(args):
    with pytest.raises(ConversationError):
        parse_rename(args)


def test_time_ago_and_label():
    assert time_ago(1000, 1030) == "just now"
    assert time_ago(1000, 1000 + 7200) == "2 h ago"
    assert time_ago(1000, 1000 + 90000) == "yesterday"
    assert chat_label(1, conv(7, "Notes"), 7, 1030) == "\u2705 1. Notes \u00b7 just now"
    assert chat_label(2, conv(3, "Notes"), 7, 1030) == "2. Notes \u00b7 just now"