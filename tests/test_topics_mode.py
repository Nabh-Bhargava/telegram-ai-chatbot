from localchat.channels.base import Message
from localchat.topics import topics_active


def test_auto_follows_the_botfather_setting():
    assert topics_active("auto", True) is True
    assert topics_active("auto", False) is False


def test_on_and_off_override_botfather():
    assert topics_active("on", False) is True
    assert topics_active("off", True) is False


def test_message_has_no_thread_by_default():
    msg = Message(user_id=1, chat_id=2, text="hi")
    assert msg.thread_id is None


def test_message_can_carry_a_thread():
    msg = Message(user_id=1, chat_id=2, text="hi", thread_id=7)
    assert msg.thread_id == 7