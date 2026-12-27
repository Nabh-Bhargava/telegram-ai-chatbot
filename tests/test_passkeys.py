"""Tests for signed passkeys: genuine, forged, changed and malformed."""

import base64

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from localchat import passkeys
from localchat.passkeys import PasskeyError

PRIVATE = Ed25519PrivateKey.generate()
PUBLIC = PRIVATE.public_key()
OTHER_PRIVATE = Ed25519PrivateKey.generate()  # somebody else's key


@pytest.mark.parametrize("label", ["Nabh", "Alice Smith", "friend-2"])
def test_genuine_passkey_returns_its_name(label):
    passkey = passkeys.make_passkey(label, PRIVATE)
    assert passkeys.verify_passkey(passkey, PUBLIC) == label


def test_spaces_and_newline_around_passkey_are_ignored():
    passkey = passkeys.make_passkey("Nabh", PRIVATE)
    assert passkeys.verify_passkey(f"  {passkey}\n", PUBLIC) == "Nabh"


def test_passkey_signed_by_someone_else_is_rejected():
    forged = passkeys.make_passkey("Nabh", OTHER_PRIVATE)
    with pytest.raises(PasskeyError):
        passkeys.verify_passkey(forged, PUBLIC)


def test_changed_name_is_rejected():
    passkey = passkeys.make_passkey("Alice", PRIVATE)
    _, _, signature = passkey.split(".")
    new_name = base64.urlsafe_b64encode(b"Mallory").decode().rstrip("=")
    with pytest.raises(PasskeyError):
        passkeys.verify_passkey(f"lc1.{new_name}.{signature}", PUBLIC)


@pytest.mark.parametrize(
    "text",
    ["", "hello", "lc1.abc", "xx.abc.def", "lc1.!!!.###", "lc1..", "lc1.a.b.c", "lc1.abc.def"],
)
def test_malformed_passkeys_are_rejected(text):
    with pytest.raises(PasskeyError):
        passkeys.verify_passkey(text, PUBLIC)


@pytest.mark.parametrize("label", ["", "a" * 33, "bad/name", "Bob!"])
def test_bad_names_cannot_be_signed(label):
    with pytest.raises(PasskeyError):
        passkeys.make_passkey(label, PRIVATE)