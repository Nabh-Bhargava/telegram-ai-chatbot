"""Signed passkeys.

The owner signs a name (such as "Alice") on their own laptop, using a private
key that never leaves that laptop. The bot only holds the public key, so it can
check a passkey but can never make one. Passkeys have no expiry.
"""

import base64
import re
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

PREFIX = "lc1"
CONTEXT = b"localchat-passkey-v1|"  # stops a signature made for one purpose being reused for another
LABEL_PATTERN = re.compile(r"[A-Za-z0-9 _-]{1,32}")
PART_PATTERN = re.compile(r"[A-Za-z0-9_-]+")
PUBLIC_KEY_PATH = Path(__file__).resolve().parent / "passkey_public.pem"
PRIVATE_KEY_PATH = Path.home() / ".localchat" / "private_key.pem"  # outside the project folder
BAD_PASSKEY = "That passkey isn't valid."


class PasskeyError(Exception):
    """A short, friendly message about a passkey problem."""


def check_label(label: str) -> None:
    if not LABEL_PATTERN.fullmatch(label):
        raise PasskeyError(
            "A name can use letters, numbers, spaces, - and _ (up to 32 characters)."
        )


def _encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _decode(text: str) -> bytes:
    if not PART_PATTERN.fullmatch(text):
        raise PasskeyError(BAD_PASSKEY)
    padded = text + "=" * (-len(text) % 4)
    try:
        return base64.urlsafe_b64decode(padded)
    except ValueError:
        raise PasskeyError(BAD_PASSKEY)


def make_passkey(label: str, private_key: Ed25519PrivateKey) -> str:
    """Sign a name. Only run this on the owner's laptop."""
    label = label.strip()
    check_label(label)
    payload = label.encode("utf-8")
    signature = private_key.sign(CONTEXT + payload)
    return f"{PREFIX}.{_encode(payload)}.{_encode(signature)}"


def verify_passkey(passkey: str, public_key: Ed25519PublicKey) -> str:
    """Return the name if the passkey is genuine, otherwise raise PasskeyError."""
    parts = passkey.strip().split(".")
    if len(parts) != 3 or parts[0] != PREFIX:
        raise PasskeyError(BAD_PASSKEY)
    payload = _decode(parts[1])
    signature = _decode(parts[2])
    try:
        public_key.verify(signature, CONTEXT + payload)
    except (InvalidSignature, ValueError):
        raise PasskeyError(BAD_PASSKEY)
    try:
        label = payload.decode("utf-8")
    except UnicodeDecodeError:
        raise PasskeyError(BAD_PASSKEY)
    check_label(label)
    return label


def load_public_key(path: Path = PUBLIC_KEY_PATH) -> Ed25519PublicKey:
    return serialization.load_pem_public_key(path.read_bytes())


def load_private_key(path: Path = PRIVATE_KEY_PATH) -> Ed25519PrivateKey:
    return serialization.load_pem_private_key(path.read_bytes(), password=None)