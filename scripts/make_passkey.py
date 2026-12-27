"""Make a passkey for one person.

Usage:  python scripts/make_passkey.py "Alice"
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from localchat import passkeys  # noqa: E402


def main() -> int:
    if len(sys.argv) < 2:
        print('Usage: python scripts/make_passkey.py "Name"')
        return 1
    if not passkeys.PRIVATE_KEY_PATH.exists():
        print("No private key yet. Run: python scripts/make_keys.py")
        return 1
    label = " ".join(sys.argv[1:])
    try:
        passkey = passkeys.make_passkey(label, passkeys.load_private_key())
    except passkeys.PasskeyError as error:
        print(error)
        return 1
    print(passkey)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())