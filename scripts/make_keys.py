"""Create the signing keys. Run once, on your own laptop.

The private key goes to your home folder, outside the project, so Git can never see it.
The public key goes into the project. It is safe to commit, because it can only check passkeys.
"""

import sys
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from localchat import passkeys  # noqa: E402


def main() -> None:
    if passkeys.PRIVATE_KEY_PATH.exists():
        print(f"A private key already exists at {passkeys.PRIVATE_KEY_PATH}. Nothing was changed.")
        return

    private_key = Ed25519PrivateKey.generate()
    passkeys.PRIVATE_KEY_PATH.parent.mkdir(parents=True, exist_ok=True)
    passkeys.PRIVATE_KEY_PATH.write_bytes(
        private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    passkeys.PUBLIC_KEY_PATH.write_bytes(
        private_key.public_key().public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    print(f"Private key (keep secret): {passkeys.PRIVATE_KEY_PATH}")
    print(f"Public key (commit this): {passkeys.PUBLIC_KEY_PATH}")


if __name__ == "__main__":
    main()