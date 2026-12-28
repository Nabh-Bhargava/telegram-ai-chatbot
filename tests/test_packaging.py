"""Step 13: the files a friend needs exist, and no secrets are in the shared files."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def test_setup_files_exist():
    for name in [
        "install.bat",
        "start.bat",
        "scripts/install.ps1",
        "README.md",
        ".env.example",
        "requirements.txt",
        "localchat/passkey_public.pem",
    ]:
        assert (ROOT / name).exists(), f"missing {name}"


def test_env_example_has_no_real_token():
    for line in read(".env.example").splitlines():
        if line.startswith("TELEGRAM_BOT_TOKEN="):
            assert line.split("=", 1)[1].strip() == ""
            return
    raise AssertionError("TELEGRAM_BOT_TOKEN line is missing from .env.example")


def test_gitignore_keeps_secrets_and_data_out_of_git():
    lines = {line.strip() for line in read(".gitignore").splitlines()}
    assert ".env" in lines
    assert "data/" in lines


def test_requirements_list_what_the_bot_needs():
    text = read("requirements.txt").lower()
    for package in ["ollama", "python-telegram-bot", "python-dotenv", "psutil", "cryptography"]:
        assert package in text, f"{package} missing from requirements.txt"