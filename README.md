# Local AI chat on Telegram

Chat with an AI model that runs on your own laptop, through a Telegram bot.
The model runs on your machine through Ollama. Telegram only carries messages
between your phone and your laptop.

## What you need

- Windows 10 or 11, with 8 GB of RAM or more
- Python 3.10 or newer from python.org (tick "Add python.exe to PATH" during install)
- Ollama from https://ollama.com/download
- A Telegram account
- A bot token from @BotFather
- A passkey from the person who gave you this project (a line starting with `lc1.`)

## Quick start

1. Install Ollama, then open the Ollama app once so it runs in the background.
2. Create your bot: in Telegram, message @BotFather, send `/newbot`, follow the steps, and copy the token it gives you.
3. Download this project and put it in a folder such as `C:\PROJECTS\telegram-ai-chatbot`. Use Code, then Download ZIP on GitHub, or `git clone`.
4. Double-click **install.bat**. It checks Python and Ollama, downloads the default model (about 2 GB), and opens `.env` in Notepad. Paste your token after `TELEGRAM_BOT_TOKEN=`, save, and close Notepad.
5. Double-click **start.bat** and keep the window open.
6. In Telegram, open your bot and send `/start` followed by your passkey, with one space between them. Then delete that message, so the passkey is not left in the chat.
7. Send `/help` to see what you can do.

To stop the bot, click the start.bat window and press `Ctrl+C`.

## Passkeys

The bot only answers its owner. The first valid passkey used with `/start` makes that person the owner, and the bot ignores everyone else after that. Your passkey is a private line of text, so don't post it or share it. Use it right away, because whoever uses it first becomes the owner.

## Commands

| Command | What it does |
|---|---|
| `/new [name]` | Start a new chat |
| `/chats` | List your chats, tap one to switch |
| `/switch <number or name>` | Switch chat |
| `/rename <name>` | Rename this chat |
| `/reset` | Empty this chat (token totals are kept) |
| `/forget` | Delete this chat (asks you to confirm) |
| `/forget all` | Delete all chats and totals (asks you to confirm) |
| `/search <words>` | Search Hugging Face for models |
| `/pull <owner/model>` | Download a model, after checking size, RAM and disk space |
| `/models` | List installed models |
| `/use <model>` | Use a different model in this chat |
| `/usage` | Show token usage (for information only, there is no limit) |
| `/help` | Show the list |

## Models and memory

The default model is `llama3.2:3b`. It runs well on 8 GB of RAM. `/pull` refuses any model larger than half your RAM, and it refuses if your disk doesn't have room. When a chat gets close to the model's context size, older messages are summarised automatically, so the bot keeps the thread of the conversation.

## Troubleshooting

| What you see | What to do |
|---|---|
| "I can't reach Ollama" | Open the Ollama app from the Start menu, then try again. |
| "The model ... is not installed" | Run `ollama pull llama3.2:3b` in a terminal, or run install.bat again. |
| install.bat says Python is not installed | Install Python from python.org and tick "Add python.exe to PATH". |
| The bot doesn't answer you | Check that you sent `/start <passkey>` successfully. Look in `logs\bot.log` for "Ignored" or "Rejected" lines. |
| Telegram shows "Conflict" in the log | Two copies of the bot are running. Close one of the start.bat windows. |
| start.bat closes straight away | Read `logs\bot.log` for the reason. |

## Privacy

- `.env` holds your bot token. Never share it or upload it.
- Your chats are stored only on your laptop, in `data\chat.db`.
- The AI runs on your laptop. Telegram carries the messages between you and the bot, the same as any Telegram chat.

## Project status

Planned: one Telegram topic per chat, and memory that searches older messages.