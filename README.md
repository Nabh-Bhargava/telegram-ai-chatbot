# Local AI chat on Telegram

Chat with an AI model that runs on your own laptop, through a Telegram bot.
The model runs on your machine through Ollama. Telegram only carries messages
between your phone and your laptop.

## Screenshots

![Topic list in the sidebar](docs/topics.png)

![The /help command](docs/help.png)

![A reply with its footer](docs/reply.png)

![The /chats command](docs/chats.png)

## Architecture

```text
 Your phone                 Telegram servers             Your laptop
+-----------+   messages   +----------------+   polling   +-------------------------+
| Telegram  | <----------> |  Bot API       | <---------> | localchat (Python bot)  |
| app       |              |  (topics too)  |             |  - channel: Telegram    |
+-----------+              +----------------+             |  - engine: commands,    |
                                                          |    routing, memory      |
                                                          |  - SQLite: data/chat.db |
                                                          +-----------+-------------+
                                                                      |
                                                                      v
                                                          +-------------------------+
                                                          | Ollama (on your laptop) |
                                                          |  - chat model           |
                                                          |  - nomic-embed-text     |
                                                          +-------------------------+
```

The bot asks Telegram for new messages (long polling), so your laptop never needs
a public address or an open port. Nothing is sent to an AI company: the model
runs locally through Ollama.

## How it works

- **Chats and topics.** Each chat has its own history. In topic mode, each chat
  also has its own Telegram topic in the sidebar.
- **Memory.** When a chat nears the model's context size, older messages are
  summarised. Messages are also turned into vectors, so older messages that match
  a new question are found and added to the prompt. Nothing expires.
- **Private by design.** Only the owner can use the bot. Access uses signed
  passkeys: the bot checks each passkey against a public key in this project, so
  it can't be forged without the private key, which stays with the project owner.
- **Safe deletes.** `/reset`, `/forget` and `/forget all` ask for confirmation
  with buttons that expire after 60 seconds.
- **Self-repairing topics.** If you delete a chat's topic in Telegram, the bot
  makes a new one with the same name the next time it needs it.

## Speed

Measured on a Lenovo IdeaPad 5 (11th-gen Intel i5, 8 GB RAM, CPU only, no
graphics card), with the `llama3.2:3b` model through Ollama:

| Run | Prompt tokens | Reply tokens | Speed |
|---|---|---|---|
| Terminal | 31 | 406 | 16.02 tokens/s |
| Through the bot's script | 30 | 468 | 14.75 tokens/s |

Your speed depends on your hardware. More RAM lets you use a larger context,
and a faster processor gives more tokens per second.

## What you need

- Windows 10 or 11, with 8 GB of RAM or more
- Python 3.10 or newer from python.org (tick "Add python.exe to PATH" during install)
- Ollama from https://ollama.com/download
- A Telegram account
- A bot token from @BotFather
- A passkey from the person who gave you this project (a line starting with `lc1.`)

## Quick start

You need Windows, Python 3.10 or newer, and Ollama. You also need a Telegram account.

1. **Install Python** from python.org. On the first screen, tick **Add python.exe to PATH**.
2. **Install Ollama** from ollama.com and open it once so it runs in the background.
3. **Get the project.** Click the green **Code** button on this page and choose **Download ZIP**, then unzip it. Or, if you use Git, run `git clone https://github.com/Nabh-Bhargava/telegram-ai-chatbot.git`.
4. **Make your own bot.** In Telegram, message **@BotFather**, send `/newbot`, follow the prompts, and copy the token it gives you. Keep the token private. See the Topics section below for the Threaded Mode settings.
5. **Run `install.bat`** by double-clicking it. The first run downloads the packages and the AI model, which can take several minutes. Notepad opens for your token. Paste it after `TELEGRAM_BOT_TOKEN=`, press **Ctrl+S**, and close Notepad. Wait for "Setup complete."
6. **Start the bot.** Double-click `start.bat` and leave its window open. Closing that window stops the bot.
7. **Get a passkey** from the person who shared this project with you. In your bot's main chat (not a topic), send `/start` and the passkey on one line, with a space between them. Then delete that message. The first valid passkey makes you the owner.
8. **Say hi.** Send any message to the bot to check it answers.

If `install.bat` says "No module named pip," see Troubleshooting.

## Topics (one chat per topic)

Each chat can have its own topic, listed in the Telegram sidebar, like ChatGPT or
Gemini. To use topics, turn on two settings for your bot in BotFather:

1. Send `/mybots` to @BotFather and choose your bot.
2. Open **Bot Settings**, then **Threads Settings**.
3. Turn on **Threaded Mode** and **Sidebar Mode**.

When the bot starts, its log shows whether topics are active:

```
Threaded Mode in BotFather: on. Topics active: yes
```

The `TOPICS_MODE` setting in `.env` controls this:

| Value | What happens |
|---|---|
| `auto` (default) | Topics are on when Threaded Mode is on in BotFather, and off otherwise. |
| `on` | Topics are on. The bot warns you if Threaded Mode is off. |
| `off` | Topics are off. Every message goes to the active chat, as before topics existed. |

Do not set `TOPICS_MODE=off` while Threaded Mode is on in BotFather. The bot would
ignore the topics you have open and answer from one active chat, which is
confusing. Keep the default, `auto`.

### Starting a chat

- Send `/new Name` in the main chat. The bot creates a topic with that name.
- Tap **New Thread** in Telegram to make an empty topic, then type in it. The bot
  starts a chat there, named after its first reply.
- Inside an empty topic, send `/new Name` to name it.

### Known limits

- `/forget all` deletes every topic the bot knows about. A topic made with New
  Thread and never typed in is unknown to the bot, so delete those by hand.
- If you delete a chat's topic by hand, the bot makes a new one with the same
  name the next time you use that chat, for example with `/switch`. If it can't,
  `/chats` shows "topic missing" for that chat.
- If Telegram refuses to create topics three times in a row, topic mode turns off
  until you restart the bot. The bot tells you when this happens.
- Messages sent while the bot is off are held by Telegram for up to 24 hours. The
  bot answers them when it starts again.

## Passkeys

The bot only answers its owner. The first valid passkey used with `/start` makes that person the owner, and the bot ignores everyone else after that.

To get a passkey, ask the person who shared this project with you. They will send you one privately.

If you are the person sharing the project, make a passkey on your laptop with a label that has no spaces:

    python scripts\make_passkey.py YourName

Send it to your friend in a private message, not a group chat. A passkey is a private line of text, so don't post it publicly. Whoever uses it first becomes the owner, so it should be used right away.

## Commands

| Command | What it does |
|---|---|
| `/new [name]` | Start a new chat (in topic mode, creates a topic for it) |
| `/chats` | List your chats. In topic mode, each one is a link to its topic |
| `/switch <number or name>` | Switch chat. In topic mode, sends you the link to its topic |
| `/rename <name>` | Rename this chat (and its topic) |
| `/reset` | Empty this chat (token totals are kept) |
| `/forget` | Delete this chat and its topic (asks you to confirm) |
| `/forget all` | Delete all chats, topics and totals (asks you to confirm) |
| `/search <words>` | Search Hugging Face for models |
| `/pull <owner/model>` | Download a model, after checking size, RAM and disk space |
| `/models` | List installed models |
| `/use <model>` | Use a different model in this chat |
| `/usage` | Show token usage (for information only, there is no limit) |
| `/help` | Show the list |

## Models and memory

The default model is `llama3.2:3b`. It runs well on 8 GB of RAM. `/pull` refuses
any model larger than half your RAM, and it refuses if your disk doesn't have
room. When a chat gets close to the model's context size, older messages are
summarised automatically, so the bot keeps the thread of the conversation. Older
messages that match a new question are also searched and added to the prompt.

## Troubleshooting

| What you see | What to do |
|---|---|
| "I can't reach Ollama" | Open the Ollama app from the Start menu, then try again. |
| "The model ... is not installed" | Run `ollama pull llama3.2:3b` in a terminal, or run install.bat again. |
| install.bat says Python is not installed | Install Python from python.org and tick "Add python.exe to PATH". |
| The bot doesn't answer you | Check that you sent `/start <passkey>` successfully. Look in `logs\bot.log` for "Ignored" or "Rejected" lines. |
| Telegram shows "Conflict" in the log | Two copies of the bot are running. Close one of the start.bat windows. |
| start.bat closes straight away | Read `logs\bot.log` for the reason. |
| No topics appear, or the log says "Topics active: no" | Turn on Threaded Mode and Sidebar Mode in BotFather (see Topics), then restart the bot. |
| "I couldn't create a topic" | Check Threaded Mode in BotFather, then try again. |
| `/chats` shows "topic missing" for a chat | Send `/switch <name>`. The bot makes a new topic for it. |
| "Topics are now off until the bot restarts" | Check Threaded Mode in BotFather, then restart the bot. |
| `install.bat` says "No module named pip" | Delete the `.venv` folder in the project, then run `install.bat` again. |
| Telegram says "Conflict", or the bot doesn't reply | Only one copy of the bot can run with a token. Close any other `start.bat` window, then start it again. |

## Privacy

- `.env` holds your bot token. Never share it or upload it.
- Your chats are stored only on your laptop, in `data\chat.db`.
- The AI runs on your laptop. Telegram carries the messages between you and the bot, the same as any Telegram chat.

## Project status

Working: multiple chats, topic mode (one topic per chat, with recovery when a topic
is deleted by hand), summaries of older messages, memory that searches older
messages, signed passkeys, and automatic chat names.

Still to come: screenshots and a short demo.

## License

MIT. See [LICENSE](LICENSE).