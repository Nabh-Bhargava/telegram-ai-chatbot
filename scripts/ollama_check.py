import sys

import ollama

MODEL = "llama3.2:3b"


def main():
    prompt = " ".join(sys.argv[1:]) or "Explain Ohm's law in two sentences."
    print(f"Model: {MODEL}\nPrompt: {prompt}\n")

    try:
        response = ollama.chat(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
        )
    except Exception as e:
        print(f"Could not get a reply. Is Ollama running? ({e})")
        return

    print(response.message.content)

    prompt_tokens = response.prompt_eval_count or 0
    reply_tokens = response.eval_count or 0
    eval_seconds = (response.eval_duration or 0) / 1e9
    speed = reply_tokens / eval_seconds if eval_seconds else 0

    print("\n--- stats ---")
    print(f"prompt tokens: {prompt_tokens}")
    print(f"reply tokens:  {reply_tokens}")
    print(f"total tokens:  {prompt_tokens + reply_tokens}")
    print(f"speed:         {speed:.2f} tokens/s")


if __name__ == "__main__":
    main()