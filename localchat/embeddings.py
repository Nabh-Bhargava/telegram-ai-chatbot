"""Turn text into vectors with a small embedding model, through Ollama.

A vector is a list of numbers that describes what a text is about. Texts with
similar meaning get vectors that point in similar directions, so cosine()
returns a score close to 1.
"""

import math
import os

import httpx

EMBED_MODEL = "nomic-embed-text"
OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
TIMEOUT_SECONDS = 60


class EmbedError(Exception):
    """A short, friendly message about an embedding problem."""


def embed(texts: list[str]) -> list[list[float]]:
    """Return one vector per text."""
    if not texts:
        return []
    try:
        response = httpx.post(
            f"{OLLAMA_URL}/api/embed",
            json={"model": EMBED_MODEL, "input": texts},
            timeout=TIMEOUT_SECONDS,
        )
    except httpx.TransportError:
        raise EmbedError("I can't reach Ollama. Open the Ollama app and try again.")

    if response.status_code == 404:
        raise EmbedError(f"The embedding model isn't installed. Run: ollama pull {EMBED_MODEL}")
    if response.status_code >= 400:
        raise EmbedError(f"Ollama could not make embeddings (error {response.status_code}).")

    vectors = response.json().get("embeddings")
    if not vectors or len(vectors) != len(texts):
        raise EmbedError("Ollama returned an unexpected answer for the embeddings.")
    return vectors


def cosine(a: list[float], b: list[float]) -> float:
    """How alike two vectors point: 1 means the same direction, 0 means unrelated.
    Returns 0 if either vector is all zeros."""
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0