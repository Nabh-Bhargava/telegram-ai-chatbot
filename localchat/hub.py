"""Look up GGUF models on Hugging Face."""

import httpx

HF_API = "https://huggingface.co/api/models"
HF_TREE = "https://huggingface.co/api/models/{repo}/tree/main"
TIMEOUT_SECONDS = 15


class HubError(Exception):
    """A short, friendly message about a Hugging Face problem."""


def _get_json(url: str, params: dict | None = None):
    """GET a Hugging Face URL and return the parsed JSON, or raise HubError."""
    try:
        response = httpx.get(url, params=params, timeout=TIMEOUT_SECONDS)
        response.raise_for_status()
    except httpx.TransportError:
        raise HubError(
            "I can't reach Hugging Face. Check your internet connection and try again."
        )
    except httpx.HTTPStatusError as error:
        if error.response.status_code == 404:
            raise HubError("I couldn't find that model on Hugging Face. Check the name.")
        raise HubError(
            f"Hugging Face returned an error ({error.response.status_code}). Try again later."
        )
    return response.json()


def search_models(query: str, limit: int = 5) -> list[dict]:
    """Return the most downloaded GGUF models matching the query."""
    params = {
        "search": query,
        "filter": "gguf",
        "sort": "downloads",
        "direction": -1,
        "limit": limit,
    }
    results = []
    for item in _get_json(HF_API, params):
        results.append(
            {
                "id": item["id"],
                "downloads": item.get("downloads", 0),
                "likes": item.get("likes", 0),
            }
        )
    return results


def list_gguf_files(repo_id: str) -> list[dict]:
    """Return the GGUF files in a model repo, with sizes in bytes."""
    items = _get_json(HF_TREE.format(repo=repo_id))
    files = []
    for item in items:
        path = item.get("path", "")
        if item.get("type") == "file" and path.lower().endswith(".gguf"):
            files.append({"path": path, "size": item.get("size") or 0})
    if not files:
        raise HubError(f"{repo_id} has no GGUF files, so Ollama can't use it.")
    return files


def format_results(results: list[dict]) -> str:
    """Turn search results into a readable chat message."""
    if not results:
        return "No GGUF models found for that search. Try a shorter or different name."
    lines = ["Found these models on Hugging Face:"]
    for number, item in enumerate(results, start=1):
        lines.append(f"{number}. {item['id']} ({item['downloads']:,} downloads)")
    lines.append("")
    lines.append("To download one, send: /pull owner/model-name")
    return "\n".join(lines)