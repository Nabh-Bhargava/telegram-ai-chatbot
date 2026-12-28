"""Download a GGUF model from Hugging Face through Ollama, after size, RAM and disk checks."""

import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import httpx
import ollama

from localchat import hub
from localchat.context import GB

MAX_MODEL_FRACTION = 0.5  # a model may use at most half of total RAM
DISK_MARGIN = 1.2  # extra room for partial files while the download runs
DISK_RESERVE = 1 * GB  # always leave 1 GB free for Windows and other apps
OLLAMA_HOME = Path.home() / ".ollama"  # where Ollama keeps its models
PREFERRED_QUANTS = ["Q4_K_M", "Q4_K_S", "Q4_0", "Q5_K_M", "Q8_0"]
TARGET_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(:[A-Za-z0-9_.-]+)?$")
QUANT_PATTERN = re.compile(
    r"[-_.]((?:I?Q\d_[A-Za-z0-9_]+)|F16|BF16|F32)\.gguf$", re.IGNORECASE
)
INTERRUPTED = (
    "The download was interrupted before it finished. Is the Ollama app still open? "
    "Send the same /pull again to retry. Ollama usually keeps the parts it already "
    "downloaded, so the retry can be faster."
)


class PullError(Exception):
    """A short, friendly message about why a download can't start or failed."""


@dataclass
class Plan:
    repo_id: str
    filename: str
    size_bytes: int
    ollama_name: str


def parse_target(text: str) -> tuple[str, str | None]:
    """Turn 'owner/repo' or 'owner/repo:Q4_K_M' into (repo_id, quant)."""
    cleaned = text.strip()
    for prefix in ("https://huggingface.co/", "hf.co/"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix):]
    if not TARGET_PATTERN.match(cleaned):
        raise PullError(
            "Use the form owner/model-name, for example: "
            "/pull bartowski/Llama-3.2-3B-Instruct-GGUF"
        )
    if ":" in cleaned:
        repo_id, quant = cleaned.split(":", 1)
        return repo_id, quant.upper()
    return cleaned, None


def quant_of(filename: str) -> str | None:
    """Read the quantization from a filename, for example Q4_K_M."""
    match = QUANT_PATTERN.search(filename)
    return match.group(1).upper() if match else None


def pick_file(files: list[dict], quant: str | None = None) -> dict:
    """Choose one GGUF file: the requested quant, else the preferred one, else the smallest."""
    if quant:
        for item in files:
            if quant_of(item["path"]) == quant:
                return item
        raise PullError(f"That model has no {quant} file. Try /search and pick another one.")
    for preferred in PREFERRED_QUANTS:
        for item in files:
            if quant_of(item["path"]) == preferred:
                return item
    return min(files, key=lambda item: item["size"] or float("inf"))


def check_fits(size_bytes: int, total_ram: int) -> None:
    """Raise PullError if the model would be too big for this machine's RAM."""
    limit = total_ram * MAX_MODEL_FRACTION
    if size_bytes > limit:
        raise PullError(
            f"This model file is {size_bytes / GB:.1f} GB. With {total_ram / GB:.1f} GB "
            f"of RAM, the limit is {limit / GB:.1f} GB, so I won't download it. "
            "Try a smaller model."
        )


def free_disk_bytes() -> int:
    """Free space where Ollama keeps its models (or your home folder if Ollama isn't set up)."""
    folder = OLLAMA_HOME if OLLAMA_HOME.exists() else Path.home()
    return shutil.disk_usage(folder).free


def check_disk(size_bytes: int, free_bytes: int) -> None:
    """Raise PullError if there isn't room for the download plus a safety margin."""
    needed = size_bytes * DISK_MARGIN + DISK_RESERVE
    if free_bytes < needed:
        raise PullError(
            f"This model needs about {needed / GB:.1f} GB free on disk, but only "
            f"{free_bytes / GB:.1f} GB is free. Free some space, then try again."
        )


def plan_download(target: str, total_ram: int, free_disk: int | None = None) -> Plan:
    """Look up the model, pick a file and check it fits. Downloads nothing."""
    repo_id, quant = parse_target(target)
    try:
        files = hub.list_gguf_files(repo_id)
    except hub.HubError as error:
        raise PullError(str(error))
    chosen = pick_file(files, quant)
    check_fits(chosen["size"], total_ram)
    if free_disk is None:
        free_disk = free_disk_bytes()
    check_disk(chosen["size"], free_disk)
    chosen_quant = quant_of(chosen["path"])
    if chosen_quant:
        ollama_name = f"hf.co/{repo_id}:{chosen_quant}"
    else:
        ollama_name = f"hf.co/{repo_id}"
    return Plan(repo_id, chosen["path"], chosen["size"], ollama_name)


def _field(chunk, name: str):
    """Read a field from an Ollama progress chunk, whether it is a dict or an object."""
    if isinstance(chunk, dict):
        return chunk.get(name)
    return getattr(chunk, name, None)


def pull_model(name: str, on_progress=None) -> None:
    """Download with Ollama. on_progress(percent) is called about every 10%."""
    layers = {}
    last_reported = -10
    try:
        for chunk in ollama.pull(name, stream=True):
            digest = _field(chunk, "digest")
            total = _field(chunk, "total")
            completed = _field(chunk, "completed") or 0
            if not digest or not total:
                continue
            layers[digest] = (completed, total)
            done = sum(c for c, _ in layers.values())
            all_total = sum(t for _, t in layers.values())
            percent = int(done * 100 / all_total)
            if on_progress and percent != last_reported and (
                abs(percent - last_reported) >= 10 or percent == 100
            ):
                last_reported = percent
                on_progress(percent)
    except (ConnectionError, httpx.TransportError):
        # If progress had already started, the connection dropped mid-download.
        if layers:
            raise PullError(INTERRUPTED)
        raise PullError("I can't reach Ollama. Open the Ollama app and try again.")
    except ollama.ResponseError as error:
        if getattr(error, "status_code", None) == 404:
            raise PullError("Ollama couldn't find that model on Hugging Face. Check the name.")
        raise PullError(f"Ollama could not download {name}: {error.error}")