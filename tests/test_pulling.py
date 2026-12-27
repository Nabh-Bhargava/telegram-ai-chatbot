"""Tests for /pull: target parsing, file choice, RAM check and download progress."""

import ollama
import pytest

from localchat import hub, pulling
from localchat.context import GB
from localchat.pulling import PullError

FILES = [
    {"path": "Model-Q8_0.gguf", "size": int(3.2 * GB)},
    {"path": "Model-Q4_K_M.gguf", "size": int(2.0 * GB)},
    {"path": "Model-Q2_K.gguf", "size": int(1.3 * GB)},
]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("bartowski/Llama-3.2-3B-Instruct-GGUF", ("bartowski/Llama-3.2-3B-Instruct-GGUF", None)),
        ("bartowski/Llama-3.2-3B-Instruct-GGUF:q4_k_m", ("bartowski/Llama-3.2-3B-Instruct-GGUF", "Q4_K_M")),
        ("https://huggingface.co/bartowski/Model-GGUF", ("bartowski/Model-GGUF", None)),
        ("hf.co/bartowski/Model-GGUF", ("bartowski/Model-GGUF", None)),
    ],
)
def test_parse_target_accepts_common_forms(text, expected):
    assert pulling.parse_target(text) == expected


@pytest.mark.parametrize("text", ["", "llama", "a/b/c", "owner/repo name", "owner/repo/tree/main"])
def test_parse_target_rejects_bad_input(text):
    with pytest.raises(PullError):
        pulling.parse_target(text)


def test_quant_is_read_from_filename():
    assert pulling.quant_of("Llama-3.2-3B-Instruct-Q4_K_M.gguf") == "Q4_K_M"
    assert pulling.quant_of("model-IQ4_XS.gguf") == "IQ4_XS"
    assert pulling.quant_of("model-f16.gguf") == "F16"
    assert pulling.quant_of("model.gguf") is None


def test_pick_file_prefers_q4_k_m():
    assert pulling.pick_file(FILES)["path"] == "Model-Q4_K_M.gguf"


def test_pick_file_uses_requested_quant():
    assert pulling.pick_file(FILES, "Q8_0")["path"] == "Model-Q8_0.gguf"


def test_pick_file_unknown_quant_is_friendly_error():
    with pytest.raises(PullError, match="no Q5_K_M file"):
        pulling.pick_file(FILES, "Q5_K_M")


def test_pick_file_falls_back_to_smallest_when_no_preferred():
    files = [{"path": "m-IQ1_M.gguf", "size": 500}, {"path": "m-IQ2_M.gguf", "size": 900}]
    assert pulling.pick_file(files)["path"] == "m-IQ1_M.gguf"


def test_check_fits_allows_model_under_half_of_ram():
    pulling.check_fits(2 * GB, 8 * GB)  # no exception means it fits


def test_check_fits_refuses_model_over_half_of_ram():
    with pytest.raises(PullError, match="won't download"):
        pulling.check_fits(5 * GB, 8 * GB)


def test_plan_download_builds_ollama_name(monkeypatch):
    monkeypatch.setattr(hub, "list_gguf_files", lambda repo: FILES)
    plan = pulling.plan_download("owner/Model-GGUF", 8 * GB)
    assert plan.ollama_name == "hf.co/owner/Model-GGUF:Q4_K_M"
    assert plan.size_bytes == int(2.0 * GB)


def test_plan_download_refuses_big_model_before_downloading(monkeypatch):
    big = [{"path": "m-Q4_K_M.gguf", "size": 9 * GB}]
    monkeypatch.setattr(hub, "list_gguf_files", lambda repo: big)
    with pytest.raises(PullError, match="won't download"):
        pulling.plan_download("owner/Big-GGUF", 8 * GB)


def test_plan_download_turns_hub_error_into_pull_error(monkeypatch):
    def broken(repo):
        raise hub.HubError("I can't reach Hugging Face.")

    monkeypatch.setattr(hub, "list_gguf_files", broken)
    with pytest.raises(PullError, match="can't reach Hugging Face"):
        pulling.plan_download("owner/Model-GGUF", 8 * GB)


def test_list_gguf_files_keeps_only_gguf(monkeypatch):
    tree = [
        {"type": "file", "path": "README.md", "size": 10},
        {"type": "file", "path": "m-Q4_K_M.gguf", "size": 2 * GB},
        {"type": "directory", "path": "onnx"},
    ]
    monkeypatch.setattr(hub, "_get_json", lambda url, params=None: tree)
    files = hub.list_gguf_files("owner/m-GGUF")
    assert files == [{"path": "m-Q4_K_M.gguf", "size": 2 * GB}]


def test_list_gguf_files_without_gguf_is_error(monkeypatch):
    monkeypatch.setattr(hub, "_get_json", lambda url, params=None: [{"type": "file", "path": "a.txt"}])
    with pytest.raises(hub.HubError, match="no GGUF files"):
        hub.list_gguf_files("owner/empty")


def test_pull_model_reports_progress_in_steps(monkeypatch):
    chunks = [
        {"status": "pulling manifest"},
        {"digest": "sha256:a", "total": 100, "completed": 0},
        {"digest": "sha256:a", "total": 100, "completed": 25},
        {"digest": "sha256:a", "total": 100, "completed": 60},
        {"digest": "sha256:a", "total": 100, "completed": 100},
        {"status": "success"},
    ]
    monkeypatch.setattr(pulling.ollama, "pull", lambda name, stream=False: iter(chunks))
    seen = []
    pulling.pull_model("hf.co/owner/Model-GGUF:Q4_K_M", on_progress=seen.append)
    assert seen == [0, 25, 60, 100]


def test_pull_model_connection_error_is_friendly(monkeypatch):
    def broken(name, stream=False):
        raise ConnectionError("refused")

    monkeypatch.setattr(pulling.ollama, "pull", broken)
    with pytest.raises(PullError, match="can't reach Ollama"):
        pulling.pull_model("hf.co/owner/Model-GGUF:Q4_K_M")


def test_pull_model_missing_model_is_friendly(monkeypatch):
    def broken(name, stream=False):
        raise ollama.ResponseError("file does not exist", 404)

    monkeypatch.setattr(pulling.ollama, "pull", broken)
    with pytest.raises(PullError, match="couldn't find that model"):
        pulling.pull_model("hf.co/owner/Missing-GGUF:Q4_K_M")