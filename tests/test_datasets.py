import json
from pathlib import Path

import pytest

from tf_train.datasets import (
    detect_format,
    discover_jsonl,
    resolve_format,
    to_messages,
)
from tf_train.errors import DatasetError


def _write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_discover_jsonl_finds_recursively(tmp_path):
    _write_jsonl(tmp_path / "a.jsonl", [{"text": "x"}])
    _write_jsonl(tmp_path / "sub" / "b.jsonl", [{"text": "y"}])
    files = discover_jsonl(tmp_path)
    assert len(files) == 2
    assert {p.name for p in files} == {"a.jsonl", "b.jsonl"}


def test_discover_jsonl_ignores_hidden(tmp_path):
    _write_jsonl(tmp_path / ".hidden.jsonl", [{"text": "x"}])
    _write_jsonl(tmp_path / "a.jsonl", [{"text": "y"}])
    files = discover_jsonl(tmp_path)
    assert [p.name for p in files] == ["a.jsonl"]


def test_discover_jsonl_raises_when_empty(tmp_path):
    with pytest.raises(DatasetError):
        discover_jsonl(tmp_path)


def test_discover_jsonl_raises_when_missing(tmp_path):
    with pytest.raises(DatasetError):
        discover_jsonl(tmp_path / "nope")


def test_detect_conversational():
    sample = {"messages": [{"role": "user", "content": "hi"}]}
    assert detect_format(sample) == "conversational"


def test_detect_instruction_prompt_completion():
    sample = {"prompt": "p", "completion": "c"}
    assert detect_format(sample) == "instruction"


def test_detect_instruction_alpaca():
    sample = {"instruction": "do the thing", "input": "with this", "output": "result"}
    assert detect_format(sample) == "instruction"


def test_detect_text():
    sample = {"text": "raw text"}
    assert detect_format(sample) == "text"


def test_detect_unknown_raises():
    with pytest.raises(DatasetError) as exc:
        detect_format({"foo": "bar"})
    assert "format" in str(exc.value).lower()


def test_resolve_format_auto(tmp_path):
    p = tmp_path / "a.jsonl"
    _write_jsonl(p, [{"messages": [{"role": "user", "content": "x"}]}])
    assert resolve_format("auto", [p]) == "conversational"


def test_resolve_format_explicit_overrides_auto(tmp_path):
    p = tmp_path / "a.jsonl"
    _write_jsonl(p, [{"text": "x"}])
    assert resolve_format("text", [p]) == "text"


def test_resolve_format_invalid_explicit():
    with pytest.raises(DatasetError):
        resolve_format("parquet", [])


def test_to_messages_prompt_completion():
    out = to_messages({"prompt": "p", "completion": "c"}, "instruction")
    assert out == [
        {"role": "user", "content": "p"},
        {"role": "assistant", "content": "c"},
    ]


def test_to_messages_alpaca_with_input():
    out = to_messages(
        {"instruction": "Translate", "input": "Hello", "output": "Bonjour"},
        "instruction",
    )
    assert out[0]["role"] == "user"
    assert "Translate" in out[0]["content"] and "Hello" in out[0]["content"]
    assert out[1] == {"role": "assistant", "content": "Bonjour"}


def test_to_messages_alpaca_without_input():
    out = to_messages({"instruction": "Be poetic", "output": "ok"}, "instruction")
    assert out[0]["content"] == "Be poetic"
    assert out[1]["content"] == "ok"


def test_to_messages_conversational_passthrough():
    msgs = [{"role": "user", "content": "x"}]
    out = to_messages({"messages": msgs}, "conversational")
    assert out is msgs
