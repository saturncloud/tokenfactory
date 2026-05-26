"""Dataset discovery, format detection, and loading for SFTTrainer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from .errors import DatasetError

SUPPORTED_FORMATS = ("conversational", "instruction", "text")

_INSTRUCTION_PROMPT_COMPLETION = ("prompt", "completion")
_INSTRUCTION_ALPACA = ("instruction", "output")


def discover_jsonl(dataset_path: Path) -> list[Path]:
    """Find all .jsonl files under dataset_path. Ignores hidden files and manifest.json."""
    if not dataset_path.exists():
        raise DatasetError(f"TF_DATASET_PATH does not exist: {dataset_path}")
    if not dataset_path.is_dir():
        raise DatasetError(f"TF_DATASET_PATH is not a directory: {dataset_path}")
    files: list[Path] = []
    for p in sorted(dataset_path.rglob("*.jsonl")):
        if p.name.startswith(".") or p.name == "manifest.json":
            continue
        files.append(p)
    if not files:
        raise DatasetError(f"No .jsonl files found under {dataset_path}")
    return files


def _first_nonempty_row(files: list[Path]) -> dict[str, Any]:
    for f in files:
        try:
            with f.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as e:
                        raise DatasetError(f"First row of {f} is not valid JSON: {e}")
                    if isinstance(row, dict):
                        return row
        except OSError as e:
            raise DatasetError(f"Could not read {f}: {e}")
    raise DatasetError("Dataset files contain no non-empty rows")


def detect_format(sample: dict[str, Any]) -> str:
    if "messages" in sample and isinstance(sample["messages"], list):
        return "conversational"
    if all(k in sample for k in _INSTRUCTION_PROMPT_COMPLETION):
        return "instruction"
    if all(k in sample for k in _INSTRUCTION_ALPACA):
        return "instruction"
    if "text" in sample and isinstance(sample["text"], str):
        return "text"
    raise DatasetError(
        "Could not detect dataset format. Expected one of: "
        "{'messages': [...]}, {'prompt', 'completion'}, "
        "{'instruction', 'output'}, or {'text': ...}. "
        f"First row keys: {sorted(sample.keys())}"
    )


def resolve_format(declared: str, files: list[Path]) -> str:
    if declared != "auto":
        if declared not in SUPPORTED_FORMATS:
            raise DatasetError(f"TF_DATASET_FORMAT={declared!r} is not supported")
        return declared
    return detect_format(_first_nonempty_row(files))


def _alpaca_to_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    instruction = row["instruction"]
    user_input = row.get("input", "")
    user_content = f"{instruction}\n\n{user_input}".strip() if user_input else instruction
    return [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": row["output"]},
    ]


def _prompt_completion_to_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": "user", "content": row["prompt"]},
        {"role": "assistant", "content": row["completion"]},
    ]


def to_messages(row: dict[str, Any], fmt: str) -> list[dict[str, str]]:
    """Convert a row to a messages list for chat-template application.

    For 'text' format this is not used — callers pass the text through directly.
    """
    if fmt == "conversational":
        return row["messages"]
    if fmt == "instruction":
        if "prompt" in row and "completion" in row:
            return _prompt_completion_to_messages(row)
        return _alpaca_to_messages(row)
    raise DatasetError(f"to_messages: unsupported format {fmt!r}")


def load_hf_dataset(files: list[Path], eval_split: float, seed: int):
    """Load .jsonl files into a HF Dataset (or DatasetDict if eval_split > 0).

    Imported lazily so config validation can be tested without HF deps.
    """
    from datasets import load_dataset  # type: ignore

    ds = load_dataset("json", data_files=[str(f) for f in files], split="train")
    if eval_split > 0.0:
        if not 0.0 < eval_split < 1.0:
            raise DatasetError(f"TF_EVAL_SPLIT must be in (0, 1), got {eval_split}")
        ds = ds.train_test_split(test_size=eval_split, seed=seed)
    return ds


def build_formatter(fmt: str, tokenizer):
    """Return a function row -> str suitable for SFTTrainer's formatting_func.

    For 'text', returns the text field. For 'conversational' and 'instruction',
    applies the tokenizer's chat template.
    """
    if fmt == "text":

        def fmt_text(row: dict[str, Any]) -> str:
            return row["text"]

        return fmt_text

    def fmt_chat(row: dict[str, Any]) -> str:
        messages = to_messages(row, fmt)
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)

    return fmt_chat


def apply_formatter_safely(ds, formatter, *, drop_threshold: float = 0.01):
    """Apply formatter to every row, dropping rows that raise. If the drop rate
    exceeds drop_threshold, raise DatasetError. Returns the formatted dataset
    with a single column 'text'."""
    total = len(ds)
    if total == 0:
        raise DatasetError("Dataset is empty after loading")

    dropped = 0

    def _map(row: dict[str, Any]) -> dict[str, Optional[str]]:
        nonlocal dropped
        try:
            return {"text": formatter(row)}
        except Exception:
            dropped += 1
            return {"text": None}

    mapped = ds.map(_map, desc="Applying chat template")
    mapped = mapped.filter(lambda r: r["text"] is not None)

    if dropped > 0:
        rate = dropped / total
        if rate > drop_threshold:
            raise DatasetError(
                f"{dropped}/{total} rows ({rate:.1%}) failed template application; "
                f"exceeds threshold of {drop_threshold:.1%}"
            )
    return mapped
