"""Environment parsing, validation, and config.json rendering.

The env is the source of truth for hyperparameters. config.json is a rendered
copy written to the output mount for recovery/portability; the script does
not read it back as input.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .errors import ConfigError

REQUIRED_VARS = (
    "TF_BASE_MODEL",
    "TF_DATASET_PATH",
    "TF_OUTPUT_PATH",
    "TF_OUTPUT_SF_ID",
    "TF_OUTPUT_SF_RELPATH",
    "TF_LEARNING_RATE",
    "TF_EPOCHS",
    "TF_BATCH_SIZE",
    "TF_LORA_RANK",
    "TF_LORA_ALPHA",
)


@dataclass(frozen=True)
class Hyperparameters:
    learning_rate: float
    epochs: int
    batch_size: int
    lora_rank: int
    lora_alpha: int
    lora_dropout: float
    lora_target_modules: Optional[list[str]]  # None = family default
    max_seq_length: int
    grad_accum_steps: int
    warmup_ratio: float
    weight_decay: float
    lr_scheduler: str
    save_strategy: str
    save_steps: int
    eval_split: float
    seed: int
    dtype: Optional[str]  # None = family default
    quantization: str
    attn_implementation: Optional[str]  # None = family default


@dataclass(frozen=True)
class SaturnInfo:
    resource_id: Optional[str]
    base_url: Optional[str]
    has_token: bool  # don't store the token itself
    output_sf_id: str
    output_sf_relpath: str


@dataclass(frozen=True)
class MLflowInfo:
    tracking_uri: Optional[str]
    experiment_name: str


@dataclass(frozen=True)
class Config:
    base_model: str
    dataset_path: Path
    output_path: Path
    dataset_format: str  # "auto" or one of the supported names
    hf_token: Optional[str]
    hyperparameters: Hyperparameters
    saturn: SaturnInfo
    mlflow: MLflowInfo


def _require(name: str) -> str:
    val = os.environ.get(name)
    if val is None or val == "":
        raise ConfigError(f"Required env var missing: {name}")
    return val


def _coerce(name: str, raw: str, kind: type) -> Any:
    try:
        if kind is bool:
            return raw.strip().lower() in ("1", "true", "yes", "on")
        return kind(raw)
    except (TypeError, ValueError) as e:
        raise ConfigError(f"Env var {name}={raw!r} could not be parsed as {kind.__name__}: {e}")


def _opt(name: str, default: Any, kind: type) -> Any:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return _coerce(name, raw, kind)


def _opt_str_or_none(name: str) -> Optional[str]:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return None
    return raw


def _parse_target_modules(raw: Optional[str]) -> Optional[list[str]]:
    if raw is None or raw == "":
        return None
    return [part.strip() for part in raw.split(",") if part.strip()]


def load_config() -> Config:
    """Parse env into a typed Config. Raises ConfigError on missing/bad vars."""
    missing = [name for name in REQUIRED_VARS if not os.environ.get(name)]
    if missing:
        raise ConfigError("Required env vars missing: " + ", ".join(missing))

    save_strategy = _opt("TF_SAVE_STRATEGY", "epoch", str)
    if save_strategy not in ("epoch", "steps"):
        raise ConfigError(f"TF_SAVE_STRATEGY must be 'epoch' or 'steps', got {save_strategy!r}")

    quantization = _opt("TF_QUANTIZATION", "none", str)
    if quantization not in ("none", "4bit"):
        raise ConfigError(f"TF_QUANTIZATION must be 'none' or '4bit', got {quantization!r}")

    dataset_format = _opt("TF_DATASET_FORMAT", "auto", str)
    if dataset_format not in ("auto", "conversational", "instruction", "text"):
        raise ConfigError(f"TF_DATASET_FORMAT invalid: {dataset_format!r}")

    attn = _opt_str_or_none("TF_ATTN_IMPLEMENTATION")
    if attn is not None and attn not in ("sdpa", "flash_attention_2", "eager"):
        raise ConfigError(f"TF_ATTN_IMPLEMENTATION invalid: {attn!r}")

    dtype = _opt_str_or_none("TF_DTYPE")
    if dtype is not None and dtype not in ("bfloat16", "float16", "float32"):
        raise ConfigError(f"TF_DTYPE invalid: {dtype!r}")

    hp = Hyperparameters(
        learning_rate=_coerce("TF_LEARNING_RATE", _require("TF_LEARNING_RATE"), float),
        epochs=_coerce("TF_EPOCHS", _require("TF_EPOCHS"), int),
        batch_size=_coerce("TF_BATCH_SIZE", _require("TF_BATCH_SIZE"), int),
        lora_rank=_coerce("TF_LORA_RANK", _require("TF_LORA_RANK"), int),
        lora_alpha=_coerce("TF_LORA_ALPHA", _require("TF_LORA_ALPHA"), int),
        lora_dropout=_opt("TF_LORA_DROPOUT", 0.05, float),
        lora_target_modules=_parse_target_modules(_opt_str_or_none("TF_LORA_TARGET_MODULES")),
        max_seq_length=_opt("TF_MAX_SEQ_LENGTH", 2048, int),
        grad_accum_steps=_opt("TF_GRAD_ACCUM_STEPS", 1, int),
        warmup_ratio=_opt("TF_WARMUP_RATIO", 0.03, float),
        weight_decay=_opt("TF_WEIGHT_DECAY", 0.0, float),
        lr_scheduler=_opt("TF_LR_SCHEDULER", "cosine", str),
        save_strategy=save_strategy,
        save_steps=_opt("TF_SAVE_STEPS", 500, int),
        eval_split=_opt("TF_EVAL_SPLIT", 0.0, float),
        seed=_opt("TF_SEED", 42, int),
        dtype=dtype,
        quantization=quantization,
        attn_implementation=attn,
    )

    saturn = SaturnInfo(
        resource_id=_opt_str_or_none("SATURN_RESOURCE_ID"),
        base_url=_opt_str_or_none("SATURN_BASE_URL"),
        has_token="SATURN_TOKEN" in os.environ and os.environ["SATURN_TOKEN"] != "",
        output_sf_id=_require("TF_OUTPUT_SF_ID"),
        output_sf_relpath=_require("TF_OUTPUT_SF_RELPATH").strip("/"),
    )

    mlflow = MLflowInfo(
        tracking_uri=_opt_str_or_none("MLFLOW_TRACKING_URI"),
        experiment_name=_opt("MLFLOW_EXPERIMENT_NAME", "token-factory", str),
    )

    return Config(
        base_model=_require("TF_BASE_MODEL"),
        dataset_path=Path(_require("TF_DATASET_PATH")),
        output_path=Path(_require("TF_OUTPUT_PATH")),
        dataset_format=dataset_format,
        hf_token=_opt_str_or_none("TF_HF_TOKEN"),
        hyperparameters=hp,
        saturn=saturn,
        mlflow=mlflow,
    )


def render_config_json(
    cfg: Config,
    *,
    model_family: str,
    image_tag: str,
    previous_attempts: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Build the config.json document. Pure — does not touch disk."""
    return {
        "schema_version": 1,
        "base_model": cfg.base_model,
        "model_family": model_family,
        "training_type": "lora-sft",
        "hyperparameters": asdict(cfg.hyperparameters),
        "dataset": {
            "path": str(cfg.dataset_path),
            "format": cfg.dataset_format,
        },
        "saturn": {
            "resource_id": cfg.saturn.resource_id,
            "image": image_tag,
            "output_sf_id": cfg.saturn.output_sf_id,
            "output_sf_relpath": cfg.saturn.output_sf_relpath,
        },
        "started_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "previous_attempts": previous_attempts or [],
    }


def write_config_json(cfg: Config, doc: dict[str, Any]) -> Path:
    """Write config.json to the output mount. Creates the output dir if needed."""
    cfg.output_path.mkdir(parents=True, exist_ok=True)
    path = cfg.output_path / "config.json"
    path.write_text(json.dumps(doc, indent=2, sort_keys=False))
    return path


def read_existing_config_json(output_path: Path) -> Optional[dict[str, Any]]:
    """Return the prior config.json if present, else None. Used for drift detection."""
    path = output_path / "config.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None


# Hyperparameter keys that, if changed across attempts, invalidate resume.
RESUME_INVALIDATING_KEYS = (
    ("base_model",),
    ("hyperparameters", "lora_rank"),
    ("hyperparameters", "lora_alpha"),
    ("hyperparameters", "max_seq_length"),
    ("hyperparameters", "lora_target_modules"),
    ("hyperparameters", "quantization"),
)


def _get_nested(d: dict[str, Any], path: tuple[str, ...]) -> Any:
    cur: Any = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def check_resume_drift(prior: dict[str, Any], current: dict[str, Any]) -> list[str]:
    """Return a list of human-readable drift descriptions; empty if safe to resume."""
    diffs: list[str] = []
    for key_path in RESUME_INVALIDATING_KEYS:
        old = _get_nested(prior, key_path)
        new = _get_nested(current, key_path)
        if old != new:
            diffs.append(f"{'.'.join(key_path)}: {old!r} -> {new!r}")
    return diffs
