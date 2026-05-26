"""manifest.json builder + writer."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .config import Config


def build_manifest(
    *,
    cfg: Config,
    model_family: str,
    checkpoints: list[dict[str, Any]],
    final_checkpoint: Optional[str],
    metrics: dict[str, float],
    mlflow_run: Optional[dict[str, str]],
    started_at: str,
    status: str = "ready",
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "schema_version": 1,
        "status": status,
        "base_model": cfg.base_model,
        "model_family": model_family,
        "training_type": "lora-sft",
        "checkpoints": checkpoints,
        "final_checkpoint": final_checkpoint,
        "metrics": metrics,
        "started_at": started_at,
        "finished_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    if mlflow_run:
        doc["mlflow"] = mlflow_run
    return doc


def write_manifest(output_path: Path, doc: dict[str, Any]) -> Path:
    path = output_path / "manifest.json"
    path.write_text(json.dumps(doc, indent=2))
    return path
