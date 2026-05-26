"""Detect a resumable checkpoint under $TF_OUTPUT_PATH/checkpoints/.

Handles HF Trainer's `checkpoint-<step>` directories. Corrupt checkpoints are
moved aside to `_failed_<name>/` so a fresh attempt isn't blocked.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Optional

CHECKPOINT_RE = re.compile(r"^checkpoint-(\d+)$")


def _checkpoint_step(p: Path) -> Optional[int]:
    m = CHECKPOINT_RE.match(p.name)
    if not m:
        return None
    return int(m.group(1))


def list_checkpoints(checkpoints_dir: Path) -> list[Path]:
    if not checkpoints_dir.exists():
        return []
    found: list[tuple[int, Path]] = []
    for p in checkpoints_dir.iterdir():
        if not p.is_dir():
            continue
        step = _checkpoint_step(p)
        if step is not None:
            found.append((step, p))
    return [p for _, p in sorted(found)]


def _is_valid_checkpoint(p: Path) -> bool:
    state = p / "trainer_state.json"
    if not state.exists():
        return False
    try:
        json.loads(state.read_text())
    except (json.JSONDecodeError, OSError):
        return False
    # PEFT writes adapter_model.safetensors; trainer state alone implies a
    # checkpoint dir exists, but require both for safety.
    if not any((p / name).exists() for name in ("adapter_model.safetensors", "adapter_model.bin")):
        return False
    return True


def _quarantine(p: Path) -> Path:
    target = p.parent / f"_failed_{p.name}"
    suffix = 0
    while target.exists():
        suffix += 1
        target = p.parent / f"_failed_{p.name}_{suffix}"
    shutil.move(str(p), str(target))
    return target


def find_resume_checkpoint(output_path: Path) -> Optional[Path]:
    """Return the latest valid checkpoint dir, or None.

    Side effect: corrupt checkpoint dirs are renamed to `_failed_*` so they
    don't interfere with the resume attempt or the next call.
    """
    checkpoints_dir = output_path / "checkpoints"
    candidates = list_checkpoints(checkpoints_dir)
    # Walk newest-first; quarantine any corrupt ones.
    for cand in reversed(candidates):
        if _is_valid_checkpoint(cand):
            return cand
        _quarantine(cand)
    return None


def read_trainer_state(checkpoint_dir: Path) -> dict:
    return json.loads((checkpoint_dir / "trainer_state.json").read_text())
