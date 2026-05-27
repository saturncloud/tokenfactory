"""Token Factory in-pod shim.

Atlas renders an axolotl YAML and writes it into the container at
$TF_AXOLOTL_CONFIG_PATH (default: ~/axolotl-config.yaml). This script runs
`axolotl train <config>`, then registers the resulting checkpoint with Atlas
as an Artifact.

Everything substantive — model family defaults, dataset format, LoRA
hyperparameters, experiment tracking integration — lives in the rendered YAML
and is axolotl's problem. The shim is deliberately dumb.

Exit codes:
  0 — axolotl succeeded; artifact registered (the registration callback may
      or may not have landed cleanly, but bytes are on disk and Atlas will
      reconcile)
  1 — axolotl failed, or its outputs were incomplete; an error artifact was
      best-effort registered
  2 — config error (missing env, missing/invalid YAML)
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from io import TextIOBase
from pathlib import Path
from typing import IO, Any, Optional

import yaml

from . import __version__
from .atlas_client import (
    CallbackConfig,
    build_error_create,
    build_location,
    build_success_create,
    post_artifact_error,
    post_artifact_success,
)
from .errors import ConfigError, RegistrationError, TrainingError
from .logging_setup import setup_logging

log = logging.getLogger("saturn_tokenfactory")

EXIT_OK = 0
EXIT_TRAINING = 1
EXIT_CONFIG = 2

DEFAULT_CONFIG_PATH = Path.home() / "axolotl-config.yaml"
TAIL_BYTES_FOR_ERROR = 4000


def _image_tag() -> str:
    return os.environ.get("TF_IMAGE_TAG", f"saturn_tokenfactory@{__version__}")


def _required(name: str) -> str:
    val = os.environ.get(name)
    if not val:
        raise ConfigError(f"Required env var missing: {name}")
    return val


def _optional(name: str) -> Optional[str]:
    val = os.environ.get(name)
    return val if val else None


def _resolve_config_path() -> Path:
    raw = os.environ.get("TF_AXOLOTL_CONFIG_PATH")
    path = Path(raw) if raw else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise ConfigError(f"Axolotl config not found at {path}")
    return path


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        doc = yaml.safe_load(path.read_text())
    except yaml.YAMLError as e:
        raise ConfigError(f"Could not parse axolotl YAML at {path}: {e}") from e
    if not isinstance(doc, dict):
        raise ConfigError(f"Axolotl YAML at {path} did not parse to a mapping")
    return doc


def _resolve_output_dir(config: dict[str, Any]) -> Path:
    raw = config.get("output_dir")
    if not raw or not isinstance(raw, str):
        raise ConfigError("Axolotl YAML is missing a string `output_dir:` key")
    return Path(raw)


def _resolve_base_model(config: dict[str, Any]) -> str:
    raw = config.get("base_model")
    if not isinstance(raw, str) or not raw:
        raise ConfigError("Axolotl YAML is missing a string `base_model:` key")
    return raw


class _Tee(TextIOBase):
    """Write text to all of the given streams. Used to fan out axolotl output."""

    def __init__(self, *streams: IO[str]) -> None:
        self._streams = streams

    def write(self, data: str) -> int:  # type: ignore[override]
        for s in self._streams:
            try:
                s.write(data)
                s.flush()
            except Exception:  # noqa: BLE001 — never let a tee target sink the run
                pass
        return len(data)

    def flush(self) -> None:  # type: ignore[override]
        for s in self._streams:
            try:
                s.flush()
            except Exception:  # noqa: BLE001
                pass


def _run_axolotl(config_path: Path, output_dir: Path) -> int:
    """Invoke `axolotl train <config>`, tee'ing output to stdout and training.log.

    Returns axolotl's exit code.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "training.log"
    log.info("Launching axolotl: config=%s log=%s", config_path, log_path)
    with log_path.open("a", buffering=1) as log_file:  # line-buffered
        tee_out = _Tee(sys.stdout, log_file)
        tee_err = _Tee(sys.stderr, log_file)
        proc = subprocess.Popen(
            ["axolotl", "train", str(config_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        # Read both streams concurrently via threads so neither blocks.
        import threading

        def _pump(src: IO[str], dst: _Tee) -> None:
            for line in iter(src.readline, ""):
                dst.write(line)
            src.close()

        t_out = threading.Thread(target=_pump, args=(proc.stdout, tee_out), daemon=True)
        t_err = threading.Thread(target=_pump, args=(proc.stderr, tee_err), daemon=True)
        t_out.start()
        t_err.start()
        rc = proc.wait()
        t_out.join()
        t_err.join()
    log.info("axolotl exited with code %d", rc)
    return rc


def _read_trainer_state(output_dir: Path) -> dict[str, Any]:
    path = output_dir / "trainer_state.json"
    if not path.exists():
        raise TrainingError(f"axolotl finished but {path} is missing")
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise TrainingError(f"trainer_state.json is malformed: {e}") from e


def _final_metrics(state: dict[str, Any]) -> dict[str, float]:
    """Pull the final train + eval metrics out of trainer_state.log_history."""
    metrics: dict[str, float] = {}
    history = state.get("log_history") or []
    # Walk in reverse for both buckets so we get the latest values.
    last_train: dict[str, Any] = {}
    last_eval: dict[str, Any] = {}
    for entry in reversed(history):
        if not last_train and "loss" in entry:
            last_train = entry
        if not last_eval and "eval_loss" in entry:
            last_eval = entry
        if last_train and last_eval:
            break
    for src in (last_train, last_eval):
        for k, v in src.items():
            if k in {"step", "epoch"}:
                continue
            try:
                metrics[k] = float(v)
            except (TypeError, ValueError):
                continue
    return metrics


def _verify_adapter(output_dir: Path) -> None:
    """Confirm axolotl wrote the artifacts we expect."""
    candidates = [
        output_dir / "adapter_model.safetensors",
        output_dir / "model.safetensors",  # full-finetune case (out of MVP scope but harmless)
        output_dir / "adapter_model.bin",  # legacy
    ]
    if not any(p.exists() for p in candidates):
        raise TrainingError(
            f"axolotl exited 0 but no adapter/model file found in {output_dir} "
            f"(looked for: {[p.name for p in candidates]})"
        )


def _tail_log(output_dir: Path, n_bytes: int = TAIL_BYTES_FOR_ERROR) -> str:
    path = output_dir / "training.log"
    if not path.exists():
        return ""
    try:
        size = path.stat().st_size
        with path.open("rb") as f:
            if size > n_bytes:
                f.seek(-n_bytes, 2)
            data = f.read()
        return data.decode("utf-8", errors="replace")
    except OSError:
        return ""


def _callback_config() -> Optional[CallbackConfig]:
    base_url = _optional("SATURN_BASE_URL")
    token = _optional("SATURN_TOKEN")
    resource_id = _optional("SATURN_RESOURCE_ID")
    if not (base_url and token and resource_id):
        log.info(
            "Atlas callback skipped (missing SATURN_BASE_URL / SATURN_TOKEN / SATURN_RESOURCE_ID)"
        )
        return None
    return CallbackConfig(
        base_url=base_url,
        token=token,
        # One artifact per Saturn resource. Re-runs are new resources, so the
        # key is unique across distinct user-initiated runs. Pod restarts for
        # the *same* resource collide on this key and get deduped server-side.
        idempotency_key=resource_id,
    )


def _post_success(
    resource_id: str,
    base_model: str,
    state: dict[str, Any],
    cb_cfg: CallbackConfig,
) -> None:
    # The tf-jobs SharedFolder is mounted at its root; the per-job subdir is
    # ``<resource_id>/`` (which is what axolotl's `output_dir` resolves to via
    # envsubst against ${SATURN_RESOURCE_ID}). So the artifact location is
    # ``sf:<sf_id>/<resource_id>/`` — no separate relpath env var.
    sf_id = _required("TF_OUTPUT_SF_ID")
    body = build_success_create(
        saturn_resource_id=resource_id,
        location=build_location(sf_id, resource_id),
        base_model=base_model,
        global_step=int(state.get("global_step") or 0),
        epoch=float(state.get("epoch") or 0.0),
        metrics=_final_metrics(state),
        script_version=_image_tag(),
    )
    try:
        post_artifact_success(body, cb_cfg)
    except RegistrationError as e:
        log.warning("Atlas success callback failed; Atlas will reconcile: %s", e)


def _post_error(
    resource_id: str,
    base_model: str,
    err: BaseException,
    cb_cfg: CallbackConfig,
    extra: str = "",
) -> None:
    msg = (str(err) + ("\n\n" + extra if extra else ""))[:4000]
    body = build_error_create(
        saturn_resource_id=resource_id,
        base_model=base_model,
        error_type=type(err).__name__,
        error_message=msg,
        script_version=_image_tag(),
    )
    try:
        post_artifact_error(body, cb_cfg)
    except Exception as e:  # noqa: BLE001 — never let the error callback mask the original
        log.warning("Atlas error callback itself failed: %s", e)


def run() -> int:
    setup_logging()
    log.info("saturn_tokenfactory shim starting (image=%s)", _image_tag())

    try:
        config_path = _resolve_config_path()
        config = _load_yaml(config_path)
        output_dir = _resolve_output_dir(config)
        base_model = _resolve_base_model(config)
    except ConfigError as e:
        log.error("Config error: %s", e)
        # We can't post an error callback without env vars; if they're set,
        # try anyway so the UI surfaces something.
        cb_cfg = _callback_config()
        resource_id = _optional("SATURN_RESOURCE_ID") or "unknown"
        if cb_cfg is not None:
            _post_error(resource_id, base_model="unknown", err=e, cb_cfg=cb_cfg)
        return EXIT_CONFIG

    cb_cfg = _callback_config()
    resource_id = _optional("SATURN_RESOURCE_ID") or "unknown"

    rc = _run_axolotl(config_path, output_dir)

    if rc != 0:
        err = TrainingError(f"axolotl exited with code {rc}")
        log.error("%s", err)
        if cb_cfg is not None:
            _post_error(resource_id, base_model, err, cb_cfg, extra=_tail_log(output_dir))
        return EXIT_TRAINING

    try:
        state = _read_trainer_state(output_dir)
        _verify_adapter(output_dir)
    except TrainingError as e:
        log.error("Post-axolotl verification failed: %s", e)
        if cb_cfg is not None:
            _post_error(resource_id, base_model, e, cb_cfg, extra=_tail_log(output_dir))
        return EXIT_TRAINING

    if cb_cfg is not None:
        _post_success(resource_id, base_model, state, cb_cfg)
    log.info("saturn_tokenfactory shim completed successfully")
    return EXIT_OK


def main() -> None:
    sys.exit(run())


if __name__ == "__main__":
    main()
