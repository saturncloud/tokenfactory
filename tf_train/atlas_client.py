"""HTTP client for the Atlas artifact-registration callback."""

from __future__ import annotations

import json
import logging
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Optional

from .errors import RegistrationError

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class CallbackConfig:
    base_url: str
    token: str
    idempotency_key: str
    timeout_sec: float = 30.0
    max_attempts: int = 5
    base_backoff_sec: float = 1.0
    max_backoff_sec: float = 30.0


def build_location(sf_id: str, sf_relpath: str, checkpoint_subpath: str) -> str:
    """Compose the sf:<id>/<path> wire-format location string.

    `checkpoint_subpath` is the path under sf_relpath (e.g. 'checkpoints/checkpoint-1875').
    """
    relpath = sf_relpath.strip("/")
    sub = checkpoint_subpath.strip("/")
    return f"sf:{sf_id}/{relpath}/{sub}"


def build_success_payload(
    *,
    saturn_resource_id: Optional[str],
    location: str,
    base_model: str,
    model_family: str,
    global_step: int,
    epoch: float,
    metrics: dict[str, float],
    hyperparameters: dict[str, Any],
    mlflow_run: Optional[dict[str, str]],
    script_version: str,
) -> dict[str, Any]:
    name = f"ft-{saturn_resource_id}" if saturn_resource_id else "ft-unknown"
    metadata: dict[str, Any] = {
        "base_model": base_model,
        "model_family": model_family,
        "training_type": "lora-sft",
        "global_step": global_step,
        "epoch": epoch,
        "is_final": True,
        "metrics": metrics,
        "hyperparameters": hyperparameters,
        "script_version": script_version,
    }
    if mlflow_run:
        metadata["mlflow"] = mlflow_run
    return {
        "name": name,
        "kind": "checkpoint",
        "location": location,
        "producer_id": saturn_resource_id,
        "status": "ready",
        "metadata": metadata,
    }


def build_error_payload(
    *,
    saturn_resource_id: Optional[str],
    base_model: str,
    error_type: str,
    error_message: str,
    script_version: str,
) -> dict[str, Any]:
    name = f"ft-{saturn_resource_id}" if saturn_resource_id else "ft-unknown"
    return {
        "name": name,
        "kind": "checkpoint",
        "location": None,
        "producer_id": saturn_resource_id,
        "status": "error",
        "metadata": {
            "base_model": base_model,
            "error": {"type": error_type, "message": error_message},
            "script_version": script_version,
        },
    }


def _post(url: str, body: dict[str, Any], headers: dict[str, str], timeout: float):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST", headers=headers)
    return urllib.request.urlopen(req, timeout=timeout)  # noqa: S310 — controlled URL


def _backoff_sleep(attempt: int, base: float, cap: float) -> None:
    delay = min(cap, base * (2 ** (attempt - 1)))
    delay = delay * (0.5 + random.random())  # jitter
    time.sleep(delay)


def post_artifact(
    payload: dict[str, Any],
    cfg: CallbackConfig,
    *,
    best_effort: bool = False,
) -> None:
    """POST payload to {base_url}/api/artifacts with retry.

    With best_effort=True, only 2 attempts and exceptions are logged not raised.
    Used for the failure-path callback (§7.4 of DESIGN.md).
    """
    url = cfg.base_url.rstrip("/") + "/api/artifacts"
    headers = {
        "Authorization": f"Bearer {cfg.token}",
        "Content-Type": "application/json",
        "Idempotency-Key": cfg.idempotency_key,
    }
    attempts = 2 if best_effort else cfg.max_attempts

    last_err: Optional[BaseException] = None
    for attempt in range(1, attempts + 1):
        try:
            with _post(url, payload, headers, cfg.timeout_sec) as resp:
                status = resp.status
                if 200 <= status < 300:
                    log.info("Artifact registered with Atlas (status=%d)", status)
                    return
                # Non-2xx that didn't raise — shouldn't happen with urllib, but be safe.
                raise urllib.error.HTTPError(url, status, "non-2xx", resp.headers, None)
        except urllib.error.HTTPError as e:
            last_err = e
            if 400 <= e.code < 500:
                body = e.read().decode("utf-8", errors="replace")
                msg = f"Atlas rejected callback ({e.code}): {body}"
                if best_effort:
                    log.warning(msg)
                    return
                raise RegistrationError(msg) from e
            log.warning("Atlas callback attempt %d failed: %s", attempt, e)
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last_err = e
            log.warning("Atlas callback attempt %d failed: %s", attempt, e)

        if attempt < attempts:
            _backoff_sleep(attempt, cfg.base_backoff_sec, cfg.max_backoff_sec)

    msg = f"Atlas callback failed after {attempts} attempts: {last_err}"
    if best_effort:
        log.warning(msg)
        return
    raise RegistrationError(msg)
