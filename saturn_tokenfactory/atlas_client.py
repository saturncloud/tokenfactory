"""Atlas artifact-registration client, built on the saturn-api SDK.

The shim calls Atlas once on terminal completion:

  - On *successful* training, create an artifact (server returns it in `pending`),
    then PATCH it to `ready`.
  - On *soft* (in-pod) training failure, create an artifact + PATCH to `error`,
    best-effort.
  - On *hard* failure (pod killed, OOM, eviction), no callback fires; Atlas's
    job reconciler converges the artifact row itself.

The two-call create-then-PATCH dance is required because `ArtifactCreate`
does not accept a status field — the server always creates rows as `pending`,
and terminal state is set via PATCH.

saturn-api is async-only. This module exposes a synchronous wrapper that owns
one event loop per top-level call so the (synchronous) shim can use it
without an event loop of its own.
"""

from __future__ import annotations

import asyncio
import logging
import random
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional

from saturn_api import ApiClient, ApiException, ArtifactsApi, Configuration
from saturn_api.models import (
    ArtifactCreate,
    ArtifactKind,
    ArtifactStatus,
    ArtifactUpdate,
)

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


def build_location(sf_id: str, sf_relpath: str, checkpoint_subpath: str = "") -> str:
    """Compose the sf:<id>/<path> wire-format location string.

    `checkpoint_subpath` is optional — pass "" if the output directory itself
    is the registered location.
    """
    relpath = sf_relpath.strip("/")
    sub = checkpoint_subpath.strip("/")
    if sub:
        return f"sf:{sf_id}/{relpath}/{sub}"
    return f"sf:{sf_id}/{relpath}"


def _producer(saturn_resource_id: Optional[str]) -> Optional[dict[str, Any]]:
    if not saturn_resource_id:
        return None
    # Atlas backfills name/kind from the resource_id; shipping just the id is enough.
    return {"id": saturn_resource_id, "kind": "deployment"}


def build_success_create(
    *,
    saturn_resource_id: Optional[str],
    location: str,
    base_model: str,
    global_step: int,
    epoch: float,
    metrics: dict[str, float],
    script_version: str,
) -> ArtifactCreate:
    """Build the ArtifactCreate body for a successful training run."""
    name = f"ft-{saturn_resource_id}" if saturn_resource_id else "ft-unknown"
    metadata: dict[str, Any] = {
        "base_model": base_model,
        "training_type": "lora-sft",
        "global_step": global_step,
        "epoch": epoch,
        "is_final": True,
        "metrics": metrics,
        "script_version": script_version,
    }
    return ArtifactCreate(
        name=name,
        kind=ArtifactKind.CHECKPOINT,
        location=location,
        producer=_producer(saturn_resource_id),
        metadata=metadata,
    )


def build_error_create(
    *,
    saturn_resource_id: Optional[str],
    base_model: str,
    error_type: str,
    error_message: str,
    script_version: str,
    location: Optional[str] = None,
) -> ArtifactCreate:
    """Build the ArtifactCreate body for a failed training run.

    ArtifactCreate.location is required; on failure we send a sentinel that
    points at the (unfinished) output directory.
    """
    name = f"ft-{saturn_resource_id}" if saturn_resource_id else "ft-unknown"
    return ArtifactCreate(
        name=name,
        kind=ArtifactKind.CHECKPOINT,
        location=location or f"sf:unknown/ft-{saturn_resource_id or 'unknown'}",
        producer=_producer(saturn_resource_id),
        metadata={
            "base_model": base_model,
            "error": {"type": error_type, "message": error_message},
            "script_version": script_version,
        },
    )


def _configuration(cfg: CallbackConfig) -> Configuration:
    return Configuration(host=cfg.base_url.rstrip("/"), access_token=cfg.token)


def _is_retriable(exc: BaseException) -> bool:
    if isinstance(exc, ApiException):
        status = exc.status or 0
        return status == 0 or status >= 500
    return True


async def _sleep_backoff(attempt: int, base: float, cap: float) -> None:
    delay = min(cap, base * (2 ** (attempt - 1)))
    delay = delay * (0.5 + random.random())
    await asyncio.sleep(delay)


async def _retry(
    description: str,
    cfg: CallbackConfig,
    *,
    best_effort: bool,
    make_coro: Callable[[], Awaitable[Any]],
) -> Any:
    """Invoke `make_coro()` with retries until success or budget exhaustion.

    `make_coro` returns a fresh coroutine on each attempt (coroutines are
    single-use). 4xx is non-retriable; 5xx / network errors retry with jittered
    exponential backoff. Best-effort mode caps at 2 attempts and never raises.
    """
    attempts = 2 if best_effort else cfg.max_attempts
    last_err: Optional[BaseException] = None
    for attempt in range(1, attempts + 1):
        try:
            return await make_coro()
        except ApiException as e:
            last_err = e
            status = e.status or 0
            if 400 <= status < 500:
                msg = f"{description} rejected by Atlas ({status}): {e.body!r}"
                if best_effort:
                    log.warning(msg)
                    return None
                raise RegistrationError(msg) from e
            log.warning("%s attempt %d failed: %s", description, attempt, e)
            if not _is_retriable(e):
                break
        except Exception as e:  # noqa: BLE001 — surface any network/timeout error
            last_err = e
            log.warning("%s attempt %d failed: %s", description, attempt, e)
        if attempt < attempts:
            await _sleep_backoff(attempt, cfg.base_backoff_sec, cfg.max_backoff_sec)
    msg = f"{description} failed after {attempts} attempts: {last_err}"
    if best_effort:
        log.warning(msg)
        return None
    raise RegistrationError(msg)


async def _create_and_patch(
    cfg: CallbackConfig,
    create_body: ArtifactCreate,
    terminal_status: ArtifactStatus,
    *,
    create_best_effort: bool,
) -> Optional[str]:
    """Create artifact (server defaults status to pending), then PATCH to terminal."""
    async with ApiClient(configuration=_configuration(cfg)) as client:
        api = ArtifactsApi(api_client=client)

        artifact = await _retry(
            "create artifact",
            cfg,
            best_effort=create_best_effort,
            make_coro=lambda: api.create(
                create_body,
                _headers={"Idempotency-Key": cfg.idempotency_key},
                _request_timeout=cfg.timeout_sec,
            ),
        )
        if artifact is None:
            return None
        artifact_id = getattr(artifact, "id", None)
        if not artifact_id:
            msg = f"create artifact returned no id: {artifact!r}"
            if create_best_effort:
                log.warning(msg)
                return None
            raise RegistrationError(msg)
        log.info("Atlas artifact created: id=%s", artifact_id)

        # Patch is always best-effort: if it fails Atlas's job reconciler will
        # converge the row to a terminal state from k8s pod state.
        await _retry(
            f"patch artifact {artifact_id} -> {terminal_status.value}",
            cfg,
            best_effort=True,
            make_coro=lambda: api.update(
                artifact_id,
                ArtifactUpdate(status=terminal_status),
                _headers={"Idempotency-Key": f"{cfg.idempotency_key}:{terminal_status.value}"},
                _request_timeout=cfg.timeout_sec,
            ),
        )
        return artifact_id


def post_artifact_success(create_body: ArtifactCreate, cfg: CallbackConfig) -> Optional[str]:
    """Create the artifact and PATCH it to READY. Raises on create failure."""
    return asyncio.run(
        _create_and_patch(cfg, create_body, ArtifactStatus.READY, create_best_effort=False),
    )


def post_artifact_error(create_body: ArtifactCreate, cfg: CallbackConfig) -> Optional[str]:
    """Best-effort error callback: create the artifact and PATCH to ERROR.

    Never raises. Returns the artifact id if create succeeded, else None.
    """
    return asyncio.run(
        _create_and_patch(cfg, create_body, ArtifactStatus.ERROR, create_best_effort=True),
    )
