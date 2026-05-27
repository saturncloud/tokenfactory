"""Tests for the saturn-api-backed Atlas artifact client.

We mock at the ArtifactsApi boundary rather than running a real HTTP server.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from saturn_api import ApiException
from saturn_api.models import (
    ArtifactCreate,
    ArtifactKind,
    ArtifactStatus,
    ArtifactUpdate,
)

from saturn_tokenfactory import atlas_client
from saturn_tokenfactory.atlas_client import (
    CallbackConfig,
    build_error_create,
    build_location,
    build_success_create,
    post_artifact_error,
    post_artifact_success,
)
from saturn_tokenfactory.errors import RegistrationError

# --- pure builders ----------------------------------------------------------


def test_build_location():
    loc = build_location("sfabc", "jobs/dpl_xyz", "checkpoints/checkpoint-100")
    assert loc == "sf:sfabc/jobs/dpl_xyz/checkpoints/checkpoint-100"


def test_build_location_strips_slashes():
    loc = build_location("sfabc", "/jobs/dpl_xyz/", "/checkpoints/checkpoint-100/")
    assert loc == "sf:sfabc/jobs/dpl_xyz/checkpoints/checkpoint-100"


def test_build_location_without_subpath():
    """The directory itself is a valid registered location."""
    assert build_location("sfabc", "jobs/dpl_xyz") == "sf:sfabc/jobs/dpl_xyz"
    assert build_location("sfabc", "jobs/dpl_xyz", "") == "sf:sfabc/jobs/dpl_xyz"


def test_build_success_create_shape():
    body = build_success_create(
        saturn_resource_id="dpl_xyz",
        location="sf:sfabc/jobs/dpl_xyz",
        base_model="meta-llama/Llama-3.1-8B-Instruct",
        global_step=100,
        epoch=2.0,
        metrics={"loss": 0.5, "eval_loss": 0.6},
        script_version="tf-trainer:0.1.0",
    )
    assert isinstance(body, ArtifactCreate)
    assert body.kind == ArtifactKind.CHECKPOINT
    assert body.location == "sf:sfabc/jobs/dpl_xyz"
    assert body.producer == {"id": "dpl_xyz", "kind": "deployment"}
    assert body.name == "ft-dpl_xyz"
    md = body.metadata
    assert md is not None
    assert md["base_model"] == "meta-llama/Llama-3.1-8B-Instruct"
    assert md["global_step"] == 100
    assert md["epoch"] == 2.0
    assert md["is_final"] is True
    assert md["metrics"] == {"loss": 0.5, "eval_loss": 0.6}
    assert md["training_type"] == "lora-sft"


def test_build_error_create_shape():
    body = build_error_create(
        saturn_resource_id="dpl_xyz",
        base_model="m",
        error_type="TrainingError",
        error_message="boom",
        script_version="x",
    )
    assert isinstance(body, ArtifactCreate)
    md = body.metadata
    assert md is not None
    assert md["error"] == {"type": "TrainingError", "message": "boom"}
    # location is required by ArtifactCreate's validator; sentinel is acceptable.
    assert body.location.startswith("sf:")


def test_build_success_create_handles_missing_resource_id():
    body = build_success_create(
        saturn_resource_id=None,
        location="sf:sfabc/jobs/x",
        base_model="m",
        global_step=1,
        epoch=1.0,
        metrics={},
        script_version="x",
    )
    assert body.name == "ft-unknown"
    assert body.producer is None


# --- create + patch flow ----------------------------------------------------


class FakeArtifactsApi:
    """Async stand-in for saturn_api.ArtifactsApi recording calls."""

    def __init__(
        self,
        *,
        create_responses: list[Any] | None = None,
        update_responses: list[Any] | None = None,
    ) -> None:
        # Each entry is either a return value or an Exception to raise.
        self.create_responses = list(create_responses or [SimpleNamespace(id="art_1")])
        self.update_responses = list(update_responses or [SimpleNamespace(id="art_1")])
        self.create_calls: list[dict[str, Any]] = []
        self.update_calls: list[dict[str, Any]] = []

    async def create(self, body, *, _headers=None, _request_timeout=None):
        self.create_calls.append({"body": body, "headers": _headers})
        out = self.create_responses.pop(0) if self.create_responses else SimpleNamespace(id="art_1")
        if isinstance(out, BaseException):
            raise out
        return out

    async def update(self, artifact_id, body, *, _headers=None, _request_timeout=None):
        self.update_calls.append({"id": artifact_id, "body": body, "headers": _headers})
        out = (
            self.update_responses.pop(0)
            if self.update_responses
            else SimpleNamespace(id=artifact_id)
        )
        if isinstance(out, BaseException):
            raise out
        return out


class FakeApiClient:
    def __init__(self, *args, **kwargs) -> None:
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return None


@pytest.fixture
def cfg():
    return CallbackConfig(
        base_url="http://atlas.local",
        token="jwt",
        idempotency_key="dpl_xyz",
        timeout_sec=2.0,
        max_attempts=3,
        base_backoff_sec=0.0,
        max_backoff_sec=0.0,
    )


@pytest.fixture
def install_fakes(monkeypatch):
    """Patch ApiClient + ArtifactsApi in atlas_client with controllable fakes."""

    def _install(api: FakeArtifactsApi) -> FakeArtifactsApi:
        monkeypatch.setattr(atlas_client, "ApiClient", FakeApiClient)
        monkeypatch.setattr(atlas_client, "ArtifactsApi", lambda api_client=None: api)
        return api

    return _install


def _http_err(status: int, body: str = "boom") -> ApiException:
    return ApiException(status=status, reason="x", body=body)


def _create_body() -> ArtifactCreate:
    return ArtifactCreate(name="ft-x", kind=ArtifactKind.CHECKPOINT, location="sf:a/b", metadata={})


def test_post_success_creates_then_patches(install_fakes, cfg):
    fake = install_fakes(FakeArtifactsApi())
    artifact_id = post_artifact_success(_create_body(), cfg)

    assert artifact_id == "art_1"
    assert len(fake.create_calls) == 1
    assert len(fake.update_calls) == 1
    assert fake.create_calls[0]["headers"] == {"Idempotency-Key": "dpl_xyz"}
    assert isinstance(fake.update_calls[0]["body"], ArtifactUpdate)
    assert fake.update_calls[0]["body"].status == ArtifactStatus.READY
    assert fake.update_calls[0]["headers"] == {"Idempotency-Key": "dpl_xyz:ready"}


def test_post_success_retries_create_on_5xx(install_fakes, cfg):
    fake = install_fakes(
        FakeArtifactsApi(
            create_responses=[_http_err(503), _http_err(502), SimpleNamespace(id="art_1")]
        )
    )
    assert post_artifact_success(_create_body(), cfg) == "art_1"
    assert len(fake.create_calls) == 3


def test_post_success_does_not_retry_create_on_4xx(install_fakes, cfg):
    fake = install_fakes(FakeArtifactsApi(create_responses=[_http_err(400)]))
    with pytest.raises(RegistrationError):
        post_artifact_success(_create_body(), cfg)
    assert len(fake.create_calls) == 1
    assert len(fake.update_calls) == 0


def test_post_success_gives_up_after_max_attempts(install_fakes, cfg):
    fake = install_fakes(FakeArtifactsApi(create_responses=[_http_err(503)] * 10))
    with pytest.raises(RegistrationError):
        post_artifact_success(_create_body(), cfg)
    assert len(fake.create_calls) == cfg.max_attempts


def test_post_success_patch_failure_does_not_raise(install_fakes, cfg):
    """Create succeeds → we return the id even if the PATCH itself errors."""
    fake = install_fakes(
        FakeArtifactsApi(
            create_responses=[SimpleNamespace(id="art_1")],
            update_responses=[_http_err(400)],
        )
    )
    assert post_artifact_success(_create_body(), cfg) == "art_1"
    assert len(fake.update_calls) == 1


def test_post_error_creates_then_patches(install_fakes, cfg):
    fake = install_fakes(FakeArtifactsApi())
    artifact_id = post_artifact_error(_create_body(), cfg)
    assert artifact_id == "art_1"
    assert len(fake.create_calls) == 1
    assert isinstance(fake.update_calls[0]["body"], ArtifactUpdate)
    assert fake.update_calls[0]["body"].status == ArtifactStatus.ERROR
    assert fake.update_calls[0]["headers"] == {"Idempotency-Key": "dpl_xyz:error"}


def test_post_error_swallows_5xx(install_fakes, cfg):
    fake = install_fakes(FakeArtifactsApi(create_responses=[_http_err(500)] * 5))
    # best-effort: 2 attempts then return None, no raise
    assert post_artifact_error(_create_body(), cfg) is None
    assert len(fake.create_calls) == 2
    assert len(fake.update_calls) == 0


def test_post_error_swallows_4xx(install_fakes, cfg):
    fake = install_fakes(FakeArtifactsApi(create_responses=[_http_err(422)]))
    assert post_artifact_error(_create_body(), cfg) is None
    assert len(fake.create_calls) == 1


def test_post_success_treats_network_error_as_retriable(install_fakes, cfg):
    fake = install_fakes(
        FakeArtifactsApi(
            create_responses=[
                ConnectionError("conn reset"),
                ConnectionError("conn reset"),
                SimpleNamespace(id="art_1"),
            ]
        )
    )
    assert post_artifact_success(_create_body(), cfg) == "art_1"
    assert len(fake.create_calls) == 3
