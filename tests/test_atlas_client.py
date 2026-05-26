import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import pytest

from tf_train.atlas_client import (
    CallbackConfig,
    build_error_payload,
    build_location,
    build_success_payload,
    post_artifact,
)
from tf_train.errors import RegistrationError


def test_build_location():
    loc = build_location("sfabc", "jobs/dpl_xyz", "checkpoints/checkpoint-100")
    assert loc == "sf:sfabc/jobs/dpl_xyz/checkpoints/checkpoint-100"


def test_build_location_strips_slashes():
    loc = build_location("sfabc", "/jobs/dpl_xyz/", "/checkpoints/checkpoint-100/")
    assert loc == "sf:sfabc/jobs/dpl_xyz/checkpoints/checkpoint-100"


def test_build_success_payload_shape():
    p = build_success_payload(
        saturn_resource_id="dpl_xyz",
        location="sf:sfabc/x/checkpoints/checkpoint-100",
        base_model="meta-llama/Llama-3.1-8B",
        model_family="llama3",
        global_step=100,
        epoch=2.0,
        metrics={"train_loss": 0.5},
        hyperparameters={"learning_rate": 0.0002},
        mlflow_run={"tracking_uri": "http://mlflow", "run_id": "r1"},
        script_version="tf-trainer:0.1.0",
    )
    assert p["kind"] == "checkpoint"
    assert p["status"] == "ready"
    assert p["producer_id"] == "dpl_xyz"
    assert p["location"] == "sf:sfabc/x/checkpoints/checkpoint-100"
    assert p["metadata"]["model_family"] == "llama3"
    assert p["metadata"]["is_final"] is True
    assert p["metadata"]["mlflow"]["run_id"] == "r1"


def test_build_success_payload_omits_mlflow_when_absent():
    p = build_success_payload(
        saturn_resource_id="dpl_xyz",
        location="sf:sfabc/x",
        base_model="m",
        model_family="llama3",
        global_step=1,
        epoch=1.0,
        metrics={},
        hyperparameters={},
        mlflow_run=None,
        script_version="x",
    )
    assert "mlflow" not in p["metadata"]


def test_build_error_payload_shape():
    p = build_error_payload(
        saturn_resource_id="dpl_xyz",
        base_model="m",
        error_type="DatasetError",
        error_message="boom",
        script_version="x",
    )
    assert p["status"] == "error"
    assert p["location"] is None
    assert p["metadata"]["error"] == {"type": "DatasetError", "message": "boom"}


# --- HTTP integration via a local server -------------------------------------


class _State:
    received: list = []
    fail_count: int = 0
    fail_status: int = 500
    fail_remaining: int = 0


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        _State.received.append(
            {
                "path": self.path,
                "headers": {k: v for k, v in self.headers.items()},
                "body": json.loads(body.decode("utf-8")),
            }
        )
        if _State.fail_remaining > 0:
            _State.fail_remaining -= 1
            self.send_response(_State.fail_status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error":"forced"}')
            return
        self.send_response(201)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"id":"art1"}')

    def log_message(self, *args, **kwargs):
        return  # silence


@pytest.fixture
def server():
    _State.received = []
    _State.fail_remaining = 0
    _State.fail_status = 500
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    t = Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv
    srv.shutdown()


def _cfg(server, **overrides):
    base = dict(
        base_url=f"http://127.0.0.1:{server.server_address[1]}",
        token="jwt",
        idempotency_key="dpl_xyz:100",
        timeout_sec=2.0,
        max_attempts=3,
        base_backoff_sec=0.01,
        max_backoff_sec=0.02,
    )
    base.update(overrides)
    return CallbackConfig(**base)


def test_post_success(server):
    payload = {"kind": "checkpoint", "status": "ready"}
    post_artifact(payload, _cfg(server))
    assert len(_State.received) == 1
    assert _State.received[0]["path"] == "/api/artifacts"
    assert _State.received[0]["headers"]["Authorization"] == "Bearer jwt"
    assert _State.received[0]["headers"]["Idempotency-Key"] == "dpl_xyz:100"


def test_retries_on_5xx(server):
    _State.fail_remaining = 2
    _State.fail_status = 503
    payload = {"kind": "checkpoint", "status": "ready"}
    post_artifact(payload, _cfg(server))
    assert len(_State.received) == 3  # 2 fails + 1 success


def test_does_not_retry_on_4xx(server):
    _State.fail_remaining = 5
    _State.fail_status = 400
    payload = {"kind": "checkpoint", "status": "ready"}
    with pytest.raises(RegistrationError):
        post_artifact(payload, _cfg(server))
    assert len(_State.received) == 1


def test_gives_up_after_max_attempts(server):
    _State.fail_remaining = 10
    _State.fail_status = 502
    payload = {"kind": "checkpoint", "status": "ready"}
    with pytest.raises(RegistrationError):
        post_artifact(payload, _cfg(server, max_attempts=3))
    assert len(_State.received) == 3


def test_best_effort_does_not_raise_on_4xx(server):
    _State.fail_remaining = 5
    _State.fail_status = 400
    payload = {"kind": "checkpoint", "status": "error"}
    post_artifact(payload, _cfg(server), best_effort=True)
    # Returns normally (logged a warning).


def test_best_effort_caps_at_two_attempts(server):
    _State.fail_remaining = 10
    _State.fail_status = 503
    payload = {"kind": "checkpoint", "status": "error"}
    post_artifact(payload, _cfg(server), best_effort=True)
    assert len(_State.received) == 2
