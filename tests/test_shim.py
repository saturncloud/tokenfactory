"""End-to-end tests for the in-pod shim.

We mock the two boundaries the shim talks to:

  - subprocess.Popen (axolotl invocation)
  - atlas_client.post_artifact_success / post_artifact_error (Atlas callbacks)

Everything between those is exercised for real.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from saturn_tokenfactory import __main__ as shim

# --- helpers ---------------------------------------------------------------


def _write_axolotl_config(path: Path, output_dir: Path, **extra: Any) -> None:
    """Write a minimal axolotl-ish YAML that the shim can parse."""
    body: dict[str, Any] = {
        "base_model": "meta-llama/Llama-3.1-8B-Instruct",
        "output_dir": str(output_dir),
    }
    body.update(extra)
    path.write_text(yaml.safe_dump(body))


def _write_trainer_state(output_dir: Path, *, global_step: int = 100, epoch: float = 2.0) -> None:
    state = {
        "global_step": global_step,
        "epoch": epoch,
        "log_history": [
            {"loss": 1.5, "epoch": 0.5, "step": 50, "learning_rate": 2e-4},
            {"loss": 0.9, "epoch": 1.0, "step": 100, "learning_rate": 1e-4},
            {"eval_loss": 0.95, "eval_runtime": 12.3, "epoch": 1.0, "step": 100},
            {"loss": 0.7, "epoch": 2.0, "step": global_step, "learning_rate": 5e-5},
            {"eval_loss": 0.82, "eval_runtime": 11.1, "epoch": 2.0, "step": global_step},
        ],
    }
    (output_dir / "trainer_state.json").write_text(json.dumps(state))


def _write_adapter(output_dir: Path) -> None:
    (output_dir / "adapter_model.safetensors").write_bytes(b"dummy")


class _LineSource:
    """File-like enough for the shim's readline-based pump."""

    def __init__(self, lines: list[str]) -> None:
        self._lines = list(lines)

    def readline(self) -> str:
        if not self._lines:
            return ""
        return self._lines.pop(0)

    def close(self) -> None:
        pass


class FakePopen:
    """Records subprocess.Popen invocation and replays canned stdout/stderr + exit."""

    instances: list["FakePopen"] = []
    _cls_rc: int = 0
    _cls_stdout: list[str] = []
    _cls_stderr: list[str] = []

    def __init__(self, cmd, *, stdout=None, stderr=None, text=None, bufsize=None) -> None:
        self.cmd = cmd
        self._rc = self._cls_rc
        self.stdout = _LineSource(list(self._cls_stdout))
        self.stderr = _LineSource(list(self._cls_stderr))
        FakePopen.instances.append(self)

    def wait(self) -> int:
        return self._rc

    @classmethod
    def configure(
        cls,
        *,
        rc: int = 0,
        stdout: list[str] | None = None,
        stderr: list[str] | None = None,
    ) -> None:
        cls.instances = []
        cls._cls_rc = rc
        cls._cls_stdout = stdout or ["axolotl: training started\n", "axolotl: done\n"]
        cls._cls_stderr = stderr or []


@pytest.fixture
def fake_popen(monkeypatch):
    FakePopen.configure()
    monkeypatch.setattr(shim.subprocess, "Popen", FakePopen)
    return FakePopen


@pytest.fixture
def captured_callbacks(monkeypatch):
    """Capture calls to the two atlas_client entry points the shim uses."""
    calls: dict[str, list[Any]] = {"success": [], "error": []}

    def _fake_success(body, cfg):
        calls["success"].append({"body": body, "cfg": cfg})
        return "art_1"

    def _fake_error(body, cfg):
        calls["error"].append({"body": body, "cfg": cfg})
        return "art_err"

    monkeypatch.setattr(shim, "post_artifact_success", _fake_success)
    monkeypatch.setattr(shim, "post_artifact_error", _fake_error)
    return calls


@pytest.fixture
def shim_env(monkeypatch, tmp_path):
    """Set the env vars the shim expects + drop a valid YAML in place."""
    config_path = tmp_path / "axolotl-config.yaml"
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    _write_axolotl_config(config_path, output_dir)
    monkeypatch.setenv("TF_AXOLOTL_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("SATURN_RESOURCE_ID", "dpl_xyz")
    monkeypatch.setenv("SATURN_TOKEN", "jwt")
    monkeypatch.setenv("SATURN_BASE_URL", "http://atlas.local")
    monkeypatch.setenv("TF_OUTPUT_SF_ID", "sf_abc")
    monkeypatch.setenv("TF_IMAGE_TAG", "test-image:0.1")
    return {"config_path": config_path, "output_dir": output_dir}


# --- pure helpers ----------------------------------------------------------


def test_final_metrics_collapses_history():
    state = {
        "log_history": [
            {"loss": 1.5, "epoch": 0.5, "step": 50},
            {"loss": 0.9, "epoch": 1.0, "step": 100, "learning_rate": 1e-4},
            {"eval_loss": 0.95, "eval_runtime": 12.3, "epoch": 1.0, "step": 100},
            {"loss": 0.7, "epoch": 2.0, "step": 200},
            {"eval_loss": 0.82, "eval_runtime": 11.1, "epoch": 2.0, "step": 200},
        ]
    }
    m = shim._final_metrics(state)
    assert m["loss"] == 0.7  # latest train
    assert m["eval_loss"] == 0.82  # latest eval
    assert m["eval_runtime"] == 11.1
    assert "step" not in m
    assert "epoch" not in m


def test_final_metrics_empty_history():
    assert shim._final_metrics({"log_history": []}) == {}
    assert shim._final_metrics({}) == {}


def test_resolve_output_dir_requires_string(tmp_path):
    config_path = tmp_path / "axolotl-config.yaml"
    config_path.write_text(yaml.safe_dump({"base_model": "x"}))
    with pytest.raises(shim.ConfigError, match="output_dir"):
        shim._resolve_output_dir(shim._load_yaml(config_path))


def test_resolve_base_model_requires_string(tmp_path):
    config_path = tmp_path / "axolotl-config.yaml"
    config_path.write_text(yaml.safe_dump({"output_dir": "/tmp/x"}))
    with pytest.raises(shim.ConfigError, match="base_model"):
        shim._resolve_base_model(shim._load_yaml(config_path))


def test_resolve_config_path_default(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(shim.ConfigError, match="not found"):
        shim._resolve_config_path()


def test_load_yaml_rejects_non_mapping(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("- just\n- a\n- list\n")
    with pytest.raises(shim.ConfigError, match="mapping"):
        shim._load_yaml(p)


def test_tail_log_returns_empty_when_missing(tmp_path):
    assert shim._tail_log(tmp_path) == ""


def test_tail_log_returns_tail(tmp_path):
    p = tmp_path / "training.log"
    p.write_text("a" * 10_000 + "FOOTER")
    out = shim._tail_log(tmp_path, n_bytes=20)
    assert out.endswith("FOOTER")
    assert len(out) <= 20


# --- end-to-end flows ------------------------------------------------------


def test_happy_path_posts_success(shim_env, fake_popen, captured_callbacks):
    output_dir: Path = shim_env["output_dir"]
    _write_trainer_state(output_dir)
    _write_adapter(output_dir)

    rc = shim.run()

    assert rc == shim.EXIT_OK
    assert len(fake_popen.instances) == 1
    assert fake_popen.instances[0].cmd[0] == "axolotl"
    assert fake_popen.instances[0].cmd[1] == "train"
    assert len(captured_callbacks["success"]) == 1
    assert len(captured_callbacks["error"]) == 0

    body = captured_callbacks["success"][0]["body"]
    assert body.metadata["base_model"] == "meta-llama/Llama-3.1-8B-Instruct"
    assert body.metadata["global_step"] == 100
    assert body.metadata["epoch"] == 2.0
    assert body.metadata["metrics"]["loss"] == 0.7
    assert body.metadata["metrics"]["eval_loss"] == 0.82
    # Output SharedFolder root is mounted at /mnt/tf/jobs/; the per-job
    # subdir is just <resource_id>/, so the artifact location uses the
    # resource_id as the relpath.
    assert body.location == "sf:sf_abc/dpl_xyz"

    cfg = captured_callbacks["success"][0]["cfg"]
    assert cfg.idempotency_key == "dpl_xyz"  # resource_id, no suffix


def test_axolotl_nonzero_exit_posts_error(shim_env, fake_popen, captured_callbacks):
    fake_popen.configure(rc=2, stderr=["axolotl: OOM at step 47\n"])

    rc = shim.run()

    assert rc == shim.EXIT_TRAINING
    assert len(captured_callbacks["success"]) == 0
    assert len(captured_callbacks["error"]) == 1
    body = captured_callbacks["error"][0]["body"]
    assert body.metadata["error"]["type"] == "TrainingError"
    assert "exited with code 2" in body.metadata["error"]["message"]


def test_axolotl_zero_but_no_trainer_state_posts_error(shim_env, fake_popen, captured_callbacks):
    output_dir = shim_env["output_dir"]
    _write_adapter(output_dir)
    # No trainer_state.json.

    rc = shim.run()

    assert rc == shim.EXIT_TRAINING
    assert len(captured_callbacks["error"]) == 1
    msg = captured_callbacks["error"][0]["body"].metadata["error"]["message"]
    assert "trainer_state.json" in msg


def test_axolotl_zero_but_no_adapter_posts_error(shim_env, fake_popen, captured_callbacks):
    output_dir = shim_env["output_dir"]
    _write_trainer_state(output_dir)
    # No adapter file.

    rc = shim.run()

    assert rc == shim.EXIT_TRAINING
    assert len(captured_callbacks["error"]) == 1
    msg = captured_callbacks["error"][0]["body"].metadata["error"]["message"]
    assert "no adapter" in msg.lower() or "model" in msg.lower()


def test_missing_config_file_returns_exit_config(
    monkeypatch, tmp_path, fake_popen, captured_callbacks
):
    monkeypatch.setenv("TF_AXOLOTL_CONFIG_PATH", str(tmp_path / "missing.yaml"))
    monkeypatch.setenv("SATURN_RESOURCE_ID", "dpl_xyz")
    monkeypatch.setenv("SATURN_TOKEN", "jwt")
    monkeypatch.setenv("SATURN_BASE_URL", "http://atlas.local")

    rc = shim.run()

    assert rc == shim.EXIT_CONFIG
    assert len(fake_popen.instances) == 0
    # Best-effort error callback fires when the Atlas env vars are present.
    assert len(captured_callbacks["error"]) == 1


def test_missing_atlas_env_skips_callback(monkeypatch, tmp_path, fake_popen, captured_callbacks):
    config_path = tmp_path / "axolotl-config.yaml"
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    _write_axolotl_config(config_path, output_dir)
    _write_trainer_state(output_dir)
    _write_adapter(output_dir)
    monkeypatch.setenv("TF_AXOLOTL_CONFIG_PATH", str(config_path))
    # SATURN_* intentionally unset (the conftest already clears them).

    rc = shim.run()

    assert rc == shim.EXIT_OK
    assert len(fake_popen.instances) == 1
    assert len(captured_callbacks["success"]) == 0
    assert len(captured_callbacks["error"]) == 0


def test_tee_writes_to_training_log(shim_env, fake_popen, captured_callbacks):
    fake_popen.configure(rc=0, stdout=["axolotl: hello\n", "axolotl: bye\n"])
    output_dir = shim_env["output_dir"]
    _write_trainer_state(output_dir)
    _write_adapter(output_dir)

    rc = shim.run()
    assert rc == shim.EXIT_OK

    log_text = (output_dir / "training.log").read_text()
    assert "axolotl: hello" in log_text
    assert "axolotl: bye" in log_text
