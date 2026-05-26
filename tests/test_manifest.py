import json

from tf_train.config import load_config
from tf_train.manifest import build_manifest, write_manifest


def _set_required(monkeypatch, tmp_path):
    monkeypatch.setenv("TF_BASE_MODEL", "meta-llama/Llama-3.1-8B")
    monkeypatch.setenv("TF_DATASET_PATH", str(tmp_path / "ds"))
    monkeypatch.setenv("TF_OUTPUT_PATH", str(tmp_path / "out"))
    monkeypatch.setenv("TF_OUTPUT_SF_ID", "sfabc")
    monkeypatch.setenv("TF_OUTPUT_SF_RELPATH", "jobs/dpl")
    monkeypatch.setenv("TF_LEARNING_RATE", "0.0002")
    monkeypatch.setenv("TF_EPOCHS", "1")
    monkeypatch.setenv("TF_BATCH_SIZE", "1")
    monkeypatch.setenv("TF_LORA_RANK", "8")
    monkeypatch.setenv("TF_LORA_ALPHA", "16")


def test_build_manifest_minimal(monkeypatch, tmp_path):
    _set_required(monkeypatch, tmp_path)
    cfg = load_config()
    doc = build_manifest(
        cfg=cfg,
        model_family="llama3",
        checkpoints=[{"name": "checkpoint-10", "path": "checkpoints/checkpoint-10"}],
        final_checkpoint="checkpoints/checkpoint-10",
        metrics={"train_loss": 0.5},
        mlflow_run=None,
        started_at="2026-01-01T00:00:00Z",
        status="ready",
    )
    assert doc["schema_version"] == 1
    assert doc["status"] == "ready"
    assert doc["final_checkpoint"] == "checkpoints/checkpoint-10"
    assert "mlflow" not in doc
    assert "finished_at" in doc


def test_build_manifest_with_mlflow(monkeypatch, tmp_path):
    _set_required(monkeypatch, tmp_path)
    cfg = load_config()
    doc = build_manifest(
        cfg=cfg,
        model_family="llama3",
        checkpoints=[],
        final_checkpoint=None,
        metrics={},
        mlflow_run={"tracking_uri": "http://m", "run_id": "r1"},
        started_at="t",
    )
    assert doc["mlflow"]["run_id"] == "r1"


def test_write_manifest_roundtrip(monkeypatch, tmp_path):
    _set_required(monkeypatch, tmp_path)
    cfg = load_config()
    cfg.output_path.mkdir(parents=True, exist_ok=True)
    doc = build_manifest(
        cfg=cfg,
        model_family="llama3",
        checkpoints=[],
        final_checkpoint=None,
        metrics={"x": 1.0},
        mlflow_run=None,
        started_at="t",
    )
    path = write_manifest(cfg.output_path, doc)
    assert path.exists()
    on_disk = json.loads(path.read_text())
    assert on_disk["metrics"] == {"x": 1.0}
