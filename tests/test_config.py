import json
from pathlib import Path

import pytest

from tf_train.config import (
    check_resume_drift,
    load_config,
    read_existing_config_json,
    render_config_json,
    write_config_json,
)
from tf_train.errors import ConfigError


def _set_required(monkeypatch, tmp_path):
    monkeypatch.setenv("TF_BASE_MODEL", "meta-llama/Llama-3.1-8B")
    monkeypatch.setenv("TF_DATASET_PATH", str(tmp_path / "ds"))
    monkeypatch.setenv("TF_OUTPUT_PATH", str(tmp_path / "out"))
    monkeypatch.setenv("TF_OUTPUT_SF_ID", "sfabc123")
    monkeypatch.setenv("TF_OUTPUT_SF_RELPATH", "jobs/dpl_xyz")
    monkeypatch.setenv("TF_LEARNING_RATE", "0.0002")
    monkeypatch.setenv("TF_EPOCHS", "3")
    monkeypatch.setenv("TF_BATCH_SIZE", "4")
    monkeypatch.setenv("TF_LORA_RANK", "16")
    monkeypatch.setenv("TF_LORA_ALPHA", "32")


def test_loads_minimum_required(monkeypatch, tmp_path):
    _set_required(monkeypatch, tmp_path)
    cfg = load_config()
    assert cfg.base_model == "meta-llama/Llama-3.1-8B"
    assert cfg.hyperparameters.learning_rate == 0.0002
    assert cfg.hyperparameters.epochs == 3
    assert cfg.hyperparameters.batch_size == 4
    assert cfg.hyperparameters.lora_rank == 16
    assert cfg.hyperparameters.lora_alpha == 32
    # defaults
    assert cfg.hyperparameters.lora_dropout == 0.05
    assert cfg.hyperparameters.max_seq_length == 2048
    assert cfg.hyperparameters.save_strategy == "epoch"
    assert cfg.hyperparameters.seed == 42
    assert cfg.saturn.output_sf_id == "sfabc123"
    assert cfg.saturn.output_sf_relpath == "jobs/dpl_xyz"
    assert cfg.mlflow.tracking_uri is None


def test_missing_required_raises(monkeypatch, tmp_path):
    _set_required(monkeypatch, tmp_path)
    monkeypatch.delenv("TF_EPOCHS")
    with pytest.raises(ConfigError) as exc:
        load_config()
    assert "TF_EPOCHS" in str(exc.value)


def test_bad_type_raises(monkeypatch, tmp_path):
    _set_required(monkeypatch, tmp_path)
    monkeypatch.setenv("TF_EPOCHS", "three")
    with pytest.raises(ConfigError) as exc:
        load_config()
    assert "TF_EPOCHS" in str(exc.value)


def test_invalid_enum_raises(monkeypatch, tmp_path):
    _set_required(monkeypatch, tmp_path)
    monkeypatch.setenv("TF_SAVE_STRATEGY", "monthly")
    with pytest.raises(ConfigError):
        load_config()


def test_invalid_quantization_raises(monkeypatch, tmp_path):
    _set_required(monkeypatch, tmp_path)
    monkeypatch.setenv("TF_QUANTIZATION", "8bit")
    with pytest.raises(ConfigError):
        load_config()


def test_invalid_attn_raises(monkeypatch, tmp_path):
    _set_required(monkeypatch, tmp_path)
    monkeypatch.setenv("TF_ATTN_IMPLEMENTATION", "xformers")
    with pytest.raises(ConfigError):
        load_config()


def test_target_modules_parsed(monkeypatch, tmp_path):
    _set_required(monkeypatch, tmp_path)
    monkeypatch.setenv("TF_LORA_TARGET_MODULES", "q_proj, k_proj ,v_proj")
    cfg = load_config()
    assert cfg.hyperparameters.lora_target_modules == ["q_proj", "k_proj", "v_proj"]


def test_target_modules_default_none_when_unset(monkeypatch, tmp_path):
    _set_required(monkeypatch, tmp_path)
    cfg = load_config()
    assert cfg.hyperparameters.lora_target_modules is None


def test_saturn_vars_optional_but_captured(monkeypatch, tmp_path):
    _set_required(monkeypatch, tmp_path)
    monkeypatch.setenv("SATURN_RESOURCE_ID", "dpl_xyz")
    monkeypatch.setenv("SATURN_TOKEN", "jwt-here")
    monkeypatch.setenv("SATURN_BASE_URL", "https://app.internal.saturnenterprise.io")
    cfg = load_config()
    assert cfg.saturn.resource_id == "dpl_xyz"
    assert cfg.saturn.base_url == "https://app.internal.saturnenterprise.io"
    assert cfg.saturn.has_token is True


def test_relpath_stripped_of_slashes(monkeypatch, tmp_path):
    _set_required(monkeypatch, tmp_path)
    monkeypatch.setenv("TF_OUTPUT_SF_RELPATH", "/jobs/dpl_xyz/")
    cfg = load_config()
    assert cfg.saturn.output_sf_relpath == "jobs/dpl_xyz"


def test_render_and_write_config_json(monkeypatch, tmp_path):
    _set_required(monkeypatch, tmp_path)
    cfg = load_config()
    doc = render_config_json(cfg, model_family="llama3", image_tag="tf-trainer:0.1.0")
    path = write_config_json(cfg, doc)
    assert path.exists()
    on_disk = json.loads(path.read_text())
    assert on_disk["base_model"] == "meta-llama/Llama-3.1-8B"
    assert on_disk["model_family"] == "llama3"
    assert on_disk["training_type"] == "lora-sft"
    assert on_disk["saturn"]["output_sf_id"] == "sfabc123"
    assert "started_at" in on_disk


def test_read_existing_config_json_returns_none_when_absent(tmp_path):
    assert read_existing_config_json(tmp_path) is None


def test_read_existing_config_json_returns_none_on_corrupt(tmp_path):
    (tmp_path / "config.json").write_text("{not json")
    assert read_existing_config_json(tmp_path) is None


def test_drift_detection_no_drift(monkeypatch, tmp_path):
    _set_required(monkeypatch, tmp_path)
    cfg = load_config()
    doc = render_config_json(cfg, model_family="llama3", image_tag="x")
    assert check_resume_drift(doc, doc) == []


def test_drift_detection_lora_rank_change(monkeypatch, tmp_path):
    _set_required(monkeypatch, tmp_path)
    cfg = load_config()
    prior = render_config_json(cfg, model_family="llama3", image_tag="x")
    # Simulate a config drift
    new = json.loads(json.dumps(prior))
    new["hyperparameters"]["lora_rank"] = 32
    diffs = check_resume_drift(prior, new)
    assert any("lora_rank" in d for d in diffs)


def test_drift_detection_base_model_change(monkeypatch, tmp_path):
    _set_required(monkeypatch, tmp_path)
    cfg = load_config()
    prior = render_config_json(cfg, model_family="llama3", image_tag="x")
    new = json.loads(json.dumps(prior))
    new["base_model"] = "mistralai/Mistral-7B-v0.1"
    diffs = check_resume_drift(prior, new)
    assert any("base_model" in d for d in diffs)


def test_drift_detection_ignores_lr_change(monkeypatch, tmp_path):
    """Learning rate is not on the resume-invalidating list."""
    _set_required(monkeypatch, tmp_path)
    cfg = load_config()
    prior = render_config_json(cfg, model_family="llama3", image_tag="x")
    new = json.loads(json.dumps(prior))
    new["hyperparameters"]["learning_rate"] = 0.001
    assert check_resume_drift(prior, new) == []
