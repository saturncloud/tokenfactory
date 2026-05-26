import json
from pathlib import Path

from tf_train.resume import find_resume_checkpoint, list_checkpoints


def _make_checkpoint(parent: Path, step: int, *, valid: bool = True) -> Path:
    p = parent / f"checkpoint-{step}"
    p.mkdir(parents=True)
    if valid:
        (p / "trainer_state.json").write_text(
            json.dumps({"global_step": step, "epoch": step / 100})
        )
        (p / "adapter_model.safetensors").write_bytes(b"\x00")
    return p


def test_no_checkpoints_returns_none(tmp_path):
    assert find_resume_checkpoint(tmp_path) is None


def test_returns_latest_valid(tmp_path):
    ck = tmp_path / "checkpoints"
    _make_checkpoint(ck, 100)
    _make_checkpoint(ck, 300)
    _make_checkpoint(ck, 200)
    out = find_resume_checkpoint(tmp_path)
    assert out is not None
    assert out.name == "checkpoint-300"


def test_quarantines_corrupt_and_falls_back(tmp_path):
    ck = tmp_path / "checkpoints"
    _make_checkpoint(ck, 100, valid=True)
    _make_checkpoint(ck, 200, valid=False)  # missing trainer_state.json
    out = find_resume_checkpoint(tmp_path)
    assert out is not None
    assert out.name == "checkpoint-100"
    assert (ck / "_failed_checkpoint-200").exists()


def test_returns_none_when_all_corrupt(tmp_path):
    ck = tmp_path / "checkpoints"
    _make_checkpoint(ck, 100, valid=False)
    out = find_resume_checkpoint(tmp_path)
    assert out is None
    assert (ck / "_failed_checkpoint-100").exists()


def test_list_checkpoints_sorted(tmp_path):
    ck = tmp_path / "checkpoints"
    _make_checkpoint(ck, 50)
    _make_checkpoint(ck, 10)
    _make_checkpoint(ck, 100)
    paths = list_checkpoints(ck)
    assert [p.name for p in paths] == ["checkpoint-10", "checkpoint-50", "checkpoint-100"]


def test_list_checkpoints_ignores_non_checkpoint_dirs(tmp_path):
    ck = tmp_path / "checkpoints"
    ck.mkdir()
    (ck / "random").mkdir()
    _make_checkpoint(ck, 100)
    paths = list_checkpoints(ck)
    assert [p.name for p in paths] == ["checkpoint-100"]
