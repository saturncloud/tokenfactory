import os

import pytest

# Variables that the tests may set; clear them after each test to avoid
# inter-test pollution.
_TF_VARS = (
    "TF_BASE_MODEL",
    "TF_DATASET_PATH",
    "TF_OUTPUT_PATH",
    "TF_OUTPUT_SF_ID",
    "TF_OUTPUT_SF_RELPATH",
    "TF_LEARNING_RATE",
    "TF_EPOCHS",
    "TF_BATCH_SIZE",
    "TF_LORA_RANK",
    "TF_LORA_ALPHA",
    "TF_LORA_DROPOUT",
    "TF_LORA_TARGET_MODULES",
    "TF_MAX_SEQ_LENGTH",
    "TF_GRAD_ACCUM_STEPS",
    "TF_WARMUP_RATIO",
    "TF_WEIGHT_DECAY",
    "TF_LR_SCHEDULER",
    "TF_SAVE_STRATEGY",
    "TF_SAVE_STEPS",
    "TF_EVAL_SPLIT",
    "TF_SEED",
    "TF_DTYPE",
    "TF_QUANTIZATION",
    "TF_ATTN_IMPLEMENTATION",
    "TF_DATASET_FORMAT",
    "TF_HF_TOKEN",
    "MLFLOW_TRACKING_URI",
    "MLFLOW_EXPERIMENT_NAME",
    "SATURN_RESOURCE_ID",
    "SATURN_TOKEN",
    "SATURN_BASE_URL",
    "TF_IMAGE_TAG",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for v in _TF_VARS:
        monkeypatch.delenv(v, raising=False)
    yield
