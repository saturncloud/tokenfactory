import pytest

# Env vars the shim reads. Clear them between tests so individual tests
# can set the exact subset they want.
_TF_VARS = (
    "TF_AXOLOTL_CONFIG_PATH",
    "TF_OUTPUT_SF_ID",
    "TF_IMAGE_TAG",
    "SATURN_RESOURCE_ID",
    "SATURN_TOKEN",
    "SATURN_BASE_URL",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for v in _TF_VARS:
        monkeypatch.delenv(v, raising=False)
    yield
