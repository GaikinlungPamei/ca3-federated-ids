"""default_model_dir: $IOTFL_MODEL_DIR wins; otherwise the newest existing bundle (final model before the dev model)."""
from pathlib import Path

from src.serve.pipeline import DEFAULT_BUNDLES, default_model_dir


def test_env_variable_wins(tmp_path):
    assert default_model_dir(tmp_path, "some/where") == Path("some/where")


def test_prefers_final_bundle_when_present(tmp_path):
    for rel in DEFAULT_BUNDLES:
        (tmp_path / rel).mkdir(parents=True)
    assert default_model_dir(tmp_path) == tmp_path / DEFAULT_BUNDLES[0]


def test_falls_back_to_dev_bundle(tmp_path):
    (tmp_path / DEFAULT_BUNDLES[-1]).mkdir(parents=True)
    assert default_model_dir(tmp_path) == tmp_path / DEFAULT_BUNDLES[-1]


def test_no_bundle_returns_last_default(tmp_path):
    assert default_model_dir(tmp_path) == tmp_path / DEFAULT_BUNDLES[-1]
