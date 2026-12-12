"""Guards: bundle integrity and the raw-CSV inference path (skipped if no exported bundle / raw data here)."""
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "models/v0_dev_ton_fedavg"
pytestmark = pytest.mark.skipif(not BUNDLE.exists(), reason="no exported bundle (run scripts/export_model.py)")


def test_integrity_check_rejects_tampered_bundle(tmp_path):
    from src.serve.export import verify_bundle
    assert verify_bundle(BUNDLE)
    bad = tmp_path / "b"; shutil.copytree(BUNDLE, bad)
    (bad / "model.json").write_text((bad / "model.json").read_text().replace('"gat_res"', '"gat"'))
    assert not verify_bundle(bad)
    from src.serve.pipeline import load_model
    with pytest.raises(RuntimeError):
        load_model(bad)


def test_predict_csv_live_mode_on_raw_rows():
    from src.data.loaders import raw_path
    p = raw_path("ton_iot")
    if not p.exists():
        pytest.skip("raw ToN-IoT CSV not on this machine")
    from src.serve.pipeline import predict_csv
    out = predict_csv(p, BUNDLE, grouping="sequential", max_rows=700)
    assert len(out) == 700 and set(out.columns) >= {"pred", "confidence", "is_attack"}
    assert out["confidence"].between(0, 1).all()


def test_api_health_predict_and_validation():
    from src.data.loaders import raw_path
    p = raw_path("ton_iot")
    if not p.exists():
        pytest.skip("raw ToN-IoT CSV not on this machine")
    from fastapi.testclient import TestClient
    from app.api import app
    c = TestClient(app)
    h = c.get("/health").json(); assert h["status"] == "ok" and h["dataset"] == "ton_iot"
    csv = "".join(open(p, encoding="utf-8").readlines()[:301])                  # header + 300 rows
    r = c.post("/predict", content=csv, headers={"content-type": "text/csv"})
    assert r.status_code == 200 and r.json()["n"] == 300
    bad = "duration,src_bytes\n1,2\n"                                            # missing required columns
    assert c.post("/predict", content=bad, headers={"content-type": "text/csv"}).status_code == 422
    assert c.post("/predict", content="", headers={"content-type": "text/csv"}).status_code == 400


def test_dashboard_runs_headless():
    st_testing = pytest.importorskip("streamlit.testing.v1")
    at = st_testing.AppTest.from_file(str(ROOT / "app/dashboard.py"), default_timeout=120).run()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Detect", "Federated training", "CA3 weights", "Privacy"]
