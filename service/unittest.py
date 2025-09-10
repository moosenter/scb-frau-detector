import os
import json
import pytest
from pathlib import Path
from fastapi.testclient import TestClient

# Ensure imports work
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from service.app import app, _engineer_features  # type: ignore

client = TestClient(app)

@pytest.fixture(scope="session")
def artifacts_ready():
    art = Path(__file__).resolve().parents[1] / "artifacts"
    model_ok = (art / "model_pipeline.joblib").exists()
    thresh_ok = (art / "threshold.json").exists()
    if not (model_ok and thresh_ok):
        pytest.skip("Artifacts missing; run training and evaluation first.")
    return True

def test_health_endpoint(artifacts_ready):
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["model_loaded"] is True
    assert isinstance(data["threshold"], float)

def test_predict_smoke(artifacts_ready):
    payload = {
        "time_ind": 123,
        "transac_type": "CASH_OUT",
        "amount": 250000,
        "src_acc": "C123",
        "src_bal": 900000,
        "src_new_bal": 650000,
        "dst_acc": "D987",
        "dst_bal": 10000,
        "dst_new_bal": 260000,
        "is_flagged_fraud": 0
    }
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert "proba" in data and isinstance(data["proba"], float)
    assert "prediction" in data and data["prediction"] in (0,1)

def test_predict_db_degraded(monkeypatch, artifacts_ready):
    # Force DB to be unavailable
    from service import app as appmod
    appmod.app.state.db_ok = False
    payload = {
        "time_ind": 23,
        "transac_type": "TRANSFER",
        "amount": 1500000,
        "src_acc": "C123",
        "src_bal": 100000,
        "src_new_bal": 120000,
        "dst_acc": "D987",
        "dst_bal": 0,
        "dst_new_bal": 10000,
        "is_flagged_fraud": 1
    }
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    data = r.json()
    # If predicted fraud, persistence should be False and a warning present
    if data["prediction"] == 1:
        assert data.get("persisted") is False
        assert data.get("warning") == "db_unavailable"

def test_frauds_503_when_db_down(artifacts_ready):
    from service import app as appmod
    appmod.app.state.db_ok = False
    r = client.get("/frauds")
    assert r.status_code == 503