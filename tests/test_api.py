import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

client = TestClient(app)

REAL_TEXT = (
    "According to officials, the new hospital will open in April with "
    "250 beds, and the health department said recruitment of doctors "
    "and nurses is already under way."
)
FAKE_TEXT = (
    "Miracle secret exposed: this banned magic trick melts fat overnight "
    "and doctors are furious, share the shocking truth before deletion!!!"
)


def test_health():
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_model_info():
    res = client.get("/api/model-info")
    assert res.status_code == 200
    body = res.json()
    assert body["training_examples"] >= 90
    assert 0.0 <= body["holdout_accuracy"] <= 1.0


def test_analyze_real_and_fake():
    real = client.post("/api/analyze", json={"text": REAL_TEXT}).json()
    fake = client.post("/api/analyze", json={"text": FAKE_TEXT}).json()
    assert real["credibility_score"] > fake["credibility_score"]
    assert real["verdict"] == "Likely Real"
    assert fake["verdict"] == "Likely Fake"


def test_analyze_rejects_short_text():
    res = client.post("/api/analyze", json={"text": "hi"})
    assert res.status_code == 422


def test_batch_endpoint():
    res = client.post(
        "/api/analyze/batch", json={"texts": [REAL_TEXT, FAKE_TEXT, "short"]}
    )
    assert res.status_code == 200
    body = res.json()
    assert body["count"] == 3
    assert body["results"][0]["verdict"] == "Likely Real"
    assert "error" in body["results"][2]


def test_frontend_is_served():
    res = client.get("/")
    assert res.status_code == 200
    assert "AI News Credibility Checker" in res.text
