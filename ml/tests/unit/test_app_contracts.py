import io
import json

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

import smartsort_ml.app as api


class FixedLogits(torch.nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.logits = torch.tensor(logits, dtype=torch.float32)

    def forward(self, batch):
        return self.logits.to(batch.device).expand(batch.shape[0], -1)


def image_bytes():
    stream = io.BytesIO()
    Image.new("RGB", (20, 16), (90, 120, 150)).save(stream, format="JPEG")
    return stream.getvalue()


@pytest.fixture
def api_client(monkeypatch):
    monkeypatch.setattr(api.app.router, "on_startup", [])
    monkeypatch.setattr(api, "model", FixedLogits([5.0, 1.0, 0.0]))
    monkeypatch.setattr(api, "MATERIAL_CLASSES", ["battery", "electronics", "glass"])
    monkeypatch.setattr(api, "UIOWA_RULES", {
        "battery": "special_disposal",
        "electronics": "manual_review",
        "glass": "recycling",
    })
    monkeypatch.setattr(api, "preprocess", lambda _image: torch.zeros(3, 8, 8))
    monkeypatch.setattr(api, "TEMPERATURE", 1.0)
    monkeypatch.delenv("SMARTSORT_MIN_CONFIDENCE", raising=False)
    monkeypatch.delenv("SMARTSORT_GLASS_PLASTIC_REVIEW_MARGIN", raising=False)
    with TestClient(api.app) as client:
        yield client


def test_health_route_reflects_model_readiness(api_client):
    assert api_client.get("/health").json() == {
        "status": "ok",
        "model_loaded": True,
    }


def test_classification_keeps_internal_routing_and_aggregates_display_category(api_client):
    response = api_client.post(
        "/classify",
        files={"file": ("sample.jpg", image_bytes(), "image/jpeg")},
    )

    assert response.status_code == 200
    result = response.json()
    assert set(result) == {"classification", "confidence", "material", "latency_ms"}
    assert result["material"] == "Electronics"
    assert result["classification"] == "special_disposal"
    assert result["confidence"] == pytest.approx(
        float(torch.softmax(torch.tensor([5.0, 1.0, 0.0]), dim=0)[:2].sum()),
        abs=0.0001,
    )
    assert result["latency_ms"] >= 0


@pytest.mark.parametrize(
    "filename,content_type,body",
    [
        ("bad.txt", "text/plain", b"not an image"),
        ("broken.jpg", "image/jpeg", b"not a decodable image"),
    ],
)
def test_classify_rejects_non_image_and_corrupt_uploads(
    api_client, filename, content_type, body
):
    response = api_client.post(
        "/classify",
        files={"file": (filename, body, content_type)},
    )

    assert response.status_code == 400


def test_classify_returns_service_unavailable_before_model_load(api_client, monkeypatch):
    monkeypatch.setattr(api, "model", None)
    response = api_client.post(
        "/classify",
        files={"file": ("sample.jpg", image_bytes(), "image/jpeg")},
    )

    assert response.status_code == 503


def test_global_confidence_threshold_routes_uncertain_result_to_manual_review(
    api_client, monkeypatch
):
    monkeypatch.setattr(api, "model", FixedLogits([5.0, 1.0, 0.0]))
    monkeypatch.setenv("SMARTSORT_MIN_CONFIDENCE", "0.99")
    response = api_client.post(
        "/classify",
        files={"file": ("sample.jpg", image_bytes(), "image/jpeg")},
    )

    assert response.status_code == 200
    assert response.json()["classification"] == "manual_review"


def test_location_rules_reject_unknown_locations_and_invalid_disposals(tmp_path):
    rules = {
        "schema_version": 1,
        "default_location": "campus",
        "locations": {"campus": {"rules": {"glass": {"disposal": "recycling"}}}},
    }
    path = tmp_path / "rules.json"
    path.write_text(json.dumps(rules), encoding="utf-8")

    assert api.load_location_rules(path) == ("campus", {"glass": "recycling"})
    with pytest.raises(ValueError, match="Unknown location"):
        api.load_location_rules(path, location="unknown")

    rules["locations"]["campus"]["rules"]["glass"]["disposal"] = "unknown"
    path.write_text(json.dumps(rules), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid disposal"):
        api.load_location_rules(path)


def test_preprocess_supports_legacy_and_checkpoint_specific_metadata():
    legacy = api.build_preprocess({})
    legacy_result = legacy(Image.new("RGB", (32, 24), (10, 20, 30)))
    assert tuple(legacy_result.shape) == (3, 224, 224)

    configured = api.build_preprocess({
        "preprocess": {
            "image_size": 16,
            "resize_size": 20,
            "interpolation": "nearest",
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
        }
    })
    configured_result = configured(Image.new("RGB", (32, 24), (10, 20, 30)))
    assert tuple(configured_result.shape) == (3, 16, 16)
