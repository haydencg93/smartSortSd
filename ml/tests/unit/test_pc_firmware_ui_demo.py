import json
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from scripts.demos import pc_firmware_ui_demo as demo_module


class CompletedFuture:
    def __init__(self, value=None, error=None):
        self.value = value
        self.error = error

    def done(self):
        return True

    def result(self):
        if self.error is not None:
            raise self.error
        return self.value


class ImmediateExecutor:
    def submit(self, function, *args):
        try:
            return CompletedFuture(function(*args))
        except Exception as error:
            return CompletedFuture(error=error)


def classification(outcome="recycling"):
    return {
        "classification": outcome,
        "material": "plastic_container",
        "confidence": 0.91,
        "latency_ms": 37.2,
    }


def make_demo(outcome="recycling", **kwargs):
    return demo_module.FirmwareUIDemo(
        classifier=lambda _jpeg, _url: classification(outcome),
        executor=ImmediateExecutor(),
        **kwargs,
    )


def test_idle_click_starts_preview_countdown_capture_and_async_classification():
    demo = make_demo()
    frame = np.zeros((80, 120, 3), dtype=np.uint8)
    demo.handle_click(240, 160, now=10.0)
    assert demo.screen == demo_module.SCAN

    demo.tick(frame, now=12.9)
    assert demo.screen == demo_module.SCAN
    assert demo.countdown == 1

    demo.tick(frame, now=13.0)
    assert demo.screen == demo_module.ANALYZING
    demo.tick(now=13.01)

    assert demo.screen == demo_module.RESULT
    assert demo.current_bin == "recycle"
    assert demo.item_name == "plastic_container"
    assert demo.confidence == pytest.approx(0.91)


@pytest.mark.parametrize(
    "outcome,expected_screen,expected_bin",
    [
        ("recycling", demo_module.RESULT, "recycle"),
        ("landfill", demo_module.RESULT, "trash"),
        ("special_disposal", demo_module.SPECIAL, "special_disposal"),
        ("manual_review", demo_module.MANUAL_REVIEW, "recycle"),
    ],
)
def test_classifier_outcome_routes_to_matching_firmware_screen(
    outcome, expected_screen, expected_bin
):
    demo = make_demo(outcome)
    demo._show_classification(classification(outcome), now=20)

    assert demo.screen == expected_screen
    assert demo.current_bin == expected_bin


def test_connection_and_invalid_response_errors_use_firmware_error_screens():
    unavailable = demo_module.FirmwareUIDemo(
        classifier=lambda *_: (_ for _ in ()).throw(
            demo_module.ClassifierUnavailable("offline")
        ),
        executor=ImmediateExecutor(),
    )
    unavailable.screen = demo_module.ANALYZING
    unavailable.future = CompletedFuture(error=demo_module.ClassifierUnavailable("offline"))
    unavailable.tick(now=5)
    assert unavailable.screen == demo_module.WIFI_ERROR

    invalid = demo_module.FirmwareUIDemo(
        classifier=lambda *_: (_ for _ in ()).throw(ValueError("bad payload")),
        executor=ImmediateExecutor(),
    )
    invalid.screen = demo_module.ANALYZING
    invalid.future = CompletedFuture(error=ValueError("bad payload"))
    invalid.tick(now=5)
    assert invalid.screen == demo_module.MANUAL_REVIEW


def test_correction_flow_records_user_choice_and_returns_through_qr():
    demo = make_demo()
    demo._show_classification(classification(), now=0)

    demo.handle_click(350, 280, now=1)
    assert demo.screen == demo_module.PICK_BIN
    demo.handle_click(240, 120, now=2)
    assert demo.screen == demo_module.PICK_REASON
    demo.handle_click(100, 100, now=3)
    assert demo.screen == demo_module.PICK_MATERIAL
    demo.handle_click(100, 180, now=4)

    assert demo.screen == demo_module.RESULT
    assert demo.corrected
    assert demo.current_bin == "trash"
    assert demo.feedback_events == [{
        "shown": "recycle",
        "correct": "trash",
        "reason": "wrong_material",
        "item": "plastic_container",
        "changed_material": "glass",
    }]

    demo.tick(now=7)
    assert demo.screen == demo_module.QR
    demo.tick(now=12)
    assert demo.screen == demo_module.IDLE


def test_wrong_material_choices_match_active_model_classes():
    ml_root = Path(__file__).resolve().parents[2]
    metadata_path = (
        ml_root
        / "artifacts"
        / "models"
        / "smart_sort_classifier"
        / "smart_sort_classifier.classes.json"
    )
    model_classes = json.loads(metadata_path.read_text(encoding="utf-8"))["classes"]

    assert [value for _label, value in demo_module.MATERIAL_OPTIONS] == model_classes


def test_special_disposal_screen_shows_detected_item(monkeypatch):
    demo = make_demo("special_disposal")
    demo._show_classification(classification("special_disposal"), now=0)
    text_spy = Mock(wraps=demo._text)
    monkeypatch.setattr(demo, "_text", text_spy)

    image = demo.render(now=0)

    assert any(
        call.args[2] == f"Detected: {demo.item_name}"
        for call in text_spy.call_args_list
    )
    assert any(call.args[2] == "Looks right" for call in text_spy.call_args_list)
    assert any(call.args[2] == "That's wrong" for call in text_spy.call_args_list)
    assert tuple(image[0, 0]) == tuple(reversed(demo_module.C_RUST))
    demo.handle_click(100, 280, now=1)
    assert demo.screen == demo_module.QR
    assert demo.feedback_events[0]["correct"] == "special_disposal"


def test_special_disposal_correction_offers_other_disposal_and_confirms(monkeypatch):
    demo = make_demo("special_disposal")
    demo._show_classification(classification("special_disposal"), now=0)
    text_spy = Mock(wraps=demo._text)
    monkeypatch.setattr(demo, "_text", text_spy)

    demo.handle_click(350, 280, now=1)
    assert demo.screen == demo_module.PICK_BIN
    demo.render(now=1)
    assert any(call.args[2] == "Other\ndisposal" for call in text_spy.call_args_list)

    demo.handle_click(390, 120, now=2)
    assert demo.screen == demo_module.PICK_REASON
    demo.handle_click(350, 175, now=3)

    assert demo.screen == demo_module.SPECIAL
    assert demo.corrected
    assert demo.current_bin == "special_disposal"
    assert demo.feedback_events == [{
        "shown": "special_disposal",
        "correct": "special_disposal",
        "reason": "something_else",
        "item": "plastic_container",
        "changed_material": None,
    }]
    demo.tick(now=6)
    assert demo.screen == demo_module.QR


def test_render_matches_firmware_dimensions_and_recycle_palette():
    demo = make_demo()
    demo._show_classification(classification(), now=0)

    image = demo.render(now=0)

    assert image.shape == (320, 480, 3)
    assert tuple(image[0, 0]) == tuple(reversed(demo_module.C_BLUE))


def test_scan_preview_renders_when_camera_frame_is_missing():
    demo = make_demo()
    demo.start_scan(now=1)

    rendered = demo.render(frame=None, now=1)

    assert rendered.shape == (320, 480, 3)
    assert demo.screen == demo_module.SCAN


@pytest.mark.parametrize(
    "screen",
    [
        demo_module.IDLE,
        demo_module.SCAN,
        demo_module.ANALYZING,
        demo_module.RESULT,
        demo_module.PICK_BIN,
        demo_module.PICK_REASON,
        demo_module.PICK_MATERIAL,
        demo_module.SPECIAL,
        demo_module.MANUAL_REVIEW,
        demo_module.WIFI_ERROR,
        demo_module.QR,
    ],
)
def test_every_firmware_screen_renders_at_480_by_320(screen):
    demo = make_demo()
    demo.screen = screen

    image = demo.render(np.zeros((40, 60, 3), dtype=np.uint8), now=1)

    assert image.shape == (320, 480, 3)


def test_classifier_posts_jpeg_and_validates_firmware_contract(monkeypatch):
    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return classification()

    post = Mock(return_value=Response())
    monkeypatch.setattr(demo_module.requests, "post", post)
    demo = demo_module.FirmwareUIDemo(executor=ImmediateExecutor())

    result = demo._classify(b"jpeg", "http://localhost:8000/classify")

    assert result["classification"] == "recycling"
    assert result["material"] == "plastic_container"
    assert result["confidence"] == pytest.approx(0.91)
    post.assert_called_once()
    assert post.call_args.kwargs["files"]["file"][2] == "image/jpeg"
    assert post.call_args.kwargs["timeout"] == demo_module.REQUEST_TIMEOUT_SECONDS


def test_save_scan_uploads_photo_then_saves_reviewed_result(monkeypatch):
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        response = Mock(status_code=201)
        response.json.return_value = (
            {"image_path": "2026/12/07/1.jpg"} if url.endswith("/api/image")
            else {"transaction_id": 5})
        return response

    monkeypatch.setattr(demo_module.requests, "post", fake_post)
    event = {"shown": "recycle", "correct": "trash", "reason": "wrong_material",
             "item": "Glass", "changed_material": "aluminum_can"}
    result = {"classification": "recycling", "material": "Glass",
              "confidence": 0.7, "latency_ms": 120.0}

    message = demo_module.save_scan("http://server:8000", event, result, b"jpeg")

    assert message == "saved transaction 5"
    assert calls[0][0] == "http://server:8000/api/image"
    assert calls[0][1]["data"] == b"jpeg"
    assert calls[1][0] == "http://server:8000/api/transactions/finalize"
    assert calls[1][1]["json"] == {
        "original_category": "recycling", "category": "trash", "material": "Glass",
        "changed_material": "aluminum_can", "confidence": 0.7, "latency_ms": 120.0,
        "feedback_reason": "Wrong material", "image_path": "2026/12/07/1.jpg",
    }


def test_save_scan_skips_special_disposal(monkeypatch):
    post = Mock()
    monkeypatch.setattr(demo_module.requests, "post", post)
    event = {"shown": "special_disposal", "correct": "special_disposal",
             "reason": "none", "item": "Battery", "changed_material": None}

    assert "not saved" in demo_module.save_scan("http://server:8000", event, {}, b"jpeg")
    post.assert_not_called()


def test_demo_saves_only_when_given_a_server_url(monkeypatch):
    saved = []
    monkeypatch.setattr(demo_module, "save_scan",
                        lambda url, event, result, jpeg: saved.append(url) or "ok")
    demo = make_demo(save_url="http://server:8000")
    demo._show_classification(classification(), now=0)
    demo.handle_click(100, 280, now=1)   # "Looks right"
    demo.close()
    assert saved == ["http://server:8000"]
