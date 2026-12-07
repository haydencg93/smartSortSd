import importlib
import runpy
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import requests

from scripts.prototypes import pc_proto_ml


def test_import_does_not_open_a_camera(monkeypatch):
    open_camera = Mock(side_effect=AssertionError("camera opened during import"))
    monkeypatch.setattr(pc_proto_ml.cv2, "VideoCapture", open_camera)

    importlib.reload(pc_proto_ml)

    open_camera.assert_not_called()


def test_presence_filter_discards_isolated_sensor_noise_but_detects_a_region():
    baseline = np.zeros((100, 100), dtype=np.uint8)
    isolated_noise = baseline.copy()
    isolated_noise[50, 50] = 255
    object_region = baseline.copy()
    object_region[30:70, 30:70] = 255

    assert pc_proto_ml.presence_fraction_from(isolated_noise, baseline) == 0
    assert pc_proto_ml.presence_fraction_from(object_region, baseline) > 0.15


def test_gray_conversion_returns_blurred_grayscale():
    frame = np.zeros((12, 16, 3), dtype=np.uint8)
    gray = pc_proto_ml.to_gray_blur(frame)

    assert gray.shape == (12, 16)
    assert gray.dtype == np.uint8


def test_send_for_classification_posts_a_resized_jpeg(monkeypatch):
    response = Mock()
    response.json.return_value = {
        "material": "glass",
        "classification": "recycling",
        "confidence": 0.9,
    }
    response.raise_for_status.return_value = None
    post = Mock(return_value=response)
    monkeypatch.setattr(pc_proto_ml.requests, "post", post)

    pc_proto_ml.send_for_classification(np.zeros((40, 50, 3), dtype=np.uint8))

    post.assert_called_once()
    call = post.call_args
    assert call.kwargs["timeout"] == pc_proto_ml.REQUEST_TIMEOUT_SECONDS
    filename, jpeg, mime = call.kwargs["files"]["file"]
    assert filename == "item.jpg"
    assert mime == "image/jpeg"
    decoded = pc_proto_ml.cv2.imdecode(
        np.frombuffer(jpeg, dtype=np.uint8), pc_proto_ml.cv2.IMREAD_COLOR
    )
    assert decoded.shape == (224, 224, 3)


def test_send_for_classification_does_not_request_when_jpeg_encoding_fails(monkeypatch):
    post = Mock()
    monkeypatch.setattr(pc_proto_ml.requests, "post", post)
    monkeypatch.setattr(pc_proto_ml.cv2, "imencode", lambda *_args: (False, None))

    pc_proto_ml.send_for_classification(np.zeros((20, 20, 3), dtype=np.uint8))

    post.assert_not_called()


def test_send_for_classification_reports_http_timeouts(monkeypatch, capsys):
    monkeypatch.setattr(
        pc_proto_ml.requests,
        "post",
        Mock(side_effect=requests.exceptions.Timeout("slow server")),
    )

    pc_proto_ml.send_for_classification(np.zeros((20, 20, 3), dtype=np.uint8))

    assert "Request timed out" in capsys.readouterr().out


def test_camera_loop_scans_once_after_stable_presence_and_releases_camera(monkeypatch):
    gray_frames = [0, 100, 120, 100] + [100] * 20
    frame_count = len(gray_frames)

    class FakeCamera:
        def __init__(self):
            self.index = 0
            self.release = Mock()

        def read(self):
            if self.index >= frame_count:
                return False, None
            self.index += 1
            return True, np.zeros((32, 32, 3), dtype=np.uint8)

    camera = FakeCamera()
    monkeypatch.setattr(pc_proto_ml.cv2, "VideoCapture", lambda _device: camera)
    monkeypatch.setattr(pc_proto_ml, "to_gray_blur", lambda _roi: np.full(
        (4, 4), gray_frames.pop(0), dtype=np.uint8
    ))
    monkeypatch.setattr(pc_proto_ml, "presence_fraction_from", lambda *_args: 0.2)
    monkeypatch.setattr(pc_proto_ml.time, "time", lambda: 0.0)
    classify = Mock()
    monkeypatch.setattr(pc_proto_ml, "send_for_classification", classify)
    monkeypatch.setattr(pc_proto_ml.cv2, "imshow", lambda *_args: None)
    monkeypatch.setattr(pc_proto_ml.cv2, "rectangle", lambda *_args: None)
    monkeypatch.setattr(pc_proto_ml.cv2, "putText", lambda *_args: None)
    keys = iter([-1] * (frame_count - 1) + [ord("q")])
    monkeypatch.setattr(pc_proto_ml.cv2, "waitKey", lambda _delay: next(keys))
    destroy = Mock()
    monkeypatch.setattr(pc_proto_ml.cv2, "destroyAllWindows", destroy)

    pc_proto_ml.main()

    classify.assert_called_once()
    camera.release.assert_called_once()
    destroy.assert_called_once()


def test_camera_loop_releases_resources_when_processing_raises(monkeypatch):
    class FakeCamera:
        release = Mock()

        def read(self):
            return True, np.zeros((32, 32, 3), dtype=np.uint8)

    camera = FakeCamera()
    monkeypatch.setattr(pc_proto_ml.cv2, "VideoCapture", lambda _device: camera)
    monkeypatch.setattr(pc_proto_ml, "to_gray_blur", Mock(side_effect=RuntimeError("bad frame")))
    destroy = Mock()
    monkeypatch.setattr(pc_proto_ml.cv2, "destroyAllWindows", destroy)

    with pytest.raises(RuntimeError, match="bad frame"):
        pc_proto_ml.main()

    camera.release.assert_called_once()
    destroy.assert_called_once()


@pytest.mark.parametrize(
    "arguments,expect_default_model",
    [
        (["--source", "0"], True),
        (["--source", "0", "--model", "custom.pt"], False),
        (["--source", "0", "--model=custom.pt"], False),
    ],
)
def test_yolo_pc_wrapper_supplies_model_only_when_not_explicitly_configured(
    monkeypatch, arguments, expect_default_model
):
    repo_root = Path(__file__).resolve().parents[3]
    wrapper = repo_root / "ml" / "scripts" / "prototypes" / "pc_proto_ml_yolo.py"
    captured = Mock()
    monkeypatch.setattr(runpy, "run_path", captured)
    monkeypatch.setattr(sys, "argv", [str(wrapper), *arguments])
    monkeypatch.setattr(sys, "path", list(sys.path))

    exec(
        compile(wrapper.read_text(encoding="utf-8"), str(wrapper), "exec"),
        {"__name__": "__main__", "__file__": str(wrapper)},
    )

    forwarded = sys.argv[1:]
    if expect_default_model:
        assert forwarded[:2] == [
            "--model",
            str(repo_root / "ml" / "artifacts" / "models" / "yolo" / "yolo11n.pt"),
        ]
    else:
        assert forwarded == arguments
    captured.assert_called_once_with(
        str(repo_root / "firmware" / "desktop" / "yolo11n_pc_test.py"),
        run_name="__main__",
    )
