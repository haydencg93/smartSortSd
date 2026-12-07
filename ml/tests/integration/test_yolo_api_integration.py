"""Offline wiring tests; fake server responses are NOT evidence of ML accuracy.

Run from the repository root:
python -m unittest discover -s ml/tests/integration -p 'test_yolo_api_integration.py' -v
"""
import contextlib
import http.server
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock

HERE = Path(__file__).resolve().parents[3] / 'firmware' / 'desktop'
sys.path.insert(0, str(HERE))
from auto_scan import AutoScan, Detection, State
import yolo11n_pc_test as bridge


RESULT = {"material": "plastic_container", "classification": "recycling",
          "confidence": .842, "latency_ms": 29.6}


class LocalAPI(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        if self.path != '/health':
            self.send_error(404)
            return
        body = json.dumps({"status": "ok", "model_loaded": True}).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != '/classify':
            self.send_error(404)
            return
        count = int(self.headers['Content-Length'])
        content = self.rfile.read(count)
        self.server.recorded.append(content)
        self.server.formats.append(self.headers.get('Content-Type', ''))
        body = json.dumps(RESULT).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@contextlib.contextmanager
def local_api_server():
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), LocalAPI)
    server.recorded = []
    server.formats = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, f'http://127.0.0.1:{server.server_address[1]}/classify'
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


class APITests(unittest.TestCase):
    def test_health_url(self):
        self.assertEqual(bridge.health_endpoint('http://127.0.0.1:8000/classify'),
                         'http://127.0.0.1:8000/health')
        self.assertEqual(bridge.health_endpoint('https://example.com/api/classify'),
                         'https://example.com/api/health')
        with self.assertRaises(bridge.ClassificationAPIError):
            bridge.health_endpoint('not-an-api-url')

    def test_real_http_multipart_jpeg_and_json(self):
        import requests
        with local_api_server() as (server, url):
            bridge.check_api(requests, url)
            result = bridge.classify_bytes(requests, url, b'\xff\xd8synth-jpeg\xff\xd9')
            self.assertEqual(result['material'], 'plastic_container')
            self.assertEqual(result['classification'], 'recycling')
            self.assertIn(b'name="file"', server.recorded[0])
            self.assertIn(b'filename="item.jpg"', server.recorded[0])
            self.assertIn(b'\xff\xd8synth-jpeg\xff\xd9', server.recorded[0])
            self.assertTrue(server.formats[0].startswith('multipart/form-data; boundary='))

    def test_single_image_cli_without_yolo_or_camera(self):
        from PIL import Image
        with local_api_server() as (server, url), tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / 'waste.png'
            Image.new('RGB', (45, 40), (30, 45, 60)).save(image)
            result = bridge.main(['--api-url', url, '--image', str(image)])
            self.assertEqual(result, 0)
            self.assertEqual(len(server.recorded), 1)
            self.assertIn(b'\x89PNG', server.recorded[0])
            self.assertIn(b'image/png', server.recorded[0])


    def test_automatic_camera_path_uploads_real_jpeg(self):
        """Mock YOLO/camera, but perform a real HTTP POST to an in-process server."""
        import time
        import types
        from unittest.mock import patch
        import numpy as np
        import cv2

        class FakeCamera:
            def __init__(self):
                self.frames = 0
            def isOpened(self):
                return True
            def read(self):
                if self.frames >= 35:
                    return False, None
                self.frames += 1
                time.sleep(.015)  # allow the background HTTP worker to finish
                return True, np.full((240, 320, 3), (50, 100, 180), dtype=np.uint8)
            def release(self):
                pass

        class Box:
            cls = types.SimpleNamespace(item=lambda: 39)
            conf = types.SimpleNamespace(item=lambda: .95)
            xyxy = [types.SimpleNamespace(tolist=lambda: [100, 70, 210, 180])]
        class FakeNet:
            def __init__(self, *args):
                pass
            def predict(self, *args, **kwargs):
                return [types.SimpleNamespace(boxes=[Box()], names={39:'bottle'})]

        fake_ultra = types.SimpleNamespace(YOLO=FakeNet)
        with local_api_server() as (server, url), \
            patch.dict(sys.modules, {'ultralytics': fake_ultra}), \
            patch.object(cv2, 'VideoCapture', return_value=FakeCamera()), \
            patch.object(cv2, 'imshow'), \
            patch.object(cv2, 'waitKey', return_value=-1), \
            patch.object(cv2, 'destroyAllWindows'):
            rc = bridge.main(['--api-url', url, '--source', '0', '--hold-ms', '0'])
            self.assertEqual(rc, 0)
            self.assertEqual(len(server.recorded), 1, 'Same object should only be scanned once')
            self.assertIn(b'image/jpeg', server.recorded[0])
            self.assertIn(b'\xff\xd8', server.recorded[0])

    def test_health_rejects_unloaded_model(self):
        client = Mock()
        client.get.return_value.json.return_value = {'status': 'ok', 'model_loaded': False}
        with self.assertRaisesRegex(bridge.ClassificationAPIError, 'model_loaded'):
            bridge.check_api(client, 'http://127.0.0.1:8000/classify')

    def test_rejects_unknown_model_class(self):
        wrong = dict(RESULT, material='metal')
        with self.assertRaisesRegex(bridge.ClassificationAPIError, 'nine-class'):
            bridge.validate_classification(wrong)

    def test_rejects_bad_api_response(self):
        for corrupt in (None, [], {}, dict(RESULT, confidence=float('nan')),
                        dict(RESULT, classification='not-a-disposal'),
                        dict(RESULT, latency_ms=-1), dict(RESULT, confidence=1.1)):
            with self.subTest(corrupt=corrupt):
                with self.assertRaises(bridge.ClassificationAPIError):
                    bridge.validate_classification(corrupt)

    def test_non_200_response_fails_loudly(self):
        client = Mock()
        client.post.return_value.raise_for_status.side_effect = RuntimeError('500 Internal Server Error')
        with self.assertRaisesRegex(bridge.ClassificationAPIError, '500 Internal'):
            bridge.classify_bytes(client, 'http://127.0.0.1:8000/classify', b'a')

    def test_sends_are_default_and_dry_run_is_opt_out(self):
        parser = bridge.build_parser()
        args = parser.parse_args([])
        self.assertFalse(args.dry_run)
        self.assertEqual(args.api_url, bridge.DEFAULT_URL)
        self.assertEqual(args.hold_ms, 500)
        self.assertEqual(args.rearm_ms, 1000)
        with self.assertRaises(SystemExit):
            bridge.validate_args(parser, parser.parse_args(['--send', '--dry-run']))

    def test_crop_uses_unmodified_pixel_frame(self):
        import numpy as np
        original = np.zeros((100, 100, 3), dtype='uint8')
        original[40:61, 40:61] = (32, 100, 190)
        item = Detection(39, .9, .4, .4, .6, .6)
        crop = bridge.crop_to_detection(original, item, pad=0)
        self.assertEqual(crop.shape, (20, 20, 3))
        self.assertTrue((crop == [32, 100, 190]).all())
        crop[:] = 0
        self.assertEqual(original[50,50].tolist(), [32,100,190])
        self.assertEqual(bridge.crop_to_zone(original, (.2,.2,.8,.8)).shape, (60,60,3))


class TriggerTests(unittest.TestCase):
    def test_yolo_person_does_not_trigger(self):
        gate = AutoScan(confirm_ms=500)
        person = Detection(0, .99, .35, .35, .7, .7)
        self.assertFalse(gate.update([person], 0))
        self.assertFalse(gate.update([person], 1000))
        self.assertEqual(gate.state, State.SEARCHING)

    def test_eligible_object_triggers_once_and_rearms_after_absence(self):
        gate = AutoScan(confirm_ms=500, rearm_ms=1000)
        bottle = Detection(39, .96, .35, .35, .60, .65)
        self.assertFalse(gate.update([bottle], 0))
        self.assertFalse(gate.update([bottle], 400))
        self.assertTrue(gate.update([bottle], 500))
        self.assertFalse(gate.update([bottle], 600))
        gate.capture_finished()
        self.assertEqual(gate.state, State.WAIT_FOR_REMOVAL)
        self.assertFalse(gate.update([bottle], 2000))
        self.assertFalse(gate.update([], 2100))
        self.assertFalse(gate.update([], 3100))
        self.assertEqual(gate.state, State.SEARCHING)
        self.assertFalse(gate.update([bottle], 3200))
        self.assertTrue(gate.update([bottle], 3700))

    def test_no_baseline_camera_image_needed(self):
        gate = AutoScan()
        self.assertFalse(hasattr(gate, 'baseline'))


if __name__ == '__main__':
    unittest.main(verbosity=2)
