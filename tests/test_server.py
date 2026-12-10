import io
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from fastapi.testclient import TestClient

from server.server import app, get_repo, ml


class ScanServerTests(unittest.TestCase):
    def setUp(self):
        self.repo = Mock()
        self.repo.log_scan.return_value = 42
        app.dependency_overrides[get_repo] = lambda: self.repo
        self.client = TestClient(app)

    def tearDown(self):
        app.dependency_overrides.clear()

    def test_classified_scan_is_available_to_dashboard(self):
        response = self.client.post(
            "/api/scan",
            json={
                "barcode": "012345678905",
                "item_name": "Bottle",
                "material": "plastic",
                "category": "recycling",
                "latency_ms": 120.5,
            }
        )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["status"], "success")
        self.assertEqual(response.json()["transaction_id"], 42)
        self.assertEqual(response.json()["bin_direction"], "left")
        self.repo.log_scan.assert_called_once()
        scan, status, direction = self.repo.log_scan.call_args.args
        self.assertEqual(scan.barcode, "012345678905")
        self.assertEqual(scan.item_name, "Bottle")
        self.assertEqual(scan.material, "plastic")
        self.assertEqual(status, "success")
        self.assertEqual(direction, "left")

    def test_unclassified_scan_is_logged_without_a_disposal_transaction(self):
        self.repo.log_scan.return_value = None
        response = self.client.post(
            "/api/scan",
            json={"barcode": "12345", "material": "unknown", "category": None},
        )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["status"], "retry")
        self.assertIsNone(response.json()["transaction_id"])
        self.assertIsNone(response.json()["bin_direction"])
        self.repo.log_scan.assert_called_once()
        _, status, direction = self.repo.log_scan.call_args.args
        self.assertEqual(status, "retry")
        self.assertIsNone(direction)

    def test_missing_barcode_is_rejected(self):
        response = self.client.post(
            "/api/scan",
            json={"category": "trash"},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("barcode", response.json()["error"])


class FinalizeTests(unittest.TestCase):
    """/api/transactions/finalize: the kiosk's reviewed camera result."""

    def setUp(self):
        self.repo = Mock()
        self.repo.save_camera_transaction.return_value = {"id": 7}
        app.dependency_overrides[get_repo] = lambda: self.repo
        self.client = TestClient(app)

    def tearDown(self):
        app.dependency_overrides.clear()

    def finalize(self, **overrides):
        body = {"original_category": "recycling", "category": "recycling",
                "confidence": 0.9, "latency_ms": 40, "material": "Cardboard",
                "image_path": "2026/12/06/143012-123456.jpg"} | overrides
        return self.client.post("/api/transactions/finalize", json=body)

    def saved_row(self):
        return self.repo.save_camera_transaction.call_args.args[0]

    def test_accepted_result_is_saved_with_its_photo(self):
        response = self.finalize()

        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["transaction_id"], 7)
        row = self.saved_row()
        self.assertEqual(row["image_path"], "2026/12/06/143012-123456.jpg")
        self.assertEqual(row["bin_direction"], "left")
        self.assertFalse(row["feedback_provided"])

    def test_correction_counts_as_feedback(self):
        response = self.finalize(category=" Trash ", changed_material="Glass")

        self.assertEqual(response.json()["bin_direction"], "right")
        row = self.saved_row()
        self.assertEqual((row["category"], row["changed_material"]), ("trash", "glass"))
        self.assertTrue(row["feedback_provided"])

    def test_model_class_is_accepted_as_changed_material(self):
        # The webcam demo sends the model's class names, e.g. "aluminum_can".
        with patch.object(ml, "MATERIAL_CLASSES", ["aluminum_can", "battery"]):
            response = self.finalize(changed_material="aluminum_can")
        self.assertEqual(response.status_code, 201)
        self.assertEqual(self.saved_row()["changed_material"], "aluminum_can")

    def test_unknown_material_is_rejected(self):
        self.assertEqual(self.finalize(changed_material="banana").status_code, 400)
        self.repo.save_camera_transaction.assert_not_called()

    def test_database_failure_returns_503(self):
        self.repo.save_camera_transaction.side_effect = RuntimeError("down")
        self.assertEqual(self.finalize().status_code, 503)


class ClassifyTests(unittest.TestCase):
    """/classify on the main server, using the real model from ml/."""

    @classmethod
    def setUpClass(cls):
        cls.client_cm = TestClient(app)
        cls.client = cls.client_cm.__enter__()     # runs startup: loads the model

    @classmethod
    def tearDownClass(cls):
        cls.client_cm.__exit__(None, None, None)

    def jpeg(self):
        buffer = io.BytesIO()
        Image.new("RGB", (320, 240), (40, 120, 200)).save(buffer, format="JPEG")
        return buffer.getvalue()

    def test_health_reports_model_loaded(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok", "model_loaded": True})

    def test_photo_gets_a_disposal_decision(self):
        response = self.client.post(
            "/classify", files={"file": ("capture.jpg", self.jpeg(), "image/jpeg")})

        self.assertEqual(response.status_code, 200)   # the ESP32 only accepts 200
        body = response.json()
        self.assertEqual(set(body), {"classification", "confidence", "material", "latency_ms"})
        self.assertIn(body["classification"],
                      {"recycling", "landfill", "special_disposal", "manual_review"})
        self.assertTrue(0 <= body["confidence"] <= 1)

    def test_non_image_is_rejected(self):
        response = self.client.post(
            "/classify", files={"file": ("notes.txt", b"plain text", "text/plain")})
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
