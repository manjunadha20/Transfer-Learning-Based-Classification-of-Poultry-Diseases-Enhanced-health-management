"""Automated test suite for PoultryDetect.

Run with:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import io
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

import app as poultry_app
from disease_data import CLASS_LABELS, DISEASE_CATALOG


def make_test_image_bytes(fmt: str = "PNG", size: tuple[int, int] = (128, 128)) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", size, color=(34, 139, 87))
    img.save(buf, format=fmt)
    return buf.getvalue()


class TestPoultryDetectHelpers(unittest.TestCase):
    def test_class_labels_match_catalog(self):
        self.assertEqual(CLASS_LABELS, ["Coccidiosis", "Healthy", "Newcastle", "Salmonella"])
        for label in CLASS_LABELS:
            self.assertIn(label, DISEASE_CATALOG)
            self.assertIn("treatment", DISEASE_CATALOG[label])

    def test_preprocess_valid_image(self):
        raw = make_test_image_bytes("JPEG", (320, 240))
        arr = poultry_app.preprocess_image_bytes(raw)
        self.assertEqual(arr.shape, (1, 224, 224, 3))
        self.assertEqual(arr.dtype, np.float32)
        self.assertGreaterEqual(float(arr.min()), 0.0)
        self.assertLessEqual(float(arr.max()), 1.0)

    def test_preprocess_rejects_invalid_bytes(self):
        with self.assertRaises(ValueError):
            poultry_app.preprocess_image_bytes(b"not-an-image")

    def test_format_prediction_result(self):
        probs = np.array([0.05, 0.85, 0.04, 0.06])
        result = poultry_app.format_prediction_result(probs, "bird.jpg", 42.5)
        self.assertEqual(result["predicted_class"], "Healthy")
        self.assertEqual(result["confidence"], 85.0)
        self.assertEqual(len(result["probabilities"]), 4)
        self.assertTrue(result["probabilities"][0]["is_top"])

    def test_validate_contact_payload(self):
        clean, errors = poultry_app.validate_contact_payload({
            "name": "Asha Rao",
            "email": "asha@example.com",
            "phone": "+91 9876543210",
            "subject": "General Inquiry",
            "message": "Testing the upgraded contact endpoint.",
        })
        self.assertEqual(errors, [])
        self.assertIsNotNone(clean)

        bad, bad_errors = poultry_app.validate_contact_payload({
            "name": "A",
            "email": "invalid",
            "message": "short",
        })
        self.assertIsNone(bad)
        self.assertGreaterEqual(len(bad_errors), 3)


class TestPoultryDetectRoutes(unittest.TestCase):
    def setUp(self):
        poultry_app.app.config["TESTING"] = True
        self.client = poultry_app.app.test_client()

    def test_pages_render_200(self):
        for route in ["/", "/diseases", "/about", "/contact"]:
            resp = self.client.get(route)
            self.assertEqual(resp.status_code, 200, f"Route {route} failed")

    def test_404_page(self):
        resp = self.client.get("/does-not-exist")
        self.assertEqual(resp.status_code, 404)

    def test_api_health_and_diseases(self):
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["classes"], CLASS_LABELS)

        d_resp = self.client.get("/api/diseases")
        self.assertEqual(d_resp.status_code, 200)
        self.assertEqual(len(d_resp.get_json()["diseases"]), 4)

    def test_api_predict_with_mocked_model(self):
        fake_model = MagicMock()
        fake_model.predict.return_value = np.array([[0.72, 0.12, 0.08, 0.08]])
        with patch.object(poultry_app, "get_model", return_value=(fake_model, None)):
            with patch.object(poultry_app, "save_history_entry"):
                img_bytes = make_test_image_bytes("PNG")
                resp = self.client.post(
                    "/api/predict",
                    data={"file": (io.BytesIO(img_bytes), "sample.png")},
                    content_type="multipart/form-data",
                )
        self.assertEqual(resp.status_code, 200)
        payload = resp.get_json()
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["result"]["predicted_class"], "Coccidiosis")

    def test_api_predict_rejects_bad_extension(self):
        resp = self.client.post(
            "/api/predict",
            data={"file": (io.BytesIO(b"hello"), "notes.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()
