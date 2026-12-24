"""Verification test for FastAPI application routes and schemas."""

import sys
import unittest
from fastapi.testclient import TestClient

from app.main import app
from app.config import STYLE_PRESETS, RESOLUTION_PRESETS


class TestFastAPIRoutes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_presets_endpoint(self):
        response = self.client.get("/api/v1/presets")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("styles", data)
        self.assertIn("resolutions", data)
        self.assertIn("photorealistic", data["styles"])
        self.assertIn("1:1", data["resolutions"])
        print("[OK] Presets endpoint verified.")

    def test_gpu_endpoint(self):
        response = self.client.get("/api/v1/gpu")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("gpu", data)
        self.assertIn("vram", data)
        print(f"[OK] GPU endpoint verified: {data['gpu']['device_name']} (Available: {data['gpu']['available']})")

    def test_health_endpoint(self):
        response = self.client.get("/api/v1/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("status", data)
        print(f"[OK] Health endpoint verified: status = {data['status']}")

    def test_history_endpoint(self):
        response = self.client.get("/api/v1/history?limit=5")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("total", data)
        self.assertIn("images", data)
        print(f"[OK] History endpoint verified: total images = {data['total']}")

    def test_docs_endpoint(self):
        response = self.client.get("/docs")
        self.assertEqual(response.status_code, 200)
        print("[OK] Swagger documentation endpoint (/docs) verified.")


if __name__ == "__main__":
    unittest.main()
