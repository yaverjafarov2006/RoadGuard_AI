"""HTTP-only integration. No checkpoints, training data or model predictions."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import roadguard_rtx as rtx

ROOT = Path(__file__).resolve().parents[1]
try:
    import fastapi
    from fastapi.testclient import TestClient
    import httpx
    import numpy
    import uvicorn
except ImportError:
    TestClient = None


@unittest.skipUnless(TestClient, "Optional API test dependencies missing")
class Http(unittest.TestCase):
    def setUp(self):
        dummy = SimpleNamespace(setNumThreads=lambda n: None, ocl=SimpleNamespace(setUseOpenCL=lambda v: None))
        with patch.dict(os.environ), patch.dict(sys.modules, {"cv2":dummy}):
            self.server = rtx.load_server(ROOT/"windows")
        self.server.models["team-s"] = {"title":"Team 22"}
        self.app = self.server.web
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)
        self.headers = {"X-RoadGuard":self.server.PIN}

    def test_public_surface(self):
        for url in ["/", "/style.css", "/app.js"]:
            res = self.client.get(url)
            self.assertEqual(res.status_code, 200)
            self.assertIn("no-store", res.headers["cache-control"])
            self.assertNotIn(self.server.PIN, res.text)
        for path in ["/weights/roadguard_yolo11s.pt", "/manifest.json", "/docs", "/openapi.json"]:
            self.assertEqual(self.client.get(path,headers=self.headers).status_code,404)
        for path in ["/api/models", "/api/reference"]:
            self.assertEqual(self.client.get(path).status_code, 401)
        self.assertEqual(self.client.post("/api/detect/team-s").status_code,401)

    def test_pairing(self):
        path = "/api/models"
        self.assertEqual(self.client.get(path, headers={"X-RoadGuard":"invalid"}).status_code, 401)
        self.assertEqual(self.client.get(path, headers=self.headers).json(), {"team-s":{"title":"Team 22"}})

    def test_request_bounds(self):
        path = "/api/detect/team-s"
        self.assertEqual(self.client.post(path,headers=self.headers).status_code,415)
        self.headers["Content-Type"] = "image/jpeg"
        self.assertEqual(self.client.post(path,headers=self.headers,content=b"invalid").status_code,400)
        oversized = b"x" * (self.server.MAX+1)
        self.assertEqual(self.client.post(path,headers=self.headers,content=oversized).status_code,413)

    def test_unavailable_model(self):
        response = self.client.post("/api/detect/unknown", headers=self.headers)
        self.assertEqual(response.status_code, 404)
