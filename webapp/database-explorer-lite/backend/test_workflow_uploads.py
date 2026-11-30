"""Smoke checks for file references retained by cross-tool workflow steps."""
from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from plugin_uploads import router


class TestWorkflowFilePreflight(unittest.TestCase):
    def test_existing_missing_and_invalid_file_refs(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch.dict(os.environ, {"MOLCRAFT_PLUGIN_UPLOADS_DIR": temp}):
                app = FastAPI()
                app.include_router(router)
                client = TestClient(app)
                upload = client.post("/tools/uploads", files={"file": ("values.npz", b"not-real-npz", "application/octet-stream")})
                self.assertEqual(upload.status_code, 201)
                token = upload.json()["uploadId"]
                info = client.get(f"/tools/uploads/{token}")
                self.assertEqual(info.status_code, 200)
                self.assertEqual(info.json(), {"uploadId": token, "filename": "values.npz", "size": 12})
                self.assertNotIn("path", info.json())
                self.assertEqual(client.get("/tools/uploads/not-a-token").status_code, 404)
                self.assertEqual(client.delete(f"/tools/uploads/{token}").status_code, 200)
                self.assertEqual(client.get(f"/tools/uploads/{token}").status_code, 404)


if __name__ == '__main__':
    unittest.main()
