"""Stage 5 tests: descriptor conversion, imports, uploads, job integration."""
from __future__ import annotations

import csv
import io
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tool_runtime import discover_tools, run_tool, validate_tool_result
from plugin_uploads import router as upload_router
from plugin_jobs import router as job_router
from tools.descriptor_import.reader import load_descriptor


def dataset():
    return {
        "ids": ["mol_1", "mol_2", "mol_3"],
        "columns": {"SPAHM_2": [30., 60., 90.], "SPAHM_0": [10., 40., 70.],
                    "SPAHM_1": [20., 50., 80.], "energy": [-1., -2., -3.]},
        "meta": {"numericColumns": ["SPAHM_2", "SPAHM_0", "SPAHM_1", "energy"]},
        "descriptors": {},
    }


class TestDescriptorUtilities(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.env = patch.dict(os.environ, {
            "MOLCRAFT_PLUGIN_UPLOADS_DIR": str(self.root / "uploads"),
            "MOLCRAFT_PLUGIN_JOBS_DIR": str(self.root / "jobs"),
            "MOLCRAFT_ANALYSIS_RESULTS_DIR": str(self.root / "results"),
        })
        self.env.start()
        self.addCleanup(self.env.stop)
        specs, errors = discover_tools()
        self.assertEqual(errors, [])
        self.specs = {item.id: item for item in specs}

    def test_discovery_and_column_conversion(self):
        self.assertIn("descriptor_from_columns", self.specs)
        self.assertIn("descriptor_import", self.specs)
        params = {"descriptor_name": "SPAHM", "columns": ["SPAHM_2", "SPAHM_1", "SPAHM_0"],
                  "keep_columns": False}
        result = run_tool(self.specs["descriptor_from_columns"], dataset(), params)
        self.assertEqual(result["addDescriptor"]["dim"], 3)
        self.assertEqual(result["addDescriptor"]["valuesById"]["mol_1"], [10., 20., 30.])
        self.assertEqual(result["removeColumns"], ["SPAHM_0", "SPAHM_1", "SPAHM_2"])
        self.assertIn("energy", dataset()["columns"])
        params["keep_columns"] = True
        self.assertNotIn("removeColumns", run_tool(self.specs["descriptor_from_columns"], dataset(), params))

    def test_column_converter_rejects_bad_data(self):
        data = dataset()
        data["columns"]["SPAHM_1"][1] = float('nan')
        with self.assertRaisesRegex(Exception, "Invalid numeric value"):
            run_tool(self.specs["descriptor_from_columns"], data, {
                "descriptor_name": "SPAHM", "columns": ["SPAHM_0", "SPAHM_1"]})
        with self.assertRaisesRegex(ValueError, "nonexistent"):
            validate_tool_result({"removeColumns": ["absent"]}, dataset())

    def test_csv_id_matches_shuffled_rows(self):
        path = self.root / "vectors.csv"
        path.write_text("id,SPAHM_1,SPAHM_0\nmol_3,32,31\nmol_1,12,11\nmol_2,22,21\n")
        vec, dim, missing = load_descriptor(str(path), path.name, "id", "values", "ids",
                                            "id", dataset()["ids"], False)
        self.assertEqual(dim, 2)
        self.assertEqual(missing, 0)
        self.assertEqual(vec["mol_1"], [11., 12.])
        self.assertEqual(vec["mol_3"], [31., 32.])

    def test_csv_rejects_unknown_duplicate_or_missing_ids(self):
        path = self.root / "vectors.csv"
        for content, expected in [
            ("id,a\nmol_1,1\nunknown,2\nmol_3,3\n", "unknown molecule"),
            ("id,a\nmol_1,1\nmol_1,2\nmol_3,3\n", "duplicate molecule"),
            ("id,a\nmol_1,1\nmol_2,2\n", "missing 1"),
        ]:
            path.write_text(content)
            with self.assertRaisesRegex(ValueError, expected):
                load_descriptor(str(path), path.name, "id", "values", "ids",
                                "id", dataset()["ids"], False)
        vec, _, missing = load_descriptor(str(path), path.name, "id", "values", "ids",
                                          "id", dataset()["ids"], True)
        self.assertEqual((len(vec), missing), (2, 1))

    def test_numpy_id_and_row_order(self):
        path = self.root / "vectors.npz"
        np.savez(path, values=np.array([[7, 8], [3, 4], [5, 6]], dtype=np.float32),
                 ids=np.array(["mol_3", "mol_1", "mol_2"]))
        vec, dim, missing = load_descriptor(str(path), path.name, "id", "values", "ids",
                                            "id", dataset()["ids"], False)
        self.assertEqual((dim, missing), (2, 0))
        self.assertEqual(vec["mol_1"], [3., 4.])
        arr = self.root / "vectors.npy"
        np.save(arr, np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "do not contain molecule IDs"):
            load_descriptor(str(arr), arr.name, "id", "values", "ids", "id", dataset()["ids"], False)
        vec, _, _ = load_descriptor(str(arr), arr.name, "id", "values", "ids",
                                    "row_order", dataset()["ids"], False)
        self.assertEqual(vec["mol_2"], [3., 4.])

    def test_rejects_pickle_object_array_and_nonfinite(self):
        npy = self.root / "vectors.npy"
        np.save(npy, np.array([[1, 2], [float('inf'), 3], [4, 5]]))
        with self.assertRaisesRegex(ValueError, "NaN or infinity"):
            load_descriptor(str(npy), npy.name, "id", "values", "ids",
                            "row_order", dataset()["ids"], False)
        np.save(npy, np.array([[1], [2], [3]], dtype=object))
        with self.assertRaises(ValueError):
            load_descriptor(str(npy), npy.name, "id", "values", "ids",
                            "row_order", dataset()["ids"], False)

    def test_file_upload_and_async_plugin_integration(self):
        app = FastAPI()
        app.include_router(upload_router)
        app.include_router(job_router)
        client = TestClient(app)
        csv_bytes = b"id,score_0,score_1\nmol_3,3,30\nmol_1,1,10\nmol_2,2,20\n"
        response = client.post("/tools/uploads", files={"file": ("vectors.csv", csv_bytes, "text/csv")})
        self.assertEqual(response.status_code, 201, response.text)
        token = response.json()["uploadId"]
        self.assertEqual(client.delete('/tools/uploads/../../invalid').status_code, 404)
        resp = client.post("/tools/descriptor_import/jobs", json={
            "dataset": dataset(),
            "params": {"descriptor_file": token, "descriptor_name": "EXTERNAL", "matching": "id"},
        })
        self.assertEqual(resp.status_code, 202, resp.text)
        job_id = resp.json()["jobId"]
        for _ in range(150):
            job = client.get(f"/tools/jobs/{job_id}").json()
            if job["status"] in {"completed", "failed", "interrupted"}:
                break
            time.sleep(.06)
        self.assertEqual(job["status"], "completed", job)
        result = client.get(f"/tools/jobs/{job_id}/result").json()
        self.assertEqual(result["addDescriptor"]["valuesById"]["mol_1"], [1., 10.])
        self.assertEqual(result["addDescriptor"]["source"]["kind"], "file")
        self.assertEqual(client.delete(f"/tools/uploads/{token}").status_code, 200)

    def test_row_order_requires_confirmation(self):
        from tools.descriptor_import.runner import run_tool as run_import
        path = self.root / "data.npy"
        np.save(path, np.ones((3, 2), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "explicitly confirm"):
            run_import(dataset(), {"descriptor_file": {"path": str(path), "filename": "data.npy"},
                                   "descriptor_name": "X", "matching": "row_order"})
