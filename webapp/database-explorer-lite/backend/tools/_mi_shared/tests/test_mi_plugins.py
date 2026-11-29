"""Wiring tests for the two MI tools (estimators stubbed to avoid replacing research code)."""
from __future__ import annotations

import unittest
from unittest.mock import patch
from types import SimpleNamespace

from tools._mi_shared import framework as mi
from analysis_results import validate_analysis_result
from tool_runtime import discover_tools, run_tool


def synthetic_dataset():
    ids = [f"m{i}" for i in range(12)]
    return {
        "ids": ids,
        "columns": {"energy": [float(i * i + i % 3) for i in range(12)]},
        "meta": {"numericColumns": ["energy"], "datasetId": "synthetic"},
        "descriptors": {
            "SPAHM": {"valuesById": {entry: [float(i), float(i*i+2), float(i%4)] for i, entry in enumerate(ids)}},
            "ID": {"valuesById": {entry: [float(i*2+1), float((i+1)%5)] for i, entry in enumerate(ids)}},
        },
    }


def deterministic_estimate(X, y, estimator, k):
    return float(X.shape[1]) * {"gaussian": 0.11, "gcmi": 0.08, "ksg": 0.13}[estimator]


class TestMIPlugins(unittest.TestCase):
    def test_discover_manifests(self):
        specs, errors = discover_tools()
        self.assertEqual(errors, [])
        by_id = {item.id: item for item in specs}
        self.assertIn("mi_individual", by_id)
        self.assertIn("mi_combination", by_id)
        self.assertEqual(by_id["mi_individual"].raw["output"]["kind"], "add_analysis")

    def test_individual_tool_contract(self):
        dataset = synthetic_dataset()
        specs, _ = discover_tools()
        spec = next(item for item in specs if item.id == "mi_individual")
        params = {"descriptor_name": "SPAHM", "target": "energy", "estimators": ["gaussian", "gcmi", "ksg"],
                  "run_individual": True, "run_pairwise": True, "run_full": True,
                  "max_pairs": 5000, "max_full_dimension": 300, "k": 5, "local_ksg": False}
        with patch.object(mi, "estimate", side_effect=deterministic_estimate), patch.object(mi, "_gcmi_module", return_value=SimpleNamespace(gcmi_no_pca_from_samples=lambda X,y,seed=42: float(X.shape[1])*0.08)):
            result = run_tool(spec, dataset, params)
        self.assertIn("addAnalysis", result)
        analysis = validate_analysis_result(result["addAnalysis"][0])
        tables = {t["id"]: t for t in analysis["tables"]}
        self.assertEqual(len(tables["individual_features"]["rows"]), 3)
        self.assertEqual(len(tables["pairwise_features"]["rows"]), 3)
        self.assertEqual(len(tables["full_vs_individual"]["rows"]), 1)
        self.assertEqual(tables["individual_features"]["rows"][0][2], 0.11)

    def test_combination_tool_contract(self):
        dataset = synthetic_dataset()
        specs, _ = discover_tools()
        spec = next(item for item in specs if item.id == "mi_combination")
        params = {"descriptor_a": "SPAHM", "descriptor_b": "ID", "target": "energy",
                  "estimators": ["gaussian", "gcmi"], "run_full": True, "run_cross": True,
                  "max_cross_pairs": 5000, "max_full_dimension": 300, "k": 5, "local_ksg": False}
        with patch.object(mi, "estimate", side_effect=deterministic_estimate), patch.object(mi, "_gcmi_module", return_value=SimpleNamespace(gcmi_no_pca_from_samples=lambda X,y,seed=42: float(X.shape[1])*0.08)):
            result = run_tool(spec, dataset, params)
        analysis = validate_analysis_result(result["addAnalysis"][0])
        tables = {t["id"]: t for t in analysis["tables"]}
        self.assertEqual(len(tables["representation_combination"]["rows"]), 3)
        self.assertEqual(len(tables["cross_representation_pairs"]["rows"]), 6)
        self.assertEqual(tables["cross_representation_pairs"]["rows"][0][0], "SPAHM")
        self.assertIsNone(tables["cross_representation_pairs"]["rows"][0][8])  # KSG absent

    def test_invalid_descriptor_and_invalid_params(self):
        ds = synthetic_dataset()
        with self.assertRaisesRegex(ValueError, "Select two different"):
            mi.run_combination(ds, {"descriptor_a": "SPAHM", "descriptor_b": "SPAHM", "target": "energy"})
        with self.assertRaisesRegex(ValueError, "at least one MI estimator"):
            mi.run_single(ds, {"descriptor_name": "SPAHM", "target": "energy", "estimators": []})
        with self.assertRaisesRegex(ValueError, "Descriptor"):
            mi.run_single(ds, {"descriptor_name": "missing", "target": "energy"})

    def test_pair_sampling_is_deterministic(self):
        ds = synthetic_dataset()
        Xs, y, _ = mi._read_dataset(ds, ["SPAHM", "ID"], "energy")
        with patch.object(mi, "estimate", side_effect=deterministic_estimate):
            ia = mi.individual(Xs[0], y, ("gaussian",), 5)
            ib = mi.individual(Xs[1], y, ("gaussian",), 5)
            a, total = mi.pairwise(Xs[0], y, ia, "SPAHM", ("gaussian",), 5, 2, False,
                                   B=Xs[1], ind_B=ib, name_B="ID")
            b, _ = mi.pairwise(Xs[0], y, ia, "SPAHM", ("gaussian",), 5, 2, False,
                                B=Xs[1], ind_B=ib, name_B="ID")
        self.assertEqual(total, 6)
        self.assertEqual([(r['i'], r['j']) for r in a], [(r['i'], r['j']) for r in b])


if __name__ == "__main__":
    unittest.main()
