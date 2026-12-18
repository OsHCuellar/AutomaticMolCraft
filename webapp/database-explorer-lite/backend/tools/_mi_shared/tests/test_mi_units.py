"""MI unit regression tests, including the KSG local diagnostics path."""
import importlib.util
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tools._mi_shared import framework as mi


class TestMIUnits(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1234)
        self.x = rng.normal(size=(600, 2))
        self.y = 0.7 * self.x[:, 0] + rng.normal(size=600)

    def test_ksg_api_explicitly_requests_bits(self):
        def global_estimate(*args, **kwargs):
            self.assertEqual(kwargs["base"], 2)
            self.assertEqual(kwargs["approach"], "ksg")
            self.assertFalse(kwargs["normalize"])
            return 1.0
        def local_estimator(*args, **kwargs):
            self.assertEqual(kwargs["base"], 2)
            self.assertEqual(kwargs["measure"], "mi")
            return SimpleNamespace(result=lambda: 1.0, local_vals=lambda: [0.5, 1.5])
        stub = SimpleNamespace(mutual_information=global_estimate, estimator=local_estimator)
        with patch.object(mi, "_ksg_module", return_value=stub):
            self.assertEqual(mi.estimate(self.x, self.y, "ksg", 5), 1.0)
            result, local = mi.estimate_ksg_local(self.x, self.y, 5)
        self.assertEqual(result, 1.0)
        self.assertEqual(local["local_mean"], 1.0)
        self.assertEqual(local["local_std"], 0.5)
        self.assertEqual(local["local_cv"], 0.5)
        self.assertEqual(local["local_iqr"], 0.5)
        self.assertEqual(local["local_min"], 0.5)
        self.assertEqual(local["local_max"], 1.5)

    def test_units_annotate_information_but_not_ratios_or_flags(self):
        columns = mi.table("pairs", "pairs", [], mi.PAIRS)["columns"]
        units = {col["name"]: col.get("unit") for col in columns}
        for name in ["U_i", "U_pair", "U_i_plus_j", "A_U", "L_pair", "M_pair",
                     "local_mean", "local_std", "local_iqr", "local_q95"]:
            self.assertEqual(units[name], "bits")
        for name in ["local_cv", "ksg_effective_dim", "local_collapse_warning", "violates_ksg_bound"]:
            self.assertIsNone(units[name])
        self.assertAlmostEqual(mi._KSG_BOUND_TOL * math.log(2), 0.05)

    def test_gaussian_in_bits(self):
        rho = np.corrcoef(self.x[:, 0], self.y)[0, 1]
        expected_bits = -0.5 * np.log2(1 - rho*rho)
        self.assertAlmostEqual(mi.estimate(self.x[:, :1], self.y, "gaussian", 5), expected_bits, places=8)
        gc = mi._gcmi_module()
        xg = gc.copnorm(self.x[:, :1].T).ravel()
        yg = gc.copnorm(self.y.reshape(1, -1)).ravel()
        r = np.corrcoef(xg, yg)[0, 1]
        self.assertAlmostEqual(mi.estimate(self.x[:, :1], self.y, "gcmi", 5),
                               -0.5 * np.log2(1-r*r), places=8)

    @unittest.skipUnless(importlib.util.find_spec("infomeasure"), "infomeasure is not installed")
    def test_actual_infomeasure_against_nats(self):
        import infomeasure as im
        kwargs = dict(approach="ksg", k=5, normalize=False,
                      noise_level=1e-10, minkowski_p=np.inf)
        nats = im.estimator(self.x, self.y.reshape(-1, 1), measure="mi", base="e", **kwargs)
        expected = float(nats.result())/math.log(2)
        local_nats = np.asarray(nats.local_vals())
        self.assertAlmostEqual(mi.estimate(self.x, self.y, "ksg", 5), expected, places=6)
        result, local = mi.estimate_ksg_local(self.x, self.y, 5)
        self.assertAlmostEqual(result, expected, places=6)
        self.assertAlmostEqual(local["local_mean"], float(local_nats.mean()/math.log(2)), places=6)
        self.assertAlmostEqual(local["local_std"], float(local_nats.std()/math.log(2)), places=6)


if __name__ == "__main__":
    unittest.main()
