"""Dataset-level mutual-information analysis for AutomaticMolCraft plugins.

The three estimators intentionally follow the user's scientific notebook:
  L: geom_elec_diversity.gcmi.mi_gg  (Gaussian MI)
  M: geom_elec_diversity.gcmi.gcmi_no_pca_from_samples (GCMI)
  U: infomeasure (KSG, base=2, normalize=False, noise_level=1e-10, p=infinity)

This module is independent of FastAPI, the job queue, and the web frontend.
Scientific outputs are compatible with analysis-result schema v1.
"""
from __future__ import annotations

from itertools import combinations
from math import comb
from typing import Any
import math

import numpy as np

LENSES = ("gaussian", "gcmi", "ksg")

# Preserve the original KSG warning thresholds, expressed now in bits.
_KSG_BOUND_TOL = 0.05 / math.log(2.0)
_KSG_ZERO_TOL = 1e-12 / math.log(2.0)


def selected_estimators(params: dict[str, Any]) -> tuple[str, ...]:
    raw = params.get("estimators", list(LENSES))
    if not isinstance(raw, list) or not raw:
        raise ValueError("Select at least one MI estimator")
    if any(not isinstance(value, str) or value not in LENSES for value in raw):
        raise ValueError(f"Estimators must be selected from {list(LENSES)}")
    return tuple(dict.fromkeys(raw))


def _read_dataset(dataset: dict[str, Any], descriptors: list[str], target: str):
    ids = [str(v) for v in dataset.get("ids", [])]
    target_values = (dataset.get("columns") or {}).get(target)
    if target_values is None or len(target_values) != len(ids):
        raise ValueError(f"Target property '{target}' must exist and have one value per dataset row")
    ds = dataset.get("descriptors") or {}
    values = []
    for name in descriptors:
        desc = ds.get(name)
        if not isinstance(desc, dict) or not isinstance(desc.get("valuesById"), dict):
            raise ValueError(f"Descriptor '{name}' must exist with valuesById")
        values.append(desc["valuesById"])
    rows, y_valid, by_desc = [], [], [[] for _ in descriptors]
    dimensions = [None] * len(descriptors)
    for i, row_id in enumerate(ids):
        try:
            y = float(target_values[i])
            vecs = []
            for which, mapping in enumerate(values):
                if row_id not in mapping:
                    raise ValueError("Missing descriptor entry")
                vec = np.asarray(mapping[row_id], dtype=float)
                if vec.ndim != 1 or vec.size == 0:
                    raise ValueError("Invalid descriptor shape")
                if dimensions[which] is None:
                    dimensions[which] = vec.size
                if vec.size != dimensions[which]:
                    raise ValueError("Inconsistent descriptor dimension")
                vecs.append(vec)
            if not np.isfinite(y) or not all(np.isfinite(v).all() for v in vecs):
                continue
        except (TypeError, ValueError, OverflowError):
            continue
        rows.append(row_id)
        y_valid.append(y)
        for dest, vec in zip(by_desc, vecs):
            dest.append(vec)
    if len(rows) < 10:
        raise ValueError(f"Only {len(rows)} aligned finite records; at least 10 are required")
    Xs = [np.asarray(parts, dtype=float) for parts in by_desc]
    return Xs, np.asarray(y_valid, dtype=float), {
        "n_samples": len(rows), "n_input_rows": len(ids),
        "n_dropped": len(ids) - len(rows), "descriptor_dimensions": [x.shape[1] for x in Xs],
    }


def _gcmi_module():
    from . import gcmi
    return gcmi


def _ksg_module():
    try:
        import infomeasure as im
    except ImportError as exc:
        raise RuntimeError("KSG requires infomeasure. Install it in the molcraft environment.") from exc
    return im


def _active_columns(X: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    return X[:, np.std(X, axis=0) > tol]


def estimate(X: np.ndarray, y: np.ndarray, estimator: str, k: int) -> float:
    """Match the notebook's estimator calls, including no feature normalization for KSG."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    X = _active_columns(X)
    if X.shape[1] == 0:
        return 0.0
    y2 = np.asarray(y, dtype=float).reshape(-1, 1)
    if estimator == "gaussian":
        return float(_gcmi_module().mi_gg(X.T, y2.T))
    if estimator == "gcmi":
        return float(_gcmi_module().gcmi_no_pca_from_samples(X, np.asarray(y, dtype=float).ravel()))
    if estimator == "ksg":
        return float(_ksg_module().mutual_information(
            X, y2, approach="ksg", k=k, normalize=False,
            noise_level=1e-10, minkowski_p=np.inf, base=2,
        ))
    raise ValueError(f"Unknown estimator: {estimator}")


def estimate_ksg_local(X: np.ndarray, y: np.ndarray, k: int) -> tuple[float, dict[str, Any]]:
    """Use the notebook's KSG local-estimate diagnostics for feature pairs."""
    X = _active_columns(X)
    if X.shape[1] == 0:
        return 0.0, {"local_median": 0.0, "local_iqr": 0.0, "local_cv": 0.0}
    im = _ksg_module()
    est = im.estimator(X, y.reshape(-1, 1), measure="mi", approach="ksg", k=k,
                       normalize=False, noise_level=1e-10, minkowski_p=np.inf, base=2)
    result = float(est.result())
    local = np.asarray(est.local_vals(), dtype=float)
    q25, q75 = np.quantile(local, [0.25, 0.75])
    mean, std = float(np.mean(local)), float(np.std(local))
    return result, {
        "local_mean": mean, "local_std": std,
        "local_cv": float(std / abs(mean)) if abs(mean) >= _KSG_ZERO_TOL else float("inf"),
        "local_median": float(np.median(local)), "local_iqr": float(q75-q25),
        "local_q01": float(np.quantile(local, 0.01)),
        "local_q05": float(np.quantile(local, 0.05)),
        "local_q25": float(q25), "local_q75": float(q75),
        "local_q95": float(np.quantile(local, 0.95)),
        "local_q99": float(np.quantile(local, 0.99)),
        "local_min": float(np.min(local)), "local_max": float(np.max(local)),
        "ksg_effective_dim": int(X.shape[1]),
    }


def _finite_json(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    return value


def _mi_bits_column(name: str) -> bool:
    """MI values, differences, sums and local summaries have logarithmic units."""
    return (
        name.startswith(("L_", "M_", "U_", "sum_L_", "sum_M_", "sum_U_",
                         "full_L_", "full_M_"))
        or name in {"A_L", "A_M", "A_U", "max_U_individual"}
        or (name.startswith("local_") and name not in {"local_cv", "local_collapse_warning"})
    )


def table(table_id: str, title: str, records: list[dict[str, Any]], schema: list[tuple[str, str]]):
    """Explicit schema retains types even for empty results or all-null columns."""
    return {
        "id": table_id, "title": title,
        "columns": [
            {"name": name, "type": typ, **({"unit": "bits"} if _mi_bits_column(name) else {})}
            for name, typ in schema
        ],
        "rows": [[_finite_json(record.get(name)) for name, _ in schema] for record in records],
    }


INDIVIDUAL = [
    ("feature_index", "integer"), ("feature", "string"),
    ("L_i_gaussian", "number"), ("M_i_gcmi", "number"), ("U_i_ksg", "number"),
    ("is_constant", "boolean"), ("n_valid", "integer"),
    ("M_minus_L", "number"), ("U_minus_M", "number"),
]
PAIRS = [
    ("descriptor", "string"), ("i", "integer"), ("j", "integer"),
    ("L_i", "number"), ("L_j", "number"), ("M_i", "number"), ("M_j", "number"),
    ("U_i", "number"), ("U_j", "number"),
    ("L_i_plus_j", "number"), ("M_i_plus_j", "number"), ("U_i_plus_j", "number"),
    ("L_pair", "number"), ("M_pair", "number"), ("U_pair", "number"),
    ("A_L", "number"), ("A_M", "number"), ("A_U", "number"),
    ("max_U_individual", "number"),
    ("violates_ksg_bound", "boolean"), ("local_collapse_warning", "boolean"),
    ("cv_warning", "boolean"), ("ksg_warning", "boolean"), ("ksg_status", "string"),
    ("local_mean", "number"), ("local_std", "number"), ("local_cv", "number"),
    ("local_median", "number"), ("local_iqr", "number"),
    ("local_q01", "number"), ("local_q05", "number"),
    ("local_q25", "number"), ("local_q75", "number"),
    ("local_q95", "number"), ("local_q99", "number"),
    ("local_min", "number"), ("local_max", "number"),
    ("ksg_effective_dim", "integer"),
]
FULL_VS_INDIVIDUAL = [
    ("descriptor", "string"), ("n_features", "integer"),
    ("sum_L_individual", "number"), ("sum_M_individual", "number"),
    ("sum_U_individual", "number"),
    ("full_L_gaussian", "number"), ("full_M_gcmi", "number"),
    ("full_done", "boolean"),
    ("ratio_full_to_sum_L", "number"), ("ratio_full_to_sum_M", "number"),
    ("redundancy_index_L", "number"), ("redundancy_index_M", "number"),
]
COMBINED = [
    ("descriptor", "string"), ("n_features", "integer"),
    ("L_full_gaussian", "number"), ("M_full_gcmi", "number"),
]
CROSS = [("descriptor_A", "string"), ("descriptor_B", "string")] + [
    (name, typ) for name, typ in PAIRS if name != "descriptor"
] + [("fails_bound", "boolean")]


def individual(X: np.ndarray, y: np.ndarray, estimators: tuple[str, ...], k: int) -> list[dict[str, Any]]:
    records = []
    n, d = X.shape
    for i in range(d):
        constant = np.std(X[:, i]) <= 1e-12
        vals = {key: (0.0 if constant else estimate(X[:, [i]], y, key, k))
                for key in estimators}
        a, b, c = (vals.get(key) for key in LENSES)
        records.append({"feature_index": i, "feature": f"x{i}",
                        "L_i_gaussian": a, "M_i_gcmi": b, "U_i_ksg": c,
                        "is_constant": bool(constant), "n_valid": int(n),
                        "M_minus_L": (b-a) if a is not None and b is not None else None,
                        "U_minus_M": (c-b) if b is not None and c is not None else None})
    return records


def full(X: np.ndarray, y: np.ndarray, estimators: tuple[str, ...], k: int, max_dim: int) -> dict[str, Any]:
    done = X.shape[1] <= max_dim
    values = {}
    if done and "gaussian" in estimators:
        values["gaussian"] = estimate(X, y, "gaussian", k)
    if done and "gcmi" in estimators:
        # Full descriptor analysis in the notebook explicitly sets seed=42.
        cleaned = _active_columns(X)
        values["gcmi"] = (float(_gcmi_module().gcmi_no_pca_from_samples(cleaned, y, seed=42))
                          if cleaned.shape[1] else 0.0)
    return {"full_done": bool(done), "full_L_gaussian": values.get("gaussian"),
            "full_M_gcmi": values.get("gcmi")}


def _ratio(a, b):
    return (a/b) if a is not None and b is not None and abs(b) > 1e-15 else None


def full_vs_individual(name: str, X: np.ndarray, y: np.ndarray, ind: list[dict],
                       estimators: tuple[str, ...], k: int, max_dim: int):
    info = full(X, y, estimators, k, max_dim)
    sums = {"sum_L_individual": sum(r["L_i_gaussian"] for r in ind) if "gaussian" in estimators else None,
            "sum_M_individual": sum(r["M_i_gcmi"] for r in ind) if "gcmi" in estimators else None,
            "sum_U_individual": sum(r["U_i_ksg"] for r in ind) if "ksg" in estimators else None}
    ra = _ratio(info["full_L_gaussian"], sums["sum_L_individual"])
    rb = _ratio(info["full_M_gcmi"], sums["sum_M_individual"])
    return {"descriptor": name, "n_features": int(X.shape[1]), **sums, **info,
            "ratio_full_to_sum_L": ra, "ratio_full_to_sum_M": rb,
            "redundancy_index_L": 1-ra if ra is not None else None,
            "redundancy_index_M": 1-rb if rb is not None else None}


def pairwise(X: np.ndarray, y: np.ndarray, ind: list[dict], name: str,
             estimators: tuple[str, ...], k: int, max_pairs: int,
             local_ksg: bool, *, B: np.ndarray | None = None,
             ind_B: list[dict] | None = None, name_B: str | None = None):
    cross = B is not None
    if cross and (ind_B is None or name_B is None):
        raise ValueError("Missing descriptor B metadata")
    na = X.shape[1]
    nb = B.shape[1] if cross else na
    n_total = na * nb if cross else comb(na, 2)
    if n_total > max_pairs:
        rng = np.random.default_rng(0)
        flat_indices = np.sort(rng.choice(n_total, size=max_pairs, replace=False)).tolist()
        if cross:
            indices = [(idx // nb, idx % nb) for idx in flat_indices]
        else:
            # Generate the requested within-descriptor pairs without storing all pairs.
            wanted = set(flat_indices)
            indices = [pair for idx, pair in enumerate(combinations(range(na), 2)) if idx in wanted]
    else:
        indices = ([(i, j) for i in range(na) for j in range(nb)] if cross
                   else list(combinations(range(na), 2)))
    records = []
    for i, j in indices:
        A_ind, B_ind = ind[i], ind_B[j] if cross else ind[j]
        vectors = np.column_stack((X[:, i], B[:, j] if cross else X[:, j]))
        vals = {}
        diagnostics = {}
        for key in estimators:
            if key == "ksg" and local_ksg:
                vals[key], diagnostics = estimate_ksg_local(vectors, y, k)
            else:
                vals[key] = estimate(vectors, y, key, k)
        row = {"i": i, "j": j,
               "descriptor": name,
               "descriptor_A": name, "descriptor_B": name_B,
               "L_i": A_ind["L_i_gaussian"], "L_j": B_ind["L_i_gaussian"],
               "M_i": A_ind["M_i_gcmi"], "M_j": B_ind["M_i_gcmi"],
               "U_i": A_ind["U_i_ksg"], "U_j": B_ind["U_i_ksg"],
               "L_pair": vals.get("gaussian"), "M_pair": vals.get("gcmi"),
               "U_pair": vals.get("ksg")}
        for short, akey, bkey, pkey in (("L", "L_i", "L_j", "L_pair"),
                                          ("M", "M_i", "M_j", "M_pair"),
                                          ("U", "U_i", "U_j", "U_pair")):
            a, b = row[akey], row[bkey]
            row[f"{short}_i_plus_j"] = a + b if a is not None and b is not None else None
            row[f"A_{short}"] = row[pkey] - row[f"{short}_i_plus_j"] if row[pkey] is not None else None
        row["max_U_individual"] = max(row["U_i"], row["U_j"]) if "ksg" in estimators else None
        bound = (row["U_pair"] < row["max_U_individual"] - _KSG_BOUND_TOL) if "ksg" in estimators else False
        collapse = (diagnostics.get("local_median", 1) <= _KSG_ZERO_TOL and diagnostics.get("local_iqr", 1) <= _KSG_ZERO_TOL) if local_ksg and "ksg" in estimators else False
        cv_warning = (diagnostics.get("local_cv", 0) > 10) if local_ksg and "ksg" in estimators else False
        warn = bool(collapse or cv_warning)
        row.update({"violates_ksg_bound": bool(bound), "fails_bound": bool(bound),
                    "local_collapse_warning": bool(collapse), "cv_warning": bool(cv_warning),
                    "ksg_warning": warn,
                    "ksg_status": ("removed_bound" if bound else "warning" if warn else "clean"),
                    **diagnostics})
        records.append(row)
    return records, n_total


def run_single(dataset: dict, params: dict) -> dict:
    name, target = str(params.get("descriptor_name", "")).strip(), str(params.get("target", "")).strip()
    if not name or not target:
        raise ValueError("Choose a descriptor and numeric target column")
    estimators = selected_estimators(params)
    k = int(params.get("k", 5))
    max_pairs = int(params.get("max_pairs", 5000))
    max_dim = int(params.get("max_full_dimension", 300))
    if k < 2 or max_pairs < 1 or max_dim < 1:
        raise ValueError("k must be ≥2 and analysis limits must be positive")
    (X,), y, stats = _read_dataset(dataset, [name], target)
    if len(y) <= k:
        raise ValueError(f"Need more than k={k} valid samples")
    do_ind = bool(params.get("run_individual", True))
    do_pairs = bool(params.get("run_pairwise", True))
    do_full = bool(params.get("run_full", True))
    if not (do_ind or do_pairs or do_full):
        raise ValueError("Choose at least one analysis type")
    ind = individual(X, y, estimators, k)
    tables = []
    warnings = []
    if do_ind:
        tables.append(table("individual_features", f"{name}: individual features", ind, INDIVIDUAL))
    if do_pairs:
        pairs, total = pairwise(X, y, ind, name, estimators, k, max_pairs,
                                bool(params.get("local_ksg", True)))
        tables.append(table("pairwise_features", f"{name}: feature pairs", pairs, PAIRS))
        if total > max_pairs:
            warnings.append(f"Selected {max_pairs} of {total} feature pairs (deterministic seed 0)")
    if do_full:
        rows = [full_vs_individual(name, X, y, ind, estimators, k, max_dim)]
        tables.append(table("full_vs_individual", f"{name}: full versus summed individual", rows, FULL_VS_INDIVIDUAL))
        if not rows[0]["full_done"]:
            warnings.append(f"Full descriptor MI skipped: dimension exceeds {max_dim}")
    if stats["n_dropped"]:
        warnings.append(f"Excluded {stats['n_dropped']} molecular rows with missing or non-finite data")
    return {"message": f"MI analysis completed for {name} and {target}",
            "warnings": warnings,
            "stats": {"nValid": stats["n_samples"], "nFeatures": int(X.shape[1]), "nTables": len(tables)},
            "addAnalysis": {"schemaVersion": 1, "title": f"MI characterization: {name} → {target}",
                            "metadata": {"estimators": list(estimators), "nValid": stats["n_samples"],
                                         "miUnit": "bits", "methodology": "Notebook-compatible Gaussian/GCMI/KSG estimators in bits; KSG unnormalized"},
                            "parameters": params, "tables": tables}}


def run_combination(dataset: dict, params: dict) -> dict:
    name_a = str(params.get("descriptor_a", "")).strip()
    name_b = str(params.get("descriptor_b", "")).strip()
    target = str(params.get("target", "")).strip()
    if not name_a or not name_b or not target or name_a == name_b:
        raise ValueError("Select two different descriptors and a numeric target column")
    estimators = selected_estimators(params)
    k = int(params.get("k", 5))
    max_pairs = int(params.get("max_cross_pairs", 5000))
    max_dim = int(params.get("max_full_dimension", 300))
    if k < 2 or max_pairs < 1 or max_dim < 1:
        raise ValueError("k must be ≥2 and analysis limits must be positive")
    (A, B), y, stats = _read_dataset(dataset, [name_a, name_b], target)
    if len(y) <= k:
        raise ValueError(f"Need more than k={k} valid samples")
    ia = individual(A, y, estimators, k)
    ib = individual(B, y, estimators, k)
    tables, warnings = [], []
    if bool(params.get("run_full", True)):
        concat = np.concatenate([A, B], axis=1)
        fullrows = []
        for name, X in ((name_a, A), (name_b, B), (f"{name_a}+{name_b}", concat)):
            f = full(X, y, estimators, k, max_dim)
            fullrows.append({"descriptor": name, "n_features": int(X.shape[1]),
                             "L_full_gaussian": f["full_L_gaussian"], "M_full_gcmi": f["full_M_gcmi"]})
            if not f["full_done"]:
                warnings.append(f"Full descriptor MI skipped for {name}: dimension > {max_dim}")
        tables.append(table("representation_combination", "Individual and combined representations", fullrows, COMBINED))
    if bool(params.get("run_cross", True)):
        rows, total = pairwise(A, y, ia, name_a, estimators, k, max_pairs,
                                bool(params.get("local_ksg", True)), B=B, ind_B=ib, name_B=name_b)
        tables.append(table("cross_representation_pairs", f"{name_a} × {name_b} pairs", rows, CROSS))
        if total > max_pairs:
            warnings.append(f"Selected {max_pairs} of {total} cross-representation feature pairs (seed 0)")
    if not tables:
        raise ValueError("Choose at least one analysis type")
    if stats["n_dropped"]:
        warnings.append(f"Excluded {stats['n_dropped']} molecular rows with missing or non-finite data")
    return {"message": f"MI analysis completed for {name_a}, {name_b} and {target}",
            "warnings": warnings, "stats": {"nValid": stats["n_samples"],
                "nFeaturesA": int(A.shape[1]), "nFeaturesB": int(B.shape[1]), "nTables": len(tables)},
            "addAnalysis": {"schemaVersion": 1,
                "title": f"MI comparison: {name_a} + {name_b} → {target}",
                "metadata": {"estimators": list(estimators), "nValid": stats["n_samples"],
                             "miUnit": "bits", "methodology": "Notebook-compatible Gaussian/GCMI/KSG estimators in bits; KSG unnormalized"},
                "parameters": params, "tables": tables}}
