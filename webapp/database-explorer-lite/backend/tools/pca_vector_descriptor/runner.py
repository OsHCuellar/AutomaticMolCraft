"""Fit target-independent PCA to a molecular descriptor and store ID-aligned scores."""
from __future__ import annotations

import numpy as np


def run_tool(dataset, params):
    name = str(params.get("descriptor_name") or "").strip()
    output = str(params.get("output_name") or "").strip()
    descriptors = dataset.get("descriptors") or {}
    if name not in descriptors:
        raise ValueError(f"Input descriptor {name!r} not found")
    if not output:
        raise ValueError("Provide a new descriptor name")
    if output in descriptors or output in (dataset.get("columns") or {}):
        raise ValueError(f"The name {output!r} is already in use")

    mode = params.get("retention_mode", "components")
    if mode not in ("components", "variance"):
        raise ValueError("Choose fixed components or cumulative explained variance")
    if mode == "components":
        requested = params.get("n_components", 128)
        if isinstance(requested, bool) or not isinstance(requested, (int, np.integer)) or requested < 1:
            raise ValueError("Number of components must be a positive integer")
        requested = int(requested)
    else:
        requested = float(params.get("variance_percent", 90))
        if not np.isfinite(requested) or not 0 < requested <= 100:
            raise ValueError("Cumulative explained variance must be a percentage in (0, 100]")
    standardize = bool(params.get("standardize", False))

    ids = [str(v) for v in dataset.get("ids", [])]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Dataset must contain unique, nonempty molecule IDs")
    values = descriptors[name].get("valuesById") or {}
    present, vectors = [], []
    dim = None
    for mol_id in ids:
        if mol_id not in values:
            continue
        try:
            vec = np.asarray(values[mol_id], dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid descriptor values for molecule {mol_id!r}") from exc
        if vec.ndim != 1 or vec.size == 0 or not np.isfinite(vec).all():
            raise ValueError(f"Descriptor vector for molecule {mol_id!r} must be nonempty, one-dimensional and finite")
        if dim is None:
            dim = vec.size
        if vec.size != dim:
            raise ValueError(f"Descriptor has inconsistent vector lengths at molecule {mol_id!r}; PCA requires a fixed-length descriptor")
        present.append(mol_id)
        vectors.append(vec)
    if len(present) < 2:
        raise ValueError("PCA requires at least two molecules with descriptor values")
    x = np.stack(vectors)
    del vectors
    n, d = x.shape

    # Constant columns contribute zero variance, and cannot be standardized.
    varying = np.any(x != x[:1], axis=0)
    if not varying.any():
        raise ValueError("Descriptor has no variance across the available molecules")
    x = x[:, varying]
    x -= x.mean(axis=0)
    if standardize:
        scale = x.std(axis=0, ddof=1)
        if not np.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("Input features cannot be standardized safely")
        x /= scale
    if not np.isfinite(x).all():
        raise ValueError("PCA preprocessing produced non-finite values")

    # Exact, economy SVD: the denominator includes the full spectrum even
    # when only a small number of scores will be retained.
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    rank = int(np.count_nonzero(s > s[0] * max(x.shape) * np.finfo(s.dtype).eps))
    if rank == 0:
        raise ValueError("The centered descriptor has zero numerical rank")
    weights = (s / s[0]) ** 2
    ratios = weights / weights.sum()
    cumulative = np.minimum(np.cumsum(ratios), 1.0)
    # Components below the numerical rank contribute only roundoff.
    cumulative[rank - 1:] = 1.0

    if mode == "components":
        if requested > rank:
            raise ValueError(f"Requested {requested} PCs, but the centered descriptor has numerical rank {rank}. Choose at most {rank} components.")
        k = requested
    else:
        # Allow a few ULPs at exact threshold boundaries (e.g. 90% may
        # compute as 89.99999999999999% in binary floating point).
        target = max(0.0, requested / 100 - 8 * np.finfo(float).eps)
        k = min(rank, int(np.searchsorted(cumulative[:rank], target, side="left")) + 1)

    # Resolve arbitrary SVD signs using the largest absolute loading.
    # Scores retain original PCA variances (no whitening).
    indices = np.argmax(np.abs(vt[:k]), axis=1)
    signs = np.where(vt[np.arange(k), indices] < 0, -1.0, 1.0)
    scores = (u[:, :k] * s[:k]) * signs
    if np.any(np.abs(scores) > np.finfo(np.float32).max):
        raise ValueError("PCA scores exceed the float32 descriptor range")
    scores = scores.astype(np.float32)
    if not np.isfinite(scores).all():
        raise ValueError("PCA scores are non-finite")
    missing = len(ids) - n
    percentage = float(100 * cumulative[k - 1])
    stats = {
        "inputDescriptor": name, "outputDescriptor": output,
        "nPresent": n, "nMissing": missing, "inputDimension": d,
        "constantFeaturesRemoved": int(d - varying.sum()), "numericalRank": rank,
        "dim": k, "explainedVariancePercent": percentage, "standardized": standardize,
    }
    return {
        "message": f"Created descriptor '{output}' with {k} PCs explaining {percentage:.4g}% of variance in '{name}'.",
        "warnings": [f"{missing} molecule(s) had no input descriptor and received no PCA vector."] if missing else [],
        "addDescriptor": {
            "name": output, "valuesById": dict(zip(present, scores.tolist())),
            "dtype": "float32", "source": {"kind": "tool", "label": f"PCA of {name} ({k} PCs)"},
        },
        "stats": stats,
        "addAnalysis": {
            "schemaVersion": 1, "title": f"PCA explained variance: {output}",
            "metadata": stats,
            "parameters": {
                "descriptor_name": name, "output_name": output, "retention_mode": mode,
                ("n_components" if mode == "components" else "variance_percent"): requested,
                "standardize": standardize,
            },
            "tables": [{
                "id": "explained_variance", "title": "Retained principal components",
                "columns": [
                    {"name": "feature_index", "type": "integer", "label": "Feature index (zero-based)"},
                    {"name": "pc", "type": "integer", "label": "Principal component"},
                    {"name": "explained_variance_percent", "type": "number", "unit": "%"},
                    {"name": "cumulative_explained_variance_percent", "type": "number", "unit": "%"},
                ],
                "rows": [[i, i + 1, float(100 * ratios[i]), float(100 * cumulative[i])] for i in range(k)],
            }],
        },
    }
