import numpy as np
import warnings
from scipy.stats import rankdata, norm

LOG2 = np.log(2.0)


# ---------------------------------------------------------------------
# Rank Gaussianization (core of Gaussian Copula MI)
# ---------------------------------------------------------------------

def copnorm(x):
    """
    Gaussian copula normalization.
    Converts each variable to standard normal using ranks.
    Input shape: (features, samples)
    """
    x = np.asarray(x)
    xr = np.zeros_like(x, dtype=float)

    for i in range(x.shape[0]):
        r = rankdata(x[i], method="average")
        r = r / (len(r) + 1.0)
        xr[i] = norm.ppf(r)

    return xr


# ---------------------------------------------------------------------
# Gaussian entropy and MI (close to original implementation)
# ---------------------------------------------------------------------

def ent_g(x):
    """
    Differential entropy of a Gaussian variable.
    x: shape (features, samples)
    """
    x = np.asarray(x, dtype=float)

    if x.ndim == 1:
        x = x.reshape(1, -1)
    elif x.ndim != 2:
        raise ValueError("x must have shape (features, samples)")

    nvar = x.shape[0]

    # For nvar == 1, np.cov returns a scalar, so force 2D
    cov = np.atleast_2d(np.cov(x))

    # Add tiny ridge for numerical stability
    cov = cov + np.eye(nvar) * 1e-10

    try:
        chol = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        cov = cov + np.eye(nvar) * 1e-6
        chol = np.linalg.cholesky(cov)

    h = np.sum(np.log(np.diag(chol))) + 0.5 * nvar * (1 + np.log(2 * np.pi))
    return h / LOG2

def mi_gg(x, y):
    """
    Mutual information between Gaussian variables.
    x, y shape: (features, samples)
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if x.ndim == 1:
        x = x.reshape(1, -1)
    if y.ndim == 1:
        y = y.reshape(1, -1)

    xy = np.vstack((x, y))

    return ent_g(x) + ent_g(y) - ent_g(xy)


# ---------------------------------------------------------------------
# Gaussian Copula MI
# ---------------------------------------------------------------------

def gcmi(x, y):
    """
    Gaussian Copula MI estimator.
    """
    x = copnorm(x)
    y = copnorm(y)
    return mi_gg(x, y)


def gc_entropy(x):
    """
    Gaussian Copula entropy.
    """
    x = copnorm(x)
    return ent_g(x)


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def _jitter_rows_for_gcmi(A, eps=1e-10, seed=0):
    """
    A : array (N_var, N_trials)

    GCMI expects each variable (row) to have mostly unique values across trials.
    We add tiny noise if a row has exact repeats, to break ties without
    changing the statistics in any meaningful way.
    """
    rng = np.random.default_rng(seed)
    A = np.asarray(A, float)
    n_var, n_trials = A.shape

    for i in range(n_var):
        row = A[i, :]
        if np.unique(row).size < n_trials:
            A[i, :] = row + eps * rng.standard_normal(size=n_trials)
    return A


def _remove_constant_rows(X, tol=1e-12):
    """
    Remove constant features.
    """
    std = np.std(X, axis=1)
    mask = std > tol
    if not np.all(mask):
        warnings.warn("Constant features removed before MI calculation")
    return X[mask]


def gcmi_from_precomputed(
    X_all,
    y_array,
    block_slices,
    block_key,
    jitter_eps=1e-10,
    seed=0,
    var_eps=1e-8,
    return_meta=False,
):
    """
    Compute I(X_block ; y) using:
        block -> copula Gaussianization -> PCA -> Gaussian MI

    Keeps the same signature as before.

    Parameters
    ----------
    X_all : array, shape (N_samples, D_total)
    y_array : array, shape (N_samples,)
    block_slices : dict
    block_key : str
    jitter_eps, seed, var_eps : kept for compatibility
    return_meta : bool

    Returns
    -------
    I_bits : float
    meta   : dict (optional)
    """
    if block_key not in block_slices:
        raise KeyError(
            f"Unknown block key '{block_key}'. Available keys: {list(block_slices.keys())}"
        )

    X_all = np.asarray(X_all, float)
    y = np.asarray(y_array, float).ravel()

    if X_all.shape[0] != y.size:
        raise ValueError("X_all and y_array must have the same number of samples")

    col_slice = block_slices[block_key]
    X_block = X_all[:, col_slice]  # (N, D_block)

    # Build stable copula-Gaussian PCA representation for X block
    Zx, pmeta = stable_gaussian_repr_with_pca(
        X_block,
        jitter_eps=jitter_eps,
        seed=seed,
        var_thresh=0.999,
        max_dims=None,
        whiten=False,
        assume_trials_first=True,
    )

    # y stays 1D continuous target; keep original GCMI logic
    y_gcmi = y.reshape(1, -1)
    y_gcmi = _jitter_rows_for_gcmi(y_gcmi, eps=jitter_eps, seed=seed + 1)

    if Zx.shape[0] == 0:
        I_bits = 0.0
    else:
        I_bits = gcmi_cc(Zx, y_gcmi)

    if return_meta:
        meta = {
            "block_key": block_key,
            "mode": "copula_pca_vs_y",
            "n_input_dims": int(X_block.shape[1]),
            "n_kept_dims": int(pmeta["kept_dims"]),
            "n_kept_nonconst_dims": int(pmeta["kept_nonconst_dims"]),
            "var_explained": float(pmeta["var_explained"]),
            "var_thresh": 0.999,
            "whiten": False,
            "var_eps": float(var_eps),
        }
        return float(I_bits), meta

    return float(I_bits)

def gc_entropy_from_precomputed(
    X_all,
    block_slices,
    block_key,
    jitter_eps=1e-10,
    seed=0,
    var_eps=1e-8,
    return_meta=False,
):
    """
    Gaussian-Copula entropy H(X_block) in bits using:
        block -> copula Gaussianization -> PCA -> Gaussian entropy

    Returns
    -------
    H_bits : float
    meta   : dict (optional)
    """
    if block_key not in block_slices:
        raise KeyError(
            f"Unknown block key '{block_key}'. Available keys: {list(block_slices.keys())}"
        )

    X_all = np.asarray(X_all, float)
    X_block = X_all[:, block_slices[block_key]]  # (N, D_block)

    Z, pmeta = stable_gaussian_repr_with_pca(
        X_block,
        jitter_eps=jitter_eps,
        seed=seed,
        var_thresh=0.999,
        max_dims=None,
        whiten=False,
        assume_trials_first=True,
    )

    if Z.shape[0] == 0:
        H_bits = 0.0
    else:
        H_bits = ent_g(Z)

    if return_meta:
        meta = {
            "block_key": block_key,
            "mode": "copula_pca_entropy",
            "n_input_dims": int(X_block.shape[1]),
            "n_nonconst_dims": int(pmeta["kept_nonconst_dims"]),
            "n_pca_kept": int(pmeta["kept_dims"]),
            "pca_var_explained": float(pmeta["var_explained"]),
            "var_thresh": 0.999,
            "whiten": False,
            "var_eps": float(var_eps),
        }
        return float(H_bits), meta

    return float(H_bits)

# ---------------------------------------------------------------------
# Block utilities
# ---------------------------------------------------------------------

def gcmi_between_blocks(
    X_all,
    block_slices,
    block_key_x,
    block_key_y,
    jitter_eps=1e-10,
    seed=0,
    var_eps=1e-8,
    return_meta=False,
):
    """
    Gaussian-Copula MI between two feature blocks using:
        block -> copula Gaussianization -> PCA -> Gaussian MI

    Keeps the same signature as before.

    Handles:
      1) Y subset X  -> return H(Y) with the SAME copula+PCA entropy path
      2) X subset Y  -> return H(X) with the SAME copula+PCA entropy path
      3) disjoint    -> compute MI on the copula-PCA representations
      4) partial overlap but no subset -> raise error
    """
    if block_key_x not in block_slices:
        raise KeyError(f"Unknown block key '{block_key_x}'")
    if block_key_y not in block_slices:
        raise KeyError(f"Unknown block key '{block_key_y}'")

    cols_x = np.array(_cols_from_slice_or_idx(block_slices[block_key_x]), dtype=int)
    cols_y = np.array(_cols_from_slice_or_idx(block_slices[block_key_y]), dtype=int)

    set_x = set(cols_x.tolist())
    set_y = set(cols_y.tolist())
    overlap = np.intersect1d(cols_x, cols_y)

    # ------------------------------------------------
    # Case 1: Y contained in X
    # ------------------------------------------------
    if set_y.issubset(set_x):
        H_bits = gc_entropy_from_precomputed(
            X_all,
            block_slices,
            block_key_y,
            jitter_eps=jitter_eps,
            seed=seed,
            var_eps=var_eps,
            return_meta=False,
        )

        if return_meta:
            return float(H_bits), {
                "mode": "subset_y_in_x",
                "returned_entropy": block_key_y,
                "overlap_dims": int(len(overlap)),
                "entropy_path": "copula_pca_entropy",
            }

        return float(H_bits)

    # ------------------------------------------------
    # Case 2: X contained in Y
    # ------------------------------------------------
    if set_x.issubset(set_y):
        H_bits = gc_entropy_from_precomputed(
            X_all,
            block_slices,
            block_key_x,
            jitter_eps=jitter_eps,
            seed=seed,
            var_eps=var_eps,
            return_meta=False,
        )

        if return_meta:
            return float(H_bits), {
                "mode": "subset_x_in_y",
                "returned_entropy": block_key_x,
                "overlap_dims": int(len(overlap)),
                "entropy_path": "copula_pca_entropy",
            }

        return float(H_bits)

    # ------------------------------------------------
    # Case 3: partial overlap but neither contains the other
    # ------------------------------------------------
    if overlap.size > 0:
        raise ValueError(
            f"Blocks '{block_key_x}' and '{block_key_y}' share "
            f"{overlap.size} variables but neither contains the other."
        )

    # ------------------------------------------------
    # Case 4: disjoint blocks
    # ------------------------------------------------
    X_all = np.asarray(X_all, float)
    Xx = X_all[:, cols_x]  # (N, Dx)
    Xy = X_all[:, cols_y]  # (N, Dy)

    Zx, mx = stable_gaussian_repr_with_pca(
        Xx,
        jitter_eps=jitter_eps,
        seed=seed,
        var_thresh=0.999,
        max_dims=None,
        whiten=False,
        assume_trials_first=True,
    )
    Zy, my = stable_gaussian_repr_with_pca(
        Xy,
        jitter_eps=jitter_eps,
        seed=seed + 1,
        var_thresh=0.999,
        max_dims=None,
        whiten=False,
        assume_trials_first=True,
    )

    if Zx.shape[0] == 0 or Zy.shape[0] == 0:
        I_bits = 0.0
    else:
        # Zx, Zy are already Gaussian and demeaned inside the PCA prep
        I_bits = mi_gg(Zx, Zy)

    if return_meta:
        meta = {
            "mode": "disjoint_copula_pca_gcmi",
            "block_key_x": block_key_x,
            "block_key_y": block_key_y,
            "n_input_dims_x": int(Xx.shape[1]),
            "n_input_dims_y": int(Xy.shape[1]),
            "n_kept_dims_x": int(mx["kept_dims"]),
            "n_kept_dims_y": int(my["kept_dims"]),
            "n_kept_nonconst_dims_x": int(mx["kept_nonconst_dims"]),
            "n_kept_nonconst_dims_y": int(my["kept_nonconst_dims"]),
            "var_explained_x": float(mx["var_explained"]),
            "var_explained_y": float(my["var_explained"]),
            "var_thresh": 0.999,
            "whiten": False,
            "overlap_dims": 0,
        }
        return float(I_bits), meta

    return float(I_bits)

def gc_entropy_block(features, block):
    """
    Entropy of a block of features.
    """
    X = features[:, block]
    return gc_entropy_from_precomputed(X)


def gcmi_from_precomputed_blocks_union(
    X_all,
    y_array,
    block_slices,
    block_keys,
    jitter_eps=1e-10,
    seed=0,
):
    """
    Compute I([union of requested blocks] ; y) using:
        union block -> copula Gaussianization -> PCA -> Gaussian MI

    Keeps the same signature as before.
    """
    X_all = np.asarray(X_all, float)
    y = np.asarray(y_array, float).ravel()

    if isinstance(block_keys, (str, bytes)):
        block_keys = [block_keys]
    else:
        block_keys = list(block_keys)

    if len(block_keys) == 0:
        raise ValueError("block_keys must contain at least one block name")

    col_indices_list = []
    for key in block_keys:
        if key not in block_slices:
            raise KeyError(
                f"Unknown block key '{key}'. Available keys: {list(block_slices.keys())}"
            )
        sl = block_slices[key]
        if isinstance(sl, slice):
            idx = np.arange(sl.start, sl.stop)
        else:
            idx = np.asarray(sl, int)
        col_indices_list.append(idx)

    # deduplicate columns in the union
    col_indices = np.unique(np.concatenate(col_indices_list, axis=0))

    X_union = X_all[:, col_indices]  # (N, D_union)

    Zu, meta = stable_gaussian_repr_with_pca(
        X_union,
        jitter_eps=jitter_eps,
        seed=seed,
        var_thresh=0.999,
        max_dims=None,
        whiten=False,
        assume_trials_first=True,
    )

    y_gcmi = y.reshape(1, -1)
    y_gcmi = _jitter_rows_for_gcmi(y_gcmi, eps=jitter_eps, seed=seed + 1)

    if Zu.shape[0] == 0:
        I_bits = 0.0
    else:
        I_bits = gcmi_cc(Zu, y_gcmi)

    return float(I_bits)

# ---------------------------------------------------------------------
# Per-feature MI
# ---------------------------------------------------------------------

def gcmi_per_feature(X, Y):
    """
    Compute MI between each feature in X and Y.

    Returns array length n_features_X
    """
    X = np.asarray(X)
    Y = np.asarray(Y)

    n = X.shape[1]
    out = np.zeros(n)

    for i in range(n):
        xi = X[:, i:i+1]
        out[i] = gcmi_from_precomputed(xi, Y)

    return out


# ---------------------------------------------------------------------
# PCA helper (sometimes used before MI)
# ---------------------------------------------------------------------

def pca_reduce(X, n_components):
    """
    Simple PCA dimensionality reduction.
    """
    X = X - X.mean(axis=0)

    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    return U[:, :n_components] * S[:n_components]


# ---------------------------------------------------------------------
# Conditional MI (Gaussian)
# ---------------------------------------------------------------------

def cmi_ggg(x, y, z):
    """
    Conditional MI I(x;y|z) for Gaussian variables.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    z = np.asarray(z)

    xz = np.vstack((x, z))
    yz = np.vstack((y, z))
    xyz = np.vstack((x, y, z))

    return ent_g(xz) + ent_g(yz) - ent_g(z) - ent_g(xyz)


# ---------------------------------------------------------------------
# Convenience wrappers used by your workflow
# ---------------------------------------------------------------------

def gcmi_blocks(features, block_a, block_b):
    return gcmi_between_blocks(features, block_a, block_b)


def gc_entropy_blocks(features, block):
    return gc_entropy_block(features, block)

def gc_entropy_from_precomputed_pca(X, n_components=None, variance_threshold=None):
    """
    Compute Gaussian-copula entropy after PCA reduction.

    Parameters
    ----------
    X : array-like, shape (samples, features)
        Precomputed descriptor matrix.
    n_components : int or None
        Number of PCA components to keep.
    variance_threshold : float or None
        If given, keep the minimum number of components whose cumulative
        explained variance reaches this threshold (between 0 and 1).

    Returns
    -------
    float
        Gaussian-copula entropy in bits.
    """
    X = np.asarray(X, dtype=float)

    if X.ndim != 2:
        raise ValueError("X must be a 2D array of shape (samples, features)")

    # Match the convention of the other helpers:
    # internal shape is (features, samples)
    Xt = X.T
    Xt = _remove_constant_rows(Xt)

    if Xt.size == 0:
        return 0.0

    # Back to (samples, features) for PCA
    Xp = Xt.T

    # Center data
    Xp = Xp - np.mean(Xp, axis=0, keepdims=True)

    # SVD-based PCA
    U, S, Vt = np.linalg.svd(Xp, full_matrices=False)

    if variance_threshold is not None:
        if not (0.0 < variance_threshold <= 1.0):
            raise ValueError("variance_threshold must be in the interval (0, 1]")
        var = S**2
        total_var = np.sum(var)
        if total_var <= 0:
            return 0.0
        cumvar = np.cumsum(var) / total_var
        k = np.searchsorted(cumvar, variance_threshold) + 1
    elif n_components is not None:
        k = int(n_components)
    else:
        k = Xp.shape[1]

    k = max(1, min(k, Xp.shape[1], Xp.shape[0]))

    # PCA scores: (samples, k)
    Xpca = U[:, :k] * S[:k]

    # Entropy helper expects (samples, features)
    return gc_entropy_from_precomputed(Xpca)


def gcmi_between_blocks_pca(features, block_a, block_b, n_components=None, variance_threshold=None):
    """
    Compute Gaussian-copula MI between two descriptor blocks after applying
    PCA independently to each block.

    Parameters
    ----------
    features : array-like, shape (samples, features)
        Full descriptor matrix.
    block_a : sequence of int
        Column indices for the first block.
    block_b : sequence of int
        Column indices for the second block.
    n_components : int or tuple/list of two ints or None
        Number of PCA components to keep. If an int, the same value is used
        for both blocks. If a 2-sequence, interpreted as (na, nb).
    variance_threshold : float or tuple/list of two floats or None
        Cumulative explained-variance threshold for PCA. If provided, it
        overrides n_components. If a scalar, the same threshold is used for
        both blocks. If a 2-sequence, interpreted as (va, vb).

    Returns
    -------
    float
        Gaussian-copula MI in bits.
    """
    features = np.asarray(features, dtype=float)

    if features.ndim != 2:
        raise ValueError("features must be a 2D array of shape (samples, features)")

    Xa = np.asarray(features[:, block_a], dtype=float)
    Xb = np.asarray(features[:, block_b], dtype=float)

    def _parse_pair(param, name):
        if param is None:
            return None, None
        if np.isscalar(param):
            return param, param
        if len(param) != 2:
            raise ValueError(f"{name} must be None, a scalar, or a length-2 sequence")
        return param[0], param[1]

    na, nb = _parse_pair(n_components, "n_components")
    va, vb = _parse_pair(variance_threshold, "variance_threshold")

    def _pca_reduce_block(X, n_comp=None, var_thr=None):
        """
        Reduce one block with PCA.
        Input/output shape: (samples, features)
        """
        Xt = X.T
        Xt = _remove_constant_rows(Xt)

        if Xt.size == 0:
            return np.zeros((X.shape[0], 0), dtype=float)

        Xc = Xt.T
        Xc = Xc - np.mean(Xc, axis=0, keepdims=True)

        # Degenerate case: one surviving feature
        if Xc.shape[1] == 1:
            return Xc

        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)

        max_k = min(Xc.shape[0], Xc.shape[1])

        if var_thr is not None:
            if not (0.0 < var_thr <= 1.0):
                raise ValueError("variance_threshold must be in the interval (0, 1]")
            var = S**2
            total_var = np.sum(var)
            if total_var <= 0:
                return np.zeros((X.shape[0], 0), dtype=float)
            cumvar = np.cumsum(var) / total_var
            k = np.searchsorted(cumvar, var_thr) + 1
        elif n_comp is not None:
            k = int(n_comp)
        else:
            k = max_k

        k = max(1, min(k, max_k))

        # PCA scores, shape (samples, k)
        return U[:, :k] * S[:k]

    Xa_pca = _pca_reduce_block(Xa, n_comp=na, var_thr=va)
    Xb_pca = _pca_reduce_block(Xb, n_comp=nb, var_thr=vb)

    if Xa_pca.shape[1] == 0 or Xb_pca.shape[1] == 0:
        return 0.0

    return gcmi_from_precomputed(Xa_pca, Xb_pca)


def external_descriptor_to_pca(X, n_components=None, variance_threshold=None):
    """
    Reduce an external/precomputed descriptor matrix with PCA.

    Parameters
    ----------
    X : array-like, shape (samples, features)
        Descriptor matrix.
    n_components : int or None
        Number of PCA components to keep.
    variance_threshold : float or None
        If given, keep the minimum number of components whose cumulative
        explained variance reaches this threshold (between 0 and 1).
        If provided, it overrides n_components.

    Returns
    -------
    X_pca : ndarray, shape (samples, k)
        PCA-reduced descriptor matrix.
    meta : dict
        Metadata about the PCA reduction.
    """
    X = np.asarray(X, dtype=float)

    if X.ndim != 2:
        raise ValueError("X must be a 2D array of shape (samples, features)")

    n_samples, n_features_original = X.shape

    # Match the same preprocessing convention as the entropy/MI helpers:
    Xt = X.T
    std = np.std(Xt, axis=1)
    mask = std > 1e-12

    if not np.all(mask):
        warnings.warn("Constant features removed before MI calculation")

    Xt = Xt[mask]
    kept_feature_indices = np.where(mask)[0]
    removed_feature_indices = np.where(~mask)[0]

    if Xt.size == 0:
        meta = {
            "method": "pca",
            "n_samples": n_samples,
            "n_features_original": n_features_original,
            "n_features_after_filter": 0,
            "n_components": 0,
            "variance_threshold": variance_threshold,
            "explained_variance_ratio": np.array([]),
            "cumulative_explained_variance": np.array([]),
            "kept_feature_indices": kept_feature_indices,
            "removed_feature_indices": removed_feature_indices,
        }
        return np.zeros((n_samples, 0), dtype=float), meta

    # Back to (samples, features)
    Xc = Xt.T

    # Center before PCA
    mean_vec = np.mean(Xc, axis=0, keepdims=True)
    Xc = Xc - mean_vec

    # Degenerate case: only one surviving feature
    if Xc.shape[1] == 1:
        var = np.var(Xc[:, 0], ddof=1) if Xc.shape[0] > 1 else 0.0
        meta = {
            "method": "pca",
            "n_samples": n_samples,
            "n_features_original": n_features_original,
            "n_features_after_filter": 1,
            "n_components": 1,
            "variance_threshold": variance_threshold,
            "explained_variance_ratio": np.array([1.0]) if var > 0 else np.array([0.0]),
            "cumulative_explained_variance": np.array([1.0]) if var > 0 else np.array([0.0]),
            "kept_feature_indices": kept_feature_indices,
            "removed_feature_indices": removed_feature_indices,
            "mean": mean_vec.ravel(),
        }
        return Xc, meta

    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)

    # explained variance of each PC
    if Xc.shape[0] > 1:
        explained_variance = (S**2) / (Xc.shape[0] - 1)
    else:
        explained_variance = np.zeros_like(S)

    total_var = np.sum(explained_variance)
    if total_var > 0:
        explained_variance_ratio = explained_variance / total_var
    else:
        explained_variance_ratio = np.zeros_like(explained_variance)

    cumulative_explained_variance = np.cumsum(explained_variance_ratio)
    max_k = min(Xc.shape[0], Xc.shape[1])

    if variance_threshold is not None:
        if not (0.0 < variance_threshold <= 1.0):
            raise ValueError("variance_threshold must be in the interval (0, 1]")
        if total_var <= 0:
            k = 0
        else:
            k = np.searchsorted(cumulative_explained_variance, variance_threshold) + 1
    elif n_components is not None:
        k = int(n_components)
    else:
        k = max_k

    k = max(0, min(k, max_k))

    if k == 0:
        X_pca = np.zeros((n_samples, 0), dtype=float)
    else:
        X_pca = U[:, :k] * S[:k]

    meta = {
        "method": "pca",
        "n_samples": n_samples,
        "n_features_original": n_features_original,
        "n_features_after_filter": Xc.shape[1],
        "n_components": k,
        "variance_threshold": variance_threshold,
        "explained_variance_ratio": explained_variance_ratio[:k],
        "cumulative_explained_variance": cumulative_explained_variance[:k],
        "components": Vt[:k],
        "singular_values": S[:k],
        "mean": mean_vec.ravel(),
        "kept_feature_indices": kept_feature_indices,
        "removed_feature_indices": removed_feature_indices,
    }

    return X_pca, meta

def id_pca_on_copula(X, n_components=None, variance_threshold=None):
    """
    Apply Gaussian-copula normalization first, then perform PCA on the
    copula-transformed descriptor matrix.

    Parameters
    ----------
    X : array-like, shape (samples, features)
        Descriptor matrix.
    n_components : int or None
        Number of PCA components to keep.
    variance_threshold : float or None
        If given, keep the minimum number of components whose cumulative
        explained variance reaches this threshold (between 0 and 1).
        If provided, it overrides n_components.

    Returns
    -------
    X_pca : ndarray, shape (samples, k)
        PCA scores computed on the copula-normalized descriptors.
    """
    X = np.asarray(X, dtype=float)

    if X.ndim != 2:
        raise ValueError("X must be a 2D array of shape (samples, features)")

    # Internal convention used by the MI/entropy helpers:
    # operate first on (features, samples)
    Xt = X.T
    Xt = _remove_constant_rows(Xt)

    if Xt.size == 0:
        return np.zeros((X.shape[0], 0), dtype=float)

    # Copula-normalize feature-wise
    Xt_cop = copnorm(Xt)

    # Back to (samples, features) for PCA
    Xc = Xt_cop.T

    # Center before PCA
    Xc = Xc - np.mean(Xc, axis=0, keepdims=True)

    # Degenerate case: only one surviving feature
    if Xc.shape[1] == 1:
        return Xc

    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)

    max_k = min(Xc.shape[0], Xc.shape[1])

    if variance_threshold is not None:
        if not (0.0 < variance_threshold <= 1.0):
            raise ValueError("variance_threshold must be in the interval (0, 1]")
        var = S**2
        total_var = np.sum(var)
        if total_var <= 0:
            return np.zeros((X.shape[0], 0), dtype=float)
        cumvar = np.cumsum(var) / total_var
        k = np.searchsorted(cumvar, variance_threshold) + 1
    elif n_components is not None:
        k = int(n_components)
    else:
        k = max_k

    k = max(1, min(k, max_k))

    # PCA scores: shape (samples, k)
    X_pca = U[:, :k] * S[:k]
    return X_pca



def _cols_from_slice_or_idx(sl):
    """
    Convert a slice or index-like object into an explicit 1D integer array.
    """
    if isinstance(sl, slice):
        start = 0 if sl.start is None else sl.start
        stop = sl.stop
        step = 1 if sl.step is None else sl.step
        if stop is None:
            raise ValueError("Open-ended slices are not supported here")
        return np.arange(start, stop, step, dtype=int)
    return np.asarray(sl, dtype=int).ravel()


def _jitter_rows_for_gcmi(X, eps=1e-10, seed=0):
    """
    Add tiny noise row-wise to break exact ties before copula normalization.

    Parameters
    ----------
    X : array-like, shape (n_features, n_samples)
    eps : float
    seed : int

    Returns
    -------
    Xj : ndarray, shape (n_features, n_samples)
    """
    X = np.asarray(X, dtype=float)
    if X.size == 0 or eps <= 0:
        return X.copy()

    rng = np.random.default_rng(seed)
    scale = np.std(X, axis=1, keepdims=True)
    scale[~np.isfinite(scale)] = 0.0
    scale = np.where(scale > 0, scale, 1.0)

    noise = rng.standard_normal(size=X.shape) * (eps * scale)
    return X + noise


def stable_gaussian_repr_with_pca(
    X,
    jitter_eps=1e-10,
    seed=0,
    var_thresh=0.999,
    max_dims=None,
    whiten=False,
    assume_trials_first=True,
):
    """
    Build a stable Gaussian representation with PCA.

    Pipeline
    --------
    samples x features
      -> remove constant / near-constant features
      -> tiny jitter to break ties
      -> copula Gaussianization feature-wise
      -> center
      -> PCA
      -> keep enough PCs to explain `var_thresh` variance
      -> return as (k, n_samples), ready for ent_g / mi_gg / gcmi_cc

    Parameters
    ----------
    X : array-like
        If assume_trials_first=True, shape is (n_samples, n_features).
        Otherwise shape is (n_features, n_samples).
    jitter_eps : float
    seed : int
    var_thresh : float in (0, 1]
    max_dims : int or None
    whiten : bool
        If True, divide PCA scores by singular values. Usually keep False here.
    assume_trials_first : bool

    Returns
    -------
    Z : ndarray, shape (k, n_samples)
        Copula-Gaussian PCA representation.
    meta : dict
    """
    X = np.asarray(X, dtype=float)

    if X.ndim != 2:
        raise ValueError("X must be a 2D array")

    # Internal working layout: (features, samples)
    Xt = X.T if assume_trials_first else X.copy()

    n_input_dims = Xt.shape[0]
    n_samples = Xt.shape[1]

    # Remove constant / near-constant rows
    std = np.std(Xt, axis=1)
    keep_mask = np.isfinite(std) & (std > 1e-12)
    Xt = Xt[keep_mask]

    kept_nonconst_dims = Xt.shape[0]

    if Xt.size == 0:
        meta = {
            "kept_dims": 0,
            "kept_nonconst_dims": 0,
            "var_explained": 0.0,
            "n_input_dims": int(n_input_dims),
            "n_samples": int(n_samples),
        }
        return np.zeros((0, n_samples), dtype=float), meta

    # Break exact ties before copula normalization
    Xt = _jitter_rows_for_gcmi(Xt, eps=jitter_eps, seed=seed)

    # Copula Gaussianization
    Xg = copnorm(Xt)  # still (features, samples)

    # Center each feature
    Xg = Xg - np.mean(Xg, axis=1, keepdims=True)

    # PCA on samples x features
    Xsf = Xg.T  # (samples, features)
    U, S, Vt = np.linalg.svd(Xsf, full_matrices=False)

    max_k = min(Xsf.shape[0], Xsf.shape[1])

    if max_k == 0:
        meta = {
            "kept_dims": 0,
            "kept_nonconst_dims": int(kept_nonconst_dims),
            "var_explained": 0.0,
            "n_input_dims": int(n_input_dims),
            "n_samples": int(n_samples),
        }
        return np.zeros((0, n_samples), dtype=float), meta

    var = S**2
    total_var = np.sum(var)

    if total_var > 0:
        cumfrac = np.cumsum(var) / total_var
        if var_thresh is None:
            k = max_k
        else:
            if not (0.0 < var_thresh <= 1.0):
                raise ValueError("var_thresh must be in (0, 1]")
            k = np.searchsorted(cumfrac, var_thresh) + 1
    else:
        k = 1

    if max_dims is not None:
        k = min(k, int(max_dims))

    k = max(1, min(k, max_k))

    # PCA scores: (samples, k)
    scores = U[:, :k] * S[:k]

    if whiten:
        denom = np.where(S[:k] > 1e-15, S[:k], 1.0)
        scores = scores / denom

    # Return in gcmi/entropy convention: (k, samples)
    Z = scores.T

    kept_var = float(np.sum(var[:k]) / total_var) if total_var > 0 else 0.0

    meta = {
        "kept_dims": int(k),
        "kept_nonconst_dims": int(kept_nonconst_dims),
        "var_explained": kept_var,
        "n_input_dims": int(n_input_dims),
        "n_samples": int(n_samples),
        "whiten": bool(whiten),
        "var_thresh": var_thresh,
    }

    return Z, meta



def gcmi_cc(x, y):
    """
    Gaussian Copula Mutual Information between continuous variables.
    
    Parameters
    ----------
    x : array (features_x, samples)
    y : array (features_y, samples)
    
    Returns
    -------
    I_bits : float
        Mutual information in bits.
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if x.ndim == 1:
        x = x.reshape(1, -1)
    if y.ndim == 1:
        y = y.reshape(1, -1)

    xy = np.vstack((x, y))

    return ent_g(x) + ent_g(y) - ent_g(xy)



# ---------------------------------------------------------------------
# Convenience wrappers for coherent descriptor-vs-property GCMI usage
# ---------------------------------------------------------------------

def gcmi_no_pca_from_samples(
    X_samples_by_features,
    y_array,
    jitter_eps=1e-10,
    seed=0,
    remove_constant_features=True,
):
    """
    Descriptor/property GCMI without PCA.

    Pipeline
    --------
    X (samples, features)
      -> transpose to (features, samples)
      -> optional constant-row removal
      -> tiny jitter
      -> copnorm on X and y
      -> Gaussian MI
    """
    X = np.asarray(X_samples_by_features, float)
    y = np.asarray(y_array, float).ravel()

    if X.ndim != 2:
        raise ValueError("X_samples_by_features must be 2D")
    if X.shape[0] != y.size:
        raise ValueError("X_samples_by_features and y_array must have the same number of samples")

    X_gcmi = X.T
    if remove_constant_features:
        X_gcmi = _remove_constant_rows(X_gcmi)

    y_gcmi = y.reshape(1, -1)
    X_gcmi = _jitter_rows_for_gcmi(X_gcmi, eps=jitter_eps, seed=seed)
    y_gcmi = _jitter_rows_for_gcmi(y_gcmi, eps=jitter_eps, seed=seed + 1)

    if X_gcmi.size == 0:
        return 0.0

    return float(gcmi(X_gcmi, y_gcmi))


def gcmi_with_pca_from_samples(
    X_samples_by_features,
    y_array,
    jitter_eps=1e-10,
    seed=0,
    var_thresh=0.999,
    max_dims=None,
    whiten=False,
    return_meta=False,
):
    """
    Descriptor/property GCMI with copnorm -> PCA on X only.

    Pipeline
    --------
    X (samples, features)
      -> remove constant features
      -> tiny jitter
      -> copnorm feature-wise
      -> PCA
      -> Gaussian MI with copnorm(y)

    Notes
    -----
    The PCA representation returned by stable_gaussian_repr_with_pca is already
    in (features, samples) layout and already copula-normalized on the X side.
    Therefore we must *not* call gcmi(Zx, y), because that would copnorm X again.
    We copnorm y and then call mi_gg.
    """
    X = np.asarray(X_samples_by_features, float)
    y = np.asarray(y_array, float).ravel()

    if X.ndim != 2:
        raise ValueError("X_samples_by_features must be 2D")
    if X.shape[0] != y.size:
        raise ValueError("X_samples_by_features and y_array must have the same number of samples")

    Zx, pmeta = stable_gaussian_repr_with_pca(
        X,
        jitter_eps=jitter_eps,
        seed=seed,
        var_thresh=var_thresh,
        max_dims=max_dims,
        whiten=whiten,
        assume_trials_first=True,
    )

    y_gcmi = y.reshape(1, -1)
    y_gcmi = _jitter_rows_for_gcmi(y_gcmi, eps=jitter_eps, seed=seed + 1)
    y_gcmi = copnorm(y_gcmi)

    if Zx.size == 0:
        I_bits = 0.0
    else:
        I_bits = float(mi_gg(Zx, y_gcmi))

    if return_meta:
        meta = {
            "mode": "copnorm_pca_vs_target",
            "n_samples": int(X.shape[0]),
            "n_input_dims": int(X.shape[1]),
            "n_kept_dims": int(pmeta.get("kept_dims", 0)),
            "n_kept_nonconst_dims": int(pmeta.get("kept_nonconst_dims", 0)),
            "var_explained": float(pmeta.get("var_explained", 0.0)),
            "var_thresh": var_thresh,
            "whiten": bool(whiten),
        }
        return I_bits, meta

    return I_bits


def should_use_pca_for_descriptor(
    X_samples_by_features,
    feature_to_sample_ratio_threshold=1.0,
    feature_count_threshold=None,
):
    """
    Decide whether to use the PCA GCMI path for a descriptor.

    Default behavior is the one we discussed:
    use PCA when n_features > n_samples.
    """
    X = np.asarray(X_samples_by_features)
    if X.ndim != 2:
        raise ValueError("X_samples_by_features must be 2D")

    n_samples, n_features = X.shape

    if feature_count_threshold is not None and n_features >= int(feature_count_threshold):
        return True

    return (n_features / max(n_samples, 1)) > float(feature_to_sample_ratio_threshold)


def gcmi_auto_from_samples(
    X_samples_by_features,
    y_array,
    jitter_eps=1e-10,
    seed=0,
    feature_to_sample_ratio_threshold=1.0,
    feature_count_threshold=None,
    var_thresh=0.999,
    max_dims=None,
    whiten=False,
    return_meta=False,
):
    """
    Automatic descriptor/property GCMI.

    Uses copnorm->PCA->Gaussian-MI when the descriptor is huge relative to the
    number of samples, otherwise uses the direct no-PCA GCMI path.
    """
    use_pca = should_use_pca_for_descriptor(
        X_samples_by_features,
        feature_to_sample_ratio_threshold=feature_to_sample_ratio_threshold,
        feature_count_threshold=feature_count_threshold,
    )

    if use_pca:
        out = gcmi_with_pca_from_samples(
            X_samples_by_features,
            y_array,
            jitter_eps=jitter_eps,
            seed=seed,
            var_thresh=var_thresh,
            max_dims=max_dims,
            whiten=whiten,
            return_meta=True,
        )
        I_bits, meta = out
        meta["used_pca"] = True
    else:
        I_bits = gcmi_no_pca_from_samples(
            X_samples_by_features,
            y_array,
            jitter_eps=jitter_eps,
            seed=seed,
            remove_constant_features=True,
        )
        meta = {
            "mode": "copnorm_no_pca_vs_target",
            "used_pca": False,
            "n_samples": int(np.asarray(X_samples_by_features).shape[0]),
            "n_input_dims": int(np.asarray(X_samples_by_features).shape[1]),
        }

    if return_meta:
        return float(I_bits), meta
    return float(I_bits)
