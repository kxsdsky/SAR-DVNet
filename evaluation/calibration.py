"""Affine calibration and Gaussian ellipse diagnostics in two dimensions."""
import numpy as np


def calibrate(raw, stride, view, config):
    """Use one view and one stride per call. Raw covariance is in original pixel units."""
    params = config["views"][view]
    kappa = params["kappa"][config["strides"].index(stride)]
    return kappa * np.asarray(raw) + np.asarray(params["sigma0_px2"])


def fit(raw, errors, strides, floor=0.25, tolerance=1e-10, max_iter=10000):
    """Fit Eq. (11a) on one validation view by alternating constrained minimization."""
    raw, errors, strides = map(np.asarray, (raw, errors, strides))
    n = len(strides)
    if n < 2 or errors.shape != (n, 2) or raw.shape != (n, 2, 2) or floor < 0:
        raise ValueError("Check the validation arrays and residual floor")
    bias = errors.mean(axis=0)
    centered = errors - bias
    target = centered[:, :, None] * centered[:, None, :]
    levels, index = np.unique(strides, return_inverse=True)
    denom = np.bincount(index, (raw ** 2).sum(axis=(1, 2)))
    if (denom == 0).any():
        raise ValueError("Scale is undefined for an all-zero group")
    sigma = np.eye(2) * floor
    for _ in range(max_iter):
        numer = np.bincount(index, (raw * (target - sigma)).sum(axis=(1, 2)))
        k = np.maximum(numer / denom, 0)
        residual = (target - raw * k[index, None, None]).mean(axis=0)
        values, vectors = np.linalg.eigh(residual)
        updated = (vectors * np.maximum(values, floor)) @ vectors.T
        if np.max(np.abs(updated - sigma)) < tolerance:
            return bias, dict(zip(levels.tolist(), k.tolist())), updated
        sigma = updated
    raise RuntimeError("Calibration did not converge")


def diagnostics(errors, covariance, levels=(.20, .50, .68, .80, .90, .95, .99)):
    """Return empirical coverage, ECE in percentage points, median A95 and mean NLL."""
    e, c = np.asarray(errors), np.asarray(covariance)
    if not len(e) or e.shape != (len(e), 2) or c.shape != (len(e), 2, 2):
        raise ValueError("Require one residual vector and covariance per match")
    if not np.allclose(c, c.transpose(0, 2, 1)) or not np.all(np.linalg.eigvalsh(c) > 0):
        raise ValueError("A covariance must be symmetric positive definite")
    if not np.isfinite(e).all():
        raise ValueError("Residuals must be finite")
    p = np.array(levels)
    if not np.all((p > 0) & (p < 1)):
        raise ValueError("Invalid nominal coverage")
    solved = np.linalg.solve(c, e[..., None])[..., 0]
    d2 = (e * solved).sum(axis=1)
    coverage = (d2[:, None] <= -2 * np.log1p(-p)).mean(axis=0)
    det = np.linalg.det(c)
    areas = np.pi * (-2 * np.log(.05)) * np.sqrt(det)
    nll = np.log(2 * np.pi) + 0.5 * (np.log(det) + d2)
    return {"coverage": coverage, "ece_pp": float(100 * np.abs(coverage - p).mean()),
            "median_area95": float(np.median(areas)), "nll": float(nll.mean())}


def energy_score(errors, covariance, samples=1000, seed=0):
    """Use exactly samples predictions per match and disjoint pairs for the second term."""
    if not isinstance(samples, (int, np.integer)) or samples < 2:
        raise ValueError("Use at least two predictive samples")
    errors, covariance = np.asarray(errors, dtype=float), np.asarray(covariance, dtype=float)
    if (errors.ndim != 2 or errors.shape[1] != 2 or len(errors) == 0 or
            covariance.shape != (len(errors), 2, 2)):
        raise ValueError("Supply paired 2D errors and 2 by 2 covariance matrices")
    if not np.isfinite(errors).all() or not np.isfinite(covariance).all():
        raise ValueError("Inputs must be finite")
    if (not np.allclose(covariance, covariance.swapaxes(-1, -2))
            or not np.all(np.linalg.eigvalsh(covariance) > 0)):
        raise ValueError("Covariances must be symmetric positive definite")
    rng = np.random.default_rng(seed)
    scores = []
    for error, c in zip(errors, covariance, strict=True):
        draws = rng.standard_normal((samples, 2)) @ np.linalg.cholesky(c).T
        pairs = samples // 2
        difference = draws[:pairs] - draws[pairs:2 * pairs]
        scores.append(np.linalg.norm(draws - error, axis=1).mean()
                      - 0.5 * np.linalg.norm(difference, axis=1).mean())
    return float(np.mean(scores))
