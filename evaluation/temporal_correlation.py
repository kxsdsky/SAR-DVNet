"""Time in seconds. Estimate on validation trajectories and freeze for testing."""
import math
import numpy as np


def tau(lag=0.04, rho=0.41):
    if lag <= 0 or not 0 < rho < 1:
        raise ValueError("Require a positive lag and a correlation inside (0, 1)")
    return -lag / math.log(rho)


def inflation(dt, tau_s=tau()):
    if min(dt, tau_s) <= 0:
        raise ValueError("Use positive time intervals")
    return 1 / math.tanh(dt / (2 * tau_s))


def acf(trajectories, lag_frames):
    """Mean normalized vector correlation across equally sampled trajectories."""
    if lag_frames < 1:
        raise ValueError("Lag must be positive")
    values = []
    for residuals in trajectories:
        x = np.asarray(residuals, dtype=float)
        if len(x) <= lag_frames:
            raise ValueError("Lag is too long for one of the trajectories")
        x = x - x.mean(axis=0)
        a, b = x[:-lag_frames], x[lag_frames:]
        norm = np.linalg.norm(a) * np.linalg.norm(b)
        if not norm:
            raise ValueError("Zero residual variation")
        values.append(np.sum(a * b) / norm)
    if not values:
        raise ValueError("No trajectories")
    return float(np.mean(values))
