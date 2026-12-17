"""Offline single-track state and covariance calculations, Eqs. (18)–(20)."""
import numpy as np
from evaluation.temporal_correlation import inflation

H = np.eye(2, 4)


def predict(x, p, dt, sea_state):
    if dt < 0:
        raise ValueError("State propagation requires a nonnegative interval")
    qv = {2: 0.08, 3: 0.18, 4: 0.18}[sea_state]
    f = np.kron([[1, dt], [0, np.exp(-0.02 * dt)]], np.eye(2))
    q = qv * np.kron([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]], np.eye(2))
    return f @ x, f @ p @ f.T + q


def update(x, p, z, covariance, age_s, sea_state, same_track_dt=None):
    """Use an exposure-time prior. Return the gated posterior at the same time."""
    r = np.asarray(covariance) * (1. if same_track_dt is None else inflation(same_track_dt))
    if not np.all(np.linalg.eigvalsh(r) > 0):
        raise ValueError("A measurement needs positive definite horizontal covariance")
    y = np.asarray(z) - H @ x
    s = H @ p @ H.T + r
    nis = float(y @ np.linalg.solve(s, y))
    k = np.linalg.solve(s, H @ p).T
    a = np.eye(4) - k @ H
    post = a @ p @ a.T + k @ r @ k.T
    candidate = x + k @ y
    _, pc = predict(candidate, post, max(age_s, 0), sea_state)
    variance = max(np.linalg.eigvalsh(r)[-1], np.linalg.eigvalsh(H @ pc @ H.T)[-1])
    radius = float(np.sqrt(-2 * np.log(0.05) * variance))
    accept = bool(0 <= age_s <= 1.5 and nis <= 9.210 and radius <= 5.)
    stats = {"accepted": accept, "age_s": age_s, "nis": nis, "r95_m": radius}
    return (candidate, post, stats) if accept else (x, p, stats)


def replay(x0, p0, start_s, now_s, reports, sea_state):
    """Recompute a buffered window from a saved prior after a delayed arrival.

    Use (exposure_s, arrival_s, decision_s, EN, covariance_EN) for each
    preassociated report. The control decision can follow packet arrival.
    A four-tuple (exposure_s, arrival_s, EN, covariance_EN) assumes immediate
    processing at arrival. Use a common clock for all times in seconds.

    The prior is defined at start_s. Each report keeps its own decision time
    during replay. The final prediction advances to now_s, the window end.
    """
    if not 0 <= now_s - start_s <= 2:
        raise ValueError("Invalid replay window")
    x, p, last = np.asarray(x0), np.asarray(p0), start_s
    previous = None
    history = []
    for record in sorted(reports, key=lambda row: row[0]):
        if len(record) == 4:
            t, arrived, z, r = record
            decision = arrived
        else:
            t, arrived, decision, z, r = record
        if not start_s <= t <= arrived <= decision <= now_s:
            raise ValueError("Expected exposure, arrival and decision in order within the window")
        x, p = predict(x, p, t - last, sea_state)
        dt = None if previous is None else t - previous
        # Eq. (19) uses the age at control time for both the age and spatial gates.
        x, p, stats = update(x, p, z, r, decision - t, sea_state, dt)
        stats.update(exposure_s=t, arrival_s=arrived, decision_s=decision)
        history.append(stats)
        if stats["accepted"]:
            previous = t
        last = t
    return (*predict(x, p, now_s - last, sea_state), history)


def stand_off(predicted_state, frozen_axis, sea_state=2):
    axis = np.asarray(frozen_axis)
    if not np.isclose(np.linalg.norm(axis), 1):
        raise ValueError("Supply the unit approach axis frozen at transition")
    lead, _ = predict(predicted_state, np.zeros((4, 4)), 2., sea_state)
    return lead[:2] - 3 * axis
