"""Separate natural-link, hardware-in-the-loop and simulated results."""
from statistics import mean
from evaluation.localization_error import rmse


def kbps(bytes_per_message, rate_hz):
    if min(bytes_per_message, rate_hz) <= 0:
        raise ValueError("Size and rate must be positive")
    return 8 * bytes_per_message * rate_hz / 1000


def packet_rates(replayed, eligible, rejected, checked):
    if not (0 <= replayed <= eligible and 0 <= rejected <= checked and checked):
        raise ValueError("Check packet denominators")
    return {"replay_pct": 100 * replayed / eligible if eligible else None,
            "rejection_pct": 100 * rejected / checked}


def common_lock_rmse(off, on):
    """Each dictionary maps a locked scenario to synchronized EN residuals."""
    shared = sorted(off.keys() & on.keys())
    if not shared:
        raise ValueError("No common lock")
    return {"n": len(shared), "off_m": mean(rmse(off[k]) for k in shared),
            "on_m": mean(rmse(on[k]) for k in shared)}
