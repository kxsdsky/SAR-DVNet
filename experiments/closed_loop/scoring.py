"""Deadline scores for simulation and manikin trials, Section 6.1."""
import numpy as np


def score(*, aerial, acquisition_s, entry_s, confirmation_start_s, confirmation_end_s,
          held_s, termination_s, deadline=600.):
    """Timestamps are elapsed seconds. Supply reviewed continuous intervals.

    entry_s marks the 3 m circle. A missing event has value None. held_s is
    the uninterrupted hold immediately after vessel-camera confirmation.
    termination_s is actual termination, including an early safety stop.
    """
    if not 0 <= termination_s <= deadline or held_s < 0:
        raise ValueError("Check termination and hold durations")
    times = (acquisition_s, entry_s, confirmation_start_s, confirmation_end_s)
    if any(t is not None and not 0 <= t <= termination_s for t in times):
        raise ValueError("An event lies outside the mission")
    if confirmation_end_s is not None and confirmation_end_s + held_s > termination_s + 1e-8:
        raise ValueError("Hold extends past termination")
    success = (None not in times
               and acquisition_s <= entry_s <= confirmation_start_s
               and confirmation_end_s - confirmation_start_s >= 3 - 1e-8
               and held_s >= 8)
    acquisition = deadline if acquisition_s is None else acquisition_s
    return {"success": success, "ttff_s": acquisition if aerial else None,
            "acquisition_s": acquisition, "rendezvous_s": confirmation_end_s if success else deadline,
            "endpoint_s": confirmation_end_s if success else termination_s}


def endpoint_errors(vessel_en, target_en, frozen_axis=None):
    """Return (vector error or None, radial error). Pass the axis after 15 m entry."""
    diff = np.asarray(vessel_en) - np.asarray(target_en)
    radial = abs(float(np.linalg.norm(diff)) - 3)
    if frozen_axis is None:
        return None, radial
    axis = np.asarray(frozen_axis)
    if not np.isclose(np.linalg.norm(axis), 1.0):
        raise ValueError("Approach axis must have unit length")
    return float(np.linalg.norm(diff + 3 * axis)), radial
