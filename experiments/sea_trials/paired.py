"""Paired analysis using one comparison per randomized block."""
from math import comb, sqrt
from numbers import Integral
from statistics import NormalDist
import numpy as np


def wilson(success, total, level=.95):
    if not 0 < level < 1:
        raise ValueError("Confidence level must be between zero and one")
    if total <= 0 or not 0 <= success <= total:
        raise ValueError("Invalid success counts")
    z = NormalDist().inv_cdf((1 + level) / 2)
    p = success / total
    denom = 1 + z ** 2 / total
    mid = (p + z ** 2 / (2 * total)) / denom
    half = z / denom * sqrt(p * (1 - p) / total + z ** 2 / (4 * total ** 2))
    return max(0., mid - half), min(1., mid + half)


def exact_mcnemar(gains, losses):
    """Two-sided binomial tail over discordant pairs."""
    if min(gains, losses) < 0:
        raise ValueError("Discordant counts must be nonnegative")
    n = gains + losses
    tail = sum(comb(n, i) for i in range(min(gains, losses) + 1))
    return min(1., (2 * tail) / (2 ** n))


def newcombe_paired(both, gains, losses, neither, level=.95):
    """Newcombe (1998), paired method 10. Return limits in percentage points.

    Order the cells as joint success, method alone, baseline alone and joint
    failure. Use the two marginal Wilson intervals and the adjusted phi.
    See Statistics in Medicine 17, 2635–2650, PMID 9839354.
    """
    cells = (both, gains, losses, neither)
    if any(not isinstance(v, Integral) or v < 0 for v in cells):
        raise ValueError("Provide four nonnegative paired counts")
    both, gains, losses, neither = map(int, cells)
    n = both + gains + losses + neither
    if not n:
        raise ValueError("Empty comparison")
    new, base = both + gains, both + losses
    p, q = new / n, base / n
    lo1, hi1 = wilson(new, n, level)
    lo2, hi2 = wilson(base, n, level)
    product = both * neither - gains * losses
    if product > 0:
        product = max(0., product - n / 2)
    denom = sqrt(new * (n - new) * base * (n - base))
    phi = product / denom if denom else 0.

    def width(a, b):
        return sqrt(max(0., a * a + b * b - 2 * phi * a * b))

    diff = (gains - losses) / n
    return (100 * (diff - width(p - lo1, hi2 - q)),
            100 * (diff + width(hi1 - p, q - lo2)))


def paired_from_counts(both, gains, losses, neither):
    """Gains denote success for the new method alone. Output differences are in pp."""
    if min(both, gains, losses, neither) < 0:
        raise ValueError("Negative cell count")
    n = both + gains + losses + neither
    if not n:
        raise ValueError("Empty comparison")
    return {"gain_pp": 100 * (gains - losses) / n,
            "ci95_pp": newcombe_paired(both, gains, losses, neither),
            "p_exact": exact_mcnemar(gains, losses),
            "baseline_wilson": wilson(both + losses, n),
            "method_wilson": wilson(both + gains, n)}


def paired_bootstrap(method, baseline, statistic=np.mean, replicates=2000, seed=0):
    """Bootstrap the paired differences in a prealigned block sample."""
    a, b = np.asarray(method), np.asarray(baseline)
    if not a.size or a.ndim != 1 or b.shape != a.shape or not np.isfinite(a - b).all():
        raise ValueError("Provide complete, aligned one-dimensional samples")
    rng = np.random.default_rng(seed)
    diff = a - b
    draws = [statistic(rng.choice(diff, size=len(diff))) for _ in range(replicates)]
    return float(statistic(diff)), np.quantile(draws, [.025, .975])
