"""Conservative floating-point helpers for the TV-aware accountant.

OpenDP's Rust core rounds every privacy quantity in the conservative
direction (``Inf*`` arithmetic). This prototype mirrors that convention:
libm results are within one or two ulps, so each helper nudges its result
outward by a few ulps with :func:`math.nextafter`.
"""

from __future__ import annotations

import math

ULP = 2.0**-52


class TVParameterError(ValueError):
    """Raised when (epsilon, delta, eta) or a related parameter is invalid."""


def up(x: float, n: int = 2) -> float:
    """Move ``x`` up by ``n`` ulps (identity on +-inf and nan)."""
    for _ in range(n):
        x = math.nextafter(x, math.inf)
    return x


def down(x: float, n: int = 2) -> float:
    """Move ``x`` down by ``n`` ulps (identity on +-inf and nan)."""
    for _ in range(n):
        x = math.nextafter(x, -math.inf)
    return x


def clip01(x: float) -> float:
    return min(1.0, max(0.0, x))


def tanh_half(epsilon: float) -> float:
    """tanh(epsilon / 2) = (e^eps - 1) / (e^eps + 1), exact at 0 and inf."""
    if epsilon == math.inf:
        return 1.0
    return math.tanh(epsilon / 2.0)


def phi(x: float) -> float:
    """Standard normal CDF."""
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def phi_up(x: float) -> float:
    """Standard normal CDF, rounded up."""
    return min(1.0, up(phi(x), 4))


def phi_down(x: float) -> float:
    """Standard normal CDF, rounded down."""
    return max(0.0, down(phi(x), 4))


def log_phi(x: float) -> float:
    """log of the standard normal CDF, accurate in the lower tail."""
    from scipy.special import log_ndtr  # type: ignore[import-untyped]

    return float(log_ndtr(x))


def erf_up(x: float) -> float:
    """erf(x) rounded up, for x >= 0."""
    return min(1.0, up(math.erf(x), 4))


def neg_expm1_up(x: float) -> float:
    """Upper bound of 1 - e^{-x} for x >= 0."""
    if x == math.inf:
        return 1.0
    return min(1.0, up(-math.expm1(-x), 3))


def check_unit(name: str, value: float) -> float:
    value = float(value)
    if math.isnan(value) or not 0.0 <= value <= 1.0:
        raise TVParameterError(f"{name} ({value}) must be in [0, 1]")
    return value + 0.0  # normalize -0.0


def check_nonneg(name: str, value: float) -> float:
    value = float(value)
    if math.isnan(value) or value < 0.0:
        raise TVParameterError(f"{name} ({value}) must be non-negative")
    return value + 0.0
