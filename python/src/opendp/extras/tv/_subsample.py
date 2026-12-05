"""Privacy amplification by subsampling for (epsilon, delta, eta) (Proposition 1)."""

from __future__ import annotations

import math
from typing import Optional

from opendp.extras.tv._numerics import TVParameterError, up
from opendp.extras.tv._region import TVParams, check_params

__all__ = ["amplify_tv", "amplify_eta", "sampling_rate"]


def sampling_rate(sample_size: int, population_size: int) -> float:
    """p = sample_size / population_size, rounded up. Requires 1 <= sample_size <= population_size."""
    if not (isinstance(sample_size, int) and isinstance(population_size, int)):
        raise TVParameterError("sample_size and population_size must be integers")
    if not 1 <= sample_size <= population_size:
        raise TVParameterError(
            f"sample size ({sample_size}) must be between 1 and population size ({population_size})"
        )
    return min(1.0, up(sample_size / population_size, 1))


def _check_rate(p: float) -> float:
    p = float(p)
    if math.isnan(p) or not 0.0 < p <= 1.0:
        raise TVParameterError(f"sampling rate ({p}) must be in (0, 1]")
    return p


def amplify_eta(eta: float, p: float) -> float:
    """p * eta. Holds for any mechanism, under uniform sampling without replacement."""
    p = _check_rate(p)
    eta = float(eta)
    if not 0.0 <= eta <= 1.0:
        raise TVParameterError(f"eta ({eta}) must be in [0, 1]")
    return 1.0 if eta == 1.0 and p == 1.0 else min(1.0, up(p * eta, 1))


def amplify_tv(epsilon: float, delta: float, eta: Optional[float], p: float) -> TVParams:
    r"""Proposition 1: :math:`(\epsilon, \delta, \eta) \mapsto (\ln(1 + p(e^\epsilon - 1)), p\delta, p\eta)`.

    Valid for uniform sampling of a fixed-size subset *without replacement*
    from a fixed-size population, under substitution (change-one) adjacency.
    It is tight in all three parameters at once. It is not proven for Poisson
    sampling, so do not use it there.

    >>> from opendp.extras.tv import amplify_tv
    >>> amplify_tv(1.0, 0.0, 0.3, p=1.0)
    TVParams(epsilon=1.0, delta=0.0, eta=0.3)
    """
    epsilon, delta, eta = check_params(epsilon, delta, eta)
    p = _check_rate(p)
    if p == 1.0:
        return TVParams(epsilon, delta, eta)
    if epsilon == 0.0:
        new_eps = 0.0
    elif epsilon > 700.0:
        # e^eps overflows: ln(1 + p(e^eps - 1)) = eps + ln(p + (1 - p) e^-eps)
        inner = min(1.0, up(p + up(up(1.0 - p, 1) * math.exp(-epsilon), 1), 1))
        new_eps = up(epsilon + up(math.log(inner), 2), 1)
    else:
        new_eps = up(math.log1p(up(p * up(math.expm1(epsilon), 2), 1)), 2)
    new_delta = min(1.0, up(p * delta, 1)) if delta > 0.0 else 0.0
    new_eta = amplify_eta(eta, p)
    return check_params(new_eps, new_delta, max(new_eta, new_delta))
