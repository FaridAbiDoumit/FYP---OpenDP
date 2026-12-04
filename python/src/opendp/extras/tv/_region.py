"""The (epsilon, delta, eta) privacy region of Ghazi & Issa (Corollary 1).

A mechanism is (epsilon, delta)-DP with eta-TV when its tradeoff curve f
satisfies, for all t in [0, 1],

* t + e^eps f(t) >= 1 - delta,
* e^eps t + f(t) >= 1 - delta,
* t + f(t) >= 1 - eta.

The region is exactly achieved by the five-point "dominating mechanism"
(paper eq. 43-44), which every function in this module is built from.
"""

from __future__ import annotations

import math
from typing import NamedTuple, Optional

from opendp.extras.tv._numerics import (
    TVParameterError,
    check_nonneg,
    check_unit,
    tanh_half,
    up,
)


class TVParams(NamedTuple):
    """A validated (epsilon, delta, eta) triple."""

    epsilon: float
    delta: float
    eta: float


def max_tv(epsilon: float, delta: float) -> float:
    r"""Largest TV implied by (epsilon, delta)-DP: :math:`\delta + (1 - \delta)\tanh(\epsilon/2)`.

    Rounded up, so clamping an eta down to this value never claims less
    leakage than (epsilon, delta) alone guarantees.

    >>> from opendp.extras.tv import max_tv
    >>> round(max_tv(1.0, 0.0), 6)
    0.462117
    """
    epsilon = check_nonneg("epsilon", epsilon)
    delta = check_unit("delta", delta)
    if delta == 1.0 or epsilon == math.inf:
        return 1.0
    if epsilon == 0.0:
        return delta
    return min(1.0, up(delta + up((1.0 - delta) * tanh_half(epsilon), 3), 2))


def check_params(epsilon: float, delta: float, eta: Optional[float] = None) -> TVParams:
    """Validate a triple, filling a missing eta and clamping a too-large eta.

    * epsilon must be non-negative, delta and eta in [0, 1], and eta >= delta.
    * ``eta=None`` means "no TV information": eta is set to its maximum.
    * eta above :func:`max_tv` is clamped down, since (epsilon, delta) already implies it.
    * epsilon = inf carries no DP information, so it is replaced by the equivalent (0, eta, eta).
    """
    epsilon = check_nonneg("epsilon", epsilon)
    delta = check_unit("delta", delta)
    cap = max_tv(epsilon, delta)
    if eta is None:
        eta = cap
    eta = check_unit("eta", eta)
    if eta < delta:
        raise TVParameterError(f"eta ({eta}) must be at least delta ({delta})")
    eta = min(eta, cap)
    if epsilon == math.inf:
        return TVParams(0.0, eta, eta)
    if epsilon == 0.0:
        # with epsilon = 0 the only valid eta is delta
        return TVParams(0.0, delta, delta)
    return TVParams(epsilon, delta, eta)


def alpha(epsilon: float, delta: float, eta: float) -> float:
    r"""Mass the dominating mechanism places on its zero-loss outcome.

    :math:`\alpha = 1 - (\eta - \delta)(1 + e^\epsilon) / ((1 - \delta)(e^\epsilon - 1))`,
    computed through :math:`\tanh(\epsilon/2)` so that epsilon -> 0 takes the
    limit of the 0/0 form instead of producing nan.
    """
    epsilon, delta, eta = check_params(epsilon, delta, eta)
    return 1.0 - _beta(epsilon, delta, eta)


def _beta(epsilon: float, delta: float, eta: float) -> float:
    """1 - alpha, for an already-validated triple."""
    if delta == 1.0 or epsilon == 0.0 or eta == delta:
        return 0.0
    return min(1.0, (eta - delta) / ((1.0 - delta) * tanh_half(epsilon)))


def dominating_probs(epsilon: float, delta: float, eta: float) -> tuple[float, float, float]:
    """Normalized finite part of the dominating mechanism's privacy loss under P0.

    Returns (P[L = +eps], P[L = 0], P[L = -eps]) given that the loss is finite.
    The loss is +inf with probability delta.
    """
    epsilon, delta, eta = check_params(epsilon, delta, eta)
    beta = _beta(epsilon, delta, eta)
    if beta == 0.0:
        return 0.0, 1.0, 0.0
    p_plus = beta / (1.0 + math.exp(-epsilon))
    p_minus = beta / (1.0 + math.exp(epsilon))
    return p_plus, 1.0 - beta, p_minus


def dominating_mechanism(epsilon: float, delta: float, eta: float):
    """The paper's eq. (43)-(44): P0 and P1 over the outcomes {0, 1, 2, 3, 4}.

    Outcome 0 has loss +inf, 1 has +eps, 2 has 0, 3 has -eps, 4 has -inf.
    """
    epsilon, delta, eta = check_params(epsilon, delta, eta)
    p_plus, p_zero, p_minus = dominating_probs(epsilon, delta, eta)
    keep = 1.0 - delta
    p0 = [delta, keep * p_plus, keep * p_zero, keep * p_minus, 0.0]
    p1 = [0.0, keep * p_minus, keep * p_zero, keep * p_plus, delta]
    return p0, p1


def region_vertices(epsilon: float, delta: float, eta: float) -> list[tuple[float, float]]:
    """Vertices (type I, type II) of the region's tradeoff curve, by increasing type I."""
    p0, p1 = dominating_mechanism(epsilon, delta, eta)
    # Neyman-Pearson tests accept H0 on the outcomes with the largest loss first.
    type_i, type_ii = 1.0, 0.0
    points = [(type_i, type_ii)]
    for a, b in zip(p0, p1):
        type_i, type_ii = max(0.0, type_i - a), min(1.0, type_ii + b)
        points.append((type_i, type_ii))
    points[-1] = (0.0, 1.0)
    return _lower_envelope(points)


def _lower_envelope(points) -> list[tuple[float, float]]:
    """Sort by type I and keep the smallest type II at each type I (drops dominated corners)."""
    best: dict[float, float] = {}
    for t1, t2 in points:
        best[t1] = min(t2, best.get(t1, math.inf))
    return sorted(best.items())


def region_tradeoff(epsilon: float, delta: float, eta: float, t: float) -> float:
    """Lower boundary f(t) of the region (Corollary 1, inequalities 2-4)."""
    epsilon, delta, eta = check_params(epsilon, delta, eta)
    t = check_unit("t", t)
    e = math.exp(epsilon)
    return max(0.0, 1.0 - delta - e * t, (1.0 - delta - t) / e, 1.0 - eta - t)


def region_delta(epsilon: float, delta: float, eta: float, eps_prime: float) -> float:
    r"""Exact privacy profile :math:`\delta(\epsilon')` of the (epsilon, delta, eta) region.

    Equal to the max over region vertices :math:`(\beta_I, \beta_{II})` of
    :math:`1 - \beta_I - e^{\epsilon'} \beta_{II}`, which simplifies to
    :math:`\delta + (\eta - \delta)(1 - e^{\epsilon' - \epsilon}) / (1 - e^{-\epsilon})`
    for :math:`\epsilon' < \epsilon` and to :math:`\delta` above. Rounded up.

    >>> from opendp.extras.tv import region_delta
    >>> round(region_delta(1.0, 0.0, 0.3, 0.0), 12)  # delta(0) is eta
    0.3
    """
    epsilon, delta, eta = check_params(epsilon, delta, eta)
    eps_prime = check_nonneg("eps_prime", eps_prime)
    if eps_prime >= epsilon or eta == delta:
        return delta
    p_plus, _, _ = dominating_probs(epsilon, delta, eta)
    tail = (1.0 - delta) * p_plus * -math.expm1(eps_prime - epsilon)
    return min(1.0, up(delta + up(tail, 4), 2))


def region_delta_from_vertices(epsilon: float, delta: float, eta: float, eps_prime: float) -> float:
    """Same as :func:`region_delta`, evaluated literally as a max over vertices."""
    e = math.exp(check_nonneg("eps_prime", eps_prime))
    return max(
        0.0,
        max(1.0 - b1 - e * b2 for b1, b2 in region_vertices(epsilon, delta, eta)),
    )
