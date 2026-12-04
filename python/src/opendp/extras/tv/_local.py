"""Local-DP tools: the binary mechanism with erasure, erasure channels, and utility bounds (Section VII)."""

from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np

from opendp.extras.tv._numerics import TVParameterError, check_nonneg, check_unit, tanh_half, up
from opendp.extras.tv._region import TVParams, check_params

__all__ = [
    "rr_erasure_probs",
    "rr_erasure_channel",
    "binary_erasure_mechanism",
    "erasure_channel",
    "erase_params",
    "sample_rr_erasure",
    "ldp_kl_contraction",
    "ldp_max_f_divergence",
    "ldp_chi2_bound",
    "channel_ldp_epsilon",
    "channel_tv",
]


def _check_ldp(epsilon: float, eta: float) -> tuple[float, float]:
    epsilon = check_nonneg("epsilon", epsilon)
    eta = check_unit("eta", eta)
    if epsilon == 0.0 or math.isinf(epsilon):
        raise TVParameterError("epsilon must be positive and finite")
    cap = tanh_half(epsilon)
    if eta > cap * (1 + 4e-16):
        raise TVParameterError(f"eta ({eta}) must be at most tanh(epsilon/2) = {cap}")
    return epsilon, min(eta, cap)


def rr_erasure_probs(epsilon: float, eta: float) -> tuple[float, float, float]:
    r"""(truth, flip, erase) probabilities of randomized response with erasure.

    Truth with probability :math:`\eta e^\epsilon / (e^\epsilon - 1)`, flip with
    :math:`\eta / (e^\epsilon - 1)`, erase otherwise. This is the dominating
    channel :math:`Q^\star_{\epsilon,\eta}` of eq. (28).
    """
    epsilon, eta = _check_ldp(epsilon, eta)
    truth = eta / -math.expm1(-epsilon)
    flip = eta / math.expm1(epsilon)
    return truth, flip, max(0.0, 1.0 - truth - flip)


def rr_erasure_channel(epsilon: float, eta: float) -> np.ndarray:
    """2x3 channel matrix: rows are inputs (False, True), columns are outputs (False, True, erased)."""
    truth, flip, erase = rr_erasure_probs(epsilon, eta)
    return np.array([[truth, flip, erase], [flip, truth, erase]])


def binary_erasure_mechanism(p0: np.ndarray, p1: np.ndarray, epsilon: float, eta: float) -> np.ndarray:
    r"""Proposition 2's optimal channel :math:`Q^{(be)}` for distributions P0, P1 on a finite alphabet.

    Applies the indicator :math:`1\{P_1(x) > P_0(x)\}` and then randomized
    response with erasure. Returns the |X| x 3 channel matrix.
    """
    p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
    q = rr_erasure_channel(epsilon, eta)
    return q[(p1 > p0).astype(int)]


def erasure_channel(channel: np.ndarray, alpha: float) -> np.ndarray:
    """Compose a channel (rows = inputs) with an erasure of probability alpha (adds a last column)."""
    alpha = check_unit("alpha", alpha)
    channel = np.asarray(channel, dtype=float)
    return np.hstack([(1.0 - alpha) * channel, np.full((channel.shape[0], 1), alpha)])


def erase_params(epsilon: float, delta: float, eta: Optional[float], alpha: float) -> TVParams:
    r"""Effect of erasing the output with probability alpha:
    :math:`(\epsilon, \delta, \eta) \mapsto (\epsilon, (1 - \alpha)\delta, (1 - \alpha)\eta)`.

    With delta = 0 this converts epsilon-LDP into epsilon-LDP with
    :math:`(1 - \alpha)\tanh(\epsilon/2)`-TV (Theorem 7 / Lemma 3).
    """
    epsilon, delta, eta = check_params(epsilon, delta, eta)
    alpha = check_unit("alpha", alpha)
    if alpha == 0.0:
        return TVParams(epsilon, delta, eta)
    keep = up(1.0 - alpha, 1)
    new_delta = min(1.0, up(keep * delta)) if delta else 0.0
    new_eta = min(1.0, up(keep * eta))
    return check_params(epsilon, new_delta, max(new_delta, new_eta))


def sample_rr_erasure(x, epsilon: float, eta: float, rng=None):
    """Sample randomized response with erasure on booleans (numpy; for simulation and audits).

    Returns an object array of True / False / None (None = erased).
    """
    truth, flip, _ = rr_erasure_probs(epsilon, eta)
    rng = np.random.default_rng() if rng is None else rng
    x = np.asarray(x, dtype=bool)
    u = rng.random(x.shape)
    out = np.empty(x.shape, dtype=object)
    out[:] = None
    out[u < truth] = x[u < truth]
    flipped = (u >= truth) & (u < truth + flip)
    out[flipped] = ~x[flipped]
    return out


# --- utility bounds ------------------------------------------------------------


def ldp_kl_contraction(epsilon: float, eta: float) -> float:
    r"""Theorem 5: the largest KL contraction coefficient over :math:`Q_{\epsilon,\eta}`,
    :math:`\eta (e^\epsilon - 1)/(e^\epsilon + 1)`.

    >>> from opendp.extras.tv import ldp_kl_contraction
    >>> import math
    >>> math.isclose(ldp_kl_contraction(1.0, math.tanh(0.5)), math.tanh(0.5) ** 2)
    True
    """
    epsilon, eta = _check_ldp(epsilon, eta)
    return min(1.0, up(eta * tanh_half(epsilon), 2))


def ldp_max_f_divergence(epsilon: float, eta: float, f: Callable[[float], float]) -> float:
    r"""Theorem 4: :math:`\sup_{(P_0, P_1) \in Q_{\epsilon,\eta}} D_f(P_0 \| P_1) = \eta (f(e^\epsilon) + e^\epsilon f(e^{-\epsilon}))/(e^\epsilon - 1)`.

    ``f`` must be convex with f(1) = 0, and D_f is taken as :math:`E_{P_1}[f(dP_0/dP_1)]`
    (eq. 20 has a typo). Not rounded: ``f`` is arbitrary user code.
    """
    epsilon, eta = _check_ldp(epsilon, eta)
    e = math.exp(epsilon)
    return eta * (f(e) + e * f(1.0 / e)) / math.expm1(epsilon)


def ldp_chi2_bound(epsilon: float, eta: float, tv_in: float) -> float:
    r"""Theorem 6: :math:`\chi^2(M_0 \| M_1) \le 4\eta(e^\epsilon - 1)(e^{-\epsilon} + 1) d_{TV}(P_0, P_1)^2`.

    Requires :math:`\eta \le (e^\epsilon - 1)/(e^\epsilon + 1)` (the theorem
    statement and eq. 26 print this ratio inverted).
    """
    epsilon, eta = _check_ldp(epsilon, eta)
    tv_in = check_unit("tv_in", tv_in)
    return up(4.0 * eta * math.expm1(epsilon) * (math.exp(-epsilon) + 1.0) * tv_in * tv_in, 4)


# --- channel diagnostics (used by tests and audits) ------------------------------


def channel_ldp_epsilon(channel: np.ndarray) -> float:
    """Exact LDP epsilon of a channel matrix: max log ratio over output columns and input pairs."""
    q = np.asarray(channel, dtype=float)
    eps = 0.0
    for col in q.T:
        hi, lo = col.max(), col.min()
        if hi == 0.0:
            continue
        if lo == 0.0:
            return math.inf
        eps = max(eps, math.log(hi / lo))
    return eps


def channel_tv(channel: np.ndarray) -> float:
    """Dobrushin coefficient: the largest TV between two rows."""
    q = np.asarray(channel, dtype=float)
    return max(
        0.5 * float(np.abs(q[i] - q[j]).sum()) for i in range(len(q)) for j in range(len(q))
    )
