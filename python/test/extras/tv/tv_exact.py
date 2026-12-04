"""Exact (or rigorously bracketed) composed privacy profiles of real mechanisms, for soundness tests."""

from __future__ import annotations

import math

import numpy as np

from tv_oracles import gdp_delta_mp, rr_composed_delta, staircase_loss_masses


def _fft_power(pmf: np.ndarray, k: int) -> np.ndarray:
    """k-fold self-convolution of a pmf on a symmetric lattice (linear space; absolute error ~1e-15)."""
    half = (len(pmf) - 1) // 2
    out_half = half * k
    n = 1 << int(math.ceil(math.log2(2 * out_half + 1)))
    kernel = np.zeros(n)
    idx = np.arange(-half, half + 1) % n
    kernel[idx] = pmf
    spec = np.fft.rfft(kernel) ** k
    full = np.fft.irfft(spec, n)
    return np.maximum(full[np.arange(-out_half, out_half + 1) % n], 0.0)


def _profile_from_lattice(pmf: np.ndarray, h: float, eps_prime: float) -> float:
    half = (len(pmf) - 1) // 2
    losses = np.arange(-half, half + 1) * h
    mask = losses > eps_prime
    return float((pmf[mask] * -np.expm1(eps_prime - losses[mask])).sum())


def laplace_composed_bounds(epsilon: float, k: int, eps_primes, resolution: int = 50):
    """Lower and upper bounds on the k-fold continuous Laplace profile (scale 1/epsilon, unit shift).

    The loss is +eps on x <= 0, -eps on x >= 1 and eps (1 - 2x) between. Rounding
    each loss down (up) to a lattice of spacing eps/resolution gives a lower
    (upper) bound, because (1 - e^{eps' - L})_+ increases with L.
    """
    K = resolution
    h = epsilon / K
    # middle bins in loss: [(-K + i) h, (-K + i + 1) h), i = 0..2K-1
    edges_l = (np.arange(-K, K + 1)) * h
    x_of_l = (1.0 - edges_l / epsilon) / 2.0  # decreasing in l
    mass = 0.5 * (np.exp(-epsilon * x_of_l[1:]) - np.exp(-epsilon * x_of_l[:-1]))
    lower = np.zeros(2 * K + 1)
    upper = np.zeros(2 * K + 1)
    lower[:-1] += mass  # bin i -> its lower edge, index i
    upper[1:] += mass  # bin i -> its upper edge, index i + 1
    for arr in (lower, upper):
        arr[-1] += 0.5  # L = +eps, x <= 0
        arr[0] += 0.5 * math.exp(-epsilon)  # L = -eps, x >= 1
    lo_k, hi_k = _fft_power(lower, k), _fft_power(upper, k)
    return (
        np.array([_profile_from_lattice(lo_k, h, e) for e in eps_primes]),
        np.array([_profile_from_lattice(hi_k, h, e) for e in eps_primes]),
    )


def laplace_composed_tv_bounds(epsilon: float, k: int):
    lo, hi = laplace_composed_bounds(epsilon, k, [0.0])
    return lo[0], hi[0]


def gaussian_composed_delta(mu: float, k: int, eps_prime: float) -> float:
    """k-fold mu-GDP is exactly sqrt(k) mu-GDP."""
    return float(gdp_delta_mp(math.sqrt(k) * mu, eps_prime))


def rr_delta(prob: float, k: int, eps_prime: float) -> float:
    return float(rr_composed_delta(prob, k, eps_prime))


def staircase_composed_delta(epsilon: float, gamma: float, k: int, eps_primes):
    """Exact k-fold staircase profile from its three-point loss distribution."""
    m = staircase_loss_masses(epsilon, gamma)
    pmf = np.array([float(m[-1]), float(m[0]), float(m[1])])
    composed = _fft_power(pmf, k) if k > 1 else pmf
    return np.array([_profile_from_lattice(composed, epsilon, e) for e in eps_primes])


def rr_delta_float(prob: float, k: int, eps_primes) -> np.ndarray:
    """Exact k-fold randomized-response profile by binomial enumeration, in log space (floats)."""
    from scipy.stats import binom

    lam = math.log(prob / (1 - prob))
    u = np.arange(k + 1)
    loss = (2 * u - k) * lam
    log_pmf = binom.logpmf(u, k, prob)
    out = []
    for e in np.atleast_1d(eps_primes):
        mask = loss > e
        out.append(float(np.exp(log_pmf[mask] + np.log(-np.expm1(e - loss[mask]))).sum()))
    return np.array(out)
