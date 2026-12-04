"""Local-DP results: Proposition 2, Theorems 4-7, and the erasure tools."""

import math

import numpy as np
import pytest

from opendp.extras.tv import (
    TVParameterError,
    binary_erasure_mechanism,
    channel_ldp_epsilon,
    channel_tv,
    erase_params,
    erasure_channel,
    ldp_chi2_bound,
    ldp_kl_contraction,
    ldp_max_f_divergence,
    rr_erasure_channel,
    rr_erasure_probs,
)

RNG = np.random.default_rng(20261109)
F_DIVERGENCES = {
    "kl": lambda t: t * math.log(t) if t > 0 else 0.0,
    "chi2": lambda t: (t - 1) ** 2,
    "tv": lambda t: max(0.0, t - 1),
    "hellinger": lambda t: (math.sqrt(t) - 1) ** 2,
}


def f_div(p0, p1, f):
    """D_f(P0 || P1) = E_P1[f(dP0/dP1)] (the paper's eq. 20 should read this way)."""
    return float(sum(b * f(a / b) for a, b in zip(p0, p1) if b > 0))


def kl(p0, p1):
    mask = p0 > 0
    return float(np.sum(p0[mask] * np.log(p0[mask] / p1[mask])))


def random_ldp_channel(n_in, n_out, eps):
    """Random eps-LDP channel: Q(y|x) = w_y e^{(eps/2) u_xy} / Z_x has ratios at most e^eps."""
    w = RNG.random(n_out) + 0.05
    q = w * np.exp(eps / 2 * RNG.random((n_in, n_out)))
    return q / q.sum(axis=1, keepdims=True)


def random_feasible_channel(n_in, n_out, eps, eta):
    """A random channel in Q_{eps, eta}: an eps-LDP channel followed by enough erasure."""
    q = random_ldp_channel(n_in, n_out, eps)
    tv = channel_tv(q)
    alpha = max(0.0, 1.0 - eta / tv) if tv > 0 else 0.0
    return erasure_channel(q, alpha)


def random_dist(n):
    p = RNG.random(n) ** 3 + 1e-9
    return p / p.sum()


def test_rr_erasure_probabilities():
    eps, eta = 1.0, 0.3
    truth, flip, erase = rr_erasure_probs(eps, eta)
    assert math.isclose(truth, eta * math.e / (math.e - 1)) and math.isclose(flip, eta / (math.e - 1))
    q = rr_erasure_channel(eps, eta)
    assert math.isclose(channel_ldp_epsilon(q), eps, rel_tol=1e-12)
    assert math.isclose(channel_tv(q), eta, rel_tol=1e-12)
    with pytest.raises(TVParameterError):
        rr_erasure_probs(1.0, 0.9)


def test_proposition_2():
    for _ in range(1000):
        n = int(RNG.integers(2, 21))
        p0, p1 = random_dist(n), random_dist(n)
        eps = float(RNG.uniform(0.05, 4.0))
        eta = float(RNG.uniform(0.0, 1.0)) * math.tanh(eps / 2)
        tv_in = 0.5 * float(np.abs(p0 - p1).sum())
        q = binary_erasure_mechanism(p0, p1, eps, eta)
        m0, m1 = p0 @ q, p1 @ q
        assert abs(0.5 * float(np.abs(m0 - m1).sum()) - eta * tv_in) <= 1e-12
        # any other channel in Q_{eps, eta} does no better
        other = random_feasible_channel(n, int(RNG.integers(2, 8)), eps, eta)
        assert 0.5 * float(np.abs(p0 @ other - p1 @ other).sum()) <= eta * tv_in + 1e-12


@pytest.mark.parametrize("name", sorted(F_DIVERGENCES))
def test_theorem_4_bound_and_attainment(name):
    f = F_DIVERGENCES[name]
    for _ in range(300):
        eps = float(RNG.uniform(0.05, 4.0))
        eta = float(RNG.uniform(0.0, 1.0)) * math.tanh(eps / 2)
        bound = ldp_max_f_divergence(eps, eta, f)
        q = random_feasible_channel(2, int(RNG.integers(2, 8)), eps, eta)
        assert f_div(q[0], q[1], f) <= bound * (1 + 1e-12) + 1e-15
    eps, eta = 1.3, 0.4
    star = rr_erasure_channel(eps, eta)
    assert math.isclose(f_div(star[0], star[1], f), ldp_max_f_divergence(eps, eta, f), rel_tol=1e-12)


def le_cam(p, q, beta):
    return float(sum(b * (a / b - 1) ** 2 / (beta * a / b + 1 - beta) for a, b in zip(p, q) if b > 0)) * beta * (1 - beta)


def test_theorem_5_kl_contraction():
    for _ in range(300):
        eps = float(RNG.uniform(0.05, 3.0))
        eta = float(RNG.uniform(0.0, 1.0)) * math.tanh(eps / 2)
        q = random_feasible_channel(int(RNG.integers(2, 6)), int(RNG.integers(2, 6)), eps, eta)
        p0, p1 = random_dist(len(q)), random_dist(len(q))
        assert kl(p0 @ q, p1 @ q) <= ldp_kl_contraction(eps, eta) * kl(p0, p1) * (1 + 1e-12) + 1e-15
    eps, eta = 1.1, 0.35
    star = rr_erasure_channel(eps, eta)
    assert math.isclose(le_cam(star[0], star[1], 0.5), ldp_kl_contraction(eps, eta), rel_tol=1e-12)
    # beta = 1/2 is the maximizer
    assert all(le_cam(star[0], star[1], b) <= le_cam(star[0], star[1], 0.5) + 1e-15 for b in np.linspace(0.01, 0.99, 99))


def test_theorem_6_chi2():
    for _ in range(300):
        eps = float(RNG.uniform(0.05, 3.0))
        eta = float(RNG.uniform(0.0, 1.0)) * math.tanh(eps / 2)
        q = random_feasible_channel(int(RNG.integers(2, 6)), int(RNG.integers(2, 6)), eps, eta)
        p0, p1 = random_dist(len(q)), random_dist(len(q))
        tv_in = 0.5 * float(np.abs(p0 - p1).sum())
        m0, m1 = p0 @ q, p1 @ q
        keep = m1 > 0
        chi2 = float(np.sum((m0[keep] - m1[keep]) ** 2 / m1[keep]))
        assert chi2 <= ldp_chi2_bound(eps, eta, tv_in) * (1 + 1e-12) + 1e-15


def test_theorem_7_erasure_converts_ldp():
    for _ in range(200):
        eps = float(RNG.uniform(0.1, 3.0))
        alpha = float(RNG.uniform(0, 1))
        q = random_ldp_channel(int(RNG.integers(2, 5)), int(RNG.integers(2, 6)), eps)
        erased = erasure_channel(q, alpha)
        e_hat = channel_ldp_epsilon(q)
        eps_out, _, eta_out = erase_params(e_hat, 0.0, channel_tv(q), alpha)
        assert channel_ldp_epsilon(erased) <= eps_out * (1 + 1e-12)
        assert channel_tv(erased) <= eta_out * (1 + 1e-12) + 1e-15
        assert channel_tv(erased) <= (1 - alpha) * math.tanh(e_hat / 2) * (1 + 1e-12) + 1e-15
