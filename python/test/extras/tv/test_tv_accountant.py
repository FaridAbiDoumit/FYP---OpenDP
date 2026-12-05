"""Deterministic tests for the TV-aware accountant: special cases, oracles, soundness, tightness, improvement, numerics."""

import math
import os
import sys
import time

import mpmath as mp
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

from opendp.extras.tv import (
    TVAccountant,
    TVParameterError,
    dominating_probs,
    gdp_delta,
    gdp_tv,
    kairouz_delta,
    laplace_tv,
    max_tv,
    region_delta,
    staircase_tv,
)

from tv_exact import (
    gaussian_composed_delta,
    rr_delta_float,
    laplace_composed_bounds,
    rr_delta,
    staircase_composed_delta,
)
from tv_oracles import (
    brute_force_delta,
    closed_form_delta,
    kairouz_closed_form,
    staircase_loss_masses,
)

EPS_PRIMES = np.linspace(0.0, 8.0, 200)

# TV_FAST=1 (the per-pull-request run) skips the few slowest cases; the nightly run keeps them
nightly = pytest.mark.skipif(os.environ.get("TV_FAST") == "1", reason="slow case: runs nightly")


def rel(a, b):
    a, b = float(a), float(b)
    if a == b:
        return 0.0
    return abs(a - b) / max(abs(a), abs(b))


# --- special cases -------------------------------------------------------------


def test_alpha_zero_reproduces_kairouz():
    for k in (1, 2, 5, 10):
        acct = TVAccountant().add(1.0, 1e-4, None, k)
        for j in range(k % 2, k + 1, 2):
            assert rel(acct.delta(j * 1.0), kairouz_closed_form(1.0, 1e-4, k, j)) < 1e-12


@pytest.mark.parametrize("k", [1, 3, 10])
def test_eta_equal_delta_is_bayes_security(k):
    acct = TVAccountant().add(0.7, 0.05, 0.05, k)
    for e in (0.0, 0.3, 2.0, 10.0):
        assert rel(acct.delta(e), 1 - 0.95**k) < 1e-12


def test_k_one_returns_input_region():
    for eps, delta, eta in [(1.0, 0.0, 0.3), (0.5, 1e-3, 0.1), (2.0, 0.01, max_tv(2.0, 0.01))]:
        acct = TVAccountant().add(eps, delta, eta)
        for e in EPS_PRIMES[::10]:
            assert rel(acct.delta(e), region_delta(eps, delta, eta, e)) < 1e-12
        assert rel(acct.tv(), eta) < 1e-12


def test_empty_and_zero_count():
    assert TVAccountant().tv() == 0.0
    assert TVAccountant().add(1.0, 0.1, 0.2, count=0).delta(0.5) == 0.0


# --- reference oracles -----------------------------------------------------------

ORACLE_CASES = [
    (1.0, 0.0, 0.3, 1),
    (1.0, 0.0, 0.3, 4),
    (0.5, 1e-3, 0.15, 3),
    (2.0, 0.01, 0.5, 5),
    pytest.param(0.1, 0.0, 0.02, 6, marks=nightly),
]


@pytest.mark.parametrize("eps,delta,eta,k", ORACLE_CASES)
def test_brute_force_matches_closed_form(eps, delta, eta, k):
    for j in range(0, k + 1):
        bf = brute_force_delta([(eps, delta, eta)] * k, j * eps)
        cf = closed_form_delta(eps, delta, eta, k, j)
        assert abs(bf - cf) <= mp.mpf(1e-12) * max(abs(cf), mp.mpf(1e-300))


@pytest.mark.parametrize("k", [8, 10])
def test_brute_force_by_types_matches_closed_form(k):
    for j in (0, 3, k - 1):
        bf = brute_force_delta([(1.0, 1e-3, 0.3)] * k, j * 1.0)
        assert abs(bf - closed_form_delta(1.0, 1e-3, 0.3, k, j)) <= 1e-12 * bf


@pytest.mark.parametrize(
    "eps,delta,eta,k",
    [(1.0, 0.0, 0.3, 10), (0.5, 1e-5, 0.2, 50), pytest.param(0.2, 0.0, 0.05, 200, marks=nightly), (3.0, 1e-6, 0.8, 30)],
)
def test_production_matches_closed_form(eps, delta, eta, k):
    acct = TVAccountant().add(eps, delta, eta, k)
    js = {0, 1, 2, k // 4, k // 2, k - 1} if k <= 50 else {0, 3, k // 3}
    for j in sorted(js):
        ref = closed_form_delta(eps, delta, eta, k, j)
        got = acct.delta(j * eps)
        assert got >= float(ref) * (1 - 1e-15)  # sound
        assert rel(got, ref) < 1e-9


def test_production_matches_brute_force_mixed():
    triples = [(1.0, 0.0, 0.3), (0.5, 1e-3, 0.2), (1.0, 0.0, 0.3), (2.0, 0.0, 0.6)]
    acct = TVAccountant().extend(triples)
    for e in (0.0, 0.25, 0.5, 1.0, 2.5, 4.0):
        ref = brute_force_delta(triples, e)
        assert acct.delta(e) >= float(ref) * (1 - 1e-15)
        assert rel(acct.delta(e), ref) < 1e-9


def test_mixed_grid_rounding_is_sound():
    # 0.3, 0.7, 1.13 share the exact spacing 0.01, so no rounding happens here
    triples = [(0.3, 0.0, 0.1), (0.7, 0.0, 0.25), (1.13, 1e-4, 0.4)]
    acct = TVAccountant().extend(triples)
    for e in (0.0, 0.4, 1.0, 1.7):
        assert acct.delta(e) >= float(brute_force_delta(triples, e)) * (1 - 1e-15)


def test_incommensurate_epsilons_round_up_soundly():
    # no common spacing eps_min / q for q <= 1000: the grid must round every epsilon up
    triples = [(1 / math.pi, 0.0, 0.12), (math.e / 3, 1e-4, 0.3), (math.sqrt(2) / 2, 0.0, 0.25)]
    for grid in (None, 0.05, 0.01):
        acct = TVAccountant(grid=grid).extend(triples)
        assert acct.grid > 0
        for e in (0.0, 0.2, 0.5, 1.0, 1.5):
            exact = float(brute_force_delta(triples, e))
            assert acct.delta(e) >= exact * (1 - 1e-15), (grid, e)
    # a finer grid is tighter, and close to exact
    fine = TVAccountant(grid=1e-4).extend(triples)
    assert rel(fine.delta(0.5), brute_force_delta(triples, 0.5)) < 1e-2


@pytest.mark.parametrize("eps,delta,eta,k", [(1.0, 0.0, 0.3, 60), (0.4, 1e-6, 0.12, 300), (1.0, 1e-7, 0.4, 2000)])
def test_engines_agree(eps, delta, eta, k):
    direct = TVAccountant(method="direct").add(eps, delta, eta, k)
    fft = TVAccountant(method="fft").add(eps, delta, eta, k)
    binom = TVAccountant(method="binomial").add(eps, delta, eta, k)
    for e in np.linspace(0, 6 * math.sqrt(k) * eps * 0.3, 25):
        d = direct.delta(e)
        if d < 1e-14:
            continue
        assert rel(fft.delta(e), d) < 1e-6
        assert rel(binom.delta(e), d) < 1e-9


# --- soundness against exact mechanism profiles ------------------------------------

SOUND_EPS = [0.1, 0.5, 1.0, 2.0, 4.0]
SOUND_K = [1, 2, 5, 10, 50, 100, 1000]


def _assert_sound(acct, exact, eps_primes, atol=1e-12):
    got = acct.delta(eps_primes)
    bad = got < np.asarray(exact) - atol
    assert not bad.any(), list(zip(np.asarray(eps_primes)[bad], got[bad], np.asarray(exact)[bad]))


@pytest.mark.parametrize("eps", SOUND_EPS)
@pytest.mark.parametrize("k", SOUND_K)
def test_soundness_randomized_response(eps, k):
    prob = 1 / (1 + math.exp(-eps))
    acct = TVAccountant().add(eps, 0.0, 2 * prob - 1, k)
    grid = EPS_PRIMES * max(1.0, eps * math.sqrt(k) / 4)
    exact = rr_delta_float(prob, k, grid)
    if k <= 10:  # 100-digit enumeration agrees with the float one
        assert np.allclose(exact, [rr_delta(prob, k, e) for e in grid], rtol=1e-12, atol=1e-300)
    _assert_sound(acct, exact, grid, atol=1e-12)
    assert acct.tv() >= exact[0] - 1e-12


@pytest.mark.parametrize("mu", SOUND_EPS)
@pytest.mark.parametrize("k", SOUND_K)
def test_soundness_gaussian(mu, k):
    eps = 1.0  # one (eps, delta(eps), eta) triple per step
    acct = TVAccountant().add(eps, gdp_delta(mu, eps), gdp_tv(mu), k)
    grid = EPS_PRIMES[::4] * max(1.0, mu * math.sqrt(k) / 2)
    exact = [gaussian_composed_delta(mu, k, e) for e in grid]
    _assert_sound(acct, exact, grid)
    assert acct.tv() >= gdp_tv(math.sqrt(k) * mu) - 1e-12


@pytest.mark.parametrize("eps", SOUND_EPS)
@pytest.mark.parametrize("k", SOUND_K)
def test_soundness_laplace(eps, k):
    acct = TVAccountant().add(eps, 0.0, laplace_tv(1.0 / eps), k)
    grid = EPS_PRIMES * max(1.0, eps * math.sqrt(k) / 4)
    lower, upper = laplace_composed_bounds(eps, k, grid, resolution=40 if k >= 100 else 100)
    _assert_sound(acct, lower, grid, atol=1e-11)
    assert acct.tv() >= lower[0] - 1e-11


@pytest.mark.parametrize("eps", SOUND_EPS)
@pytest.mark.parametrize("k", [1, 2, 5, 10, 50, 100])
def test_soundness_and_tightness_staircase(eps, k):
    gamma = 0.3
    eta = staircase_tv(eps, gamma)
    acct = TVAccountant().add(eps, 0.0, eta, k)
    grid = EPS_PRIMES * max(1.0, eps * math.sqrt(k) / 4)
    exact = staircase_composed_delta(eps, gamma, k, grid)
    _assert_sound(acct, exact, grid, atol=1e-12)
    got = acct.delta(grid)
    # the reference is a linear-space FFT with ~1e-15 absolute error
    assert np.all(np.abs(got - exact) <= 1e-9 * exact + 1e-14)


@pytest.mark.parametrize("eps,gamma", [(0.5, 0.1), (1.0, 0.0139), (1.0, 0.7), (3.0, 0.5)])
def test_staircase_loss_equals_dominating_mechanism(eps, gamma):
    masses = staircase_loss_masses(eps, gamma)
    p_plus, p_zero, p_minus = dominating_probs(eps, 0.0, staircase_tv(eps, gamma))
    assert rel(masses[1], p_plus) < 1e-12
    assert rel(masses[-1], p_minus) < 1e-12
    if p_zero > 1e-12:
        assert rel(masses[0], p_zero) < 1e-12


# --- improvement over (epsilon, delta)-only accounting ---------------------------


@pytest.mark.parametrize("eps,delta,frac,k", [(1.0, 0.0, 0.7, 5), (0.5, 1e-5, 0.5, 20), (2.0, 1e-3, 0.9, 3)])
def test_never_worse_and_strictly_better_than_kairouz(eps, delta, frac, k):
    eta = delta + frac * (max_tv(eps, delta) - delta)
    tv_aware = TVAccountant().add(eps, delta, eta, k)
    dp_only = TVAccountant().add(eps, delta, None, k)
    a, b = tv_aware.delta(EPS_PRIMES), dp_only.delta(EPS_PRIMES)
    assert np.all(a <= b * (1 + 1e-12))
    assert np.any(a < b * (1 - 1e-6))


def test_fig3_laplace_region_contains_exact_tradeoff():
    eps = 1.0
    eta = laplace_tv(1.0)
    assert math.isclose(eta, 1 - math.exp(-0.5), rel_tol=1e-15)
    # exact Laplace tradeoff: thresholds on x; type I = P0(x > c), type II = P1(x <= c)
    c = np.linspace(-6, 7, 2000)
    lap_cdf = lambda x, m: np.where(x < m, 0.5 * np.exp(x - m), 1 - 0.5 * np.exp(m - x))  # noqa: E731
    t1, t2 = 1 - lap_cdf(c, 0.0), lap_cdf(c, 1.0)
    region = TVAccountant().add(eps, 0.0, eta).tradeoff(t1)
    assert np.all(t2 >= region - 1e-12)
    dp_only = TVAccountant().add(eps, 0.0, None).tradeoff(t1)
    assert np.any(region > dp_only + 1e-3)  # the eta line slices the region


@pytest.mark.parametrize("k", [1, 5])
def test_fig4_dominating_tradeoff_improves(k):
    eps, alpha = 1.0, 0.3
    eta = (1 - alpha) * math.tanh(eps / 2)
    t = np.linspace(0, 1, 401)
    tv_curve = TVAccountant().add(eps, 0.0, eta, k).tradeoff(t)
    dp_curve = TVAccountant().add(eps, 0.0, None, k).tradeoff(t)
    assert np.all(tv_curve >= dp_curve - 1e-12)
    assert np.any(tv_curve > dp_curve + 1e-3)
    # the refined bound has vertices for every j, not only those with the parity of k
    acct = TVAccountant().add(eps, 0.0, eta, k)
    for j in range(k + 1):
        assert rel(acct.delta(j * eps), closed_form_delta(eps, 0.0, eta, k, j)) < 1e-9


def test_tradeoff_curve_matches_profile():
    acct = TVAccountant().add(0.8, 1e-3, 0.25, 4)
    t1, t2 = acct.tradeoff_curve()
    assert t1[0] == 0.0 and t1[-1] == 1.0
    assert np.all(np.diff(t1) >= 0) and np.all(np.diff(t2) <= 1e-15)
    for e in (0.0, 0.5, 1.6, 3.2):
        assert rel(np.max(1 - t1 - math.exp(e) * t2), acct.delta(e)) < 1e-9


# --- numerics -----------------------------------------------------------------------


@pytest.mark.parametrize("eps", [1e-6, 1e-3, 0.1, 1.0, 10.0, 50.0])
@pytest.mark.parametrize("delta", [0.0, 1e-15, 1e-6])
def test_numerics_extremes(eps, delta):
    eta = delta + 0.6 * (max_tv(eps, delta) - delta)
    for k in (1, 7, 200):
        acct = TVAccountant().add(eps, delta, eta, k)
        values = acct.delta(np.array([0.0, eps / 2, eps, 3 * eps, k * eps]))
        assert np.all(np.isfinite(values)) and np.all((0 <= values) & (values <= 1))
        if k <= 7:
            for j in (0, 1, k // 2):
                ref = closed_form_delta(eps, delta, eta, k, j)
                got = acct.delta(j * eps)
                assert got >= float(ref) * (1 - 1e-15) - 1e-300
                if ref > 1e-200:
                    assert rel(got, ref) < 1e-6
        eps_hat = acct.epsilon(1e-6)
        assert math.isinf(eps_hat) or acct.delta(eps_hat) <= 1e-6


def test_numerics_large_k():
    for k in (10**4, 10**5):
        acct = TVAccountant().add(0.01, 1e-12, 0.003, k)
        v = acct.delta(np.array([0.0, 0.5, 1.0, 3.0]))
        assert np.all(np.isfinite(v))
        assert np.all(np.diff(v) <= 1e-12)


def test_ten_thousand_steps_under_one_second():
    acct = TVAccountant().add(0.3, 1e-8, 0.1, 10**4)
    acct.delta(1.0)  # warm imports
    start = time.perf_counter()
    acct = TVAccountant().add(0.3, 1e-8, 0.1, 10**4)
    acct.delta(250.0)
    acct.tv()
    assert time.perf_counter() - start < 1.0


def test_small_epsilon_limit():
    # eps -> 0 must use the limit of alpha's 0/0 form, not produce nan
    acct = TVAccountant().add(1e-12, 0.0, 4e-13, 5)
    assert math.isfinite(acct.tv()) and 0 < acct.tv() < 1e-11


# --- inputs ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "args",
    [(1.0, 0.1, 0.05), (-1.0, 0.0, 0.1), (1.0, -0.1, 0.1), (1.0, 1.5, 1.0), (1.0, 0.0, 1.5), (float("nan"), 0.0, 0.1)],
)
def test_invalid_parameters_rejected(args):
    with pytest.raises(TVParameterError):
        TVAccountant().add(*args)


def test_eta_above_max_is_clamped():
    acct = TVAccountant().add(1.0, 0.0, 0.9)
    assert rel(acct.tv(), math.tanh(0.5)) < 1e-12


def test_epsilon_inverse_is_sound():
    acct = TVAccountant().add(0.5, 1e-6, 0.2, 40)
    for target in (1e-1, 1e-3, 1e-4):
        e = acct.epsilon(target)
        assert acct.delta(e) <= target
        assert acct.delta(e * (1 - 1e-6)) > target or e == 0.0
    assert acct.epsilon(1e-9) == math.inf  # below the infinite-loss mass 1 - (1 - 1e-6)^40


def test_kairouz_helper():
    assert rel(kairouz_delta(1.0, 0.0, 3, 1.0), kairouz_closed_form(1.0, 0.0, 3, 1)) < 1e-12


# --- regressions: binomial engine -------------------------------------------------


@pytest.mark.parametrize("eps, delta, eta, k", [(1.0, 0.0, 3.7e-9, 257), (0.5, 1e-6, 1.0001e-6, 400), (0.5, 0.0, 1e-6, 1000)])
def test_binomial_engine_never_below_direct_for_small_beta(eps, delta, eta, k):
    # beta = 1 - p0 used to cancel when beta was small and under-report delta
    fast = TVAccountant(method="binomial").add(eps, delta, eta, count=k)
    exact = TVAccountant(method="direct").add(eps, delta, eta, count=k)
    for e in [0.0, 0.5 * eps, 2.0 * eps]:
        want = exact.delta(e)
        got = fast.delta(e)
        assert got >= want, (e, got, want)  # one-sided: never claim more privacy
        assert got <= want * (1 + 1e-9) + 1e-300


def test_binomial_epsilon_for_tiny_delta():
    # an early return used to drop the bound on the discarded mixture weights
    fast = TVAccountant(method="binomial").add(0.3, 0.0, 0.05, count=2000)
    exact = TVAccountant(method="direct").add(0.3, 0.0, 0.05, count=2000)
    e = fast.epsilon(1e-250)
    assert exact.delta(e) <= 1e-250
    assert e == pytest.approx(exact.epsilon(1e-250), rel=1e-6)


@pytest.mark.parametrize(
    "mu, eps",
    [(3.2e-7, 7.3e-7), (2.77e-7, 8.33e-6), (0.0101, 0.0998), (0.0192, 0.187), (0.0107, 0.0785), (1.0, 0.5), (5.0, 3.0)],
)
def test_gdp_delta_never_below_exact(mu, eps):
    # the two Phi terms nearly cancel; float error in them used to make delta come out low
    mp.mp.dps = 60
    m, e = mp.mpf(mu), mp.mpf(eps)
    exact = mp.ncdf(-e / m + m / 2) - mp.e**e * mp.ncdf(-e / m - m / 2)
    got = gdp_delta(mu, eps)
    assert got >= exact
    assert got <= exact * (1 + 1e-3)
