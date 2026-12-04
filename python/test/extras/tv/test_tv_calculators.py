"""TV calculators against numerical integration and exact enumeration."""

import itertools
import math

import numpy as np
import pytest
from scipy import integrate, stats

from opendp.extras.tv import (
    TVParameterError,
    channel_tv,
    discrete_gaussian_tv,
    discrete_laplace_tv,
    gaussian_tv,
    gdp_tv,
    laplace_tv,
    randomized_response_bool_tv,
    randomized_response_tv,
    staircase_a,
    staircase_gamma,
    staircase_tv,
    staircase_tv_paper,
)


def tv_numeric(f0, f1, lo, hi, points=None):
    val, _ = integrate.quad(lambda x: max(f0(x) - f1(x), 0.0), lo, hi, points=points, limit=500, epsabs=1e-13)
    return val


@pytest.mark.parametrize("scale,d", [(1.0, 1.0), (0.5, 1.0), (3.0, 2.0), (10.0, 0.3)])
def test_laplace_tv_matches_integration(scale, d):
    ref = tv_numeric(stats.laplace(0, scale).pdf, stats.laplace(d, scale).pdf, -60 * scale, 60 * scale, [0, d / 2, d])
    assert laplace_tv(scale, d) >= ref - 1e-12
    assert math.isclose(laplace_tv(scale, d), ref, rel_tol=1e-9)


@pytest.mark.parametrize("scale,d", [(1.0, 1.0), (0.5, 1.0), (3.0, 2.0), (10.0, 0.3)])
def test_gaussian_tv_matches_integration(scale, d):
    ref = tv_numeric(stats.norm(0, scale).pdf, stats.norm(d, scale).pdf, -40 * scale, 40 * scale, [d / 2])
    assert gaussian_tv(scale, d) >= ref - 1e-12
    assert math.isclose(gaussian_tv(scale, d), ref, rel_tol=1e-9)
    assert gaussian_tv(scale, d) >= gdp_tv(d / scale)
    assert math.isclose(gdp_tv(d / scale), gaussian_tv(scale, d), rel_tol=1e-14)


def test_zero_distance_and_zero_scale():
    for fn in (laplace_tv, gaussian_tv):
        assert fn(1.0, 0.0) == 0.0
        assert fn(0.0, 1.0) == 1.0
    assert discrete_laplace_tv(2, 0) == 0.0 and discrete_gaussian_tv(2, 0) == 0.0


def _dlap(t, xs):
    c = math.exp(-1 / t)
    return (1 - c) / (1 + c) * np.exp(-np.abs(xs) / t)


@pytest.mark.parametrize("t", [0.5, 1.0, 3.0, 10.0])
@pytest.mark.parametrize("m", range(1, 8))
def test_discrete_laplace_scalar_is_exact(t, m):
    xs = np.arange(-400 * int(t + 1), 400 * int(t + 1))
    exact = 0.5 * np.abs(_dlap(t, xs) - _dlap(t, xs - m)).sum()
    assert discrete_laplace_tv(t, m, scalar=True) >= exact - 1e-14
    assert math.isclose(discrete_laplace_tv(t, m, scalar=True), exact, rel_tol=1e-12)
    # the vector-safe bound is never below the scalar value
    assert discrete_laplace_tv(t, m) >= exact - 1e-14


def test_continuous_laplace_formula_undercounts_discrete_sampler():
    # why the OpenDP hook cannot use 1 - exp(-d/2b): odd lattice shifts leak more
    t = 10.0
    assert discrete_laplace_tv(t, 1, scalar=True) > laplace_tv(t, 1) * 1.02
    assert math.isclose(discrete_laplace_tv(t, 2, scalar=True), laplace_tv(t, 2), rel_tol=1e-12)


def _product_tv(pmf, shifts, xs, unit):
    """Exact TV of a product of shifted lattice distributions, through the summed privacy loss.

    Coordinate i contributes loss log p(x) - log p(x - s_i); for these families it
    is an integer multiple of ``unit``, so the sum is a convolution on that lattice.
    """
    total = {0: 1.0}
    for s in shifts:
        p0, p1 = pmf(xs), pmf(xs - s)
        v = np.rint((np.log(p0) - np.log(p1)) / unit).astype(int)
        step = {}
        for vi, w in zip(v, p0):
            step[vi] = step.get(vi, 0.0) + w
        new = {}
        for a, wa in total.items():
            for b, wb in step.items():
                new[a + b] = new.get(a + b, 0.0) + wa * wb
        total = new
    return sum(w * -math.expm1(-v * unit) for v, w in total.items() if v > 0)


@pytest.mark.parametrize("t", [0.7, 2.0, 5.0])
def test_discrete_laplace_vector_bound(t):
    xs = np.arange(-int(60 * t) - 20, int(60 * t) + 20)
    for shift in [(1, 1), (2, 1), (1, 2), (3, 0), (1, 1, 1), (2, 2), (1, 1, 1, 1)]:
        shifts = [s for s in shift if s]
        exact = _product_tv(lambda x: _dlap(t, x), shifts, xs, 1.0 / t)
        assert discrete_laplace_tv(t, sum(shift)) >= exact - 1e-12, shift
    # fractional distances floor to the largest integer shift
    assert discrete_laplace_tv(t, 2.9) == discrete_laplace_tv(t, 2)


def _dgauss(s, xs):
    w = np.exp(-(xs.astype(float) ** 2) / (2 * s * s))
    return w / w.sum()


@pytest.mark.parametrize("s", [0.5, 1.0, 3.0])
def test_discrete_gaussian_bound_scalar_and_vector(s):
    xs = np.arange(-80, 81)
    for shift in [(1,), (2,), (5,), (1, 1), (2, 1), (1, 1, 1)]:
        j0, j1 = np.ones(1), np.ones(1)
        for d in shift:
            j0 = np.outer(j0, _dgauss(s, xs)).ravel()
            j1 = np.outer(j1, _dgauss(s, xs - d)).ravel()
        exact = 0.5 * np.abs(j0 - j1).sum()
        assert discrete_gaussian_tv(s, math.sqrt(sum(d * d for d in shift))) >= exact - 1e-12


def test_continuous_gaussian_formula_undercounts_discrete_sampler():
    s = 1.0
    xs = np.arange(-60, 61)
    exact = 0.5 * np.abs(_dgauss(s, xs) - _dgauss(s, xs - 1)).sum()
    assert exact > gaussian_tv(s, 1.0)


def test_randomized_response_bool():
    for p in (0.5, 0.6, 0.75, 0.99, 1.0):
        channel = np.array([[p, 1 - p], [1 - p, p]])
        assert math.isclose(randomized_response_bool_tv(p), channel_tv(channel), rel_tol=1e-14, abs_tol=1e-16)
        assert randomized_response_bool_tv(p) >= channel_tv(channel)
    with pytest.raises(TVParameterError):
        randomized_response_bool_tv(0.4)


@pytest.mark.parametrize("k", [2, 3, 5, 10])
def test_randomized_response_kary_including_non_members(k):
    for p in (1 / k, 0.5 + 0.5 / k, 0.9):
        rows = [[p if i == j else (1 - p) / (k - 1) for j in range(k)] for i in range(k)]
        rows.append([1 / k] * k)  # OpenDP: an input outside the category set is answered uniformly
        assert randomized_response_tv(p, k) >= channel_tv(np.array(rows)) - 1e-15
        assert math.isclose(randomized_response_tv(p, k), channel_tv(np.array(rows)), rel_tol=1e-12, abs_tol=1e-15)


@pytest.mark.parametrize("eps", [0.2, 1.0, 3.0])
@pytest.mark.parametrize("gamma", [0.0, 0.0139, 0.2, 0.5, 0.8, 1.0])
def test_staircase_tv_matches_paper_and_integration(eps, gamma):
    a, b = staircase_a(eps, gamma), math.exp(-eps)

    def f(x):
        x = abs(x)
        k = math.floor(x)
        return a * b**k * (1 if x - k < gamma else b)

    # both densities are piecewise constant: integrate exactly between breakpoints
    big = int(math.ceil(80 / eps)) + 2
    breaks = np.unique(np.concatenate([np.arange(-big, big + 1) + o for o in (0, gamma, -gamma, 1, 1 + gamma, 1 - gamma)]))
    lo, hi = breaks[:-1], breaks[1:]
    mid = (lo + hi) / 2
    diff = np.array([f(m) - f(m - 1) for m in mid])
    ref = float(np.sum(np.clip(diff, 0, None) * (hi - lo)))
    assert math.isclose(staircase_tv(eps, gamma), ref, rel_tol=1e-8)
    assert math.isclose(staircase_tv(eps, gamma), staircase_tv_paper(eps, gamma), rel_tol=1e-13)
    assert staircase_tv(eps, gamma) <= math.tanh(eps / 2) * (1 + 1e-14)


def test_staircase_gamma_inverse():
    eps = 1.0
    eta = 0.7 * math.tanh(0.5)  # alpha = 0.3, the paper's Fig. 4
    small = staircase_gamma(eps, eta, "small")
    assert abs(small - 0.0139) < 1e-4
    large = staircase_gamma(eps, eta, "large")
    for g in (small, large):
        assert math.isclose(staircase_tv(eps, g), eta, rel_tol=1e-12)
    with pytest.raises(TVParameterError):
        staircase_gamma(eps, 0.1)  # below (1 - e^-eps)/2: no staircase reaches it
    with pytest.raises(TVParameterError):
        staircase_tv(eps, 1.5)


def test_staircase_tv_at_other_distances():
    eps, gamma = 1.0, 0.3
    assert staircase_tv(eps, gamma, sensitivity=2.0, d_in=2.0) == staircase_tv(eps, gamma)
    assert staircase_tv(eps, gamma, d_in=0.5) < staircase_tv(eps, gamma) < staircase_tv(eps, gamma, d_in=3.0)


def test_rejects_bad_inputs():
    with pytest.raises(TVParameterError):
        laplace_tv(-1.0)
    with pytest.raises(TVParameterError):
        randomized_response_tv(0.1, 5)
    with pytest.raises(TVParameterError):
        randomized_response_tv(0.9, 1)
    assert list(itertools.islice(iter([1]), 1)) == [1]
