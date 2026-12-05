"""The single (epsilon, delta, eta) region, subsampling (Prop. 1) and erasure."""

import math

import numpy as np
import pytest

from opendp.extras.tv import (
    TVParameterError,
    alpha,
    amplify_eta,
    amplify_tv,
    check_params,
    dominating_mechanism,
    erase_params,
    group_privacy_tv,
    max_tv,
    region_delta,
    region_delta_from_vertices,
    region_tradeoff,
    region_vertices,
    sampling_rate,
)


def test_max_tv():
    assert max_tv(0.0, 0.2) == 0.2
    assert max_tv(math.inf, 0.0) == 1.0
    for eps, delta in [(0.1, 0.0), (1.0, 1e-5), (5.0, 0.3)]:
        exact = delta + (1 - delta) * (math.exp(eps) - 1) / (math.exp(eps) + 1)
        assert exact <= max_tv(eps, delta) <= exact * (1 + 1e-14)


def test_alpha_matches_design_formula():
    for eps, delta, eta in [(1.0, 0.0, 0.3), (0.5, 1e-3, 0.1), (2.0, 0.1, 0.5)]:
        e = math.exp(eps)
        expected = 1 - (eta - delta) * (1 + e) / ((1 - delta) * (e - 1))
        assert math.isclose(alpha(eps, delta, eta), expected, rel_tol=1e-12)
    assert alpha(1.0, 0.0, None) == pytest.approx(0.0, abs=1e-15)
    assert alpha(1e-300, 0.0, 0.0) == 1.0


def test_check_params():
    assert check_params(1.0, 0.0, 0.9).eta == max_tv(1.0, 0.0)  # clamped
    assert check_params(0.0, 0.1, 0.5) == (0.0, 0.1, 0.1)
    assert check_params(math.inf, 0.1, 0.4) == (0.0, 0.4, 0.4)
    for bad in [(1.0, 0.2, 0.1), (-0.1, 0.0, 0.0), (1.0, 2.0, 1.0), (1.0, 0.0, -0.5)]:
        with pytest.raises(TVParameterError):
            check_params(*bad)


def test_dominating_mechanism_has_the_right_parameters():
    for eps, delta, eta in [(1.0, 0.0, 0.3), (0.5, 1e-3, 0.1), (2.0, 0.1, 0.5)]:
        p0, p1 = dominating_mechanism(eps, delta, eta)
        assert math.isclose(sum(p0), 1.0) and math.isclose(sum(p1), 1.0)
        assert math.isclose(0.5 * sum(abs(a - b) for a, b in zip(p0, p1)), eta, rel_tol=1e-12)
        dp_delta = sum(max(0.0, a - math.exp(eps) * b) for a, b in zip(p0, p1))
        assert math.isclose(dp_delta, delta, abs_tol=1e-15)


@pytest.mark.parametrize("eps,delta,eta", [(1.0, 0.0, 0.3), (0.5, 1e-3, 0.1), (2.0, 0.1, 0.5), (1.0, 0.0, None)])
def test_profile_closed_form_equals_vertex_form(eps, delta, eta):
    for e in np.linspace(0, 3, 31):
        a, b = region_delta(eps, delta, eta, e), region_delta_from_vertices(eps, delta, eta, e)
        assert a >= b - 1e-15 and math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-15)
    assert math.isclose(region_delta(eps, delta, eta, 0.0), check_params(eps, delta, eta).eta, rel_tol=1e-12)


def test_tradeoff_matches_vertices():
    eps, delta, eta = 1.0, 1e-2, 0.3
    verts = np.array(region_vertices(eps, delta, eta))
    for t in np.linspace(0, 1, 51):
        assert math.isclose(region_tradeoff(eps, delta, eta, t), np.interp(t, verts[:, 0], verts[:, 1]), abs_tol=1e-12)


# --- subsampling -------------------------------------------------------------------


def test_subsampling_identity_and_formula():
    assert amplify_tv(1.0, 1e-5, 0.3, 1.0) == (1.0, 1e-5, 0.3)
    eps, delta, eta = amplify_tv(1.0, 1e-5, 0.3, 0.1)
    assert math.isclose(eps, math.log1p(0.1 * math.expm1(1.0)), rel_tol=1e-14) and eps >= math.log1p(0.1 * math.expm1(1.0))
    assert math.isclose(delta, 1e-6, rel_tol=1e-14) and math.isclose(eta, 0.03, rel_tol=1e-14)
    assert amplify_eta(0.4, 0.25) == pytest.approx(0.1)
    assert sampling_rate(10, 100) >= 0.1
    for bad in (0.0, -0.1, 1.5, float("nan")):
        with pytest.raises(TVParameterError):
            amplify_tv(1.0, 0.0, 0.3, bad)
    with pytest.raises(TVParameterError):
        sampling_rate(0, 10)


@pytest.mark.parametrize("eps,delta,eta,p", [(1.0, 0.0, 0.3, 0.1), (2.0, 1e-3, 0.6, 0.37), (0.5, 0.01, 0.2, 0.9)])
def test_subsampled_dominating_mechanism_is_tight(eps, delta, eta, p):
    # Appendix C: M(D) ~ P0 if the record is sampled, else P1; mixtures (48)-(50)
    p0, p1 = (np.array(v) for v in dominating_mechanism(eps, delta, eta))
    target = amplify_tv(eps, delta, eta, p)
    for q0, q1 in [(p * p0 + (1 - p) * p1, p1), (p * p1 + (1 - p) * p0, p0)]:
        finite = (q0 > 0) & (q1 > 0)
        eps_hat = float(np.max(np.log(q0[finite] / q1[finite])))
        tv_hat = 0.5 * float(np.abs(q0 - q1).sum())
        delta_hat = float(np.clip(q0 - math.exp(target.epsilon) * q1, 0, None).sum())
        assert math.isclose(eps_hat, target.epsilon, rel_tol=1e-9)
        assert math.isclose(tv_hat, target.eta, rel_tol=1e-9)
        assert math.isclose(delta_hat, target.delta, rel_tol=1e-9, abs_tol=1e-15)


def test_group_privacy_tv():
    assert group_privacy_tv(1.0, 0.0, 0.3, 0) == (0.0, 0.0, 0.0)
    eps, delta, eta = group_privacy_tv(0.5, 1e-4, 0.1, 3)
    assert eps == pytest.approx(1.5) and eta == pytest.approx(0.3)
    assert delta == pytest.approx(1e-4 * (1 + math.e**0.5 + math.e), rel=1e-12)


# --- erasure -------------------------------------------------------------------------


def test_erasure_params():
    assert erase_params(1.0, 1e-3, 0.3, 0.0) == (1.0, 1e-3, 0.3)
    eps, delta, eta = erase_params(1.0, 1e-3, 0.3, 0.25)
    assert eps == 1.0 and delta == pytest.approx(0.75e-3) and eta == pytest.approx(0.225)
    with pytest.raises(TVParameterError):
        erase_params(1.0, 0.0, 0.3, 1.5)


def test_amplify_large_epsilon():
    # e^eps used to overflow for eps above ~709
    eps, delta, eta = amplify_tv(800.0, 0.0, 0.4, 0.5)
    assert eps >= 800.0 + math.log(0.5) and eps == pytest.approx(800.0 + math.log(0.5), rel=1e-15)
    assert delta == 0.0 and eta == pytest.approx(0.2)


def test_group_privacy_large_epsilon():
    # e^{d eps} used to overflow
    eps, delta, eta = group_privacy_tv(400.0, 1e-300, 0.5, 2)
    assert eps >= 800.0
    # delta (e^{2 eps} - 1) / (e^eps - 1) = delta (e^eps + 1), computed in log space
    want = math.exp(math.log(1e-300) + 400.0)
    assert delta >= want and delta == pytest.approx(want, rel=1e-12)


def test_pure_dp_never_reports_epsilon_zero_for_infinite_epsilon():
    # check_params encodes eps = inf as (0, eta, eta); pure-DP maps used to drop delta and claim eps = 0
    from opendp.extras.tv import amplify_without_replacement_tv

    population_map = amplify_without_replacement_tv(lambda d: (math.inf, 0.4), 100, 10)
    eps, eta = population_map(1)
    assert eps == math.inf and eta == pytest.approx(0.04)
    eps, eta = population_map(3)
    assert eps == math.inf and eta == pytest.approx(0.12)
    # a finite pure guarantee is unchanged
    eps, eta = amplify_without_replacement_tv(lambda d: (1.0, 0.3), 100, 10)(1)
    assert 0.0 < eps < 1.0 and eta == pytest.approx(0.03)
