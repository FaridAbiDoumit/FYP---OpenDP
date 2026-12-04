"""Statistical audits: run the samplers and check that no claimed bound is beaten.

Audits give lower bounds on leakage, so they catch soundness bugs (under-estimates), not looseness.
Each audit has false-alarm probability about 1e-6, with fixed seeds.

These run nightly: set ``TV_NIGHTLY=1`` to enable them.
"""

import math
import os

import numpy as np
import pytest
from scipy import stats

from opendp.extras.tv import (
    TVAccountant,
    dominating_mechanism,
    dpsgd_tv_profile,
    gaussian_tv,
    laplace_tv,
    randomized_response_tv,
    rr_erasure_probs,
    sample_rr_erasure,
    sample_staircase,
    staircase_tv,
)

pytestmark = pytest.mark.skipif(os.environ.get("TV_NIGHTLY") != "1", reason="nightly audit; set TV_NIGHTLY=1")

N = 10**6
ALPHA = 1e-6  # false-alarm probability per audit
Z3 = 3.0


def cp_bounds(k, n, alpha=ALPHA):
    """Two-sided Clopper-Pearson interval at level 1 - alpha."""
    lo = 0.0 if k == 0 else stats.beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - alpha / 2, k + 1, n - k)
    return lo, hi


def audit_tv(in_a0, in_a1, claimed, exact_formula=True):
    """in_a0, in_a1: boolean samples of the fixed optimal event A under D0 and D1."""
    k0, k1 = int(in_a0.sum()), int(in_a1.sum())
    lo0, _ = cp_bounds(k0, len(in_a0), ALPHA / 2)
    _, hi1 = cp_bounds(k1, len(in_a1), ALPHA / 2)
    lower = lo0 - hi1
    assert claimed >= lower, f"claimed eta {claimed} below lower confidence bound {lower}"
    if exact_formula:
        p0, p1 = k0 / len(in_a0), k1 / len(in_a1)
        se = math.sqrt(p0 * (1 - p0) / len(in_a0) + p1 * (1 - p1) / len(in_a1))
        assert abs((p0 - p1) - claimed) <= Z3 * se + 1e-12, (p0 - p1, claimed, se)


# --- TV estimation -----------------------------------------------------------


@pytest.mark.parametrize("scale", [0.5, 1.0, 4.0])
def test_laplace_tv_audit(scale):
    rng = np.random.default_rng(1)
    x0, x1 = rng.laplace(0, scale, N), rng.laplace(1, scale, N)
    audit_tv(x0 < 0.5, x1 < 0.5, laplace_tv(scale))


@pytest.mark.parametrize("scale", [0.5, 1.0, 4.0])
def test_gaussian_tv_audit(scale):
    rng = np.random.default_rng(2)
    x0, x1 = rng.normal(0, scale, N), rng.normal(1, scale, N)
    audit_tv(x0 < 0.5, x1 < 0.5, gaussian_tv(scale))


@pytest.mark.parametrize("eps,gamma", [(1.0, 0.0139), (1.0, 0.5), (0.5, 0.8)])
def test_staircase_tv_audit(eps, gamma):
    rng = np.random.default_rng(3)
    x0 = sample_staircase(eps, gamma, size=N, rng=rng)
    x1 = 1.0 + sample_staircase(eps, gamma, size=N, rng=rng)
    audit_tv(x0 < 0.5, x1 < 0.5, staircase_tv(eps, gamma))


@pytest.mark.parametrize("prob,k", [(0.75, 2), (0.6, 4), (0.9, 10)])
def test_randomized_response_tv_audit(prob, k):
    rng = np.random.default_rng(4)

    def rr(truth):
        honest = rng.random(N) < prob
        lies = rng.integers(0, k - 1, N)
        lies = np.where(lies >= truth, lies + 1, lies)
        return np.where(honest, truth, lies)

    y0, y1 = rr(0), rr(1)
    # optimal event: outputs more likely under D0, i.e. the category 0
    audit_tv(y0 == 0, y1 == 0, randomized_response_tv(prob, k))


def test_opendp_samplers_tv_audit():
    """The compiled library's discrete Laplace and RR samplers against the TV maps."""
    dp = pytest.importorskip("opendp.prelude")
    try:
        dp.enable_features("contrib")
    except Exception:  # pragma: no cover
        pytest.skip("OpenDP library not available")
    if not hasattr(dp.c, "make_with_tv"):
        pytest.skip("Rust port not built")
    n = 2 * 10**5
    space = dp.vector_domain(dp.atom_domain(T=int), size=n), dp.l1_distance(T=int)
    meas = dp.m.make_laplace(*space, scale=3.0, MO="WithTV<MaxDivergence>")
    _, eta = meas.map(1)
    y0, y1 = np.array(meas([0] * n)), np.array(meas([1] * n))
    audit_tv(y0 <= 0, y1 <= 0, eta, exact_formula=False)
    rr = dp.m.make_randomized_response_bool_tv(0.7)
    _, eta = rr.map(1)
    b0 = np.array([rr(False) for _ in range(n)])
    b1 = np.array([rr(True) for _ in range(n)])
    audit_tv(~b0, ~b1, eta)


# --- region audit --------------------------------------------------------------


@pytest.mark.parametrize("k", [1, 5])
def test_laplace_region_audit(k):
    rng = np.random.default_rng(5)
    scale = 1.0
    x0 = rng.laplace(0, scale, (N, k))
    x1 = rng.laplace(1, scale, (N, k))
    # (|x - 1| - |x|) / b, written so its atoms are exact: float rounding of |x - 1| - |x|
    # differs between loc=0 and loc=1 samples and would let the test see sampler bits
    loss = lambda x: (np.clip(1.0 - 2.0 * x, -1.0, 1.0) / scale).sum(axis=1)  # noqa: E731
    l0, l1 = loss(x0), loss(x1)
    acct = TVAccountant().add(1.0 / scale, 0.0, laplace_tv(scale), count=k)
    alpha = ALPHA / 50
    for tau in np.quantile(l0, np.linspace(0.01, 0.99, 50)):
        # reject H0 when the loss is at most tau
        t1_lo, t1_hi = cp_bounds(int((l0 <= tau).sum()), N, alpha / 2)
        _, t2_hi = cp_bounds(int((l1 > tau).sum()), N, alpha / 2)
        assert t2_hi >= float(acct.tradeoff(t1_hi)) - 1e-12, (tau, t1_hi, t2_hi)


# --- samplers ------------------------------------------------------------------------


def test_rr_erasure_sampler_frequencies():
    rng = np.random.default_rng(6)
    eps, eta = 1.0, 0.3
    out = sample_rr_erasure(np.ones(N, dtype=bool), eps, eta, rng=rng)
    counts = [int(np.sum(out == True)), int(np.sum(out == False)), int(np.sum(out == None))]  # noqa: E711, E712
    expected = np.array(rr_erasure_probs(eps, eta)) * N
    assert stats.chisquare(counts, expected).pvalue > 1e-6


def test_opendp_rr_erasure_frequencies():
    dp = pytest.importorskip("opendp.prelude")
    dp.enable_features("contrib")
    if not hasattr(dp.m, "make_randomized_response_erasure"):
        pytest.skip("Rust port not built")
    m = dp.m.make_randomized_response_erasure(1.0, 0.3)
    n = 10**5
    out = [m(True) for _ in range(n)]
    counts = [out.count(True), out.count(False), out.count(None)]
    expected = np.array(rr_erasure_probs(1.0, 0.3)) * n
    assert stats.chisquare(counts, expected).pvalue > 1e-6


# --- subsampling ---------------------------------------------------------------------


def test_subsampling_real_samples():
    rng = np.random.default_rng(7)
    population, sample, trials = 50, 10, N
    p = sample / population
    eps, eta = 1.0, 0.3
    # with delta = 0 the dominating mechanism lives on its three finite-loss outcomes
    p0, p1 = (np.array(v)[1:4] for v in dominating_mechanism(eps, 0.0, eta))
    # D0 contains the special record at index 0; D1 replaced it. M(S) ~ P0 if the record is in S, else P1.
    in_sample = np.array([0 in rng.choice(population, sample, replace=False) for _ in range(trials // 20)])
    trials = len(in_sample)
    u = rng.random(trials)
    out0 = np.where(in_sample, np.searchsorted(np.cumsum(p0), u), np.searchsorted(np.cumsum(p1), u))
    out1 = np.searchsorted(np.cumsum(p1), rng.random(trials))
    # optimal event: the outcome favored by P0 (loss +eps)
    a0, a1 = out0 == 0, out1 == 0
    f0, f1 = a0.mean(), a1.mean()
    se = math.sqrt(f0 * (1 - f0) / trials + f1 * (1 - f1) / trials)
    assert abs((f0 - f1) - p * eta) <= Z3 * se


# --- membership inference, end to end ------------------------------------------------


def _train_dpsgd(rng, x, y, canary_mask, sigma, batch, steps, lr, clip):
    """Vectorized DP-SGD logistic regression over R runs. x: (R, n, d); canary_mask zeroes the canary's gradient."""
    runs, n, d = x.shape
    w = np.zeros((runs, d))
    for _ in range(steps):
        idx = np.argsort(rng.random((runs, n)), axis=1)[:, :batch]  # fixed-size, without replacement
        xb = np.take_along_axis(x, idx[:, :, None], axis=1)
        yb = np.take_along_axis(y, idx, axis=1)
        mb = np.take_along_axis(canary_mask, idx, axis=1)
        p = 1 / (1 + np.exp(-(xb * w[:, None, :]).sum(-1)))
        g = (p - yb)[:, :, None] * xb * mb[:, :, None]
        norms = np.linalg.norm(g, axis=-1, keepdims=True)
        g = g / np.maximum(1.0, norms / clip)
        noisy = g.sum(axis=1) + rng.normal(0, sigma * clip, (runs, d))
        w -= lr * noisy / batch
    return w


def test_membership_inference_advantage_below_eta():
    rng = np.random.default_rng(8)
    runs, n, d = 2000, 1000, 5
    sigma, batch, epochs, lr, clip = 1.0, 100, 2, 0.5, 1.0
    steps = epochs * n // batch
    base_x = rng.normal(size=(n, d))
    base_y = (base_x[:, 0] + 0.5 * rng.normal(size=n) > 0).astype(float)
    canary_x, canary_y = np.full(d, 3.0), 0.0  # an outlier with an unusual label
    x = np.repeat(base_x[None], runs, axis=0)
    y = np.repeat(base_y[None], runs, axis=0)
    x[:, 0], y[:, 0] = canary_x, canary_y
    member = rng.random(runs) < 0.5
    # zero-out adjacency: non-member runs replace the canary by a null record
    mask = np.ones((runs, n))
    mask[~member, 0] = 0.0
    w = _train_dpsgd(rng, x, y, mask, sigma, batch, steps, lr, clip)
    logit = w @ canary_x
    loss = np.logaddexp(0.0, logit)  # logistic loss of the canary, whose label is 0
    half = runs // 2
    # choose the threshold on one half, evaluate on the other
    cands = np.quantile(loss[:half], np.linspace(0.01, 0.99, 99))
    adv = [np.mean(loss[:half][member[:half]] < c) - np.mean(loss[:half][~member[:half]] < c) for c in cands]
    c = cands[int(np.argmax(adv))]
    ev_m, ev_n = member[half:], ~member[half:]
    tp, fp = int(np.sum(loss[half:][ev_m] < c)), int(np.sum(loss[half:][ev_n] < c))
    tpr_lo, _ = cp_bounds(tp, int(ev_m.sum()), ALPHA / 2)
    _, fpr_hi = cp_bounds(fp, int(ev_n.sum()), ALPHA / 2)
    advantage_lower = tpr_lo - fpr_hi
    eta = dpsgd_tv_profile(sigma, batch / n, steps).tv()
    assert advantage_lower <= eta, (advantage_lower, eta)
