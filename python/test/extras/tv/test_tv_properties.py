"""Property-based tests of the accountant (Hypothesis).

The example count defaults to 10,000 (the design's target). Set
``TV_HYPOTHESIS_EXAMPLES`` to run fewer, for example during development.
"""

import math
import os
import random
import sys

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

sys.path.insert(0, os.path.dirname(__file__))

from opendp.extras.tv import TVAccountant, max_tv  # noqa: E402
from tv_oracles import brute_force_delta  # noqa: E402

EXAMPLES = int(os.environ.get("TV_HYPOTHESIS_EXAMPLES", "10000"))
SETTINGS = settings(max_examples=EXAMPLES, deadline=None, suppress_health_check=[HealthCheck.too_slow])
EPS_PRIMES = np.array([0.0, 0.05, 0.3, 0.7, 1.0, 1.5, 2.5, 4.0, 7.0])


@st.composite
def triples(draw):
    eps = draw(st.floats(0.01, 3.0))
    delta = draw(st.sampled_from([0.0, 0.0, 1e-9, 1e-4, 0.02]))
    frac = draw(st.floats(0.0, 1.0))
    eta = delta + frac * (max_tv(eps, delta) - delta)
    return eps, delta, min(eta, max_tv(eps, delta))


@st.composite
def mechanism_lists(draw, max_size=6):
    base = draw(st.lists(triples(), min_size=1, max_size=3))
    counts = draw(st.lists(st.integers(1, 4), min_size=len(base), max_size=len(base)))
    out = []
    for t, c in zip(base, counts):
        out += [t] * c
    return out[:max_size] if len(out) > max_size else out


def profile(triples_, **kw):
    return TVAccountant(**kw).extend(triples_).delta(EPS_PRIMES)


@SETTINGS
@given(mechanism_lists())
def test_profile_is_a_valid_nonincreasing_curve_with_tv_at_zero(mechs):
    acct = TVAccountant().extend(mechs)
    d = acct.delta(EPS_PRIMES)
    assert np.all((0.0 <= d) & (d <= 1.0))
    assert np.all(np.diff(d) <= 1e-14)
    assert acct.tv() == d[0]


@SETTINGS
@given(mechanism_lists(), st.integers(0, 5), st.sampled_from(["epsilon", "delta", "eta"]), st.floats(1.0001, 1.5))
def test_monotone_in_every_parameter(mechs, idx, which, factor):
    idx %= len(mechs)
    eps, delta, eta = mechs[idx]
    if which == "epsilon":
        bigger = (eps * factor, delta, eta)
    elif which == "delta":
        new_delta = min(eta, max(delta * factor, delta + 1e-6))
        bigger = (eps, new_delta, eta)
    else:
        bigger = (eps, delta, min(max_tv(eps, delta), eta * factor + 1e-6))
    changed = list(mechs)
    changed[idx] = bigger
    # compare on a shared lattice: the automatic grid depends on all epsilons, so
    # two automatic grids round the other mechanisms differently
    grid = 2.0**-6
    assert np.all(profile(changed, grid=grid) >= profile(mechs, grid=grid) * (1 - 1e-12) - 1e-15)


@SETTINGS
@given(mechanism_lists(), st.randoms(use_true_random=False))
def test_order_invariant_and_associative(mechs, rnd):
    reference = profile(mechs)
    shuffled = list(mechs)
    rnd.shuffle(shuffled)
    assert np.allclose(profile(shuffled), reference, rtol=1e-12, atol=1e-15)
    cut = rnd.randint(0, len(mechs))
    chunked = TVAccountant().extend(mechs[:cut]).extend(mechs[cut:]).delta(EPS_PRIMES)
    assert np.allclose(chunked, reference, rtol=1e-12, atol=1e-15)


@SETTINGS
@given(mechanism_lists(max_size=5), st.floats(0.03, 0.5))
def test_finer_grid_is_never_larger(mechs, grid):
    # grids below 0.03 give lattices of thousands of points: same property, ~100x the runtime
    coarse = profile(mechs, grid=grid)
    fine = profile(mechs, grid=grid / 2)
    assert np.all(fine <= coarse * (1 + 1e-12) + 1e-15)


@settings(max_examples=max(20, EXAMPLES // 50), deadline=None)
@given(mechanism_lists(max_size=4), st.floats(0.01, 0.5))
def test_gridded_profile_never_below_exact(mechs, grid):
    """Rounding epsilons up to a grid keeps the bound valid (checked against 100-digit brute force)."""
    for g in (None, grid, grid / 2):
        acct = TVAccountant(grid=g).extend(mechs)
        for e in (0.0, 0.4, 1.3):
            exact = float(brute_force_delta(mechs, e))
            assert acct.delta(e) >= exact * (1 - 1e-12) - 1e-300


def test_seeded_mixed_lists_against_brute_force():
    rng = random.Random(7)
    for _ in range(25):
        mechs = []
        for _ in range(rng.randint(1, 4)):
            eps = rng.choice([0.25, 0.5, 1.0, 0.75])
            delta = rng.choice([0.0, 1e-4])
            mechs.append((eps, delta, delta + rng.random() * (max_tv(eps, delta) - delta)))
        acct = TVAccountant().extend(mechs)
        for e in (0.0, 0.25, 1.0, 2.0):
            exact = float(brute_force_delta(mechs, e))
            assert acct.delta(e) >= exact * (1 - 1e-15)
            assert math.isclose(acct.delta(e), exact, rel_tol=1e-9, abs_tol=1e-300)
