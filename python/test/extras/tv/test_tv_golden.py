"""Frozen golden corpus: the Python prototype and the Rust port agree to 1e-12 relative."""

import json
import math
import os

import pytest

from opendp.extras.tv import TVAccountant

GOLDEN = os.path.join(os.path.dirname(__file__), "tv_golden.json")


def load_cases():
    with open(GOLDEN) as f:
        return json.load(f)["cases"]


def rel(a, b):
    return 0.0 if a == b else abs(a - b) / max(abs(a), abs(b))


def test_python_matches_golden():
    """All 1000 cases; the fast per-pull-request run (TV_FAST=1) checks the first 200."""
    cases = load_cases()
    for case in cases[:200] if os.environ.get("TV_FAST") == "1" else cases:
        acct = TVAccountant().extend(case["triples"])
        for e, want in zip(case["eps_primes"], case["deltas"]):
            assert rel(float(acct.delta(e)), want) < 1e-12, (case, e)


def _rust():
    try:
        import opendp.prelude as dp

        dp.enable_features("contrib")
    except Exception:  # pragma: no cover
        pytest.skip("OpenDP library not available")
    from opendp._lib import lib

    if lib is None:
        pytest.skip("OpenDP library not loaded (headless)")
    if not hasattr(dp.c, "tv_composition_delta"):
        pytest.skip("Rust port not built")
    return dp


def test_rust_matches_golden():
    """The first TV_GOLDEN_RUST_CASES cases (default 50): a debug build is slow; CI on a release build can run all 1000."""
    dp = _rust()
    worst = 0.0
    limit = int(os.environ.get("TV_GOLDEN_RUST_CASES", "50"))
    for case in load_cases()[:limit]:
        eps, deltas, etas = (list(col) for col in zip(*case["triples"]))
        for e, want in zip(case["eps_primes"], case["deltas"]):
            got = dp.c.tv_composition_delta(eps, deltas, etas, e)
            worst = max(worst, rel(got, want))
            assert rel(got, want) < 1e-12 or (want < 1e-290 and got < 1e-290), (case, e, got, want)
    assert math.isfinite(worst)
