"""DP-SGD accounting (Section VI-D) and the Opacus adapter."""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

from opendp.extras.tv import OpacusTVAccountant, amplify_tv, dpsgd_tv_profile, gdp_delta, gdp_tv  # noqa: E402
from tv_oracles import gdp_delta_mp  # noqa: E402


def test_gdp_delta_matches_mpmath():
    for mu in (0.1, 0.77, 2.0, 5.0):
        for eps in (0.0, 0.5, 2.0, 10.0, 40.0):
            ref = float(gdp_delta_mp(mu, eps))
            got = gdp_delta(mu, eps)
            assert got >= ref
            assert math.isclose(got, ref, rel_tol=1e-9, abs_tol=1e-300)
    # gdp_delta pads for its float error, so it may sit slightly above gdp_tv
    assert math.isclose(gdp_delta(1.3, 0.0), gdp_tv(1.3), rel_tol=1e-11)


def test_one_step_matches_subsampled_gaussian():
    sigma, q = 1.3, 256 / 60000
    profile = dpsgd_tv_profile(sigma, q, 1)
    eta = q * (2 * (0.5 * math.erfc(-1 / (2 * sigma) / math.sqrt(2))) - 1)
    assert math.isclose(profile.tv(), eta, rel_tol=1e-9)
    for i, eps in enumerate(profile.eps_grid[::10]):
        delta = min(gdp_delta(1 / sigma, float(eps)), gdp_tv(1 / sigma))
        triple = amplify_tv(float(eps), delta, gdp_tv(1 / sigma), q)
        assert profile.delta(triple.epsilon) <= triple.delta * (1 + 1e-9) + 1e-300


@pytest.mark.skipif(os.environ.get("TV_FAST") == "1", reason="slow case: runs nightly")
def test_paper_setup_beats_kairouz():
    n, batch, epochs, sigma = 60_000, 256, 15, 1.3
    q, steps = batch / n, int(epochs * n / batch)
    grid = np.round(np.arange(0.5, 3.4 + 1e-9, 0.1), 10)
    tv_aware = dpsgd_tv_profile(sigma, q, steps, eps_grid=grid)
    dp_only = dpsgd_tv_profile(sigma, q, steps, eps_grid=grid, use_tv=False)
    for eps in np.linspace(0.5, 3.4, 30):
        assert tv_aware.delta(eps) < dp_only.delta(eps)
    assert tv_aware.tv() < dp_only.tv()


def test_opacus_adapter_matches_direct_call():
    sigma, q, steps = 1.1, 0.01, 300
    acct = OpacusTVAccountant()
    for _ in range(steps):
        acct.step(noise_multiplier=sigma, sample_rate=q)
    assert len(acct) == steps
    direct = dpsgd_tv_profile(sigma, q, steps)
    assert acct.get_epsilon(1e-5) == direct.epsilon(1e-5)
    assert acct.get_tv() == direct.tv()
    eps = direct.epsilon(1e-5)
    assert direct.delta(eps) <= 1e-5


def test_opacus_adapter_mixed_history_is_sound():
    acct = OpacusTVAccountant(eps_grid=[0.0, 0.5, 1.0, 2.0])
    for _ in range(50):
        acct.step(noise_multiplier=1.0, sample_rate=0.02)
    for _ in range(50):
        acct.step(noise_multiplier=2.0, sample_rate=0.02)
    loud = dpsgd_tv_profile(1.0, 0.02, 100, eps_grid=[0.0, 0.5, 1.0, 2.0])
    assert acct.get_epsilon(1e-4) <= loud.epsilon(1e-4)
