"""TV-aware accounting for noisy SGD (Section VI-D). Accounting only: no trainer."""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

from opendp.extras.tv._accountant import TVAccountant
from opendp.extras.tv._calculators import gdp_tv
from opendp.extras.tv._numerics import ULP, TVParameterError, check_nonneg, check_unit, log_phi, up
from opendp.extras.tv._subsample import amplify_tv

__all__ = ["gdp_delta", "DPSGDProfile", "dpsgd_tv_profile", "OpacusTVAccountant"]


def gdp_delta(mu: float, epsilon: float) -> float:
    r"""Privacy profile of :math:`\mu`-GDP (Dong et al., Corollary 2.13), rounded up:

    :math:`\delta(\epsilon) = \Phi(-\epsilon/\mu + \mu/2) - e^\epsilon \Phi(-\epsilon/\mu - \mu/2)`.
    Computed in log space, so large epsilon neither overflows nor cancels to a negative value.
    """
    mu, epsilon = check_nonneg("mu", mu), check_nonneg("epsilon", epsilon)
    if mu == 0.0:
        return 0.0
    if math.isinf(mu):
        return 1.0
    ratio, half = epsilon / mu, mu / 2.0
    x_a, x_b = -ratio + half, -ratio - half
    log_a = log_phi(x_a)
    log_b = epsilon + log_phi(x_b)
    if log_a == -math.inf:
        return 0.0
    # The result is a difference of two close terms, so bound the absolute error of
    # each log term and take the worst case. Rounding x by dx moves log Phi(x) by at most
    # (|x| + 1) dx, since d/dx log Phi(x) = phi(x)/Phi(x) <= |x| + 1; log_ndtr itself is
    # accurate to a few ulps of its value.
    dx = 4 * ULP * (ratio + half)
    err_a = 8 * ULP * abs(log_a) + (abs(x_a) + 1.0) * dx
    err_b = 8 * ULP * abs(log_b) + (abs(x_b) + 1.0) * dx + 2 * ULP * epsilon
    gap_low = (log_b - log_a) - (err_a + err_b) - 2 * ULP * abs(log_b - log_a)
    value = math.exp(log_a + err_a) * -math.expm1(min(0.0, gap_low))
    return min(1.0, up(value * (1.0 + 1e-12), 2))


class DPSGDProfile:
    """Composed privacy of noisy SGD as the intersection of TV-aware regions.

    ``accountants[i]`` composes the amplified triple at ``eps_grid[i]``. Every
    one is a valid bound, so the profile is their pointwise minimum.
    """

    def __init__(self, accountants: Sequence[TVAccountant], eps_grid: np.ndarray, triples):
        self.accountants = list(accountants)
        self.eps_grid = np.asarray(eps_grid, dtype=float)
        self.triples = list(triples)

    def delta(self, epsilon):
        """Upper bound on delta(epsilon) (minimum over grid points)."""
        if np.ndim(epsilon) == 0:
            return min(a.delta(float(epsilon)) for a in self.accountants)
        return np.array([self.delta(float(e)) for e in np.asarray(epsilon).ravel()])

    def epsilon(self, delta: float) -> float:
        """Smallest epsilon with delta(epsilon) <= ``delta``: the minimum of each accountant's answer."""
        delta = check_unit("delta", delta)
        best = math.inf
        for acct in self.accountants:
            # epsilon_j >= best whenever delta_j(best) > delta, so skip the bisection
            if best < math.inf and acct.delta(best) > delta:
                continue
            best = min(best, acct.epsilon(delta))
        return best

    def tv(self) -> float:
        """Composed TV: a bound on the membership-inference advantage (TPR - FPR) of any attack."""
        return min(a.tv() for a in self.accountants)

    def privacy_profile(self):
        """Wrap as an OpenDP ``PrivacyProfile`` (needs the compiled OpenDP library)."""
        import opendp.prelude as dp

        return dp.new_privacy_profile(lambda eps: float(self.delta(eps)))


def dpsgd_tv_profile(
    noise_multiplier: float,
    sample_rate: float,
    steps: int,
    eps_grid: Optional[Sequence[float]] = None,
    sensitivity: float = 1.0,
    use_tv: bool = True,
) -> DPSGDProfile:
    r"""TV-aware privacy of noisy SGD with Gaussian noise and fixed-size subsampling.

    1. Each step is :math:`\mu`-GDP with :math:`\mu = 1/\sigma` (sensitivity = clipping norm).
       At each grid epsilon it is :math:`(\epsilon, \delta_\mu(\epsilon), 2\Phi(\mu/2) - 1)`.
    2. Each triple is amplified by Proposition 1 with rate p = batch / n.
    3. All steps are composed by the accountant, once per grid point; the
       profile takes the minimum delta at each epsilon.

    Proposition 1 covers uniform sampling *without replacement* of a fixed
    batch size, with substitution neighbors. It does not cover Poisson
    sampling (Opacus's default), which needs a separate proof.

    :param noise_multiplier: sigma, the noise standard deviation divided by the clipping norm.
    :param sample_rate: batch_size / dataset_size.
    :param steps: number of noisy SGD steps.
    :param eps_grid: epsilons at which to evaluate the per-step GDP profile.
        Default 0 to 10 in steps of 0.1.
    :param sensitivity: sensitivity of the clipped-gradient sum, in clipping norms,
        so mu = sensitivity / sigma. The default 1 (the paper's setup) holds when a
        neighbor replaces one record by a null record contributing a zero gradient.
        Swapping one record for an arbitrary other one moves the sum by up to two
        clipping norms: pass ``sensitivity=2`` for that adjacency.
    :param use_tv: set False to drop the TV information (eta at its maximum),
        which gives Kairouz et al.'s (epsilon, delta)-only bound for comparison.
    """
    sigma = check_nonneg("noise_multiplier", noise_multiplier)
    if sigma == 0.0:
        raise TVParameterError("noise_multiplier must be positive")
    if isinstance(steps, bool) or int(steps) != steps or steps < 1:
        raise TVParameterError("steps must be a positive integer")
    grid = np.round(np.arange(0.0, 10.0 + 1e-9, 0.1), 10) if eps_grid is None else np.asarray(eps_grid, float)
    mu = up(check_nonneg("sensitivity", sensitivity) / sigma)
    eta = gdp_tv(mu)
    accountants, triples = [], []
    for eps in grid:
        delta = min(gdp_delta(mu, float(eps)), eta)
        triple = amplify_tv(float(eps), delta, max(eta, delta) if use_tv else None, sample_rate)
        triples.append(triple)
        accountants.append(TVAccountant().add(*triple, count=int(steps)))
    return DPSGDProfile(accountants, grid, triples)


class OpacusTVAccountant:
    """Adapter with Opacus's accountant interface (``step``, ``get_epsilon``).

    Each ``step(noise_multiplier=..., sample_rate=...)`` records one noisy SGD
    step. ``get_epsilon(delta)`` returns the same value as
    ``dpsgd_tv_profile(...).epsilon(delta)`` for the recorded history.

    The analysis assumes fixed-size sampling without replacement (see
    :func:`dpsgd_tv_profile`); Opacus's Poisson sampler is not covered.
    """

    mechanism = "tv"

    def __init__(self, eps_grid: Optional[Sequence[float]] = None):
        self.history: list[tuple[float, float, int]] = []
        self.eps_grid = eps_grid

    def step(self, *, noise_multiplier: float, sample_rate: float) -> None:
        if self.history and self.history[-1][:2] == (noise_multiplier, sample_rate):
            nm, sr, n = self.history.pop()
            self.history.append((nm, sr, n + 1))
        else:
            self.history.append((noise_multiplier, sample_rate, 1))

    def __len__(self) -> int:
        return sum(n for _, _, n in self.history)

    def _profile(self) -> DPSGDProfile:
        if not self.history:
            raise TVParameterError("no steps recorded")
        if len(self.history) == 1:
            nm, sr, n = self.history[0]
            return dpsgd_tv_profile(nm, sr, n, self.eps_grid)
        # mixed histories: compose every phase in one accountant per grid point
        grid = np.round(np.arange(0.0, 10.0 + 1e-9, 0.1), 10) if self.eps_grid is None else np.asarray(self.eps_grid)
        accountants, triples = [], []
        for eps in grid:
            acct = TVAccountant()
            for nm, sr, n in self.history:
                mu = up(1.0 / nm)
                eta = gdp_tv(mu)
                delta = min(gdp_delta(mu, float(eps)), eta)
                triple = amplify_tv(float(eps), delta, max(eta, delta), sr)
                acct.add(*triple, count=n)
                triples.append(triple)
            accountants.append(acct)
        return DPSGDProfile(accountants, grid, triples)

    def get_epsilon(self, delta: float, **kwargs) -> float:
        return self._profile().epsilon(delta)

    def get_tv(self) -> float:
        """Membership-inference advantage bound for the recorded history."""
        return self._profile().tv()
