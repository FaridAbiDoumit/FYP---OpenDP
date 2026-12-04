"""Total-variation calculators for common mechanisms.

Two families are provided:

* **Continuous** formulas from the paper (Section VI): :func:`laplace_tv`,
  :func:`gaussian_tv`, :func:`gdp_tv`, :func:`staircase_tv`. These are exact
  for the idealized real-valued mechanisms and are what the accountant and the
  DP-SGD analysis use.
* **Discrete** bounds for the samplers OpenDP actually runs:
  :func:`discrete_laplace_tv` and :func:`discrete_gaussian_tv`.
  OpenDP's ``make_laplace`` and ``make_gaussian`` add *discrete* noise on a
  lattice. At odd lattice shifts the discrete TV is strictly larger than the
  continuous formula (for a unit shift, tanh(1/2t) > 1 - exp(-1/2t)), so the
  continuous formulas would under-report leakage there.

Every function rounds its result up.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Union

from opendp.extras.tv._numerics import (
    TVParameterError,
    check_nonneg,
    erf_up,
    neg_expm1_up,
    tanh_half,
    up,
)

__all__ = [
    "laplace_tv",
    "gaussian_tv",
    "gdp_tv",
    "discrete_laplace_tv",
    "discrete_gaussian_tv",
    "randomized_response_bool_tv",
    "randomized_response_tv",
    "staircase_a",
    "staircase_abs_cdf",
    "staircase_tv",
    "staircase_tv_paper",
    "staircase_gamma",
    "sample_staircase",
]

Number = Union[int, float, Fraction]


# --- continuous mechanisms (paper Section VI) ---------------------------------


def laplace_tv(scale: float, d_in: float = 1.0) -> float:
    r"""TV of the continuous Laplace mechanism: :math:`1 - e^{-d_{in} / 2b}`.

    >>> from opendp.extras.tv import laplace_tv
    >>> round(laplace_tv(scale=1.0), 6)  # epsilon = 1
    0.393469
    """
    scale, d_in = check_nonneg("scale", scale), check_nonneg("d_in", d_in)
    if d_in == 0.0:
        return 0.0
    if scale == 0.0:
        return 1.0
    return neg_expm1_up(up(d_in / (2.0 * scale)))


def gaussian_tv(scale: float, d_in: float = 1.0) -> float:
    r"""TV of the continuous Gaussian mechanism: :math:`2\Phi(d_{in} / 2\sigma) - 1`.

    >>> from opendp.extras.tv import gaussian_tv
    >>> round(gaussian_tv(scale=1.0), 6)
    0.382925
    """
    scale, d_in = check_nonneg("scale", scale), check_nonneg("d_in", d_in)
    if d_in == 0.0:
        return 0.0
    if scale == 0.0:
        return 1.0
    return gdp_tv(up(d_in / scale))


def gdp_tv(mu: float) -> float:
    r"""TV of a :math:`\mu`-GDP mechanism: :math:`2\Phi(\mu/2) - 1 = \mathrm{erf}(\mu / 2\sqrt{2})`."""
    mu = check_nonneg("mu", mu)
    if mu == math.inf:
        return 1.0
    return erf_up(up(mu / (2.0 * math.sqrt(2.0))))


# --- OpenDP's discrete samplers -----------------------------------------------


def _floor_shift(d_in: Number) -> int:
    """Largest integer shift with L1/L2 norm at most d_in (shifts are lattice vectors)."""
    if isinstance(d_in, float) and math.isinf(d_in):
        raise TVParameterError("d_in must be finite")
    return math.floor(Fraction(d_in))


def discrete_laplace_tv(scale: Number, d_in: Number = 1, scalar: bool = False) -> float:
    r"""TV bound for OpenDP's discrete Laplace on the integer lattice.

    ``scale`` and ``d_in`` are in lattice units (for float inputs, divide by
    :math:`2^k` after adding OpenDP's rounding distance).

    With :math:`c = e^{-1/t}` and integer shift :math:`m = \lfloor d_{in} \rfloor`:

    * ``scalar=True`` gives the exact scalar TV
      :math:`P(-m/2 \le X < m/2)`, which is :math:`1 - c^{m/2}` for even m and
      :math:`1 - 2c^{(m+1)/2}/(1+c)` for odd m.
    * ``scalar=False`` (default) is valid for vectors under the L1 metric:
      :math:`1 - e^{-r m}` with :math:`r = \tfrac{1}{2t} + \ln\cosh\tfrac{1}{2t}`.
      Each coordinate's TV is at most :math:`1 - e^{-r d_i}`, and the
      maximal-coupling bound :math:`1 - \prod_i (1 - \mathrm{TV}_i)` sums the exponents.
    """
    scale_q = Fraction(scale)
    if scale_q < 0:
        raise TVParameterError(f"scale ({scale}) must be non-negative")
    if Fraction(d_in) < 0:
        raise TVParameterError(f"d_in ({d_in}) must be non-negative")
    m = _floor_shift(d_in)
    if m == 0:
        return 0.0
    if scale_q == 0:
        return 1.0
    # All three cases are 1 - exp(-x) with x = m/(2t) + kappa * ln cosh(1/(2t)):
    #   scalar, even m: kappa = 0      (1 - c^{m/2})
    #   scalar, odd m:  kappa = 1      (1 - 2 c^{(m+1)/2} / (1 + c))
    #   vector:         kappa = m      (coupling bound, r = 1/(2t) + ln cosh(1/(2t)))
    # vector case: ln cosh(u) <= u^2 / 2 makes the exponent the exact rational
    # m/(2t) + m/(8t^2), the same formula the Rust port uses
    if scalar:
        half = up(float(Fraction(m, 2) / scale_q))
        x = half if m % 2 == 0 else up(half + _log_cosh_up(float(1 / scale_q) / 2.0))
        return neg_expm1_up(x)
    x = Fraction(m, 2) / scale_q + Fraction(m, 8) / (scale_q * scale_q)
    return neg_expm1_up(up(float(x)))


def _log_cosh(x: float) -> float:
    x = abs(x)
    if x < 1e-4:
        return x * x / 2.0 - x**4 / 12.0
    return x + math.log1p(math.exp(-2.0 * x)) - math.log(2.0)


def _log_cosh_up(x: float) -> float:
    """Upper bound of ln cosh(x); uses ln cosh(x) <= x^2/2 near zero."""
    x = abs(x)
    if x < 1e-4:
        return up(x * x / 2.0)
    return up(_log_cosh(x), 4)


def discrete_gaussian_tv(scale: Number, d_in: Number = 1) -> float:
    r"""TV bound for OpenDP's (multivariate) discrete Gaussian under the L2 metric.

    Uses :math:`\mathrm{KL} \le \rho = d_{in}^2 / 2\sigma^2` (the bound behind
    OpenDP's zCDP map, from Canonne-Kamath-Steinke 2020), with Pinsker and
    Bretagnolle-Huber: :math:`\min(\sqrt{\rho/2}, \sqrt{1 - e^{-\rho}}, 1)`.
    The continuous formula :math:`2\Phi(d/2\sigma) - 1` is not a valid upper
    bound for the discrete sampler at odd lattice shifts.
    """
    scale_q, d_q = Fraction(scale), Fraction(d_in)
    if scale_q < 0 or d_q < 0:
        raise TVParameterError("scale and d_in must be non-negative")
    if d_q == 0:
        return 0.0
    if scale_q == 0:
        return 1.0
    rho = up(float(d_q * d_q / (2 * scale_q * scale_q)))
    pinsker = up(math.sqrt(rho / 2.0))
    bh = up(math.sqrt(neg_expm1_up(rho)))
    return min(1.0, pinsker, bh)


# --- randomized response --------------------------------------------------------


def randomized_response_bool_tv(prob: float) -> float:
    """TV of OpenDP's ``make_randomized_response_bool``: 2 prob - 1.

    ``prob`` is the probability of reporting the true bit, in [0.5, 1].
    """
    prob = float(prob)
    if not 0.5 <= prob <= 1.0:
        raise TVParameterError(f"prob ({prob}) must be in [0.5, 1]")
    return min(1.0, up(2.0 * prob - 1.0))


def randomized_response_tv(prob: float, num_categories: int) -> float:
    """TV of OpenDP's ``make_randomized_response``: prob - (1 - prob) / (k - 1).

    OpenDP reports the truth with probability ``prob`` and otherwise a uniform
    other category. Inputs outside the category set get a uniform output, whose
    TV to any member row is prob - 1/k, which is smaller.
    """
    prob, k = float(prob), int(num_categories)
    if k < 2:
        raise TVParameterError("num_categories must be at least 2")
    if not 1.0 / k <= prob <= 1.0:
        raise TVParameterError(f"prob ({prob}) must be in [1/{k}, 1]")
    return min(1.0, up(prob - (1.0 - prob) / (k - 1), 3))


# --- staircase mechanism ---------------------------------------------------------


def _check_staircase(epsilon: float, gamma: float) -> tuple[float, float]:
    epsilon, gamma = check_nonneg("epsilon", epsilon), check_nonneg("gamma", gamma)
    if epsilon == 0.0 or math.isinf(epsilon):
        raise TVParameterError("epsilon must be positive and finite")
    # The density puts a on [0, gamma) and a e^-eps on [gamma, 1): gamma > 1 is
    # not a different mechanism (the paper's "gamma in [1/2, inf)" overstates the range).
    if gamma > 1.0:
        raise TVParameterError(f"gamma ({gamma}) must be in [0, 1]")
    return epsilon, gamma


def staircase_a(epsilon: float, gamma: float) -> float:
    r"""Density height :math:`a(\gamma) = (1 - e^{-\epsilon}) / (2(\gamma + e^{-\epsilon}(1 - \gamma)))` for unit sensitivity."""
    epsilon, gamma = _check_staircase(epsilon, gamma)
    b = math.exp(-epsilon)
    return -math.expm1(-epsilon) / (2.0 * (gamma + b * (1.0 - gamma)))


def staircase_abs_cdf(epsilon: float, gamma: float, s: float) -> float:
    """P(|X| < s) for unit-sensitivity staircase noise X."""
    epsilon, gamma = _check_staircase(epsilon, gamma)
    s = check_nonneg("s", s)
    if math.isinf(s):
        return 1.0
    b = math.exp(-epsilon)
    a = staircase_a(epsilon, gamma)
    i = math.floor(s)
    r = s - i
    bi = math.exp(-epsilon * i)
    return -math.expm1(-epsilon * i) + 2.0 * a * bi * (min(r, gamma) + b * max(0.0, r - gamma))


def staircase_tv(epsilon: float, gamma: float, sensitivity: float = 1.0, d_in: float | None = None) -> float:
    r"""TV of the staircase mechanism at input distance ``d_in`` (default: the sensitivity).

    Exactly :math:`P(|X| < d_{in}/2)`. At :math:`d_{in} = \Delta` this is the
    paper's App. F1 formula, with two cases on :math:`\gamma`:
    :math:`a(\gamma)(2\gamma(1 - e^{-\epsilon}) + e^{-\epsilon})` for
    :math:`\gamma < 1/2` and :math:`a(\gamma)` otherwise.

    >>> from opendp.extras.tv import staircase_tv
    >>> import math
    >>> math.isclose(staircase_tv(1.0, 0.5), math.tanh(0.5))
    True
    """
    sensitivity = check_nonneg("sensitivity", sensitivity)
    d_in = sensitivity if d_in is None else check_nonneg("d_in", d_in)
    if d_in == 0.0:
        return 0.0
    if sensitivity == 0.0:
        return 1.0
    return min(1.0, up(staircase_abs_cdf(epsilon, gamma, d_in / (2.0 * sensitivity)), 6))


def staircase_tv_paper(epsilon: float, gamma: float) -> float:
    """The paper's App. F1 closed form (unit sensitivity), for cross-checking."""
    epsilon, gamma = _check_staircase(epsilon, gamma)
    b = math.exp(-epsilon)
    if gamma < 0.5:  # the paper's second case is stated for [1/2, inf); it holds on [1/2, 1]
        return (1 - b) * (2 * gamma * (1 - b) + b) / (2 * (gamma + b * (1 - gamma)))
    return (1 - b) / (2 * (gamma + b * (1 - gamma)))


def staircase_gamma(epsilon: float, eta: float, branch: str = "large") -> float:
    r"""The :math:`\gamma` at which the unit staircase has TV ``eta``.

    The staircase reaches exactly :math:`(1 - e^{-\epsilon})/2 \le \eta \le \tanh(\epsilon/2)`
    (gamma = 0 and gamma = 1 give the same distribution, the lower end).
    ``branch="large"`` solves the :math:`1/2 \le \gamma \le 1` case and
    ``branch="small"`` the :math:`0 \le \gamma \le 1/2` case.
    The paper's Fig. 4 example (epsilon=1, alpha=0.3) uses the small branch, gamma ~ 0.0139.
    For a smaller eta, apply erasure (:func:`erase_params`) to a staircase instead.
    """
    epsilon = check_nonneg("epsilon", epsilon)
    eta = float(eta)
    cap = tanh_half(epsilon)
    b = math.exp(-epsilon)
    one_minus_b = -math.expm1(-epsilon)
    lo = one_minus_b / 2.0
    if not lo * (1 - 1e-15) <= eta <= cap * (1 + 1e-15):
        raise TVParameterError(f"eta ({eta}) must be in [{lo}, {cap}] for a staircase mechanism")
    eta = min(max(eta, lo), cap)
    if branch == "large":
        return min(1.0, max(0.5, 1.0 / (2.0 * eta) - b / one_minus_b))
    if branch == "small":
        if eta >= cap:
            return 0.5
        return min(0.5, max(0.0, b * (one_minus_b - 2 * eta) / (2 * one_minus_b * (eta - one_minus_b))))
    raise TVParameterError("branch must be 'large' or 'small'")


def sample_staircase(epsilon: float, gamma: float, sensitivity: float = 1.0, size=None, rng=None):
    """Draw staircase noise (Geng et al. 2015, Algorithm 1) with numpy.

    For audits and simulation only: this uses a numpy generator, not a CSPRNG,
    and real-valued arithmetic (OpenDP's "idealized numerics").
    """
    import numpy as np

    epsilon, gamma = _check_staircase(epsilon, gamma)
    rng = np.random.default_rng() if rng is None else rng
    b = math.exp(-epsilon)
    sign = rng.choice([-1.0, 1.0], size=size)
    geo = rng.geometric(1.0 - b, size=size) - 1.0  # P(G = i) = (1 - b) b^i, i >= 0
    unif = rng.random(size=size)
    upper = rng.random(size=size) >= gamma / (gamma + (1.0 - gamma) * b)
    inner = np.where(upper, geo + gamma + (1.0 - gamma) * unif, geo + gamma * unif)
    return sign * sensitivity * inner
