"""Python-prototype integration with OpenDP measurements.

Everything here is built from OpenDP's user-defined measures and
measurements, so it runs on top of the compiled library without the Rust
port. The Rust port (``dp.with_tv``, ``dp.c.make_with_tv``, ...) provides the
same constructors natively, with proofs; the cross-implementation tests check
that both agree.

The prototype marks a measure as TV-aware with a user divergence whose
descriptor is ``"WithTV(<inner measure>)"``.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any, Callable, Optional, Sequence

from opendp.extras.tv._accountant import TVAccountant
from opendp.extras.tv._calculators import (
    discrete_gaussian_tv,
    discrete_laplace_tv,
    randomized_response_bool_tv,
    randomized_response_tv,
    sample_staircase,
    staircase_tv,
)
from opendp.extras.tv._local import erase_params, rr_erasure_probs
from opendp.extras.tv._numerics import TVParameterError, tanh_half, up
from opendp.extras.tv._region import check_params, max_tv, region_delta
from opendp.extras.tv._subsample import amplify_tv, sampling_rate

__all__ = [
    "with_tv",
    "inner_measure",
    "make_with_tv",
    "make_drop_tv",
    "make_tv_to_profile",
    "make_tv_composition",
    "make_laplace_tv",
    "make_gaussian_tv",
    "make_randomized_response_bool_tv",
    "make_randomized_response_tv",
    "make_staircase",
    "make_randomized_response_erasure",
    "make_erasure",
    "amplify_without_replacement_tv",
    "group_privacy_tv",
]

_INNER: dict[str, Any] = {}


def _dp():
    import opendp.prelude as dp

    return dp


def with_tv(measure):
    """The TV-aware version of ``measure``: distances become ``(d_out, eta)``.

    Uses the Rust port's ``dp.with_tv`` when the library provides it, so prototype
    and native measurements compose with each other. Otherwise falls back to a
    user divergence named ``WithTV(<inner>)``.
    """
    dp = _dp()
    if hasattr(dp, "with_tv"):
        return dp.with_tv(measure)
    descriptor = f"WithTV({measure})"
    _INNER[descriptor] = measure
    return dp.user_divergence(descriptor)


def inner_measure(measure):
    """The measure wrapped by :func:`with_tv`, or raise if ``measure`` is not TV-aware."""
    dp = _dp()
    native = {
        "WithTV<MaxDivergence>": dp.max_divergence,
        "WithTV<Approximate<MaxDivergence>>": lambda: dp.approximate(dp.max_divergence()),
        "WithTV<ZeroConcentratedDivergence>": dp.zero_concentrated_divergence,
    }
    type_name = str(getattr(measure, "type", ""))
    if type_name in native:
        return native[type_name]()
    key = str(measure)
    if key not in _INNER:
        raise TVParameterError(f"{measure} is not a WithTV measure")
    return _INNER[key]


def _kind(measure) -> str:
    dp = _dp()
    if measure == dp.max_divergence():
        return "pure"
    if measure == dp.approximate(dp.max_divergence()):
        return "approx"
    if measure == dp.zero_concentrated_divergence():
        return "zcdp"
    return "other"


def _tighten(kind: str, d_out, eta: float):
    """Clamp eta to what d_out already implies, and lower delta to eta (TV eta implies (0, eta)-DP)."""
    eta = min(1.0, max(0.0, float(eta)))
    if kind == "pure":
        return d_out, min(eta, max_tv(d_out, 0.0))
    if kind == "approx":
        eps, delta = d_out
        delta = min(delta, eta)
        return (eps, delta), max(delta, min(eta, max_tv(eps, delta)))
    return d_out, eta


def make_with_tv(measurement, tv_map: Callable[[Any], float]):
    """Attach a TV map ``d_in -> eta`` to ``measurement``.

    The output measure becomes ``with_tv(measurement.output_measure)`` and the
    map returns ``(measurement.map(d_in), eta)``. eta is clamped to its maximum
    given the DP guarantee, and an approximate-DP delta above eta is lowered to eta.
    """
    dp = _dp()
    kind = _kind(measurement.output_measure)

    def privacy_map(d_in):
        return _tighten(kind, measurement.map(d_in), tv_map(d_in))

    return dp.m.make_user_measurement(
        measurement.input_domain,
        measurement.input_metric,
        with_tv(measurement.output_measure),
        function=measurement.function,
        privacy_map=privacy_map,
        TO=measurement.output_type if hasattr(measurement, "output_type") else "ExtrinsicObject",
    )


def make_drop_tv(measurement):
    """Forget the TV component, returning to the inner measure."""
    dp = _dp()
    measure = inner_measure(measurement.output_measure)
    return dp.m.make_user_measurement(
        measurement.input_domain,
        measurement.input_metric,
        measure,
        function=measurement.function,
        privacy_map=lambda d_in: measurement.map(d_in)[0],
        TO="ExtrinsicObject",
    )


def _pure_d_out(eps: float, delta: float, eta: float) -> tuple[float, float]:
    """(eps, eta) for a WithTV(MaxDivergence) map.

    check_params encodes epsilon = inf as (0, eta, eta), so a positive delta here
    means there is no pure-DP guarantee: report epsilon = inf, never epsilon = 0.
    """
    return (math.inf if delta > 0.0 else eps), eta


def _triple(kind: str, d_out) -> tuple[float, float, float]:
    inner, eta = d_out
    if kind == "pure":
        return float(inner), 0.0, float(eta)
    if kind == "approx":
        eps, delta = inner
        return float(eps), float(delta), float(eta)
    raise TVParameterError("expected a WithTV(MaxDivergence) or WithTV(Approximate(MaxDivergence)) measure")


def make_tv_to_profile(measurement):
    """Exact privacy profile of the (epsilon, delta, eta) region, as a SmoothedMaxDivergence measurement."""
    dp = _dp()
    kind = _kind(inner_measure(measurement.output_measure))

    def privacy_map(d_in):
        eps, delta, eta = check_params(*_triple(kind, measurement.map(d_in)))
        # return the underlying AnyObject: the callback hands its ownership to Rust
        return dp.new_privacy_profile(lambda e: region_delta(eps, delta, eta, e)).curve

    return dp.m.make_user_measurement(
        measurement.input_domain,
        measurement.input_metric,
        dp.smoothed_max_divergence(),
        function=measurement.function,
        privacy_map=privacy_map,
        TO="ExtrinsicObject",
    )


def make_tv_composition(measurements: Sequence[Any], **accountant_kwargs):
    """Compose TV-aware measurements into one SmoothedMaxDivergence measurement.

    Parameters are fixed in advance (non-adaptive), so the composed profile is
    the accountant's profile of the per-measurement triples.
    """
    dp = _dp()
    if not measurements:
        raise TVParameterError("must have at least one measurement")
    first = measurements[0]
    kinds = [_kind(inner_measure(m.output_measure)) for m in measurements]
    for m in measurements:
        if m.input_domain != first.input_domain or m.input_metric != first.input_metric:
            raise TVParameterError("all input domains and metrics must match")

    def function(x):
        return [m(x) for m in measurements]

    def privacy_map(d_in):
        acct = TVAccountant(**accountant_kwargs)
        for kind, m in zip(kinds, measurements):
            acct.add(*_triple(kind, m.map(d_in)))
        return dp.new_privacy_profile(lambda e: float(acct.delta(e))).curve

    return dp.m.make_user_measurement(
        first.input_domain,
        first.input_metric,
        dp.smoothed_max_divergence(),
        function=function,
        privacy_map=privacy_map,
        TO="ExtrinsicObject",
    )


# --- mechanism hooks -----------------------------------------------------------


def _lattice(input_domain, input_metric, scale: float, k: Optional[int], norm: int):
    """Mirror OpenDP's float discretization: returns (scale, d_in -> lattice d_in) in lattice units."""
    descriptor = str(input_domain.type)
    is_float = "f32" in descriptor or "f64" in descriptor
    if not is_float:
        if k not in (None, 0):
            raise TVParameterError("k is only valid for domains over floats")
        return Fraction(scale), lambda d_in: Fraction(d_in)
    k_min = -149 if "f32" in descriptor else -1074
    k = k_min if k is None else int(k)
    if k < k_min:
        raise TVParameterError(f"k ({k}) must not be smaller than {k_min}")
    rounding = Fraction(2) ** k - Fraction(2) ** k_min
    if rounding:
        size = getattr(input_domain, "size", None)
        if size is None and "VectorDomain" in descriptor:
            raise TVParameterError("domain size must be known if discretization is not exact")
        size = 1 if size is None else int(size)
        rounding *= size if norm == 1 else Fraction(up(math.sqrt(size)))
    unit = Fraction(2) ** -k
    return Fraction(scale) * unit, lambda d_in: (Fraction(d_in) + rounding) * unit


def make_laplace_tv(input_domain, input_metric, scale: float, k: Optional[int] = None):
    """``make_laplace`` with a sound TV map for its discrete-Laplace sampler (vector-safe, L1)."""
    dp = _dp()
    meas = dp.m.make_laplace(input_domain, input_metric, scale, k=k)
    t, to_lattice = _lattice(input_domain, input_metric, scale, k, norm=1)
    return make_with_tv(meas, lambda d_in: discrete_laplace_tv(t, to_lattice(d_in)))


def make_gaussian_tv(input_domain, input_metric, scale: float, k: Optional[int] = None):
    """``make_gaussian`` (zCDP) with a sound TV map for its discrete-Gaussian sampler (L2)."""
    dp = _dp()
    meas = dp.m.make_gaussian(input_domain, input_metric, scale, k=k)
    t, to_lattice = _lattice(input_domain, input_metric, scale, k, norm=2)
    return make_with_tv(meas, lambda d_in: discrete_gaussian_tv(t, to_lattice(d_in)))


def make_randomized_response_bool_tv(prob: float, constant_time: bool = False):
    """``make_randomized_response_bool`` with eta = 2 prob - 1."""
    dp = _dp()
    meas = dp.m.make_randomized_response_bool(prob, constant_time=constant_time)
    eta = randomized_response_bool_tv(prob)
    return make_with_tv(meas, lambda d_in: 0.0 if d_in == 0 else eta)


def make_randomized_response_tv(categories, prob: float, T=None):
    """``make_randomized_response`` with eta = prob - (1 - prob)/(k - 1)."""
    dp = _dp()
    meas = dp.m.make_randomized_response(categories, prob, T=T)
    eta = randomized_response_tv(prob, len(set(categories)))
    return make_with_tv(meas, lambda d_in: 0.0 if d_in == 0 else eta)


def make_staircase(input_domain, input_metric, epsilon: float, gamma: float, sensitivity: float = 1.0):
    """Staircase mechanism on a float scalar (Geng et al. 2015), measure ``with_tv(max_divergence())``.

    Prototype only: samples with numpy and real arithmetic ("idealized numerics").
    The map gives epsilon * ceil(d_in / sensitivity) and the exact TV P(|X| < d_in / 2).
    """
    import numpy as np

    dp = _dp()
    if gamma <= 0 or epsilon <= 0 or sensitivity <= 0:
        raise TVParameterError("epsilon, gamma and sensitivity must be positive")
    rng = np.random.default_rng()

    def function(x):
        return float(x + sample_staircase(epsilon, gamma, sensitivity, rng=rng))

    def privacy_map(d_in):
        if d_in == 0:
            return 0.0, 0.0
        groups = math.ceil(d_in / sensitivity)
        eps = up(epsilon * groups)
        return eps, min(staircase_tv(epsilon, gamma, sensitivity, d_in), tanh_half(eps))

    return dp.m.make_user_measurement(
        input_domain, input_metric, with_tv(dp.max_divergence()), function, privacy_map, TO="f64"
    )


def make_randomized_response_erasure(epsilon: float, eta: float):
    """bool -> Optional[bool]: truth w.p. eta e^eps/(e^eps - 1), flip w.p. eta/(e^eps - 1), else None.

    Measure ``with_tv(max_divergence())``. Preceded by the indicator
    1{P1(x) > P0(x)} it maximizes output TV (Proposition 2).
    """
    import secrets

    dp = _dp()
    truth, flip, _ = rr_erasure_probs(epsilon, eta)
    rng = secrets.SystemRandom()

    def function(x: bool):
        u = rng.random()
        if u < truth:
            return bool(x)
        if u < truth + flip:
            return not x
        return None

    def privacy_map(d_in):
        return (0.0, 0.0) if d_in == 0 else (up(epsilon), min(1.0, up(eta)))

    return dp.m.make_user_measurement(
        dp.atom_domain(T=bool),
        dp.discrete_distance(),
        with_tv(dp.max_divergence()),
        function,
        privacy_map,
        TO="ExtrinsicObject",
    )


def make_erasure(measurement, alpha: float):
    """Erase (return None) with probability alpha: (eps, delta, eta) -> (eps, (1-alpha)delta, (1-alpha)eta)."""
    import secrets

    dp = _dp()
    kind = _kind(inner_measure(measurement.output_measure))
    rng = secrets.SystemRandom()
    if not 0.0 <= alpha <= 1.0:
        raise TVParameterError(f"alpha ({alpha}) must be in [0, 1]")

    def function(x):
        return None if rng.random() < alpha else measurement(x)

    def privacy_map(d_in):
        eps, delta, eta = _triple(kind, measurement.map(d_in))
        eps, delta, eta = erase_params(eps, delta, eta, alpha)
        return _pure_d_out(eps, delta, eta) if kind == "pure" else ((eps, delta), eta)

    return dp.m.make_user_measurement(
        measurement.input_domain,
        measurement.input_metric,
        measurement.output_measure,
        function,
        privacy_map,
        TO="ExtrinsicObject",
    )


# --- subsampling ----------------------------------------------------------------


def group_privacy_tv(epsilon: float, delta: float, eta: float, group_size: int):
    """Extend an adjacent (eps, delta, eta) guarantee to ``group_size`` substitutions.

    (d eps, delta sum_{j<d} e^{j eps}, d eta), then delta is lowered to the TV
    and eta clamped to what the DP pair implies. d eta follows from the triangle inequality for TV.
    """
    if group_size == 0:
        return 0.0, 0.0, 0.0
    if group_size == 1:
        return check_params(epsilon, delta, eta)
    d = int(group_size)
    eps_g = up(epsilon * d)
    if delta == 0.0:
        delta_g = 0.0
    elif epsilon == 0.0:
        delta_g = min(1.0, up(delta * d))
    elif eps_g > 700.0:
        # e^eps_g overflows: (e^{d eps} - 1)/(e^eps - 1) = e^{(d-1) eps} (1 - e^{-d eps}) / (1 - e^{-eps})
        log_ratio = up(up((d - 1) * epsilon) + up(math.log1p(-math.exp(-eps_g)) - math.log1p(-math.exp(-epsilon)), 2), 2)
        log_delta_g = up(math.log(delta) + log_ratio, 2)
        delta_g = 1.0 if log_delta_g >= 0.0 else min(1.0, up(math.exp(log_delta_g), 2))
    else:
        delta_g = min(1.0, up(delta * up(math.expm1(eps_g) / math.expm1(epsilon), 2)))
    eta_g = min(1.0, up(eta * d))
    delta_g = min(delta_g, eta_g)
    return check_params(eps_g, delta_g, eta_g)


def amplify_without_replacement_tv(privacy_map: Callable[[int], Any], population_size: int, sample_size: int):
    """Population-level map after uniform sampling without replacement (Proposition 1).

    ``privacy_map`` maps the sample's change-one distance to ``((eps, delta), eta)``
    (or ``(eps, eta)``). Returns the map on population distances.
    """
    p = sampling_rate(sample_size, population_size)
    d_out = privacy_map(1)
    pure = not isinstance(d_out[0], tuple)
    eps, delta, eta = (d_out[0], 0.0, d_out[1]) if pure else (d_out[0][0], d_out[0][1], d_out[1])
    adjacent = amplify_tv(eps, delta, eta, p)

    def population_map(d_in: int):
        e, dl, et = group_privacy_tv(*adjacent, d_in)
        return _pure_d_out(e, dl, et) if pure else ((e, dl), et)

    return population_map
