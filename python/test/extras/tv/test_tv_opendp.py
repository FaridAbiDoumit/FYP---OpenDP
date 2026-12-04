"""Integration with the compiled OpenDP library: the Rust port and the Python prototype agree."""

import math

import mpmath
import pytest

from opendp.extras import tv

dp = pytest.importorskip("opendp.prelude")
try:
    dp.enable_features("contrib", "honest-but-curious", "idealized-numerics")
    HAVE_NATIVE = hasattr(dp, "with_tv")
except Exception:  # pragma: no cover
    HAVE_NATIVE = False

pytestmark = pytest.mark.skipif(not HAVE_NATIVE, reason="needs the compiled library with the Rust TV port")

FLOAT = (dp.atom_domain(T=float, nan=False), dp.absolute_distance(T=float)) if HAVE_NATIVE else None


def rel(a, b):
    return 0.0 if a == b else abs(a - b) / max(abs(a), abs(b))


def test_with_tv_measures():
    for inner in (dp.max_divergence(), dp.approximate(dp.max_divergence()), dp.zero_concentrated_divergence()):
        m = dp.with_tv(inner)
        assert str(m.type).startswith("WithTV<")
        assert tv.inner_measure(m) == inner


def test_laplace_output_measure_option():
    m = dp.m.make_laplace(*FLOAT, scale=2.0, MO="WithTV<MaxDivergence>")
    eps, eta = m.map(1.0)
    assert eps == 0.5
    # floats use a 2^-1074 lattice: the discrete bound is the continuous formula up to rounding
    exact = float(1 - mpmath.e ** mpmath.mpf(-0.25))
    assert eta >= exact * (1 - 1e-16) and rel(eta, tv.laplace_tv(2.0)) < 1e-12
    ints = dp.m.make_laplace(dp.atom_domain(T=int), dp.absolute_distance(T=int), scale=3.0, MO="WithTV<MaxDivergence>")
    for d in (1, 2, 5):
        eps_d, eta_d = ints.map(d)
        # the native map also clamps by tanh(eps/2), which pure DP implies
        want = min(tv.discrete_laplace_tv(3, d), tv.max_tv(eps_d, 0.0))
        assert rel(eta_d, want) < 1e-14
        assert eta_d >= tv.discrete_laplace_tv(3, d, scalar=True) * (1 - 1e-14)  # the helper pads a few ulps
    # the discrete sampler leaks more than the continuous formula at an odd shift
    assert ints.map(1)[1] > tv.laplace_tv(3.0, 1.0)


def test_gaussian_output_measure_option():
    m = dp.m.make_gaussian(dp.atom_domain(T=int), dp.absolute_distance(T=int), scale=2.0, MO="WithTV<ZeroConcentratedDivergence>")
    rho, eta = m.map(1)
    assert rho == 0.125
    assert rel(eta, tv.discrete_gaussian_tv(2, 1)) < 1e-14


def test_randomized_response_hooks():
    rr = dp.m.make_randomized_response_bool_tv(0.8)
    assert rel(rr.map(1)[1], tv.randomized_response_bool_tv(0.8)) < 1e-14
    kary = dp.m.make_randomized_response_tv(["a", "b", "c"], 0.6)
    assert rel(kary.map(1)[1], tv.randomized_response_tv(0.6, 3)) < 1e-14


def test_make_with_tv_tightens():
    base = dp.c.make_approximate(dp.m.make_randomized_response_bool(0.75))
    loose = dp.c.make_with_tv(base, lambda d: 0.99)
    (eps, delta), eta = loose.map(1)
    assert rel(eta, tv.max_tv(eps, 0.0)) < 1e-14
    assert dp.c.make_drop_tv(loose).map(1) == (eps, delta)


def test_tv_to_profile_matches_region():
    m = dp.c.make_with_tv(dp.c.make_approximate(dp.m.make_randomized_response_bool(0.75)), lambda d: 0.3)
    profile = dp.c.make_tv_to_profile(m).map(1)
    eps = math.log(3)
    for e in (0.0, 0.3, 0.8, 1.2):
        assert rel(profile.delta(e), tv.region_delta(eps, 0.0, 0.3, e)) < 1e-12
    fixed = dp.c.make_fix_delta(dp.c.make_tv_to_profile(m), 1e-3)
    assert fixed.map(1)[0] < eps


def test_tv_composition_matches_prototype():
    rr = dp.m.make_randomized_response_bool_tv(0.75)
    comp = dp.c.make_tv_composition([rr, rr, rr, rr])
    profile = comp.map(1)
    eps, eta = rr.map(1)
    acct = tv.TVAccountant().add(eps, 0.0, eta, count=4)
    for e in (0.0, 0.5, 1.5, 3.0):
        assert rel(profile.delta(e), acct.delta(e)) < 1e-12
    assert len(comp(True)) == 4


def test_composition_measure_tv():
    m = dp.c.make_with_tv(dp.c.make_approximate(dp.m.make_randomized_response_bool(0.75)), lambda d: 0.4)
    (eps, delta), eta = dp.c.make_composition([m, m, m]).map(1)
    assert rel(eps, 3 * math.log(3)) < 1e-14 and delta == 0.0
    assert rel(eta, tv.TVAccountant().add(math.log(3), 0.0, 0.4, 3).tv()) < 1e-12


def test_amplification_matches_prototype():
    measure = dp.with_tv(dp.approximate(dp.max_divergence()))
    amp = dp.c.amplify_without_replacement(dp.change_one_distance(), measure, lambda d: ((1.0, 1e-6), 0.3), 1000, 100)
    (eps, delta), eta = amp(1)
    want = tv.amplify_tv(1.0, 1e-6, 0.3, 0.1)
    assert rel(eps, want.epsilon) < 1e-14 and rel(delta, want.delta) < 1e-14 and rel(eta, want.eta) < 1e-14
    proto = tv.amplify_without_replacement_tv(lambda d: ((1.0, 1e-6), 0.3), 1000, 100)
    assert all(rel(a, b) < 1e-12 for a, b in zip((*amp(3)[0], amp(3)[1]), (*proto(3)[0], proto(3)[1])))


def test_erasure_and_rr_erasure():
    rr = dp.m.make_randomized_response_bool_tv(0.75)
    erased = dp.c.make_erasure(rr, 0.4)
    eps, eta = erased.map(1)
    assert rel(eta, 0.6 * 0.5) < 1e-14
    assert erased(True) in (True, False, None)
    er = dp.m.make_randomized_response_erasure(1.0, 0.3)
    assert all(rel(a, b) < 1e-14 for a, b in zip(er.map(1), (1.0, 0.3)))
    assert {er(False) for _ in range(200)} <= {True, False, None}
    with pytest.raises(dp.OpenDPException):
        dp.m.make_randomized_response_erasure(1.0, 0.9)


def test_staircase_matches_prototype():
    st = dp.m.make_staircase(*FLOAT, 1.0, 0.0139, 1.0)
    eps, eta = st.map(1.0)
    assert eps == 1.0 and rel(eta, tv.staircase_tv(1.0, 0.0139)) < 1e-10
    assert isinstance(st(0.0), float)


def test_accuracy_bounds():
    import opendp.accuracy as acc

    assert rel(acc.ldp_kl_contraction(1.0, 0.3), tv.ldp_kl_contraction(1.0, 0.3)) < 1e-14
    assert rel(acc.ldp_chi2_bound(1.0, 0.3, 0.5), tv.ldp_chi2_bound(1.0, 0.3, 0.5)) < 1e-12


def test_prototype_layer_matches_native():
    proto = tv.make_laplace_tv(*FLOAT, 2.0)
    native = dp.m.make_laplace(*FLOAT, scale=2.0, MO="WithTV<MaxDivergence>")
    assert rel(proto.map(1.0)[1], native.map(1.0)[1]) < 1e-12
    rr = tv.make_randomized_response_bool_tv(0.75)
    prof = tv.make_tv_composition([rr, rr]).map(1)
    native_prof = dp.c.make_tv_composition([dp.m.make_randomized_response_bool_tv(0.75)] * 2).map(1)
    for e in (0.0, 0.7, 2.0):
        assert rel(prof.delta(e), native_prof.delta(e)) < 1e-12


def test_invalid_inputs_raise():
    rr = dp.m.make_randomized_response_bool_tv(0.75)
    with pytest.raises(dp.OpenDPException):
        dp.c.make_erasure(rr, 1.5)
    with pytest.raises(dp.OpenDPException):
        dp.m.make_staircase(*FLOAT, 1.0, 1.5, 1.0)
    with pytest.raises(dp.OpenDPException):
        dp.c.tv_composition_delta([1.0], [0.2], [0.1], 0.0)  # eta < delta


def test_check_with_tv_distances():
    m = dp.c.make_with_tv(dp.c.make_approximate(dp.m.make_randomized_response_bool(0.75)), lambda d: 0.4)
    assert m.check(1, ((1.2, 1e-6), 0.5))
    assert not m.check(1, ((1.0, 0.0), 0.3))
    # product order: incomparable distances raise, as for (epsilon, delta)
    with pytest.raises(dp.OpenDPException):
        m.check(1, ((1.2, 1e-6), 0.3))
    pure = dp.m.make_randomized_response_bool_tv(0.75)
    assert pure.check(1, (1.2, 0.5)) and not pure.check(1, (1.0, 0.5))
