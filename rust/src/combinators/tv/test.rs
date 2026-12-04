use super::*;
use crate::combinators::FixDeltaMeasure;
use crate::domains::AtomDomain;
use crate::measurements::make_randomized_response_bool;
use crate::metrics::DiscreteDistance;

fn close(a: f64, b: f64, rel: f64) -> bool {
    (a - b).abs() <= rel * a.abs().max(b.abs())
}

/// Kairouz et al. eq. (6) in floats, for small k.
fn kairouz(epsilon: f64, k: i32, j: i32) -> f64 {
    let e = epsilon.exp();
    let mut total = 0.0;
    let mut binom = 1.0;
    for l in 0..((k - j) / 2) {
        if l > 0 {
            binom *= (k - l + 1) as f64 / l as f64;
        }
        total += binom * (((k - l) as f64 * epsilon).exp() - ((l + j) as f64 * epsilon).exp());
    }
    total / (1.0 + e).powi(k)
}

#[test]
fn test_max_tv_and_check_triple() -> Fallible<()> {
    let m = max_tv(1.0, 0.0)?;
    assert!(m >= (0.5f64).tanh() && close(m, (0.5f64).tanh(), 1e-15));
    assert_eq!(max_tv(0.0, 0.2)?, 0.2);
    assert_eq!(check_triple(1.0, 0.0, 0.9)?.2, m);
    assert_eq!(check_triple(f64::INFINITY, 0.1, 0.4)?, (0.0, 0.4, 0.4));
    assert!(check_triple(1.0, 0.2, 0.1).is_err());
    assert!(check_triple(-1.0, 0.0, 0.1).is_err());
    assert!(check_triple(1.0, 1.5, 1.0).is_err());
    Ok(())
}

#[test]
fn test_alpha_zero_reproduces_kairouz() -> Fallible<()> {
    for k in [1usize, 2, 5, 10] {
        let triples = vec![(1.0, 0.0, max_tv(1.0, 0.0)?); k];
        let c = TVComposition::new(&triples, DEFAULT_MAX_SUPPORT)?;
        for j in ((k % 2)..=k).step_by(2) {
            let want = kairouz(1.0, k as i32, j as i32);
            let got = c.delta(j as f64)?;
            assert!(got >= want * (1.0 - 1e-15));
            assert!(close(got, want, 1e-12) || want < 1e-300, "k={k} j={j} {got} {want}");
        }
    }
    Ok(())
}

#[test]
fn test_bayes_security_rule() -> Fallible<()> {
    // eta = delta: 1 - (1 - delta)^k at every epsilon
    let c = TVComposition::new(&vec![(0.7, 0.05, 0.05); 4], DEFAULT_MAX_SUPPORT)?;
    for e in [0.0, 0.5, 3.0] {
        assert!(close(c.delta(e)?, 1.0 - 0.95f64.powi(4), 1e-14));
    }
    Ok(())
}

#[test]
fn test_single_triple_is_the_region() -> Fallible<()> {
    let (eps, delta, eta) = (1.0, 1e-3, 0.3);
    let c = TVComposition::new(&[(eps, delta, eta)], DEFAULT_MAX_SUPPORT)?;
    for i in 0..30 {
        let e = i as f64 * 0.05;
        let want = region_delta(eps, delta, eta, e)?;
        assert!(close(c.delta(e)?, want, 1e-12), "{e}");
    }
    assert!(close(c.tv()?, eta, 1e-12));
    Ok(())
}

#[test]
fn test_tv_aware_beats_kairouz() -> Fallible<()> {
    let tv = TVComposition::new(&vec![(1.0, 0.0, 0.7 * 0.5f64.tanh()); 5], DEFAULT_MAX_SUPPORT)?;
    let dp = TVComposition::new(&vec![(1.0, 0.0, 1.0); 5], DEFAULT_MAX_SUPPORT)?;
    let mut strictly = false;
    for i in 0..50 {
        let e = i as f64 * 0.1;
        let (a, b) = (tv.delta(e)?, dp.delta(e)?);
        assert!(a <= b * (1.0 + 1e-12));
        strictly |= a < b * (1.0 - 1e-6);
    }
    assert!(strictly);
    Ok(())
}

#[test]
fn test_mixed_epsilons_round_up() -> Fallible<()> {
    let exact = TVComposition::new(&[(0.5, 0.0, 0.2), (1.0, 0.0, 0.3)], DEFAULT_MAX_SUPPORT)?;
    assert_eq!(exact.grid, 0.5);
    let rounded = TVComposition::new(&[(0.3, 0.0, 0.1), (0.71, 0.0, 0.25)], DEFAULT_MAX_SUPPORT)?;
    assert!(rounded.grid > 0.0 && rounded.tv()? <= 1.0);
    Ok(())
}

#[test]
fn test_make_with_tv_and_casts() -> Fallible<()> {
    let rr = make_randomized_response_bool(0.75, false)?;
    let with_tv = make_with_tv(rr.clone(), Function::new(|d: &u32| if *d == 0 { 0.0 } else { 0.5 }))?;
    let (eps, eta) = with_tv.map(&1)?;
    assert!(close(eps, 3f64.ln(), 1e-12) && eta == 0.5);

    // eta above what epsilon implies is clamped
    let loose = make_with_tv(rr, Function::new(|_: &u32| 0.9))?;
    assert!(loose.map(&1)?.1 <= max_tv(3f64.ln(), 0.0)?);

    let dropped = make_drop_tv(with_tv.clone())?;
    assert_eq!(dropped.map(&1)?, eps);

    let profile = make_tv_to_profile(with_tv.clone())?.map(&1)?;
    assert!(close(profile.delta(0.0)?, 0.5, 1e-12));
    assert!(profile.delta(eps * 1.01)? == 0.0);
    let fixed = SmoothedMaxDivergence.fix_delta(&profile, 1e-3)?;
    assert!(fixed.0 < eps);
    Ok(())
}

#[test]
fn test_composition_measure_and_tv_composition() -> Fallible<()> {
    let m = make_with_tv(make_randomized_response_bool(0.75, false)?, Function::new(|d: &u32| {
        if *d == 0 { 0.0 } else { 0.5 }
    }))?;
    let basic = make_composition(vec![m.clone(), m.clone(), m.clone()])?;
    let (eps, eta) = basic.map(&1)?;
    assert!(close(eps, 3.0 * 3f64.ln(), 1e-12));
    assert!(eta < 1.0 - 0.5f64.powi(3)); // better than the eta-only bound

    let tv = make_tv_composition(vec![m.clone(), m.clone(), m])?;
    let profile = tv.map(&1)?;
    assert!(close(profile.delta(0.0)?, eta, 1e-12));
    let out = tv.invoke(&true)?;
    assert_eq!(out.len(), 3);
    assert!(WithTV(MaxDivergence).composability(Adaptivity::FullyAdaptive).is_err());
    Ok(())
}

#[test]
fn test_erasure() -> Fallible<()> {
    let m = make_with_tv(make_randomized_response_bool(0.75, false)?, Function::new(|d: &u32| {
        if *d == 0 { 0.0 } else { 0.5 }
    }))?;
    let erased = make_erasure(m, 0.25)?;
    let (eps, eta) = erased.map(&1)?;
    assert!(close(eps, 3f64.ln(), 1e-12));
    assert!(close(eta, 0.375, 1e-12) && eta >= 0.375);
    let _ = erased.invoke(&false)?;
    assert!(make_erasure(make_with_tv(make_randomized_response_bool(0.75, false)?, Function::new(|_: &u32| 0.1))?, 1.5).is_err());
    let _ = AtomDomain::<bool>::default();
    let _ = DiscreteDistance;
    Ok(())
}

#[test]
fn test_numerics_extremes() -> Fallible<()> {
    for eps in [1e-6, 1e-3, 1.0, 10.0, 50.0] {
        for delta in [0.0, 1e-15, 1e-6] {
            let eta = delta + 0.6 * (max_tv(eps, delta)? - delta);
            let c = TVComposition::new(&vec![(eps, delta, eta); 7], DEFAULT_MAX_SUPPORT)?;
            for e in [0.0, eps, 3.0 * eps] {
                let d = c.delta(e)?;
                assert!(d.is_finite() && (0.0..=1.0).contains(&d), "{eps} {delta} {e} {d}");
            }
        }
    }
    Ok(())
}
