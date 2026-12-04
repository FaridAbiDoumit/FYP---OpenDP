use super::*;

fn paper_tv(epsilon: f64, gamma: f64) -> f64 {
    let b = (-epsilon).exp();
    if gamma < 0.5 {
        (1.0 - b) * (2.0 * gamma * (1.0 - b) + b) / (2.0 * (gamma + b * (1.0 - gamma)))
    } else {
        (1.0 - b) / (2.0 * (gamma + b * (1.0 - gamma)))
    }
}

#[test]
fn test_staircase_map_matches_paper() -> Fallible<()> {
    for (eps, gamma) in [(1.0, 0.0139), (1.0, 0.5), (0.5, 0.8), (2.0, 0.2)] {
        let m = make_staircase(AtomDomain::new_non_nan(), AbsoluteDistance::default(), eps, gamma, 1.0)?;
        let (e, eta) = m.map(&1.0)?;
        assert_eq!(e, eps);
        let want = paper_tv(eps, gamma).min((eps / 2.0).tanh());
        assert!(eta >= want && (eta - want).abs() < 1e-10, "{eps} {gamma} {eta} {want}");
    }
    let m = make_staircase(AtomDomain::new_non_nan(), AbsoluteDistance::default(), 1.0, 0.3, 2.0)?;
    assert_eq!(m.map(&3.0)?.0, 2.0);
    assert_eq!(m.map(&0.0)?, (0.0, 0.0));
    let _ = m.invoke(&0.5)?;
    assert!(make_staircase(AtomDomain::new_non_nan(), AbsoluteDistance::default(), 1.0, 1.5, 1.0).is_err());
    Ok(())
}
