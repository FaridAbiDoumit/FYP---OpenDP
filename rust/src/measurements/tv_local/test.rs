use super::*;

#[test]
fn test_rr_bool_tv() -> Fallible<()> {
    let m = make_randomized_response_bool_tv(0.75, false)?;
    let (eps, eta) = m.map(&1)?;
    assert!((eps - 3f64.ln()).abs() < 1e-12);
    assert!(eta >= 0.5 && eta - 0.5 < 1e-15);
    assert_eq!(m.map(&0)?, (0.0, 0.0));
    Ok(())
}

#[test]
fn test_rr_kary_tv() -> Fallible<()> {
    let m = make_randomized_response_tv(HashSet::from([1, 2, 3, 4]), 0.7)?;
    let (_, eta) = m.map(&1)?;
    let want = 0.7 - 0.3 / 3.0;
    assert!(eta >= want && eta - want < 1e-15);
    Ok(())
}

#[test]
fn test_rr_erasure() -> Fallible<()> {
    let (eps, eta) = (1.0, 0.3);
    let m = make_randomized_response_erasure(eps, eta)?;
    let (eps_a, eta_a) = m.map(&1)?;
    assert!((eps_a - eps).abs() < 1e-12 && (eta_a - eta).abs() < 1e-12);
    let mut counts = [0usize; 3];
    for _ in 0..2000 {
        match m.invoke(&true)? {
            Some(true) => counts[0] += 1,
            Some(false) => counts[1] += 1,
            None => counts[2] += 1,
        }
    }
    assert!(counts[0] > counts[1]);
    assert!(make_randomized_response_erasure(1.0, 0.9).is_err());
    assert!(make_randomized_response_erasure(0.0, 0.0).is_err());
    Ok(())
}
