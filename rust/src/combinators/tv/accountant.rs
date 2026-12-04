//! Conservative arithmetic for (epsilon, delta, eta) guarantees.
//!
//! Every quantity returned here is an upper bound on the exact real value,
//! computed with OpenDP's directed-rounding (`Inf*`) arithmetic.

use dashu::rational::RBig;

use opendp_derive::proven;

use crate::error::Fallible;
use crate::traits::{InfAdd, InfDiv, InfExp, InfExpM1, InfLn, InfLn1P, InfMul, InfSub};

/// Above this epsilon, `exp(epsilon)` is never needed: tanh(eps/2) and the
/// dominating probabilities are computed from `exp(-epsilon)` instead.
const LARGE_EPSILON: f64 = 40.0;

/// Upper bound on tanh(epsilon / 2) = (e^eps - 1) / (e^eps + 1).
pub(crate) fn tanh_half_up(epsilon: f64) -> Fallible<f64> {
    if epsilon == 0.0 {
        return Ok(0.0);
    }
    if epsilon > LARGE_EPSILON {
        return Ok(1.0);
    }
    let num = epsilon.inf_exp_m1()?;
    let den = epsilon.neg_inf_exp()?.neg_inf_add(&1.0)?;
    Ok(num.inf_div(&den)?.min(1.0))
}

/// Lower bound on tanh(epsilon / 2).
pub(crate) fn tanh_half_down(epsilon: f64) -> Fallible<f64> {
    if epsilon == 0.0 {
        return Ok(0.0);
    }
    if epsilon > LARGE_EPSILON {
        // tanh(eps/2) = 1 - 2 / (e^eps + 1) >= 1 - 2 e^-eps
        let t = (-epsilon).inf_exp()?.inf_mul(&2.0)?;
        return 1.0f64.neg_inf_sub(&t);
    }
    let num = epsilon.neg_inf_exp_m1()?;
    let den = epsilon.inf_exp()?.inf_add(&1.0)?;
    Ok(num.neg_inf_div(&den)?.max(0.0))
}

/// Upper bound on the largest TV implied by (epsilon, delta)-DP: delta + (1 - delta) tanh(epsilon / 2).
pub fn max_tv(epsilon: f64, delta: f64) -> Fallible<f64> {
    check_epsilon_delta(epsilon, delta)?;
    if delta == 1.0 || epsilon == f64::INFINITY {
        return Ok(1.0);
    }
    if epsilon == 0.0 {
        return Ok(delta);
    }
    let rest = 1.0f64.inf_sub(&delta)?.inf_mul(&tanh_half_up(epsilon)?)?;
    Ok(delta.inf_add(&rest)?.min(1.0))
}

fn check_epsilon_delta(epsilon: f64, delta: f64) -> Fallible<()> {
    if epsilon.is_nan() || epsilon < 0.0 {
        return fallible!(FailedMap, "epsilon ({epsilon}) must be non-negative");
    }
    if delta.is_nan() || !(0.0..=1.0).contains(&delta) {
        return fallible!(FailedMap, "delta ({delta}) must be in [0, 1]");
    }
    Ok(())
}

/// Validate an (epsilon, delta, eta) triple.
///
/// Rejects eta < delta and out-of-range parameters. Clamps eta above its
/// maximum (implied by (epsilon, delta)). Replaces epsilon = inf by the
/// equivalent (0, eta, eta), and epsilon = 0 by (0, delta, delta).
pub fn check_triple(epsilon: f64, delta: f64, eta: f64) -> Fallible<(f64, f64, f64)> {
    check_epsilon_delta(epsilon, delta)?;
    if eta.is_nan() || !(0.0..=1.0).contains(&eta) {
        return fallible!(FailedMap, "eta ({eta}) must be in [0, 1]");
    }
    if eta < delta {
        return fallible!(FailedMap, "eta ({eta}) must be at least delta ({delta})");
    }
    // normalize signed zeros
    let (epsilon, delta, eta) = (epsilon + 0.0, delta + 0.0, eta + 0.0);
    let eta = eta.min(max_tv(epsilon, delta)?);
    if epsilon == f64::INFINITY {
        return Ok((0.0, eta, eta));
    }
    if epsilon == 0.0 {
        return Ok((0.0, delta, delta));
    }
    Ok((epsilon, delta, eta))
}

/// Upper bounds on (P[L = +eps], P[L = 0], P[L = -eps]) for the dominating
/// mechanism's finite privacy loss, given that the loss is finite.
///
/// With beta = (eta - delta) / ((1 - delta) tanh(eps/2)) = 1 - alpha:
/// p+ = beta / (1 + e^-eps), p- = beta e^-eps / (1 + e^-eps), p0 = 1 - beta.
pub(crate) fn dominating_probs_up(epsilon: f64, delta: f64, eta: f64) -> Fallible<(f64, f64, f64)> {
    let (epsilon, delta, eta) = check_triple(epsilon, delta, eta)?;
    if delta == 1.0 || epsilon == 0.0 || eta == delta {
        return Ok((0.0, 1.0, 0.0));
    }
    let keep_down = 1.0f64.neg_inf_sub(&delta)?;
    let keep_up = 1.0f64.inf_sub(&delta)?;
    let beta_up = eta
        .inf_sub(&delta)?
        .inf_div(&keep_down.neg_inf_mul(&tanh_half_down(epsilon)?)?)?
        .min(1.0);
    let beta_down = eta
        .neg_inf_sub(&delta)?
        .neg_inf_div(&keep_up.inf_mul(&tanh_half_up(epsilon)?)?)?
        .clamp(0.0, 1.0);

    let e_neg_down = (-epsilon).neg_inf_exp()?;
    let e_neg_up = (-epsilon).inf_exp()?;
    let p_plus = beta_up.inf_div(&1.0f64.neg_inf_add(&e_neg_down)?)?.min(1.0);
    let p_minus = beta_up
        .inf_mul(&e_neg_up)?
        .inf_div(&1.0f64.neg_inf_add(&e_neg_down)?)?
        .min(1.0);
    let p_zero = 1.0f64.inf_sub(&beta_down)?.clamp(0.0, 1.0);
    Ok((p_plus, p_zero, p_minus))
}

/// Upper bound of ln(x) for x >= 0, with ln(0) = -inf.
fn ln_up(x: f64) -> Fallible<f64> {
    if x == 0.0 { Ok(f64::NEG_INFINITY) } else { x.inf_ln() }
}

/// Upper bound of ln(e^a + e^b).
fn log_add_exp_up(a: f64, b: f64) -> Fallible<f64> {
    if a == f64::NEG_INFINITY {
        return Ok(b);
    }
    if b == f64::NEG_INFINITY {
        return Ok(a);
    }
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    let gap = lo.inf_sub(&hi)?; // <= 0
    hi.inf_add(&gap.inf_exp()?.inf_ln_1p()?)
}

fn add_log_up(a: f64, b: f64) -> Fallible<f64> {
    if a == f64::NEG_INFINITY || b == f64::NEG_INFINITY {
        Ok(f64::NEG_INFINITY)
    } else {
        a.inf_add(&b)
    }
}

/// Lattice spacing and the multiple of it that each epsilon is rounded up to.
///
/// Mirrors the Python prototype: an exact common divisor eps_min / q
/// (q <= 1000) when one exists and the lattice is small, otherwise a
/// spacing that fits `max_support` points. In both cases `n_i * grid >= eps_i`
/// holds in exact arithmetic, so the lattice only rounds epsilons up.
pub(crate) fn choose_grid(
    epsilons: &[f64],
    counts: &[usize],
    max_support: usize,
) -> Fallible<(f64, Vec<u64>)> {
    let e_min = epsilons.iter().cloned().fold(f64::INFINITY, f64::min);
    let total_count: usize = counts.iter().sum();
    let room = (max_support.saturating_sub(1)) / 2;

    let mut mults: Option<Vec<u64>> = None;
    for q in 1..=1000u64 {
        let ratios: Vec<f64> = epsilons.iter().map(|e| q as f64 * e / e_min).collect();
        if ratios.iter().all(|r| (r - r.round()).abs() <= 1e-9 * r) {
            let cand: Vec<u64> = ratios.iter().map(|r| r.round() as u64).collect();
            let size: u64 = cand.iter().zip(counts).map(|(n, c)| n * *c as u64).sum();
            if size <= (room as u64).max(64 * total_count as u64) {
                mults = Some(cand);
            }
            break;
        }
    }
    let mults = match mults {
        Some(m) => m,
        None => {
            let total: f64 = epsilons.iter().zip(counts).map(|(e, c)| e * *c as f64).sum();
            let room = room as f64 - total_count as f64;
            let grid = if room > 0.0 {
                (e_min / 1000.0).max(total / room)
            } else {
                epsilons.iter().cloned().fold(0.0, f64::max)
            };
            epsilons.iter().map(|e| ((e / grid).ceil() as u64).max(1)).collect()
        }
    };
    let mut grid = epsilons
        .iter()
        .zip(&mults)
        .map(|(e, n)| e / *n as f64)
        .fold(0.0, f64::max);
    for (e, n) in epsilons.iter().zip(&mults) {
        let target = RBig::try_from(*e)?;
        while RBig::from(*n) * RBig::try_from(grid)? < target {
            grid = f64::from_bits(grid.to_bits() + 1);
        }
    }
    Ok((grid, mults))
}

/// The composed privacy loss of a list of (epsilon, delta, eta) mechanisms.
///
/// The finite part is an upper bound, entry by entry, on the law of the sum of
/// the dominating mechanisms' finite losses on the lattice `grid * J`.
#[derive(Clone, Debug)]
pub struct TVComposition {
    /// lattice spacing (0 when every loss is zero or infinite)
    pub grid: f64,
    /// largest lattice index; the log-pmf covers J in [-j_max, j_max]
    pub j_max: i64,
    log_pmf: Vec<f64>,
    /// upper bound on 1 - prod (1 - delta_i)
    delta_inf: f64,
    /// upper bound on prod (1 - delta_i)
    keep: f64,
}

/// Largest number of element updates the direct convolution may perform.
const MAX_WORK: u128 = 2_000_000_000;

#[proven(proof_path = "combinators/tv/TVComposition.tex")]
impl TVComposition {
    /// Compose `triples` (epsilon, delta, eta), each one mechanism.
    pub fn new(triples: &[(f64, f64, f64)], max_support: usize) -> Fallible<Self> {
        // group identical triples
        let mut groups: Vec<((f64, f64, f64), usize)> = Vec::new();
        for &(e, d, n) in triples {
            let t = check_triple(e, d, n)?;
            match groups.iter_mut().find(|(g, _)| *g == t) {
                Some((_, c)) => *c += 1,
                None => groups.push((t, 1)),
            }
        }

        // infinite-loss part
        let (mut log_keep_down, mut log_keep_up) = (0.0f64, 0.0f64);
        let mut certain = false;
        for ((_, delta, _), count) in &groups {
            if *delta == 1.0 {
                certain = true;
                break;
            }
            if *delta > 0.0 {
                let c = *count as f64;
                log_keep_down = log_keep_down.neg_inf_add(&(-delta).neg_inf_ln_1p()?.neg_inf_mul(&c)?)?;
                log_keep_up = log_keep_up.inf_add(&(-delta).inf_ln_1p()?.inf_mul(&c)?)?;
            }
        }
        let (delta_inf, keep) = if certain {
            (1.0, 0.0)
        } else if log_keep_down == 0.0 {
            (0.0, 1.0)
        } else {
            (
                // 1 - e^x = -expm1(x): no cancellation for small deltas
                (-(log_keep_down.neg_inf_exp_m1()?)).min(1.0),
                log_keep_up.inf_exp()?.min(1.0),
            )
        };

        // finite part
        let mut finite = Vec::new();
        for (t, count) in &groups {
            let (p_plus, _, _) = dominating_probs_up(t.0, t.1, t.2)?;
            if p_plus > 0.0 && keep > 0.0 {
                finite.push((*t, *count));
            }
        }
        if finite.is_empty() {
            return Ok(TVComposition {
                grid: 0.0,
                j_max: 0,
                log_pmf: vec![0.0],
                delta_inf,
                keep,
            });
        }
        let epsilons: Vec<f64> = finite.iter().map(|(t, _)| t.0).collect();
        let counts: Vec<usize> = finite.iter().map(|(_, c)| *c).collect();
        let (grid, mults) = choose_grid(&epsilons, &counts, max_support)?;

        let j_max: u64 = mults.iter().zip(&counts).map(|(n, c)| n * *c as u64).sum();
        let work: u128 = (j_max as u128) * (counts.iter().sum::<usize>() as u128);
        if work > MAX_WORK {
            return fallible!(
                FailedMap,
                "composition too large for the direct accountant (lattice of {} points over {} steps)",
                2 * j_max + 1,
                counts.iter().sum::<usize>()
            );
        }

        let mut log_pmf = vec![0.0f64];
        for (((_, delta, eta), count), n) in finite.iter().zip(&mults) {
            let eps_grid = (*n as f64).inf_mul(&grid)?;
            let (p_plus, p_zero, p_minus) = dominating_probs_up(eps_grid, *delta, *eta)?;
            let (lp, l0, lm) = (ln_up(p_plus)?, ln_up(p_zero)?, ln_up(p_minus)?);
            let n = *n as usize;
            for _ in 0..*count {
                let size = log_pmf.len();
                let mut next = vec![f64::NEG_INFINITY; size + 2 * n];
                for (i, &v) in log_pmf.iter().enumerate() {
                    if v == f64::NEG_INFINITY {
                        continue;
                    }
                    next[i] = log_add_exp_up(next[i], add_log_up(v, lm)?)?;
                    next[i + n] = log_add_exp_up(next[i + n], add_log_up(v, l0)?)?;
                    next[i + 2 * n] = log_add_exp_up(next[i + 2 * n], add_log_up(v, lp)?)?;
                }
                log_pmf = next;
            }
        }

        Ok(TVComposition {
            grid,
            j_max: j_max as i64,
            log_pmf,
            delta_inf,
            keep,
        })
    }

    /// Upper bound on the composed delta(eps').
    pub fn delta(&self, eps_prime: f64) -> Fallible<f64> {
        if eps_prime.is_nan() || eps_prime < 0.0 {
            return fallible!(FailedMap, "epsilon ({eps_prime}) must be non-negative");
        }
        if self.grid == 0.0 || self.keep == 0.0 {
            return Ok(self.delta_inf);
        }
        let mut finite = 0.0f64;
        for (i, &log_p) in self.log_pmf.iter().enumerate() {
            if log_p == f64::NEG_INFINITY {
                continue;
            }
            let j = i as i64 - self.j_max;
            if j <= 0 {
                continue;
            }
            let loss_up = (j as f64).inf_mul(&self.grid)?;
            if loss_up <= eps_prime {
                continue;
            }
            // weight 1 - e^{eps' - L}: upper bound from a lower bound on eps' - L
            let loss_down = (j as f64).neg_inf_mul(&self.grid)?;
            let x_down = eps_prime.neg_inf_sub(&loss_down)?;
            let w_up = -(x_down.min(0.0).neg_inf_exp_m1()?);
            if w_up <= 0.0 {
                continue;
            }
            let term = log_p.inf_add(&w_up.inf_ln()?)?.inf_exp()?;
            finite = finite.inf_add(&term)?;
        }
        if finite == 0.0 {
            return Ok(self.delta_inf);
        }
        Ok(self.delta_inf.inf_add(&self.keep.inf_mul(&finite)?)?.min(1.0))
    }

    /// Upper bound on the composed total variation, delta(0).
    pub fn tv(&self) -> Fallible<f64> {
        self.delta(0.0)
    }
}

/// Default number of lattice points when epsilons are not multiples of a common value.
pub const DEFAULT_MAX_SUPPORT: usize = (1 << 14) + 1;

/// Upper bound on the exact privacy profile of a single (epsilon, delta, eta) region.
///
/// delta(eps') = delta + (1 - delta) p+ (1 - e^{eps' - eps}) for eps' < eps, and delta above.
pub fn region_delta(epsilon: f64, delta: f64, eta: f64, eps_prime: f64) -> Fallible<f64> {
    let (epsilon, delta, eta) = check_triple(epsilon, delta, eta)?;
    if eps_prime.is_nan() || eps_prime < 0.0 {
        return fallible!(FailedMap, "epsilon ({eps_prime}) must be non-negative");
    }
    if eps_prime >= epsilon || eta == delta {
        return Ok(delta);
    }
    let (p_plus, _, _) = dominating_probs_up(epsilon, delta, eta)?;
    let w_up = -(eps_prime.neg_inf_sub(&epsilon)?.neg_inf_exp_m1()?);
    let tail = 1.0f64.inf_sub(&delta)?.inf_mul(&p_plus)?.inf_mul(&w_up)?;
    Ok(delta.inf_add(&tail)?.min(1.0).min(eta.max(delta)))
}
