//! The staircase mechanism (Geng, Kairouz, Oh & Viswanath 2015), with a `WithTV<MaxDivergence>` output measure.

#[cfg(feature = "ffi")]
mod ffi;

#[cfg(test)]
mod test;

use opendp_derive::{bootstrap, proven};

use crate::combinators::TVInnerMeasure;
use crate::core::{Function, Measurement, PrivacyMap};
use crate::domains::AtomDomain;
use crate::error::Fallible;
use crate::measures::{MaxDivergence, WithTV};
use crate::metrics::AbsoluteDistance;
use crate::traits::samplers::{sample_bernoulli_float, sample_from_uniform_bytes, sample_standard_bernoulli};
use crate::traits::{InfMul, InfDiv};

/// P(|X| < s) for staircase noise X with unit sensitivity (real arithmetic, idealized numerics).
pub(crate) fn staircase_abs_cdf(epsilon: f64, gamma: f64, s: f64) -> f64 {
    let b = (-epsilon).exp();
    let a = -(-epsilon).exp_m1() / (2.0 * (gamma + b * (1.0 - gamma)));
    let i = s.floor();
    let r = s - i;
    let bi = (-epsilon * i).exp();
    -(-epsilon * i).exp_m1() + 2.0 * a * bi * (r.min(gamma) + b * (r - gamma).max(0.0))
}

#[bootstrap(features("contrib", "idealized-numerics"))]
/// Make a Measurement that adds staircase noise to a float, with a `WithTV<MaxDivergence>` output measure.
///
/// The noise density is `a` on `[0, gamma * sensitivity)`, `a e^-epsilon` on `[gamma * sensitivity, sensitivity)`,
/// decays by `e^-epsilon` per period of length `sensitivity`, and is symmetric.
/// It is `epsilon * ceil(d_in / sensitivity)`-DP and its total variation at distance `d_in` is exactly
/// `P(|X| < d_in / 2)`; at `d_in = sensitivity` this is the formula of Ghazi & Issa, App. F1.
/// Its privacy region is exactly that of (epsilon, 0)-DP with eta-TV.
///
/// Sampling and the map use floating-point arithmetic as if it were exact,
/// so this constructor requires the `idealized-numerics` feature.
///
/// # Arguments
/// * `input_domain` - Domain of the data to be released.
/// * `input_metric` - Metric on the input domain.
/// * `epsilon` - privacy parameter at distance `sensitivity`, positive and finite
/// * `gamma` - staircase shape parameter in `[0, 1]`
/// * `sensitivity` - positive and finite
#[proven(proof_path = "measurements/staircase/make_staircase.tex")]
pub fn make_staircase(
    input_domain: AtomDomain<f64>,
    input_metric: AbsoluteDistance<f64>,
    epsilon: f64,
    gamma: f64,
    sensitivity: f64,
) -> Fallible<Measurement<AtomDomain<f64>, AbsoluteDistance<f64>, WithTV<MaxDivergence>, f64>> {
    if !(epsilon.is_finite() && epsilon > 0.0) {
        return fallible!(MakeMeasurement, "epsilon ({epsilon}) must be positive and finite");
    }
    if gamma.is_nan() || !(0.0..=1.0).contains(&gamma) {
        return fallible!(MakeMeasurement, "gamma ({gamma}) must be in [0, 1]");
    }
    if !(sensitivity.is_finite() && sensitivity > 0.0) {
        return fallible!(MakeMeasurement, "sensitivity ({sensitivity}) must be positive and finite");
    }
    let b = (-epsilon).exp();
    let p_upper = (1.0 - gamma) * b / (gamma + (1.0 - gamma) * b);

    Measurement::new(
        input_domain,
        input_metric,
        WithTV(MaxDivergence),
        Function::new_fallible(move |x: &f64| {
            // Geng et al. 2015, Algorithm 1
            let negative = sample_standard_bernoulli()?;
            let mut geometric = 0u64;
            while sample_bernoulli_float(b, false)? {
                geometric += 1;
            }
            let upper = sample_bernoulli_float(p_upper, false)?;
            let uniform = (sample_from_uniform_bytes::<u64, 8>()? >> 11) as f64 * (-53.0f64).exp2();
            let within = if upper {
                gamma + (1.0 - gamma) * uniform
            } else {
                gamma * uniform
            };
            let noise = sensitivity * (geometric as f64 + within);
            Ok(x + if negative { -noise } else { noise })
        }),
        PrivacyMap::new_fallible(move |d_in: &f64| {
            if d_in.is_nan() || *d_in < 0.0 {
                return fallible!(FailedMap, "d_in ({d_in}) must be non-negative");
            }
            if *d_in == 0.0 {
                return Ok((0.0, 0.0));
            }
            let groups = d_in.inf_div(&sensitivity)?.ceil();
            let eps = epsilon.inf_mul(&groups)?;
            let eta = staircase_abs_cdf(epsilon, gamma, d_in / (2.0 * sensitivity)) * (1.0 + 1e-12);
            MaxDivergence::tighten(eps, eta.min(1.0))
        }),
    )
}
