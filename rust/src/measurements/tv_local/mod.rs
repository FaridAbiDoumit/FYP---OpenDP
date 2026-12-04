//! TV-aware randomized response, and randomized response with erasure (Ghazi & Issa, Section VII).

#[cfg(feature = "ffi")]
mod ffi;

#[cfg(test)]
mod test;

use std::collections::HashSet;

use opendp_derive::{bootstrap, proven};

use crate::combinators::{TVInnerMeasure, make_with_tv};
use crate::core::{Function, Measurement, PrivacyMap};
use crate::domains::AtomDomain;
use crate::error::Fallible;
use crate::measurements::{make_randomized_response, make_randomized_response_bool};
use crate::measures::{MaxDivergence, WithTV};
use crate::metrics::DiscreteDistance;
use crate::traits::samplers::sample_bernoulli_float;
use crate::traits::{ExactIntCast, Hashable, InfDiv, InfLn, InfMul, InfSub};

#[bootstrap(features("contrib"), arguments(constant_time(default = false)))]
/// Make a Measurement that implements randomized response on a boolean value,
/// with a `WithTV<MaxDivergence>` output measure.
///
/// The released bit matches the input with probability `prob`, so the total variation
/// between the output distributions of any two inputs is `2 prob - 1`.
///
/// # Arguments
/// * `prob` - Probability of returning the correct answer. Must be in `[0.5, 1]`
/// * `constant_time` - Set to true to enable constant time. Slower.
#[proven(proof_path = "measurements/tv_local/make_randomized_response_bool_tv.tex")]
pub fn make_randomized_response_bool_tv(
    prob: f64,
    constant_time: bool,
) -> Fallible<Measurement<AtomDomain<bool>, DiscreteDistance, WithTV<MaxDivergence>, bool>> {
    let measurement = make_randomized_response_bool(prob, constant_time)?;
    let eta = prob.inf_mul(&2.0)?.inf_sub(&1.0)?.clamp(0.0, 1.0);
    make_with_tv(
        measurement,
        Function::new(move |d_in: &u32| if *d_in == 0 { 0.0 } else { eta }),
    )
}

#[bootstrap(
    features("contrib"),
    arguments(categories(rust_type = "Vec<T>")),
    generics(T(example = "$get_first(categories)"))
)]
/// Make a Measurement that implements randomized response on a categorical value,
/// with a `WithTV<MaxDivergence>` output measure.
///
/// Members of `categories` are released truthfully with probability `prob`, and otherwise as a uniform other category,
/// so any two members' output distributions are within total variation `prob - (1 - prob)/(k - 1)`.
/// Non-members get a uniform output, whose total variation to any member row is `prob - 1/k`, which is smaller.
///
/// # Arguments
/// * `categories` - Set of valid outcomes
/// * `prob` - Probability of returning the correct answer. Must be in `[1/num_categories, 1]`
///
/// # Generics
/// * `T` - Data type of a category.
#[proven(proof_path = "measurements/tv_local/make_randomized_response_tv.tex")]
pub fn make_randomized_response_tv<T: Hashable>(
    categories: HashSet<T>,
    prob: f64,
) -> Fallible<Measurement<AtomDomain<T>, DiscreteDistance, WithTV<MaxDivergence>, T>> {
    let k = f64::exact_int_cast(categories.len())?;
    let measurement = make_randomized_response(categories, prob)?;
    // prob - (1 - prob) / (k - 1), with the subtracted term rounded down
    let off_diagonal = 1.0f64.neg_inf_sub(&prob)?.neg_inf_div(&k.inf_sub(&1.0)?)?;
    let eta = prob.inf_sub(&off_diagonal.max(0.0))?.clamp(0.0, 1.0);
    make_with_tv(
        measurement,
        Function::new(move |d_in: &u32| if *d_in == 0 { 0.0 } else { eta }),
    )
}

#[bootstrap(features("contrib"))]
/// Make a Measurement that implements randomized response with erasure on a boolean value.
///
/// Reports the true bit with probability `eta e^epsilon / (e^epsilon - 1)`,
/// the flipped bit with probability `eta / (e^epsilon - 1)`, and `None` (erasure) otherwise.
/// This is the dominating epsilon-LDP, eta-TV binary channel of Ghazi & Issa (eq. 28).
/// Preceded by the indicator `1{P1(x) > P0(x)}`, it maximizes the output total variation (Proposition 2).
///
/// The privacy map reports the parameters of the channel actually sampled,
/// whose probabilities are rounded to floats, so they may differ from the arguments in the last ulps.
///
/// # Arguments
/// * `epsilon` - local-DP parameter, positive and finite
/// * `eta` - total-variation parameter, in `[0, tanh(epsilon/2)]`
#[proven(proof_path = "measurements/tv_local/make_randomized_response_erasure.tex")]
pub fn make_randomized_response_erasure(
    epsilon: f64,
    eta: f64,
) -> Fallible<Measurement<AtomDomain<bool>, DiscreteDistance, WithTV<MaxDivergence>, Option<bool>>> {
    if !(epsilon.is_finite() && epsilon > 0.0) {
        return fallible!(MakeMeasurement, "epsilon ({epsilon}) must be positive and finite");
    }
    let cap = (epsilon / 2.0).tanh();
    if eta.is_nan() || eta < 0.0 || eta > cap {
        return fallible!(MakeMeasurement, "eta ({eta}) must be in [0, tanh(epsilon / 2)] = [0, {cap}]");
    }
    // the sampled channel: keep with probability q, then truth with probability p
    let q = (eta / cap).min(1.0);
    let p = 1.0 / (1.0 + (-epsilon).exp());

    // exact parameters of that channel, rounded up
    let epsilon_actual = if p == 1.0 {
        f64::INFINITY
    } else {
        p.inf_div(&1.0f64.neg_inf_sub(&p)?)?.inf_ln()?
    };
    let eta_actual = q.inf_mul(&p.inf_mul(&2.0)?.inf_sub(&1.0)?)?.min(1.0);
    let (epsilon_actual, eta_actual) = MaxDivergence::tighten(epsilon_actual, eta_actual)?;

    Measurement::new(
        AtomDomain::default(),
        DiscreteDistance,
        WithTV(MaxDivergence),
        Function::new_fallible(move |arg: &bool| {
            if !sample_bernoulli_float(q, false)? {
                return Ok(None);
            }
            let truthful = sample_bernoulli_float(p, false)?;
            Ok(Some(if truthful { *arg } else { !*arg }))
        }),
        PrivacyMap::new(move |d_in: &u32| {
            if *d_in == 0 {
                (0.0, 0.0)
            } else {
                (epsilon_actual, eta_actual)
            }
        }),
    )
}
