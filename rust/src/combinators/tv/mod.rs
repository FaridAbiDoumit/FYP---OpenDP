//! TV-aware privacy accounting: combinators for the [`WithTV`] measure.
//!
//! A `WithTV<M>` measurement carries `(d_out, eta)`: its guarantee under `M`
//! plus `eta`, a bound on the total variation between its output
//! distributions on neighboring inputs. With `M = Approximate<MaxDivergence>`
//! this is (epsilon, delta)-DP with eta-TV of Ghazi & Issa,
//! [Total Variation Meets Differential Privacy](https://arxiv.org/abs/2311.01553).

#[cfg(feature = "ffi")]
mod ffi;

#[cfg(test)]
mod test;

mod accountant;
pub use accountant::{
    DEFAULT_MAX_SUPPORT, TVComposition, check_triple, max_tv, region_delta,
};
pub(crate) use accountant::tanh_half_up;

use opendp_derive::proven;

use crate::{
    combinators::{Adaptivity, Composability, CompositionMeasure, make_composition},
    core::{Domain, Function, Measure, Measurement, Metric, MetricSpace, PrivacyMap},
    error::Fallible,
    measures::{
        Approximate, MaxDivergence, PrivacyProfile, SmoothedMaxDivergence, WithTV,
        ZeroConcentratedDivergence,
    },
    traits::{InfExpM1, InfMul, InfSqrt, InfSub, samplers::sample_bernoulli_float},
};

/// Inner measures that a TV component can be attached to.
pub trait TVInnerMeasure: Measure {
    /// # Proof Definition
    /// Given `d_out`, a valid distance under `Self` for a pair of distributions,
    /// and `eta`, a bound on their total variation,
    /// returns `Err(e)` if `eta` is not in [0, 1] (after clamping values above one),
    /// or `Ok((d_out', eta'))` where `d_out'` is also a valid distance under `Self`
    /// and `eta'` also bounds their total variation.
    fn tighten(d_out: Self::Distance, eta: f64) -> Fallible<(Self::Distance, f64)>;
}

fn check_eta(eta: f64) -> Fallible<f64> {
    if eta.is_nan() || eta < 0.0 {
        return fallible!(FailedMap, "eta ({eta}) must be non-negative");
    }
    Ok(eta.min(1.0) + 0.0)
}

#[proven(proof_path = "combinators/tv/TVInnerMeasure_for_MaxDivergence.tex")]
impl TVInnerMeasure for MaxDivergence {
    fn tighten(epsilon: f64, eta: f64) -> Fallible<(f64, f64)> {
        // epsilon-DP already implies tanh(epsilon / 2)-TV
        let eta = check_eta(eta)?;
        if epsilon.is_nan() || epsilon < 0.0 {
            return fallible!(FailedMap, "epsilon ({epsilon}) must be non-negative");
        }
        Ok((epsilon, eta.min(tanh_half_up(epsilon)?)))
    }
}

#[proven(proof_path = "combinators/tv/TVInnerMeasure_for_ApproximateMaxDivergence.tex")]
impl TVInnerMeasure for Approximate<MaxDivergence> {
    fn tighten((epsilon, delta): (f64, f64), eta: f64) -> Fallible<((f64, f64), f64)> {
        let eta = check_eta(eta)?;
        // eta-TV is (0, eta)-DP, which implies (epsilon, eta)-DP
        let delta = delta.min(eta);
        let eta = eta.min(max_tv(epsilon, delta)?).max(delta);
        Ok(((epsilon, delta), eta))
    }
}

#[proven(proof_path = "combinators/tv/TVInnerMeasure_for_ZeroConcentratedDivergence.tex")]
impl TVInnerMeasure for ZeroConcentratedDivergence {
    fn tighten(rho: f64, eta: f64) -> Fallible<(f64, f64)> {
        let eta = check_eta(eta)?;
        if rho.is_nan() || rho < 0.0 {
            return fallible!(FailedMap, "rho ({rho}) must be non-negative");
        }
        if rho == f64::INFINITY {
            return Ok((rho, eta));
        }
        // KL <= rho, so Pinsker gives TV <= sqrt(rho / 2) and Bretagnolle-Huber TV <= sqrt(1 - e^-rho)
        let pinsker = rho.inf_mul(&0.5)?.inf_sqrt()?;
        let bh = (-((-rho).neg_inf_exp_m1()?)).inf_sqrt()?;
        Ok((rho, eta.min(pinsker).min(bh)))
    }
}

/// Inner measures whose guarantee is an (epsilon, delta) pair.
pub trait TVTripleMeasure: TVInnerMeasure {
    /// # Proof Definition
    /// Returns the (epsilon, delta) pair such that `d_out`-closeness under `Self`
    /// implies (epsilon, delta)-closeness under `Approximate<MaxDivergence>`.
    fn epsilon_delta(d_out: &Self::Distance) -> (f64, f64);
    /// # Proof Definition
    /// Returns a distance under `Self` implied by (epsilon, delta)-closeness, or an error.
    fn from_epsilon_delta(epsilon: f64, delta: f64) -> Fallible<Self::Distance>;
}

impl TVTripleMeasure for MaxDivergence {
    fn epsilon_delta(epsilon: &f64) -> (f64, f64) {
        (*epsilon, 0.0)
    }
    fn from_epsilon_delta(epsilon: f64, delta: f64) -> Fallible<f64> {
        if delta != 0.0 {
            return fallible!(FailedMap, "a pure-DP guarantee cannot carry delta ({delta})");
        }
        Ok(epsilon)
    }
}

impl TVTripleMeasure for Approximate<MaxDivergence> {
    fn epsilon_delta(d: &(f64, f64)) -> (f64, f64) {
        *d
    }
    fn from_epsilon_delta(epsilon: f64, delta: f64) -> Fallible<(f64, f64)> {
        Ok((epsilon, delta))
    }
}

/// Attach a TV map to `measurement`, giving a `WithTV<MO>` measurement.
///
/// The new privacy map returns `(measurement.map(d_in), tv_map(d_in))`,
/// tightened by [`TVInnerMeasure::tighten`]: eta is clamped to what the inner
/// guarantee already implies, and an approximate-DP delta above eta is lowered to eta.
///
/// # Arguments
/// * `measurement` - a measurement whose output distributions on `d_in`-close inputs are within total variation `tv_map(d_in)`
/// * `tv_map` - maps `d_in` to an upper bound on the total variation
///
/// # Why honest-but-curious?
/// The TV map is not checked: it must bound the total variation between the
/// output distributions of `measurement` on any two `d_in`-close inputs.
#[proven(proof_path = "combinators/tv/make_with_tv.tex")]
pub fn make_with_tv<DI, MI, MO, TO>(
    measurement: Measurement<DI, MI, MO, TO>,
    tv_map: Function<MI::Distance, f64>,
) -> Fallible<Measurement<DI, MI, WithTV<MO>, TO>>
where
    DI: Domain,
    MI: 'static + Metric,
    MO: 'static + TVInnerMeasure,
    (DI, MI): MetricSpace,
{
    let privacy_map = measurement.privacy_map.clone();
    measurement.with_map(
        measurement.input_metric.clone(),
        WithTV(measurement.output_measure.clone()),
        PrivacyMap::new_fallible(move |d_in: &MI::Distance| {
            MO::tighten(privacy_map.eval(d_in)?, tv_map.eval(d_in)?)
        }),
    )
}

/// Drop the TV component of a `WithTV<MO>` measurement.
///
/// # Arguments
/// * `measurement` - a measurement with a `WithTV<MO>` output measure
#[proven(proof_path = "combinators/tv/make_with_tv.tex")]
pub fn make_drop_tv<DI, MI, MO, TO>(
    measurement: Measurement<DI, MI, WithTV<MO>, TO>,
) -> Fallible<Measurement<DI, MI, MO, TO>>
where
    DI: Domain,
    MI: 'static + Metric,
    MO: 'static + Measure,
    (DI, MI): MetricSpace,
{
    let privacy_map = measurement.privacy_map.clone();
    measurement.with_map(
        measurement.input_metric.clone(),
        measurement.output_measure.0.clone(),
        PrivacyMap::new_fallible(move |d_in: &MI::Distance| Ok(privacy_map.eval(d_in)?.0)),
    )
}

/// Convert a `WithTV` measurement to the exact privacy profile of its (epsilon, delta, eta) region.
///
/// The profile is delta(eps') = max over the region's tradeoff-curve vertices
/// (beta_I, beta_II) of 1 - beta_I - e^{eps'} beta_II, which is
/// delta + (eta - delta)(1 - e^{eps' - eps}) / (1 - e^{-eps}) for eps' < eps and delta above.
/// [`make_fix_delta`](crate::combinators::make_fix_delta) then applies unchanged.
///
/// # Arguments
/// * `measurement` - a measurement with a `WithTV<MaxDivergence>` or `WithTV<Approximate<MaxDivergence>>` output measure
#[proven(proof_path = "combinators/tv/make_with_tv.tex")]
pub fn make_tv_to_profile<DI, MI, MO, TO>(
    measurement: Measurement<DI, MI, WithTV<MO>, TO>,
) -> Fallible<Measurement<DI, MI, SmoothedMaxDivergence, TO>>
where
    DI: Domain,
    MI: 'static + Metric,
    MO: 'static + TVTripleMeasure,
    (DI, MI): MetricSpace,
{
    let privacy_map = measurement.privacy_map.clone();
    measurement.with_map(
        measurement.input_metric.clone(),
        SmoothedMaxDivergence,
        PrivacyMap::new_fallible(move |d_in: &MI::Distance| {
            let (d_out, eta) = privacy_map.eval(d_in)?;
            let (epsilon, delta) = MO::epsilon_delta(&d_out);
            let (epsilon, delta, eta) = check_triple(epsilon, delta, eta)?;
            Ok(PrivacyProfile::new(move |eps_prime| {
                region_delta(epsilon, delta, eta, eps_prime)
            }))
        }),
    )
}

/// Compose `WithTV` measurements, giving the TV-aware privacy profile (Theorem 2 of Ghazi & Issa).
///
/// The profile is that of the composition of the measurements' dominating
/// mechanisms, computed by log-space convolution with upward rounding.
/// Epsilons that are not multiples of a common value are rounded up to a
/// lattice, which keeps the bound valid.
///
/// Privacy parameters are fixed in advance, so the queries may be adaptive,
/// but the measurements are released in sequence like [`make_composition`].
///
/// # Arguments
/// * `measurements` - measurements with a common `WithTV<MaxDivergence>` or `WithTV<Approximate<MaxDivergence>>` output measure
#[proven(proof_path = "combinators/tv/make_with_tv.tex")]
pub fn make_tv_composition<DI, MI, MO, TO>(
    measurements: Vec<Measurement<DI, MI, WithTV<MO>, TO>>,
) -> Fallible<Measurement<DI, MI, SmoothedMaxDivergence, Vec<TO>>>
where
    DI: 'static + Domain,
    MI: 'static + Metric,
    MO: 'static + TVTripleMeasure,
    WithTV<MO>: CompositionMeasure + Measure<Distance = (MO::Distance, f64)>,
    TO: 'static,
    (DI, MI): MetricSpace,
{
    let maps = measurements
        .iter()
        .map(|m| m.privacy_map.clone())
        .collect::<Vec<_>>();
    let composed = make_composition(measurements)?;
    composed.with_map(
        composed.input_metric.clone(),
        SmoothedMaxDivergence,
        PrivacyMap::new_fallible(move |d_in: &MI::Distance| {
            let triples = maps
                .iter()
                .map(|map| {
                    let (d_out, eta) = map.eval(d_in)?;
                    let (epsilon, delta) = MO::epsilon_delta(&d_out);
                    Ok((epsilon, delta, eta))
                })
                .collect::<Fallible<Vec<_>>>()?;
            let composition = TVComposition::new(&triples, DEFAULT_MAX_SUPPORT)?;
            Ok(PrivacyProfile::new(move |eps_prime| composition.delta(eps_prime)))
        }),
    )
}

fn compose_with_tv<MO: TVTripleMeasure>(
    d_mids: Vec<(MO::Distance, f64)>,
) -> Fallible<(MO::Distance, f64)> {
    let triples = d_mids
        .iter()
        .map(|(d, eta)| {
            let (epsilon, delta) = MO::epsilon_delta(d);
            (epsilon, delta, *eta)
        })
        .collect::<Vec<_>>();
    // basic composition for (epsilon, delta), Theorem 2 for eta
    let (mut epsilon, mut delta) = (0.0f64, 0.0f64);
    for (e, d, _) in &triples {
        epsilon = crate::traits::InfAdd::inf_add(&epsilon, e)?;
        delta = crate::traits::InfAdd::inf_add(&delta, d)?;
    }
    let delta = delta.min(1.0);
    let eta = if triples.is_empty() {
        0.0
    } else {
        TVComposition::new(&triples, DEFAULT_MAX_SUPPORT)?.tv()?
    };
    MO::tighten(MO::from_epsilon_delta(epsilon, delta)?, eta)
}

#[proven(proof_path = "combinators/tv/CompositionMeasure_for_WithTV.tex")]
impl CompositionMeasure for WithTV<MaxDivergence> {
    fn composability(&self, adaptivity: Adaptivity) -> Fallible<Composability> {
        tv_composability(adaptivity)
    }
    fn compose(&self, d_mids: Vec<Self::Distance>) -> Fallible<Self::Distance> {
        compose_with_tv::<MaxDivergence>(d_mids)
    }
}

#[proven(proof_path = "combinators/tv/CompositionMeasure_for_WithTV.tex")]
impl CompositionMeasure for WithTV<Approximate<MaxDivergence>> {
    fn composability(&self, adaptivity: Adaptivity) -> Fallible<Composability> {
        tv_composability(adaptivity)
    }
    fn compose(&self, d_mids: Vec<Self::Distance>) -> Fallible<Self::Distance> {
        compose_with_tv::<Approximate<MaxDivergence>>(d_mids)
    }
}

fn tv_composability(adaptivity: Adaptivity) -> Fallible<Composability> {
    match adaptivity {
        // Theorem 2 covers adaptive choice of queries with parameters fixed in advance
        Adaptivity::NonAdaptive | Adaptivity::Adaptive => Ok(Composability::Sequential),
        Adaptivity::FullyAdaptive => fallible!(
            MakeMeasurement,
            "WithTV measures do not support fully adaptive composition (privacy filters and odometers)"
        ),
    }
}

/// Erase the output of `measurement` with probability `alpha`.
///
/// The output is `None` with probability `alpha`, otherwise `Some(measurement(x))`.
/// The guarantee becomes (epsilon, (1 - alpha) delta, (1 - alpha) eta):
/// erasure keeps every likelihood ratio and scales every event's probability gap by 1 - alpha.
/// Applied to an epsilon-LDP mechanism, this gives epsilon-LDP with (1 - alpha) tanh(epsilon/2)-TV (Theorem 7).
///
/// # Arguments
/// * `measurement` - a `WithTV<MaxDivergence>` or `WithTV<Approximate<MaxDivergence>>` measurement
/// * `alpha` - erasure probability, in [0, 1]
#[proven(proof_path = "combinators/tv/make_with_tv.tex")]
pub fn make_erasure<DI, MI, MO, TO>(
    measurement: Measurement<DI, MI, WithTV<MO>, TO>,
    alpha: f64,
) -> Fallible<Measurement<DI, MI, WithTV<MO>, Option<TO>>>
where
    DI: Domain,
    DI::Carrier: 'static,
    MI: 'static + Metric,
    MO: 'static + TVTripleMeasure,
    TO: 'static,
    (DI, MI): MetricSpace,
{
    if alpha.is_nan() || !(0.0..=1.0).contains(&alpha) {
        return fallible!(MakeMeasurement, "alpha ({alpha}) must be in [0, 1]");
    }
    let function = measurement.function.clone();
    let privacy_map = measurement.privacy_map.clone();
    // the sampler draws exactly Bernoulli(alpha) for the float alpha
    let keep_up = 1.0f64.inf_sub(&alpha)?;
    Measurement::new(
        measurement.input_domain.clone(),
        measurement.input_metric.clone(),
        measurement.output_measure.clone(),
        Function::new_fallible(move |arg: &DI::Carrier| {
            if sample_bernoulli_float(alpha, false)? {
                Ok(None)
            } else {
                function.eval(arg).map(Some)
            }
        }),
        PrivacyMap::new_fallible(move |d_in: &MI::Distance| {
            let (d_out, eta) = privacy_map.eval(d_in)?;
            let (epsilon, delta) = MO::epsilon_delta(&d_out);
            let delta = if delta == 0.0 { 0.0 } else { delta.inf_mul(&keep_up)? };
            let eta = eta.inf_mul(&keep_up)?.max(delta);
            MO::tighten(MO::from_epsilon_delta(epsilon, delta)?, eta)
        }),
    )
}
