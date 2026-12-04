use opendp_derive::bootstrap;

use crate::{
    core::{FfiResult, Function, Measure, Measurement, PrivacyMap},
    error::Fallible,
    ffi::{
        any::{
            AnyDomain, AnyMeasure, AnyMeasurement, AnyMetric, AnyObject, CallbackFn, Downcast,
            wrap_func,
        },
        util::{AnyMeasurementPtr, Type, TypeContents},
    },
    measures::{Approximate, MaxDivergence, WithTV, ZeroConcentratedDivergence},
};

use super::{TVInnerMeasure, TVTripleMeasure};

type Typed<MO> = Measurement<AnyDomain, AnyMetric, MO, AnyObject>;

/// The type argument of a `WithTV<M>` measure type (not the innermost atom).
fn inner_measure_type(measure: &Type) -> Fallible<Type> {
    match &measure.contents {
        TypeContents::GENERIC { name, args } if *name == "WithTV" && args.len() == 1 => {
            Type::of_id(&args[0])
        }
        _ => fallible!(FFI, "expected a WithTV measure, found {}", measure.descriptor),
    }
}

/// View an AnyMeasurement as a measurement with a concrete output measure.
fn downcast_measure<MO: 'static + Measure>(m: &AnyMeasurement) -> Fallible<Typed<MO>>
where
    MO::Distance: 'static,
{
    let privacy_map = m.privacy_map.clone();
    Measurement::new(
        m.input_domain.clone(),
        m.input_metric.clone(),
        m.output_measure.downcast_ref::<MO>()?.clone(),
        m.function.clone(),
        PrivacyMap::new_fallible(move |d_in: &AnyObject| {
            privacy_map.eval(d_in)?.downcast::<MO::Distance>()
        }),
    )
}

/// Erase the output measure type again.
fn upcast_measure<MO: 'static + Measure, TO: 'static>(
    m: Measurement<AnyDomain, AnyMetric, MO, TO>,
) -> Fallible<AnyMeasurement>
where
    MO::Distance: 'static,
{
    let privacy_map = m.privacy_map.clone();
    let function = m.function.clone();
    Measurement::new(
        m.input_domain.clone(),
        m.input_metric.clone(),
        AnyMeasure::new(m.output_measure.clone()),
        Function::new_fallible(move |arg: &AnyObject| function.eval(arg).map(AnyObject::new)),
        PrivacyMap::new_fallible(move |d_in: &AnyObject| {
            Ok(AnyObject::new(privacy_map.eval(d_in)?))
        }),
    )
}

#[bootstrap(
    features("contrib", "honest-but-curious"),
    arguments(measurement(rust_type = b"null"), tv_map(rust_type = "f64"))
)]
/// Attach a total-variation map to `measurement`.
///
/// The output measure becomes `WithTV(measurement.output_measure)` and the privacy map returns
/// `(measurement.map(d_in), tv_map(d_in))`. Eta is clamped to what the inner guarantee already
/// implies, and an approximate-DP delta above eta is lowered to eta.
///
/// # Arguments
/// * `measurement` - a measurement with a MaxDivergence, Approximate<MaxDivergence> or ZeroConcentratedDivergence output measure
/// * `tv_map` - a function from `d_in` to an upper bound on the total variation between output distributions
///
/// # Why honest-but-curious?
/// `tv_map` is not checked. It must bound the total variation between the
/// output distributions of `measurement` on any two `d_in`-close inputs.
#[allow(dead_code)]
fn make_with_tv(measurement: &AnyMeasurement, tv_map: *const CallbackFn) -> Fallible<AnyMeasurement> {
    let _ = (measurement, tv_map);
    panic!("this signature only exists for code generation")
}

#[unsafe(no_mangle)]
pub extern "C" fn opendp_combinators__make_with_tv(
    measurement: *const AnyMeasurement,
    tv_map: *const CallbackFn,
) -> FfiResult<*mut AnyMeasurement> {
    fn monomorphize<MO: 'static + TVInnerMeasure>(
        measurement: &AnyMeasurement,
        tv_map: Function<AnyObject, f64>,
    ) -> Fallible<AnyMeasurement>
    where
        MO::Distance: 'static,
    {
        upcast_measure(super::make_with_tv(downcast_measure::<MO>(measurement)?, tv_map)?)
    }
    let measurement = try_as_ref!(measurement);
    let callback = wrap_func(try_as_ref!(tv_map).clone());
    let tv_map = Function::new_fallible(move |d_in: &AnyObject| callback(d_in)?.downcast::<f64>());
    let MO = measurement.output_measure.type_.clone();
    dispatch!(
        monomorphize,
        [(MO, [MaxDivergence, Approximate<MaxDivergence>, ZeroConcentratedDivergence])],
        (measurement, tv_map)
    )
    .into()
}

#[bootstrap(
    name = "make_drop_tv",
    features("contrib"), arguments(measurement(rust_type = b"null")))]
/// Drop the total-variation component of a `WithTV` measurement.
///
/// # Arguments
/// * `measurement` - a measurement with a `WithTV` output measure
#[unsafe(no_mangle)]
pub extern "C" fn opendp_combinators__make_drop_tv(
    measurement: *const AnyMeasurement,
) -> FfiResult<*mut AnyMeasurement> {
    fn monomorphize<MO: 'static + Measure>(measurement: &AnyMeasurement) -> Fallible<AnyMeasurement>
    where
        MO::Distance: 'static,
    {
        upcast_measure(super::make_drop_tv(downcast_measure::<WithTV<MO>>(measurement)?)?)
    }
    let measurement = try_as_ref!(measurement);
    let MO = try_!(inner_measure_type(&measurement.output_measure.type_));
    dispatch!(
        monomorphize,
        [(MO, [MaxDivergence, Approximate<MaxDivergence>, ZeroConcentratedDivergence])],
        (measurement)
    )
    .into()
}

#[bootstrap(
    name = "make_tv_to_profile",
    features("contrib"), arguments(measurement(rust_type = b"null")))]
/// Convert a `WithTV` measurement to the exact privacy profile of its (epsilon, delta, eta) region.
///
/// The profile is delta(eps') = delta + (eta - delta)(1 - e^{eps' - eps}) / (1 - e^{-eps}) for eps' < eps,
/// and delta above. Use `make_fix_delta` on the result to read off epsilon at a chosen delta.
///
/// # Arguments
/// * `measurement` - a measurement with a `WithTV<MaxDivergence>` or `WithTV<Approximate<MaxDivergence>>` output measure
#[unsafe(no_mangle)]
pub extern "C" fn opendp_combinators__make_tv_to_profile(
    measurement: *const AnyMeasurement,
) -> FfiResult<*mut AnyMeasurement> {
    fn monomorphize<MO: 'static + TVTripleMeasure>(
        measurement: &AnyMeasurement,
    ) -> Fallible<AnyMeasurement>
    where
        MO::Distance: 'static,
    {
        upcast_measure(super::make_tv_to_profile(downcast_measure::<WithTV<MO>>(measurement)?)?)
    }
    let measurement = try_as_ref!(measurement);
    let MO = try_!(inner_measure_type(&measurement.output_measure.type_));
    dispatch!(
        monomorphize,
        [(MO, [MaxDivergence, Approximate<MaxDivergence>])],
        (measurement)
    )
    .into()
}

#[bootstrap(
    name = "make_tv_composition",
    features("contrib"),
    arguments(measurements(rust_type = "Vec<AnyMeasurementPtr>"))
)]
/// Compose `WithTV` measurements into one measurement with the TV-aware privacy profile.
///
/// The profile is exact for the composition of the measurements' dominating mechanisms
/// (Ghazi & Issa, Theorem 2), computed with upward rounding.
/// Returns a Measurement that when invoked, computes `[measurement0(x), measurement1(x), ...]`.
///
/// # Arguments
/// * `measurements` - measurements with a common `WithTV<MaxDivergence>` or `WithTV<Approximate<MaxDivergence>>` output measure
#[unsafe(no_mangle)]
pub extern "C" fn opendp_combinators__make_tv_composition(
    measurements: *const AnyObject,
) -> FfiResult<*mut AnyMeasurement> {
    fn monomorphize<MO: 'static + TVTripleMeasure>(
        measurements: &Vec<AnyMeasurement>,
    ) -> Fallible<AnyMeasurement>
    where
        MO::Distance: 'static,
        WithTV<MO>: crate::combinators::CompositionMeasure + Measure<Distance = (MO::Distance, f64)>,
    {
        let typed = measurements
            .iter()
            .map(downcast_measure::<WithTV<MO>>)
            .collect::<Fallible<Vec<_>>>()?;
        upcast_measure(super::make_tv_composition(typed)?)
    }
    let meas_ptrs = try_!(try_as_ref!(measurements).downcast_ref::<Vec<AnyMeasurementPtr>>());
    let measurements: Vec<AnyMeasurement> = try_!(
        meas_ptrs
            .iter()
            .map(|ptr| Ok(try_as_ref!(*ptr).clone()))
            .collect()
    );
    if measurements.is_empty() {
        return err!(MakeMeasurement, "Must have at least one measurement").into();
    }
    let MO = try_!(inner_measure_type(&measurements[0].output_measure.type_));
    dispatch!(
        monomorphize,
        [(MO, [MaxDivergence, Approximate<MaxDivergence>])],
        (&measurements)
    )
    .into()
}

#[bootstrap(
    name = "make_erasure",
    features("contrib"), arguments(measurement(rust_type = b"null")))]
/// Erase the output of `measurement` (release `None`) with probability `alpha`.
///
/// Maps (epsilon, delta, eta) to (epsilon, (1 - alpha) delta, (1 - alpha) eta).
/// Applied to an epsilon-LDP mechanism, this gives epsilon-LDP with (1 - alpha) tanh(epsilon / 2)-TV.
///
/// # Arguments
/// * `measurement` - a measurement with a `WithTV<MaxDivergence>` or `WithTV<Approximate<MaxDivergence>>` output measure
/// * `alpha` - erasure probability in [0, 1]
#[unsafe(no_mangle)]
pub extern "C" fn opendp_combinators__make_erasure(
    measurement: *const AnyMeasurement,
    alpha: f64,
) -> FfiResult<*mut AnyMeasurement> {
    fn monomorphize<MO: 'static + TVTripleMeasure>(
        measurement: &AnyMeasurement,
        alpha: f64,
    ) -> Fallible<AnyMeasurement>
    where
        MO::Distance: 'static,
    {
        upcast_measure(super::make_erasure(downcast_measure::<WithTV<MO>>(measurement)?, alpha)?)
    }
    let measurement = try_as_ref!(measurement);
    let MO = try_!(inner_measure_type(&measurement.output_measure.type_));
    dispatch!(
        monomorphize,
        [(MO, [MaxDivergence, Approximate<MaxDivergence>])],
        (measurement, alpha)
    )
    .into()
}

#[bootstrap(features("contrib"), returns(c_type = "FfiResult<AnyObject *>"))]
/// Upper bound on the composed privacy profile delta(epsilon) of (epsilon_i, delta_i, eta_i) mechanisms.
///
/// This is the Rust accountant behind `make_tv_composition`, exposed for cross-checking.
///
/// # Arguments
/// * `epsilons` - epsilon of each mechanism
/// * `deltas` - delta of each mechanism
/// * `etas` - eta of each mechanism
/// * `epsilon` - the epsilon at which to evaluate the composed delta
#[allow(dead_code)]
fn tv_composition_delta(epsilons: Vec<f64>, deltas: Vec<f64>, etas: Vec<f64>, epsilon: f64) -> Fallible<f64> {
    let _ = (epsilons, deltas, etas, epsilon);
    panic!("this signature only exists for code generation")
}

#[unsafe(no_mangle)]
pub extern "C" fn opendp_combinators__tv_composition_delta(
    epsilons: *const AnyObject,
    deltas: *const AnyObject,
    etas: *const AnyObject,
    epsilon: f64,
) -> FfiResult<*mut AnyObject> {
    let epsilons = try_!(try_as_ref!(epsilons).downcast_ref::<Vec<f64>>()).clone();
    let deltas = try_!(try_as_ref!(deltas).downcast_ref::<Vec<f64>>()).clone();
    let etas = try_!(try_as_ref!(etas).downcast_ref::<Vec<f64>>()).clone();
    if epsilons.len() != deltas.len() || epsilons.len() != etas.len() {
        return err!(FFI, "epsilons, deltas and etas must have the same length").into();
    }
    let triples: Vec<_> = (0..epsilons.len())
        .map(|i| (epsilons[i], deltas[i], etas[i]))
        .collect();
    super::TVComposition::new(&triples, super::DEFAULT_MAX_SUPPORT)
        .and_then(|c| c.delta(epsilon))
        .map(AnyObject::new)
        .into()
}
