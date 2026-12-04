use crate::core::{FfiResult, IntoAnyMeasurementFfiResultExt};
use crate::domains::AtomDomain;
use crate::error::Fallible;
use crate::ffi::any::{AnyDomain, AnyMeasurement, AnyMetric, Downcast};
use crate::metrics::AbsoluteDistance;

#[unsafe(no_mangle)]
pub extern "C" fn opendp_measurements__make_staircase(
    input_domain: *const AnyDomain,
    input_metric: *const AnyMetric,
    epsilon: f64,
    gamma: f64,
    sensitivity: f64,
) -> FfiResult<*mut AnyMeasurement> {
    fn inner(
        input_domain: &AnyDomain,
        input_metric: &AnyMetric,
        epsilon: f64,
        gamma: f64,
        sensitivity: f64,
    ) -> Fallible<AnyMeasurement> {
        let input_domain = input_domain.downcast_ref::<AtomDomain<f64>>()?.clone();
        let input_metric = input_metric.downcast_ref::<AbsoluteDistance<f64>>()?.clone();
        super::make_staircase(input_domain, input_metric, epsilon, gamma, sensitivity).into_any()
    }
    inner(
        try_as_ref!(input_domain),
        try_as_ref!(input_metric),
        epsilon,
        gamma,
        sensitivity,
    )
    .into()
}
