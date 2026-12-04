use std::collections::HashSet;
use std::convert::TryFrom;
use std::iter::FromIterator;
use std::os::raw::c_char;

use crate::core::{FfiResult, Function, IntoAnyMeasurementFfiResultExt, Measurement, PrivacyMap};
use crate::error::Fallible;
use crate::ffi::any::{AnyDomain, AnyMeasure, AnyMeasurement, AnyMetric, AnyObject, Downcast};
use crate::ffi::util::{Type, c_bool, to_bool};
use crate::traits::Hashable;

use super::{
    make_randomized_response_bool_tv, make_randomized_response_erasure,
    make_randomized_response_tv,
};

#[unsafe(no_mangle)]
pub extern "C" fn opendp_measurements__make_randomized_response_bool_tv(
    prob: f64,
    constant_time: c_bool,
) -> FfiResult<*mut AnyMeasurement> {
    make_randomized_response_bool_tv(prob, to_bool(constant_time))
        .into_any()
        .into()
}

#[unsafe(no_mangle)]
pub extern "C" fn opendp_measurements__make_randomized_response_tv(
    categories: *const AnyObject,
    prob: f64,
    T: *const c_char,
) -> FfiResult<*mut AnyMeasurement> {
    fn monomorphize<T: Hashable>(categories: *const AnyObject, prob: f64) -> Fallible<AnyMeasurement> {
        let categories = try_as_ref!(categories).downcast_ref::<Vec<T>>()?.clone();
        make_randomized_response_tv::<T>(HashSet::from_iter(categories), prob).into_any()
    }
    let T_ = try_!(Type::try_from(T));
    dispatch!(monomorphize, [(T_, @hashable)], (categories, prob)).into()
}

#[unsafe(no_mangle)]
pub extern "C" fn opendp_measurements__make_randomized_response_erasure(
    epsilon: f64,
    eta: f64,
) -> FfiResult<*mut AnyMeasurement> {
    // Option<bool> does not cross the FFI boundary, so box the bool in an AnyObject
    fn erased(epsilon: f64, eta: f64) -> Fallible<AnyMeasurement> {
        let m = make_randomized_response_erasure(epsilon, eta)?;
        let function = m.function.clone();
        let privacy_map = m.privacy_map.clone();
        Measurement::new(
            AnyDomain::new(m.input_domain.clone()),
            AnyMetric::new(m.input_metric.clone()),
            AnyMeasure::new(m.output_measure.clone()),
            Function::new_fallible(move |arg: &AnyObject| {
                let out = function.eval(arg.downcast_ref::<bool>()?)?;
                Ok(AnyObject::new(out.map(AnyObject::new)))
            }),
            PrivacyMap::new_fallible(move |d_in: &AnyObject| {
                let d_in = if let Ok(d) = d_in.downcast_ref::<u32>() {
                    *d
                } else {
                    let d = *d_in.downcast_ref::<i32>()?;
                    u32::try_from(d).map_err(|_| err!(FailedMap, "d_in must be non-negative"))?
                };
                Ok(AnyObject::new(privacy_map.eval(&d_in)?))
            }),
        )
    }
    erased(epsilon, eta).into()
}
