//! C ABI bindings over opensmell-rs core.
//!
//! Exposed as `opensmell_ffi` for embedded/ESP32/C consumers.
//! All functions are `extern "C"` with `#[no_mangle]`.
//! Strings are returned as heap-allocated `*mut c_char` that the caller
//! must free with `osmell_string_free`.
//! Arrays are passed as `*const f64` + `len` and results are written
//! into caller-provided output buffers.

use crate::{
    calibrate_quick, feature_count, feature_names, fit_power_law, invert_concentration,
    normalize_channel, NormalizationParams,
};
use crate::FeatureGroup;
use std::ffi::CString;
use std::slice;

/// Free a string allocated by osmell_string_new.
#[no_mangle]
pub extern "C" fn osmell_string_free(s: *mut std::os::raw::c_char) {
    if s.is_null() {
        return;
    }
    unsafe {
        drop(CString::from_raw(s));
    }
}

/// Get the canonical feature count for a channel count: 28*c + c*(c-1)/2 + 4.
#[no_mangle]
pub extern "C" fn osmell_feature_count(n_channels: std::os::raw::c_int) -> std::os::raw::c_int {
    feature_count(n_channels as usize) as std::os::raw::c_int
}

/// Normalize readings to [0,1] with clipping flags.
///
/// `reading` is `n` raw ADC values. `out_normalized` and `out_clipped`
    /// must have room for `n` values each. Returns 0 on success, -1 on error.
#[no_mangle]
pub extern "C" fn osmell_normalize_reading(
    reading: *const f64,
    n: std::os::raw::c_int,
    adc_max: *const f64,   // optional, NULL = none
    scale_max: *const f64, // optional, NULL = none
    floor: *const f64,     // optional, NULL = none
    out_normalized: *mut f64,
    out_clipped: *mut i8,
) -> std::os::raw::c_int {
    if reading.is_null() || out_normalized.is_null() || out_clipped.is_null() {
        return -1;
    }

    let params = NormalizationParams {
        adc_max: if adc_max.is_null() { None } else { Some(unsafe { *adc_max }) },
        scale_max: if scale_max.is_null() { None } else { Some(unsafe { *scale_max }) },
        floor: if floor.is_null() { None } else { Some(unsafe { *floor }) },
    };

    let raw = unsafe { slice::from_raw_parts(reading, n as usize) };
    match normalize_channel(raw, &params) {
        Ok((normalized, clipped)) => {
            unsafe {
                for i in 0..n {
                    *out_normalized.add(i as usize) = normalized[i as usize];
                    *out_clipped.add(i as usize) = if clipped[i as usize] { 1 } else { 0 };
                }
            }
            0
        }
        Err(_) => -1,
    }
}

/// Fit power law rr = a * C^b via log-log linear regression.
///
/// `rr` and `concentrations` are arrays of length `n`. Returns 0 on success,
/// -1 on error. Outputs `a` and `b` via pointers.
#[no_mangle]
pub extern "C" fn osmell_fit_power_law(
    rr: *const f64,
    concentrations: *const f64,
    n: std::os::raw::c_int,
    out_a: *mut f64,
    out_b: *mut f64,
) -> std::os::raw::c_int {
    if rr.is_null() || concentrations.is_null() || out_a.is_null() || out_b.is_null() {
        return -1;
    }

    let rr_slice = unsafe { slice::from_raw_parts(rr, n as usize) };
    let c_slice = unsafe { slice::from_raw_parts(concentrations, n as usize) };

    match fit_power_law(rr_slice, c_slice) {
        Ok(cal) => {
            unsafe {
                *out_a = cal.a;
                *out_b = cal.b;
            }
            0
        }
        Err(_) => -1,
    }
}

/// Invert concentration from rr: C = (rr / a)^(1/b).
#[no_mangle]
pub extern "C" fn osmell_invert_concentration(
    rr: f64,
    a: f64,
    b: f64,
) -> f64 {
    invert_concentration(rr, a, b)
}

/// Quick calibration from a single reference point (b = -0.5 nominal MOX).
///
/// Returns 0 on success, -1 on error. Outputs `a` and `b` via pointers.
#[no_mangle]
pub extern "C" fn osmell_calibrate_quick(
    rr_at_reference: f64,
    reference_ppm: f64,
    out_a: *mut f64,
    out_b: *mut f64,
) -> std::os::raw::c_int {
    if out_a.is_null() || out_b.is_null() {
        return -1;
    }

    match calibrate_quick(rr_at_reference, reference_ppm) {
        Ok(cal) => {
            unsafe {
                *out_a = cal.a;
                *out_b = cal.b;
            }
            0
        }
        Err(_) => -1,
    }
}

/// Get feature names for a channel count. Returns a null-terminated array of
/// null-terminated C strings. Caller must free each string with
/// `osmell_string_free` and the array with `osmell_free_ptr`.
///
/// `out_names` must have room for `feature_count(n_channels)` pointers.
#[no_mangle]
pub extern "C" fn osmell_feature_names(
    n_channels: std::os::raw::c_int,
    out_names: *mut *mut std::os::raw::c_char,
) -> std::os::raw::c_int {
    if out_names.is_null() {
        return -1;
    }

    let names = feature_names(&crate::FeatureGroup::all(), n_channels as usize);
    unsafe {
        for (i, name) in names.iter().enumerate() {
            match CString::new(name.as_str()) {
                Ok(c_str) => *out_names.add(i) = c_str.into_raw(),
                Err(_) => return -1,
            }
        }
    }
    names.len() as std::os::raw::c_int
}

/// Free a pointer returned by osmell_feature_names.
#[no_mangle]
pub extern "C" fn osmell_free_ptr(ptr: *mut std::os::raw::c_void) {
    if ptr.is_null() {
        return;
    }
    unsafe {
        drop(Box::from_raw(ptr));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_normalize_reading() {
        let raw = vec![0.0, 2048.0, 4095.0];
        let mut normalized = vec![0.0; 3];
        let mut clipped = vec![0i8; 3];

        let ret = unsafe {
            osmell_normalize_reading(
                raw.as_ptr(),
                raw.len() as std::os::raw::c_int,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                normalized.as_mut_ptr(),
                clipped.as_mut_ptr(),
            )
        };
        assert_eq!(ret, 0);
        assert!((normalized[0] - 0.0).abs() < 1e-6);
        assert!((normalized[1] - 0.5).abs() < 1e-3);
        assert!((normalized[2] - 1.0).abs() < 1e-6);
        assert_eq!(clipped, vec![0, 0, 0]);

        // With adc_max set, 4095 should clip
        let mut clipped2 = vec![0i8; 3];
        let ret2 = unsafe {
            osmell_normalize_reading(
                raw.as_ptr(),
                raw.len() as std::os::raw::c_int,
                &4095.0f64 as *const f64,
                std::ptr::null(),
                std::ptr::null(),
                normalized.as_mut_ptr(),
                clipped2.as_mut_ptr(),
            )
        };
        assert_eq!(ret2, 0);
        assert_eq!(clipped2, vec![0, 0, 1]);
    }

    #[test]
    fn abi_fit_power_law() {
        let rr = vec![17.446954 * 10.0_f64.powf(-0.450045),
                      17.446954 * 50.0_f64.powf(-0.450045),
                      17.446954 * 100.0_f64.powf(-0.450045)];
        let conc = vec![10.0, 50.0, 100.0];
        let mut a = 0.0;
        let mut b = 0.0;

        let ret = unsafe {
            osmell_fit_power_law(
                rr.as_ptr(),
                conc.as_ptr(),
                rr.len() as std::os::raw::c_int,
                &mut a,
                &mut b,
            )
        };
        assert_eq!(ret, 0);
        assert!((a - 17.446954).abs() / 17.446954 < 0.01);
        assert!((b - (-0.450045)).abs() / 0.450045 < 0.01);
    }

    #[test]
    fn abi_invert_concentration() {
        let rr = 17.446954 * 50.0_f64.powf(-0.450045);
        let c = invert_concentration(rr, 17.446954, -0.450045);
        assert!((c - 50.0).abs() / 50.0 < 0.01);
    }

    #[test]
    fn abi_calibrate_quick() {
        let mut a = 0.0;
        let mut b = 0.0;
        let ret = unsafe {
            osmell_calibrate_quick(10.0, 100.0, &mut a, &mut b)
        };
        assert_eq!(ret, 0);
        let expected_a = 10.0 / 100.0_f64.powf(-0.5);
        assert!((a - expected_a).abs() / expected_a < 0.01);
        assert!((b - (-0.5)).abs() < 1e-9);
    }
}
