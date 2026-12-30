//! Per-channel normalization to [0,1] with clipping flags.
//!
//! The OPU input expects [0,1] per channel. Normalization is configurable:
//! min/max scaling or saturation-aware scaling. Clipping is visible, never
//! silent.

use crate::OpenSmellError;
use crate::Result;

/// Normalization parameters.
#[derive(Debug, Clone, Default)]
pub struct NormalizationParams {
    /// If Some, values >= this raw ADC count are clipped/saturated.
    pub adc_max: Option<f64>,
    /// If Some, scale raw values to [0,1] using this max instead of adc_max.
    pub scale_max: Option<f64>,
    /// If Some, floor below which values are treated as 0.
    pub floor: Option<f64>,
}

/// Normalize one channel's raw readings to [0,1].
/// Returns (normalized_values, clipped_flags).
pub fn normalize_channel(
    raw: &[f64],
    params: &NormalizationParams,
) -> Result<(Vec<f64>, Vec<bool>)> {
    let scale_max = params
        .scale_max
        .or(params.adc_max)
        .unwrap_or(4095.0);
    if scale_max <= 0.0 {
        return Err(OpenSmellError::Normalization(
            "scale_max must be positive".to_string(),
        ));
    }
    let floor = params.floor.unwrap_or(0.0);

    let mut normalized = Vec::with_capacity(raw.len());
    let mut clipped = Vec::with_capacity(raw.len());

    for &v in raw {
        let is_clipped = params.adc_max.map_or(false, |am| v >= am);
        clipped.push(is_clipped);

        let n = if v <= floor {
            0.0
        } else {
            (v - floor) / scale_max
        };
        normalized.push(n.clamp(0.0, 1.0));
    }

    Ok((normalized, clipped))
}

/// Normalize all channels of a reading.
pub fn normalize_reading(
    reading: &[f64],
    params: &NormalizationParams,
) -> Result<(Vec<f64>, Vec<bool>)> {
    normalize_channel(reading, params)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_to_unit_range() {
        let raw = vec![0.0, 2048.0, 4095.0, 8191.0];
        let params = NormalizationParams {
            adc_max: Some(4095.0),
            scale_max: None,
            floor: None,
        };
        let (norm, clipped) = normalize_channel(&raw, &params).unwrap();
        assert!((norm[0] - 0.0).abs() < 1e-6);
        assert!((norm[1] - 0.5).abs() < 1e-3);
        assert!((norm[2] - 1.0).abs() < 1e-6);
        assert!((norm[3] - 1.0).abs() < 1e-6);
        assert_eq!(clipped, vec![false, false, true, true]);
    }

    #[test]
    fn adc_max_optional() {
        let raw = vec![100.0, 200.0, 300.0];
        let params = NormalizationParams {
            adc_max: None,
            scale_max: Some(300.0),
            floor: None,
        };
        let (norm, clipped) = normalize_channel(&raw, &params).unwrap();
        assert!((norm[0] - 0.3333).abs() < 1e-4);
        assert!((norm[2] - 1.0).abs() < 1e-6);
        assert_eq!(clipped, vec![false, false, false]);
    }

    #[test]
    fn floor_zeroes_below() {
        let raw = vec![0.0, 50.0, 100.0];
        let params = NormalizationParams {
            adc_max: Some(100.0),
            scale_max: None,
            floor: Some(50.0),
        };
        let (norm, _) = normalize_channel(&raw, &params).unwrap();
        assert_eq!(norm[0], 0.0);
        assert_eq!(norm[1], 0.0);
        assert!((norm[2] - 0.5).abs() < 1e-6);
    }
}
