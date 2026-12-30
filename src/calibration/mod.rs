use serde::{Deserialize, Serialize};
use crate::{Result, OpenSmellError};

use crate::anomaly::EngineConfig;

/// Stream cadence the engine assumes by default (10 Hz) — matches
/// `dual.rs::SAMPLE_PERIOD_S`. The `*_at` fit variants let a deployment state
/// its real cadence instead of assuming 10 Hz.
pub const SAMPLE_PERIOD_S: f64 = 0.1;

/// Calibration profile for a sensor rig.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationProfile {
    /// Per-channel R0 baseline values.
    pub r0: Vec<f64>,
    /// Per-channel baseline standard deviation.
    pub baseline_std: Vec<f64>,
    /// Number of baseline samples used.
    pub baseline_samples: usize,
    /// Timestamp of calibration.
    pub timestamp: f64,
    /// Device identifier.
    pub device_id: String,
    /// Sensor cartridge IDs (for razor-blade tracking).
    pub cartridge_ids: Vec<String>,
    /// Calibration quality score (0.0-1.0).
    pub quality: f64,
    /// Phase-2 device profile: physics/decision knobs tuned on this device plus
    /// the verification evidence that made it deployable (0-FA on held-out
    /// clean seconds). Kept local-first; only the class physics is synced.
    #[serde(default)]
    pub verification: DeviceCalibrationProfile,
}

/// Per-device calibration-transfer profile (Phase 2).
///
/// Local-first: every field here is fitted/verified *on the device itself*.
/// The sync layer publishes only [`DeviceCalibrationProfile::class_physics`]
/// to the fleet (shared across a sensor cartridge type); the R (`baseline_std`)
/// and verification metadata always stay local, since Phase-1.3 showed
/// transplanting another device's noise floor destroys the 20 ms false-alarm
/// ceiling. Serialized/deserialized as part of [`CalibrationProfile`], so a
/// physical store or Data Hub connector round-trips the whole thing.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct DeviceCalibrationProfile {
    /// Class-level physics shared by this cartridge/sensor type: process walk
    /// noise (q_state), parameter walk (q_param), desorption memory (τ), and
    /// response exponent (α) where a sweep exists. The only synced part.
    pub class_physics: Option<EngineConfig>,
    /// Wall-clock persistence gate (seconds) that verified-to-0-FA, if the
    /// verdict used one (the dual `--confirm-s` / EWMA confirmation window).
    pub confirm_s: f64,
    /// Minimum corroborating channels for a verdict.
    pub min_channels: usize,
    /// Clean window length (seconds) used to fit the profile on first boot.
    pub warmup_s: f64,
    /// Held-out clean verified till (unix seconds) and the measured 0-FA / FA
    /// per month over it, before alarming is allowed to arm.
    pub verified_clean_until: f64,
    pub verified_fa_per_month: f64,
    /// True once verification passed (0-FA over a clean window that was *not*
    /// part of the fit) and alarming may arm.
    pub verified: bool,
}

/// Sensor swap event record.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwapEvent {
    /// Timestamp of swap.
    pub timestamp: f64,
    /// Device ID.
    pub device_id: String,
    /// Channel index that was swapped.
    pub channel: usize,
    /// Old cartridge ID.
    pub old_cartridge: String,
    /// New cartridge ID.
    pub new_cartridge: String,
    /// Whether calibration was transferred successfully.
    pub transfer_success: bool,
    /// Post-swap verification score.
    pub verification_score: f64,
}

/// Calibration engine for sensor cartridge swaps.
pub struct Calibrator {
    /// Current calibration profile.
    pub profile: CalibrationProfile,
    /// History of swap events.
    swap_history: Vec<SwapEvent>,
}

impl Calibrator {
    /// Create a new calibrator with zero-calibration baseline.
    /// This is the v0 approach: 30 min in normal air, no reference chemicals.
    pub fn zero_calibration(device_id: String, n_channels: usize) -> Self {
        Self {
            profile: CalibrationProfile {
                r0: vec![0.0; n_channels],
                baseline_std: vec![1.0; n_channels],
                baseline_samples: 0,
                timestamp: 0.0,
                device_id,
                cartridge_ids: vec![String::new(); n_channels],
                quality: 0.0,
                verification: DeviceCalibrationProfile::default(),
            },
            swap_history: Vec::new(),
        }
    }

    /// Update baseline from calibration samples (zero-calibration or reference-based).
    pub fn calibrate(&mut self, samples: &[Vec<f64>], timestamp: f64) -> Result<()> {
        if samples.is_empty() {
            return Err(OpenSmellError::InsufficientData { expected: 1, actual: 0 });
        }
        let n_channels = samples[0].len();
        let baseline_end = (samples.len() as f64 * 0.15) as usize;
        let baseline_end = baseline_end.max(1);

        let mut r0 = Vec::with_capacity(n_channels);
        let mut std = Vec::with_capacity(n_channels);

        for ch in 0..n_channels {
            let mut vals: Vec<f64> = samples[..baseline_end]
                .iter()
                .map(|s| s[ch])
                .filter(|v| v.is_finite() && *v > 0.0)
                .collect();
            vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let median = if vals.len().is_multiple_of(2) {
                (vals[vals.len() / 2 - 1] + vals[vals.len() / 2]) / 2.0
            } else {
                vals[vals.len() / 2]
            };
            let mean = vals.iter().sum::<f64>() / vals.len() as f64;
            let variance = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / vals.len() as f64;
            r0.push(median);
            std.push(variance.sqrt());
        }

        // Quality score: based on baseline stability
        let mean_cv: f64 = std.iter().zip(r0.iter())
            .map(|(&s, &r)| if r > 0.0 { s / r } else { 1.0 })
            .sum::<f64>() / n_channels as f64;
        let quality = (1.0 - mean_cv).max(0.0).min(1.0);

        self.profile = CalibrationProfile {
            r0,
            baseline_std: std,
            baseline_samples: baseline_end,
            timestamp,
            device_id: self.profile.device_id.clone(),
            cartridge_ids: self.profile.cartridge_ids.clone(),
            quality,
            verification: self.profile.verification.clone(),
        };
        Ok(())
    }

    /// Phase-2 verification gate: mark a profile deployable only after a clean
    /// window *not used in the fit* measured `fa_per_month` under the profile's
    /// physics. Until `verified`, a deployment must not arm alarming.
    pub fn verify(&mut self, fa_per_month: f64, until: f64) {
        self.profile.verification.verified_fa_per_month = fa_per_month;
        self.profile.verification.verified_clean_until = until;
        self.profile.verification.verified = fa_per_month < 1.0; // ≤ 1 FA s/mo
    }

    /// Execute a sensor cartridge swap.
    /// Returns the new calibration profile after transfer.
    pub fn swap_cartridge(
        &mut self,
        channel: usize,
        new_cartridge_id: String,
        timestamp: f64,
    ) -> Result<SwapEvent> {
        if channel >= self.profile.r0.len() {
            return Err(OpenSmellError::InvalidChannelCount {
                got: channel + 1,
                expected: self.profile.r0.len(),
            });
        }

        let old_cartridge = self.profile.cartridge_ids[channel].clone();

        // Calibration transfer strategy:
        // 1. Keep R0 from old cartridge (warm sensor has stable baseline)
        // 2. Reset std to default (new sensor needs new baseline)
        // 3. Mark as needing re-baseline
        let transfer_success = true; // Always succeeds for MOX (same model)
        let verification_score = 0.5; // Needs re-baseline to reach full quality

        self.profile.cartridge_ids[channel] = new_cartridge_id.clone();
        self.profile.baseline_std[channel] = 1.0; // Reset std
        self.profile.quality *= 0.8; // Reduce quality until re-baseline

        let event = SwapEvent {
            timestamp,
            device_id: self.profile.device_id.clone(),
            channel,
            old_cartridge,
            new_cartridge: new_cartridge_id,
            transfer_success,
            verification_score,
        };
        self.swap_history.push(event.clone());
        Ok(event)
    }

    /// Get fleet status: which cartridges need replacement.
    pub fn cartridge_status(&self) -> Vec<CartridgeStatus> {
        self.profile.r0.iter().enumerate().map(|(i, &r0)| {
            CartridgeStatus {
                channel: i,
                cartridge_id: self.profile.cartridge_ids[i].clone(),
                r0,
                baseline_std: self.profile.baseline_std[i],
                age_hours: 0.0, // Would need swap history to compute
                needs_replacement: false,
            }
        }).collect()
    }

    /// Normalize a reading using current calibration.
    pub fn normalize(&self, raw: &[f64]) -> Vec<f64> {
        raw.iter().zip(self.profile.r0.iter())
            .map(|(&rs, &r0)| if r0 > 0.0 { (rs - r0) / r0 } else { 0.0 })
            .collect()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CartridgeStatus {
    pub channel: usize,
    pub cartridge_id: String,
    pub r0: f64,
    pub baseline_std: f64,
    pub age_hours: f64,
    pub needs_replacement: bool,
}

/// Cross-device calibration: align features between different rigs.
pub struct CrossDeviceCalibrator {
    /// Reference device calibration.
    reference: CalibrationProfile,
    /// Target device calibration.
    target: CalibrationProfile,
    /// Per-channel gain alignment.
    gain_map: Vec<f64>,
}

impl CrossDeviceCalibrator {
    /// Create a new cross-device calibrator from reference and target profiles.
    pub fn new(reference: CalibrationProfile, target: CalibrationProfile) -> Self {
        let n = reference.r0.len().min(target.r0.len());
        let mut gain_map = Vec::with_capacity(n);
        for i in 0..n {
            let gain = if target.r0[i] > 0.0 {
                reference.r0[i] / target.r0[i]
            } else { 1.0 };
            gain_map.push(gain);
        }
        Self { reference, target, gain_map }
    }

    /// Align a feature vector from target device to reference device space.
    pub fn align(&self, features: &[f64]) -> Vec<f64> {
        features.iter().zip(self.gain_map.iter())
            .map(|(&f, &g)| f * g)
            .collect()
    }

    /// Reference device calibration profile.
    pub fn reference(&self) -> &CalibrationProfile {
        &self.reference
    }

    /// Target device calibration profile.
    pub fn target(&self) -> &CalibrationProfile {
        &self.target
    }

    /// Alignment quality score (0.0-1.0).
    pub fn alignment_quality(&self) -> f64 {
        let mean_gain = self.gain_map.iter().sum::<f64>() / self.gain_map.len() as f64;
        let variance = self.gain_map.iter()
            .map(|g| (g - mean_gain).powi(2))
            .sum::<f64>() / self.gain_map.len() as f64;
        // Good alignment: gains are close to 1.0 and consistent
        let closeness = 1.0 / (1.0 + (mean_gain - 1.0).abs());
        let consistency = 1.0 / (1.0 + variance.sqrt());
        (closeness + consistency) / 2.0
    }
}

/// Physics-derived engine tuning from calibration data.
///
/// Replaces the engineer-guessed defaults in `EngineConfig` with values
/// estimated from the sensor's own window:
/// - `q_state`  — state process noise, from the first-differenced baseline
///   variance (`Var(Δy)/2` for a drifted random-walk level; an over-bound when
///   measurement noise dominates, which keeps the state filter able to follow
///   real events instead of pinning on noise).
/// - `q_param`  — parameter-walk noise, from the drift path's first-difference
///   variance distributed over the underlying 10 Hz cadence (so a 24 h drift
///   history normalizes into a per-sample variance ≪ `q_state`).
/// - `tau_s`    — per-channel desorption time constants from an exponential fit
///   of the post-exposure recovery tail (meters the adsorption-memory
///   transient's `m` decay).
/// - `alpha`    — per-channel power-law exponents from the log-log slope of
///   known-concentration response pairs (1.0 = linear).
/// - `baseline_std` — per-channel calibrated σ of the baseline window.
///
/// `apply` writes the fitted values into an `EngineConfig`, so a deployment
/// gets physics-based process noise, adsorption memory, and response shape
/// instead of constants.
#[derive(Debug, Clone, Default)]
pub struct AutoTune {
    pub q_state: f64,
    pub q_param: f64,
    pub baseline_std: Vec<f64>,
    pub tau_s: Vec<f64>,
    pub alpha: Vec<f64>,
}

fn channel_mean(samples: &[Vec<f64>], i: usize) -> f64 {
    samples.iter().map(|s| s[i]).sum::<f64>() / samples.len() as f64
}

fn channel_variance(samples: &[Vec<f64>], i: usize) -> f64 {
    let mean = channel_mean(samples, i);
    samples.iter().map(|s| (s[i] - mean).powi(2)).sum::<f64>() / samples.len() as f64
}

impl AutoTune {
    /// Fit the baseline-derived knobs (`q_state`, `baseline_std`) from a
    /// steady calibration window (same input shape as
    /// `DualKalmanEngine::calibrate_baseline`).
    pub fn from_baseline(samples: &[Vec<f64>]) -> Result<Self> {
        if samples.is_empty() {
            return Err(OpenSmellError::InsufficientData { expected: 1, actual: 0 });
        }
        if samples.len() < 2 {
            // Need at least two samples for a first difference.
            return Err(OpenSmellError::InsufficientData { expected: 2, actual: samples.len() });
        }
        let c = samples[0].len();
        for s in samples {
            if s.len() != c {
                return Err(OpenSmellError::InvalidChannelCount { got: s.len(), expected: c });
            }
        }
        // First-difference variance per channel: for a level x that random-walks
        // with process noise Q and iid measurement noise σ², Var(Δy) = 2Q + 2σ²,
        // so Q = Var(Δy)/2 − σ². We report the roadmap's upper-bound form
        // Var(Δ)/2 and clamp at a floor derived from the measurement noise, so a
        // nearly-flat baseline never pins the state filter rigidly.
        let n = samples.len() - 1;
        let sigma2: Vec<f64> = (0..c).map(|i| channel_variance(samples, i)).collect();
        let mut q_state = 0.0;
        for i in 0..c {
            let mut d2 = 0.0;
            for w in samples.windows(2) {
                let d = w[1][i] - w[0][i];
                d2 += d * d;
            }
            d2 /= n as f64;
            let floor = (sigma2[i] * 1e-3).max(1e-6);
            let qi = (d2 / 2.0).max(floor);
            q_state += qi;
        }
        q_state /= c as f64;
        let q_state = q_state.max(1e-6);

        Ok(Self {
            q_state,
            q_param: 1e-6,
            baseline_std: (0..c).map(|i| sigma2[i].sqrt()).collect(),
            tau_s: Vec::new(),
            alpha: Vec::new(),
        })
    }

    /// Fit `q_param` from a drift path: `(time_seconds, per-channel level)`
    /// samples of how the baseline wandered (e.g. hourly medians over 24 h).
    /// The per-sample walk variance is the drift path's first-difference
    /// variance divided by the number of samples each gap spans at the
    /// detector's reference cadence (default 10 Hz).
    pub fn with_drift(&mut self, drift: &[(f64, Vec<f64>)]) -> Result<&mut Self> {
        self.with_drift_at(drift, SAMPLE_PERIOD_S)
    }

    /// `with_drift` at a real sampling cadence `period_s` (seconds). Fitted
    /// `q_param` is quoted per sample at that cadence — the caller should set
    /// `EngineConfig::sample_period_s` to the same `period_s` so the engine's
    /// `dt/period` scaling reproduces the physical per-second drift rate.
    pub fn with_drift_at(&mut self, drift: &[(f64, Vec<f64>)], period_s: f64) -> Result<&mut Self> {
        if drift.len() < 2 {
            return Err(OpenSmellError::InsufficientData { expected: 2, actual: drift.len() });
        }
        let c = self.baseline_std.len();
        if c == 0 {
            return Err(OpenSmellError::InsufficientData { expected: 1, actual: 0 });
        }
        let period = period_s.max(1e-6);
        let mut q = 0.0;
        let mut gap_samples = 0.0;
        for w in drift.windows(2) {
            let (t0, l0) = (&w[0].0, &w[0].1);
            let (t1, l1) = (&w[1].0, &w[1].1);
            if t1 <= t0 {
                continue;
            }
            gap_samples += (t1 - t0) / period;
            for i in 0..c {
                let d = l1[i] - l0[i];
                q += d * d;
            }
        }
        gap_samples = gap_samples.max(1.0);
        let q = (q / (gap_samples * c.max(1) as f64)).max(1e-8);
        self.q_param = q.min(self.q_state.max(q * 10.0));
        Ok(self)
    }

    /// Fit per-channel desorption time constants (seconds) from the
    /// post-exposure recovery tail (the sensor "still smells" decay). For each
    /// channel the exponential's baseline cancels in the first difference
    /// (`y(t)−y(t+Δt) = A·e^(−t/τ)·(1−e^(−Δt/τ))`), so `ln(Δy)` is regressed
    /// against t and τ = −Δt/slope without estimating the asymptote.
    pub fn with_desorption(&mut self, tail: &[Vec<f64>]) -> Result<&mut Self> {
        self.with_desorption_at(tail, SAMPLE_PERIOD_S)
    }

    /// `with_desorption` at a real sampling cadence `period_s` (seconds) — the
    /// time axis of the points `(k·period_s, ln Δy)` regressed for τ.
    /// Recovered τ is in physical seconds regardless of cadence.
    pub fn with_desorption_at(&mut self, tail: &[Vec<f64>], period_s: f64) -> Result<&mut Self> {
        if tail.len() < 3 {
            return Err(OpenSmellError::InsufficientData { expected: 3, actual: tail.len() });
        }
        let c = tail[0].len();
        let period = period_s.max(1e-6);
        self.tau_s = (0..c)
            .map(|i| {
                let mut pts: Vec<(f64, f64)> = tail
                    .windows(2)
                    .enumerate()
                    .filter_map(|(k, w)| {
                        let d = w[0][i] - w[1][i];
                        if d > 1e-9 {
                            Some((k as f64 * period, d.ln()))
                        } else {
                            None
                        }
                    })
                    .collect();
                if pts.len() < 3 {
                    return default_tau_s();
                }
                pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
                let n = pts.len();
                let t_mean = pts.iter().map(|p| p.0).sum::<f64>() / n as f64;
                let u_mean = pts.iter().map(|p| p.1).sum::<f64>() / n as f64;
                let mut num = 0.0;
                let mut den = 0.0;
                for &(t, u) in &pts {
                    num += (t - t_mean) * (u - u_mean);
                    den += (t - t_mean).powi(2);
                }
                if den.abs() < 1e-12 {
                    return default_tau_s();
                }
                let slope = num / den;
                if slope >= 0.0 {
                    // No decay (or growth) → no useful memory; keep the default.
                    return default_tau_s();
                }
                let tau = -1.0 / slope;
                tau.clamp(1.0, 3600.0)
            })
            .collect();
        Ok(self)
    }

    /// Fit per-channel power-law exponents from known-concentration response
    /// pairs `(x, y)`: `y = g·x^α`, so a log-log slope of the pairs is α.
    /// At least two pairs per channel are needed; a monotone fit is enforced
    /// by clamping to the physically-sensible exponent range.
    pub fn with_response(&mut self, pairs: &[(Vec<f64>, Vec<f64>)]) -> Result<&mut Self> {
        if pairs.len() < 2 {
            return Err(OpenSmellError::InsufficientData { expected: 2, actual: pairs.len() });
        }
        let c = pairs[0].0.len();
        self.alpha = (0..c)
            .map(|i| {
                let mut logx: Vec<f64> = Vec::new();
                let mut logy: Vec<f64> = Vec::new();
                for (x, y) in pairs {
                    let (xi, yi) = (x[i], y[i]);
                    if xi > 0.0 && yi > 0.0 {
                        logx.push(xi.ln());
                        logy.push(yi.ln());
                    }
                }
                if logx.len() < 2 {
                    return default_alpha_s();
                }
                let n = logx.len();
                let sx = logx.iter().sum::<f64>() / n as f64;
                let sy = logy.iter().sum::<f64>() / n as f64;
                let mut num = 0.0;
                let mut den = 0.0;
                for k in 0..n {
                    num += (logx[k] - sx) * (logy[k] - sy);
                    den += (logx[k] - sx).powi(2);
                }
                if den.abs() < 1e-12 {
                    return default_alpha_s();
                }
                let alpha = num / den;
                alpha.clamp(0.1, 3.0)
            })
            .collect();
        Ok(self)
    }

    /// Write the fitted values into an `EngineConfig`. The adsorption and
    /// response feature switches themselves stay as configured — only their
    /// physics parameters are overridden from the calibration data.
    pub fn apply(&self, config: &mut EngineConfig) {
        config.q_state = self.q_state;
        config.q_param = self.q_param;
        if !self.tau_s.is_empty() {
            config.adsorption.tau_s = self.tau_s.clone();
            config.adsorption.tau_default_s = self.tau_s[0];
        }
        if !self.alpha.is_empty() {
            config.response.alpha = self.alpha.clone();
            config.response.alpha_default = self.alpha[0];
        }
    }
}

fn default_tau_s() -> f64 {
    300.0
}

fn default_alpha_s() -> f64 {
    1.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rand_walk(n: usize, q: f64, sigma: f64) -> Vec<Vec<f64>> {
        // Deterministic-ish pseudo-random walk wrapped as a 1-channel series:
        // x_{t+1} = x_t + w, y = x + v; w~N(0,q), v~N(0,sigma²).
        let mut x = 0.0;
        let mut out = Vec::with_capacity(n);
        for k in 0..n {
            // LCG noise in [-1,1].
            let w = ((k as u64 * 2654435761 % 1000) as f64 / 1000.0 - 0.5) * 2.0;
            let v = (((k as u64 * 40503 % 1000) as f64 / 1000.0) - 0.5) * 2.0;
            x += w * q.sqrt();
            let y = x + v * sigma;
            out.push(vec![y]);
        }
        out
    }

    #[test]
    fn baseline_infers_q_state_scale() {
        // A strong random walk (Q = 1e-3) plus modest measurement noise must
        // infer q_state ~ 1e-3 (first-difference variance / 2 dominates).
        let series = rand_walk(2000, 1e-3, 0.03);
        let t = AutoTune::from_baseline(&series).unwrap();
        assert!(
            (t.q_state - 1e-3).abs() / 1e-3 < 0.5,
            "q_state {:.4} should sit near 1e-3",
            t.q_state
        );
        assert_eq!(t.baseline_std.len(), 1);
    }

    #[test]
    fn baseline_empty_is_error() {
        let r = AutoTune::from_baseline(&[]);
        assert!(r.is_err());
    }

    #[test]
    fn drift_path_infers_q_param() {
        let mut t = AutoTune {
            q_state: 1e-3,
            baseline_std: vec![1.0],
            ..Default::default()
        };
        // 24 h drift: baseline wanders by ±0.2 once an hour, so the per-second
        // drift rate is tiny and the per-10Hz-sample variance smaller still.
        let mut drift = Vec::with_capacity(25);
        for k in 0..25 {
            let lev = 1.0 + 0.2 * ((k as f64 * 0.7).sin());
            drift.push((k as f64 * 3600.0, vec![lev]));
        }
        t.with_drift(&drift).unwrap();
        assert!(
            t.q_param > 0.0 && t.q_param < t.q_state,
            "drift-derived q_param {:.2e} must be positive and ≪ q_state",
            t.q_param
        );
    }

    #[test]
    fn tau_least_squares_recovers_desorption_constant() {
        // True τ = 50 s: y = 1 + exp(-t/50) over 120 s at 10 Hz.
        let tau_true = 50.0;
        let tail: Vec<Vec<f64>> = (0..1200)
            .map(|k| {
                let t = k as f64 * SAMPLE_PERIOD_S;
                vec![1.0 + (-t / tau_true).exp()]
            })
            .collect();
        let mut t = AutoTune {
            baseline_std: vec![1.0],
            ..Default::default()
        };
        t.with_desorption(&tail).unwrap();
        assert_eq!(t.tau_s.len(), 1);
        assert!(
            (t.tau_s[0] - tau_true).abs() < 10.0,
            "recovered τ {} vs true {tau_true}",
            t.tau_s[0]
        );
    }

    #[test]
    fn tau_recovery_is_cadence_invariant_in_seconds() {
        // Recovered τ is a physical time constant: fitting the same 120 s tail
        // sampled every 0.1 s or every 0.5 s must yield the same τ.
        let tau_true = 50.0;
        let recover = |period: f64| -> f64 {
            let n = (120.0 / period) as usize;
            let tail: Vec<Vec<f64>> = (0..n)
                .map(|k| {
                    let t = k as f64 * period;
                    vec![1.0 + (-t / tau_true).exp()]
                })
                .collect();
            let mut t = AutoTune {
                baseline_std: vec![1.0],
                ..Default::default()
            };
            t.with_desorption_at(&tail, period).unwrap();
            t.tau_s[0]
        };
        let t10 = recover(SAMPLE_PERIOD_S);
        let t50 = recover(0.5);
        assert!((t10 - tau_true).abs() < 10.0, "10 Hz fit recovers {t10}");
        assert!((t50 - tau_true).abs() < 10.0, "0.5 s-cadence fit recovers {t50}");
        assert!(
            (t10 - t50).abs() < 5.0,
            "recovered τ must not depend on cadence (0.1→{t10}, 0.5→{t50})"
        );
    }

    #[test]
    fn drift_q_scales_with_cadence_keeping_per_second_rate() {
        // `with_drift_at(period)` quotes q per sample: over a fixed wall-clock
        // drift the per-second rate must be identical at any sampling cadence,
        // i.e. q(period)/period is constant.
        let mut drift = Vec::with_capacity(25);
        for k in 0..25 {
            let lev = 1.0 + 0.2 * ((k as f64 * 0.7).sin());
            drift.push((k as f64 * 3600.0, vec![lev]));
        }
        let mut fast = AutoTune {
            q_state: 1e-3,
            baseline_std: vec![1.0],
            ..Default::default()
        };
        fast.with_drift_at(&drift, SAMPLE_PERIOD_S).unwrap();
        let mut slow = AutoTune {
            q_state: 1e-3,
            baseline_std: vec![1.0],
            ..Default::default()
        };
        slow.with_drift_at(&drift, 1.0).unwrap();
        let rate_fast = fast.q_param / SAMPLE_PERIOD_S;
        let rate_slow = slow.q_param / 1.0;
        assert!(
            (rate_fast - rate_slow).abs() / rate_fast.max(1e-12) < 1e-6,
            "per-second drift rate must be cadence-invariant ({rate_fast} vs {rate_slow})"
        );
    }

    #[test]
    fn alpha_loglog_recovers_exponent() {
        // True α = 0.5: y = 2·x^0.5 at known levels x = 1, 4, 16.
        let mut t = AutoTune::default();
        let pairs = vec![
            (vec![1.0], vec![2.0]),
            (vec![4.0], vec![4.0]),
            (vec![16.0], vec![8.0]),
        ];
        t.with_response(&pairs).unwrap();
        assert_eq!(t.alpha.len(), 1);
        assert!(
            (t.alpha[0] - 0.5).abs() < 1e-9,
            "log-log slope {} should be 0.5",
            t.alpha[0]
        );
    }

    #[test]
    fn apply_writes_physic_based_config() {
        let mut config = EngineConfig::default();
        config.adsorption.enabled = true;
        config.response.power_law_enabled = true;
        let tuned = AutoTune {
            q_state: 2.5e-3,
            q_param: 1.2e-8,
            baseline_std: vec![0.03],
            tau_s: vec![42.0],
            alpha: vec![0.6],
        };
        tuned.apply(&mut config);
        assert_eq!(config.q_state, 2.5e-3);
        assert_eq!(config.q_param, 1.2e-8);
        assert_eq!(config.adsorption.tau_s, vec![42.0]);
        assert_eq!(config.response.alpha, vec![0.6]);
        // Feature switches stay caller-controlled (auto-tune only fills params).
        assert!(config.adsorption.enabled);
        assert!(config.response.power_law_enabled);
    }

    #[test]
    fn verification_gate_arms_only_under_budget() {
        let mut c = Calibrator::zero_calibration("dev-1".into(), 3);
        let samples = vec![vec![1000.0, 900.0, 800.0]; 40];
        c.calibrate(&samples, 1000.0).unwrap();

        c.verify(931.4, 2000.0);
        assert!(!c.profile.verification.verified);
        assert_eq!(c.profile.verification.verified_fa_per_month, 931.4);

        c.verify(0.0, 3000.0);
        assert!(c.profile.verification.verified);
        assert_eq!(c.profile.verification.verified_clean_until, 3000.0);

        let round = serde_json::to_value(&c.profile).unwrap();
        let back: CalibrationProfile = serde_json::from_value(round).unwrap();
        assert!(back.verification.verified);
    }
}

/// Fit power law ``rr = a * C^b`` via log-log linear regression.
/// Returns (a, b, n_points).
pub fn fit_power_law(rr: &[f64], concentrations: &[f64]) -> Result<CalibrationFit> {
    if rr.len() != concentrations.len() || rr.len() < 2 {
        return Err(OpenSmellError::Calibration(
            "need at least 2 matching rr/concentration pairs".to_string(),
        ));
    }

    let mut sum_x = 0.0_f64;
    let mut sum_y = 0.0_f64;
    let mut sum_xx = 0.0_f64;
    let mut sum_xy = 0.0_f64;
    let n = rr.len() as f64;

    for (&r, &c) in rr.iter().zip(concentrations.iter()) {
        if r <= 0.0 || c <= 0.0 {
            continue;
        }
        let x = c.ln();
        let y = r.ln();
        sum_x += x;
        sum_y += y;
        sum_xx += x * x;
        sum_xy += x * y;
    }

    let denom = n * sum_xx - sum_x * sum_x;
    if denom.abs() < 1e-12 {
        return Err(OpenSmellError::Calibration(
            "concentrations have zero variance".to_string(),
        ));
    }

    let b = (n * sum_xy - sum_x * sum_y) / denom;
    let log_a = (sum_y - b * sum_x) / n;
    let a = log_a.exp();

    Ok(CalibrationFit { a, b, n_points: rr.len() })
}

/// Invert concentration from rr: ``C = (rr / a)^(1/b)``.
pub fn invert_concentration(rr: f64, a: f64, b: f64) -> f64 {
    if a <= 0.0 || b.abs() < 1e-9 || rr <= 0.0 {
        return 0.0;
    }
    (rr / a).powf(1.0 / b)
}

/// Quick calibration from a single reference point (b = -0.5 nominal MOX).
pub fn calibrate_quick(rr_at_reference: f64, reference_ppm: f64) -> Result<CalibrationFit> {
    if rr_at_reference <= 0.0 || reference_ppm <= 0.0 {
        return Err(OpenSmellError::Calibration(
            "reference values must be positive".to_string(),
        ));
    }
    let b = -0.5;
    let a = rr_at_reference / reference_ppm.powf(b);
    Ok(CalibrationFit { a, b, n_points: 1 })
}

/// Result of a power-law calibration fit.
#[derive(Debug, Clone, serde::Serialize)]
pub struct CalibrationFit {
    pub a: f64,
    pub b: f64,
    pub n_points: usize,
}
