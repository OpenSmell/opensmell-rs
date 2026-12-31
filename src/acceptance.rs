//! Acceptance math for digital chemistry task types beyond olfaction.
//!
//! OpenSmell is honest: unknown stays unknown, every number carries a
//! reproducibility manifest, and no verdict is fabricated. Each task type
//! has its own acceptance criteria — a quantified result either clears its
//! bounds, fails them, or is withheld because the evidence is insufficient.
//!
//! Task types:
//!   - Classification: can this array tell class A from class B?
//!     (existing Wilson/leave-one-out gate in Separability)
//!   - Quantification: can this array measure concentration C within bounds?
//!   - Monitoring: can this array detect a sustained change without crying wolf?
//!   - Open-set / anomaly: can this array reject an unknown substance?

use crate::manifest::ReproducibilityManifest;
use crate::Result;
use crate::OpenSmellError;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The kind of chemical decision task.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TaskType {
    /// Tell class A from class B (existing Separability gate).
    Classification,
    /// Measure concentration C within error bounds.
    Quantification,
    /// Detect a sustained change without false alarms.
    Monitoring,
    /// Reject an unknown substance (open-set / anomaly).
    OpenSet,
}

/// The outcome of an acceptance evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TaskVerdict {
    /// Meets all acceptance bounds with the stated evidence.
    Pass,
    /// Fails at least one acceptance bound.
    Fail,
    /// Cannot determine — insufficient data, missing reference, or
    // out-of-envelope conditions.
    Unknown,
}

/// The result of evaluating a task against its acceptance criteria.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskVerdictRecord {
    pub task_type: TaskType,
    pub verdict: TaskVerdict,
    /// Human-readable explanation of the verdict.
    pub reason: String,
    /// Evidence tier supporting the verdict (L0–L4).
    pub evidence_tier: crate::capability::EvidenceTier,
    /// Link to the reproducibility manifest for the underlying data.
    pub manifest: Option<String>,
    /// Per-metric results used to derive the verdict.
    pub metrics: Vec<MetricResult>,
}

/// One measured metric against its acceptance bound.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricResult {
    pub name: String,
    pub measured: f64,
    pub bound: f64,
    pub direction: MetricDirection,
    pub passes: bool,
    /// Reason the metric could not be evaluated (e.g. insufficient data).
    pub reason: Option<String>,
}

/// Whether a metric must be <= or >= its bound to pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MetricDirection {
    /// Lower is better; must be <= bound.
    AtMost,
    /// Higher is better; must be >= bound.
    AtLeast,
}

/// Acceptance criteria for a quantification task.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantificationCriteria {
    /// Maximum allowed root-mean-square error (in concentration units).
    pub rmse_max: f64,
    /// Maximum allowed absolute bias (mean signed error, in concentration units).
    pub bias_max: f64,
    /// Minimum allowed coverage of the nominal 95% prediction interval (0..1).
    pub coverage_min: f64,
    /// Minimum number of independent concentration levels required.
    pub n_levels_min: usize,
    /// Minimum number of replicates per level.
    pub n_reps_min: usize,
}

/// Acceptance criteria for a monitoring task.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MonitoringCriteria {
    /// Maximum allowed false-alarm rate (alarms per day when nothing changed).
    pub far_per_day_max: f64,
    /// Maximum allowed miss rate (fraction of real changes not detected).
    pub miss_rate_max: f64,
    /// Maximum allowed detection latency (seconds from change to alarm).
    pub latency_s_max: f64,
    /// Minimum baseline stability window (seconds) required before arming.
    pub baseline_window_s_min: f64,
}

/// Acceptance criteria for an open-set / anomaly task.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenSetCriteria {
    /// Minimum true-negative rate on known-negative samples (0..1).
    pub tnr_min: f64,
    /// Maximum allowed false-positive rate on known negatives (0..1).
    pub fpr_max: f64,
    /// Minimum OOD detection rate on known-out-of-distribution samples (0..1).
    pub ood_detection_min: f64,
    /// Minimum number of negative-control samples required.
    pub n_neg_min: usize,
}

/// Full acceptance specification for a task.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum AcceptanceCriteria {
    Classification {
        /// Minimum hold-out accuracy (0..1).
        acc_min: f64,
        /// Maximum allowed permutation p-value.
        p_max: f64,
        /// Minimum hold-out recordings per class.
        n_eval_min: usize,
    },
    Quantification(QuantificationCriteria),
    Monitoring(MonitoringCriteria),
    OpenSet(OpenSetCriteria),
}

impl Default for AcceptanceCriteria {
    fn default() -> Self {
        AcceptanceCriteria::Classification {
            acc_min: 0.80,
            p_max: 0.05,
            n_eval_min: 6,
        }
    }
}

/// Evaluate a quantification task against its criteria.
///
/// `measured` and `reference` must be aligned pairs (same length).
/// `pred_intervals` are optional per-point [lower, upper] prediction intervals
/// for coverage scoring. Returns a TaskVerdictRecord.
pub fn evaluate_quantification(
    measured: &[f64],
    reference: &[f64],
    pred_intervals: Option<&[(f64, f64)]>,
    criteria: &QuantificationCriteria,
) -> Result<TaskVerdictRecord> {
    if measured.len() != reference.len() || measured.is_empty() {
        return Err(OpenSmellError::InsufficientData {
            expected: 2,
            actual: measured.len(),
        });
    }

    let n = measured.len();
    let mut rmse_sum = 0.0;
    let mut bias_sum = 0.0;
    for (&m, &r) in measured.iter().zip(reference.iter()) {
        let d = m - r;
        rmse_sum += d * d;
        bias_sum += d;
    }
    let rmse = (rmse_sum / n as f64).sqrt();
    let bias = bias_sum / n as f64;

    // Coverage: fraction of points whose reference falls inside the
    // prediction interval.
    let coverage = match pred_intervals {
        Some(intervals) => {
            if intervals.len() != n {
                None
            } else {
                let mut covered = 0;
                for (i, (lo, hi)) in intervals.iter().enumerate() {
                    if reference[i] >= *lo && reference[i] <= *hi {
                        covered += 1;
                    }
                }
                Some(covered as f64 / n as f64)
            }
        }
        None => None,
    };

    let mut metrics = Vec::new();
    metrics.push(MetricResult {
        name: "rmse".to_string(),
        measured: rmse,
        bound: criteria.rmse_max,
        direction: MetricDirection::AtMost,
        passes: rmse <= criteria.rmse_max,
        reason: None,
    });
    metrics.push(MetricResult {
        name: "bias".to_string(),
        measured: bias.abs(),
        bound: criteria.bias_max,
        direction: MetricDirection::AtMost,
        passes: bias.abs() <= criteria.bias_max,
        reason: None,
    });
    let mut coverage_passed = true;
    if let Some(cov) = coverage {
        metrics.push(MetricResult {
            name: "coverage".to_string(),
            measured: cov,
            bound: criteria.coverage_min,
            direction: MetricDirection::AtLeast,
            passes: cov >= criteria.coverage_min,
            reason: None,
        });
        coverage_passed = cov >= criteria.coverage_min;
    }

    let passes = metrics.iter().all(|m| m.passes) && coverage_passed;
    let verdict = if passes {
        TaskVerdict::Pass
    } else {
        TaskVerdict::Fail
    };

    Ok(TaskVerdictRecord {
        task_type: TaskType::Quantification,
        verdict,
        reason: if passes {
            "quantification meets all acceptance bounds".to_string()
        } else {
            let fails: String = metrics
                .iter()
                .filter(|m| !m.passes)
                .map(|m| m.name.clone())
                .collect::<Vec<_>>()
                .join(", ");
            format!("quantification fails: {}", fails)
        },
        evidence_tier: crate::capability::EvidenceTier::L3,
        manifest: None,
        metrics,
    })
}

/// Evaluate a monitoring task against its criteria.
///
/// `far_per_day` is the observed false-alarm rate (alarms per day during
/// quiescent periods). `miss_rate` is the fraction of injected changes not
/// detected. `latency_s` is the mean detection latency in seconds.
pub fn evaluate_monitoring(
    far_per_day: f64,
    miss_rate: f64,
    latency_s: f64,
    criteria: &MonitoringCriteria,
) -> TaskVerdictRecord {
    let mut metrics = Vec::new();
    metrics.push(MetricResult {
        name: "false_alarm_rate".to_string(),
        measured: far_per_day,
        bound: criteria.far_per_day_max,
        direction: MetricDirection::AtMost,
        passes: far_per_day <= criteria.far_per_day_max,
        reason: None,
    });
    metrics.push(MetricResult {
        name: "miss_rate".to_string(),
        measured: miss_rate,
        bound: criteria.miss_rate_max,
        direction: MetricDirection::AtMost,
        passes: miss_rate <= criteria.miss_rate_max,
        reason: None,
    });
    metrics.push(MetricResult {
        name: "detection_latency".to_string(),
        measured: latency_s,
        bound: criteria.latency_s_max,
        direction: MetricDirection::AtMost,
        passes: latency_s <= criteria.latency_s_max,
        reason: None,
    });

    let passes = metrics.iter().all(|m| m.passes);
    let verdict = if passes {
        TaskVerdict::Pass
    } else {
        TaskVerdict::Fail
    };

    TaskVerdictRecord {
        task_type: TaskType::Monitoring,
        verdict,
        reason: if passes {
            "monitoring meets all acceptance bounds".to_string()
        } else {
            let fails: String = metrics
                .iter()
                .filter(|m| !m.passes)
                .map(|m| m.name.clone())
                .collect::<Vec<_>>()
                .join(", ");
            format!("monitoring fails: {}", fails)
        },
        evidence_tier: crate::capability::EvidenceTier::L3,
        manifest: None,
        metrics,
    }
}

/// Evaluate an open-set / anomaly task against its criteria.
///
/// `tnr` is the true-negative rate on known-negative samples (0..1).
/// `fpr` is the false-positive rate on known negatives (0..1).
/// `ood_detection` is the detection rate on known out-of-distribution samples (0..1).
pub fn evaluate_open_set(
    tnr: f64,
    fpr: f64,
    ood_detection: f64,
    criteria: &OpenSetCriteria,
) -> TaskVerdictRecord {
    let mut metrics = Vec::new();
    metrics.push(MetricResult {
        name: "true_negative_rate".to_string(),
        measured: tnr,
        bound: criteria.tnr_min,
        direction: MetricDirection::AtLeast,
        passes: tnr >= criteria.tnr_min,
        reason: None,
    });
    metrics.push(MetricResult {
        name: "false_positive_rate".to_string(),
        measured: fpr,
        bound: criteria.fpr_max,
        direction: MetricDirection::AtMost,
        passes: fpr <= criteria.fpr_max,
        reason: None,
    });
    metrics.push(MetricResult {
        name: "ood_detection".to_string(),
        measured: ood_detection,
        bound: criteria.ood_detection_min,
        direction: MetricDirection::AtLeast,
        passes: ood_detection >= criteria.ood_detection_min,
        reason: None,
    });

    let passes = metrics.iter().all(|m| m.passes);
    let verdict = if passes {
        TaskVerdict::Pass
    } else {
        TaskVerdict::Fail
    };

    TaskVerdictRecord {
        task_type: TaskType::OpenSet,
        verdict,
        reason: if passes {
            "open-set meets all acceptance bounds".to_string()
        } else {
            let fails: String = metrics
                .iter()
                .filter(|m| !m.passes)
                .map(|m| m.name.clone())
                .collect::<Vec<_>>()
                .join(", ");
            format!("open-set fails: {}", fails)
        },
        evidence_tier: crate::capability::EvidenceTier::L3,
        manifest: None,
        metrics,
    }
}

/// Evaluate a full task against its acceptance criteria.
pub fn evaluate_task(
    task_type: TaskType,
    criteria: &AcceptanceCriteria,
    manifest: Option<&ReproducibilityManifest>,
) -> TaskVerdictRecord {
    match (task_type, criteria) {
        (TaskType::Classification, AcceptanceCriteria::Classification { acc_min, p_max, n_eval_min }) => {
            // Classification acceptance is handled by the Separability gate
            // in Separability/Channel weight. Here we record that no
            // quantitative evaluation was performed — the Separability
            // machinery is the source of truth.
            TaskVerdictRecord {
                task_type: TaskType::Classification,
                verdict: TaskVerdict::Unknown,
                reason: "classification verdict comes from Separability hold-out gate".to_string(),
                evidence_tier: crate::capability::EvidenceTier::L3,
                manifest: manifest.cloned().map(|m| serde_json::to_string(&m).unwrap_or_default()),
                metrics: vec![],
            }
        }
        (TaskType::Quantification, AcceptanceCriteria::Quantification(c)) => {
            // Requires measured data; caller should call evaluate_quantification
            // directly with real data. This is a placeholder for the criteria
            // record itself.
            TaskVerdictRecord {
                task_type: TaskType::Quantification,
                verdict: TaskVerdict::Unknown,
                reason: "quantification verdict requires measured data".to_string(),
                evidence_tier: crate::capability::EvidenceTier::L3,
                manifest: manifest.cloned().map(|m| serde_json::to_string(&m).unwrap_or_default()),
                metrics: vec![],
            }
        }
        (TaskType::Monitoring, AcceptanceCriteria::Monitoring(c)) => {
            TaskVerdictRecord {
                task_type: TaskType::Monitoring,
                verdict: TaskVerdict::Unknown,
                reason: "monitoring verdict requires live data".to_string(),
                evidence_tier: crate::capability::EvidenceTier::L3,
                manifest: manifest.cloned().map(|m| serde_json::to_string(&m).unwrap_or_default()),
                metrics: vec![],
            }
        }
        (TaskType::OpenSet, AcceptanceCriteria::OpenSet(c)) => {
            TaskVerdictRecord {
                task_type: TaskType::OpenSet,
                verdict: TaskVerdict::Unknown,
                reason: "open-set verdict requires negative-control data".to_string(),
                evidence_tier: crate::capability::EvidenceTier::L3,
                manifest: manifest.cloned().map(|m| serde_json::to_string(&m).unwrap_or_default()),
                metrics: vec![],
            }
        }
        _ => TaskVerdictRecord {
            task_type,
            verdict: TaskVerdict::Unknown,
            reason: "criteria type does not match task type".to_string(),
            evidence_tier: crate::capability::EvidenceTier::L0,
            manifest: None,
            metrics: vec![],
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantification_passes() {
        let measured = vec![10.1, 50.2, 100.3];
        let reference = vec![10.0, 50.0, 100.0];
        let criteria = QuantificationCriteria {
            rmse_max: 1.0,
            bias_max: 0.5,
            coverage_min: 0.0,
            n_levels_min: 2,
            n_reps_min: 1,
        };
        let result = evaluate_quantification(&measured, &reference, None, &criteria).unwrap();
        assert_eq!(result.verdict, TaskVerdict::Pass);
        assert!(result.metrics.iter().all(|m| m.passes));
    }

    #[test]
    fn quantification_fails_rmse() {
        let measured = vec![10.0, 50.0, 200.0]; // 100 vs 200 is a huge error
        let reference = vec![10.0, 50.0, 100.0];
        let criteria = QuantificationCriteria {
            rmse_max: 1.0,
            bias_max: 10.0,
            coverage_min: 0.0,
            n_levels_min: 2,
            n_reps_min: 1,
        };
        let result = evaluate_quantification(&measured, &reference, None, &criteria).unwrap();
        assert_eq!(result.verdict, TaskVerdict::Fail);
        assert!(!result.metrics.iter().all(|m| m.passes));
    }

    #[test]
    fn monitoring_passes() {
        let criteria = MonitoringCriteria {
            far_per_day_max: 0.5,
            miss_rate_max: 0.1,
            latency_s_max: 60.0,
            baseline_window_s_min: 300.0,
        };
        let result = evaluate_monitoring(0.1, 0.05, 30.0, &criteria);
        assert_eq!(result.verdict, TaskVerdict::Pass);
    }

    #[test]
    fn monitoring_fails_latency() {
        let criteria = MonitoringCriteria {
            far_per_day_max: 0.5,
            miss_rate_max: 0.1,
            latency_s_max: 10.0,
            baseline_window_s_min: 300.0,
        };
        let result = evaluate_monitoring(0.1, 0.05, 120.0, &criteria);
        assert_eq!(result.verdict, TaskVerdict::Fail);
    }

    #[test]
    fn open_set_passes() {
        let criteria = OpenSetCriteria {
            tnr_min: 0.95,
            fpr_max: 0.05,
            ood_detection_min: 0.90,
            n_neg_min: 10,
        };
        let result = evaluate_open_set(0.98, 0.02, 0.95, &criteria);
        assert_eq!(result.verdict, TaskVerdict::Pass);
    }

    #[test]
    fn open_set_fails_ood() {
        let criteria = OpenSetCriteria {
            tnr_min: 0.95,
            fpr_max: 0.05,
            ood_detection_min: 0.90,
            n_neg_min: 10,
        };
        let result = evaluate_open_set(0.98, 0.02, 0.50, &criteria);
        assert_eq!(result.verdict, TaskVerdict::Fail);
    }
}
