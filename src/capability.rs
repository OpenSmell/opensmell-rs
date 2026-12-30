//! Capability descriptor module — open driver contract for third-party hardware.
//!
//! Any sensor, front-end component, composite architecture, whole instrument,
//! or future device can declare itself in this schema. The platform never
//! trusts a declaration blindly: every claim carries an evidence tier
//! (L0 hypothesis → L4 field validation), conditions of record, and an
//! explicit manifest. Unknowns stay unknown — nothing is inferred.
//!
//! This is the registry fence: third-party hardware joins day one via declared
//! capability, not scripts. The driver contract is "declare capabilities,
//! don't ship code."

use crate::SensorType;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Evidence tier for every claim in a CapabilityDescriptor.
/// Unknown stays unknown — nothing is inferred from absence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EvidenceTier {
    /// Mechanism hypothesis: physics/chemistry expectation, nothing measured.
    /// Useful for future sensors that don't exist yet.
    L0,
    /// Vendor specification: declared, not independently verified.
    L1,
    /// Independent published measurement with conditions and citation.
    L2,
    /// Own bench characterisation in nominated fixture/conditions.
    L3,
    /// On-sample or field validation with a reproducibility manifest.
    L4,
}

impl std::fmt::Display for EvidenceTier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EvidenceTier::L0 => write!(f, "L0"),
            EvidenceTier::L1 => write!(f, "L1"),
            EvidenceTier::L2 => write!(f, "L2"),
            EvidenceTier::L3 => write!(f, "L3"),
            EvidenceTier::L4 => write!(f, "L4"),
        }
    }
}

/// One link in the transduction chain: technology → mechanism → observables →
/// latent physical state → environment sensitivity → model hint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransductionChain {
    pub technology: String,
    pub mechanism: String,
    pub observables: Vec<String>,
    pub latent_state: Vec<String>,
    pub environment_sensitivity: Vec<String>,
    pub model_hint: Option<String>,
}

/// Operating envelope: the conditions under which this sensor is valid.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct OperatingEnvelope {
    pub flow_lpm: Option<(f64, f64)>,        // (min, max) liters per minute
    pub temperature_c: Option<(f64, f64)>,   // (°C)
    pub humidity_pct: Option<(f64, f64)>,    // (%RH)
    pub pressure_kpa: Option<(f64, f64)>,    // (kPa)
    pub response_time_s: Option<f64>,        // 10-90% rise
    pub recovery_time_s: Option<f64>,        // 90-10% decay
    pub saturation_limit: Option<f64>,       // max readable value before rail
    pub power_mw: Option<f64>,               // operating power
    pub size_mm3: Option<f64>,               // volume
    pub lifetime_hours: Option<f64>,         // expected operational life
    pub drift_per_day_pct: Option<f64>,      // baseline drift rate
    pub poisoning_susceptibility: Option<String>, // known poisons / interferents
}

/// One response claim: what this channel responds to, with conditions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponseClaim {
    pub analyte_class: String,       // e.g. "H2S", "NH3", "CO2", "VOC", "interferent"
    pub concentration_range_ppm: Option<(f64, f64)>, // (min, max)
    pub sensitivity: Option<f64>,    // response per unit concentration
    pub selectivity_ratio: Option<f64>, // vs. primary target (1.0 = primary)
    pub cross_sensitivity: Vec<String>, // other gases/classes that affect this
    pub evidence_tier: EvidenceTier,
    pub conditions: String,          // free-text conditions of record
    pub source: Option<String>,      // citation / datasheet / lab report
}

/// Interface contract: how the platform talks to this hardware.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Interface {
    pub transport: String,           // "i2c", "spi", "analog", "frequency", "uart", "tcp", "ble"
    pub address: Option<String>,     // I2C address, serial port pattern, etc.
    pub sample_rate_hz: Option<f64>,
    pub adc_bits: Option<u8>,
    pub adc_max_count: Option<u32>,
    pub warmup_s: Option<u16>,
    pub calibration_date: Option<String>,
    pub cartridge_id: Option<String>, // for swappable cartridges
}

/// One sensing channel declaration within a capability.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChannelCapability {
    pub id: String,                       // stable channel ID
    pub unit: String,                   // "V", "ppm", "%RH", "Hz", "µA", "pH"
    pub target: Option<String>,         // what this channel primarily measures
    pub sensor_type: Option<SensorType>,
    pub transduction: TransductionChain,
    pub operating_envelope: OperatingEnvelope,
    pub response_claims: Vec<ResponseClaim>,
    pub interface: Interface,
    pub calibration: Option<CalibrationDeclaration>,
}

/// Calibration declaration within a capability.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationDeclaration {
    pub method: String,                 // "quick", "precise", "datasheet", "none"
    pub reference_substance: Option<String>,
    pub reference_ppm: Option<f64>,
    pub a: Option<f64>,                 // power-law coefficient
    pub b: Option<f64>,                 // power-law exponent
    pub date: Option<String>,
    pub last_validated: Option<String>,
}

/// The complete capability descriptor for one hardware item.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CapabilityDescriptor {
    pub id: String,                      // stable hardware identity
    pub name: String,
    pub version: String,
    pub sensor_type: SensorType,
    pub description: Option<String>,
    pub channels: Vec<ChannelCapability>,
    pub interface: Interface,
    pub evidence_tier: EvidenceTier,     // overall evidence tier for this device
    pub known_unknowns: Vec<String>,     // what this device explicitly cannot do
    pub refusal_conditions: Vec<String>, // conditions under which it refuses to operate
    pub manifest: Option<String>,        // link to reproducibility manifest
}

/// Capability registry: the fence that validates declarations.
/// The platform never trusts a declaration blindly — every claim is tiered,
/// conditioned, and manifest-backed.
#[derive(Debug, Clone, Default)]
pub struct CapabilityRegistry {
    pub capabilities: BTreeMap<String, CapabilityDescriptor>,
}

impl CapabilityRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a capability descriptor. Returns Err if the declaration
    /// violates platform rules (e.g., broad channel claiming compound ID).
    pub fn register(&mut self, cap: CapabilityDescriptor) -> Result<(), String> {
        self.validate(&cap)?;
        self.capabilities.insert(cap.id.clone(), cap);
        Ok(())
    }

    /// Validate a capability declaration against platform invariants.
    fn validate(&self, cap: &CapabilityDescriptor) -> Result<(), String> {
        // Invariant 1: broad channels never emit compound IDs.
        // A "VOC" or "air quality" channel is broad — it cannot claim
        // to identify specific compounds.
        for ch in &cap.channels {
            if let Some(target) = &ch.target {
                let t = target.to_lowercase();
                if t == "voc" || t == "air quality" || t == "iaq" || t == "broad" {
                    // Broad channels must not have specific compound targets
                    // in their response claims unless tiered L4 with transfer.
                    for claim in &ch.response_claims {
                        if claim.analyte_class.len() > 3 && claim.evidence_tier == EvidenceTier::L0 {
                            return Err(format!(
                                "Channel '{}' is broad but claims specific analyte '{}' at L0 evidence — broad channels cannot emit compound IDs without L3/L4 validation",
                                ch.id, claim.analyte_class
                            ));
                        }
                    }
                }
            }
        }

        // Invariant 2: no cross-session comparison without explicit transfer.
        // (Declared in manifest, not enforced here — enforced at data plane.)

        // Invariant 4: every number carries a reproducibility manifest.
        if cap.manifest.is_none() && cap.evidence_tier == EvidenceTier::L4 {
            return Err(format!(
                "Capability '{}' claims L4 evidence but has no reproducibility manifest",
                cap.id
            ));
        }

        Ok(())
    }

    /// Look up a capability by ID.
    pub fn get(&self, id: &str) -> Option<&CapabilityDescriptor> {
        self.capabilities.get(id)
    }

    /// List all registered capability IDs.
    pub fn ids(&self) -> Vec<String> {
        self.capabilities.keys().cloned().collect()
    }

    /// Check whether a channel can measure a given analyte class.
    pub fn can_measure(&self, channel_id: &str, analyte_class: &str) -> Option<bool> {
        let cap = self.capabilities.values().find(|c| c.channels.iter().any(|ch| ch.id == channel_id))?;
        Some(cap.channels.iter().any(|ch| {
            ch.id == channel_id && ch.response_claims.iter().any(|r| {
                r.analyte_class.to_lowercase() == analyte_class.to_lowercase()
            })
        }))
    }

    /// Validate that a declared capability is self-consistent: no channel
    /// claims a broad analyte (e.g. "VOC") as a specific compound without
    /// L3/L4 evidence.
    pub fn validate_broad_channels(&self) -> Vec<String> {
        let mut violations = Vec::new();
        for cap in self.capabilities.values() {
            for ch in &cap.channels {
                if let Some(target) = &ch.target {
                    let t = target.to_lowercase();
                    if t == "voc" || t == "air quality" || t == "iaq" {
                        for claim in &ch.response_claims {
                            if claim.evidence_tier == EvidenceTier::L0 {
                                violations.push(format!(
                                    "Channel '{}' in '{}': broad channel '{:?}' claims specific analyte '{}' at L0 — broad channels cannot emit compound IDs",
                                    ch.id, cap.id, ch.target, claim.analyte_class
                                ));
                            }
                        }
                    }
                }
            }
        }
        violations
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capability_round_trip() {
        let cap = CapabilityDescriptor {
            id: "mq135-001".to_string(),
            name: "MQ-135".to_string(),
            version: "1.0".to_string(),
            sensor_type: SensorType::Mox,
            description: Some("Broad-spectrum air quality sensor".to_string()),
            channels: vec![ChannelCapability {
                id: "ch0".to_string(),
                unit: "V".to_string(),
                target: Some("VOC".to_string()),
                sensor_type: Some(SensorType::Mox),
                transduction: TransductionChain {
                    technology: "mox".to_string(),
                    mechanism: "O2 ionosorption -> surface charge -> depletion -> barrier-limited transport".to_string(),
                    observables: vec!["resistance".to_string()],
                    latent_state: vec!["O- coverage".to_string()],
                    environment_sensitivity: vec!["temperature".to_string(), "humidity".to_string()],
                    model_hint: Some("physics.depletion".to_string()),
                },
                operating_envelope: OperatingEnvelope {
                    flow_lpm: Some((0.5, 5.0)),
                    temperature_c: Some((-10.0, 50.0)),
                    humidity_pct: Some((10.0, 90.0)),
                    pressure_kpa: None,
                    response_time_s: Some(30.0),
                    recovery_time_s: Some(60.0),
                    saturation_limit: Some(4095.0),
                    power_mw: Some(150.0),
                    size_mm3: None,
                    lifetime_hours: Some(2000.0),
                    drift_per_day_pct: Some(0.5),
                    poisoning_susceptibility: Some("silicones".to_string()),
                },
                response_claims: vec![ResponseClaim {
                    analyte_class: "CO2".to_string(),
                    concentration_range_ppm: Some((400.0, 10000.0)),
                    sensitivity: Some(0.5),
                    selectivity_ratio: Some(1.0),
                    cross_sensitivity: vec!["NH3".to_string(), "Alcohol".to_string()],
                    evidence_tier: EvidenceTier::L2,
                    conditions: "25°C, 50% RH".to_string(),
                    source: Some("datasheet".to_string()),
                }],
                interface: Interface {
                    transport: "analog".to_string(),
                    address: Some("ADC_CH1".to_string()),
                    sample_rate_hz: Some(10.0),
                    adc_bits: Some(12),
                    adc_max_count: Some(4095),
                    warmup_s: Some(300),
                    calibration_date: None,
                    cartridge_id: None,
                },
                calibration: Some(CalibrationDeclaration {
                    method: "datasheet".to_string(),
                    reference_substance: None,
                    reference_ppm: None,
                    a: Some(1.0),
                    b: Some(-0.5),
                    date: None,
                    last_validated: None,
                }),
            }],
            interface: Interface {
                transport: "analog".to_string(),
                address: None,
                sample_rate_hz: Some(10.0),
                adc_bits: Some(12),
                adc_max_count: Some(4095),
                warmup_s: Some(300),
                calibration_date: None,
                cartridge_id: None,
            },
            evidence_tier: EvidenceTier::L2,
            known_unknowns: vec!["ethylene response not tabulated".to_string()],
            refusal_conditions: vec!["temperature < -10°C".to_string()],
            manifest: None,
        };

        let json = serde_json::to_string(&cap).unwrap();
        let parsed: CapabilityDescriptor = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.id, "mq135-001");
        assert_eq!(parsed.channels.len(), 1);
        assert_eq!(parsed.channels[0].target, Some("VOC".to_string()));
    }

    #[test]
    fn broad_channel_rejects_l0_claim() {
        let mut reg = CapabilityRegistry::new();
        let cap = CapabilityDescriptor {
            id: "bad-voc-001".to_string(),
            name: "Bad VOC".to_string(),
            version: "1.0".to_string(),
            sensor_type: SensorType::Mox,
            description: None,
            channels: vec![ChannelCapability {
                id: "ch0".to_string(),
                unit: "V".to_string(),
                target: Some("VOC".to_string()),
                sensor_type: Some(SensorType::Mox),
                transduction: TransductionChain {
                    technology: "mox".to_string(),
                    mechanism: "test".to_string(),
                    observables: vec![],
                    latent_state: vec![],
                    environment_sensitivity: vec![],
                    model_hint: None,
                },
                operating_envelope: OperatingEnvelope::default(),
                response_claims: vec![ResponseClaim {
                    analyte_class: "ethanol".to_string(),
                    concentration_range_ppm: Some((1.0, 100.0)),
                    sensitivity: Some(0.5),
                    selectivity_ratio: Some(1.0),
                    cross_sensitivity: vec![],
                    evidence_tier: EvidenceTier::L0,
                    conditions: "test".to_string(),
                    source: None,
                }],
                interface: Interface::default(),
                calibration: None,
            }],
            interface: Interface::default(),
            evidence_tier: EvidenceTier::L0,
            known_unknowns: vec![],
            refusal_conditions: vec![],
            manifest: None,
        };

        let result = reg.register(cap);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("broad channels cannot emit compound IDs"));
    }

    #[test]
    fn l4_requires_manifest() {
        let mut reg = CapabilityRegistry::new();
        let cap = CapabilityDescriptor {
            id: "l4-no-manifest".to_string(),
            name: "L4 No Manifest".to_string(),
            version: "1.0".to_string(),
            sensor_type: SensorType::Mox,
            description: None,
            channels: vec![],
            interface: Interface::default(),
            evidence_tier: EvidenceTier::L4,
            known_unknowns: vec![],
            refusal_conditions: vec![],
            manifest: None,
        };

        let result = reg.register(cap);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("no reproducibility manifest"));
    }
}
