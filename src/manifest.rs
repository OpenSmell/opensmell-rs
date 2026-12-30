//! Reproducibility manifest — every number carries provenance.
//!
//! Unknown fields stay unknown.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Manifest attached to every output. Unknown fields stay unknown.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReproducibilityManifest {
    pub device_id: Option<String>,
    pub session_id: Option<String>,
    pub firmware_version: Option<String>,
    pub calibration_state: Option<String>,
    pub environment: BTreeMap<String, String>,
    pub software_version: String,
    pub feature_version: u32,
    pub model_version: Option<String>,
    pub input_hash: Option<String>,
    pub output_hash: Option<String>,
    pub timestamp_ms: u64,
    pub unknown_fields: BTreeMap<String, String>,
}

impl ReproducibilityManifest {
    pub fn new() -> Self {
        Self {
            device_id: None,
            session_id: None,
            firmware_version: None,
            calibration_state: None,
            environment: BTreeMap::new(),
            software_version: env!("CARGO_PKG_VERSION").to_string(),
            feature_version: crate::FEATURE_DEFINITION_VERSION,
            model_version: None,
            input_hash: None,
            output_hash: None,
            timestamp_ms: now_ms(),
            unknown_fields: BTreeMap::new(),
        }
    }

    pub fn with_device(mut self, device_id: &str) -> Self {
        self.device_id = Some(device_id.to_string());
        self
    }

    pub fn with_session(mut self, session_id: &str) -> Self {
        self.session_id = Some(session_id.to_string());
        self
    }

    pub fn with_environment(mut self, key: &str, value: &str) -> Self {
        self.environment.insert(key.to_string(), value.to_string());
        self
    }

    pub fn with_unknown(mut self, key: &str, value: &str) -> Self {
        self.unknown_fields.insert(key.to_string(), value.to_string());
        self
    }
}

/// Current time in milliseconds since UNIX epoch.
/// Returns 0 on platforms where SystemTime is not available (e.g., WASM).
fn now_ms() -> u64 {
    #[cfg(target_arch = "wasm32")]
    {
        0
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0)
    }
}

impl Default for ReproducibilityManifest {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_has_defaults() {
        let m = ReproducibilityManifest::new();
        assert_eq!(m.feature_version, crate::FEATURE_DEFINITION_VERSION);
        assert!(!m.software_version.is_empty());
        assert!(m.device_id.is_none());
    }

    #[test]
    fn manifest_can_record_unknown() {
        let m = ReproducibilityManifest::new()
            .with_device("dev-001")
            .with_environment("temperature_c", "22.5")
            .with_unknown("custom_field", "custom_value");
        assert_eq!(m.device_id.as_deref(), Some("dev-001"));
        assert_eq!(m.environment.get("temperature_c"), Some(&"22.5".to_string()));
        assert_eq!(
            m.unknown_fields.get("custom_field"),
            Some(&"custom_value".to_string())
        );
    }
}
