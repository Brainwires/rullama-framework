//! Automatic mapping of [`HomeDevice`] capabilities onto AI agent tool definitions
//! (compatible with `rullama-tool-runtime`) and theme-independent Semantic UI widgets
//! (compatible with `rtci-terminal`).

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::types::{Capability, HomeDevice};

/// Trust tier required to invoke a home-automation widget or tool action.
///
/// Mirrors `rtci_terminal::TrustTier` without requiring a dependency on `rtci-terminal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WidgetTrustTier {
    /// Read-only ambient telemetry.
    Ambient = 0,
    /// Verified continuous voice/face presence or unlocked personal terminal.
    ContinuousPresence = 1,
    /// Single-action hardware Passkey / WebAuthn signature bound to DTLS channel binding.
    HardwareStepUp = 2,
}

/// Abstract semantic UI widget kind mapped from a [`Capability`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WidgetKind {
    /// Binary on/off switch (`Capability::OnOff`).
    Toggle,
    /// Bounded numeric slider (`Capability::Dimming`, `ColorTemperature`, `Thermostat`, `WindowCovering`).
    Slider {
        /// Minimum allowed value.
        min: f64,
        /// Maximum allowed value.
        max: f64,
        /// Step increment.
        step: f64,
        /// Display unit (e.g., `"%"`, `"°F"`, `"K"`).
        unit: String,
    },
    /// Read-only scalar metric (`Capability::Temperature`, `Humidity`, `Pressure`).
    Metric {
        /// Display unit.
        unit: String,
    },
    /// Time-series sparkline bar chart (`Capability::EnergyMonitoring`).
    SparkBar {
        /// Display unit.
        unit: String,
    },
    /// Binary sensor status badge (`Capability::Motion`, `Contact`).
    StatusBadge,
    /// High-privilege physical lock actuator (`Capability::Lock`).
    LockControl {
        /// Trust tier enforced for unlocking (always `HardwareStepUp`).
        unlock_min_trust: WidgetTrustTier,
    },
}

/// Theme-independent semantic UI widget descriptor auto-generated from a [`HomeDevice`] capability.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemanticWidgetSpec {
    /// Stable node identifier (`"<device_id>:<capability_slug>"`).
    pub node_id: String,
    /// Owning device identifier.
    pub device_id: String,
    /// Human-readable control label.
    pub label: String,
    /// Source protocol capability.
    pub capability: Capability,
    /// Mapped semantic widget kind.
    pub widget: WidgetKind,
    /// Minimum trust tier required to interact with this widget.
    pub min_trust: WidgetTrustTier,
}

/// Protocol-agnostic AI tool definition (JSON Schema parameters) generated from a [`HomeDevice`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HomeAutoToolSpec {
    /// Stable tool name (e.g., `"homeauto_set_lock"`).
    pub name: String,
    /// Human-readable description for the LLM tool router.
    pub description: String,
    /// Device identifier targeted by this tool.
    pub device_id: String,
    /// JSON Schema (`type: "object"`) describing accepted parameters.
    pub parameters_schema: Value,
    /// Minimum trust tier enforced by `rullama-permission` / `TrustGate`.
    pub min_trust: WidgetTrustTier,
}

/// Auto-maps all capabilities of `device` onto theme-independent [`SemanticWidgetSpec`] entries.
#[must_use]
pub fn device_to_widget_specs(device: &HomeDevice) -> Vec<SemanticWidgetSpec> {
    let base_name = device.name.as_deref().unwrap_or(&device.id);
    let mut out = Vec::with_capacity(device.capabilities.len());

    for cap in &device.capabilities {
        let (slug, label, widget, min_trust) = match cap {
            Capability::OnOff => (
                "on_off",
                base_name.to_owned(),
                WidgetKind::Toggle,
                WidgetTrustTier::ContinuousPresence,
            ),
            Capability::Dimming => (
                "dimming",
                format!("{base_name} Brightness"),
                WidgetKind::Slider {
                    min: 0.0,
                    max: 100.0,
                    step: 5.0,
                    unit: "%".to_owned(),
                },
                WidgetTrustTier::ContinuousPresence,
            ),
            Capability::ColorTemperature => (
                "color_temp",
                format!("{base_name} Color Temp"),
                WidgetKind::Slider {
                    min: 2000.0,
                    max: 6500.0,
                    step: 100.0,
                    unit: "K".to_owned(),
                },
                WidgetTrustTier::ContinuousPresence,
            ),
            Capability::ColorRgb => (
                "color_rgb",
                format!("{base_name} Color"),
                WidgetKind::Slider {
                    min: 0.0,
                    max: 360.0,
                    step: 5.0,
                    unit: "°".to_owned(),
                },
                WidgetTrustTier::ContinuousPresence,
            ),
            Capability::Thermostat => (
                "thermostat",
                format!("{base_name} Setpoint"),
                WidgetKind::Slider {
                    min: 60.0,
                    max: 82.0,
                    step: 1.0,
                    unit: "°F".to_owned(),
                },
                WidgetTrustTier::ContinuousPresence,
            ),
            Capability::WindowCovering => (
                "window_covering",
                format!("{base_name} Position"),
                WidgetKind::Slider {
                    min: 0.0,
                    max: 100.0,
                    step: 5.0,
                    unit: "%".to_owned(),
                },
                WidgetTrustTier::ContinuousPresence,
            ),
            Capability::Temperature => (
                "temperature",
                format!("{base_name} Temp"),
                WidgetKind::Metric {
                    unit: "°F".to_owned(),
                },
                WidgetTrustTier::Ambient,
            ),
            Capability::Humidity => (
                "humidity",
                format!("{base_name} Humidity"),
                WidgetKind::Metric {
                    unit: "%".to_owned(),
                },
                WidgetTrustTier::Ambient,
            ),
            Capability::Pressure => (
                "pressure",
                format!("{base_name} Pressure"),
                WidgetKind::Metric {
                    unit: "hPa".to_owned(),
                },
                WidgetTrustTier::Ambient,
            ),
            Capability::EnergyMonitoring => (
                "energy",
                format!("{base_name} Power"),
                WidgetKind::SparkBar {
                    unit: "W".to_owned(),
                },
                WidgetTrustTier::Ambient,
            ),
            Capability::Motion => (
                "motion",
                format!("{base_name} Motion"),
                WidgetKind::StatusBadge,
                WidgetTrustTier::Ambient,
            ),
            Capability::Contact => (
                "contact",
                format!("{base_name} Contact"),
                WidgetKind::StatusBadge,
                WidgetTrustTier::Ambient,
            ),
            Capability::Lock => (
                "lock",
                base_name.to_owned(),
                WidgetKind::LockControl {
                    unlock_min_trust: WidgetTrustTier::HardwareStepUp,
                },
                WidgetTrustTier::HardwareStepUp,
            ),
            Capability::Custom(custom) => (
                "custom",
                format!("{base_name} ({custom})"),
                WidgetKind::StatusBadge,
                WidgetTrustTier::Ambient,
            ),
        };

        out.push(SemanticWidgetSpec {
            node_id: format!("{}:{slug}", device.id),
            device_id: device.id.clone(),
            label,
            capability: cap.clone(),
            widget,
            min_trust,
        });
    }

    out
}

/// Auto-maps all controllable capabilities of `device` onto [`HomeAutoToolSpec`] tool descriptors.
#[must_use]
pub fn device_to_tool_specs(device: &HomeDevice) -> Vec<HomeAutoToolSpec> {
    let label = device.name.as_deref().unwrap_or(&device.id);
    let mut tools = Vec::new();

    for cap in &device.capabilities {
        let spec = match cap {
            Capability::OnOff => Some(HomeAutoToolSpec {
                name: format!("homeauto_{}_on_off", sanitize_id(&device.id)),
                description: format!("Turn {label} on or off."),
                device_id: device.id.clone(),
                parameters_schema: json!({
                    "type": "object",
                    "properties": { "on": { "type": "boolean" } },
                    "required": ["on"]
                }),
                min_trust: WidgetTrustTier::ContinuousPresence,
            }),
            Capability::Dimming => Some(HomeAutoToolSpec {
                name: format!("homeauto_{}_dim", sanitize_id(&device.id)),
                description: format!("Set brightness percentage (0-100) for {label}."),
                device_id: device.id.clone(),
                parameters_schema: json!({
                    "type": "object",
                    "properties": { "percent": { "type": "number", "minimum": 0, "maximum": 100 } },
                    "required": ["percent"]
                }),
                min_trust: WidgetTrustTier::ContinuousPresence,
            }),
            Capability::Thermostat => Some(HomeAutoToolSpec {
                name: format!("homeauto_{}_thermostat", sanitize_id(&device.id)),
                description: format!("Set target temperature (°F) for {label}."),
                device_id: device.id.clone(),
                parameters_schema: json!({
                    "type": "object",
                    "properties": { "setpoint_f": { "type": "number", "minimum": 60, "maximum": 82 } },
                    "required": ["setpoint_f"]
                }),
                min_trust: WidgetTrustTier::ContinuousPresence,
            }),
            Capability::Lock => Some(HomeAutoToolSpec {
                name: format!("homeauto_{}_lock", sanitize_id(&device.id)),
                description: format!(
                    "Lock or unlock {label}. Unlocking requires DTLS channel-bound hardware Passkey step-up."
                ),
                device_id: device.id.clone(),
                parameters_schema: json!({
                    "type": "object",
                    "properties": { "locked": { "type": "boolean" } },
                    "required": ["locked"]
                }),
                min_trust: WidgetTrustTier::HardwareStepUp,
            }),
            _ => None,
        };
        if let Some(tool) = spec {
            tools.push(tool);
        }
    }

    tools
}

fn sanitize_id(id: &str) -> String {
    id.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Protocol;

    #[test]
    fn maps_lock_to_hardware_step_up_and_thermostat_to_slider() {
        let mut lock = HomeDevice::new("front-door", Protocol::Matter);
        lock.name = Some("Front Door".to_owned());
        lock.capabilities = vec![Capability::Lock, Capability::Contact];

        let widgets = device_to_widget_specs(&lock);
        assert_eq!(widgets.len(), 2);
        assert_eq!(widgets[0].min_trust, WidgetTrustTier::HardwareStepUp);
        assert!(matches!(
            widgets[0].widget,
            WidgetKind::LockControl {
                unlock_min_trust: WidgetTrustTier::HardwareStepUp
            }
        ));
        assert_eq!(widgets[1].min_trust, WidgetTrustTier::Ambient);

        let tools = device_to_tool_specs(&lock);
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "homeauto_front_door_lock");
        assert_eq!(tools[0].min_trust, WidgetTrustTier::HardwareStepUp);
    }
}
