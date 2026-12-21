//! Live `rullama-homeauto` device registry and Semantic UI projection bridge.

use std::collections::BTreeMap;

use rullama_homeauto::bridge::{
    HomeAutoToolSpec, SemanticWidgetSpec, device_to_tool_specs, device_to_widget_specs,
};
use rullama_homeauto::{AttributeValue, HomeAutoEvent, HomeDevice};
use serde::{Deserialize, Serialize};

/// Live device record combining a protocol-agnostic [`HomeDevice`] with its
/// latest reported attributes and auto-generated Semantic UI widgets / AI tools.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManagedHomeDevice {
    /// Underlying `rullama-homeauto` device descriptor.
    pub device: HomeDevice,
    /// Latest attribute readings keyed by `"<cluster>:<attribute>"`.
    pub attributes: BTreeMap<String, AttributeValue>,
    /// Auto-generated Semantic UI widgets (`rtci-terminal`-compatible).
    pub widgets: Vec<SemanticWidgetSpec>,
    /// Auto-generated AI tool specifications (`rullama-tool-runtime`-compatible).
    pub tools: Vec<HomeAutoToolSpec>,
}

/// Authoritative mainframe registry of `rullama-homeauto` devices fed by live
/// Matter, Zigbee, Z-Wave, Thread, or simulated [`HomeAutoEvent`] streams.
#[derive(Debug, Default, Clone)]
pub struct HomeAutoBridge {
    devices: BTreeMap<String, ManagedHomeDevice>,
    revision: u64,
}

impl HomeAutoBridge {
    /// Creates an empty device bridge.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers or replaces a [`HomeDevice`] and auto-generates its tools and Semantic UI widgets.
    pub fn upsert_device(&mut self, device: HomeDevice) {
        let widgets = device_to_widget_specs(&device);
        let tools = device_to_tool_specs(&device);
        let id = device.id.clone();
        let existing_attrs = self
            .devices
            .get(&id)
            .map(|d| d.attributes.clone())
            .unwrap_or_default();
        self.devices.insert(
            id,
            ManagedHomeDevice {
                device,
                attributes: existing_attrs,
                widgets,
                tools,
            },
        );
        self.revision = self.revision.saturating_add(1);
    }

    /// Applies an incoming [`HomeAutoEvent`] from Matter/Zigbee/Z-Wave/Thread and returns `true`
    /// if the projected Semantic UI revision advanced.
    pub fn apply_event(&mut self, event: HomeAutoEvent) -> bool {
        match event {
            HomeAutoEvent::DeviceJoined(device) => {
                self.upsert_device(device);
                true
            }
            HomeAutoEvent::DeviceLeft { id, .. } => {
                if self.devices.remove(&id).is_some() {
                    self.revision = self.revision.saturating_add(1);
                    true
                } else {
                    false
                }
            }
            HomeAutoEvent::AttributeChanged {
                device_id,
                cluster,
                attribute,
                value,
                ..
            } => {
                if let Some(dev) = self.devices.get_mut(&device_id) {
                    dev.attributes
                        .insert(format!("{cluster}:{attribute}"), value);
                    self.revision = self.revision.saturating_add(1);
                    true
                } else {
                    false
                }
            }
            HomeAutoEvent::CommandSent { .. } => false,
        }
    }

    /// Returns the monotonic projection revision counter.
    #[must_use]
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Returns all auto-generated AI tool specifications across every managed device.
    #[must_use]
    pub fn all_tool_specs(&self) -> Vec<HomeAutoToolSpec> {
        self.devices
            .values()
            .flat_map(|d| d.tools.iter().cloned())
            .collect()
    }

    /// Returns all auto-generated Semantic UI widget descriptors across every managed device.
    #[must_use]
    pub fn all_widget_specs(&self) -> Vec<SemanticWidgetSpec> {
        self.devices
            .values()
            .flat_map(|d| d.widgets.iter().cloned())
            .collect()
    }

    /// Looks up a managed device by id.
    #[must_use]
    pub fn device(&self, device_id: &str) -> Option<&ManagedHomeDevice> {
        self.devices.get(device_id)
    }

    /// Iterates over all managed devices in deterministic id order.
    pub fn devices(&self) -> impl Iterator<Item = &ManagedHomeDevice> {
        self.devices.values()
    }
}
