//! 10-foot D-pad, IR remote, and HDMI-CEC navigation engine for Raspberry Pi wall panels
//! and living-room HDMI TV boxes.

use rullama_homeauto::bridge::{SemanticWidgetSpec, WidgetKind, WidgetTrustTier};
use serde::{Deserialize, Serialize};

/// Hardware form-factor profile of a native thin client.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThinProfile {
    /// Raspberry Pi wall-mounted capacitive touchscreen with local wake-word mic.
    RaspberryPiWallPanel,
    /// Living-room HDMI TV box controlled via 10-foot D-pad, IR remote, or HDMI-CEC.
    HdmiTvBox,
    /// Glanceable smart-glasses companion relay mode.
    HudGlassesCompanion,
}

/// Normalized key event produced by D-pad, IR (`lircd`), Linux `evdev`, or HDMI-CEC (`cec-ctl`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RemoteKey {
    /// Move focus up one row.
    Up,
    /// Move focus down one row.
    Down,
    /// Move focus left or decrement an active slider.
    Left,
    /// Move focus right or increment an active slider.
    Right,
    /// Activate focused tile (toggle, adjust, or trigger step-up).
    Select,
    /// Exit slider editing or return to home surface.
    Back,
    /// Jump focus to tile 0 / home dashboard.
    Home,
    /// Push-to-talk microphone button on remote.
    Mic,
    /// Cycle local skin (`Futuristic` -> `Industrial` -> `Minimal`).
    CycleSkin,
    /// HDMI-CEC standby signal (TV powered off).
    CecStandby,
}

/// Decodes standard HDMI-CEC User Control Pressed (UCP) opcodes (CEC 1.4 Table 30) into
/// [`RemoteKey`].
#[must_use]
pub fn cec_opcode_to_key(opcode: u8) -> Option<RemoteKey> {
    match opcode {
        0x00 => Some(RemoteKey::Select),
        0x01 => Some(RemoteKey::Up),
        0x02 => Some(RemoteKey::Down),
        0x03 => Some(RemoteKey::Left),
        0x04 => Some(RemoteKey::Right),
        0x09 => Some(RemoteKey::Home),
        0x0D => Some(RemoteKey::Back),
        0x36 => Some(RemoteKey::CecStandby),
        0x6B | 0x6C => Some(RemoteKey::Mic),
        _ => None,
    }
}

/// Renderable semantic tile managed by [`RemoteNavigator`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WidgetTile {
    /// Underlying widget specification from `rullama-homeauto`.
    pub spec: SemanticWidgetSpec,
    /// Current human-readable display value rendered on the 10-foot tile.
    pub display_value: String,
    /// Optional numeric slider value for interactive step adjustment on 10-foot remotes.
    pub numeric_value: Option<f64>,
    /// Optional toggle/lock boolean state.
    pub bool_state: Option<bool>,
}

impl WidgetTile {
    /// Wraps a [`SemanticWidgetSpec`] into a navigable [`WidgetTile`].
    #[must_use]
    pub fn from_spec(spec: SemanticWidgetSpec) -> Self {
        let (display_value, numeric_value, bool_state) = match &spec.widget {
            WidgetKind::Slider { min, max, .. } => {
                let mid = ((*min + *max) * 0.5).round();
                (format!("{mid:.0}"), Some(mid), None)
            }
            WidgetKind::Toggle => ("off".to_owned(), None, Some(false)),
            WidgetKind::LockControl { .. } => ("locked".to_owned(), None, Some(true)),
            WidgetKind::Metric { .. } | WidgetKind::SparkBar { .. } => {
                ("live".to_owned(), None, None)
            }
            WidgetKind::StatusBadge => ("nominal".to_owned(), None, None),
        };
        Self {
            spec,
            display_value,
            numeric_value,
            bool_state,
        }
    }

    /// Returns the display unit configured on this tile's widget kind, if any.
    #[must_use]
    pub fn unit(&self) -> Option<&str> {
        match &self.spec.widget {
            WidgetKind::Slider { unit, .. }
            | WidgetKind::Metric { unit }
            | WidgetKind::SparkBar { unit }
                if !unit.is_empty() =>
            {
                Some(unit.as_str())
            }
            _ => None,
        }
    }
}

/// Outbound action produced by [`RemoteNavigator::handle_key`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum NavigationAction {
    /// Focus ring moved to `index`.
    FocusChanged {
        /// New focused tile index.
        index: usize,
    },
    /// Entered or exited inline slider adjustment mode for `widget_id`.
    SliderModeChanged {
        /// Target widget ID.
        widget_id: String,
        /// `true` while Left/Right adjust value instead of moving focus.
        editing: bool,
    },
    /// Submit a semantic control action to the mainframe.
    InvokeWidget {
        /// Target widget ID.
        widget_id: String,
        /// Submitted string value.
        value: String,
        /// Whether the mainframe requires hardware passkey step-up for this action.
        requires_step_up: bool,
    },
    /// Remote push-to-talk microphone key pressed.
    PushToTalkTriggered,
    /// Cycle the terminal's local visual skin.
    CycleSkin,
    /// HDMI-CEC standby received; sleep display and release audio floor.
    EnterStandby,
}

/// Deterministic 2D grid 10-foot focus navigator for TV remotes and wall panels.
#[derive(Debug, Clone)]
pub struct RemoteNavigator {
    columns: usize,
    tiles: Vec<WidgetTile>,
    focused: usize,
    editing_slider: bool,
    standby: bool,
}

impl RemoteNavigator {
    /// Creates a new navigator with `columns` tiles per row (minimum `1`).
    #[must_use]
    pub fn new(columns: usize, specs: Vec<SemanticWidgetSpec>) -> Self {
        Self {
            columns: columns.max(1),
            tiles: specs.into_iter().map(WidgetTile::from_spec).collect(),
            focused: 0,
            editing_slider: false,
            standby: false,
        }
    }

    /// Returns the grid column count.
    #[must_use]
    pub fn columns(&self) -> usize {
        self.columns
    }

    /// Returns all tiles in display order.
    #[must_use]
    pub fn tiles(&self) -> &[WidgetTile] {
        &self.tiles
    }

    /// Returns the currently focused tile index.
    #[must_use]
    pub fn focused_index(&self) -> usize {
        self.focused
    }

    /// Returns `true` when the focused slider is locked for Left/Right step adjustment.
    #[must_use]
    pub fn is_editing_slider(&self) -> bool {
        self.editing_slider
    }

    /// Returns `true` when the display entered HDMI-CEC standby.
    #[must_use]
    pub fn is_standby(&self) -> bool {
        self.standby
    }

    /// Processes a remote/D-pad/CEC key and returns the resulting [`NavigationAction`].
    pub fn handle_key(&mut self, key: RemoteKey) -> Option<NavigationAction> {
        if key == RemoteKey::CecStandby {
            self.standby = true;
            self.editing_slider = false;
            return Some(NavigationAction::EnterStandby);
        }
        self.standby = false;

        match key {
            RemoteKey::Mic => return Some(NavigationAction::PushToTalkTriggered),
            RemoteKey::CycleSkin => return Some(NavigationAction::CycleSkin),
            RemoteKey::Home => {
                self.editing_slider = false;
                self.focused = 0;
                return Some(NavigationAction::FocusChanged { index: 0 });
            }
            RemoteKey::Back => {
                if self.editing_slider {
                    self.editing_slider = false;
                    if let Some(tile) = self.tiles.get(self.focused) {
                        return Some(NavigationAction::SliderModeChanged {
                            widget_id: tile.spec.node_id.clone(),
                            editing: false,
                        });
                    }
                }
                return None;
            }
            _ => {}
        }

        if self.tiles.is_empty() {
            return None;
        }

        if self.editing_slider && matches!(key, RemoteKey::Left | RemoteKey::Right) {
            let tile = self.tiles.get_mut(self.focused)?;
            let (min, max, step) = match tile.spec.widget {
                WidgetKind::Slider { min, max, step, .. } => (min, max, step.max(0.5)),
                _ => (0.0, 100.0, 1.0),
            };
            let delta = if key == RemoteKey::Right { step } else { -step };
            let next = (tile.numeric_value.unwrap_or(min) + delta).clamp(min, max);
            tile.numeric_value = Some(next);
            tile.display_value = format!("{next:.0}");
            return Some(NavigationAction::InvokeWidget {
                widget_id: tile.spec.node_id.clone(),
                value: tile.display_value.clone(),
                requires_step_up: tile.spec.min_trust == WidgetTrustTier::HardwareStepUp,
            });
        }

        let len = self.tiles.len();
        match key {
            RemoteKey::Right => {
                self.focused = (self.focused + 1) % len;
                Some(NavigationAction::FocusChanged {
                    index: self.focused,
                })
            }
            RemoteKey::Left => {
                self.focused = if self.focused == 0 {
                    len - 1
                } else {
                    self.focused - 1
                };
                Some(NavigationAction::FocusChanged {
                    index: self.focused,
                })
            }
            RemoteKey::Down => {
                let next = self.focused + self.columns;
                if next < len {
                    self.focused = next;
                    Some(NavigationAction::FocusChanged {
                        index: self.focused,
                    })
                } else {
                    None
                }
            }
            RemoteKey::Up => {
                if self.focused >= self.columns {
                    self.focused -= self.columns;
                    Some(NavigationAction::FocusChanged {
                        index: self.focused,
                    })
                } else {
                    None
                }
            }
            RemoteKey::Select => {
                let tile = self.tiles.get_mut(self.focused)?;
                match tile.spec.widget {
                    WidgetKind::Slider { .. } => {
                        self.editing_slider = !self.editing_slider;
                        Some(NavigationAction::SliderModeChanged {
                            widget_id: tile.spec.node_id.clone(),
                            editing: self.editing_slider,
                        })
                    }
                    WidgetKind::Toggle => {
                        let next = !tile.bool_state.unwrap_or(false);
                        tile.bool_state = Some(next);
                        tile.display_value = if next { "on" } else { "off" }.to_owned();
                        Some(NavigationAction::InvokeWidget {
                            widget_id: tile.spec.node_id.clone(),
                            value: tile.display_value.clone(),
                            requires_step_up: tile.spec.min_trust
                                == WidgetTrustTier::HardwareStepUp,
                        })
                    }
                    WidgetKind::LockControl { unlock_min_trust } => {
                        let next_unlock = tile.bool_state.unwrap_or(true);
                        Some(NavigationAction::InvokeWidget {
                            widget_id: tile.spec.node_id.clone(),
                            value: if next_unlock { "unlock" } else { "lock" }.to_owned(),
                            requires_step_up: next_unlock
                                || unlock_min_trust == WidgetTrustTier::HardwareStepUp
                                || tile.spec.min_trust == WidgetTrustTier::HardwareStepUp,
                        })
                    }
                    WidgetKind::Metric { .. }
                    | WidgetKind::SparkBar { .. }
                    | WidgetKind::StatusBadge => Some(NavigationAction::InvokeWidget {
                        widget_id: tile.spec.node_id.clone(),
                        value: "inspect".to_owned(),
                        requires_step_up: false,
                    }),
                }
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use rullama_homeauto::bridge::device_to_widget_specs;
    use rullama_homeauto::{Capability, HomeDevice, Protocol};

    use super::*;

    #[test]
    fn tv_dpad_and_cec_navigation_edits_slider_and_flags_lock_step_up() {
        let mut thermo = HomeDevice::new("living-thermo", Protocol::Matter);
        thermo.name = Some("Living Thermostat".to_owned());
        thermo.capabilities = vec![Capability::Thermostat];

        let mut lock = HomeDevice::new("front-door", Protocol::Matter);
        lock.name = Some("Front Door".to_owned());
        lock.capabilities = vec![Capability::Lock];

        let mut specs = device_to_widget_specs(&thermo);
        specs.extend(device_to_widget_specs(&lock));
        let mut nav = RemoteNavigator::new(2, specs);

        // Tile 0 is the Thermostat setpoint slider; Select enters slider editing mode.
        assert_eq!(cec_opcode_to_key(0x04), Some(RemoteKey::Right));
        assert!(matches!(
            nav.handle_key(RemoteKey::Select),
            Some(NavigationAction::SliderModeChanged { editing: true, .. })
        ));
        let step = nav.handle_key(RemoteKey::Right).expect("slider step");
        assert!(matches!(
            step,
            NavigationAction::InvokeWidget {
                requires_step_up: false,
                ..
            }
        ));

        // Back exits slider mode; Right moves to Front Door lock tile; Select flags step-up required.
        assert!(matches!(
            nav.handle_key(RemoteKey::Back),
            Some(NavigationAction::SliderModeChanged { editing: false, .. })
        ));
        nav.handle_key(RemoteKey::Right);
        let lock_action = nav.handle_key(RemoteKey::Select).expect("lock invoke");
        assert_eq!(
            lock_action,
            NavigationAction::InvokeWidget {
                widget_id: "front-door:lock".to_owned(),
                value: "unlock".to_owned(),
                requires_step_up: true,
            }
        );

        // HDMI-CEC standby (0x36) puts TV terminal to sleep.
        assert_eq!(cec_opcode_to_key(0x36), Some(RemoteKey::CecStandby));
        assert_eq!(
            nav.handle_key(RemoteKey::CecStandby),
            Some(NavigationAction::EnterStandby)
        );
        assert!(nav.is_standby());
    }
}
