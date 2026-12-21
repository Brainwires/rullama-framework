//! Simulated home automation domain aligned with `rullama-homeauto` `Capability` models,
//! Semantic UI surface builders, and deterministic voice/text intent routing.

use std::collections::VecDeque;

use rtci_terminal::{
    ActionIntent, ActionValue, AspectHint, AssistantState, Axis, HandoffMode, LayoutHint, NavItem,
    NodeId, SemanticNode, SemanticTone, Surface, SurfaceDomain, SurfaceId, TerminalId,
    TerminalSummary, TranscriptEntry, Trend, TrustTier,
};
use sha2::{Digest, Sha256};

/// Surface IDs owned by the mainframe.
pub const SURFACE_HOME: &str = "home-overview";
pub const SURFACE_CLIMATE: &str = "climate-control";
pub const SURFACE_NETWORK: &str = "network-diag";

/// Node IDs inside the surfaces.
pub const NODE_NAV: &str = "domain-nav";
pub const NODE_THERMOSTAT: &str = "living-room-thermostat";
pub const NODE_KITCHEN_LIGHT: &str = "kitchen-lights";
pub const NODE_KITCHEN_DIMMER: &str = "kitchen-dimmer";
pub const NODE_LAMP: &str = "living-room-lamp";
pub const NODE_FRONT_DOOR: &str = "front-door-lock";
pub const NODE_HUD_VIDEO: &str = "ai-face-hud";
pub const NODE_TRANSCRIPT: &str = "voice-transcript";
pub const NODE_NET_DOWNLINK: &str = "net-downlink";
pub const NODE_NET_RTT: &str = "net-rtt";
pub const NODE_NET_SPARK: &str = "net-spark";
pub const NODE_ECO_BTN: &str = "eco-mode-btn";

/// Authoritative mainframe state for the Phase 0 vertical-slice home.
#[derive(Debug, Clone)]
pub struct SimulatedHome {
    /// Living Room HVAC setpoint (`Capability::Thermostat`, 60..=82 °F).
    pub thermostat_f: f64,
    /// Living Room ambient temperature sensor (`Capability::Temperature`).
    pub ambient_temp_f: f64,
    /// Relative humidity sensor (`Capability::Humidity`).
    pub humidity_pct: u8,
    /// Kitchen ceiling light (`Capability::OnOff`).
    pub kitchen_lights_on: bool,
    /// Kitchen dimmer level (`Capability::Dimming`, 0..=100%).
    pub kitchen_dimmer_pct: f64,
    /// Living room accent lamp (`Capability::OnOff`).
    pub living_lamp_on: bool,
    /// Front door deadbolt (`Capability::Lock`, `true` = locked).
    pub front_door_locked: bool,
    /// Current conversational turn state.
    pub agent_state: AssistantState,
    /// Bounded conversation transcript.
    pub transcript: VecDeque<TranscriptEntry>,
    /// Rolling network downlink telemetry samples (Mbps) for `SparkBar`.
    pub downlink_samples: VecDeque<f32>,
    /// Current simulated LAN WebRTC RTT in ms.
    pub rtt_ms: f32,
    /// Tick counter for deterministic telemetry drift.
    tick: u64,
}

impl Default for SimulatedHome {
    fn default() -> Self {
        let mut transcript = VecDeque::new();
        transcript.push_back(TranscriptEntry {
            role: "assistant".to_owned(),
            text: "Brainwires Terminal Fabric online. Say or type a command, switch skins, or hand off a surface.".to_owned(),
        });
        Self {
            thermostat_f: 72.0,
            ambient_temp_f: 71.5,
            humidity_pct: 44,
            kitchen_lights_on: true,
            kitchen_dimmer_pct: 75.0,
            living_lamp_on: true,
            front_door_locked: true,
            agent_state: AssistantState::Idle,
            transcript,
            downlink_samples: VecDeque::from(vec![
                14.2, 18.6, 16.4, 21.1, 19.8, 24.3, 22.0, 20.5, 23.1, 25.4, 21.9, 19.2,
            ]),
            rtt_ms: 4.8,
            tick: 0,
        }
    }
}

/// Outcome of routing a natural-language voice or text command.
#[derive(Debug, Clone, PartialEq)]
pub enum CommandOutcome {
    /// Home state changed and surfaces should be patched.
    StateUpdated { reply: String },
    /// Mount a specific surface onto the originating terminal.
    ShowSurface {
        surface_id: SurfaceId,
        reply: String,
    },
    /// Migrate or mirror a surface to another connected terminal.
    Handoff {
        surface_id: SurfaceId,
        to_terminal: TerminalId,
        mode: HandoffMode,
        reply: String,
    },
    /// Route through `TerminalHub::handle_ui` so `TrustGate` enforces hardware passkey step-up.
    InvokeLockAction { locked: bool, reply: String },
    /// Command was not recognized.
    Unrecognized { reply: String },
}

impl SimulatedHome {
    /// Advances synthetic ambient temperature and network telemetry by one tick.
    pub fn tick_telemetry(&mut self) {
        self.tick = self.tick.wrapping_add(1);
        // Gentle convergence of ambient temperature toward setpoint.
        let delta = (self.thermostat_f - self.ambient_temp_f).clamp(-0.2, 0.2);
        self.ambient_temp_f = ((self.ambient_temp_f + delta * 0.25) * 10.0).round() / 10.0;

        // Deterministic smooth downlink & RTT waveform.
        let phase = (self.tick as f32) * 0.45;
        let mbps = (22.0 + phase.sin() * 6.5 + (phase * 0.37).cos() * 3.0).clamp(6.0, 48.0);
        if self.downlink_samples.len() >= 24 {
            self.downlink_samples.pop_front();
        }
        self.downlink_samples
            .push_back((mbps * 10.0).round() / 10.0);
        self.rtt_ms = ((4.2 + (phase * 0.7).sin().abs() * 2.4) * 10.0).round() / 10.0;
    }

    /// Appends a transcript entry, keeping the most recent 10 entries.
    pub fn push_transcript(&mut self, role: &str, text: impl Into<String>) {
        if self.transcript.len() >= 10 {
            self.transcript.pop_front();
        }
        self.transcript.push_back(TranscriptEntry {
            role: role.to_owned(),
            text: text.into(),
        });
    }

    /// Applies an authorized `ActionInvoke` to home state, returning a human-readable confirmation.
    pub fn apply_authorized_action(
        &mut self,
        node_id: &NodeId,
        value: &ActionValue,
    ) -> Option<String> {
        match (node_id.as_str(), value) {
            (NODE_THERMOSTAT, ActionValue::Number { value }) => {
                self.thermostat_f = value.clamp(60.0, 82.0).round();
                Some(format!(
                    "Living Room thermostat set to {}°F.",
                    self.thermostat_f
                ))
            }
            (NODE_KITCHEN_LIGHT, ActionValue::Bool { value }) => {
                self.kitchen_lights_on = *value;
                Some(format!(
                    "Kitchen lights turned {}.",
                    if *value { "on" } else { "off" }
                ))
            }
            (NODE_KITCHEN_DIMMER, ActionValue::Number { value }) => {
                self.kitchen_dimmer_pct = value.clamp(0.0, 100.0).round();
                self.kitchen_lights_on = self.kitchen_dimmer_pct > 0.0;
                Some(format!(
                    "Kitchen dimmer set to {}%.",
                    self.kitchen_dimmer_pct
                ))
            }
            (NODE_LAMP, ActionValue::Bool { value }) => {
                self.living_lamp_on = *value;
                Some(format!(
                    "Living Room lamp turned {}.",
                    if *value { "on" } else { "off" }
                ))
            }
            (NODE_FRONT_DOOR, ActionValue::Bool { value }) => {
                self.front_door_locked = *value;
                Some(if *value {
                    "Front Door locked.".to_owned()
                } else {
                    "Front Door UNLOCKED via DTLS channel-bound Passkey.".to_owned()
                })
            }
            (NODE_ECO_BTN, ActionValue::Trigger) => {
                self.thermostat_f = 68.0;
                self.kitchen_lights_on = false;
                self.living_lamp_on = false;
                Some("Eco scene activated: 68°F and lights off.".to_owned())
            }
            _ => None,
        }
    }

    /// Routes a natural-language voice or text utterance into a home action or handoff.
    pub fn parse_command(
        &mut self,
        utterance: &str,
        terminals: &[TerminalSummary],
        origin: &TerminalId,
    ) -> CommandOutcome {
        let lower = utterance.trim().to_lowercase();
        if lower.is_empty() {
            return CommandOutcome::Unrecognized {
                reply: "Didn't catch that.".to_owned(),
            };
        }

        // 1. Screen handoff: "move/mirror [climate|network|home] to <target>"
        if lower.contains("move ") || lower.contains("send ") || lower.contains("mirror ") {
            let mode = if lower.contains("mirror ") {
                HandoffMode::Mirror
            } else {
                HandoffMode::Move
            };
            let surface_id = if lower.contains("climate") || lower.contains("thermostat") {
                SurfaceId::new(SURFACE_CLIMATE)
            } else if lower.contains("network") || lower.contains("diag") {
                SurfaceId::new(SURFACE_NETWORK)
            } else {
                SurfaceId::new(SURFACE_HOME)
            };

            // Match target terminal by display_name, room_id, form_factor, or pick the first peer.
            let target = terminals
                .iter()
                .filter(|t| &t.id != origin)
                .find(|t| {
                    let name = t.display_name.to_lowercase();
                    let room = t.room_id.as_str().to_lowercase();
                    let ff = format!("{:?}", t.form_factor).to_lowercase();
                    lower.contains(&name)
                        || lower.contains(&room)
                        || lower.contains(&ff)
                        || (lower.contains("tv") && ff == "tv")
                        || (lower.contains("phone") && ff == "phone")
                        || (lower.contains("glasses") && ff == "hudglasses")
                        || (lower.contains("desktop") && ff == "desktop")
                        || (lower.contains("browser") && ff == "desktop")
                })
                .or_else(|| terminals.iter().find(|t| &t.id != origin));

            return match target {
                Some(dest) => CommandOutcome::Handoff {
                    surface_id: surface_id.clone(),
                    to_terminal: dest.id.clone(),
                    mode,
                    reply: format!(
                        "{} `{}` to {}.",
                        if mode == HandoffMode::Mirror {
                            "Mirrored"
                        } else {
                            "Moved"
                        },
                        surface_id,
                        dest.display_name
                    ),
                },
                None => CommandOutcome::Unrecognized {
                    reply: "No second terminal is connected yet—open a second tab or phone to hand off!".to_owned(),
                },
            };
        }

        // 2. Lock / unlock front door (unlock goes through TrustGate HardwareStepUp!)
        if lower.contains("unlock") && (lower.contains("door") || lower.contains("lock")) {
            return CommandOutcome::InvokeLockAction {
                locked: false,
                reply:
                    "Front Door unlock requested — verify with your Passkey (Touch ID / Face ID)."
                        .to_owned(),
            };
        }
        if lower.contains("lock") && lower.contains("door") {
            return CommandOutcome::InvokeLockAction {
                locked: true,
                reply: "Locking Front Door.".to_owned(),
            };
        }

        // 3. Thermostat setpoint: "set living room to 74" / "thermostat 68"
        if lower.contains("thermostat")
            || lower.contains("living room")
            || lower.contains("temp")
            || lower.contains("climate")
        {
            if let Some(num) = extract_first_number(&lower)
                && (55.0..=88.0).contains(&num)
            {
                self.thermostat_f = num.clamp(60.0, 82.0).round();
                return CommandOutcome::StateUpdated {
                    reply: format!("Set Living Room thermostat to {}°F.", self.thermostat_f),
                };
            }
            if lower.contains("show") || lower.contains("open") {
                return CommandOutcome::ShowSurface {
                    surface_id: SurfaceId::new(SURFACE_CLIMATE),
                    reply: "Showing Climate Control.".to_owned(),
                };
            }
        }

        // 4. Kitchen lights / dimmer
        if lower.contains("kitchen") {
            if let Some(pct) = extract_first_number(&lower) {
                self.kitchen_dimmer_pct = pct.clamp(0.0, 100.0).round();
                self.kitchen_lights_on = self.kitchen_dimmer_pct > 0.0;
                return CommandOutcome::StateUpdated {
                    reply: format!("Kitchen lights dimmed to {}%.", self.kitchen_dimmer_pct),
                };
            }
            if lower.contains("off") {
                self.kitchen_lights_on = false;
                return CommandOutcome::StateUpdated {
                    reply: "Turned off Kitchen lights.".to_owned(),
                };
            }
            if lower.contains("on") {
                self.kitchen_lights_on = true;
                return CommandOutcome::StateUpdated {
                    reply: "Turned on Kitchen lights.".to_owned(),
                };
            }
        }

        // 5. Living room lamp
        if lower.contains("lamp") {
            if lower.contains("off") {
                self.living_lamp_on = false;
                return CommandOutcome::StateUpdated {
                    reply: "Turned off Living Room lamp.".to_owned(),
                };
            }
            if lower.contains("on") {
                self.living_lamp_on = true;
                return CommandOutcome::StateUpdated {
                    reply: "Turned on Living Room lamp.".to_owned(),
                };
            }
        }

        // 6. Surface navigation
        if lower.contains("network") || lower.contains("diag") || lower.contains("telemetry") {
            return CommandOutcome::ShowSurface {
                surface_id: SurfaceId::new(SURFACE_NETWORK),
                reply: "Showing Mainframe Network Diagnostics.".to_owned(),
            };
        }
        if lower.contains("home") || lower.contains("overview") || lower.contains("dashboard") {
            return CommandOutcome::ShowSurface {
                surface_id: SurfaceId::new(SURFACE_HOME),
                reply: "Showing Home Command.".to_owned(),
            };
        }
        if lower.contains("eco") {
            self.thermostat_f = 68.0;
            self.kitchen_lights_on = false;
            self.living_lamp_on = false;
            return CommandOutcome::StateUpdated {
                reply: "Eco mode enabled: 68°F and lights off.".to_owned(),
            };
        }

        CommandOutcome::Unrecognized {
            reply: format!(
                "Heard \"{utterance}\". Try: \"set living room to 74\", \"turn off kitchen lights\", \"move climate to TV\", or \"unlock front door\"."
            ),
        }
    }

    /// Builds all three authoritative semantic surfaces from current state.
    pub fn build_all_surfaces(&self, online_count: usize, revision: u64) -> Vec<Surface> {
        vec![
            self.build_home_surface(online_count, revision),
            self.build_climate_surface(revision),
            self.build_network_surface(online_count, revision),
        ]
    }

    /// Builds the primary `home-overview` surface.
    pub fn build_home_surface(&self, online_count: usize, revision: u64) -> Surface {
        let nav_items = vec![
            NavItem {
                id: SURFACE_HOME.to_owned(),
                label: "Home".to_owned(),
                domain: Some(SurfaceDomain::Home),
            },
            NavItem {
                id: SURFACE_CLIMATE.to_owned(),
                label: "Climate".to_owned(),
                domain: Some(SurfaceDomain::Climate),
            },
            NavItem {
                id: SURFACE_NETWORK.to_owned(),
                label: "Network".to_owned(),
                domain: Some(SurfaceDomain::Network),
            },
        ];

        Surface {
            id: SurfaceId::new(SURFACE_HOME),
            title: "Home Command".to_owned(),
            domain: SurfaceDomain::Home,
            layout: LayoutHint::Dashboard,
            revision,
            root: SemanticNode::Group {
                id: NodeId::new("home-root"),
                title: None,
                direction: Axis::Vertical,
                children: vec![
                    SemanticNode::Nav {
                        id: NodeId::new(NODE_NAV),
                        items: nav_items,
                        active_id: SURFACE_HOME.to_owned(),
                    },
                    SemanticNode::Group {
                        id: NodeId::new("status-strip"),
                        title: Some("Fabric Status".to_owned()),
                        direction: Axis::Horizontal,
                        children: vec![
                            SemanticNode::StatusBadge {
                                id: NodeId::new("badge-fabric"),
                                label: format!("{online_count} Terminal(s) Online"),
                                tone: SemanticTone::Ok,
                            },
                            SemanticNode::StatusBadge {
                                id: NodeId::new("badge-door"),
                                label: if self.front_door_locked {
                                    "Front Door Secured".to_owned()
                                } else {
                                    "Front Door UNLOCKED".to_owned()
                                },
                                tone: if self.front_door_locked {
                                    SemanticTone::Ok
                                } else {
                                    SemanticTone::Critical
                                },
                            },
                            SemanticNode::Metric {
                                id: NodeId::new("metric-ambient"),
                                label: "Living Room".to_owned(),
                                value: format!("{:.1}°F", self.ambient_temp_f),
                                unit: Some(format!("{}% RH", self.humidity_pct)),
                                trend: Some(if self.thermostat_f > self.ambient_temp_f + 0.3 {
                                    Trend::Up
                                } else if self.thermostat_f < self.ambient_temp_f - 0.3 {
                                    Trend::Down
                                } else {
                                    Trend::Flat
                                }),
                            },
                        ],
                    },
                    SemanticNode::Group {
                        id: NodeId::new("devices-panel"),
                        title: Some("rullama-homeauto Devices".to_owned()),
                        direction: Axis::Vertical,
                        children: vec![
                            SemanticNode::Slider {
                                id: NodeId::new(NODE_THERMOSTAT),
                                label: "Living Room Thermostat".to_owned(),
                                min: 60.0,
                                max: 82.0,
                                step: 1.0,
                                value: self.thermostat_f,
                                unit: "°F".to_owned(),
                                min_trust: TrustTier::ContinuousPresence,
                            },
                            SemanticNode::Toggle {
                                id: NodeId::new(NODE_KITCHEN_LIGHT),
                                label: "Kitchen Lights".to_owned(),
                                checked: self.kitchen_lights_on,
                                min_trust: TrustTier::ContinuousPresence,
                            },
                            SemanticNode::Slider {
                                id: NodeId::new(NODE_KITCHEN_DIMMER),
                                label: "Kitchen Brightness".to_owned(),
                                min: 0.0,
                                max: 100.0,
                                step: 5.0,
                                value: self.kitchen_dimmer_pct,
                                unit: "%".to_owned(),
                                min_trust: TrustTier::ContinuousPresence,
                            },
                            SemanticNode::Toggle {
                                id: NodeId::new(NODE_LAMP),
                                label: "Living Room Lamp".to_owned(),
                                checked: self.living_lamp_on,
                                min_trust: TrustTier::ContinuousPresence,
                            },
                            SemanticNode::LockControl {
                                id: NodeId::new(NODE_FRONT_DOOR),
                                label: "Front Door Deadbolt".to_owned(),
                                locked: self.front_door_locked,
                                unlock_min_trust: TrustTier::HardwareStepUp,
                            },
                            SemanticNode::Button {
                                id: NodeId::new(NODE_ECO_BTN),
                                label: "Activate Eco Scene".to_owned(),
                                intent: ActionIntent::Secondary,
                                min_trust: TrustTier::ContinuousPresence,
                            },
                        ],
                    },
                    SemanticNode::Group {
                        id: NodeId::new("assistant-panel"),
                        title: Some("Live WebRTC HUD & Voice Fabric".to_owned()),
                        direction: Axis::Horizontal,
                        children: vec![
                            SemanticNode::VideoSlot {
                                id: NodeId::new(NODE_HUD_VIDEO),
                                track_id: "mainframe-hud-vp8".to_owned(),
                                label: Some("Mainframe AI Face (Pure-Rust VP8)".to_owned()),
                                aspect: AspectHint::Wide16x9,
                                interactive_input: true,
                            },
                            SemanticNode::Transcript {
                                id: NodeId::new(NODE_TRANSCRIPT),
                                entries: self.transcript.iter().cloned().collect(),
                                agent_state: self.agent_state,
                            },
                        ],
                    },
                ],
            },
        }
    }

    /// Builds the focused `climate-control` surface (great for screen handoff demos).
    pub fn build_climate_surface(&self, revision: u64) -> Surface {
        Surface {
            id: SurfaceId::new(SURFACE_CLIMATE),
            title: "Climate Control".to_owned(),
            domain: SurfaceDomain::Climate,
            layout: LayoutHint::Focus,
            revision,
            root: SemanticNode::Group {
                id: NodeId::new("climate-root"),
                title: Some("Living Room HVAC".to_owned()),
                direction: Axis::Vertical,
                children: vec![
                    SemanticNode::Metric {
                        id: NodeId::new("climate-current"),
                        label: "Current Temperature".to_owned(),
                        value: format!("{:.1}°F", self.ambient_temp_f),
                        unit: Some(format!("Humidity {}%", self.humidity_pct)),
                        trend: Some(Trend::Flat),
                    },
                    SemanticNode::Slider {
                        id: NodeId::new(NODE_THERMOSTAT),
                        label: "Target Setpoint".to_owned(),
                        min: 60.0,
                        max: 82.0,
                        step: 1.0,
                        value: self.thermostat_f,
                        unit: "°F".to_owned(),
                        min_trust: TrustTier::ContinuousPresence,
                    },
                    SemanticNode::Button {
                        id: NodeId::new(NODE_ECO_BTN),
                        label: "Eco Mode (68°F)".to_owned(),
                        intent: ActionIntent::Primary,
                        min_trust: TrustTier::ContinuousPresence,
                    },
                ],
            },
        }
    }

    /// Builds the live ticking `network-diag` telemetry surface.
    pub fn build_network_surface(&self, online_count: usize, revision: u64) -> Surface {
        let latest_mbps = self.downlink_samples.back().copied().unwrap_or(0.0);
        Surface {
            id: SurfaceId::new(SURFACE_NETWORK),
            title: "Network Diagnostics".to_owned(),
            domain: SurfaceDomain::Network,
            layout: LayoutHint::Dashboard,
            revision,
            root: SemanticNode::Group {
                id: NodeId::new("net-root"),
                title: Some("RTCI Mainframe Transport".to_owned()),
                direction: Axis::Vertical,
                children: vec![
                    SemanticNode::Group {
                        id: NodeId::new("net-kpis"),
                        title: None,
                        direction: Axis::Horizontal,
                        children: vec![
                            SemanticNode::Metric {
                                id: NodeId::new(NODE_NET_DOWNLINK),
                                label: "Fabric Downlink".to_owned(),
                                value: format!("{latest_mbps:.1}"),
                                unit: Some("Mbps".to_owned()),
                                trend: Some(Trend::Up),
                            },
                            SemanticNode::Metric {
                                id: NodeId::new(NODE_NET_RTT),
                                label: "LAN WebRTC RTT".to_owned(),
                                value: format!("{:.1}", self.rtt_ms),
                                unit: Some("ms".to_owned()),
                                trend: Some(Trend::Flat),
                            },
                            SemanticNode::StatusBadge {
                                id: NodeId::new("net-dtls"),
                                label: format!("DTLS 1.3 · {online_count} Peer(s)"),
                                tone: SemanticTone::Active,
                            },
                        ],
                    },
                    SemanticNode::SparkBar {
                        id: NodeId::new(NODE_NET_SPARK),
                        label: "Live Fabric Throughput (24s window)".to_owned(),
                        samples: self.downlink_samples.iter().copied().collect(),
                        unit: Some("Mbps".to_owned()),
                    },
                ],
            },
        }
    }
}

/// Computes a canonical 32-byte SHA-256 digest committing to `(surface_id, node_id, value)`.
pub fn compute_action_digest(
    surface_id: &SurfaceId,
    node_id: &NodeId,
    value: &ActionValue,
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"brainwires-terminal-action-v1:");
    hasher.update(surface_id.as_str().as_bytes());
    hasher.update(b":");
    hasher.update(node_id.as_str().as_bytes());
    hasher.update(b":");
    if let Ok(json) = serde_json::to_vec(value) {
        hasher.update(&json);
    }
    hasher.finalize().into()
}

fn extract_first_number(text: &str) -> Option<f64> {
    text.split(|c: char| !c.is_ascii_digit() && c != '.')
        .filter(|s| !s.is_empty())
        .find_map(|tok| tok.parse::<f64>().ok())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rtci_terminal::{RoomId, TerminalFormFactor};

    #[test]
    fn voice_commands_update_state_and_route_handoff_and_lock_step_up() {
        let mut home = SimulatedHome::default();
        let phone = TerminalId::new("phone-1");
        let tv = TerminalId::new("tv-1");
        let terminals = vec![
            TerminalSummary {
                id: phone.clone(),
                room_id: RoomId::new("living-room"),
                display_name: "Alex iPhone".to_owned(),
                form_factor: TerminalFormFactor::Phone,
                has_video_hud: true,
                active_skin: Some("futuristic".to_owned()),
            },
            TerminalSummary {
                id: tv.clone(),
                room_id: RoomId::new("living-room"),
                display_name: "Living Room TV".to_owned(),
                form_factor: TerminalFormFactor::Tv,
                has_video_hud: true,
                active_skin: Some("minimal".to_owned()),
            },
        ];

        assert!(matches!(
            home.parse_command("Set living room to 75", &terminals, &phone),
            CommandOutcome::StateUpdated { .. }
        ));
        assert_eq!(home.thermostat_f, 75.0);

        assert!(matches!(
            home.parse_command("Move climate to TV", &terminals, &phone),
            CommandOutcome::Handoff {
                surface_id,
                to_terminal,
                mode: HandoffMode::Move,
                ..
            } if surface_id == SurfaceId::new(SURFACE_CLIMATE) && to_terminal == tv
        ));

        assert!(matches!(
            home.parse_command("Unlock front door", &terminals, &phone),
            CommandOutcome::InvokeLockAction { locked: false, .. }
        ));
        // Unlock must NOT mutate state before WebAuthn step-up passes.
        assert!(home.front_door_locked);
    }
}
