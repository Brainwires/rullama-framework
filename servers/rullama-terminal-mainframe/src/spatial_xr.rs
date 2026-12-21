//! Spatial XR terminal orchestration (`TerminalFormFactor::SpatialXr`) targeting
//! Meta Quest 3/3S, Apple Vision Pro, and Android XR (WebXR PWA and OpenXR clients).
//!
//! Manages:
//! - Independent movable floating spatial panels keyed by `surface_id`, laid out on an
//!   ergonomic semicircular arc around the wearer.
//! - Low-latency `rtci-access` macOS/Linux/Windows desktop video streams mounted inside
//!   spatial `VideoSlot` virtual monitor panels (an open, cross-platform alternative to
//!   Quest Mixed Reality Link).
//! - Hand/gaze pinch interaction events and natural-language voice handoff between
//!   physical room screens and XR floating panels.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Target Spatial XR headset hardware profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum XrHeadsetProfile {
    /// Meta Quest 3 / 3S (WebXR Browser or OpenXR).
    MetaQuest3,
    /// Apple Vision Pro (visionOS Safari WebXR / Spatial Web).
    AppleVisionPro,
    /// Android XR headsets and wired XR glasses.
    AndroidXr,
    /// Generic WebXR or desktop 3D preview client.
    GenericWebXr,
}

/// 6-DoF floating panel pose in right-handed headset-local meters (`+X` right, `+Y` up, `-Z` forward).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpatialPose {
    /// Position `(x, y, z)` in meters relative to the user's reference origin.
    pub position_m: [f32; 3],
    /// Unit quaternion `(x, y, z, w)` orienting the panel toward the user.
    pub orientation_xyzw: [f32; 4],
    /// Physical panel width in meters.
    pub width_m: f32,
    /// Physical panel height in meters.
    pub height_m: f32,
    /// Whether the panel is world-locked (`true`) or gently follows head recentering (`false`).
    pub world_locked: bool,
}

impl SpatialPose {
    /// Computes an ergonomic curved-arc pose for panel index `slot_index` out of a spatial ring
    /// at `radius_m` meters in front of the user.
    #[must_use]
    pub fn on_arc(slot_index: usize, radius_m: f32, width_m: f32, height_m: f32) -> Self {
        // Alternate center, left, right, far-left, far-right so primary panels stay centered.
        let step_rad: f32 = 0.42; // ~24 degrees per panel
        let signed_slot: f32 = if slot_index == 0 {
            0.0
        } else {
            let magnitude = slot_index.div_ceil(2) as f32;
            if slot_index % 2 == 1 {
                -magnitude
            } else {
                magnitude
            }
        };
        let yaw = signed_slot * step_rad;
        let x = radius_m * yaw.sin();
        let z = -radius_m * yaw.cos();
        // Face back toward the origin: rotate around Y by `-yaw`.
        let half = -yaw * 0.5;
        Self {
            position_m: [x, 1.45, z],
            orientation_xyzw: [0.0, half.sin(), 0.0, half.cos()],
            width_m,
            height_m,
            world_locked: true,
        }
    }
}

/// Host operating system of an `rtci-access` virtual desktop monitor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DesktopHostOs {
    /// Apple macOS host streaming via ScreenCaptureKit + `rtci-access`.
    MacOs,
    /// Linux host streaming via PipeWire / X11 + `rtci-access`.
    Linux,
    /// Windows host streaming via DXGI Desktop Duplication + `rtci-access`.
    Windows,
}

/// Metadata describing an `rtci-access` desktop video stream mounted inside an XR `VideoSlot`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VirtualMonitorBinding {
    /// Stable stream/track identifier matching the WebRTC `video-hud` / `rtci-access` track.
    pub track_id: String,
    /// Human-readable host name (e.g., `"MacBook Pro — Display 1"`).
    pub host_label: String,
    /// Desktop host OS.
    pub host_os: DesktopHostOs,
    /// Stream pixel resolution `(width, height)`.
    pub resolution: (u32, u32),
    /// Target frame rate in FPS (e.g., `60` or `90`).
    pub target_fps: u16,
    /// Whether pointer/keyboard events on this spatial panel forward to `rtci-terminal/input`.
    pub interactive_input: bool,
}

/// Content mounted inside a floating [`SpatialPanel`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SpatialPanelContent {
    /// Declarative `rtci-terminal` semantic UI surface rendered in the active skin.
    SemanticSurface {
        /// Identifier of the mounted semantic surface (e.g., `"living-room-diagnostics"`).
        surface_id: String,
        /// Optional physical room the surface originated from before handoff.
        origin_room: Option<String>,
    },
    /// Low-latency `rtci-access` virtual desktop monitor inside a spatial `VideoSlot`.
    VirtualMonitor(VirtualMonitorBinding),
}

/// Independent floating panel inside a [`SpatialWorkspace`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpatialPanel {
    /// Unique spatial panel identifier.
    pub panel_id: String,
    /// Display title rendered on the panel chrome bar.
    pub title: String,
    /// Mounted semantic surface or virtual monitor binding.
    pub content: SpatialPanelContent,
    /// Current 6-DoF pose in headset space.
    pub pose: SpatialPose,
    /// Whether the wearer's gaze or hand ray is currently focusing this panel.
    pub focused: bool,
    /// Active skin identifier (e.g., `"futuristic"`, `"industrial"`, `"minimal"`).
    pub skin_id: String,
}

/// Hand tracking, eye gaze, and voice handoff interactions emitted by an XR client.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum HandGazeEvent {
    /// User's eye-gaze ray or hand pointer entered `panel_id`.
    GazeFocus {
        /// Focused panel identifier.
        panel_id: String,
    },
    /// User pinched on `panel_id` at normalized panel UV coordinates `[0.0..=1.0, 0.0..=1.0]`.
    PinchSelect {
        /// Target panel identifier.
        panel_id: String,
        /// Normalized horizontal/vertical coordinates within the panel.
        uv: [f32; 2],
    },
    /// User grabbed and moved/resized `panel_id` to `new_pose`.
    PinchDrag {
        /// Target panel identifier.
        panel_id: String,
        /// Updated 6-DoF pose.
        new_pose: SpatialPose,
    },
    /// User closed or dismissed `panel_id` in headset space.
    DismissPanel {
        /// Target panel identifier.
        panel_id: String,
    },
}

/// Outcome of processing a [`HandGazeEvent`] or voice handoff command.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SpatialWorkspaceAction {
    /// Focus moved to `panel_id`.
    FocusChanged {
        /// Newly focused panel ID.
        panel_id: String,
    },
    /// Pinch click forwarded to a semantic UI node or `rtci-access` desktop pointer.
    PointerClick {
        /// Target panel ID.
        panel_id: String,
        /// Track ID if this click targets a virtual desktop monitor (`rtci-access`).
        virtual_monitor_track: Option<String>,
        /// Surface ID if this click targets a semantic UI surface.
        surface_id: Option<String>,
        /// Normalized `[u, v]` panel coordinates.
        uv: [f32; 2],
    },
    /// Panel pose updated after a pinch-drag gesture.
    PanelMoved {
        /// Moved panel ID.
        panel_id: String,
        /// New 6-DoF pose.
        pose: SpatialPose,
    },
    /// Surface pulled from a physical room terminal into the XR headset.
    PullSurfaceToHeadset {
        /// Surface identifier to migrate.
        surface_id: String,
        /// Source room name (e.g., `"living-room"`).
        source_room: String,
        /// Newly created floating panel in headset space.
        panel: SpatialPanel,
    },
    /// Surface sent from the XR headset back to a physical room screen.
    PushSurfaceToRoom {
        /// Surface identifier to migrate.
        surface_id: String,
        /// Destination room name (e.g., `"living-room"`).
        target_room: String,
    },
    /// Panel removed from headset space.
    PanelDismissed {
        /// Removed panel ID.
        panel_id: String,
    },
}

/// Parsed spatial voice-handoff intent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpatialVoiceIntent {
    /// Pull a surface from `source_room` into the active XR headset (e.g.
    /// `"Pull living room diagnostics into my headset"`).
    PullToHeadset {
        /// Normalized room identifier (e.g., `"living-room"`).
        source_room: String,
        /// Normalized surface key (e.g., `"diagnostics"` or `"climate"`).
        surface_key: String,
    },
    /// Send a floating XR surface back to a physical room screen (e.g.
    /// `"Put diagnostics on the living room TV"`).
    PushToRoom {
        /// Normalized destination room identifier.
        target_room: String,
        /// Normalized surface key.
        surface_key: String,
    },
}

/// Parses natural-language voice handoff commands between physical room displays and XR headsets.
#[must_use]
pub fn parse_spatial_voice_handoff(utterance: &str) -> Option<SpatialVoiceIntent> {
    let lower = utterance.to_ascii_lowercase();
    let room = if lower.contains("living room") || lower.contains("living-room") {
        "living-room"
    } else if lower.contains("kitchen") {
        "kitchen"
    } else if lower.contains("office") {
        "office"
    } else if lower.contains("bedroom") {
        "bedroom"
    } else {
        return None;
    };

    let surface_key = if lower.contains("diagnostic") || lower.contains("network") {
        "diagnostics"
    } else if lower.contains("climate") || lower.contains("thermostat") {
        "climate"
    } else if lower.contains("security") || lower.contains("lock") || lower.contains("camera") {
        "security"
    } else if lower.contains("light") || lower.contains("home") {
        "home"
    } else {
        "dashboard"
    };

    let mentions_headset = lower.contains("headset")
        || lower.contains("xr")
        || lower.contains("quest")
        || lower.contains("vision")
        || lower.contains("glasses");

    if mentions_headset
        && (lower.contains("pull") || lower.contains("bring") || lower.contains("move"))
    {
        return Some(SpatialVoiceIntent::PullToHeadset {
            source_room: room.to_owned(),
            surface_key: surface_key.to_owned(),
        });
    }

    if lower.contains("put")
        || lower.contains("send")
        || lower.contains("push")
        || lower.contains("move")
    {
        return Some(SpatialVoiceIntent::PushToRoom {
            target_room: room.to_owned(),
            surface_key: surface_key.to_owned(),
        });
    }

    None
}

/// Stateful Spatial XR workspace for one connected `TerminalFormFactor::SpatialXr` headset.
#[derive(Debug, Clone)]
pub struct SpatialWorkspace {
    headset_id: String,
    profile: XrHeadsetProfile,
    active_skin: String,
    arc_radius_m: f32,
    panels: BTreeMap<String, SpatialPanel>,
}

impl SpatialWorkspace {
    /// Creates a new Spatial XR workspace for `headset_id`.
    #[must_use]
    pub fn new(headset_id: impl Into<String>, profile: XrHeadsetProfile) -> Self {
        Self {
            headset_id: headset_id.into(),
            profile,
            active_skin: "futuristic".to_owned(),
            arc_radius_m: 1.45,
            panels: BTreeMap::new(),
        }
    }

    /// Returns the headset terminal identifier.
    #[must_use]
    pub fn headset_id(&self) -> &str {
        &self.headset_id
    }

    /// Returns the hardware profile of this XR client.
    #[must_use]
    pub fn profile(&self) -> XrHeadsetProfile {
        self.profile
    }

    /// Updates the active skin across all floating panels in this workspace.
    pub fn set_skin(&mut self, skin_id: impl Into<String>) {
        self.active_skin = skin_id.into();
        for panel in self.panels.values_mut() {
            panel.skin_id = self.active_skin.clone();
        }
    }

    /// Returns all mounted floating spatial panels in deterministic order.
    #[must_use]
    pub fn panels(&self) -> Vec<&SpatialPanel> {
        self.panels.values().collect()
    }

    /// Mounts a semantic UI surface as an independent movable floating panel.
    pub fn mount_semantic_surface(
        &mut self,
        surface_id: impl Into<String>,
        title: impl Into<String>,
        origin_room: Option<String>,
    ) -> SpatialPanel {
        let surface_id = surface_id.into();
        let panel_id = format!("surface:{surface_id}");
        if let Some(existing) = self.panels.get(&panel_id) {
            return existing.clone();
        }
        let pose = SpatialPose::on_arc(self.panels.len(), self.arc_radius_m, 0.78, 0.52);
        let panel = SpatialPanel {
            panel_id: panel_id.clone(),
            title: title.into(),
            content: SpatialPanelContent::SemanticSurface {
                surface_id,
                origin_room,
            },
            pose,
            focused: self.panels.is_empty(),
            skin_id: self.active_skin.clone(),
        };
        self.panels.insert(panel_id, panel.clone());
        panel
    }

    /// Mounts an `rtci-access` low-latency desktop video stream as a floating virtual monitor.
    pub fn mount_virtual_monitor(&mut self, binding: VirtualMonitorBinding) -> SpatialPanel {
        let panel_id = format!("monitor:{}", binding.track_id);
        if let Some(existing) = self.panels.get(&panel_id) {
            return existing.clone();
        }
        let aspect = (binding.resolution.0.max(1) as f32) / (binding.resolution.1.max(1) as f32);
        let width_m = 1.20;
        let height_m = (width_m / aspect).clamp(0.45, 0.90);
        let pose = SpatialPose::on_arc(
            self.panels.len(),
            self.arc_radius_m + 0.15,
            width_m,
            height_m,
        );
        let panel = SpatialPanel {
            panel_id: panel_id.clone(),
            title: binding.host_label.clone(),
            content: SpatialPanelContent::VirtualMonitor(binding),
            pose,
            focused: self.panels.is_empty(),
            skin_id: self.active_skin.clone(),
        };
        self.panels.insert(panel_id, panel.clone());
        panel
    }

    /// Processes a hand-tracking / eye-gaze interaction event and returns the resulting action.
    pub fn handle_input(&mut self, event: HandGazeEvent) -> Option<SpatialWorkspaceAction> {
        match event {
            HandGazeEvent::GazeFocus { panel_id } => {
                if !self.panels.contains_key(&panel_id) {
                    return None;
                }
                for (id, panel) in &mut self.panels {
                    panel.focused = id == &panel_id;
                }
                Some(SpatialWorkspaceAction::FocusChanged { panel_id })
            }
            HandGazeEvent::PinchSelect { panel_id, uv } => {
                let panel = self.panels.get(&panel_id)?;
                let clamped = [uv[0].clamp(0.0, 1.0), uv[1].clamp(0.0, 1.0)];
                let (virtual_monitor_track, surface_id) = match &panel.content {
                    SpatialPanelContent::VirtualMonitor(vm) => (Some(vm.track_id.clone()), None),
                    SpatialPanelContent::SemanticSurface { surface_id, .. } => {
                        (None, Some(surface_id.clone()))
                    }
                };
                Some(SpatialWorkspaceAction::PointerClick {
                    panel_id,
                    virtual_monitor_track,
                    surface_id,
                    uv: clamped,
                })
            }
            HandGazeEvent::PinchDrag { panel_id, new_pose } => {
                let panel = self.panels.get_mut(&panel_id)?;
                panel.pose = new_pose;
                Some(SpatialWorkspaceAction::PanelMoved {
                    panel_id,
                    pose: new_pose,
                })
            }
            HandGazeEvent::DismissPanel { panel_id } => {
                self.panels.remove(&panel_id)?;
                Some(SpatialWorkspaceAction::PanelDismissed { panel_id })
            }
        }
    }

    /// Executes a natural-language voice handoff utterance (e.g.,
    /// `"Pull living room diagnostics into my headset"`).
    pub fn handle_voice_handoff(&mut self, utterance: &str) -> Option<SpatialWorkspaceAction> {
        match parse_spatial_voice_handoff(utterance)? {
            SpatialVoiceIntent::PullToHeadset {
                source_room,
                surface_key,
            } => {
                let surface_id = format!("{source_room}-{surface_key}");
                let title = format!("{} {}", source_room.replace('-', " "), surface_key);
                let panel = self.mount_semantic_surface(
                    surface_id.clone(),
                    title,
                    Some(source_room.clone()),
                );
                Some(SpatialWorkspaceAction::PullSurfaceToHeadset {
                    surface_id,
                    source_room,
                    panel,
                })
            }
            SpatialVoiceIntent::PushToRoom {
                target_room,
                surface_key,
            } => {
                let panel_id = self
                    .panels
                    .iter()
                    .find(|(_, p)| match &p.content {
                        SpatialPanelContent::SemanticSurface { surface_id, .. } => {
                            surface_id.contains(&surface_key)
                        }
                        SpatialPanelContent::VirtualMonitor(_) => false,
                    })
                    .map(|(id, _)| id.clone())?;
                let removed = self.panels.remove(&panel_id)?;
                let SpatialPanelContent::SemanticSurface { surface_id, .. } = removed.content
                else {
                    return None;
                };
                Some(SpatialWorkspaceAction::PushSurfaceToRoom {
                    surface_id,
                    target_room,
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spatial_workspace_mounts_panels_virtual_monitors_and_handles_voice_handoff() {
        let mut ws = SpatialWorkspace::new("quest-3-alex", XrHeadsetProfile::MetaQuest3);

        // 1. Mount an rtci-access macOS desktop virtual monitor inside a VideoSlot panel.
        let mon = ws.mount_virtual_monitor(VirtualMonitorBinding {
            track_id: "rtci-access-mac-1".to_owned(),
            host_label: "MacBook Pro (macOS)".to_owned(),
            host_os: DesktopHostOs::MacOs,
            resolution: (2560, 1440),
            target_fps: 60,
            interactive_input: true,
        });
        assert_eq!(mon.panel_id, "monitor:rtci-access-mac-1");
        assert!(mon.focused);

        // 2. Voice handoff pulls a physical room surface into a floating spatial panel.
        let pulled = ws
            .handle_voice_handoff("Pull living room diagnostics into my headset")
            .expect("pull handoff");
        let panel_id = match pulled {
            SpatialWorkspaceAction::PullSurfaceToHeadset {
                surface_id,
                source_room,
                panel,
            } => {
                assert_eq!(surface_id, "living-room-diagnostics");
                assert_eq!(source_room, "living-room");
                panel.panel_id
            }
            other => panic!("unexpected action: {other:?}"),
        };
        assert_eq!(ws.panels().len(), 2);

        // 3. Hand/gaze pinch-select on the virtual monitor forwards normalized UV pointer coords.
        let click = ws
            .handle_input(HandGazeEvent::PinchSelect {
                panel_id: "monitor:rtci-access-mac-1".to_owned(),
                uv: [0.5, 0.25],
            })
            .expect("pointer click");
        assert_eq!(
            click,
            SpatialWorkspaceAction::PointerClick {
                panel_id: "monitor:rtci-access-mac-1".to_owned(),
                virtual_monitor_track: Some("rtci-access-mac-1".to_owned()),
                surface_id: None,
                uv: [0.5, 0.25],
            }
        );

        // 4. Pinch-drag repositions the floating diagnostics panel.
        let new_pose = SpatialPose {
            position_m: [0.6, 1.5, -1.2],
            orientation_xyzw: [0.0, 0.0, 0.0, 1.0],
            width_m: 0.9,
            height_m: 0.6,
            world_locked: true,
        };
        let moved = ws
            .handle_input(HandGazeEvent::PinchDrag {
                panel_id: panel_id.clone(),
                new_pose,
            })
            .expect("moved");
        assert!(matches!(moved, SpatialWorkspaceAction::PanelMoved { .. }));

        // 5. Voice handoff pushes diagnostics back to living room TV.
        let pushed = ws
            .handle_voice_handoff("Send diagnostics to the living room TV")
            .expect("push handoff");
        assert_eq!(
            pushed,
            SpatialWorkspaceAction::PushSurfaceToRoom {
                surface_id: "living-room-diagnostics".to_owned(),
                target_room: "living-room".to_owned(),
            }
        );
        assert_eq!(ws.panels().len(), 1);
    }
}
