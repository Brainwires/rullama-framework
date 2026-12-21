//! Lightweight skinnable 10-foot / wall-panel semantic UI renderer for native thin clients.

use std::fmt::Write as _;

use rullama_homeauto::bridge::WidgetTrustTier;
use serde::{Deserialize, Serialize};

use crate::navigation::{RemoteNavigator, ThinProfile};
use crate::wake_word::GateState;

/// Built-in declarative skin presets matching the Brainwires Terminal Fabric spec.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkinId {
    /// Dark teal rail console skin.
    Futuristic,
    /// High-contrast amber/slate instrumentation skin.
    Industrial,
    /// Clean monochrome ambient display skin.
    Minimal,
}

impl SkinId {
    /// Cycles to the next built-in skin.
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Futuristic => Self::Industrial,
            Self::Industrial => Self::Minimal,
            Self::Minimal => Self::Futuristic,
        }
    }

    /// Returns the human-readable skin name.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Futuristic => "FUTURISTIC",
            Self::Industrial => "INDUSTRIAL",
            Self::Minimal => "MINIMAL",
        }
    }
}

/// Pure-Rust semantic renderer producing compact 10-foot text/ANSI frames for framebuffer or
/// terminal displays.
#[derive(Debug, Clone)]
pub struct SkinRenderer {
    room_id: String,
    profile: ThinProfile,
    skin: SkinId,
}

impl SkinRenderer {
    /// Creates a new renderer for `room_id`, `profile`, and `skin`.
    #[must_use]
    pub fn new(room_id: impl Into<String>, profile: ThinProfile, skin: SkinId) -> Self {
        Self {
            room_id: room_id.into(),
            profile,
            skin,
        }
    }

    /// Cycles the active skin and returns the new [`SkinId`].
    pub fn cycle_skin(&mut self) -> SkinId {
        self.skin = self.skin.next();
        self.skin
    }

    /// Returns the active [`SkinId`].
    #[must_use]
    pub fn skin(&self) -> SkinId {
        self.skin
    }

    /// Renders the current semantic dashboard frame as a bounded UTF-8 text surface.
    #[must_use]
    pub fn render(&self, nav: &RemoteNavigator, mic_state: GateState) -> String {
        let mut out = String::new();
        let (border_h, focus_l, focus_r) = match self.skin {
            SkinId::Futuristic => ('═', "▶ [", "] ◀"),
            SkinId::Industrial => ('━', ">> ", " <<"),
            SkinId::Minimal => ('─', " * ", "   "),
        };
        let rule: String = std::iter::repeat_n(border_h, 64).collect();
        let mic_badge = match mic_state {
            GateState::Standby => "MIC:STANDBY",
            GateState::Open => "MIC:LISTENING",
        };
        let _ = writeln!(out, "{rule}");
        let _ = writeln!(
            out,
            " BRAINWIRES THIN TERMINAL | ROOM: {} | {:?} | SKIN: {} | {}",
            self.room_id,
            self.profile,
            self.skin.label(),
            mic_badge
        );
        let _ = writeln!(out, "{rule}");

        if nav.is_standby() {
            let _ = writeln!(out, "  [HDMI-CEC STANDBY — Press any remote key to wake]");
            let _ = writeln!(out, "{rule}");
            return out;
        }

        for (idx, tile) in nav.tiles().iter().enumerate() {
            let is_focused = idx == nav.focused_index();
            let unit = tile.unit().unwrap_or("");
            let trust = if tile.spec.min_trust == WidgetTrustTier::HardwareStepUp {
                " [PASSKEY]"
            } else {
                ""
            };
            let edit_flag = if is_focused && nav.is_editing_slider() {
                " <ADJUST ←/→>"
            } else {
                ""
            };
            if is_focused {
                let _ = writeln!(
                    out,
                    " {focus_l}{}: {}{}{trust}{edit_flag}{focus_r}",
                    tile.spec.label, tile.display_value, unit
                );
            } else {
                let _ = writeln!(
                    out,
                    "    {}: {}{}{trust}",
                    tile.spec.label, tile.display_value, unit
                );
            }
        }
        let _ = writeln!(out, "{rule}");
        let _ = writeln!(
            out,
            " Keys: Arrows=Focus | Enter=Select | Esc=Back | M=Mic | S=Skin | Q=Quit"
        );
        out
    }
}

#[cfg(test)]
mod tests {
    use rullama_homeauto::bridge::device_to_widget_specs;
    use rullama_homeauto::{Capability, HomeDevice, Protocol};

    use super::*;

    #[test]
    fn renderer_switches_skins_and_marks_passkey_controls() {
        let mut lock = HomeDevice::new("front-door", Protocol::Matter);
        lock.name = Some("Front Door".to_owned());
        lock.capabilities = vec![Capability::Lock];

        let nav = RemoteNavigator::new(2, device_to_widget_specs(&lock));
        let mut renderer =
            SkinRenderer::new("living-room", ThinProfile::HdmiTvBox, SkinId::Futuristic);

        let frame_fut = renderer.render(&nav, GateState::Standby);
        assert!(frame_fut.contains("SKIN: FUTURISTIC"));
        assert!(frame_fut.contains("[PASSKEY]"));

        renderer.cycle_skin();
        let frame_ind = renderer.render(&nav, GateState::Open);
        assert!(frame_ind.contains("SKIN: INDUSTRIAL"));
        assert!(frame_ind.contains("MIC:LISTENING"));
    }
}
