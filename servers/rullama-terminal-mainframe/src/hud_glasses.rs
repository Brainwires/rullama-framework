//! AR Smart Glasses (`TerminalFormFactor::HudGlasses`) glanceable monocular HUD projection
//! and companion gesture/voice bridge targeting Ray-Ban Meta / Hypernova / Orion-class
//! smart glasses.
//!
//! Enforces strict visual-clutter budgets (only `Metric`, `StatusBadge`, `Alert`, and short
//! live transcript lines) and delegates high-trust Tier 2 step-up approvals to a paired
//! phone/passkey companion rather than permitting voice-only unlocks on glasses.

use rullama_homeauto::bridge::{SemanticWidgetSpec, WidgetKind, WidgetTrustTier};
use serde::{Deserialize, Serialize};

/// Target smart-glasses hardware profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GlassesDeviceClass {
    /// Audio-first camera glasses paired to a phone companion (e.g., Ray-Ban Meta).
    AudioCompanion,
    /// Monocular waveguide HUD glasses with temple touch / EMG wristband (e.g., Hypernova).
    MonocularHud,
    /// Wide-FOV binocular AR glasses with hand/EMG input (e.g., Orion class).
    BinocularAr,
}

/// Visual-clutter budget enforced when projecting semantic UI onto smart glasses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HudBudget {
    /// Maximum glanceable cards displayed simultaneously (default `3`).
    pub max_cards: usize,
    /// Maximum characters per label/value line before graceful truncation (default `32`).
    pub max_line_chars: usize,
    /// Maximum characters in the active voice transcript ribbon (default `64`).
    pub max_transcript_chars: usize,
    /// Automatic dismissal window for transient alerts in milliseconds (default `6000`).
    pub auto_dismiss_ms: u64,
}

impl Default for HudBudget {
    fn default() -> Self {
        Self {
            max_cards: 3,
            max_line_chars: 32,
            max_transcript_chars: 64,
            auto_dismiss_ms: 6_000,
        }
    }
}

/// Urgency level of a glanceable HUD card.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HudSeverity {
    /// Passive informational state.
    Info,
    /// Healthy / nominal status.
    Ok,
    /// Attention needed soon.
    Warn,
    /// Immediate critical alert (always pinned to slot 0).
    Critical,
}

/// Glanceable card rendered on a monocular smart-glasses waveguide HUD.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum HudCard {
    /// Compact numeric metric (`Metric`).
    Metric {
        /// Identifier linking back to the source widget.
        id: String,
        /// Short label.
        label: String,
        /// Formatted current value.
        value: String,
        /// Optional unit string (`°F`, `%`, `W`).
        unit: Option<String>,
    },
    /// Glanceable status pill (`StatusBadge`).
    StatusBadge {
        /// Identifier linking back to the source widget.
        id: String,
        /// Short label.
        label: String,
        /// Current state summary.
        status: String,
        /// Severity tone.
        severity: HudSeverity,
        /// Whether changing this state requires hardware passkey step-up on the paired phone.
        requires_companion_step_up: bool,
    },
    /// High-priority notification (`Alert`).
    Alert {
        /// Alert identifier.
        id: String,
        /// Concise title.
        title: String,
        /// Short single-line body.
        body: String,
        /// Severity tone.
        severity: HudSeverity,
    },
}

/// Complete bounded monocular HUD frame ready to push to a glasses display or companion app.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HudFrame {
    /// Ordered glanceable cards (`cards.len() <= budget.max_cards`).
    pub cards: Vec<HudCard>,
    /// Currently focused card index for tap/EMG cycling.
    pub focused_index: usize,
    /// Optional compact live voice transcript snippet.
    pub transcript: Option<String>,
    /// Auto-dismiss deadline in milliseconds for non-pinned HUD overlays.
    pub auto_dismiss_ms: u64,
}

/// Input gesture or voice trigger arriving from smart glasses or an EMG wristband.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum GlassesGestureEvent {
    /// Single temple tap or EMG index-thumb pinch: confirm/invoke focused card.
    TapOrPinch,
    /// Double temple tap or wrist flick: dismiss active HUD overlay.
    DoubleTapOrFlick,
    /// Temple swipe forward or EMG scroll next: focus next HUD card.
    SwipeNext,
    /// Temple swipe backward or EMG scroll prev: focus previous HUD card.
    SwipePrev,
    /// Local wake word / push-to-talk utterance captured by glasses beamforming mics.
    VoiceUtterance {
        /// Transcribed or raw command text.
        text: String,
    },
}

/// Action emitted by [`HudGlassesBridge`] back to the mainframe or paired phone companion.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum HudBridgeAction {
    /// Focus moved to another HUD card.
    FocusCard {
        /// Newly focused card index.
        index: usize,
    },
    /// HUD overlay dismissed to restore unobstructed vision.
    DismissHud,
    /// Execute a Tier 0/1 glanceable card action directly on the mainframe.
    InvokeCard {
        /// Target widget/card ID.
        card_id: String,
    },
    /// Card requires Tier 2 hardware passkey step-up; hand challenge to the paired phone companion.
    DelegateCompanionStepUp {
        /// Target widget/card ID (e.g., front door lock).
        card_id: String,
        /// Companion terminal ID (unlocked phone with Face ID / Touch ID).
        companion_terminal_id: String,
    },
    /// Route a voice command captured on the glasses into `MainframeVoiceRouter`.
    ForwardVoiceTurn {
        /// Spoken text.
        text: String,
    },
}

fn truncate_ellipsis(input: &str, max_chars: usize) -> String {
    if input.chars().count() <= max_chars {
        return input.to_owned();
    }
    if max_chars <= 1 {
        return "…".to_owned();
    }
    let prefix: String = input.chars().take(max_chars - 1).collect();
    format!("{prefix}…")
}

/// Projects `rullama-homeauto` semantic widgets, alerts, and an optional transcript into a
/// clutter-free bounded [`HudFrame`] suitable for monocular AR smart glasses.
#[must_use]
pub fn project_widgets_to_hud(
    widgets: &[SemanticWidgetSpec],
    alerts: &[HudCard],
    transcript: Option<&str>,
    budget: HudBudget,
) -> HudFrame {
    let mut cards = Vec::with_capacity(budget.max_cards);

    // 1. Urgent alerts always take top priority.
    for alert in alerts {
        if cards.len() >= budget.max_cards {
            break;
        }
        cards.push(match alert {
            HudCard::Alert {
                id,
                title,
                body,
                severity,
            } => HudCard::Alert {
                id: id.clone(),
                title: truncate_ellipsis(title, budget.max_line_chars),
                body: truncate_ellipsis(body, budget.max_line_chars),
                severity: *severity,
            },
            other => other.clone(),
        });
    }

    // 2. Project glanceable metrics, status badges, and lock status (skipping dense sliders).
    for widget in widgets {
        if cards.len() >= budget.max_cards {
            break;
        }
        match &widget.widget {
            WidgetKind::Metric { unit } | WidgetKind::SparkBar { unit } => {
                cards.push(HudCard::Metric {
                    id: widget.node_id.clone(),
                    label: truncate_ellipsis(&widget.label, budget.max_line_chars),
                    value: "live".to_owned(),
                    unit: (!unit.is_empty()).then(|| unit.clone()),
                });
            }
            WidgetKind::StatusBadge | WidgetKind::Toggle => {
                cards.push(HudCard::StatusBadge {
                    id: widget.node_id.clone(),
                    label: truncate_ellipsis(&widget.label, budget.max_line_chars),
                    status: "ready".to_owned(),
                    severity: HudSeverity::Ok,
                    requires_companion_step_up: widget.min_trust == WidgetTrustTier::HardwareStepUp,
                });
            }
            WidgetKind::LockControl { unlock_min_trust } => {
                cards.push(HudCard::StatusBadge {
                    id: widget.node_id.clone(),
                    label: truncate_ellipsis(&widget.label, budget.max_line_chars),
                    status: "locked".to_owned(),
                    severity: HudSeverity::Warn,
                    requires_companion_step_up: *unlock_min_trust
                        == WidgetTrustTier::HardwareStepUp
                        || widget.min_trust == WidgetTrustTier::HardwareStepUp,
                });
            }
            WidgetKind::Slider { .. } => {
                // Sliders are too fine-grained for glanceable HUDs; keep display clutter-free.
            }
        }
    }

    let transcript = transcript.map(|t| truncate_ellipsis(t, budget.max_transcript_chars));

    HudFrame {
        cards,
        focused_index: 0,
        transcript,
        auto_dismiss_ms: budget.auto_dismiss_ms,
    }
}

/// Companion / on-glass state machine bridging smart-glasses gestures and voice to the mainframe.
#[derive(Debug, Clone)]
pub struct HudGlassesBridge {
    terminal_id: String,
    companion_terminal_id: String,
    device_class: GlassesDeviceClass,
    budget: HudBudget,
    frame: HudFrame,
    visible: bool,
}

impl HudGlassesBridge {
    /// Creates a new smart-glasses bridge paired with `companion_terminal_id` (e.g., user's phone).
    #[must_use]
    pub fn new(
        terminal_id: impl Into<String>,
        companion_terminal_id: impl Into<String>,
        device_class: GlassesDeviceClass,
        budget: HudBudget,
    ) -> Self {
        Self {
            terminal_id: terminal_id.into(),
            companion_terminal_id: companion_terminal_id.into(),
            device_class,
            budget,
            frame: HudFrame {
                cards: Vec::new(),
                focused_index: 0,
                transcript: None,
                auto_dismiss_ms: budget.auto_dismiss_ms,
            },
            visible: false,
        }
    }

    /// Returns the glasses terminal ID.
    #[must_use]
    pub fn terminal_id(&self) -> &str {
        &self.terminal_id
    }

    /// Returns the paired companion phone terminal ID used for Tier 2 passkey step-up.
    #[must_use]
    pub fn companion_terminal_id(&self) -> &str {
        &self.companion_terminal_id
    }

    /// Returns the hardware class of these smart glasses.
    #[must_use]
    pub fn device_class(&self) -> GlassesDeviceClass {
        self.device_class
    }

    /// Returns `true` if the monocular HUD overlay is currently illuminated.
    #[must_use]
    pub fn is_visible(&self) -> bool {
        self.visible
    }

    /// Returns the currently projected [`HudFrame`].
    #[must_use]
    pub fn current_frame(&self) -> &HudFrame {
        &self.frame
    }

    /// Refreshes the projected HUD frame from live `rullama-homeauto` widgets, alerts, and
    /// transcript text.
    pub fn refresh(
        &mut self,
        widgets: &[SemanticWidgetSpec],
        alerts: &[HudCard],
        transcript: Option<&str>,
    ) -> &HudFrame {
        self.frame = project_widgets_to_hud(widgets, alerts, transcript, self.budget);
        self.visible = !self.frame.cards.is_empty() || self.frame.transcript.is_some();
        &self.frame
    }

    /// Handles a temple touch, EMG wristband, or voice gesture from the smart glasses.
    pub fn handle_gesture(&mut self, event: GlassesGestureEvent) -> Option<HudBridgeAction> {
        match event {
            GlassesGestureEvent::VoiceUtterance { text } => {
                self.frame.transcript =
                    Some(truncate_ellipsis(&text, self.budget.max_transcript_chars));
                self.visible = true;
                Some(HudBridgeAction::ForwardVoiceTurn { text })
            }
            GlassesGestureEvent::DoubleTapOrFlick => {
                self.visible = false;
                Some(HudBridgeAction::DismissHud)
            }
            GlassesGestureEvent::SwipeNext => {
                if self.frame.cards.is_empty() {
                    return None;
                }
                self.visible = true;
                self.frame.focused_index = (self.frame.focused_index + 1) % self.frame.cards.len();
                Some(HudBridgeAction::FocusCard {
                    index: self.frame.focused_index,
                })
            }
            GlassesGestureEvent::SwipePrev => {
                if self.frame.cards.is_empty() {
                    return None;
                }
                self.visible = true;
                self.frame.focused_index = if self.frame.focused_index == 0 {
                    self.frame.cards.len() - 1
                } else {
                    self.frame.focused_index - 1
                };
                Some(HudBridgeAction::FocusCard {
                    index: self.frame.focused_index,
                })
            }
            GlassesGestureEvent::TapOrPinch => {
                let card = self.frame.cards.get(self.frame.focused_index)?;
                match card {
                    HudCard::StatusBadge {
                        id,
                        requires_companion_step_up: true,
                        ..
                    } => Some(HudBridgeAction::DelegateCompanionStepUp {
                        card_id: id.clone(),
                        companion_terminal_id: self.companion_terminal_id.clone(),
                    }),
                    HudCard::StatusBadge { id, .. }
                    | HudCard::Metric { id, .. }
                    | HudCard::Alert { id, .. } => Some(HudBridgeAction::InvokeCard {
                        card_id: id.clone(),
                    }),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use rullama_homeauto::bridge::device_to_widget_specs;
    use rullama_homeauto::{Capability, HomeDevice, Protocol};

    use super::*;

    #[test]
    fn hud_projection_enforces_clutter_budget_and_delegates_lock_step_up_to_phone() {
        let mut lock = HomeDevice::new("front-door", Protocol::Matter);
        lock.name = Some("Front Door".to_owned());
        lock.capabilities = vec![Capability::Lock];

        let mut thermo = HomeDevice::new("living-thermo", Protocol::Matter);
        thermo.name = Some("Living Room".to_owned());
        thermo.capabilities = vec![Capability::Thermostat, Capability::Temperature];

        let mut widgets = device_to_widget_specs(&lock);
        widgets.extend(device_to_widget_specs(&thermo));

        let alert = HudCard::Alert {
            id: "motion-porch".to_owned(),
            title: "Front Porch Motion".to_owned(),
            body: "Package delivered at front door".to_owned(),
            severity: HudSeverity::Critical,
        };

        let mut bridge = HudGlassesBridge::new(
            "glasses-alex",
            "iphone-alex",
            GlassesDeviceClass::MonocularHud,
            HudBudget::default(),
        );
        let frame = bridge.refresh(
            &widgets,
            &[alert],
            Some("Front door is locked. Living room is 72 degrees."),
        );

        // Max 3 cards: urgent alert pinned first, then Front Door lock badge, then temp metric
        // (thermostat slider is stripped for glanceability).
        assert_eq!(frame.cards.len(), 3);
        assert!(matches!(frame.cards[0], HudCard::Alert { .. }));
        assert!(matches!(
            frame.cards[1],
            HudCard::StatusBadge {
                requires_companion_step_up: true,
                ..
            }
        ));

        // Swipe to the Front Door lock card and pinch -> delegates WebAuthn step-up to phone!
        assert_eq!(
            bridge.handle_gesture(GlassesGestureEvent::SwipeNext),
            Some(HudBridgeAction::FocusCard { index: 1 })
        );
        let action = bridge.handle_gesture(GlassesGestureEvent::TapOrPinch);
        assert_eq!(
            action,
            Some(HudBridgeAction::DelegateCompanionStepUp {
                card_id: "front-door:lock".to_owned(),
                companion_terminal_id: "iphone-alex".to_owned(),
            })
        );

        // Double tap dismisses the HUD cleanly.
        assert_eq!(
            bridge.handle_gesture(GlassesGestureEvent::DoubleTapOrFlick),
            Some(HudBridgeAction::DismissHud)
        );
        assert!(!bridge.is_visible());
    }
}
