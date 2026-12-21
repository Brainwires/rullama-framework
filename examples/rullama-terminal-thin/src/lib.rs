#![deny(missing_docs)]

//! Native lightweight thin terminal client for the Brainwires Terminal Fabric (`rtci-terminal`).
//!
//! Designed for resource-constrained hardware endpoints where a full Chromium/WebView runtime
//! is unnecessary:
//! - **Raspberry Pi wall touch panels** (`ThinProfile::RaspberryPiWallPanel`)
//! - **HDMI TV boxes** (`ThinProfile::HdmiTvBox`) with 10-foot D-pad, IR, and HDMI-CEC remote
//!   navigation
//! - **Smart-glasses companion HUD** (`ThinProfile::HudGlassesCompanion`)
//!
//! Includes:
//! - [`navigation::RemoteNavigator`]: deterministic 10-foot spatial focus engine for D-pad /
//!   IR / HDMI-CEC keys (`Up`, `Down`, `Left`, `Right`, `Select`, `Back`, `Mic`, `CecStandby`).
//! - [`wake_word::LocalWakeWordGate`]: lightweight energy + zero-crossing wake-word gate that
//!   keeps LAN uplink audio silent until local wake onset or push-to-talk.
//! - [`renderer::SkinRenderer`]: zero-dependency 10-foot ANSI/framebuffer semantic UI renderer
//!   supporting `Futuristic`, `Industrial`, and `Minimal` skins over identical semantic state.

/// 10-foot D-pad, IR, and HDMI-CEC remote navigation state machine.
pub mod navigation;
/// Skinnable ANSI / wall-panel semantic UI renderer.
pub mod renderer;
/// Lightweight local wake-word & push-to-talk audio gate.
pub mod wake_word;

pub use navigation::{
    NavigationAction, RemoteKey, RemoteNavigator, ThinProfile, WidgetTile, cec_opcode_to_key,
};
pub use renderer::{SkinId, SkinRenderer};
pub use wake_word::{GateState, LocalWakeWordGate, WakeGateConfig, WakeGateEvent};
