//! Runnable native thin terminal client for Raspberry Pi wall panels and HDMI TV boxes.

use std::time::Instant;

use rullama_homeauto::bridge::device_to_widget_specs;
use rullama_homeauto::{Capability, HomeDevice, Protocol};
use rullama_terminal_thin::{
    LocalWakeWordGate, RemoteKey, RemoteNavigator, SkinId, SkinRenderer, ThinProfile,
    WakeGateConfig,
};

fn build_demo_widgets() -> Vec<rullama_homeauto::bridge::SemanticWidgetSpec> {
    let mut thermo = HomeDevice::new("living-thermo", Protocol::Matter);
    thermo.name = Some("Living Room Thermostat".to_owned());
    thermo.capabilities = vec![Capability::Thermostat, Capability::Temperature];

    let mut lights = HomeDevice::new("kitchen-lights", Protocol::Zigbee);
    lights.name = Some("Kitchen Lights".to_owned());
    lights.capabilities = vec![Capability::OnOff];

    let mut lock = HomeDevice::new("front-door", Protocol::Matter);
    lock.name = Some("Front Door Lock".to_owned());
    lock.capabilities = vec![Capability::Lock];

    let mut specs = Vec::new();
    specs.extend(device_to_widget_specs(&thermo));
    specs.extend(device_to_widget_specs(&lights));
    specs.extend(device_to_widget_specs(&lock));
    specs
}

fn parse_args() -> (ThinProfile, String, SkinId) {
    let mut args = std::env::args().skip(1);
    let mut profile = ThinProfile::HdmiTvBox;
    let mut room = "living-room".to_owned();
    let mut skin = SkinId::Futuristic;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--profile" => {
                if let Some(val) = args.next() {
                    profile = match val.as_str() {
                        "wall-panel" | "pi" => ThinProfile::RaspberryPiWallPanel,
                        "hud-glasses" | "glasses" => ThinProfile::HudGlassesCompanion,
                        _ => ThinProfile::HdmiTvBox,
                    };
                }
            }
            "--room" => {
                if let Some(val) = args.next() {
                    room = val;
                }
            }
            "--skin" => {
                if let Some(val) = args.next() {
                    skin = match val.as_str() {
                        "industrial" => SkinId::Industrial,
                        "minimal" => SkinId::Minimal,
                        _ => SkinId::Futuristic,
                    };
                }
            }
            _ => {}
        }
    }
    (profile, room, skin)
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let (profile, room, skin) = parse_args();
    let mut nav = RemoteNavigator::new(2, build_demo_widgets());
    let mut gate = LocalWakeWordGate::new(WakeGateConfig::default());
    let renderer = SkinRenderer::new(room, profile, skin);

    // Render initial 10-foot / wall-panel frame and demonstrate one D-pad navigation step.
    println!("{}", renderer.render(&nav, gate.state()));
    let _ = nav.handle_key(RemoteKey::Right);
    let _ = gate.trigger_push_to_talk(Instant::now());
    println!("{}", renderer.render(&nav, gate.state()));
    Ok(())
}
