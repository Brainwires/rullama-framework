//! Brainwires Terminal Fabric — Phase 0 Mac Mainframe Binary.
//!
//! Serves the thin PWA terminal (Futuristic / Industrial / Minimal skins), negotiates real
//! `rtci` WebRTC connections (DataChannels + Opus audio + pure-Rust VP8 HUD video), exports live
//! RFC 9266 DTLS channel bindings into `rtci-terminal::TerminalHub`, and verifies hardware
//! WebAuthn Passkey step-up assertions on the Front Door Lock.

mod home;
mod hud_video;
mod webauthn;
mod webrtc;

use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result};
use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::http::header;
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use clap::Parser;
use futures_util::{SinkExt as _, StreamExt as _};
use rand::RngCore as _;
use rtci::peer_connection::transport::RTCIceCandidateInit;
use rtci_terminal::{
    ActionValue, AssistantState, AudioLevelObservation, ChallengeId, ControlMessage, HubConfig,
    HubOutput, NodeId, SurfaceId, TerminalHub, TerminalId, TrustTier, UiMessage,
};
use serde::{Deserialize, Serialize};
use tokio::sync::{Mutex, mpsc};
use tracing::{info, warn};

use crate::home::{
    CommandOutcome, NODE_FRONT_DOOR, NODE_NAV, SURFACE_CLIMATE, SURFACE_HOME, SURFACE_NETWORK,
    SimulatedHome, compute_action_digest,
};
use crate::webauthn::{PasskeyRegistry, WebAuthnStepUpVerifier};
use crate::webrtc::{PeerCommand, PeerEvent, detect_lan_ipv4, spawn_terminal_peer};

const INDEX_HTML: &str = include_str!("../static/index.html");
const XR_HTML: &str = include_str!("../static/xr.html");
const SKINS_CSS: &str = include_str!("../static/skins.css");
const APP_JS: &str = include_str!("../static/app.js");
const XR_JS: &str = include_str!("../static/xr.js");

/// CLI options for the Brainwires Terminal Fabric Phase 0 Mainframe.
#[derive(Debug, Parser)]
#[command(
    name = "terminal-fabric-mainframe",
    about = "Brainwires Terminal Fabric Phase 0 Mac Mainframe (rtci + rtci-terminal + WebAuthn)"
)]
struct Cli {
    /// Port to serve the thin PWA terminal and WebRTC signaling WebSocket.
    #[arg(long, default_value_t = 8443)]
    port: u16,

    /// Bind address (default 0.0.0.0 so LAN phones can connect).
    #[arg(long, default_value = "0.0.0.0")]
    bind: String,

    /// Enable self-signed HTTPS (required on non-localhost LAN IPs for phone Passkeys & mic).
    #[arg(long, default_value_t = false)]
    https: bool,
}

struct MainframeCore {
    hub: TerminalHub,
    home: SimulatedHome,
    peers: HashMap<TerminalId, mpsc::UnboundedSender<PeerCommand>>,
    surface_rev: u64,
    challenge_counter: u64,
}

impl MainframeCore {
    fn new() -> Self {
        let mut hub = TerminalHub::new(HubConfig {
            initial_trust_tier: TrustTier::ContinuousPresence,
            ..HubConfig::default()
        });
        let home = SimulatedHome::default();
        for surface in home.build_all_surfaces(0, 1) {
            let _ = hub.surfaces_mut().register(surface);
        }
        Self {
            hub,
            home,
            peers: HashMap::new(),
            surface_rev: 1,
            challenge_counter: 1,
        }
    }

    fn next_challenge(&mut self) -> (ChallengeId, [u8; 32]) {
        let id = ChallengeId::new(format!("ch-{}", self.challenge_counter));
        self.challenge_counter = self.challenge_counter.wrapping_add(1);
        let mut nonce = [0u8; 32];
        rand::rng().fill_bytes(&mut nonce);
        (id, nonce)
    }

    fn dispatch_outputs(&self, outputs: Vec<HubOutput>) {
        for out in outputs {
            match out {
                HubOutput::SendControl {
                    terminal_id,
                    message,
                } => {
                    if let Some(tx) = self.peers.get(&terminal_id) {
                        let _ = tx.send(PeerCommand::SendControl(message));
                    }
                }
                HubOutput::SendUi {
                    terminal_id,
                    message,
                } => {
                    if let Some(tx) = self.peers.get(&terminal_id) {
                        let _ = tx.send(PeerCommand::SendUi(message));
                    }
                }
                HubOutput::FloorChanged(decision) => {
                    info!(winner = ?decision.winner, room = ?decision.room_id, "Voice floor updated");
                }
                _ => {}
            }
        }
    }

    fn refresh_all_surfaces(&mut self) {
        self.surface_rev = self.surface_rev.wrapping_add(1);
        let online = self.peers.len();
        let surfaces = self.home.build_all_surfaces(online, self.surface_rev);
        for surface in surfaces {
            if let Ok(outputs) = self.hub.update_surface(surface) {
                self.dispatch_outputs(outputs);
            }
        }
        for tx in self.peers.values() {
            let _ = tx.send(PeerCommand::UpdateHudState {
                agent_state: self.home.agent_state,
                door_locked: self.home.front_door_locked,
            });
        }
    }
}

#[derive(Clone)]
struct AppState {
    core: Arc<Mutex<MainframeCore>>,
    passkeys: PasskeyRegistry,
    verifier: WebAuthnStepUpVerifier,
    event_tx: mpsc::UnboundedSender<PeerEvent>,
    lan_ip: IpAddr,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum SignalInbound {
    Offer { terminal_id: String, sdp: String },
    IceCandidate { candidate: RTCIceCandidateInit },
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum SignalOutbound {
    Answer {
        sdp: String,
        candidates: Vec<RTCIceCandidateInit>,
    },
    Error {
        message: String,
    },
}

#[derive(Debug, Deserialize)]
struct RegisterPasskeyReq {
    credential_id: String,
    public_key_spki_b64url: String,
}

#[derive(Debug, Serialize)]
struct RegisterPasskeyResp {
    ok: bool,
    enrolled_count: usize,
    message: String,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "terminal_fabric_poc=info,warn".into()),
        )
        .init();

    let cli = Cli::parse();
    let lan_ip = detect_lan_ipv4();
    let passkeys = PasskeyRegistry::default();
    let verifier = WebAuthnStepUpVerifier::new(passkeys.clone());
    let core = Arc::new(Mutex::new(MainframeCore::new()));
    let (event_tx, event_rx) = mpsc::unbounded_channel();

    let state = AppState {
        core: core.clone(),
        passkeys,
        verifier,
        event_tx,
        lan_ip,
    };

    // Spawn central coordinator loop handling PeerEvents and 1 Hz telemetry/timeout ticks.
    tokio::spawn(run_coordinator(state.clone(), event_rx));

    let app = Router::new()
        .route("/", get(|| async { Html(INDEX_HTML) }))
        .route("/xr", get(|| async { Html(XR_HTML) }))
        .route("/skins.css", get(serve_css))
        .route("/app.js", get(serve_js))
        .route("/xr.js", get(serve_xr_js))
        .route("/ws/signal", get(ws_signal_handler))
        .route("/api/webauthn/register", post(register_passkey_handler))
        .with_state(state);

    let bind_addr: SocketAddr = format!("{}:{}", cli.bind, cli.port)
        .parse()
        .context("invalid bind address")?;

    if cli.https {
        #[allow(deprecated)]
        let _ = rustls::crypto::ring::default_provider().install_default();
        let sans = vec![
            "localhost".to_owned(),
            "127.0.0.1".to_owned(),
            lan_ip.to_string(),
        ];
        let cert = rcgen::generate_simple_self_signed(sans).context("generate self-signed cert")?;
        let tls_config = axum_server::tls_rustls::RustlsConfig::from_der(
            vec![cert.cert.der().to_vec()],
            cert.key_pair.serialize_der(),
        )
        .await
        .context("build rustls config")?;

        info!(
            "Brainwires Terminal Fabric Mainframe (HTTPS) listening on https://localhost:{} and https://{}:{}",
            cli.port, lan_ip, cli.port
        );
        axum_server::bind_rustls(bind_addr, tls_config)
            .serve(app.into_make_service())
            .await?;
    } else {
        info!(
            "Brainwires Terminal Fabric Mainframe (HTTP) listening on http://localhost:{} (LAN: http://{}:{}, pass --https for phone Passkeys/mic)",
            cli.port, lan_ip, cli.port
        );
        let listener = tokio::net::TcpListener::bind(bind_addr).await?;
        axum::serve(listener, app).await?;
    }

    Ok(())
}

async fn serve_css() -> Response {
    (
        [(header::CONTENT_TYPE, "text/css; charset=utf-8")],
        SKINS_CSS,
    )
        .into_response()
}

async fn serve_js() -> Response {
    (
        [(
            header::CONTENT_TYPE,
            "application/javascript; charset=utf-8",
        )],
        APP_JS,
    )
        .into_response()
}

async fn serve_xr_js() -> Response {
    (
        [(
            header::CONTENT_TYPE,
            "application/javascript; charset=utf-8",
        )],
        XR_JS,
    )
        .into_response()
}

async fn register_passkey_handler(
    State(state): State<AppState>,
    Json(req): Json<RegisterPasskeyReq>,
) -> Json<RegisterPasskeyResp> {
    let spki = match URL_SAFE_NO_PAD.decode(&req.public_key_spki_b64url) {
        Ok(bytes) => bytes,
        Err(err) => {
            return Json(RegisterPasskeyResp {
                ok: false,
                enrolled_count: state.passkeys.count(),
                message: format!("invalid base64url SPKI key: {err}"),
            });
        }
    };
    match state
        .passkeys
        .register_spki_der(req.credential_id.clone(), &spki)
    {
        Ok(()) => {
            info!(credential_id = %req.credential_id, "Enrolled WebAuthn P-256 Passkey");
            Json(RegisterPasskeyResp {
                ok: true,
                enrolled_count: state.passkeys.count(),
                message: format!(
                    "Passkey `{}` enrolled for Front Door step-up.",
                    req.credential_id
                ),
            })
        }
        Err(err) => Json(RegisterPasskeyResp {
            ok: false,
            enrolled_count: state.passkeys.count(),
            message: err,
        }),
    }
}

async fn ws_signal_handler(
    ws: WebSocketUpgrade,
    State(state): State<AppState>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_signal_ws(socket, state))
}

async fn handle_signal_ws(socket: WebSocket, state: AppState) {
    let (mut ws_tx, mut ws_rx) = socket.split();
    let mut peer_cmd_tx: Option<mpsc::UnboundedSender<PeerCommand>> = None;

    while let Some(Ok(msg)) = ws_rx.next().await {
        let Message::Text(text) = msg else {
            continue;
        };
        let parsed: SignalInbound = match serde_json::from_str(&text) {
            Ok(v) => v,
            Err(err) => {
                let err_json = serde_json::to_string(&SignalOutbound::Error {
                    message: format!("bad signaling message: {err}"),
                })
                .unwrap_or_default();
                let _ = ws_tx.send(Message::Text(err_json.into())).await;
                continue;
            }
        };

        match parsed {
            SignalInbound::Offer { terminal_id, sdp } => {
                let tid = TerminalId::new(terminal_id);
                match spawn_terminal_peer(tid.clone(), sdp, state.lan_ip, state.event_tx.clone())
                    .await
                {
                    Ok((answer_sdp, candidates, cmd_tx)) => {
                        {
                            let mut core = state.core.lock().await;
                            core.peers.insert(tid.clone(), cmd_tx.clone());
                        }
                        peer_cmd_tx = Some(cmd_tx);
                        let resp = serde_json::to_string(&SignalOutbound::Answer {
                            sdp: answer_sdp,
                            candidates,
                        })
                        .unwrap_or_default();
                        let _ = ws_tx.send(Message::Text(resp.into())).await;
                    }
                    Err(err) => {
                        warn!(terminal = %tid, error = %err, "WebRTC offer failed");
                        let resp = serde_json::to_string(&SignalOutbound::Error {
                            message: err.to_string(),
                        })
                        .unwrap_or_default();
                        let _ = ws_tx.send(Message::Text(resp.into())).await;
                    }
                }
            }
            SignalInbound::IceCandidate { candidate } => {
                if let Some(tx) = &peer_cmd_tx {
                    let _ = tx.send(PeerCommand::RemoteIceCandidate(candidate));
                }
            }
        }
    }
}

async fn run_coordinator(state: AppState, mut event_rx: mpsc::UnboundedReceiver<PeerEvent>) {
    let mut telemetry_tick = tokio::time::interval(Duration::from_secs(1));
    telemetry_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    loop {
        tokio::select! {
            ev = event_rx.recv() => {
                let Some(ev) = ev else {
                    break;
                };
                handle_peer_event(&state, ev).await;
            }
            _ = telemetry_tick.tick() => {
                let mut core = state.core.lock().await;
                let timeout_out = core.hub.handle_timeout(Instant::now());
                core.dispatch_outputs(timeout_out);
                if !core.peers.is_empty() {
                    core.home.tick_telemetry();
                    core.refresh_all_surfaces();
                }
            }
        }
    }
}

async fn handle_peer_event(state: &AppState, event: PeerEvent) {
    let now = Instant::now();
    let mut core = state.core.lock().await;

    match event {
        PeerEvent::ChannelBindingChanged {
            terminal_id,
            binding,
        } => {
            let invalidated = core.hub.update_channel_binding(&terminal_id, binding);
            info!(
                terminal = %terminal_id,
                has_binding = binding.is_some(),
                invalidated,
                "Updated RFC 9266 DTLS channel binding"
            );
        }
        PeerEvent::ControlReceived {
            terminal_id,
            message,
            channel_binding,
        } => {
            let is_hello = matches!(message, ControlMessage::Hello { .. });
            match core.hub.handle_control(
                now,
                &terminal_id,
                message,
                channel_binding,
                &state.verifier,
            ) {
                Ok(outputs) => {
                    let mut authorized_actions = Vec::new();
                    let mut voice_commands = Vec::new();
                    for out in &outputs {
                        match out {
                            HubOutput::ActionAuthorized {
                                terminal_id,
                                surface_id,
                                node_id,
                                value,
                                step_up_verified,
                            } => {
                                authorized_actions.push((
                                    terminal_id.clone(),
                                    surface_id.clone(),
                                    node_id.clone(),
                                    value.clone(),
                                    *step_up_verified,
                                ));
                            }
                            HubOutput::VoiceTranscriptReceived {
                                terminal_id,
                                role,
                                text,
                                is_final,
                            } if role == "user" && *is_final => {
                                voice_commands.push((terminal_id.clone(), text.clone()));
                            }
                            _ => {}
                        }
                    }
                    core.dispatch_outputs(outputs);

                    // On Hello, mount `home-overview` on the new terminal and refresh badges.
                    if is_hello {
                        if let Ok(mount_out) = core
                            .hub
                            .mount_surface(&SurfaceId::new(SURFACE_HOME), &terminal_id)
                        {
                            core.dispatch_outputs(mount_out);
                        }
                        core.refresh_all_surfaces();
                    }

                    // Execute any newly verified step-up actions (e.g., Front Door Unlock!).
                    for (tid, _sid, nid, val, step_up) in authorized_actions {
                        if let Some(reply) = core.home.apply_authorized_action(&nid, &val) {
                            core.home.agent_state = AssistantState::Idle;
                            core.home.push_transcript("assistant", &reply);
                            core.refresh_all_surfaces();
                            if let Some(tx) = core.peers.get(&tid) {
                                let _ = tx.send(PeerCommand::PlayChime {
                                    freq_hz: if step_up { 880.0 } else { 660.0 },
                                    duration_ms: 180,
                                });
                            }
                        }
                    }

                    // Process natural-language voice/text commands.
                    for (tid, utterance) in voice_commands {
                        handle_voice_command(&mut core, now, &tid, &utterance);
                    }
                }
                Err(err) => {
                    warn!(terminal = %terminal_id, error = %err, "control handling failed");
                }
            }
        }
        PeerEvent::UiReceived {
            terminal_id,
            message,
        } => {
            let (ch_id, nonce) = core.next_challenge();
            let digest = match &message {
                UiMessage::ActionInvoke {
                    surface_id,
                    node_id,
                    value,
                } => compute_action_digest(surface_id, node_id, value),
                _ => [0u8; 32],
            };

            match core
                .hub
                .handle_ui(now, &terminal_id, message, ch_id, nonce, digest)
            {
                Ok(outputs) => {
                    let mut authorized = Vec::new();
                    let mut awaiting_step_up = false;
                    for out in &outputs {
                        match out {
                            HubOutput::ActionAuthorized {
                                terminal_id,
                                node_id,
                                value,
                                ..
                            } => authorized.push((
                                terminal_id.clone(),
                                node_id.clone(),
                                value.clone(),
                            )),
                            HubOutput::SendControl {
                                message: ControlMessage::StepUpChallenge(_),
                                ..
                            } => awaiting_step_up = true,
                            _ => {}
                        }
                    }
                    core.dispatch_outputs(outputs);

                    if awaiting_step_up {
                        core.home.agent_state = AssistantState::AwaitingStepUp;
                        core.home.push_transcript(
                            "assistant",
                            "Passkey verification required (DTLS channel-bound) to unlock Front Door.",
                        );
                        core.refresh_all_surfaces();
                    }

                    for (tid, nid, val) in authorized {
                        // Handle domain nav switching.
                        if nid.as_str() == NODE_NAV
                            && let ActionValue::Select { id } = &val
                        {
                            let target_sid = SurfaceId::new(id.as_str());
                            for sid_str in [SURFACE_HOME, SURFACE_CLIMATE, SURFACE_NETWORK] {
                                let sid = SurfaceId::new(sid_str);
                                if sid != target_sid
                                    && let Ok(Some(unmount)) =
                                        core.hub.surfaces_mut().unmount(&sid, &tid, "nav_switch")
                                {
                                    core.dispatch_outputs(vec![HubOutput::SendUi {
                                        terminal_id: tid.clone(),
                                        message: unmount,
                                    }]);
                                }
                            }
                            if let Ok(mount_out) = core.hub.mount_surface(&target_sid, &tid) {
                                core.dispatch_outputs(mount_out);
                            }
                            continue;
                        }

                        if let Some(reply) = core.home.apply_authorized_action(&nid, &val) {
                            core.home.push_transcript("assistant", &reply);
                            core.refresh_all_surfaces();
                            if let Some(tx) = core.peers.get(&tid) {
                                let _ = tx.send(PeerCommand::PlayChime {
                                    freq_hz: 587.3,
                                    duration_ms: 120,
                                });
                            }
                        }
                    }
                }
                Err(err) => {
                    warn!(terminal = %terminal_id, error = %err, "ui handling failed");
                }
            }
        }
        PeerEvent::InputReceived {
            terminal_id,
            message,
        } => {
            info!(terminal = %terminal_id, ?message, "Input event received on rtci-terminal/input");
        }
        PeerEvent::VoiceActivity {
            terminal_id,
            room_id,
            level_dbov,
            voice_activity,
        } => {
            let outputs = core.hub.observe_audio_level(
                now,
                AudioLevelObservation {
                    terminal_id,
                    room_id,
                    level_dbov,
                    voice_activity,
                    capture_time_ms: None,
                    recent_interaction: false,
                },
            );
            core.dispatch_outputs(outputs);
        }
        PeerEvent::Disconnected { terminal_id } => {
            core.peers.remove(&terminal_id);
            let outputs = core.hub.disconnect_terminal(now, &terminal_id);
            core.dispatch_outputs(outputs);
            core.refresh_all_surfaces();
            info!(terminal = %terminal_id, "Terminal disconnected");
        }
    }
}

fn handle_voice_command(
    core: &mut MainframeCore,
    now: Instant,
    origin: &TerminalId,
    utterance: &str,
) {
    core.home.push_transcript("user", utterance);
    let summaries = core.hub.terminal_summaries();
    let outcome = core.home.parse_command(utterance, &summaries, origin);

    match outcome {
        CommandOutcome::StateUpdated { reply } => {
            core.home.agent_state = AssistantState::Speaking;
            core.home.push_transcript("assistant", &reply);
            core.refresh_all_surfaces();
            if let Some(tx) = core.peers.get(origin) {
                let _ = tx.send(PeerCommand::PlayChime {
                    freq_hz: 659.25,
                    duration_ms: 160,
                });
            }
            core.home.agent_state = AssistantState::Idle;
        }
        CommandOutcome::ShowSurface { surface_id, reply } => {
            core.home.push_transcript("assistant", &reply);
            if let Ok(mount_out) = core.hub.mount_surface(&surface_id, origin) {
                core.dispatch_outputs(mount_out);
            }
            core.refresh_all_surfaces();
        }
        CommandOutcome::Handoff {
            surface_id,
            to_terminal,
            mode,
            reply,
        } => {
            core.home.push_transcript("assistant", &reply);
            if let Ok(handoff_out) =
                core.hub
                    .handoff_surface(&surface_id, Some(origin), &to_terminal, mode)
            {
                core.dispatch_outputs(handoff_out);
            }
            core.refresh_all_surfaces();
        }
        CommandOutcome::InvokeLockAction { locked, reply } => {
            core.home.push_transcript("assistant", &reply);
            let sid = SurfaceId::new(SURFACE_HOME);
            let nid = NodeId::new(NODE_FRONT_DOOR);
            let val = ActionValue::Bool { value: locked };
            let digest = compute_action_digest(&sid, &nid, &val);
            let (ch_id, nonce) = core.next_challenge();
            if let Ok(outputs) = core.hub.handle_ui(
                now,
                origin,
                UiMessage::ActionInvoke {
                    surface_id: sid,
                    node_id: nid.clone(),
                    value: val.clone(),
                },
                ch_id,
                nonce,
                digest,
            ) {
                let authorized = outputs
                    .iter()
                    .any(|o| matches!(o, HubOutput::ActionAuthorized { .. }));
                let step_up = outputs.iter().any(|o| {
                    matches!(
                        o,
                        HubOutput::SendControl {
                            message: ControlMessage::StepUpChallenge(_),
                            ..
                        }
                    )
                });
                core.dispatch_outputs(outputs);
                if authorized {
                    let _ = core.home.apply_authorized_action(&nid, &val);
                } else if step_up {
                    core.home.agent_state = AssistantState::AwaitingStepUp;
                }
            }
            core.refresh_all_surfaces();
        }
        CommandOutcome::Unrecognized { reply } => {
            core.home.push_transcript("assistant", &reply);
            core.refresh_all_surfaces();
        }
    }
}
