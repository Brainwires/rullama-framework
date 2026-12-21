//! Per-terminal WebRTC session driver built on `rtci` (`RTCPeerConnection`),
//! `rtci-terminal` DataChannels, `rtci-audio::gateway::VoiceAgentPipeline`, and
//! pure-Rust VP8 HUD video via `rtci-video`.

use std::net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket as StdUdpSocket};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result};
use bytes::BytesMut;
use rtci::data_channel::RTCDataChannelId;
use rtci::media_stream::MediaStreamTrack;
use rtci::peer_connection::configuration::RTCConfigurationBuilder;
use rtci::peer_connection::configuration::interceptor_registry::{
    DefaultInterceptorOptions, Registry, register_default_interceptors_with_options,
};
use rtci::peer_connection::configuration::media_engine::{
    MIME_TYPE_OPUS, MIME_TYPE_RTX, MIME_TYPE_VP8, MediaEngine,
};
use rtci::peer_connection::configuration::setting_engine::SettingEngineBuilder;
use rtci::peer_connection::event::{RTCDataChannelEvent, RTCPeerConnectionEvent};
use rtci::peer_connection::message::RTCMessage;
use rtci::peer_connection::sdp::RTCSessionDescription;
use rtci::peer_connection::state::RTCPeerConnectionState;
use rtci::peer_connection::transport::{
    CandidateConfig, CandidateHostConfig, RTCIceCandidate, RTCIceCandidateInit,
};
use rtci::peer_connection::{RTCPeerConnection, RTCPeerConnectionBuilder};
use rtci::rtp_transceiver::rtp_sender::{
    RTCPFeedback, RTCRtpCodec, RTCRtpCodecParameters, RTCRtpCodingParameters,
    RTCRtpEncodingParameters, RTCRtpRtxParameters, RtpCodecKind,
};
use rtci::sansio::Protocol as _;
use rtci::shared::{TaggedBytesMut, TransportContext, TransportProtocol};
use rtci_audio::gateway::{AgentAudioEvent, VoiceAgentConfig, VoiceAgentPipeline};
use rtci_terminal::{
    AssistantState, CONTROL_CHANNEL_LABEL, ControlMessage, Envelope, INPUT_CHANNEL_LABEL,
    InputMessage, RoomId, TerminalId, UI_CHANNEL_LABEL, UiMessage, decode_envelope,
    encode_envelope,
};
use rtci_video::codec::vp8::Vp8Encoder;
use rtci_video::encoder::{EncodeError, VideoEncoder};
use rtci_video::engine::{RtpStart, VideoSender};
use rtci_video::send::SendConfig;
use tokio::net::UdpSocket;
use tokio::sync::mpsc;
use tracing::{debug, info, warn};

use crate::hud_video::{HUD_FPS, HudFrameGenerator};

const OPUS_PT: u8 = 111;
const VP8_PT: u8 = 96;
const RTX_PT: u8 = 97;
const AUDIO_SSRC: u32 = 0x4257_0001;
const VIDEO_SSRC: u32 = 0x4257_0002;
const VIDEO_RTX_SSRC: u32 = 0x4257_0003;

/// Commands delivered from the mainframe coordinator to a single terminal's WebRTC session task.
#[derive(Debug)]
pub enum PeerCommand {
    /// Remote ICE candidate trickled from browser over `/ws/signal`.
    RemoteIceCandidate(RTCIceCandidateInit),
    /// Transmit a `ControlMessage` over `rtci-terminal/control`.
    SendControl(ControlMessage),
    /// Transmit a `UiMessage` over `rtci-terminal/ui`.
    SendUi(UiMessage),
    /// Update visual HUD state (assistant state + door lock status).
    UpdateHudState {
        agent_state: AssistantState,
        door_locked: bool,
    },
    /// Play a short confirmation chime via `VoiceAgentPipeline` Opus TTS downlink.
    PlayChime { freq_hz: f64, duration_ms: u64 },
}

/// Events emitted by a terminal's WebRTC session task back to the mainframe coordinator.
#[derive(Debug)]
pub enum PeerEvent {
    /// Live RFC 9266 DTLS `tls-exporter` 32-byte channel binding extracted from `RTCPeerConnection`.
    ChannelBindingChanged {
        terminal_id: TerminalId,
        binding: Option<[u8; 32]>,
    },
    /// Decoded control message received on `rtci-terminal/control`.
    ControlReceived {
        terminal_id: TerminalId,
        message: ControlMessage,
        channel_binding: Option<[u8; 32]>,
    },
    /// Decoded UI message received on `rtci-terminal/ui`.
    UiReceived {
        terminal_id: TerminalId,
        message: UiMessage,
    },
    /// Decoded low-latency input event received on `rtci-terminal/input`.
    InputReceived {
        terminal_id: TerminalId,
        message: InputMessage,
    },
    /// Inbound voice activity sample detected by `VoiceAgentPipeline` for multi-room arbitration.
    VoiceActivity {
        terminal_id: TerminalId,
        room_id: RoomId,
        level_dbov: i8,
        voice_activity: bool,
    },
    /// Terminal peer connection closed or failed.
    Disconnected { terminal_id: TerminalId },
}

/// Detects the Mac's primary LAN IPv4 address (for direct Wi-Fi P2P with phones) without sending
/// packets over the network.
pub fn detect_lan_ipv4() -> IpAddr {
    if let Ok(sock) = StdUdpSocket::bind("0.0.0.0:0")
        && sock.connect("192.0.2.1:80").is_ok()
        && let Ok(local) = sock.local_addr()
        && !local.ip().is_loopback()
    {
        return local.ip();
    }
    IpAddr::V4(Ipv4Addr::LOCALHOST)
}

fn opus_codec() -> RTCRtpCodec {
    RTCRtpCodec {
        mime_type: MIME_TYPE_OPUS.to_owned(),
        clock_rate: 48_000,
        channels: 2,
        sdp_fmtp_line: "minptime=10;useinbandfec=1".to_owned(),
        rtcp_feedback: vec![],
    }
}

fn vp8_codec() -> RTCRtpCodec {
    RTCRtpCodec {
        mime_type: MIME_TYPE_VP8.to_owned(),
        clock_rate: 90_000,
        channels: 0,
        sdp_fmtp_line: String::new(),
        rtcp_feedback: vec![
            RTCPFeedback {
                typ: "nack".to_owned(),
                parameter: String::new(),
            },
            RTCPFeedback {
                typ: "nack".to_owned(),
                parameter: "pli".to_owned(),
            },
            RTCPFeedback {
                typ: "ccm".to_owned(),
                parameter: "fir".to_owned(),
            },
            RTCPFeedback {
                typ: "goog-remb".to_owned(),
                parameter: String::new(),
            },
            RTCPFeedback {
                typ: "transport-cc".to_owned(),
                parameter: String::new(),
            },
        ],
    }
}

fn vp8_factory(w: u32, h: u32, fps: f64, bps: u32) -> Result<Box<dyn VideoEncoder>, EncodeError> {
    Ok(Box::new(Vp8Encoder::new(
        w,
        h,
        fps.round().max(1.0) as u32,
        bps.max(120_000),
    )?))
}

fn host_candidate(addr: SocketAddr) -> Result<RTCIceCandidateInit> {
    let candidate = CandidateHostConfig {
        base_config: CandidateConfig {
            network: "udp".to_owned(),
            address: addr.ip().to_string(),
            port: addr.port(),
            component: 1,
            ..Default::default()
        },
        ..Default::default()
    }
    .new_candidate_host()?;
    Ok(RTCIceCandidate::from(&candidate).to_json()?)
}

fn synthesize_chime_pcm16(sample_rate: u32, freq_hz: f64, duration_ms: u64) -> Vec<i16> {
    let count = ((sample_rate as u64 * duration_ms) / 1000) as usize;
    (0..count)
        .map(|i| {
            let t = i as f64 / f64::from(sample_rate);
            let env = (1.0 - (i as f64 / count.max(1) as f64)).powf(1.5);
            let sample = (std::f64::consts::TAU * freq_hz * t).sin() * 0.28 * env;
            (sample * 32_767.0).round() as i16
        })
        .collect()
}

/// Spawns a dedicated WebRTC session task for a connecting terminal, performs SDP answer
/// negotiation immediately, and returns `(answer_sdp, local_candidates, cmd_tx)`.
pub async fn spawn_terminal_peer(
    terminal_id: TerminalId,
    offer_sdp: String,
    lan_ip: IpAddr,
    event_tx: mpsc::UnboundedSender<PeerEvent>,
) -> Result<(
    String,
    Vec<RTCIceCandidateInit>,
    mpsc::UnboundedSender<PeerCommand>,
)> {
    let udp = Arc::new(UdpSocket::bind("0.0.0.0:0").await.context("bind UDP")?);
    let port = udp.local_addr()?.port();

    let mut media_engine = MediaEngine::default();
    media_engine.register_codec(
        RTCRtpCodecParameters {
            rtp_codec: opus_codec(),
            payload_type: OPUS_PT,
        },
        RtpCodecKind::Audio,
    )?;
    media_engine.register_codec(
        RTCRtpCodecParameters {
            rtp_codec: vp8_codec(),
            payload_type: VP8_PT,
        },
        RtpCodecKind::Video,
    )?;
    media_engine.register_codec(
        RTCRtpCodecParameters {
            rtp_codec: RTCRtpCodec {
                mime_type: MIME_TYPE_RTX.to_owned(),
                clock_rate: 90_000,
                channels: 0,
                sdp_fmtp_line: format!("apt={VP8_PT}"),
                rtcp_feedback: vec![],
            },
            payload_type: RTX_PT,
        },
        RtpCodecKind::Video,
    )?;

    let now = Instant::now();
    let options = DefaultInterceptorOptions::default();
    let (registry, handles) =
        register_default_interceptors_with_options(Registry::new(), &mut media_engine, &options)?;
    handles.congestion_control.set_min_bitrate(Some(120_000.0));
    handles
        .congestion_control
        .set_session_bitrate_limit(Some(800_000.0));

    let mut pc = RTCPeerConnectionBuilder::new()
        .with_configuration(RTCConfigurationBuilder::new().build())
        .with_setting_engine(SettingEngineBuilder::new().build())
        .with_media_engine(media_engine)
        .with_interceptor_registry(registry)
        .build(now)?;

    // Register mainframe's outbound Opus TTS audio track + VP8 HUD video track before answer.
    let audio_sender_id = pc.add_track(MediaStreamTrack::new(
        "mainframe".to_owned(),
        "mainframe-tts-opus".to_owned(),
        "mainframe-tts-opus".to_owned(),
        RtpCodecKind::Audio,
        vec![RTCRtpEncodingParameters {
            rtp_coding_parameters: RTCRtpCodingParameters {
                ssrc: Some(AUDIO_SSRC),
                ..Default::default()
            },
            codec: opus_codec(),
            ..Default::default()
        }],
    ))?;

    let video_sender_id = pc.add_track(MediaStreamTrack::new(
        "mainframe".to_owned(),
        "mainframe-hud-vp8".to_owned(),
        "mainframe-hud-vp8".to_owned(),
        RtpCodecKind::Video,
        vec![RTCRtpEncodingParameters {
            rtp_coding_parameters: RTCRtpCodingParameters {
                ssrc: Some(VIDEO_SSRC),
                rtx: Some(RTCRtpRtxParameters {
                    ssrc: VIDEO_RTX_SSRC,
                }),
                ..Default::default()
            },
            codec: vp8_codec(),
            ..Default::default()
        }],
    ))?;

    // Advertise both LAN IP and loopback host candidates so local tabs AND LAN phones connect.
    let mut local_candidates = Vec::new();
    let mut addrs = vec![SocketAddr::new(lan_ip, port)];
    let loopback = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port);
    if !addrs.contains(&loopback) {
        addrs.push(loopback);
    }
    for addr in addrs {
        if let Ok(cand) = host_candidate(addr) {
            pc.add_local_candidate(cand.clone())?;
            local_candidates.push(cand);
        }
    }

    let offer = RTCSessionDescription::offer(offer_sdp)?;
    pc.set_remote_description(now, offer)?;
    let answer = pc.create_answer(None)?;
    pc.set_local_description(now, answer.clone())?;

    let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
    let local_bind_addr = SocketAddr::new(lan_ip, port);

    tokio::spawn(async move {
        if let Err(err) = run_peer_loop(
            terminal_id.clone(),
            pc,
            udp,
            local_bind_addr,
            audio_sender_id,
            video_sender_id,
            cmd_rx,
            event_tx.clone(),
        )
        .await
        {
            warn!(terminal = %terminal_id, error = %err, "peer session ended with error");
        }
        let _ = event_tx.send(PeerEvent::Disconnected { terminal_id });
    });

    Ok((answer.sdp, local_candidates, cmd_tx))
}

#[allow(clippy::too_many_arguments)]
async fn run_peer_loop(
    terminal_id: TerminalId,
    mut pc: RTCPeerConnection,
    udp: Arc<UdpSocket>,
    local_addr: SocketAddr,
    audio_sender_id: rtci::rtp_transceiver::RTCRtpSenderId,
    video_sender_id: rtci::rtp_transceiver::RTCRtpSenderId,
    mut cmd_rx: mpsc::UnboundedReceiver<PeerCommand>,
    event_tx: mpsc::UnboundedSender<PeerEvent>,
) -> Result<()> {
    let mut buf = vec![0u8; 65536];
    let mut control_dc: Option<RTCDataChannelId> = None;
    let mut ui_dc: Option<RTCDataChannelId> = None;
    let mut input_dc: Option<RTCDataChannelId> = None;
    let mut control_seq: u64 = 1;
    let mut ui_seq: u64 = 1;

    let mut last_binding: Option<[u8; 32]> = None;
    let mut connected = false;
    let mut video_sender: Option<VideoSender> = None;
    let mut hud_gen = HudFrameGenerator::new();
    let mut hud_agent_state = AssistantState::Idle;
    let mut hud_door_locked = true;
    let started_at = Instant::now();
    let mut voice_pipeline = VoiceAgentPipeline::new(VoiceAgentConfig {
        ai_sample_rate: 24_000,
        barge_in_enabled: true,
        min_speech_frames: 2,
        ..Default::default()
    })?;

    let mut video_tick = tokio::time::interval(Duration::from_millis(1000 / u64::from(HUD_FPS)));
    video_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut audio_tick = tokio::time::interval(Duration::from_millis(20));
    audio_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    loop {
        // Flush outbound ICE/DTLS/SCTP/SRTP datagrams.
        while let Some(msg) = pc.poll_write() {
            if let Err(err) = udp.send_to(&msg.message, msg.transport.peer_addr).await {
                debug!(terminal = %terminal_id, error = %err, "udp send_to failed");
            }
        }

        // Drain peer connection events.
        while let Some(event) = pc.poll_event() {
            if let Some(vs) = &mut video_sender {
                let _ = vs.handle_event(Instant::now(), &event);
            }
            match event {
                RTCPeerConnectionEvent::OnConnectionStateChangeEvent(state) => {
                    info!(terminal = %terminal_id, ?state, "WebRTC connection state changed");
                    let cur_binding = pc.channel_binding();
                    if cur_binding != last_binding {
                        last_binding = cur_binding;
                        let _ = event_tx.send(PeerEvent::ChannelBindingChanged {
                            terminal_id: terminal_id.clone(),
                            binding: cur_binding,
                        });
                    }
                    if state == RTCPeerConnectionState::Connected && !connected {
                        connected = true;
                        match VideoSender::new(
                            &mut pc,
                            video_sender_id,
                            Box::new(vp8_factory),
                            RtpStart {
                                first_sequence_number: 1,
                                first_timestamp: 90_000,
                            },
                            SendConfig::default(),
                        ) {
                            Ok(vs) => {
                                video_sender = Some(vs);
                                info!(terminal = %terminal_id, "VP8 HUD VideoSender active");
                            }
                            Err(err) => {
                                warn!(terminal = %terminal_id, error = %err, "VP8 HUD VideoSender unavailable");
                            }
                        }
                    } else if matches!(
                        state,
                        RTCPeerConnectionState::Failed | RTCPeerConnectionState::Closed
                    ) {
                        return Ok(());
                    }
                }
                RTCPeerConnectionEvent::OnDataChannel(RTCDataChannelEvent::OnOpen(dc_id)) => {
                    if let Some(dc) = pc.data_channel(dc_id) {
                        let label = dc.label().to_owned();
                        info!(terminal = %terminal_id, %label, "DataChannel opened");
                        match label.as_str() {
                            CONTROL_CHANNEL_LABEL => control_dc = Some(dc_id),
                            UI_CHANNEL_LABEL => ui_dc = Some(dc_id),
                            INPUT_CHANNEL_LABEL => input_dc = Some(dc_id),
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }

        // Drain inbound DataChannel messages & RTP packets.
        while let Some(msg) = pc.poll_read() {
            match msg.message {
                RTCMessage::DataChannelMessage(dc_id, dc_msg) => {
                    let bytes = dc_msg.data.as_ref();
                    if Some(dc_id) == control_dc {
                        match decode_envelope::<ControlMessage>(bytes) {
                            Ok(env) => {
                                let _ = event_tx.send(PeerEvent::ControlReceived {
                                    terminal_id: terminal_id.clone(),
                                    message: env.payload,
                                    channel_binding: pc.channel_binding(),
                                });
                            }
                            Err(err) => {
                                warn!(terminal = %terminal_id, error = %err, "bad control envelope")
                            }
                        }
                    } else if Some(dc_id) == ui_dc {
                        match decode_envelope::<UiMessage>(bytes) {
                            Ok(env) => {
                                let _ = event_tx.send(PeerEvent::UiReceived {
                                    terminal_id: terminal_id.clone(),
                                    message: env.payload,
                                });
                            }
                            Err(err) => {
                                warn!(terminal = %terminal_id, error = %err, "bad ui envelope")
                            }
                        }
                    } else if Some(dc_id) == input_dc
                        && let Ok(env) = decode_envelope::<InputMessage>(bytes)
                    {
                        let _ = event_tx.send(PeerEvent::InputReceived {
                            terminal_id: terminal_id.clone(),
                            message: env.payload,
                        });
                    }
                }
                RTCMessage::RtpPacket(_, rtp_pkt) => {
                    let ts_ms = started_at.elapsed().as_millis() as u64;
                    if let Ok(events) = voice_pipeline.push_inbound_rtp(&rtp_pkt, ts_ms) {
                        for ev in events {
                            match ev {
                                AgentAudioEvent::SpeechStart { .. }
                                | AgentAudioEvent::AudioChunk { .. } => {
                                    let _ = event_tx.send(PeerEvent::VoiceActivity {
                                        terminal_id: terminal_id.clone(),
                                        room_id: RoomId::new("lan"),
                                        level_dbov: -20,
                                        voice_activity: true,
                                    });
                                }
                                AgentAudioEvent::SpeechEnd { .. } => {
                                    let _ = event_tx.send(PeerEvent::VoiceActivity {
                                        terminal_id: terminal_id.clone(),
                                        room_id: RoomId::new("lan"),
                                        level_dbov: -90,
                                        voice_activity: false,
                                    });
                                }
                                AgentAudioEvent::BargeIn { .. } => {}
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        // Compute next sans-I/O timeout.
        let timeout_instant = pc
            .poll_timeout()
            .unwrap_or_else(|| Instant::now() + Duration::from_millis(50));
        let sleep_dur = timeout_instant
            .saturating_duration_since(Instant::now())
            .min(Duration::from_millis(50));

        tokio::select! {
            recv = udp.recv_from(&mut buf) => {
                match recv {
                    Ok((n, peer_addr)) => {
                        let _ = pc.handle_read(TaggedBytesMut {
                            now: Instant::now(),
                            transport: TransportContext {
                                local_addr,
                                peer_addr,
                                ecn: None,
                                transport_protocol: TransportProtocol::UDP,
                            },
                            message: BytesMut::from(&buf[..n]),
                        });
                    }
                    Err(err) => {
                        warn!(terminal = %terminal_id, error = %err, "udp recv_from error");
                    }
                }
            }
            cmd = cmd_rx.recv() => {
                let Some(cmd) = cmd else {
                    return Ok(());
                };
                let now = Instant::now();
                match cmd {
                    PeerCommand::RemoteIceCandidate(cand) => {
                        if let Err(err) = pc.add_remote_candidate(cand) {
                            debug!(terminal = %terminal_id, error = %err, "ignored remote ICE candidate");
                        }
                    }
                    PeerCommand::SendControl(msg) => {
                        if let Some(dc_id) = control_dc
                            && let Ok(bytes) = encode_envelope(&Envelope::new(control_seq, msg))
                            && let Ok(text) = String::from_utf8(bytes)
                            && let Some(mut dc) = pc.data_channel(dc_id)
                        {
                            control_seq = control_seq.wrapping_add(1);
                            let _ = dc.send_text(now, text);
                        }
                    }
                    PeerCommand::SendUi(msg) => {
                        if let Some(dc_id) = ui_dc
                            && let Ok(bytes) = encode_envelope(&Envelope::new(ui_seq, msg))
                            && let Ok(text) = String::from_utf8(bytes)
                            && let Some(mut dc) = pc.data_channel(dc_id)
                        {
                            ui_seq = ui_seq.wrapping_add(1);
                            let _ = dc.send_text(now, text);
                        }
                    }
                    PeerCommand::UpdateHudState { agent_state, door_locked } => {
                        hud_agent_state = agent_state;
                        hud_door_locked = door_locked;
                    }
                    PeerCommand::PlayChime { freq_hz, duration_ms } => {
                        let pcm = synthesize_chime_pcm16(24_000, freq_hz, duration_ms);
                        let _ = voice_pipeline.push_tts_pcm(24_000, &pcm);
                    }
                }
            }
            _ = video_tick.tick(), if connected => {
                if let Some(vs) = &mut video_sender {
                    let now = Instant::now();
                    let _ = vs.poll(&mut pc, now);
                    let pic = hud_gen.next_frame(hud_agent_state, hud_door_locked);
                    let _ = vs.send_frame(&mut pc, now, now, &pic.view());
                }
            }
            _ = audio_tick.tick(), if connected => {
                let now = Instant::now();
                if let Ok(Some(pkt)) = voice_pipeline.poll_outbound_rtp()
                    && let Some(mut sender) = pc.rtp_sender(audio_sender_id)
                {
                    let _ = sender.write_rtp(now, pkt);
                }
            }
            _ = tokio::time::sleep(sleep_dur) => {
                let _ = pc.handle_timeout(Instant::now());
            }
        }
    }
}
