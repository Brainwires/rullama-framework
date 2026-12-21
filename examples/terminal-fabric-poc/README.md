# Brainwires Terminal Fabric — Phase 0 Vertical-Slice PoC

A runnable Mac Mainframe ↔ Phone & Browser thin-terminal vertical slice connecting
[`rtci`](https://github.com/Brainwires/rtci) (`RTCPeerConnection::channel_binding()`,
`rtci-terminal`, `rtci-audio::gateway::VoiceAgentPipeline`, pure-Rust VP8 `rtci-video`) with
`rullama-homeauto` device capability models and hardware-backed WebAuthn / Passkey step-up
authentication.

## What This Demonstrates

1. **Declarative Skinnable Semantic UI over WebRTC DataChannels (`rtci-terminal/ui`)**
   - Mainframe owns authoritative surfaces (`home-overview`, `climate-control`, `network-diag`)
     and fans out minimal `UiPatch` diffs on every device or telemetry update.
   - Switch instantly between **`Futuristic`**, **`Industrial`**, and **`Minimal`** skins—plus
     form-factor previews (`Phone`, `WallPanel`, `Tv`, `Desktop`, `SpatialXr`, `HudGlasses`)—with
     zero backend changes.
2. **Live Cross-Terminal Screen Handoff (`Move` & `Mirror`)**
   - Open two browser tabs (or your Mac + Phone on LAN Wi-Fi).
   - Tap **Move** / **Mirror** on any surface—or say/type *"Move climate to Living Room TV"*—and
     watch the surface migrate live with a **Pull Back** pill on the source terminal.
3. **Real WebRTC Opus Voice + Pure-Rust VP8 HUD Video (`VideoSlot`)**
   - Live Opus uplink feeds `MultiRoomMicArbiter` for cross-room floor arbitration & `DuckMedia`,
     with `VoiceAgentPipeline` barge-in support.
   - Mainframe renders a live 320×180 animated AI "Face" / Telemetry HUD in pure Rust and streams
     it over WebRTC VP8 directly into every terminal's `VideoSlot`.
4. **DTLS RFC 9266 Channel-Bound Passkey Step-Up (Front Door Lock)**
   - Unlocking the **Front Door** requires `TrustTier::HardwareStepUp`.
   - The mainframe exports the 32-byte RFC 9266 `tls-exporter` channel binding directly from the
     live `RTCPeerConnection` and challenges the terminal over the canonical 96-byte transcript
     `nonce || dtls_channel_binding || action_digest`.
   - The terminal signs `SHA-256(transcript)` using Touch ID / Face ID / Passkey
     (`navigator.credentials.get`) and the mainframe cryptographically verifies the ECDSA P-256
     signature + `UP`/`UV` flags before unlocking.

## Quickstart

```bash
cd examples/terminal-fabric-poc
cargo run --release -- --port 8443
```

Open two tabs at `http://localhost:8443` (WebAuthn & mic work on `localhost` over HTTP).

### Connecting Your Phone on Home Wi-Fi (HTTPS for Touch ID / Face ID + Mic)

Mobile Safari and Chrome require HTTPS for `navigator.credentials` (Passkeys) and `getUserMedia`
on non-localhost LAN IPs. Start with `--https` to auto-generate a LAN self-signed TLS cert
(including your local Wi-Fi IP SAN):

```bash
cargo run --release -- --https --port 8443
```

Then open `https://<your-mac-lan-ip>:8443` on your phone, accept the local dev cert, register a
Passkey, and test **Unlock Front Door** and **Move to Mac**!

## Voice / Text Commands

- `set living room to 74` / `set thermostat to 68`
- `turn off kitchen lights` / `turn on kitchen lights` / `dim kitchen to 40`
- `turn off living room lamp` / `turn on living room lamp`
- `move climate to <terminal name>` / `mirror home to <terminal name>`
- `show climate` / `show network` / `show home`
- `lock front door` / `unlock front door` (triggers DTLS channel-bound Passkey step-up)
