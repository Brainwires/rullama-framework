// Brainwires Terminal Fabric — Thin Web/PWA Terminal Client
// Connects to Mac Mainframe via rtci WebRTC (control/ui/input DataChannels + Opus audio + VP8 HUD)

const PROTOCOL_VERSION = 1;
const CONTROL_LABEL = "rtci-terminal/control";
const UI_LABEL = "rtci-terminal/ui";
const INPUT_LABEL = "rtci-terminal/input";

const terminalId = "term-" + Math.random().toString(36).slice(2, 8);
const defaultName = /iPhone|Android|Mobile/i.test(navigator.userAgent)
  ? "Mobile Phone"
  : "Mac Browser (" + terminalId.slice(-4) + ")";

const state = {
  terminalId,
  displayName: localStorage.getItem("bw_terminal_name") || defaultName,
  formFactor: /iPhone|Android|Mobile/i.test(navigator.userAgent) ? "phone" : "desktop",
  skin: localStorage.getItem("bw_skin") || "futuristic",
  roomId: "living-room",
  channelBindingHex: null,
  trustTier: "ambient",
  peers: [],
  surfaces: new Map(),
  pendingStepUp: null,
  hudStream: null,
  pc: null,
  ws: null,
  controlDc: null,
  uiDc: null,
  inputDc: null,
  controlSeq: 1,
  uiSeq: 1,
  inputSeq: 1,
  micEnabled: false,
};

// DOM references
const connDot = document.getElementById("connDot");
const connStatus = document.getElementById("connStatus");
const bindingPill = document.getElementById("bindingPill");
const trustPill = document.getElementById("trustPill");
const floorPill = document.getElementById("floorPill");
const peersPill = document.getElementById("peersPill");
const surfaceContainer = document.getElementById("surfaceContainer");
const handoffBanner = document.getElementById("handoffBanner");
const toastBanner = document.getElementById("toastBanner");
const terminalNameInput = document.getElementById("terminalNameInput");
const formFactorSelect = document.getElementById("formFactorSelect");
const remoteAudio = document.getElementById("remoteAudio");

// Initialize header controls
terminalNameInput.value = state.displayName;
formFactorSelect.value = state.formFactor;
applySkin(state.skin, false);
document.documentElement.dataset.form = state.formFactor;

terminalNameInput.addEventListener("change", () => {
  state.displayName = terminalNameInput.value.trim() || defaultName;
  localStorage.setItem("bw_terminal_name", state.displayName);
  sendHello();
});

formFactorSelect.addEventListener("change", () => {
  state.formFactor = formFactorSelect.value;
  document.documentElement.dataset.form = state.formFactor;
  sendHello();
});

document.querySelectorAll("[data-skin-btn]").forEach((btn) => {
  btn.addEventListener("click", () => applySkin(btn.dataset.skinBtn, true));
});

function applySkin(skin, notifyHub) {
  state.skin = skin;
  localStorage.setItem("bw_skin", skin);
  document.documentElement.dataset.skin = skin;
  document.querySelectorAll("[data-skin-btn]").forEach((b) => {
    b.classList.toggle("active", b.dataset.skinBtn === skin);
  });
  if (notifyHub) {
    sendControl({ type: "skin_changed", skin_id: skin });
  }
}

function showToast(text, isError = false) {
  toastBanner.textContent = text;
  toastBanner.style.borderColor = isError ? "var(--critical)" : "var(--accent)";
  toastBanner.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => toastBanner.classList.add("hidden"), 4500);
}

// ============================================================================
// WebRTC Signaling & DataChannel Transport
// ============================================================================

async function connectMainframe() {
  const wsProto = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${wsProto}//${location.host}/ws/signal`);
  state.ws = ws;

  const pc = new RTCPeerConnection({ iceServers: [] });
  state.pc = pc;

  // Receive mainframe pure-Rust VP8 HUD video + Opus TTS audio.
  pc.addTransceiver("audio", { direction: "sendrecv" });
  pc.addTransceiver("video", { direction: "recvonly" });

  pc.ontrack = (ev) => {
    if (ev.track.kind === "video") {
      state.hudStream = new MediaStream([ev.track]);
      document.querySelectorAll("video[data-hud-slot]").forEach((v) => {
        if (v.srcObject !== state.hudStream) v.srcObject = state.hudStream;
      });
    } else if (ev.track.kind === "audio") {
      remoteAudio.srcObject = new MediaStream([ev.track]);
      remoteAudio.play().catch(() => {});
    }
  };

  pc.onicecandidate = (ev) => {
    if (ev.candidate && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "ice_candidate", candidate: ev.candidate.toJSON() }));
    }
  };

  pc.onconnectionstatechange = () => {
    const st = pc.connectionState;
    connStatus.textContent = `WebRTC ${st} · ${state.terminalId}`;
    connDot.className = "pulse-dot " + (st === "connected" ? "online" : st === "failed" ? "error" : "");
  };

  // Open the 3 rtci-terminal DataChannels.
  const controlDc = pc.createDataChannel(CONTROL_LABEL, { ordered: true });
  const uiDc = pc.createDataChannel(UI_LABEL, { ordered: true });
  const inputDc = pc.createDataChannel(INPUT_LABEL, { ordered: false, maxRetransmits: 0 });
  state.controlDc = controlDc;
  state.uiDc = uiDc;
  state.inputDc = inputDc;

  controlDc.onopen = () => sendHello();
  controlDc.onmessage = (ev) => handleEnvelope(ev.data, handleControlMessage);
  uiDc.onmessage = (ev) => handleEnvelope(ev.data, handleUiMessage);

  ws.onopen = async () => {
    const offer = await pc.createOffer();
    await pc.setLocalDescription(offer);
    ws.send(JSON.stringify({
      type: "offer",
      terminal_id: state.terminalId,
      sdp: offer.sdp,
    }));
  };

  ws.onmessage = async (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.type === "answer") {
      await pc.setRemoteDescription({ type: "answer", sdp: msg.sdp });
      for (const cand of msg.candidates || []) {
        await pc.addIceCandidate(cand).catch(() => {});
      }
    } else if (msg.type === "error") {
      showToast("Signaling error: " + msg.message, true);
    }
  };
}

function handleEnvelope(raw, handler) {
  try {
    const text = typeof raw === "string" ? raw : new TextDecoder().decode(raw);
    const env = JSON.parse(text);
    if (env.v !== PROTOCOL_VERSION) return;
    handler(env.payload);
  } catch (err) {
    console.error("envelope decode failed", err);
  }
}

function sendControl(payload) {
  if (state.controlDc && state.controlDc.readyState === "open") {
    state.controlDc.send(JSON.stringify({
      v: PROTOCOL_VERSION,
      seq: state.controlSeq++,
      payload,
    }));
  }
}

function sendUi(payload) {
  if (state.uiDc && state.uiDc.readyState === "open") {
    state.uiDc.send(JSON.stringify({
      v: PROTOCOL_VERSION,
      seq: state.uiSeq++,
      payload,
    }));
  }
}

function sendInput(payload) {
  if (state.inputDc && state.inputDc.readyState === "open") {
    state.inputDc.send(JSON.stringify({
      v: PROTOCOL_VERSION,
      seq: state.inputSeq++,
      payload,
    }));
  }
}

function sendHello() {
  sendControl({
    type: "hello",
    terminal_id: state.terminalId,
    capabilities: {
      form_factor: state.formFactor,
      room_id: state.roomId,
      display_name: state.displayName,
      has_audio_in: true,
      has_audio_out: true,
      has_video_in: false,
      has_video_hud: true,
      has_webauthn: Boolean(window.PublicKeyCredential),
      inputs: state.formFactor === "phone" ? ["touch"] : ["keyboard_mouse"],
      supported_skins: ["futuristic", "industrial", "minimal"],
      active_skin: state.skin,
    },
  });
}

// ============================================================================
// Control & Semantic UI Protocol Handlers
// ============================================================================

function handleControlMessage(msg) {
  switch (msg.type) {
    case "welcome":
      state.trustTier = msg.trust_tier;
      state.channelBindingHex = msg.channel_binding_hex || null;
      trustPill.textContent = `Trust: ${msg.trust_tier}`;
      trustPill.className = "pill ok";
      if (state.channelBindingHex) {
        bindingPill.textContent = `DTLS RFC 9266: ${state.channelBindingHex.slice(0, 14)}…`;
        bindingPill.className = "pill ok";
      }
      break;

    case "terminal_list":
      state.peers = msg.terminals || [];
      peersPill.textContent = `Peers: ${state.peers.length}`;
      renderAllSurfaces();
      break;

    case "handoff_notice": {
      const verb = msg.mode === "mirror" ? "Mirrored" : "Moved";
      handoffBanner.innerHTML = "";
      const span = document.createElement("span");
      span.textContent = `${verb} "${msg.surface_id}" → ${msg.to_display_name}`;
      const btn = document.createElement("button");
      btn.className = "btn-small";
      btn.textContent = "Pull Back Here";
      btn.onclick = () => {
        sendControl({
          type: "handoff_request",
          surface_id: msg.surface_id,
          to_terminal: state.terminalId,
          mode: "move",
        });
        handoffBanner.classList.add("hidden");
      };
      handoffBanner.append(span, btn);
      handoffBanner.classList.remove("hidden");
      break;
    }

    case "trust_state":
      state.trustTier = msg.tier;
      trustPill.textContent = `Trust: ${msg.tier} (${msg.reason})`;
      break;

    case "floor_lock":
      floorPill.textContent = msg.winner
        ? `Voice Floor: ${msg.winner === state.terminalId ? "YOU" : msg.winner}`
        : "Voice Floor: Idle";
      floorPill.className = msg.winner ? "pill active" : "pill";
      break;

    case "duck_media":
      remoteAudio.volume = msg.ducked ? 0.15 : 1.0;
      break;

    case "step_up_challenge":
      openStepUpModal(msg);
      break;

    case "step_up_result":
      closeStepUpModal();
      showToast(msg.message, !msg.approved);
      break;

    case "error":
      showToast(`${msg.code}: ${msg.message}`, true);
      break;
  }
}

function handleUiMessage(msg) {
  switch (msg.type) {
    case "surface_mount":
      state.surfaces.set(msg.surface.id, msg.surface);
      renderAllSurfaces();
      break;

    case "surface_patch": {
      const s = state.surfaces.get(msg.patch.surface_id);
      if (s && applyPatchInPlace(s, msg.patch)) {
        renderAllSurfaces();
      }
      break;
    }

    case "surface_unmount":
      state.surfaces.delete(msg.surface_id);
      renderAllSurfaces();
      break;
  }
}

function findNode(node, nodeId) {
  if (!node) return null;
  if (node.id === nodeId) return node;
  if (node.kind === "group" && Array.isArray(node.children)) {
    for (const child of node.children) {
      const found = findNode(child, nodeId);
      if (found) return found;
    }
  }
  return null;
}

function replaceNodeInTree(node, replacement) {
  if (node.id === replacement.id) return replacement;
  if (node.kind === "group" && Array.isArray(node.children)) {
    node.children = node.children.map((c) => replaceNodeInTree(c, replacement));
  }
  return node;
}

function applyPatchInPlace(surface, patch) {
  if (surface.revision !== patch.base_revision) {
    return false;
  }
  for (const op of patch.ops) {
    switch (op.op) {
      case "update_meta":
        surface.title = op.title;
        surface.domain = op.domain;
        surface.layout = op.layout;
        break;
      case "update_toggle": {
        const n = findNode(surface.root, op.node_id);
        if (n) n.checked = op.checked;
        break;
      }
      case "update_slider": {
        const n = findNode(surface.root, op.node_id);
        if (n) n.value = op.value;
        break;
      }
      case "update_lock": {
        const n = findNode(surface.root, op.node_id);
        if (n) n.locked = op.locked;
        break;
      }
      case "update_metric": {
        const n = findNode(surface.root, op.node_id);
        if (n) { n.value = op.value; n.trend = op.trend; }
        break;
      }
      case "update_badge": {
        const n = findNode(surface.root, op.node_id);
        if (n) { n.label = op.label; n.tone = op.tone; }
        break;
      }
      case "update_nav_active": {
        const n = findNode(surface.root, op.node_id);
        if (n) n.active_id = op.active_id;
        break;
      }
      case "update_spark_bar": {
        const n = findNode(surface.root, op.node_id);
        if (n) n.samples = op.samples;
        break;
      }
      case "update_transcript": {
        const n = findNode(surface.root, op.node_id);
        if (n) { n.entries = op.entries; n.agent_state = op.agent_state; }
        break;
      }
      case "replace_node":
        surface.root = replaceNodeInTree(surface.root, op.node);
        break;
      case "replace_root":
        surface.root = op.root;
        break;
    }
  }
  surface.revision = patch.revision;
  return true;
}

// ============================================================================
// Semantic UI Renderer (100% skin-independent)
// ============================================================================

function renderAllSurfaces() {
  // Preserve existing video element stream smoothly without flicker if already playing.
  surfaceContainer.innerHTML = "";
  if (state.surfaces.size === 0) {
    const empty = document.createElement("div");
    empty.className = "surface-card";
    empty.innerHTML = `<div class="surface-title">No Surface Mounted Here</div>
      <div class="surface-meta">Say "Show home" or pull back a handed-off surface.</div>`;
    surfaceContainer.appendChild(empty);
    return;
  }

  const otherPeers = state.peers.filter((p) => p.id !== state.terminalId);

  for (const surface of state.surfaces.values()) {
    const card = document.createElement("section");
    card.className = "surface-card";

    const header = document.createElement("div");
    header.className = "surface-header";

    const titleWrap = document.createElement("div");
    titleWrap.innerHTML = `<div class="surface-title">${escapeHtml(surface.title)}</div>
      <div class="surface-meta">${surface.id} · rev ${surface.revision} · ${surface.domain}</div>`;
    header.appendChild(titleWrap);

    // Live Handoff Controls (Move / Mirror to any online peer terminal)
    if (otherPeers.length > 0) {
      const handoffWrap = document.createElement("div");
      handoffWrap.className = "handoff-controls";
      const sel = document.createElement("select");
      for (const peer of otherPeers) {
        const opt = document.createElement("option");
        opt.value = peer.id;
        opt.textContent = `${peer.display_name} (${peer.form_factor})`;
        sel.appendChild(opt);
      }
      const moveBtn = document.createElement("button");
      moveBtn.className = "btn-small";
      moveBtn.textContent = "Move →";
      moveBtn.onclick = () => sendControl({
        type: "handoff_request",
        surface_id: surface.id,
        to_terminal: sel.value,
        mode: "move",
      });
      const mirrorBtn = document.createElement("button");
      mirrorBtn.className = "btn-small";
      mirrorBtn.textContent = "Mirror →";
      mirrorBtn.onclick = () => sendControl({
        type: "handoff_request",
        surface_id: surface.id,
        to_terminal: sel.value,
        mode: "mirror",
      });
      handoffWrap.append(sel, moveBtn, mirrorBtn);
      header.appendChild(handoffWrap);
    }

    card.appendChild(header);
    card.appendChild(renderNode(surface.id, surface.root));
    surfaceContainer.appendChild(card);
  }
}

function renderNode(surfaceId, node) {
  switch (node.kind) {
    case "group": {
      const el = document.createElement("div");
      el.className = "sem-group" + (node.direction === "horizontal" ? " horizontal" : "");
      if (node.title) {
        const t = document.createElement("div");
        t.className = "sem-group-title";
        t.textContent = node.title;
        el.appendChild(t);
      }
      for (const child of node.children) {
        el.appendChild(renderNode(surfaceId, child));
      }
      return el;
    }

    case "nav": {
      const el = document.createElement("div");
      el.className = "sem-nav";
      for (const item of node.items) {
        const b = document.createElement("button");
        b.textContent = item.label;
        if (item.id === node.active_id) b.classList.add("active");
        b.onclick = () => sendUi({
          type: "action_invoke",
          surface_id: surfaceId,
          node_id: node.id,
          value: { kind: "select", id: item.id },
        });
        el.appendChild(b);
      }
      return el;
    }

    case "status_badge": {
      const el = document.createElement("div");
      el.className = `sem-badge tone-${node.tone}`;
      el.textContent = node.label;
      return el;
    }

    case "metric": {
      const el = document.createElement("div");
      el.className = "sem-metric";
      const arrow = node.trend === "up" ? " ▲" : node.trend === "down" ? " ▼" : "";
      el.innerHTML = `<div class="sem-metric-label">${escapeHtml(node.label)}</div>
        <div class="sem-metric-value">${escapeHtml(node.value)}<span class="sem-metric-unit">${escapeHtml(node.unit || "")}${arrow}</span></div>`;
      return el;
    }

    case "spark_bar": {
      const el = document.createElement("div");
      el.className = "sem-spark";
      const maxVal = Math.max(1, ...node.samples);
      el.innerHTML = `<div class="sem-row-sub">${escapeHtml(node.label)} (${escapeHtml(node.unit || "")})</div>`;
      const bars = document.createElement("div");
      bars.className = "spark-bars";
      for (const v of node.samples) {
        const bar = document.createElement("div");
        bar.className = "spark-bar";
        bar.style.height = Math.max(6, Math.round((v / maxVal) * 100)) + "%";
        bar.title = `${v} ${node.unit || ""}`;
        bars.appendChild(bar);
      }
      el.appendChild(bars);
      return el;
    }

    case "toggle": {
      const el = document.createElement("div");
      el.className = "sem-row";
      el.innerHTML = `<div><div class="sem-row-label">${escapeHtml(node.label)}</div>
        <div class="sem-row-sub">trust: ${node.min_trust}</div></div>`;
      const btn = document.createElement("button");
      btn.className = "toggle-btn" + (node.checked ? " on" : "");
      btn.textContent = node.checked ? "ON" : "OFF";
      btn.onclick = () => sendUi({
        type: "action_invoke",
        surface_id: surfaceId,
        node_id: node.id,
        value: { kind: "bool", value: !node.checked },
      });
      el.appendChild(btn);
      return el;
    }

    case "slider": {
      const el = document.createElement("div");
      el.className = "sem-row sem-slider";
      const head = document.createElement("div");
      head.className = "sem-slider-head";
      const valSpan = document.createElement("span");
      valSpan.className = "sem-row-sub";
      valSpan.textContent = `${node.value}${node.unit}`;
      head.innerHTML = `<span class="sem-row-label">${escapeHtml(node.label)}</span>`;
      head.appendChild(valSpan);

      const range = document.createElement("input");
      range.type = "range";
      range.min = node.min;
      range.max = node.max;
      range.step = node.step;
      range.value = node.value;
      range.oninput = () => { valSpan.textContent = `${range.value}${node.unit}`; };
      range.onchange = () => sendUi({
        type: "action_invoke",
        surface_id: surfaceId,
        node_id: node.id,
        value: { kind: "number", value: Number(range.value) },
      });
      el.append(head, range);
      return el;
    }

    case "lock_control": {
      const el = document.createElement("div");
      el.className = "sem-row";
      el.innerHTML = `<div><div class="sem-row-label">${escapeHtml(node.label)}</div>
        <div class="sem-row-sub">${node.locked ? "LOCKED · Passkey required to unlock" : "UNLOCKED · High privilege"}</div></div>`;
      const btn = document.createElement("button");
      btn.className = node.locked ? "btn-danger" : "btn-outline";
      btn.textContent = node.locked ? "Unlock (Passkey)" : "Lock Door";
      btn.onclick = () => sendUi({
        type: "action_invoke",
        surface_id: surfaceId,
        node_id: node.id,
        value: { kind: "bool", value: !node.locked },
      });
      el.appendChild(btn);
      return el;
    }

    case "button": {
      const btn = document.createElement("button");
      btn.className = node.intent === "danger" ? "btn-danger" : node.intent === "primary" ? "btn-primary" : "btn-outline";
      btn.textContent = node.label;
      btn.onclick = () => sendUi({
        type: "action_invoke",
        surface_id: surfaceId,
        node_id: node.id,
        value: { kind: "trigger" },
      });
      return btn;
    }

    case "video_slot": {
      const el = document.createElement("div");
      el.className = "sem-video";
      const video = document.createElement("video");
      video.autoplay = true;
      video.playsInline = true;
      video.muted = true;
      video.dataset.hudSlot = node.track_id;
      if (state.hudStream) video.srcObject = state.hudStream;
      if (node.interactive_input) {
        video.addEventListener("pointerdown", (ev) => {
          const rect = video.getBoundingClientRect();
          sendInput({
            type: "pointer",
            surface_id: surfaceId,
            node_id: node.id,
            x: (ev.clientX - rect.left) / rect.width,
            y: (ev.clientY - rect.top) / rect.height,
            pressed: true,
          });
        });
      }
      const cap = document.createElement("div");
      cap.className = "sem-video-caption";
      cap.textContent = node.label || node.track_id;
      el.append(video, cap);
      return el;
    }

    case "transcript": {
      const el = document.createElement("div");
      el.className = "sem-transcript";
      const st = document.createElement("div");
      st.className = "sem-row-sub";
      st.textContent = `Assistant: ${node.agent_state}`;
      el.appendChild(st);
      for (const entry of node.entries) {
        const line = document.createElement("div");
        line.className = `transcript-line ${entry.role}`;
        line.innerHTML = `<span class="transcript-role">${escapeHtml(entry.role)}</span>${escapeHtml(entry.text)}`;
        el.appendChild(line);
      }
      return el;
    }

    default:
      return document.createElement("div");
  }
}

// ============================================================================
// WebAuthn Passkey Enrollment & DTLS RFC 9266 Channel-Bound Step-Up Signing
// ============================================================================

function toBase64Url(bytes) {
  let bin = "";
  for (const b of bytes) bin += String.fromCharCode(b);
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function fromBase64Url(b64) {
  const pad = b64.length % 4 === 0 ? "" : "=".repeat(4 - (b64.length % 4));
  const bin = atob(b64.replace(/-/g, "+").replace(/_/g, "/") + pad);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

function hexToBytes(hex) {
  const out = new Uint8Array(hex.length / 2);
  for (let i = 0; i < out.length; i++) {
    out[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}

document.getElementById("enrollPasskeyBtn").addEventListener("click", async () => {
  if (!window.PublicKeyCredential || !navigator.credentials) {
    showToast("WebAuthn requires HTTPS or localhost.", true);
    return;
  }
  try {
    const challenge = crypto.getRandomValues(new Uint8Array(32));
    const userId = crypto.getRandomValues(new Uint8Array(16));
    const cred = await navigator.credentials.create({
      publicKey: {
        rp: { name: "Brainwires Terminal Fabric", id: location.hostname },
        user: { id: userId, name: state.displayName, displayName: state.displayName },
        pubKeyCredParams: [{ type: "public-key", alg: -7 }], // ES256 (P-256)
        authenticatorSelection: {
          residentKey: "preferred",
          userVerification: "required",
        },
        timeout: 60000,
        challenge,
      },
    });
    const spkiBuf = cred.response.getPublicKey();
    if (!spkiBuf) {
      throw new Error("Browser did not expose SPKI public key");
    }
    const credId = toBase64Url(new Uint8Array(cred.rawId));
    const spkiB64 = toBase64Url(new Uint8Array(spkiBuf));
    const resp = await fetch("/api/webauthn/register", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ credential_id: credId, public_key_spki_b64url: spkiB64 }),
    }).then((r) => r.json());

    if (resp.ok) {
      localStorage.setItem("bw_passkey_id", credId);
      showToast(resp.message);
    } else {
      showToast(resp.message, true);
    }
  } catch (err) {
    showToast("Passkey registration cancelled/failed: " + err.message, true);
  }
});

const stepUpModal = document.getElementById("stepUpModal");
function openStepUpModal(payload) {
  state.pendingStepUp = payload;
  document.getElementById("stepUpSummary").textContent =
    `Confirm high-privilege action: ${payload.action_summary}`;
  document.getElementById("stepUpBinding").textContent =
    state.channelBindingHex || "(missing DTLS binding)";
  document.getElementById("stepUpChallengeId").textContent = payload.challenge_id;
  stepUpModal.classList.remove("hidden");
}

function closeStepUpModal() {
  state.pendingStepUp = null;
  stepUpModal.classList.add("hidden");
}

document.getElementById("stepUpCancelBtn").addEventListener("click", closeStepUpModal);

document.getElementById("stepUpVerifyBtn").addEventListener("click", async () => {
  const ch = state.pendingStepUp;
  if (!ch || !state.channelBindingHex) {
    showToast("Missing DTLS RFC 9266 channel binding.", true);
    return;
  }
  const savedCredId = localStorage.getItem("bw_passkey_id");
  if (!savedCredId) {
    showToast('Click "Register Passkey" first to enroll Touch ID / Face ID.', true);
    return;
  }
  try {
    // Build canonical 96-byte StepUpTranscript: nonce(32) || dtls_channel_binding(32) || action_digest(32)
    const transcript = new Uint8Array(96);
    transcript.set(new Uint8Array(ch.nonce), 0);
    transcript.set(hexToBytes(state.channelBindingHex), 32);
    transcript.set(new Uint8Array(ch.action_digest), 64);
    const challengeHash = await crypto.subtle.digest("SHA-256", transcript);

    const assertion = await navigator.credentials.get({
      publicKey: {
        challenge: new Uint8Array(challengeHash),
        rpId: location.hostname,
        allowCredentials: [{ type: "public-key", id: fromBase64Url(savedCredId) }],
        userVerification: "required",
        timeout: ch.expires_in_ms || 60000,
      },
    });

    const authData = new Uint8Array(assertion.response.authenticatorData);
    const clientData = new Uint8Array(assertion.response.clientDataJSON);
    const sig = new Uint8Array(assertion.response.signature);
    const userVerified = authData.length > 32 && (authData[32] & 0x04) !== 0;

    sendControl({
      type: "step_up_assertion",
      challenge_id: ch.challenge_id,
      credential_id: toBase64Url(new Uint8Array(assertion.rawId)),
      authenticator_data: Array.from(authData),
      client_data_json: Array.from(clientData),
      signature: Array.from(sig),
      user_verified: userVerified,
    });
  } catch (err) {
    showToast("Passkey step-up failed: " + err.message, true);
  }
});

// ============================================================================
// Voice / Text Commands & Live Opus Microphone Uplink
// ============================================================================

const commandInput = document.getElementById("commandInput");
document.getElementById("commandForm").addEventListener("submit", (ev) => {
  ev.preventDefault();
  const text = commandInput.value.trim();
  if (!text) return;
  commandInput.value = "";
  sendControl({ type: "voice_transcript", role: "user", text, is_final: true });
});

document.querySelectorAll("[data-cmd]").forEach((btn) => {
  btn.addEventListener("click", () => {
    sendControl({
      type: "voice_transcript",
      role: "user",
      text: btn.dataset.cmd,
      is_final: true,
    });
  });
});

document.getElementById("micBtn").addEventListener("click", async (ev) => {
  if (state.micEnabled || !state.pc) return;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const track = stream.getAudioTracks()[0];
    const sender = state.pc.getSenders().find((s) => s.track === null || s.track.kind === "audio");
    if (sender) {
      await sender.replaceTrack(track);
    }
    state.micEnabled = true;
    ev.target.textContent = "Opus Mic Live";
    showToast("Live Opus mic uplink active (multi-room floor arbitration enabled).");
  } catch (err) {
    showToast("Mic access failed (HTTPS/localhost required): " + err.message, true);
  }
});

document.getElementById("speechBtn").addEventListener("click", () => {
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRec) {
    showToast("Web Speech API unavailable in this browser—type a command below.", true);
    return;
  }
  const rec = new SpeechRec();
  rec.lang = "en-US";
  rec.interimResults = false;
  rec.onresult = (ev) => {
    const text = ev.results[0][0].transcript;
    sendControl({ type: "voice_transcript", role: "user", text, is_final: true });
  };
  rec.onerror = (ev) => showToast("Speech recognition error: " + ev.error, true);
  rec.start();
  showToast("Listening for voice command…");
});

function escapeHtml(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// Kick off WebRTC connection on page load.
connectMainframe();
