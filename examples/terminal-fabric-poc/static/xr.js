(() => {
  const stage = document.getElementById("xr-stage");
  const canvas = document.getElementById("xr-canvas");
  const statusEl = document.getElementById("xr-status");
  const enterXrBtn = document.getElementById("btn-enter-xr");
  const addMonitorBtn = document.getElementById("btn-add-monitor");
  const pullRoomBtn = document.getElementById("btn-pull-room");
  const skinSelect = document.getElementById("xr-skin");

  const panels = new Map();
  let controlDc = null;
  let uiDc = null;
  let remoteVideoStream = null;
  let xrSession = null;

  function setStatus(msg) {
    statusEl.textContent = ` — ${msg}`;
  }

  function computeArcLayout(index) {
    const offsets = [
      { x: 0, y: 0, rotY: 0 },
      { x: -380, y: -12, rotY: 16 },
      { x: 380, y: -12, rotY: -16 },
      { x: -720, y: 18, rotY: 28 },
      { x: 720, y: 18, rotY: -28 },
    ];
    return offsets[index % offsets.length];
  }

  function focusPanel(panelId) {
    for (const [id, entry] of panels.entries()) {
      entry.el.classList.toggle("focused", id === panelId);
    }
  }

  function makeDraggable(el, handle, panelId) {
    let dragging = false;
    let startX = 0;
    let startY = 0;
    let baseLeft = 0;
    let baseTop = 0;

    handle.addEventListener("pointerdown", (ev) => {
      dragging = true;
      focusPanel(panelId);
      startX = ev.clientX;
      startY = ev.clientY;
      baseLeft = parseFloat(el.style.left || "0");
      baseTop = parseFloat(el.style.top || "0");
      handle.setPointerCapture(ev.pointerId);
    });

    handle.addEventListener("pointermove", (ev) => {
      if (!dragging) return;
      el.style.left = `${baseLeft + (ev.clientX - startX)}px`;
      el.style.top = `${baseTop + (ev.clientY - startY)}px`;
    });

    handle.addEventListener("pointerup", () => {
      dragging = false;
    });
  }

  function renderSemanticNode(node, surfaceId) {
    const wrap = document.createElement("div");
    if (!node || typeof node !== "object") return wrap;

    if (node.kind === "group" && Array.isArray(node.children)) {
      for (const child of node.children) {
        wrap.appendChild(renderSemanticNode(child, surfaceId));
      }
      return wrap;
    }
    if (node.kind === "metric") {
      wrap.textContent = `${node.label}: ${node.value}${node.unit ? ` ${node.unit}` : ""}`;
      return wrap;
    }
    if (node.kind === "status_badge") {
      wrap.textContent = `[${(node.tone || "ok").toUpperCase()}] ${node.label}`;
      return wrap;
    }
    if (node.kind === "toggle" || node.kind === "lock_control") {
      const btn = document.createElement("button");
      btn.className = "xr-btn";
      const active = node.kind === "toggle" ? node.checked : node.locked;
      btn.textContent = `${node.label}: ${active ? "ON / LOCKED" : "OFF / UNLOCKED"}`;
      btn.addEventListener("click", () => {
        if (uiDc && uiDc.readyState === "open") {
          uiDc.send(
            JSON.stringify({
              version: 1,
              payload: {
                type: "action_invoke",
                surface_id: surfaceId,
                node_id: node.id,
                value: { kind: "bool", value: !active },
              },
            }),
          );
        }
      });
      wrap.appendChild(btn);
      return wrap;
    }
    if (node.kind === "video_slot") {
      const video = document.createElement("video");
      video.className = "spatial-video";
      video.autoplay = true;
      video.muted = true;
      video.playsInline = true;
      if (remoteVideoStream) {
        video.srcObject = remoteVideoStream;
      }
      wrap.appendChild(video);
      return wrap;
    }
    return wrap;
  }

  function mountOrUpdateSpatialPanel(panelId, title, contentBuilder) {
    let entry = panels.get(panelId);
    if (!entry) {
      const el = document.createElement("section");
      el.className = "spatial-panel";
      const arc = computeArcLayout(panels.size);
      const centerX = Math.max(24, stage.clientWidth / 2 - 170 + arc.x);
      const centerY = Math.max(24, stage.clientHeight / 2 - 140 + arc.y);
      el.style.left = `${centerX}px`;
      el.style.top = `${centerY}px`;
      el.style.transform = `rotateY(${arc.rotY}deg)`;

      const bar = document.createElement("div");
      bar.className = "spatial-panel-bar";
      const titleSpan = document.createElement("span");
      titleSpan.textContent = title;
      const closeBtn = document.createElement("button");
      closeBtn.className = "xr-btn";
      closeBtn.textContent = "×";
      closeBtn.addEventListener("click", () => {
        el.remove();
        panels.delete(panelId);
      });
      bar.appendChild(titleSpan);
      bar.appendChild(closeBtn);

      const body = document.createElement("div");
      body.className = "spatial-panel-body";

      el.appendChild(bar);
      el.appendChild(body);
      stage.appendChild(el);
      makeDraggable(el, bar, panelId);

      entry = { el, titleSpan, body };
      panels.set(panelId, entry);
      focusPanel(panelId);
    }

    entry.titleSpan.textContent = title;
    entry.body.replaceChildren();
    contentBuilder(entry.body);
  }

  function mountVirtualMonitorPanel() {
    mountOrUpdateSpatialPanel(
      "rtci-access-virtual-monitor",
      "rtci-access Virtual Monitor (macOS / Linux / Windows)",
      (body) => {
        const video = document.createElement("video");
        video.className = "spatial-video";
        video.autoplay = true;
        video.muted = true;
        video.playsInline = true;
        if (remoteVideoStream) {
          video.srcObject = remoteVideoStream;
        }
        const caption = document.createElement("div");
        caption.className = "xr-status";
        caption.textContent = remoteVideoStream
          ? "Live rtci WebRTC VideoSlot stream attached (hand/gaze pinch forwards input)"
          : "Waiting for rtci-access / video-hud WebRTC stream from mainframe…";
        body.appendChild(video);
        body.appendChild(caption);
      },
    );
  }

  async function enterWebXrSession() {
    if (!navigator.xr) {
      setStatus("WebXR Device API unavailable in this browser — using 3D spatial preview");
      return;
    }
    if (xrSession) {
      await xrSession.end();
      xrSession = null;
      return;
    }
    const mode = (await navigator.xr.isSessionSupported("immersive-ar"))
      ? "immersive-ar"
      : (await navigator.xr.isSessionSupported("immersive-vr"))
        ? "immersive-vr"
        : null;
    if (!mode) {
      setStatus("No immersive-ar/vr headset detected — 3D spatial preview active");
      return;
    }

    const gl = canvas.getContext("webgl2", { xrCompatible: true });
    if (!gl) {
      setStatus("WebGL2 unavailable");
      return;
    }
    xrSession = await navigator.xr.requestSession(mode, {
      optionalFeatures: ["local-floor", "hand-tracking"],
    });
    xrSession.addEventListener("end", () => {
      xrSession = null;
      setStatus("WebXR session ended (3D preview active)");
    });
    await xrSession.updateRenderState({
      baseLayer: new XRWebGLLayer(xrSession, gl),
    });
    const refSpace = await xrSession.requestReferenceSpace("local-floor");
    setStatus(`WebXR ${mode} active (hand-tracking & gaze pinch ready)`);

    const onFrame = (_t, frame) => {
      if (!xrSession) return;
      xrSession.requestAnimationFrame(onFrame);
      const pose = frame.getViewerPose(refSpace);
      if (!pose) return;
      const layer = xrSession.renderState.baseLayer;
      gl.bindFramebuffer(gl.FRAMEBUFFER, layer.framebuffer);
      gl.clearColor(0.02, 0.08, 0.11, mode === "immersive-ar" ? 0.0 : 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    };
    xrSession.requestAnimationFrame(onFrame);
  }

  async function connectMainframe() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${location.host}/ws/signal`);
    const pc = new RTCPeerConnection();

    pc.ontrack = (ev) => {
      if (ev.track.kind === "video") {
        remoteVideoStream = ev.streams[0] || new MediaStream([ev.track]);
        for (const v of document.querySelectorAll("video.spatial-video")) {
          v.srcObject = remoteVideoStream;
        }
      }
    };

    pc.onicecandidate = (ev) => {
      if (ev.candidate && ws.readyState === WebSocket.OPEN) {
        ws.send(
          JSON.stringify({
            type: "ice",
            candidate: ev.candidate.candidate,
            sdp_mid: ev.candidate.sdpMid,
            sdp_mline_index: ev.candidate.sdpMLineIndex,
          }),
        );
      }
    };

    controlDc = pc.createDataChannel("rtci-terminal/control", { ordered: true });
    uiDc = pc.createDataChannel("rtci-terminal/ui", { ordered: true });
    pc.createDataChannel("rtci-terminal/input", { ordered: false, maxRetransmits: 0 });
    pc.addTransceiver("video", { direction: "recvonly" });

    controlDc.onopen = () => {
      setStatus("Connected to Brainwires Mainframe (SpatialXr)");
      controlDc.send(
        JSON.stringify({
          version: 1,
          payload: {
            type: "hello",
            capabilities: {
              form_factor: "spatial_xr",
              room_id: "xr-headset",
              display_name: "Spatial XR Headset",
              has_audio_in: true,
              has_audio_out: true,
              has_video_in: false,
              has_video_hud: true,
              has_webauthn: true,
              inputs: ["hand_gaze", "voice_only"],
              supported_skins: ["futuristic", "industrial", "minimal"],
              active_skin: skinSelect.value,
            },
          },
        }),
      );
    };

    uiDc.onmessage = (ev) => {
      const envelope = JSON.parse(ev.data);
      const msg = envelope.payload || envelope;
      if (msg.type === "surface_mount" && msg.surface) {
        mountOrUpdateSpatialPanel(
          `surface:${msg.surface.id}`,
          `${msg.surface.title} (${msg.surface.domain})`,
          (body) => {
            body.appendChild(renderSemanticNode(msg.surface.root, msg.surface.id));
          },
        );
      } else if (msg.type === "surface_unmount" && msg.surface_id) {
        const entry = panels.get(`surface:${msg.surface_id}`);
        if (entry) {
          entry.el.remove();
          panels.delete(`surface:${msg.surface_id}`);
        }
      }
    };

    ws.onopen = async () => {
      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);
      ws.send(JSON.stringify({ type: "offer", sdp: offer.sdp }));
    };

    ws.onmessage = async (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "answer") {
        await pc.setRemoteDescription({ type: "answer", sdp: msg.sdp });
      } else if (msg.type === "ice" && msg.candidate) {
        await pc.addIceCandidate({
          candidate: msg.candidate,
          sdpMid: msg.sdp_mid,
          sdpMLineIndex: msg.sdp_mline_index,
        });
      }
    };
  }

  enterXrBtn.addEventListener("click", () => {
    void enterWebXrSession();
  });
  addMonitorBtn.addEventListener("click", mountVirtualMonitorPanel);
  pullRoomBtn.addEventListener("click", () => {
    if (controlDc && controlDc.readyState === "open") {
      controlDc.send(
        JSON.stringify({
          version: 1,
          payload: {
            type: "voice_transcript",
            role: "user",
            text: "Show network diagnostics",
            is_final: true,
          },
        }),
      );
    }
  });
  skinSelect.addEventListener("change", () => {
    document.documentElement.setAttribute("data-skin", skinSelect.value);
  });

  void connectMainframe();
})();
