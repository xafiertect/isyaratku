"""Komponen kamera real-time 100% client-side (MediaPipe Tasks Vision WASM) untuk Streamlit.

Berjalan langsung di browser pengguna tanpa perlu server STUN/TURN, sehingga mulus (25-30 FPS)
di Streamlit Community Cloud, jaringan HP, maupun di balik VPN/firewall.
"""

from __future__ import annotations

import json


def build_browser_live_html(
    *,
    debounce_seconds: float = 1.2,
    min_confidence: float = 0.70,
    flip_horizontal: bool = True,
    show_landmarks: bool = True,
    show_hud: bool = True,
) -> str:
    """Bangun HTML/JS mandiri berisi live webcam + MediaPipe HandLandmarker + Sentence Builder + TTS."""
    cfg = json.dumps(
        {
            "debounceMs": int(max(0.3, float(debounce_seconds)) * 1000),
            "cooldownMs": 1500,
            "minConfidence": float(min_confidence),
            "flipHorizontal": bool(flip_horizontal),
            "showLandmarks": bool(show_landmarks),
            "showHud": bool(show_hud),
        }
    )

    return f"""<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <style>
    * {{ box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
    body {{
      margin: 0;
      padding: 4px 2px;
      background: transparent;
      color: #f8fafc;
    }}
    .grid {{
      display: grid;
      grid-template-columns: 1.35fr 1fr;
      gap: 20px;
      align-items: start;
    }}
    @media (max-width: 860px) {{
      .grid {{ grid-template-columns: 1fr; }}
    }}
    .cam-card, .panel-card {{
      background: #111827;
      border: 1px solid #1f2937;
      border-radius: 14px;
      padding: 14px;
    }}
    .stage {{
      position: relative;
      width: 100%;
      aspect-ratio: 4 / 3;
      background: #020617;
      border-radius: 10px;
      overflow: hidden;
      border: 1px solid #334155;
    }}
    video {{
      display: none;
    }}
    canvas {{
      width: 100%;
      height: 100%;
      object-fit: cover;
      display: block;
    }}
    .placeholder {{
      position: absolute;
      inset: 0;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      text-align: center;
      padding: 20px;
      color: #94a3b8;
      gap: 8px;
    }}
    .controls {{
      display: flex;
      gap: 10px;
      align-items: center;
      margin-top: 12px;
      flex-wrap: wrap;
    }}
    button {{
      border: 1px solid #334155;
      background: #1e293b;
      color: #f8fafc;
      padding: 9px 14px;
      border-radius: 8px;
      font-size: 0.9rem;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.15s, border-color 0.15s;
    }}
    button:hover {{ background: #334155; }}
    button.primary {{
      background: #10b981;
      border-color: #10b981;
      color: #052e16;
    }}
    button.primary:hover {{ background: #34d399; border-color: #34d399; }}
    button.danger {{
      background: #ef4444;
      border-color: #ef4444;
      color: #ffffff;
    }}
    button.danger:hover {{ background: #f87171; }}
    button:disabled {{ opacity: 0.5; cursor: not-allowed; }}
    .status-badge {{
      margin-left: auto;
      font-size: 0.8rem;
      padding: 4px 10px;
      border-radius: 999px;
      background: rgba(16, 185, 129, 0.15);
      color: #34d399;
      border: 1px solid rgba(16, 185, 129, 0.3);
    }}
    .status-badge.warn {{
      background: rgba(245, 158, 11, 0.15);
      color: #fbbf24;
      border-color: rgba(245, 158, 11, 0.3);
    }}
    .metrics {{
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 10px;
      margin-bottom: 12px;
    }}
    .metric-box {{
      background: #0f172a;
      border: 1px solid #1e293b;
      border-radius: 10px;
      padding: 10px 12px;
    }}
    .metric-label {{
      font-size: 0.75rem;
      color: #94a3b8;
      margin-bottom: 4px;
    }}
    .metric-val {{
      font-size: 1.25rem;
      font-weight: 700;
      color: #f8fafc;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }}
    .progress-wrap {{
      margin-bottom: 12px;
    }}
    .progress-text {{
      font-size: 0.78rem;
      color: #94a3b8;
      margin-bottom: 5px;
    }}
    .progress-track {{
      width: 100%;
      height: 8px;
      border-radius: 999px;
      background: #1e293b;
      overflow: hidden;
    }}
    .progress-fill {{
      height: 100%;
      width: 0%;
      background: #10b981;
      transition: width 0.08s linear;
    }}
    .sentence-box {{
      background: #0f172a;
      border: 1px solid #334155;
      border-radius: 12px;
      padding: 16px 18px;
      min-height: 108px;
      font-size: 1.45rem;
      font-weight: 600;
      letter-spacing: 0.02em;
      color: #f8fafc;
      word-break: break-word;
    }}
    .sentence-box.empty {{
      color: #64748b;
      font-weight: 500;
      font-size: 1.05rem;
    }}
    .btn-row {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 8px;
      margin-top: 12px;
    }}
    .tips {{
      margin-top: 12px;
      font-size: 0.82rem;
      color: #94a3b8;
      line-height: 1.5;
      background: #0f172a;
      border-radius: 10px;
      padding: 10px 12px;
      border: 1px solid #1e293b;
    }}
    .error-msg {{
      margin-top: 10px;
      padding: 10px 12px;
      border-radius: 8px;
      background: rgba(239, 68, 68, 0.15);
      border: 1px solid rgba(239, 68, 68, 0.35);
      color: #fca5a5;
      font-size: 0.85rem;
      display: none;
    }}
  </style>
</head>
<body>
  <div class="grid">
    <div class="cam-card">
      <div class="stage">
        <video id="webcam" autoplay playsinline muted></video>
        <canvas id="overlay"></canvas>
        <div id="placeholder" class="placeholder">
          <div style="font-size: 2.2rem;">🎥</div>
          <div style="font-weight: 600; color: #e2e8f0;">Kamera Real-Time Client-Side (Tanpa STUN/TURN)</div>
          <div style="font-size: 0.85rem;">Klik <strong>Mulai Kamera</strong> untuk memulai deteksi gestur langsung di browser Anda (25–30 FPS).</div>
        </div>
      </div>

      <div class="controls">
        <button id="btnStart" class="primary">▶ Mulai Kamera</button>
        <button id="btnStop" class="danger" disabled>⏹ Stop</button>
        <span id="statusBadge" class="status-badge warn">Siap</span>
      </div>
      <div id="errorMsg" class="error-msg"></div>
    </div>

    <div class="panel-card">
      <div class="metrics">
        <div class="metric-box">
          <div class="metric-label">Terdeteksi</div>
          <div id="mLabel" class="metric-val">—</div>
        </div>
        <div class="metric-box">
          <div class="metric-label">Confidence</div>
          <div id="mConf" class="metric-val">0%</div>
        </div>
        <div class="metric-box">
          <div class="metric-label">FPS / Latensi</div>
          <div id="mFps" class="metric-val">0.0 / 0ms</div>
        </div>
      </div>

      <div class="progress-wrap">
        <div id="progressText" class="progress-text">Tahan gestur untuk menambahkan ke kalimat...</div>
        <div class="progress-track">
          <div id="progressFill" class="progress-fill"></div>
        </div>
      </div>

      <div id="sentenceBox" class="sentence-box empty">Belum ada terjemahan...</div>

      <div class="btn-row">
        <button id="btnSpace">␣ Spasi</button>
        <button id="btnBack">⌫ Hapus</button>
        <button id="btnReset">🗑️ Reset</button>
        <button id="btnSpeak" class="primary">🔊 Suara</button>
      </div>

      <div class="tips">
        <strong>13 Gestur Starter Siap Pakai:</strong>
        HALO (🖐️), TERIMA KASIH (🙌 2 tangan), BAIK (👍), SAYA (☝️), CINTA (🤟), OKE (👌), C, I, L, O, V, W, Y.
        <br />
        <em>Tips:</em> Pastikan pencahayaan cukup ke arah tangan. Untuk huruf <strong>C</strong>, miringkan telapak ~30–45° ke kamera.
      </div>
    </div>
  </div>

  <script type="module">
    import {{ FilesetResolver, HandLandmarker }} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

    const CFG = {cfg};
    const CONNECTIONS = [
      [0,1],[1,2],[2,3],[3,4],
      [0,5],[5,6],[6,7],[7,8],
      [5,9],[9,10],[10,11],[11,12],
      [9,13],[13,14],[14,15],[15,16],
      [13,17],[17,18],[18,19],[19,20],
      [0,17]
    ];

    const video = document.getElementById("webcam");
    const canvas = document.getElementById("overlay");
    const ctx = canvas.getContext("2d");
    const placeholder = document.getElementById("placeholder");
    const btnStart = document.getElementById("btnStart");
    const btnStop = document.getElementById("btnStop");
    const statusBadge = document.getElementById("statusBadge");
    const errorMsg = document.getElementById("errorMsg");

    const mLabel = document.getElementById("mLabel");
    const mConf = document.getElementById("mConf");
    const mFps = document.getElementById("mFps");
    const progressFill = document.getElementById("progressFill");
    const sentenceBox = document.getElementById("sentenceBox");

    let handLandmarker = null;
    let stream = null;
    let running = false;
    let rafId = null;
    let lastVideoTime = -1;
    let lastFrameTs = 0;
    let fpsEma = 0;

    // Sentence Builder & Stabilizer state
    let tokens = [];
    let candidateLabel = "";
    let candidateSince = 0;
    let lastCommitted = "";
    let lastCommittedAt = 0;
    let awaitingRelease = false;

    function setStatus(text, isWarn = false) {{
      statusBadge.textContent = text;
      statusBadge.className = isWarn ? "status-badge warn" : "status-badge";
    }}

    function showError(msg) {{
      errorMsg.textContent = msg;
      errorMsg.style.display = msg ? "block" : "none";
    }}

    function renderSentence() {{
      const s = tokens.join("");
      if (!s) {{
        sentenceBox.textContent = "Belum ada terjemahan...";
        sentenceBox.className = "sentence-box empty";
      }} else {{
        sentenceBox.textContent = s;
        sentenceBox.className = "sentence-box";
      }}
    }}

    function appendToken(tok) {{
      const clean = tok.trim();
      if (!clean) return;
      const last = tokens.length ? tokens[tokens.length - 1] : null;
      if (clean.length === 1 && last && last !== " " && last.length === 1) {{
        tokens.push(clean);
      }} else if (last && last !== " ") {{
        if (clean.length > 1 || last.length > 1) tokens.push(" ");
        tokens.push(clean);
      }} else {{
        tokens.push(clean);
      }}
      renderSentence();
    }}

    function dist2d(a, b) {{
      const dx = a.x - b.x;
      const dy = a.y - b.y;
      return Math.hypot(dx, dy);
    }}

    function fingerStates(pts) {{
      const wrist = pts[0];
      const palm = Math.max(dist2d(wrist, pts[9]), 1e-4);
      const thumbOpen =
        dist2d(pts[4], pts[17]) > dist2d(pts[3], pts[17]) * 1.12 &&
        dist2d(pts[4], pts[5]) > palm * 0.42;

      const check = (tip, pip, mcp) => {{
        const td = dist2d(wrist, pts[tip]);
        return td > dist2d(wrist, pts[pip]) * 1.08 && td > dist2d(wrist, pts[mcp]) * 1.20;
      }};
      return {{
        thumb: thumbOpen,
        index: check(8, 6, 5),
        middle: check(12, 10, 9),
        ring: check(16, 14, 13),
        pinky: check(20, 18, 17),
      }};
    }}

    function fingerStraightness(pts) {{
      const chains = [
        [5, 6, 7, 8],
        [9, 10, 11, 12],
        [13, 14, 15, 16],
        [17, 18, 19, 20],
      ];
      return chains.map(([m, p, d, ti]) => {{
        const seg = dist2d(pts[m], pts[p]) + dist2d(pts[p], pts[d]) + dist2d(pts[d], pts[ti]);
        return dist2d(pts[m], pts[ti]) / Math.max(seg, 1e-4);
      }});
    }}

    function classifyHands(hands) {{
      if (!hands || !hands.length) return [null, 0];

      if (hands.length >= 2) {{
        const s1 = fingerStates(hands[0]);
        const s2 = fingerStates(hands[1]);
        const c1 = Object.values(s1).filter(Boolean).length;
        const c2 = Object.values(s2).filter(Boolean).length;
        if (c1 >= 4 && c2 >= 4) return ["TERIMA KASIH", 0.92];
      }}

      const pts = hands[0];
      const palm = Math.max(dist2d(pts[0], pts[9]), 1e-4);
      const st = fingerStates(pts);
      const {{ thumb, index, middle, ring, pinky }} = st;
      const pinchDist = dist2d(pts[4], pts[8]) / palm;
      const thumbUp = (pts[4].y < pts[3].y && pts[3].y < pts[2].y) && (pts[4].y < pts[5].y);

      const straight = fingerStraightness(pts);
      const meanStraight = straight.reduce((a, b) => a + b, 0) / straight.length;
      const maxStraight = Math.max(...straight);

      if (pinchDist < 0.36 && middle && ring && pinky) return ["OKE", 0.91];
      if (pinchDist < 0.38 && !middle && !ring && !pinky) return ["O", 0.88];

      if (
        pinchDist >= 0.38 &&
        pinchDist <= 1.12 &&
        ((meanStraight < 0.92 && maxStraight < 0.95) || (!index && !middle && !ring && !pinky))
      ) {{
        if (!(thumb && thumbUp && !index && !middle && !ring && !pinky)) {{
          return ["C", 0.87];
        }}
      }}

      if (thumb && index && middle && ring && pinky) return ["HALO", 0.93];
      if (thumb && index && !middle && !ring && pinky) return ["CINTA", 0.92];
      if (thumb && !index && !middle && !ring && pinky) return ["Y", 0.91];
      if (thumb && index && !middle && !ring && !pinky) return ["L", 0.90];
      if (!thumb && index && middle && !ring && !pinky) {{
        const spread = dist2d(pts[8], pts[12]) / palm;
        return ["V", spread > 0.25 ? 0.92 : 0.82];
      }}
      if (!thumb && index && middle && ring && !pinky) return ["W", 0.90];
      if (!thumb && !index && !middle && !ring && pinky) return ["I", 0.90];
      if (!thumb && index && !middle && !ring && !pinky) return ["SAYA", 0.89];
      if (thumb && thumbUp && !index && !middle && !ring && !pinky) return ["BAIK", 0.91];

      return [null, 0];
    }}

    function updateStabilizer(label, conf, nowMs) {{
      if (!label || conf < CFG.minConfidence) {{
        candidateLabel = "";
        candidateSince = 0;
        awaitingRelease = false;
        return 0;
      }}
      if (label !== candidateLabel) {{
        candidateLabel = label;
        candidateSince = nowMs;
        awaitingRelease = false;
        return 0;
      }}
      if (awaitingRelease && label === lastCommitted) {{
        if (nowMs - lastCommittedAt < CFG.cooldownMs) {{
          return 1;
        }}
        awaitingRelease = false;
        candidateSince = nowMs;
      }}
      const elapsed = nowMs - candidateSince;
      const progress = Math.min(1, elapsed / CFG.debounceMs);
      if (elapsed >= CFG.debounceMs) {{
        appendToken(label);
        lastCommitted = label;
        lastCommittedAt = nowMs;
        awaitingRelease = true;
      }}
      return progress;
    }}

    function drawFrame(hands, label, conf, progress, latencyMs) {{
      const w = canvas.width;
      const h = canvas.height;
      ctx.save();
      if (CFG.flipHorizontal) {{
        ctx.translate(w, 0);
        ctx.scale(-1, 1);
      }}
      ctx.drawImage(video, 0, 0, w, h);

      if (CFG.showLandmarks && hands && hands.length) {{
        for (const pts of hands) {{
          ctx.strokeStyle = "#10b981";
          ctx.lineWidth = 2.5;
          for (const [s, e] of CONNECTIONS) {{
            ctx.beginPath();
            ctx.moveTo(pts[s].x * w, pts[s].y * h);
            ctx.lineTo(pts[e].x * w, pts[e].y * h);
            ctx.stroke();
          }}
          for (let i = 0; i < pts.length; i++) {{
            const isTip = i === 4 || i === 8 || i === 12 || i === 16 || i === 20;
            ctx.fillStyle = isTip ? "#3b82f6" : "#ffffff";
            ctx.beginPath();
            ctx.arc(pts[i].x * w, pts[i].y * h, isTip ? 5 : 3.5, 0, Math.PI * 2);
            ctx.fill();
          }}
        }}
      }}
      ctx.restore();

      if (CFG.showHud) {{
        ctx.fillStyle = "rgba(15, 23, 42, 0.72)";
        ctx.fillRect(0, 0, w, 60);

        ctx.font = "bold 20px sans-serif";
        ctx.fillStyle = label ? "#34d399" : "#cbd5e1";
        ctx.fillText(label ? `${{label}} (${{Math.round(conf * 100)}}%)` : "Arahkan tangan ke kamera...", 14, 30);

        const metricStr = `${{fpsEma.toFixed(1)}} FPS | ${{Math.round(latencyMs)}} ms`;
        ctx.font = "13px sans-serif";
        ctx.fillStyle = "#94a3b8";
        const tw = ctx.measureText(metricStr).width;
        ctx.fillText(metricStr, Math.max(14, w - tw - 14), 28);

        ctx.fillStyle = "#334155";
        ctx.fillRect(14, 42, w - 28, 8);
        if (progress > 0) {{
          ctx.fillStyle = "#10b981";
          ctx.fillRect(14, 42, (w - 28) * progress, 8);
        }}

        const sent = tokens.join("");
        if (sent) {{
          const shown = sent.length > 44 ? sent.slice(-44) : sent;
          ctx.fillStyle = "rgba(15, 23, 42, 0.78)";
          ctx.fillRect(0, h - 42, w, 42);
          ctx.font = "bold 18px sans-serif";
          ctx.fillStyle = "#f8fafc";
          ctx.fillText(shown, 14, h - 14);
        }}
      }}
    }}

    async function ensureLandmarker() {{
      if (handLandmarker) return handLandmarker;
      setStatus("Memuat model MediaPipe...", true);
      const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
      );
      const modelUrl =
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
      try {{
        handLandmarker = await HandLandmarker.createFromOptions(vision, {{
          baseOptions: {{ modelAssetPath: modelUrl, delegate: "GPU" }},
          runningMode: "VIDEO",
          numHands: 2,
          minHandDetectionConfidence: 0.35,
          minHandPresenceConfidence: 0.35,
          minTrackingConfidence: 0.35,
        }});
      }} catch (_gpuErr) {{
        handLandmarker = await HandLandmarker.createFromOptions(vision, {{
          baseOptions: {{ modelAssetPath: modelUrl, delegate: "CPU" }},
          runningMode: "VIDEO",
          numHands: 2,
          minHandDetectionConfidence: 0.35,
          minHandPresenceConfidence: 0.35,
          minTrackingConfidence: 0.35,
        }});
      }}
      return handLandmarker;
    }}

    function loop() {{
      if (!running) return;
      if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {{
        const t0 = performance.now();
        lastVideoTime = video.currentTime;
        const result = handLandmarker.detectForVideo(video, t0);
        const hands = result.landmarks || [];
        const [label, conf] = classifyHands(hands);
        const t1 = performance.now();
        const latencyMs = t1 - t0;

        if (lastFrameTs > 0) {{
          const instFps = 1000 / Math.max(t1 - lastFrameTs, 1);
          fpsEma = fpsEma === 0 ? instFps : 0.8 * fpsEma + 0.2 * instFps;
        }}
        lastFrameTs = t1;

        const progress = updateStabilizer(label, conf, t1);
        drawFrame(hands, label, conf, progress, latencyMs);

        mLabel.textContent = label || "—";
        mConf.textContent = `${{Math.round(conf * 100)}}%`;
        mFps.textContent = `${{fpsEma.toFixed(1)}} / ${{Math.round(latencyMs)}}ms`;
        progressFill.style.width = `${{Math.round(progress * 100)}}%`;
      }}
      rafId = requestAnimationFrame(loop);
    }}

    btnStart.addEventListener("click", async () => {{
      showError("");
      btnStart.disabled = true;
      try {{
        await ensureLandmarker();
        setStatus("Membuka kamera...", true);
        stream = await navigator.mediaDevices.getUserMedia({{
          video: {{ width: {{ ideal: 640 }}, height: {{ ideal: 480 }}, facingMode: "user" }},
          audio: false,
        }});
        video.srcObject = stream;
        await video.play();
        canvas.width = video.videoWidth || 640;
        canvas.height = video.videoHeight || 480;
        placeholder.style.display = "none";
        running = true;
        btnStop.disabled = false;
        setStatus("Live (Client-Side)");
        loop();
      }} catch (err) {{
        btnStart.disabled = false;
        setStatus("Gagal", true);
        showError(`Tidak dapat memulai kamera: ${{err.message || err}}. Pastikan izin kamera browser diaktifkan.`);
      }}
    }});

    btnStop.addEventListener("click", () => {{
      running = false;
      if (rafId) cancelAnimationFrame(rafId);
      if (stream) {{
        stream.getTracks().forEach((t) => t.stop());
        stream = null;
      }}
      video.srcObject = null;
      placeholder.style.display = "flex";
      btnStart.disabled = false;
      btnStop.disabled = true;
      setStatus("Berhenti", true);
    }});

    document.getElementById("btnSpace").addEventListener("click", () => {{
      if (tokens.length && tokens[tokens.length - 1] !== " ") {{
        tokens.push(" ");
        renderSentence();
      }}
    }});
    document.getElementById("btnBack").addEventListener("click", () => {{
      tokens.pop();
      renderSentence();
    }});
    document.getElementById("btnReset").addEventListener("click", () => {{
      tokens = [];
      candidateLabel = "";
      awaitingRelease = false;
      renderSentence();
    }});
    document.getElementById("btnSpeak").addEventListener("click", () => {{
      const text = tokens.join("").trim();
      if (!text) return;
      if (!("speechSynthesis" in window)) {{
        showError("Browser ini tidak mendukung Web Speech API.");
        return;
      }}
      window.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(text);
      u.lang = "id-ID";
      const voices = window.speechSynthesis.getVoices();
      const idVoice = voices.find((v) => v.lang && v.lang.toLowerCase().startsWith("id"));
      if (idVoice) u.voice = idVoice;
      window.speechSynthesis.speak(u);
    }});
  </script>
</body>
</html>
"""
