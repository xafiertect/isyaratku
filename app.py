"""IsyaratKu — MVP Penerjemah Bahasa Isyarat BISINDO Real-Time berbasis Streamlit."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

from src.browser_live import build_browser_live_html
from src.classifier import DEFAULT_MODEL_PATH, SignClassifier
from src.dictionary import STARTER_GESTURES
from src.hand_tracker import HandTracker, draw_overlay_bgr
from src.landmarks import extract_two_hand_features
from src.stabilizer import GestureStabilizer
from src.tts import build_web_speech_html, synthesize_gtts_mp3

st.set_page_config(
    page_title="IsyaratKu — Penerjemah Bahasa Isyarat BISINDO",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Styling ringan agar tampilan bersih dan modern
st.markdown(
    """
    <style>
      .sentence-box {
        background: #0f172a;
        color: #f8fafc;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 18px 20px;
        min-height: 92px;
        font-size: 1.5rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        word-wrap: break-word;
      }
      .gesture-card {
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 12px;
        background: rgba(15, 23, 42, 0.35);
      }
      .pill {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(16, 185, 129, 0.18);
        color: #34d399;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@dataclass
class LiveSettings:
    """Konfigurasi thread-safe yang dibaca oleh callback WebRTC."""

    flip_horizontal: bool = True
    show_landmarks: bool = True
    show_hud: bool = True


class LiveVideoEngine:
    """Engine thread-safe untuk memproses frame WebRTC tanpa menyentuh st.session_state."""

    def __init__(self, classifier: SignClassifier, stabilizer: GestureStabilizer, settings: LiveSettings) -> None:
        self.classifier = classifier
        self.stabilizer = stabilizer
        self.settings = settings
        self._lock = threading.Lock()
        self._tracker: HandTracker | None = None
        self._last_frame_ts: float = 0.0
        self._fps_ema: float = 0.0
        self._init_error: str | None = None

    def _get_tracker(self) -> HandTracker | None:
        if self._tracker is None and self._init_error is None:
            try:
                self._tracker = HandTracker(
                    max_num_hands=2,
                    min_detection_confidence=0.35,
                    min_tracking_confidence=0.35,
                    static_image_mode=False,
                )
            except Exception as exc:
                self._init_error = str(exc)
        return self._tracker

    def process_bgr(self, img_bgr: np.ndarray) -> np.ndarray:
        t0 = time.perf_counter()
        if self.settings.flip_horizontal:
            img_bgr = cv2.flip(img_bgr, 1)

        with self._lock:
            tracker = self._get_tracker()
            if tracker is None:
                err = self._init_error or "HandTracker tidak tersedia"
                cv2.putText(img_bgr, err[:60], (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                return img_bgr

            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            hands = tracker.detect_rgb(img_rgb, retry_low_light=float(img_rgb.mean()) < 95.0)
            label, confidence = self.classifier.predict(hands)

            now = time.perf_counter()
            latency_ms = (now - t0) * 1000.0
            if self._last_frame_ts > 0:
                inst_fps = 1.0 / max(now - self._last_frame_ts, 1e-4)
                self._fps_ema = inst_fps if self._fps_ema == 0.0 else (0.8 * self._fps_ema + 0.2 * inst_fps)
            self._last_frame_ts = now

            _, progress = self.stabilizer.update(
                label,
                confidence,
                fps=self._fps_ema,
                latency_ms=latency_ms,
                hands_detected=len(hands),
                model_mode=self.classifier.mode_label,
            )
            snapshot = self.stabilizer.get_snapshot()

            return draw_overlay_bgr(
                img_bgr,
                hands,
                label=label,
                confidence=confidence,
                progress=progress,
                fps=snapshot.fps,
                latency_ms=snapshot.latency_ms,
                sentence=snapshot.sentence,
                show_landmarks=self.settings.show_landmarks,
                show_hud=self.settings.show_hud,
            )


def _get_rtc_configuration() -> dict:
    """Konfigurasi STUN/TURN WebRTC.

    Mendukung:
    1. `st.secrets["rtc_ice_servers"]` (daftar ICE server custom)
    2. `st.secrets["metered_turn_url"]` (URL API Metered Open Relay, mis. https://<app>.metered.live/api/v1/turn/credentials?apiKey=...)
    """
    default_ice = [
        {"urls": ["stun:stun.l.google.com:19302"]},
        {"urls": ["stun:stun1.l.google.com:19302"]},
    ]
    try:
        if "rtc_ice_servers" in st.secrets:
            return {"iceServers": list(st.secrets["rtc_ice_servers"])}
        if "metered_turn_url" in st.secrets:
            import json
            import urllib.request

            with urllib.request.urlopen(str(st.secrets["metered_turn_url"]), timeout=5) as resp:
                ice_servers = json.loads(resp.read().decode("utf-8"))
            if isinstance(ice_servers, list) and ice_servers:
                return {"iceServers": ice_servers}
    except Exception:
        pass
    return {"iceServers": default_ice}


def _init_session_state() -> None:
    if "stabilizer" not in st.session_state:
        st.session_state.stabilizer = GestureStabilizer(
            debounce_seconds=1.2,
            min_confidence=0.70,
            repeat_cooldown_seconds=1.5,
        )
    if "classifier" not in st.session_state:
        st.session_state.classifier = SignClassifier(model_path=DEFAULT_MODEL_PATH)
    if "live_settings" not in st.session_state:
        st.session_state.live_settings = LiveSettings()
    if "live_engine" not in st.session_state:
        st.session_state.live_engine = LiveVideoEngine(
            classifier=st.session_state.classifier,
            stabilizer=st.session_state.stabilizer,
            settings=st.session_state.live_settings,
        )
    if "tts_nonce" not in st.session_state:
        st.session_state.tts_nonce = 0
    if "tts_text_to_speak" not in st.session_state:
        st.session_state.tts_text_to_speak = ""
    if "custom_samples" not in st.session_state:
        st.session_state.custom_samples = []  # list[tuple[str, np.ndarray]]


def _render_tts_output(text: str, tts_engine: str) -> None:
    if not text.strip():
        st.warning("Belum ada teks untuk dibacakan.")
        return

    if tts_engine == "Web Speech API (Instan)":
        st.session_state.tts_nonce += 1
        st.session_state.tts_text_to_speak = text.strip()
        components.html(
            build_web_speech_html(text.strip(), lang="id-ID", rate=1.0)
            + f"<!-- nonce:{st.session_state.tts_nonce} -->",
            height=0,
        )
        st.success(f"Membacakan: \"{text.strip()}\"")
    else:
        with st.spinner("Menghasilkan suara bahasa Indonesia (gTTS)..."):
            audio_bytes = synthesize_gtts_mp3(text.strip(), lang="id")
        if audio_bytes:
            st.audio(audio_bytes, format="audio/mp3", autoplay=True)
        else:
            st.error("Gagal membuat audio gTTS. Pastikan koneksi internet tersedia atau gunakan Web Speech API.")


def _decode_image_bytes_to_bgr(raw_bytes: bytes) -> np.ndarray | None:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


_init_session_state()

stabilizer: GestureStabilizer = st.session_state.stabilizer
classifier: SignClassifier = st.session_state.classifier
live_settings: LiveSettings = st.session_state.live_settings
live_engine: LiveVideoEngine = st.session_state.live_engine

# ================= SIDEBAR =================
with st.sidebar:
    st.title("🤟 IsyaratKu")
    st.caption("MVP Penerjemah Bahasa Isyarat BISINDO Real-Time")

    st.divider()
    st.subheader("Status Model")
    model_exists = DEFAULT_MODEL_PATH.exists()
    if model_exists:
        use_ml = st.toggle("Gunakan Model ML Terlatih", value=not classifier.force_rule_based)
        if use_ml == classifier.force_rule_based:
            classifier.force_rule_based = not use_ml
            classifier.reload()
    else:
        st.info(
            "Menjalankan **Mode Demo Rule-Based** (13 gestur starter siap pakai). "
            "Latih model BISINDO A–Z di tab **Latih Model** atau via `scripts/train_model.py`."
        )

    st.markdown(f"**Aktif:** `{classifier.mode_label}`")
    if classifier.load_error:
        st.warning(f"Fallback ke rule-based ({classifier.load_error})")

    st.divider()
    st.subheader("Pengaturan Deteksi")
    debounce_sec = st.slider("Debounce Stabilizer (detik)", 0.4, 2.5, 1.2, 0.1)
    min_conf = st.slider("Minimal Confidence", 0.50, 0.95, 0.70, 0.05)
    stabilizer.configure(debounce_seconds=debounce_sec, min_confidence=min_conf)

    live_settings.flip_horizontal = st.checkbox("Mirror Kamera (Flip Horizontal)", value=True)
    live_settings.show_landmarks = st.checkbox("Tampilkan Hand Landmarks", value=True)
    live_settings.show_hud = st.checkbox("Tampilkan FPS & Latency HUD", value=True)

    st.divider()
    st.subheader("Text-to-Speech (TTS)")
    tts_engine = st.radio(
        "Mesin Suara",
        ["Web Speech API (Instan)", "gTTS (Audio MP3)"],
        index=0,
    )

# ================= HEADER =================
st.markdown("## 🤟 IsyaratKu — Penerjemah Bahasa Isyarat Real-Time")
st.caption(
    "Arahkan tangan ke kamera untuk menerjemahkan gestur menjadi teks & suara bahasa Indonesia secara langsung."
)

tab_browser_live, tab_snapshot, tab_webrtc, tab_dict, tab_train = st.tabs(
    [
        "🎥 Penerjemah Live (Instan)",
        "📸 Mode Foto / Model ML",
        "📡 Live Server (WebRTC)",
        "📖 Kamus & Latihan",
        "🧠 Latih Model BISINDO",
    ]
)

# ================= TAB 1: LIVE BROWSER (CLIENT-SIDE MEDIAPIPE WASM) =================
with tab_browser_live:
    st.caption(
        "Berjalan 100% di browser Anda via MediaPipe WebAssembly (25–30 FPS, tanpa butuh server STUN/TURN, privasi terjaga)."
    )
    components.html(
        build_browser_live_html(
            debounce_seconds=debounce_sec,
            min_confidence=min_conf,
            flip_horizontal=live_settings.flip_horizontal,
            show_landmarks=live_settings.show_landmarks,
            show_hud=live_settings.show_hud,
        ),
        height=640,
        scrolling=True,
    )

# ================= TAB 3: LIVE SERVER (WEBRTC) =================
with tab_webrtc:
    st.info(
        "Mode **Live Server (WebRTC)** memproses video di server Python (cocok untuk menjalankan model ML custom "
        "`models/bisindo_model.joblib` secara live). Di Streamlit Cloud, mode ini memerlukan **TURN server** di "
        "`Manage app → Settings → Secrets`; jika belum dikonfigurasi, gunakan tab **🎥 Penerjemah Live (Instan)**."
    )
    col_cam, col_panel = st.columns([1.35, 1.0], gap="large")

    with col_cam:
        st.markdown("#### Kamera Real-Time")
        try:
            import av
            from streamlit_webrtc import WebRtcMode, webrtc_streamer

            def video_frame_callback(frame: av.VideoFrame) -> av.VideoFrame:
                img_bgr = frame.to_ndarray(format="bgr24")
                annotated = live_engine.process_bgr(img_bgr)
                return av.VideoFrame.from_ndarray(annotated, format="bgr24")

            webrtc_ctx = webrtc_streamer(
                key="isyaratku-live-webrtc",
                mode=WebRtcMode.SENDRECV,
                rtc_configuration=_get_rtc_configuration(),
                media_stream_constraints={
                    "video": {"width": {"ideal": 640}, "height": {"ideal": 480}},
                    "audio": False,
                },
                video_frame_callback=video_frame_callback,
                async_processing=True,
            )

            if not webrtc_ctx.state.playing:
                st.caption(
                    "Klik **START** lalu izinkan akses kamera browser. "
                    "Jika jaringan memblokir WebRTC, gunakan tab **Mode Foto / Fallback**."
                )
        except ImportError:
            st.error(
                "Library `streamlit-webrtc` / `av` belum terpasang. "
                "Jalankan `pip install -r requirements.txt` terlebih dahulu."
            )

    with col_panel:
        st.markdown("#### Sentence Builder & Metrik Live")

        @st.fragment(run_every="0.5s")
        def render_live_sentence_panel() -> None:
            snap = stabilizer.get_snapshot()

            m1, m2, m3 = st.columns(3)
            m1.metric("Terdeteksi", snap.current_label or "—")
            m2.metric("Confidence", f"{snap.confidence * 100:.0f}%")
            m3.metric("FPS / Latensi", f"{snap.fps:.1f} / {snap.latency_ms:.0f}ms")

            st.progress(snap.progress, text="Tahan gestur untuk menambahkan ke kalimat...")

            display_text = snap.sentence if snap.sentence else "Belum ada terjemahan..."
            st.markdown(f'<div class="sentence-box">{display_text}</div>', unsafe_allow_html=True)

            st.write("")
            b1, b2, b3, b4 = st.columns(4)
            if b1.button("␣ Spasi", use_container_width=True, key="live_space"):
                stabilizer.add_space()
                st.rerun(scope="fragment")
            if b2.button("⌫ Hapus", use_container_width=True, key="live_del"):
                stabilizer.backspace()
                st.rerun(scope="fragment")
            if b3.button("🗑️ Reset", use_container_width=True, key="live_reset"):
                stabilizer.reset()
                st.rerun(scope="fragment")
            if b4.button("🔊 Suara", type="primary", use_container_width=True, key="live_tts"):
                _render_tts_output(snap.sentence, tts_engine)

        render_live_sentence_panel()

        with st.expander("Tips Agar Deteksi Akurat"):
            st.markdown(
                """
                - Pastikan pencahayaan cukup dan tangan terlihat jelas di depan kamera.
                - Tahan gestur sekitar **1,2 detik** sampai *progress bar* hijau penuh.
                - Coba gestur starter: **HALO** (5 jari terbuka), **BAIK** (jempol naik), **V** (2 jari), **L** (jempol + telunjuk), **CINTA** (🤟), atau **TERIMA KASIH** (2 telapak terbuka).
                """
            )

# ================= TAB 2: SNAPSHOT / FALLBACK =================
with tab_snapshot:
    st.markdown("#### Mode Foto / Upload (Fallback Tanpa WebRTC)")
    st.caption(
        "Cocok untuk pengujian cepat atau jika jaringan kampus/kantor memblokir koneksi WebRTC."
    )

    source_mode = st.radio(
        "Sumber Gambar",
        ["Ambil dari Kamera Browser", "Unggah Gambar"],
        horizontal=True,
    )
    img_file = (
        st.camera_input("Peragakan gestur lalu klik Take Photo")
        if source_mode == "Ambil dari Kamera Browser"
        else st.file_uploader("Unggah gambar tangan (.jpg / .png)", type=["jpg", "jpeg", "png"])
    )

    if img_file is not None:
        img_bgr = _decode_image_bytes_to_bgr(img_file.getvalue())
        if img_bgr is not None:
            t0 = time.perf_counter()
            tracker = HandTracker(
                static_image_mode=True,
                max_num_hands=2,
                min_detection_confidence=0.30,
                min_tracking_confidence=0.30,
            )
            try:
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                hands = tracker.detect_rgb(img_rgb, retry_low_light=True)
                label, conf = classifier.predict(hands)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                annotated = draw_overlay_bgr(
                    img_bgr,
                    hands,
                    label=label,
                    confidence=conf,
                    progress=1.0 if label else 0.0,
                    fps=1000.0 / max(latency_ms, 1.0),
                    latency_ms=latency_ms,
                    show_landmarks=live_settings.show_landmarks,
                    show_hud=live_settings.show_hud,
                )
            finally:
                tracker.close()

            c1, c2 = st.columns([1.2, 1.0])
            with c1:
                st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
            with c2:
                st.metric("Hasil Prediksi", label or "Tidak terdeteksi")
                st.metric("Confidence", f"{conf * 100:.1f}%")
                st.metric("Latensi Inferensi", f"{latency_ms:.1f} ms")
                if not hands:
                    st.warning(
                        "Tangan belum terdeteksi oleh MediaPipe. Coba tambah pencahayaan "
                        "(hindari cahaya terang di belakang tangan) dan miringkan telapak ~30–45° ke arah kamera."
                    )
                elif not label:
                    st.info(
                        f"{len(hands)} tangan terdeteksi (titik hijau muncul), tetapi bentuk gestur belum cocok dengan kamus."
                    )
                if label and st.button(f"➕ Tambahkan '{label}' ke Kalimat", type="primary"):
                    stabilizer.append_manual(label)
                    st.success(f"'{label}' ditambahkan! Kalimat saat ini: {stabilizer.get_snapshot().sentence}")
                if label and st.button("🔊 Bacakan Hasil Ini"):
                    _render_tts_output(label, tts_engine)

# ================= TAB 3: KAMUS & LATIHAN =================
with tab_dict:
    st.markdown("#### 📖 Kamus Gestur Starter & Mode Latihan")
    st.caption(
        "Daftar gestur yang langsung dikenali pada Mode Demo Rule-Based. "
        "Setelah melatih model BISINDO A–Z, seluruh kelas dari dataset Anda juga akan dikenali."
    )

    practice_col1, practice_col2 = st.columns([1, 1])
    with practice_col1:
        target_gesture = st.selectbox(
            "Pilih Target Latihan (coba peragakan di tab Live atau Snapshot):",
            options=[g.label for g in STARTER_GESTURES],
        )
    with practice_col2:
        snap_now = stabilizer.get_snapshot()
        if snap_now.current_label == target_gesture and snap_now.confidence >= min_conf:
            st.success(f"✅ Cocok! Gestur **{target_gesture}** terdeteksi ({snap_now.confidence * 100:.0f}%).")
        else:
            st.info(
                f"Target saat ini: **{target_gesture}** | Terdeteksi terakhir: **{snap_now.current_label or '—'}**"
            )

    cols = st.columns(3)
    for idx, item in enumerate(STARTER_GESTURES):
        with cols[idx % 3]:
            st.markdown(
                f"""
                <div class="gesture-card">
                  <div style="display:flex; justify-content:space-between; align-items:center;">
                    <strong style="font-size:1.15rem;">{item.emoji} {item.label}</strong>
                    <span class="pill">{item.category} • {item.hands_needed} tangan</span>
                  </div>
                  <p style="margin:8px 0 4px 0; font-size:0.9rem;">{item.description}</p>
                  <p style="margin:0; font-size:0.8rem; color:#94a3b8;">💡 {item.tip}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

# ================= TAB 4: REKAM & LATIH MODEL =================
with tab_train:
    st.markdown("#### 🧠 Rekam Sampel Cepat & Latih Model BISINDO")
    st.caption(
        "Rekam beberapa sampel gestur per label (minimal 2 label, disarankan ≥ 10 sampel/label) "
        "lalu latih model MLP/Random Forest langsung menjadi `models/bisindo_model.joblib`."
    )

    tcol1, tcol2 = st.columns([1.1, 1.0])
    with tcol1:
        sample_label = st.text_input("Label Gestur (contoh: A, B, HALO, TERIMA KASIH)", value="A").strip().upper()
        sample_photo = st.camera_input("Ambil sampel gestur untuk label di atas", key="train_cam_input")
        if sample_photo is not None and sample_label:
            if st.button("💾 Ekstrak Landmark & Simpan Sampel", type="primary"):
                img_bgr = _decode_image_bytes_to_bgr(sample_photo.getvalue())
                if img_bgr is not None:
                    tracker = HandTracker(
                        static_image_mode=True,
                        max_num_hands=2,
                        min_detection_confidence=0.30,
                        min_tracking_confidence=0.30,
                    )
                    try:
                        hands = tracker.detect_rgb(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), retry_low_light=True)
                    finally:
                        tracker.close()
                    if not hands:
                        st.error("Tangan tidak terdeteksi pada foto. Coba ambil ulang dengan pencahayaan lebih jelas.")
                    else:
                        feat = extract_two_hand_features(hands)
                        st.session_state.custom_samples.append((sample_label, feat))
                        st.success(f"Sampel untuk **{sample_label}** tersimpan ({len(hands)} tangan terdeteksi).")

    with tcol2:
        samples: list[tuple[str, np.ndarray]] = st.session_state.custom_samples
        label_counts: dict[str, int] = {}
        for lbl, _ in samples:
            label_counts[lbl] = label_counts.get(lbl, 0) + 1

        st.markdown("**Ringkasan Sampel Tersimpan:**")
        if label_counts:
            st.json(label_counts)
        else:
            st.info("Belum ada sampel terekam di sesi ini.")

        algo = st.selectbox("Arsitektur Model", ["RandomForest", "MLP"])
        c_train, c_clear = st.columns(2)
        if c_train.button("🚀 Latih & Aktifkan Model", type="primary", use_container_width=True):
            if len(label_counts) < 2:
                st.error("Minimal diperlukan 2 label berbeda untuk melatih classifier.")
            else:
                from scripts.train_model import train_and_save_from_arrays

                X = np.vstack([f for _, f in samples]).astype(np.float32)
                y = np.array([lbl for lbl, _ in samples])
                metrics = train_and_save_from_arrays(
                    X,
                    y,
                    output_path=DEFAULT_MODEL_PATH,
                    model_type=algo.lower(),
                    augment_multiplier=4,
                )
                classifier.force_rule_based = False
                classifier.reload()
                st.success(
                    f"Model `{algo}` berhasil dilatih & diaktifkan! "
                    f"Akurasi validasi: **{metrics['accuracy'] * 100:.1f}%**, "
                    f"F1-macro: **{metrics['f1_macro'] * 100:.1f}%**."
                )

        if c_clear.button("🗑️ Bersihkan Sampel", use_container_width=True):
            st.session_state.custom_samples.clear()
            st.rerun()

    st.divider()
    st.markdown(
        """
        **Training Skala Penuh (Dataset Kaggle BISINDO A–Z):**
        ```bash
        # 1. Ekstrak landmark 2 tangan (126 fitur) dari folder gambar per kelas
        python scripts/extract_landmarks.py --input-dir data/raw/bisindo --output data/landmarks.npz

        # 2. Latih model MLP / RandomForest dengan augmentasi & simpan ke models/bisindo_model.joblib
        python scripts/train_model.py --data data/landmarks.npz --model mlp --output models/bisindo_model.joblib
        ```
        """
    )
