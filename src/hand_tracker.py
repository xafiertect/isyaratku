"""Wrapper MediaPipe Hands (Tasks API & Legacy Solutions) + overlay kerangka tangan & HUD."""

from __future__ import annotations

import threading
import time
import urllib.request
from pathlib import Path
from typing import Sequence

import numpy as np

from src.landmarks import HandDetection

HAND_LANDMARKER_MODEL_PATH = Path("models/hand_landmarker.task")
HAND_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

_DOWNLOAD_LOCK = threading.Lock()

# Koneksi antar 21 titik MediaPipe Hands
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),        # Ibu jari
    (0, 5), (5, 6), (6, 7), (7, 8),        # Telunjuk
    (5, 9), (9, 10), (10, 11), (11, 12),   # Jari tengah
    (9, 13), (13, 14), (14, 15), (15, 16), # Jari manis
    (13, 17), (17, 18), (18, 19), (19, 20),# Kelingking
    (0, 17),                                # Telapak bawah
)


def ensure_hand_landmarker_model(model_path: Path = HAND_LANDMARKER_MODEL_PATH) -> Path:
    """Pastikan file model resmi MediaPipe `hand_landmarker.task` tersedia di disk."""
    if model_path.exists() and model_path.stat().st_size > 0:
        return model_path

    with _DOWNLOAD_LOCK:
        if model_path.exists() and model_path.stat().st_size > 0:
            return model_path

        model_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = model_path.with_suffix(".task.part")
        try:
            urllib.request.urlretrieve(HAND_LANDMARKER_MODEL_URL, tmp_path)
            tmp_path.replace(model_path)
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"Gagal mengunduh model MediaPipe HandLandmarker ke {model_path}. "
                f"Unduh manual dari {HAND_LANDMARKER_MODEL_URL} lalu simpan ke {model_path}. "
                f"Detail: {exc}"
            ) from exc

    return model_path


class HandTracker:
    """Detektor landmark tangan yang mendukung MediaPipe Tasks API (0.10.30+/1.x) & Legacy."""

    def __init__(
        self,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.4,
        min_tracking_confidence: float = 0.4,
        static_image_mode: bool = False,
        model_path: Path = HAND_LANDMARKER_MODEL_PATH,
    ) -> None:
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError(
                "Library `mediapipe` belum terpasang. Jalankan `pip install -r requirements.txt`."
            ) from exc

        self._mp = mp
        self._static_image_mode = static_image_mode
        self._last_ts_ms: int = 0
        self._backend: str = ""
        self._landmarker = None
        self._legacy_hands = None

        # Prioritaskan MediaPipe Tasks API (standar pada mediapipe >= 0.10.30 dan 1.x)
        if hasattr(mp, "tasks"):
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            asset_path = ensure_hand_landmarker_model(model_path)
            running_mode = (
                vision.RunningMode.IMAGE if static_image_mode else vision.RunningMode.VIDEO
            )
            options = vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(asset_path)),
                running_mode=running_mode,
                num_hands=max_num_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(options)
            self._backend = "tasks"
        elif hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self._legacy_hands = mp.solutions.hands.Hands(
                static_image_mode=static_image_mode,
                max_num_hands=max_num_hands,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._backend = "solutions"
        else:
            raise RuntimeError(
                "Instalasi `mediapipe` tidak menyediakan Tasks API maupun `mp.solutions.hands`."
            )

    @staticmethod
    def _enhance_low_light_rgb(image_rgb: np.ndarray, gamma: float = 0.45) -> np.ndarray:
        """Angkat area bayangan gelap (backlit/ruangan redup) dengan gamma correction."""
        import cv2

        lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
        return cv2.LUT(image_rgb, lut)

    def detect_rgb(self, image_rgb: np.ndarray, *, retry_low_light: bool = False) -> list[HandDetection]:
        """Ekstrak daftar HandDetection dari gambar RGB (H, W, 3)."""
        detections = self._detect_tasks(image_rgb) if self._backend == "tasks" else self._detect_legacy(image_rgb)
        if detections or not retry_low_light:
            return detections

        # Fallback otomatis untuk gambar redup/backlit
        enhanced = self._enhance_low_light_rgb(image_rgb, gamma=0.45)
        return self._detect_tasks(enhanced) if self._backend == "tasks" else self._detect_legacy(enhanced)

    def _detect_tasks(self, image_rgb: np.ndarray) -> list[HandDetection]:
        mp = self._mp
        contiguous = np.ascontiguousarray(image_rgb, dtype=np.uint8)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=contiguous)

        if self._static_image_mode:
            result = self._landmarker.detect(mp_image)
        else:
            ts_ms = int(time.monotonic() * 1000)
            if ts_ms <= self._last_ts_ms:
                ts_ms = self._last_ts_ms + 1
            self._last_ts_ms = ts_ms
            result = self._landmarker.detect_for_video(mp_image, ts_ms)

        detections: list[HandDetection] = []
        if not result.hand_landmarks:
            return detections

        handedness_list = result.handedness or []
        for idx, hand_lms in enumerate(result.hand_landmarks):
            coords = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_lms],
                dtype=np.float32,
            )
            label = "Unknown"
            score = 1.0
            if idx < len(handedness_list) and handedness_list[idx]:
                cat = handedness_list[idx][0]
                label = str(getattr(cat, "category_name", None) or getattr(cat, "display_name", "Unknown"))
                score = float(getattr(cat, "score", 1.0))
            detections.append(HandDetection(landmarks=coords, handedness=label, score=score))

        return detections

    def _detect_legacy(self, image_rgb: np.ndarray) -> list[HandDetection]:
        results = self._legacy_hands.process(image_rgb)
        detections: list[HandDetection] = []
        if not results.multi_hand_landmarks:
            return detections

        handedness_list = results.multi_handedness or []
        for idx, hand_lms in enumerate(results.multi_hand_landmarks):
            coords = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_lms.landmark],
                dtype=np.float32,
            )
            label = "Unknown"
            score = 1.0
            if idx < len(handedness_list) and handedness_list[idx].classification:
                cls = handedness_list[idx].classification[0]
                label = str(cls.label)
                score = float(cls.score)
            detections.append(HandDetection(landmarks=coords, handedness=label, score=score))

        return detections

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
        if self._legacy_hands is not None:
            self._legacy_hands.close()
            self._legacy_hands = None


def draw_overlay_bgr(
    frame_bgr: np.ndarray,
    hands: Sequence[HandDetection],
    *,
    label: str | None = None,
    confidence: float = 0.0,
    progress: float = 0.0,
    fps: float = 0.0,
    latency_ms: float = 0.0,
    sentence: str = "",
    show_landmarks: bool = True,
    show_hud: bool = True,
) -> np.ndarray:
    """Gambar titik landmark tangan, HUD FPS/latency, serta label prediksi di frame BGR."""
    import cv2

    out = frame_bgr.copy()
    h, w = out.shape[:2]

    if show_landmarks:
        for hand in hands:
            pts = hand.landmarks
            px_coords = [(int(p[0] * w), int(p[1] * h)) for p in pts]

            # Gambar garis tulang tangan
            for start_i, end_i in HAND_CONNECTIONS:
                cv2.line(out, px_coords[start_i], px_coords[end_i], (16, 185, 129), 2, cv2.LINE_AA)

            # Gambar sendi
            for i, (cx, cy) in enumerate(px_coords):
                color = (59, 130, 246) if i in (4, 8, 12, 16, 20) else (255, 255, 255)
                cv2.circle(out, (cx, cy), 4, color, -1, cv2.LINE_AA)

    if not show_hud:
        return out

    # Panel atas: prediksi + confidence + progress bar stabilizer
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, 68), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.72, out, 0.28, 0, out)

    pred_text = f"{label} ({confidence * 100:.0f}%)" if label else "Arahkan tangan ke kamera..."
    pred_color = (52, 211, 153) if label else (203, 213, 225)
    cv2.putText(out, pred_text, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, pred_color, 2, cv2.LINE_AA)

    metrics_text = f"{fps:.1f} FPS | {latency_ms:.0f} ms"
    text_size, _ = cv2.getTextSize(metrics_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.putText(
        out,
        metrics_text,
        (max(16, w - text_size[0] - 16), 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (148, 163, 184),
        1,
        cv2.LINE_AA,
    )

    # Progress bar debounce di bagian bawah header
    bar_x1, bar_x2 = 16, max(17, w - 16)
    cv2.rectangle(out, (bar_x1, 48), (bar_x2, 56), (51, 65, 85), -1)
    if progress > 0.0:
        fill_x = bar_x1 + int((bar_x2 - bar_x1) * min(1.0, progress))
        cv2.rectangle(out, (bar_x1, 48), (fill_x, 56), (16, 185, 129), -1)

    # Subtitle kalimat di bagian bawah video
    if sentence:
        shown = sentence[-48:] if len(sentence) > 48 else sentence
        sub_overlay = out.copy()
        cv2.rectangle(sub_overlay, (0, h - 44), (w, h), (15, 23, 42), -1)
        cv2.addWeighted(sub_overlay, 0.78, out, 0.22, 0, out)
        cv2.putText(
            out,
            shown,
            (16, h - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (248, 250, 252),
            2,
            cv2.LINE_AA,
        )

    return out
