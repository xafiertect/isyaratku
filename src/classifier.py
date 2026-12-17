"""Classifier terpadu untuk IsyaratKu: mendukung model ML terlatih (.joblib) & Mode Demo Rule-Based."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.landmarks import HandDetection, extract_two_hand_features

DEFAULT_MODEL_PATH = Path("models/bisindo_model.joblib")


def _dist2d(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a[:2] - b[:2]))


def _finger_states(pts: np.ndarray) -> dict[str, bool]:
    """Deteksi apakah masing-masing jari terbuka (extended) berdasarkan geometri 21 landmark."""
    wrist = pts[0]
    palm_size = max(_dist2d(wrist, pts[9]), 1e-4)

    # Jempol: bandingkan jarak ujung jempol (4) ke pangkal kelingking (17) vs sendi IP (3) ke (17)
    thumb_tip_to_pinky_mcp = _dist2d(pts[4], pts[17])
    thumb_ip_to_pinky_mcp = _dist2d(pts[3], pts[17])
    thumb_tip_to_index_mcp = _dist2d(pts[4], pts[5])
    thumb_open = (
        thumb_tip_to_pinky_mcp > thumb_ip_to_pinky_mcp * 1.12
        and thumb_tip_to_index_mcp > palm_size * 0.42
    )

    # 4 jari lainnya: jarak wrist -> tip harus lebih besar dari wrist -> PIP
    finger_indices = {
        "index": (8, 6, 5),
        "middle": (12, 10, 9),
        "ring": (16, 14, 13),
        "pinky": (20, 18, 17),
    }
    states: dict[str, bool] = {"thumb": thumb_open}
    for name, (tip_i, pip_i, mcp_i) in finger_indices.items():
        tip_dist = _dist2d(wrist, pts[tip_i])
        pip_dist = _dist2d(wrist, pts[pip_i])
        mcp_dist = _dist2d(wrist, pts[mcp_i])
        states[name] = tip_dist > pip_dist * 1.08 and tip_dist > mcp_dist * 1.20

    return states


def _finger_straightness(pts: np.ndarray) -> dict[str, float]:
    """Hitung kelurusan tiap jari (0..1): ~1.0 berarti lurus penuh, <0.91 berarti melengkung."""
    finger_chains = {
        "index": (5, 6, 7, 8),
        "middle": (9, 10, 11, 12),
        "ring": (13, 14, 15, 16),
        "pinky": (17, 18, 19, 20),
    }
    ratios: dict[str, float] = {}
    for name, (m, p, d, ti) in finger_chains.items():
        seg_len = _dist2d(pts[m], pts[p]) + _dist2d(pts[p], pts[d]) + _dist2d(pts[d], pts[ti])
        direct_len = _dist2d(pts[m], pts[ti])
        ratios[name] = direct_len / max(seg_len, 1e-4)
    return ratios


def predict_rule_based(hands: Sequence[HandDetection]) -> tuple[str | None, float]:
    """Klasifikasi gestur starter berbasis geometri landmark (jalan langsung tanpa training)."""
    if not hands:
        return None, 0.0

    # Cek gestur 2 tangan terlebih dahulu
    if len(hands) >= 2:
        s1 = _finger_states(hands[0].landmarks)
        s2 = _finger_states(hands[1].landmarks)
        open_1 = sum(s1.values())
        open_2 = sum(s2.values())
        if open_1 >= 4 and open_2 >= 4:
            return "TERIMA KASIH", 0.92

    # Ambil tangan dengan confidence deteksi tertinggi
    primary = max(hands, key=lambda h: h.score)
    pts = primary.landmarks
    wrist = pts[0]
    palm_size = max(_dist2d(wrist, pts[9]), 1e-4)
    st = _finger_states(pts)

    thumb = st["thumb"]
    index = st["index"]
    middle = st["middle"]
    ring = st["ring"]
    pinky = st["pinky"]

    pinch_dist = _dist2d(pts[4], pts[8]) / palm_size
    thumb_up = (pts[4, 1] < pts[3, 1] < pts[2, 1]) and (pts[4, 1] < pts[5, 1])
    straightness = _finger_straightness(pts)
    mean_straight = float(np.mean(list(straightness.values())))
    max_straight = float(np.max(list(straightness.values())))

    # OKE: jempol & telunjuk bertemu, 3 jari lain terbuka
    if pinch_dist < 0.36 and middle and ring and pinky:
        return "OKE", 0.91

    # O: jempol & telunjuk bertemu, 3 jari lain menekuk
    if pinch_dist < 0.38 and not middle and not ring and not pinky:
        return "O", 0.88

    # C (melengkung): semua jari melengkung membentuk huruf C dengan celah jempol-telunjuk yang jelas
    # Dicek sebelum HALO agar huruf C yang jari-jarinya agak terbuka tidak salah terbaca sebagai HALO.
    if 0.38 <= pinch_dist <= 1.12 and (
        (mean_straight < 0.92 and max_straight < 0.95)
        or (not index and not middle and not ring and not pinky)
    ):
        # Hindari tertukar dengan jempol naik (BAIK)
        if not (thumb and thumb_up and not index and not middle and not ring and not pinky):
            return "C", 0.87

    # HALO: kelima jari terbuka lurus
    if thumb and index and middle and ring and pinky:
        return "HALO", 0.93

    # CINTA (ILY): jempol, telunjuk, kelingking terbuka
    if thumb and index and not middle and not ring and pinky:
        return "CINTA", 0.92

    # Y: jempol & kelingking terbuka
    if thumb and not index and not middle and not ring and pinky:
        return "Y", 0.91

    # L: jempol & telunjuk terbuka
    if thumb and index and not middle and not ring and not pinky:
        return "L", 0.90

    # V: telunjuk & tengah terbuka
    if not thumb and index and middle and not ring and not pinky:
        spread = _dist2d(pts[8], pts[12]) / palm_size
        conf = 0.92 if spread > 0.25 else 0.82
        return "V", conf

    # W: telunjuk, tengah, manis terbuka
    if not thumb and index and middle and ring and not pinky:
        return "W", 0.90

    # I: hanya kelingking terbuka
    if not thumb and not index and not middle and not ring and pinky:
        return "I", 0.90

    # SAYA: hanya telunjuk terbuka
    if not thumb and index and not middle and not ring and not pinky:
        return "SAYA", 0.89

    # BAIK: jempol ke atas, 4 jari lain mengepal
    if thumb and thumb_up and not index and not middle and not ring and not pinky:
        return "BAIK", 0.91

    return None, 0.0


class SignClassifier:
    """Wrapper klasifikasi yang otomatis memakai model terlatih jika tersedia."""

    def __init__(self, model_path: Path | str = DEFAULT_MODEL_PATH, force_rule_based: bool = False) -> None:
        self.model_path = Path(model_path)
        self.force_rule_based = force_rule_based
        self._artifact: dict[str, Any] | None = None
        self._load_error: str | None = None
        self.reload()

    def reload(self) -> None:
        self._artifact = None
        self._load_error = None
        if self.force_rule_based or not self.model_path.exists():
            return
        try:
            import joblib

            loaded = joblib.load(self.model_path)
            if isinstance(loaded, dict) and "model" in loaded:
                self._artifact = loaded
            else:
                self._artifact = {"model": loaded, "classes": getattr(loaded, "classes_", None)}
        except Exception as exc:  # pragma: no cover - defensive fallback
            self._load_error = str(exc)
            self._artifact = None

    @property
    def is_ml_model_loaded(self) -> bool:
        return self._artifact is not None and not self.force_rule_based

    @property
    def mode_label(self) -> str:
        if self.is_ml_model_loaded:
            name = self._artifact.get("model_name", "ML") if self._artifact else "ML"
            return f"Model ML ({name})"
        return "Demo Rule-Based"

    @property
    def load_error(self) -> str | None:
        return self._load_error

    @property
    def classes(self) -> list[str]:
        if self.is_ml_model_loaded and self._artifact is not None:
            classes = self._artifact.get("classes")
            if classes is not None:
                return [str(c) for c in classes]
            model = self._artifact["model"]
            if hasattr(model, "classes_"):
                return [str(c) for c in model.classes_]
        return [
            "HALO",
            "TERIMA KASIH",
            "BAIK",
            "SAYA",
            "CINTA",
            "OKE",
            "C",
            "I",
            "L",
            "O",
            "V",
            "W",
            "Y",
        ]

    def predict(self, hands: Sequence[HandDetection]) -> tuple[str | None, float]:
        """Prediksi label isyarat dan skor confidence (0.0 .. 1.0)."""
        if not hands:
            return None, 0.0

        if self.is_ml_model_loaded and self._artifact is not None:
            features = extract_two_hand_features(hands).reshape(1, -1)
            model = self._artifact["model"]
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(features)[0]
                best_idx = int(np.argmax(probs))
                classes = self.classes
                label = classes[best_idx] if best_idx < len(classes) else str(best_idx)
                return label, float(probs[best_idx])
            pred = model.predict(features)[0]
            return str(pred), 1.0

        return predict_rule_based(hands)
