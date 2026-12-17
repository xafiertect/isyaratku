"""Ekstraksi, normalisasi, dan augmentasi fitur MediaPipe Hand Landmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

NUM_LANDMARKS = 21
COORDS_PER_LANDMARK = 3
SINGLE_HAND_DIM = NUM_LANDMARKS * COORDS_PER_LANDMARK  # 63
TWO_HAND_DIM = SINGLE_HAND_DIM * 2  # 126


@dataclass(frozen=True)
class HandDetection:
    """Representasi satu tangan terdeteksi dari MediaPipe."""

    landmarks: np.ndarray  # shape: (21, 3) dengan koordinat ter-normalisasi MediaPipe
    handedness: str = "Unknown"  # "Left", "Right", atau "Unknown"
    score: float = 1.0


def normalize_single_hand(landmarks: np.ndarray) -> np.ndarray:
    """Normalisasi 21 titik tangan relatif terhadap pergelangan tangan (wrist) dan ukuran telapak.

    Hasilnya translation-invariant dan scale-invariant sehingga tidak terpengaruh posisi
    atau jarak tangan ke kamera.
    """
    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.shape != (NUM_LANDMARKS, COORDS_PER_LANDMARK):
        raise ValueError(
            f"Expected landmarks shape ({NUM_LANDMARKS}, {COORDS_PER_LANDMARK}), got {pts.shape}"
        )

    wrist = pts[0].copy()
    relative = pts - wrist

    # Gunakan jarak wrist -> middle finger MCP (titik 9) atau max norm sebagai faktor skala
    palm_scale = float(np.linalg.norm(relative[9, :2]))
    max_scale = float(np.max(np.linalg.norm(relative[:, :2], axis=1)))
    scale = palm_scale if palm_scale > 1e-4 else max_scale
    if scale < 1e-6:
        scale = 1.0

    normalized = relative / scale
    return normalized.reshape(-1).astype(np.float32)


def extract_two_hand_features(hands: Sequence[HandDetection]) -> np.ndarray:
    """Ubah 0..2 deteksi tangan menjadi vektor fitur tetap berukuran 126 (Left + Right).

    Slot 0..62  : tangan kiri (atau tangan di sisi kiri layar jika handedness sama/unknown)
    Slot 63..125: tangan kanan
    """
    features = np.zeros(TWO_HAND_DIM, dtype=np.float32)
    if not hands:
        return features

    left_vec: np.ndarray | None = None
    right_vec: np.ndarray | None = None
    unassigned: list[HandDetection] = []

    for hand in hands[:2]:
        label = hand.handedness.lower()
        if label == "left" and left_vec is None:
            left_vec = normalize_single_hand(hand.landmarks)
        elif label == "right" and right_vec is None:
            right_vec = normalize_single_hand(hand.landmarks)
        else:
            unassigned.append(hand)

    # Urutkan tangan yang belum terpetakan berdasarkan posisi x pergelangan tangan
    unassigned.sort(key=lambda h: float(h.landmarks[0, 0]))
    for hand in unassigned:
        vec = normalize_single_hand(hand.landmarks)
        if left_vec is None:
            left_vec = vec
        elif right_vec is None:
            right_vec = vec

    if left_vec is not None:
        features[:SINGLE_HAND_DIM] = left_vec
    if right_vec is not None:
        features[SINGLE_HAND_DIM:] = right_vec

    return features


def mirror_two_hand_features(features: np.ndarray) -> np.ndarray:
    """Augmentasi cermin horizontal: balik koordinat X dan tukar slot tangan kiri <-> kanan."""
    vec = np.asarray(features, dtype=np.float32).copy()
    if vec.shape != (TWO_HAND_DIM,):
        raise ValueError(f"Expected feature vector of length {TWO_HAND_DIM}, got {vec.shape}")

    left = vec[:SINGLE_HAND_DIM].reshape(NUM_LANDMARKS, COORDS_PER_LANDMARK).copy()
    right = vec[SINGLE_HAND_DIM:].reshape(NUM_LANDMARKS, COORDS_PER_LANDMARK).copy()

    left[:, 0] *= -1.0
    right[:, 0] *= -1.0

    mirrored = np.concatenate([right.reshape(-1), left.reshape(-1)], axis=0)
    return mirrored.astype(np.float32)


def augment_feature_vector(
    features: np.ndarray,
    rng: np.random.Generator | None = None,
    scale_range: tuple[float, float] = (0.92, 1.08),
    jitter_std: float = 0.015,
    apply_mirror: bool = False,
) -> np.ndarray:
    """Terapkan augmentasi scaling, jitter, dan (opsional) mirroring pada vektor 126 fitur."""
    rng = rng or np.random.default_rng()
    vec = mirror_two_hand_features(features) if apply_mirror else np.asarray(features, dtype=np.float32).copy()

    # Hanya augmentasi slot tangan yang aktif (non-zero)
    for start in (0, SINGLE_HAND_DIM):
        slot = vec[start : start + SINGLE_HAND_DIM]
        if np.any(slot != 0.0):
            scale = float(rng.uniform(scale_range[0], scale_range[1]))
            noise = rng.normal(0.0, jitter_std, size=SINGLE_HAND_DIM).astype(np.float32)
            # Pertahankan wrist (titik 0) tetap di (0, 0, 0)
            noise[:3] = 0.0
            vec[start : start + SINGLE_HAND_DIM] = slot * scale + noise

    return vec
