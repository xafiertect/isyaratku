"""Pengujian unit untuk modul inti IsyaratKu (landmarks, classifier, stabilizer, tts)."""

from __future__ import annotations

import unittest

import numpy as np

from src.browser_live import build_browser_live_html
from src.classifier import SignClassifier, predict_rule_based
from src.dictionary import STARTER_GESTURES
from src.landmarks import (
    TWO_HAND_DIM,
    HandDetection,
    augment_feature_vector,
    extract_two_hand_features,
    mirror_two_hand_features,
    normalize_single_hand,
)
from src.stabilizer import GestureStabilizer
from src.tts import build_web_speech_html


def _make_synthetic_hand(
    *,
    thumb_open: bool = False,
    index_open: bool = False,
    middle_open: bool = False,
    ring_open: bool = False,
    pinky_open: bool = False,
    pinch_thumb_index: bool = False,
    thumb_up: bool = False,
) -> np.ndarray:
    """Bangun 21 landmark tangan sintetis (koordinat gambar: y makin kecil makin ke atas)."""
    pts = np.zeros((21, 3), dtype=np.float32)
    # Wrist di (0.5, 0.8)
    pts[0] = [0.50, 0.80, 0.0]

    # MCP pangkal 4 jari
    mcp_x = {"index": 0.42, "middle": 0.48, "ring": 0.54, "pinky": 0.60}
    mcp_y = 0.60

    finger_map = [
        ("index", (5, 6, 7, 8), index_open),
        ("middle", (9, 10, 11, 12), middle_open),
        ("ring", (13, 14, 15, 16), ring_open),
        ("pinky", (17, 18, 19, 20), pinky_open),
    ]
    for name, (mcp, pip, dip, tip), is_open in finger_map:
        x = mcp_x[name]
        pts[mcp] = [x, mcp_y, 0.0]
        if is_open:
            pts[pip] = [x, 0.48, 0.0]
            pts[dip] = [x, 0.38, 0.0]
            pts[tip] = [x, 0.28, 0.0]
        else:
            # Menekuk kembali mendekati telapak
            pts[pip] = [x, 0.55, 0.0]
            pts[dip] = [x, 0.62, 0.0]
            pts[tip] = [x, 0.68, 0.0]

    # Ibu jari (1: CMC, 2: MCP, 3: IP, 4: TIP)
    pts[1] = [0.43, 0.74, 0.0]
    pts[2] = [0.38, 0.66, 0.0]
    if pinch_thumb_index:
        pts[3] = [0.39, 0.58, 0.0]
        pts[4] = [0.42, 0.54, 0.0]
        pts[6] = [0.42, 0.53, 0.0]
        pts[7] = [0.42, 0.54, 0.0]
        pts[8] = [0.425, 0.545, 0.0]
    elif thumb_up:
        pts[2] = [0.38, 0.64, 0.0]
        pts[3] = [0.34, 0.52, 0.0]
        pts[4] = [0.30, 0.40, 0.0]
    elif thumb_open:
        pts[3] = [0.32, 0.60, 0.0]
        pts[4] = [0.24, 0.54, 0.0]
    else:
        # Jempol menekuk ke dalam telapak
        pts[3] = [0.44, 0.64, 0.0]
        pts[4] = [0.49, 0.65, 0.0]

    return pts


class TestLandmarks(unittest.TestCase):
    def test_normalization_translation_and_scale_invariant(self) -> None:
        base = _make_synthetic_hand(thumb_open=True, index_open=True)
        shifted_scaled = base * 2.5 + np.array([1.2, -0.7, 0.3], dtype=np.float32)

        f1 = normalize_single_hand(base)
        f2 = normalize_single_hand(shifted_scaled)
        self.assertEqual(f1.shape, (63,))
        np.testing.assert_allclose(f1, f2, atol=1e-4)
        np.testing.assert_allclose(f1[:3], [0.0, 0.0, 0.0], atol=1e-6)

    def test_two_hand_feature_padding_and_mirror(self) -> None:
        hand = HandDetection(landmarks=_make_synthetic_hand(index_open=True), handedness="Left")
        feat = extract_two_hand_features([hand])
        self.assertEqual(feat.shape, (TWO_HAND_DIM,))
        self.assertTrue(np.any(feat[:63] != 0.0))
        self.assertTrue(np.all(feat[63:] == 0.0))

        mirrored = mirror_two_hand_features(feat)
        self.assertTrue(np.all(mirrored[:63] == 0.0))
        self.assertTrue(np.any(mirrored[63:] != 0.0))

    def test_augment_preserves_wrist_origin_and_inactive_slot(self) -> None:
        hand = HandDetection(landmarks=_make_synthetic_hand(index_open=True), handedness="Right")
        feat = extract_two_hand_features([hand])
        aug = augment_feature_vector(feat, rng=np.random.default_rng(7), apply_mirror=False)
        self.assertTrue(np.all(aug[:63] == 0.0))
        np.testing.assert_allclose(aug[63:66], [0.0, 0.0, 0.0], atol=1e-6)


class TestRuleBasedClassifier(unittest.TestCase):
    def test_starter_gestures(self) -> None:
        cases = [
            ("HALO", _make_synthetic_hand(thumb_open=True, index_open=True, middle_open=True, ring_open=True, pinky_open=True)),
            ("L", _make_synthetic_hand(thumb_open=True, index_open=True)),
            ("V", _make_synthetic_hand(index_open=True, middle_open=True)),
            ("W", _make_synthetic_hand(index_open=True, middle_open=True, ring_open=True)),
            ("I", _make_synthetic_hand(pinky_open=True)),
            ("Y", _make_synthetic_hand(thumb_open=True, pinky_open=True)),
            ("SAYA", _make_synthetic_hand(index_open=True)),
            ("CINTA", _make_synthetic_hand(thumb_open=True, index_open=True, pinky_open=True)),
            ("BAIK", _make_synthetic_hand(thumb_open=True, thumb_up=True)),
            ("OKE", _make_synthetic_hand(pinch_thumb_index=True, middle_open=True, ring_open=True, pinky_open=True)),
            ("O", _make_synthetic_hand(pinch_thumb_index=True)),
        ]
        for expected, pts in cases:
            with self.subTest(expected=expected):
                label, conf = predict_rule_based([HandDetection(landmarks=pts)])
                self.assertEqual(label, expected)
                self.assertGreaterEqual(conf, 0.80)

    def test_curved_c_not_misclassified_as_halo(self) -> None:
        # Simulasikan huruf C di mana 4 jari melengkung ke depan (tidak terlipat rapat ke telapak)
        pts = _make_synthetic_hand(thumb_open=True, index_open=True, middle_open=True, ring_open=True, pinky_open=True)
        # Lengkungkan keempat jari ke kiri/depan dan dekatkan ujung jempol & telunjuk
        for mcp, pip, dip, tip in [(5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]:
            mx, my = pts[mcp, 0], pts[mcp, 1]
            pts[pip] = [mx - 0.04, my - 0.10, 0.0]
            pts[dip] = [mx - 0.11, my - 0.13, 0.0]
            pts[tip] = [mx - 0.16, my - 0.09, 0.0]
        pts[3] = [0.35, 0.64, 0.0]
        pts[4] = [0.27, 0.61, 0.0]

        label, conf = predict_rule_based([HandDetection(landmarks=pts)])
        self.assertEqual(label, "C")
        self.assertGreaterEqual(conf, 0.80)

    def test_two_hand_terima_kasih(self) -> None:
        open_hand = _make_synthetic_hand(
            thumb_open=True, index_open=True, middle_open=True, ring_open=True, pinky_open=True
        )
        hands = [
            HandDetection(landmarks=open_hand, handedness="Left"),
            HandDetection(landmarks=open_hand, handedness="Right"),
        ]
        label, conf = predict_rule_based(hands)
        self.assertEqual(label, "TERIMA KASIH")
        self.assertGreaterEqual(conf, 0.90)

    def test_sign_classifier_defaults_to_rule_based_when_model_missing(self) -> None:
        clf = SignClassifier(model_path="models/tidak_ada.joblib")
        self.assertFalse(clf.is_ml_model_loaded)
        self.assertEqual(clf.mode_label, "Demo Rule-Based")


class TestStabilizer(unittest.TestCase):
    def test_debounce_commit_and_cooldown(self) -> None:
        stab = GestureStabilizer(debounce_seconds=1.0, min_confidence=0.7, repeat_cooldown_seconds=1.5)
        committed, prog = stab.update("H", 0.9, now=0.0)
        self.assertFalse(committed)
        self.assertEqual(prog, 0.0)

        committed, prog = stab.update("H", 0.9, now=0.5)
        self.assertFalse(committed)
        self.assertAlmostEqual(prog, 0.5)

        committed, prog = stab.update("H", 0.9, now=1.0)
        self.assertTrue(committed)
        self.assertEqual(stab.get_snapshot().sentence, "H")

        # Cooldown mencegah spam huruf yang sama
        committed, _ = stab.update("H", 0.9, now=1.5)
        self.assertFalse(committed)
        self.assertEqual(stab.get_snapshot().sentence, "H")

        # Ganti huruf jadi I -> digabung langsung menjadi "HI"
        stab.update("I", 0.9, now=2.0)
        committed, _ = stab.update("I", 0.9, now=3.1)
        self.assertTrue(committed)
        self.assertEqual(stab.get_snapshot().sentence, "HI")

        # Tambah kata multi-huruf -> otomatis dipisah spasi
        stab.update("HALO", 0.9, now=4.0)
        committed, _ = stab.update("HALO", 0.9, now=5.1)
        self.assertTrue(committed)
        self.assertEqual(stab.get_snapshot().sentence, "HI HALO")

        # Uji backspace & reset
        stab.backspace()
        self.assertEqual(stab.get_snapshot().sentence, "HI ")
        stab.reset()
        self.assertEqual(stab.get_snapshot().sentence, "")


class TestTTSAndDictionary(unittest.TestCase):
    def test_web_speech_html_escapes_text(self) -> None:
        html = build_web_speech_html('Halo "Teman"!', lang="id-ID")
        self.assertIn("speechSynthesis", html)
        self.assertIn("id-ID", html)
        self.assertIn('Halo \\"Teman\\"', html)

    def test_dictionary_not_empty(self) -> None:
        self.assertGreaterEqual(len(STARTER_GESTURES), 10)

    def test_browser_live_html_contains_mediapipe_and_config(self) -> None:
        html = build_browser_live_html(debounce_seconds=1.5, min_confidence=0.75)
        self.assertIn("HandLandmarker", html)
        self.assertIn("getUserMedia", html)
        self.assertIn('"debounceMs": 1500', html)
        self.assertIn("id-ID", html)


if __name__ == "__main__":
    unittest.main()
