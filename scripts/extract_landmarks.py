"""Ekstraksi MediaPipe Hand Landmarks (126 fitur) dari folder dataset gambar BISINDO.

Struktur folder input yang diharapkan:
    data/raw/bisindo/
        A/
            img_001.jpg
            ...
        B/
            ...
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.hand_tracker import HandTracker
from src.landmarks import TWO_HAND_DIM, extract_two_hand_features

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def extract_dataset(input_dir: Path, output_npz: Path, output_csv: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    if not input_dir.exists():
        raise FileNotFoundError(f"Folder dataset tidak ditemukan: {input_dir}")

    class_dirs = sorted([d for d in input_dir.iterdir() if d.is_dir()])
    if not class_dirs:
        raise ValueError(f"Tidak ada subfolder kelas di dalam {input_dir}")

    tracker = HandTracker(static_image_mode=True, max_num_hands=2, min_detection_confidence=0.5)
    features_list: list[np.ndarray] = []
    labels_list: list[str] = []
    skipped = 0

    try:
        for class_dir in class_dirs:
            label = class_dir.name.strip().upper()
            images = sorted(
                p for p in class_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            extracted_in_class = 0
            for img_path in images:
                img_bgr = cv2.imread(str(img_path))
                if img_bgr is None:
                    skipped += 1
                    continue
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                hands = tracker.detect_rgb(img_rgb)
                if not hands:
                    skipped += 1
                    continue
                feat = extract_two_hand_features(hands)
                features_list.append(feat)
                labels_list.append(label)
                extracted_in_class += 1
            print(f"[{label}] terekstrak: {extracted_in_class}/{len(images)} gambar")
    finally:
        tracker.close()

    if not features_list:
        raise RuntimeError("Tidak ada landmark tangan yang berhasil diekstrak dari dataset.")

    X = np.vstack(features_list).astype(np.float32)
    y = np.array(labels_list)

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_npz, X=X, y=y)
    print(f"Selesai! Total sampel: {len(y)} (dilewati: {skipped}). Disimpan ke {output_npz}")

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        header = ["label"] + [f"f_{i}" for i in range(TWO_HAND_DIM)]
        with output_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for lbl, row in zip(y, X):
                writer.writerow([lbl, *row.tolist()])
        print(f"Salinan CSV disimpan ke {output_csv}")

    return X, y


def main() -> None:
    parser = argparse.ArgumentParser(description="Ekstraksi MediaPipe Hand Landmarks dari dataset gambar.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Folder dataset gambar per kelas.")
    parser.add_argument("--output", type=Path, default=Path("data/landmarks.npz"), help="Path output .npz.")
    parser.add_argument("--csv", type=Path, default=None, help="Opsional: path output .csv.")
    args = parser.parse_args()
    extract_dataset(args.input_dir, args.output, args.csv)


if __name__ == "__main__":
    main()
