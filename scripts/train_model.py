"""Pelatihan model klasifikasi gestur BISINDO (MLP / RandomForest) dari landmark 126 fitur."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.landmarks import augment_feature_vector


def _augment_training_split(
    X_train: np.ndarray,
    y_train: np.ndarray,
    multiplier: int = 3,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Perbanyak data latih menggunakan mirroring, scaling, dan jitter (khusus split training)."""
    if multiplier <= 0:
        return X_train, y_train

    rng = np.random.default_rng(seed)
    aug_X = [X_train]
    aug_y = [y_train]

    for m in range(multiplier):
        apply_mirror = (m % 2 == 0)
        batch = np.vstack(
            [
                augment_feature_vector(row, rng=rng, apply_mirror=apply_mirror)
                for row in X_train
            ]
        ).astype(np.float32)
        aug_X.append(batch)
        aug_y.append(y_train.copy())

    return np.vstack(aug_X), np.concatenate(aug_y)


def train_and_save_from_arrays(
    X: np.ndarray,
    y: np.ndarray,
    *,
    output_path: Path = Path("models/bisindo_model.joblib"),
    model_type: str = "mlp",
    augment_multiplier: int = 3,
    test_size: float = 0.2,
    seed: int = 42,
) -> dict[str, Any]:
    """Latih model klasifikasi landmark dan simpan artefak ke disk."""
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=str)
    unique_classes, counts = np.unique(y, return_counts=True)
    if len(unique_classes) < 2:
        raise ValueError("Minimal diperlukan 2 kelas berbeda untuk pelatihan.")

    # Split stratified jika setiap kelas punya >= 2 sampel
    can_stratify = bool(np.all(counts >= 2) and len(y) * test_size >= len(unique_classes))
    if len(y) >= 6 and can_stratify:
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=test_size, random_state=seed, stratify=y
        )
    elif len(y) >= 4:
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=test_size, random_state=seed
        )
    else:
        X_train, X_val, y_train, y_val = X, X, y, y

    X_train_aug, y_train_aug = _augment_training_split(
        X_train, y_train, multiplier=augment_multiplier, seed=seed
    )

    kind = model_type.strip().lower()
    if kind in ("rf", "randomforest", "random_forest"):
        clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            random_state=seed,
            n_jobs=-1,
        )
        model_name = "RandomForest"
    elif kind == "mlp":
        clf = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPClassifier(
                        hidden_layer_sizes=(128, 64),
                        activation="relu",
                        max_iter=400,
                        early_stopping=len(y_train_aug) >= 30,
                        random_state=seed,
                    ),
                ),
            ]
        )
        model_name = "MLP"
    else:
        raise ValueError(f"model_type tidak dikenal: {model_type}. Pilih 'mlp' atau 'randomforest'.")

    clf.fit(X_train_aug, y_train_aug)
    y_pred = clf.predict(X_val)

    acc = float(accuracy_score(y_val, y_pred))
    f1_macro = float(f1_score(y_val, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_val, y_pred, labels=unique_classes)
    report = classification_report(y_val, y_pred, zero_division=0)

    artifact = {
        "model": clf,
        "classes": unique_classes.tolist(),
        "model_name": model_name,
        "feature_dim": int(X.shape[1]),
        "metrics": {
            "accuracy": acc,
            "f1_macro": f1_macro,
            "val_samples": int(len(y_val)),
            "train_samples_augmented": int(len(y_train_aug)),
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, output_path)

    return {
        "accuracy": acc,
        "f1_macro": f1_macro,
        "confusion_matrix": cm.tolist(),
        "report": report,
        "classes": unique_classes.tolist(),
        "output_path": str(output_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Latih model klasifikasi BISINDO dari file .npz.")
    parser.add_argument("--data", type=Path, required=True, help="File .npz hasil extract_landmarks.py.")
    parser.add_argument(
        "--model",
        type=str,
        default="mlp",
        choices=["mlp", "randomforest"],
        help="Jenis arsitektur model.",
    )
    parser.add_argument("--augment", type=int, default=3, help="Pengali augmentasi data latih.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/bisindo_model.joblib"),
        help="Path simpan artefak model.",
    )
    args = parser.parse_args()

    data = np.load(args.data, allow_pickle=False)
    X, y = data["X"], data["y"]
    result = train_and_save_from_arrays(
        X,
        y,
        output_path=args.output,
        model_type=args.model,
        augment_multiplier=args.augment,
    )
    print(f"Model tersimpan di: {result['output_path']}")
    print(f"Accuracy : {result['accuracy'] * 100:.2f}%")
    print(f"F1-Macro : {result['f1_macro'] * 100:.2f}%")
    print("\nClassification Report:\n" + result["report"])


if __name__ == "__main__":
    main()
