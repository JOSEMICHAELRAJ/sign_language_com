"""
train_landmark_model.py
───────────────────────
Train the landmark-based sign classifier from CSVs recorded with
collect_landmarks.py.

    python train_landmark_model.py --data data/landmarks.csv --out_dir artifacts

Outputs
───────
    artifacts/landmark_model.keras         — the classifier (63 → n_labels)
    artifacts/landmark_model.labels.json   — label order (needed at inference)
    artifacts/landmark_report.txt          — per-label precision / recall

Then in emergency_alert_system/.env:

    LANDMARK_MODEL_PATH=C:/…/sign_language_com/artifacts/landmark_model.keras
    INSTANT_SOS_SIGNS=EMERGENCY          # optional: labels that alert immediately

Training uses light augmentation on the raw landmarks (rotation, scale,
jitter) so the model tolerates natural variation in how a sign is made.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from tensorflow.keras import callbacks, layers, models

from landmark_features import FEATURE_DIM, landmarks_to_features

MIN_SAMPLES_PER_LABEL = 30


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the landmark sign classifier.")
    p.add_argument("--data", nargs="+", default=["data/landmarks.csv"], help="One or more CSVs")
    p.add_argument("--out_dir", default="artifacts")
    p.add_argument("--name", default="landmark_model")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--augment", type=int, default=4, help="Augmented copies per training sample")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load(paths: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    coord_cols = [c for c in df.columns if c[0] in "xyz" and c[1:].isdigit()]
    if len(coord_cols) != FEATURE_DIM:
        raise SystemExit(f"Expected {FEATURE_DIM} coordinate columns, found {len(coord_cols)}")
    # order: x0 y0 z0 x1 …
    ordered = [f"{a}{i}" for i in range(21) for a in "xyz"]
    raw = df[ordered].to_numpy(np.float32).reshape(-1, 21, 3)
    return raw, df["handedness"].to_numpy(), df["label"].astype(str).str.upper().to_numpy()


def augment(raw: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random in-plane rotation (±15°), scale (±10%) and per-joint jitter."""
    out = raw.copy()
    wrist = out[:, :1, :2]
    theta = rng.uniform(-np.pi / 12, np.pi / 12, size=(len(out), 1))
    cos, sin = np.cos(theta), np.sin(theta)
    xy = out[:, :, :2] - wrist
    rot = np.stack([xy[..., 0] * cos - xy[..., 1] * sin,
                    xy[..., 0] * sin + xy[..., 1] * cos], axis=-1)
    scale = rng.uniform(0.9, 1.1, size=(len(out), 1, 1))
    out[:, :, :2] = rot * scale + wrist
    out += rng.normal(0, 0.004, size=out.shape).astype(np.float32)
    return out


def featurise(raw: np.ndarray, handed: np.ndarray) -> np.ndarray:
    return np.stack([landmarks_to_features(r, h) for r, h in zip(raw, handed)])


def build_model(n_labels: int) -> tf.keras.Model:
    return models.Sequential([
        layers.Input(shape=(FEATURE_DIM,)),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(n_labels, activation="softmax"),
    ])


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    tf.random.set_seed(args.seed)

    raw, handed, labels = load(args.data)
    uniq, counts = np.unique(labels, return_counts=True)
    print("Samples per label:", dict(zip(uniq, counts)))
    small = [u for u, c in zip(uniq, counts) if c < MIN_SAMPLES_PER_LABEL]
    if small:
        print(f"WARNING: labels with < {MIN_SAMPLES_PER_LABEL} samples will be unreliable: {small}")
    if len(uniq) < 2:
        raise SystemExit("Need at least two labels to train a classifier.")

    label_list = sorted(uniq.tolist())
    y = np.array([label_list.index(l) for l in labels])

    idx_train, idx_val = train_test_split(
        np.arange(len(y)), test_size=0.2, random_state=args.seed, stratify=y,
    )

    # Training set = originals + augmented copies; validation = originals only
    tr_raw = [raw[idx_train]] + [augment(raw[idx_train], rng) for _ in range(args.augment)]
    x_train = featurise(np.concatenate(tr_raw), np.tile(handed[idx_train], args.augment + 1))
    y_train = np.tile(y[idx_train], args.augment + 1)
    x_val = featurise(raw[idx_val], handed[idx_val])
    y_val = y[idx_val]

    model = build_model(len(label_list))
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=[callbacks.EarlyStopping(monitor="val_accuracy", patience=12, restore_best_weights=True)],
        verbose=2,
    )

    pred = np.argmax(model.predict(x_val, verbose=0), axis=1)
    report = classification_report(y_val, pred, labels=range(len(label_list)),
                                   target_names=label_list, zero_division=0)
    print(report)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / f"{args.name}.keras"
    model.save(str(model_path))
    (out_dir / f"{args.name}.labels.json").write_text(json.dumps(label_list), encoding="utf-8")
    (out_dir / f"{args.name.replace('_model', '')}_report.txt").write_text(report, encoding="utf-8")
    print(f"Saved {model_path} and labels ({len(label_list)}: {', '.join(label_list)})")
    print(f"Set LANDMARK_MODEL_PATH={model_path.resolve().as_posix()} in emergency_alert_system/.env")


if __name__ == "__main__":
    main()
