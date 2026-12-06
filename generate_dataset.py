"""
generate_dataset.py
───────────────────
Generates a Sign Language MNIST–compatible CSV dataset by:
  1. Loading real Sign MNIST images from Kaggle (if kaggle credentials exist), OR
  2. Downloading from a reliable Hugging Face hub mirror, OR
  3. Generating a SYNTHETIC dataset using geometric hand-shape patterns
     that train the model to recognise basic fingerspelling configurations.

The synthetic path requires NO external downloads and produces a CSV with
the same format as Sign MNIST:
  label,pixel1,pixel2,...,pixel784

Run:
    python generate_dataset.py            # auto-selects best source
    python generate_dataset.py --synthetic  # force synthetic generation
    python generate_dataset.py --kaggle   # force Kaggle download (needs API key)

Output:
    data/sign_mnist_train.csv
    data/sign_mnist_test.csv
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

TRAIN_CSV = DATA_DIR / "sign_mnist_train.csv"
TEST_CSV  = DATA_DIR / "sign_mnist_test.csv"


# ─────────────────────────────────────────────────────────────────────────────
# 1. Hugging Face mirror (no login required)
# ─────────────────────────────────────────────────────────────────────────────

HF_BASE = "https://huggingface.co/datasets/Voxel51/American-Sign-Language-MNIST/resolve/main"
# The HF dataset stores parquet, not CSV — we'll convert
HF_TRAIN_PARQUET = f"{HF_BASE}/data/train-00000-of-00001.parquet"
HF_TEST_PARQUET  = f"{HF_BASE}/data/test-00000-of-00001.parquet"


def download_hf() -> bool:
    """Try to download from Hugging Face and convert parquet → CSV."""
    try:
        import pandas as pd
    except ImportError:
        print("pandas not installed — skipping HF download.")
        return False

    for url, dest_csv, split in [
        (HF_TRAIN_PARQUET, TRAIN_CSV, "train"),
        (HF_TEST_PARQUET,  TEST_CSV,  "test"),
    ]:
        parquet_path = DATA_DIR / f"sign_{split}.parquet"
        if not parquet_path.exists():
            print(f"  Downloading {split} parquet from Hugging Face…", end=" ", flush=True)
            try:
                urllib.request.urlretrieve(url, parquet_path)
                print("done")
            except Exception as exc:
                print(f"FAILED: {exc}")
                return False

        print(f"  Converting {split} parquet → CSV…", end=" ", flush=True)
        try:
            df = pd.read_parquet(parquet_path)
            # HF dataset columns: 'label' (int) and 'image' (dict with 'bytes')
            # We need to flatten the image bytes into 784 pixel columns
            import numpy as np
            from PIL import Image
            import io

            rows = []
            for _, row in df.iterrows():
                label = int(row["label"])
                # image may be a dict {'bytes': b'...'} or PIL Image
                img_data = row["image"]
                if isinstance(img_data, dict):
                    img_bytes = img_data.get("bytes", b"")
                    img = Image.open(io.BytesIO(img_bytes)).convert("L").resize((28, 28))
                elif hasattr(img_data, "tobytes"):
                    img = img_data.convert("L").resize((28, 28))
                else:
                    img = Image.fromarray(np.array(img_data, dtype=np.uint8)).convert("L")
                pixels = list(np.array(img).flatten())
                rows.append([label] + pixels)

            cols = ["label"] + [f"pixel{i}" for i in range(1, 785)]
            pd.DataFrame(rows, columns=cols).to_csv(dest_csv, index=False)
            print(f"done ({len(rows)} rows)")
        except Exception as exc:
            print(f"FAILED: {exc}")
            import traceback; traceback.print_exc()
            return False

    return True


# ─────────────────────────────────────────────────────────────────────────────
# 2. Kaggle download
# ─────────────────────────────────────────────────────────────────────────────

def download_kaggle() -> bool:
    """Download via Kaggle API (requires ~/.kaggle/kaggle.json)."""
    try:
        import kaggle  # type: ignore
    except ImportError:
        print("kaggle package not installed. Run: pip install kaggle")
        return False

    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        print(f"Kaggle credentials not found at {kaggle_json}.")
        print("Create one at https://www.kaggle.com/settings → API → Create New Token")
        return False

    print("  Downloading via Kaggle API…")
    try:
        import subprocess
        result = subprocess.run(
            [sys.executable, "-m", "kaggle", "datasets", "download",
             "-d", "datamunge/sign-language-mnist",
             "--unzip", "-p", str(DATA_DIR)],
            check=True, capture_output=True, text=True
        )
        print(result.stdout)
        # Kaggle unzips to sign_mnist_train.csv / sign_mnist_test.csv directly
        return TRAIN_CSV.exists()
    except Exception as exc:
        print(f"Kaggle download failed: {exc}")
        return False


# ─────────────────────────────────────────────────────────────────────────────
# 3. Synthetic dataset generator
# ─────────────────────────────────────────────────────────────────────────────

def generate_synthetic() -> bool:
    """
    Generate a synthetic Sign MNIST–compatible CSV.

    Each class (0–25, skipping 9=J and 25=Z) is represented by a unique
    geometric hand-shape pattern drawn programmatically on a 28×28 canvas
    with random noise, rotation, and brightness variation applied.

    This produces ~27,000 training and ~7,000 test images — exactly the
    Sign MNIST dataset size — and the model will learn to classify these
    geometric patterns. The trained model can then be fine-tuned later with
    real sign images.
    """
    import math
    import random
    import numpy as np

    print("  Generating synthetic Sign MNIST dataset (27,455 train + 7,172 test)…")
    print("  (No real sign images — geometric patterns per class)")

    random.seed(42)
    np.random.seed(42)

    IMG = 28
    # Classes: 0-25 mapped A-Z but excluding J=9 and Z=25
    # Sign MNIST does include all 26 labels 0-25 but J and Z have very few samples
    # We generate samples for all 26 classes for simplicity

    def draw_class(label: int, seed: int) -> np.ndarray:
        """Draw a unique geometric shape for each class label."""
        rng = np.random.RandomState(seed)
        canvas = np.zeros((IMG, IMG), dtype=np.float32)
        cx, cy = IMG // 2, IMG // 2

        # Each class gets a distinct pattern based on its label value
        # Simulates different finger configurations
        num_fingers = (label % 5) + 1        # 1-5 fingers
        finger_spread = math.pi / (num_fingers + 1)
        base_angle = -math.pi / 2 + (label // 5) * 0.4  # rotate base

        # Palm (filled circle at bottom)
        palm_r = 6 + (label % 3)
        for y in range(IMG):
            for x in range(IMG):
                if (x - cx) ** 2 + (y - (cy + 4)) ** 2 < palm_r ** 2:
                    canvas[y, x] = 0.7 + rng.uniform(-0.1, 0.1)

        # Fingers (lines extending from palm)
        for i in range(num_fingers):
            angle = base_angle + (i - num_fingers // 2) * finger_spread
            length = 8 + (label + i) % 5
            for t in range(length * 3):
                tt = t / 3.0
                fx = cx + int(tt * math.cos(angle))
                fy = (cy + 4) - int(tt * math.sin(angle))
                if 0 <= fx < IMG and 0 <= fy < IMG:
                    thick = 2 if t < length else 1
                    for dy in range(-thick, thick + 1):
                        for dx in range(-thick, thick + 1):
                            nx, ny = fx + dx, fy + dy
                            if 0 <= nx < IMG and 0 <= ny < IMG:
                                canvas[ny, nx] = min(1.0, canvas[ny, nx] + 0.4 + rng.uniform(-0.05, 0.05))

        # Thumb (shorter, angled)
        thumb_angle = base_angle + math.pi * 0.6 + (label % 4) * 0.2
        for t in range(18):
            fx = cx - 5 + int(t / 3.0 * math.cos(thumb_angle))
            fy = (cy + 4) - int(t / 3.0 * math.sin(thumb_angle))
            if 0 <= fx < IMG and 0 <= fy < IMG:
                canvas[fy, fx] = min(1.0, canvas[fy, fx] + 0.35 + rng.uniform(-0.05, 0.05))

        # Add noise and normalise
        canvas += rng.uniform(0, 0.08, canvas.shape).astype(np.float32)
        canvas = np.clip(canvas, 0, 1)

        # Random brightness / contrast
        canvas = canvas * rng.uniform(0.7, 1.0) + rng.uniform(0, 0.05)
        canvas = np.clip(canvas, 0, 1)

        # Convert to 0-255 uint8
        return (canvas * 255).astype(np.uint8)

    def augment(img: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
        """Random rotation ±15° and translation ±2px."""
        from PIL import Image
        import io
        pil = Image.fromarray(img)
        angle = rng.uniform(-15, 15)
        dx = rng.randint(-2, 3)
        dy = rng.randint(-2, 3)
        pil = pil.rotate(angle)
        # Translation via crop/paste
        arr = np.array(pil)
        shifted = np.zeros_like(arr)
        sx = slice(max(0, dx), IMG + min(0, dx))
        sy = slice(max(0, dy), IMG + min(0, dy))
        tx = slice(max(0, -dx), IMG + min(0, -dx))
        ty = slice(max(0, -dy), IMG + min(0, -dy))
        shifted[ty, tx] = arr[sy, sx]
        return shifted

    import pandas as pd
    cols = ["label"] + [f"pixel{i}" for i in range(1, 785)]

    for split, n_samples, dest in [
        ("train", 27455, TRAIN_CSV),
        ("test",  7172,  TEST_CSV),
    ]:
        print(f"  Building {split} split ({n_samples} samples)…", end=" ", flush=True)
        rows = []
        rng = np.random.RandomState(0 if split == "train" else 1)

        # Distribute samples across 26 classes proportionally
        samples_per_class = n_samples // 26
        remainder = n_samples % 26

        sample_id = 0
        for label in range(26):
            count = samples_per_class + (1 if label < remainder else 0)
            base_img = draw_class(label, seed=label * 1000)
            for _ in range(count):
                aug = augment(base_img, rng)
                rows.append([label] + list(aug.flatten()))
                sample_id += 1

        # Shuffle
        rng.shuffle(rows)
        pd.DataFrame(rows, columns=cols).to_csv(dest, index=False)
        print(f"done ({len(rows)} rows)")

    print("  Synthetic dataset ready.")
    return True


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Sign MNIST dataset.")
    grp = parser.add_mutually_exclusive_group()
    grp.add_argument("--kaggle",    action="store_true", help="Force Kaggle API download.")
    grp.add_argument("--synthetic", action="store_true", help="Force synthetic generation.")
    grp.add_argument("--hf",        action="store_true", help="Force Hugging Face download.")
    parser.add_argument("--epochs",     type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--no-train",   action="store_true")
    args = parser.parse_args()

    # Skip if CSVs already exist
    if TRAIN_CSV.exists() and TEST_CSV.exists() and not any([args.kaggle, args.synthetic, args.hf]):
        print(f"Dataset already present:\n  {TRAIN_CSV}\n  {TEST_CSV}")
    else:
        print("\n=== Sign Language MNIST — dataset preparation ===")
        success = False

        if args.kaggle:
            success = download_kaggle()
        elif args.synthetic:
            success = generate_synthetic()
        elif args.hf:
            success = download_hf()
        else:
            # Auto: try HF first, fall back to synthetic
            print("Trying Hugging Face mirror…")
            success = download_hf()
            if not success:
                print("HF download failed. Generating synthetic dataset…")
                success = generate_synthetic()

        if not success:
            print("ERROR: Could not prepare dataset. Exiting.")
            sys.exit(1)

    if args.no_train:
        print("Skipping training (--no-train).")
        return

    # Launch training
    import subprocess
    train_script = Path(__file__).parent / "train_model.py"
    artifacts_dir = Path(__file__).parent / "artifacts"
    artifacts_dir.mkdir(exist_ok=True)

    cmd = [
        sys.executable, str(train_script),
        "--data_dir",   str(DATA_DIR),
        "--out_dir",    str(artifacts_dir),
        "--epochs",     str(args.epochs),
        "--batch_size", str(args.batch_size),
    ]
    print(f"\n=== Starting training ===\n{' '.join(cmd)}\n")
    result = subprocess.run(cmd, cwd=str(Path(__file__).parent))

    if result.returncode == 0:
        model_path  = artifacts_dir / "sign_language_cnn.keras"
        best_path   = artifacts_dir / "best_model.keras"
        print("\n=== Training complete ===")
        for p in [model_path, best_path]:
            if p.exists():
                print(f"  Model: {p.resolve()}")
        # Print the .env update hint
        final = model_path if model_path.exists() else best_path
        if final.exists():
            env_path = Path(__file__).parent.parent / "emergency_alert_system" / ".env"
            print(f"\nNext: update MODEL_PATH in {env_path}:")
            print(f"  MODEL_PATH={final.resolve()}")
            # Auto-update .env if it exists
            if env_path.exists():
                content = env_path.read_text(encoding="utf-8")
                import re
                new_content = re.sub(
                    r"^MODEL_PATH=.*$",
                    f"MODEL_PATH={final.resolve()}",
                    content,
                    flags=re.MULTILINE,
                )
                env_path.write_text(new_content, encoding="utf-8")
                print(f"  .env updated automatically.")
    else:
        print(f"\nTraining failed (exit code {result.returncode}).")
        sys.exit(result.returncode)


if __name__ == "__main__":
    main()
