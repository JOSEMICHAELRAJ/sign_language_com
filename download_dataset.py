"""
download_dataset.py
───────────────────
Downloads the Sign Language MNIST dataset from a public GitHub mirror
(no Kaggle account needed) and saves it as:

    data/sign_mnist_train.csv
    data/sign_mnist_test.csv

Then immediately kicks off training via train_model.py, saving the model to:

    artifacts/sign_language_cnn.keras

Usage
─────
    python download_dataset.py              # download + train
    python download_dataset.py --no-train  # download only
    python download_dataset.py --epochs 20 # fewer epochs (faster, less accurate)
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

# Public mirror hosted on GitHub (stayhungry07's reupload, widely used in tutorials)
TRAIN_URL = (
    "https://raw.githubusercontent.com/dataprofessor/sign-language-mnist/"
    "master/sign_mnist_train.csv"
)
TEST_URL = (
    "https://raw.githubusercontent.com/dataprofessor/sign-language-mnist/"
    "master/sign_mnist_test.csv"
)

DATA_DIR      = Path(__file__).parent / "data"
ARTIFACTS_DIR = Path(__file__).parent / "artifacts"


def download(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"  [skip] already exists: {dest.name}")
        return
    print(f"  Downloading {dest.name}  …", end=" ", flush=True)
    try:
        urllib.request.urlretrieve(url, dest)
        size_mb = dest.stat().st_size / 1_048_576
        print(f"done ({size_mb:.1f} MB)")
    except Exception as exc:
        print(f"FAILED: {exc}")
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Sign MNIST and optionally train.")
    parser.add_argument("--no-train", action="store_true", help="Skip training after download.")
    parser.add_argument("--epochs",   type=int, default=30, help="Training epochs (default 30).")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size (default 64).")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print("\n=== Sign Language MNIST — dataset download ===")
    download(TRAIN_URL, DATA_DIR / "sign_mnist_train.csv")
    download(TEST_URL,  DATA_DIR / "sign_mnist_test.csv")
    print("Dataset ready.\n")

    if args.no_train:
        print("Skipping training (--no-train). Run train_model.py manually when ready.")
        return

    train_script = Path(__file__).parent / "train_model.py"
    cmd = [
        sys.executable,
        str(train_script),
        "--data_dir",   str(DATA_DIR),
        "--out_dir",    str(ARTIFACTS_DIR),
        "--epochs",     str(args.epochs),
        "--batch_size", str(args.batch_size),
    ]
    print("=== Starting training ===")
    print("Command:", " ".join(cmd))
    print()
    result = subprocess.run(cmd, cwd=str(Path(__file__).parent))

    if result.returncode == 0:
        model_path = ARTIFACTS_DIR / "sign_language_cnn.keras"
        best_path  = ARTIFACTS_DIR / "best_model.keras"
        print("\n=== Training complete ===")
        if model_path.exists():
            print(f"Final model : {model_path}")
        if best_path.exists():
            print(f"Best model  : {best_path}")
        print(
            "\nNext step — add this to your .env file:\n"
            f"  MODEL_PATH={model_path.resolve()}\n"
        )
    else:
        print(f"\nTraining exited with code {result.returncode}. Check output above.")
        sys.exit(result.returncode)


if __name__ == "__main__":
    main()
