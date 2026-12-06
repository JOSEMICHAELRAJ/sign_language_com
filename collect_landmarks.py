"""
collect_landmarks.py
────────────────────
Record MediaPipe hand landmarks from the webcam to train the landmark-based
sign classifier (train_landmark_model.py).

Why landmarks instead of pixels?  The 28×28 CNN is trained on clean, cropped
Sign MNIST images and often struggles with real webcam backgrounds, lighting
and skin tones.  21 hand-joint coordinates don't change with any of those, so a
small model trained on them is much more robust — and it can learn signs that
are not letters (e.g. a dedicated "EMERGENCY" sign for INSTANT_SOS_SIGNS).

Usage
─────
    python collect_landmarks.py --out data/landmarks.csv --extra EMERGENCY,NOTHING

Controls (in the camera window)
───────────────────────────────
    a – z        start recording that letter
    1 – 9        start recording the matching --extra label (1 = first, …)
    BACKSPACE    stop the current recording
    ESC          save and quit

Each recording captures --samples frames (default 150) while a hand is
visible.  Vary distance, angle, position and lighting while recording, and
record several sessions on different days for best results.  Record the
"NOTHING" label with relaxed / random hand positions so the model learns
when *no* sign is being made.

The CSV stores raw landmarks (label, handedness, x0,y0,z0 … x20,y20,z20) so
feature normalisation can change later without re-recording.  New rows are
appended to an existing file.
"""

from __future__ import annotations

import argparse
import csv
import time
from collections import Counter
from pathlib import Path

import cv2
import mediapipe as mp


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Record hand landmarks for sign training.")
    p.add_argument("--out", default="data/landmarks.csv", help="CSV to append to")
    p.add_argument("--camera", type=int, default=0, help="Camera index")
    p.add_argument("--samples", type=int, default=150, help="Frames per recording")
    p.add_argument("--extra", default="EMERGENCY,NOTHING",
                   help="Comma-separated non-letter labels, mapped to keys 1-9")
    p.add_argument("--interval", type=float, default=0.06,
                   help="Minimum seconds between saved frames (adds variety)")
    return p.parse_args()


def header() -> list[str]:
    cols = ["label", "handedness"]
    for i in range(21):
        cols += [f"x{i}", f"y{i}", f"z{i}"]
    return cols


def load_counts(path: Path) -> Counter:
    counts: Counter = Counter()
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                counts[row["label"]] += 1
    return counts


def main() -> None:
    args = parse_args()
    extras = [e.strip().upper() for e in args.extra.split(",") if e.strip()][:9]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out.exists()
    counts = load_counts(out)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {args.camera}")

    hands = mp.solutions.hands.Hands(
        static_image_mode=False, max_num_hands=1,
        min_detection_confidence=0.6, min_tracking_confidence=0.5,
    )
    draw = mp.solutions.drawing_utils

    recording: str | None = None
    recorded = 0
    last_saved = 0.0

    print("Keys: a-z letters, " + ", ".join(f"{i + 1}={e}" for i, e in enumerate(extras))
          + ", BACKSPACE stop, ESC quit")

    with out.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(header())

        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.05)
                continue

            # Landmarks are taken from the UNMIRRORED frame — the same frames the
            # emergency system sees — and only the preview is mirrored.
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)
            hand_visible = bool(res.multi_hand_landmarks)

            if hand_visible:
                lm = res.multi_hand_landmarks[0]
                draw.draw_landmarks(frame, lm, mp.solutions.hands.HAND_CONNECTIONS)
                if recording and time.time() - last_saved >= args.interval:
                    handed = res.multi_handedness[0].classification[0].label
                    row = [recording, handed]
                    for p in lm.landmark:
                        row += [f"{p.x:.5f}", f"{p.y:.5f}", f"{p.z:.5f}"]
                    writer.writerow(row)
                    recorded += 1
                    counts[recording] += 1
                    last_saved = time.time()
                    if recorded >= args.samples:
                        print(f"  done: {recording} ({counts[recording]} total)")
                        recording = None
                        f.flush()

            view = cv2.flip(frame, 1)
            h, w = view.shape[:2]
            if recording:
                msg = f"REC {recording}: {recorded}/{args.samples}"
                if not hand_visible:
                    msg += "  (show your hand)"
                color = (0, 0, 255)
            else:
                msg = "Press a letter / number to record, ESC to quit"
                color = (0, 200, 0)
            cv2.rectangle(view, (0, 0), (w, 34), (20, 20, 20), -1)
            cv2.putText(view, msg, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
            summary = " ".join(f"{k}:{v}" for k, v in sorted(counts.items()))
            cv2.putText(view, summary[:90], (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (220, 220, 220), 1, cv2.LINE_AA)
            cv2.imshow("Collect landmarks", view)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:                               # ESC
                break
            if key == 8:                                # BACKSPACE
                if recording:
                    print(f"  stopped: {recording} ({recorded} frames)")
                recording = None
            elif ord("a") <= key <= ord("z"):
                recording, recorded = chr(key).upper(), 0
                print(f"Recording {recording}…")
            elif ord("1") <= key <= ord("9") and key - ord("1") < len(extras):
                recording, recorded = extras[key - ord("1")], 0
                print(f"Recording {recording}…")

    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print(f"Saved to {out}. Samples per label: {dict(sorted(counts.items()))}")


if __name__ == "__main__":
    main()
