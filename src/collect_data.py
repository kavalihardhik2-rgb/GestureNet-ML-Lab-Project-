"""Collect custom hand-gesture training images from the webcam.

Uses the exact same green ROI box and preprocessing as webcam_demo.py, and
saves each captured hand as a 100x100 JPG in data/custom/<digit>/.

Controls:
  0-9 - save current processed hand image to data/custom/<digit>/
  m   - toggle classifying/saving unflipped (default) vs. flipped ROI
  q   - quit

Usage:  python collect_data.py
"""
from datetime import datetime

import cv2
import numpy as np

from config import CUSTOM_DATA_DIR, NUM_CLASSES
from preprocess import BG_GREY, preprocess_hand

BOX = 300
SAVE_SIZE = 100
DEBUG_SIZE = 256
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def count_existing():
    """Return a list of existing image counts per class 0-9 in data/custom/."""
    counts = [0] * NUM_CLASSES
    if not CUSTOM_DATA_DIR.exists():
        return counts
    for d in range(NUM_CLASSES):
        class_dir = CUSTOM_DATA_DIR / str(d)
        if class_dir.is_dir():
            counts[d] = sum(1 for f in class_dir.iterdir() if f.suffix.lower() in IMAGE_EXTS)
    return counts


def make_debug_view(processed_rgb):
    """Build an enlarged BGR image for the 'What the model sees' window."""
    if processed_rgb is None:
        blank = np.full((DEBUG_SIZE, DEBUG_SIZE, 3), BG_GREY, dtype=np.uint8)
        cv2.putText(blank, "No hand", (65, DEBUG_SIZE // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (80, 80, 80), 2)
        return blank
    bgr = cv2.cvtColor(processed_rgb, cv2.COLOR_RGB2BGR)
    return cv2.resize(bgr, (DEBUG_SIZE, DEBUG_SIZE), interpolation=cv2.INTER_NEAREST)


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Could not open webcam.")

    counts = count_existing()
    mirror_roi = False
    feedback = "Press 0-9 to save, q to quit"

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        disp = cv2.flip(frame, 1)
        h, w = disp.shape[:2]
        box = min(BOX, h - 20, w - 20)
        x0, y0 = w - box - 40, (h - box) // 2

        if mirror_roi:
            roi = disp[y0:y0 + box, x0:x0 + box]
        else:
            raw_x0 = w - x0 - box
            roi = frame[y0:y0 + box, raw_x0:raw_x0 + box]

        processed_rgb = preprocess_hand(roi, output_size=SAVE_SIZE)
        cv2.imshow("What the model sees", make_debug_view(processed_rgb))

        cv2.rectangle(disp, (x0, y0), (x0 + box, y0 + box), (0, 200, 0), 2)
        cv2.putText(disp, feedback, (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 200, 0), 2)

        # Show per-class counts in two compact rows
        row1 = "  ".join(f"{d}:{counts[d]}" for d in range(5))
        row2 = "  ".join(f"{d}:{counts[d]}" for d in range(5, 10))
        cv2.putText(disp, row1, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(disp, row2, (20, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        mode_label = "Flipped" if mirror_roi else "Unflipped"
        cv2.putText(disp, f"Mode: {mode_label} (m) | Total custom: {sum(counts)}",
                    (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow("GestureNet - Collect Custom Data", disp)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("m"):
            mirror_roi = not mirror_roi
        elif ord("0") <= key <= ord("9"):
            digit = key - ord("0")
            if processed_rgb is None:
                feedback = "No hand detected - nothing saved"
            else:
                out_dir = CUSTOM_DATA_DIR / str(digit)
                out_dir.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                out_path = out_dir / f"{stamp}.jpg"
                cv2.imwrite(str(out_path), cv2.cvtColor(processed_rgb, cv2.COLOR_RGB2BGR))
                counts[digit] += 1
                feedback = f"Saved class {digit} ({counts[digit]} total)"

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
