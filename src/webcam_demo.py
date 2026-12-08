"""Real-time HCI demo: classify hand gestures from your webcam with the final ML model.

Hold your hand inside the green box. The ROI is segmented (YCrCb skin mask),
cropped square on a light-grey background, and contrast-normalised (CLAHE) to
match the training images. Predicted probabilities are averaged over the last
10 frames to prevent flickering.

Controls:
  q     - quit
  m     - toggle classifying unflipped (default) vs. flipped ROI
  + / - - increase / decrease confidence threshold (default 50%)

Usage:  python webcam_demo.py
"""
from collections import deque

import cv2
import joblib
import numpy as np

import models  # noqa: F401  (silences a harmless scikit-learn FutureWarning)
from config import GESTURE_ACTIONS, IMG_SIZE, MODEL_DIR
from features import extract_one
from preprocess import BG_GREY, preprocess_hand

DEFAULT_CONF_THRESHOLD = 0.50
STABLE_FRAMES = 10
BOX = 300        # side of the square region of interest, in pixels
DEBUG_SIZE = 256  # display size for the "What the model sees" window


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
    model = joblib.load(MODEL_DIR / "final_model.joblib")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Could not open webcam.")

    prob_history = deque(maxlen=STABLE_FRAMES)
    conf_threshold = DEFAULT_CONF_THRESHOLD
    mirror_classify = False  # False = classify unflipped ROI (matches training data)
    last_fired = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # Flip only for natural mirror-like display; keep unflipped frame for ROI
        disp = cv2.flip(frame, 1)
        h, w = disp.shape[:2]
        box = min(BOX, h - 20, w - 20)
        x0, y0 = w - box - 40, (h - box) // 2

        if mirror_classify:
            roi = disp[y0:y0 + box, x0:x0 + box]
        else:
            # Map the displayed box coordinates back to the unflipped camera frame
            raw_x0 = w - x0 - box
            roi = frame[y0:y0 + box, raw_x0:raw_x0 + box]

        processed_rgb = preprocess_hand(roi, output_size=IMG_SIZE)
        cv2.imshow("What the model sees", make_debug_view(processed_rgb))

        if processed_rgb is None:
            prob_history.clear()
            status_text = "No hand detected"
            status_color = (0, 0, 220)
        else:
            feats = extract_one(processed_rgb.astype(np.float32) / 255.0)[None, :]
            probs = model.predict_proba(feats)[0]
            prob_history.append(probs)

            avg_probs = np.mean(prob_history, axis=0)
            cls = int(avg_probs.argmax())
            conf = float(avg_probs.max())

            if conf >= conf_threshold:
                status_text = f"Gesture {cls}  {conf:.0%}"
                status_color = (0, 200, 0)
                if cls != last_fired:
                    last_fired = cls
                    print("COMMAND:", GESTURE_ACTIONS[cls])  # hook real actions in here
            else:
                status_text = f"Uncertain ({conf:.0%} < {conf_threshold:.0%})"
                status_color = (0, 165, 255)

        cv2.rectangle(disp, (x0, y0), (x0 + box, y0 + box), (0, 200, 0), 2)
        cv2.putText(disp, status_text, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.95, status_color, 2)
        if last_fired is not None:
            cv2.putText(disp, GESTURE_ACTIONS[last_fired].split("->")[1].strip(),
                        (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 165, 255), 2)

        mode_label = "Flipped" if mirror_classify else "Unflipped"
        cv2.putText(disp, f"Mode: {mode_label} (m) | Thresh: {conf_threshold:.0%} (+/-)",
                    (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow("GestureNet (ML) - press q to quit", disp)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("m"):
            mirror_classify = not mirror_classify
            prob_history.clear()
        elif key in (ord("+"), ord("=")):
            conf_threshold = min(0.95, round(conf_threshold + 0.05, 2))
        elif key == ord("-"):
            conf_threshold = max(0.10, round(conf_threshold - 0.05, 2))

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
