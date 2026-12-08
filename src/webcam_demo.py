"""Real-time HCI demo: classify hand gestures from your webcam with the final ML model.

Hold your hand inside the green box against a plain, light background (the
training images were taken that way). A command only "fires" after the same
gesture is predicted for STABLE_FRAMES frames in a row with confidence >=
CONF_THRESHOLD, which stops it flickering between classes.

Usage:  python webcam_demo.py          (press q to quit)
"""
from collections import deque

import cv2
import joblib
import numpy as np

import models  # noqa: F401  (silences a harmless scikit-learn FutureWarning)
from config import GESTURE_ACTIONS, IMG_SIZE, MODEL_DIR
from features import extract_one

CONF_THRESHOLD = 0.60
STABLE_FRAMES = 10
BOX = 300  # side of the square region of interest, in pixels


def main():
    model = joblib.load(MODEL_DIR / "final_model.joblib")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Could not open webcam.")
    recent = deque(maxlen=STABLE_FRAMES)
    last_fired = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        x0, y0 = w - BOX - 40, (h - BOX) // 2
        roi = frame[y0:y0 + BOX, x0:x0 + BOX]

        rgb = cv2.cvtColor(cv2.resize(roi, (IMG_SIZE, IMG_SIZE)), cv2.COLOR_BGR2RGB)
        feats = extract_one(rgb.astype(np.float32) / 255.0)[None, :]
        probs = model.predict_proba(feats)[0]
        cls, conf = int(probs.argmax()), float(probs.max())
        recent.append(cls if conf >= CONF_THRESHOLD else -1)

        if len(recent) == STABLE_FRAMES and len(set(recent)) == 1 and recent[0] != -1 \
                and cls != last_fired:
            last_fired = cls
            print("COMMAND:", GESTURE_ACTIONS[cls])  # hook real actions in here

        cv2.rectangle(frame, (x0, y0), (x0 + BOX, y0 + BOX), (0, 200, 0), 2)
        cv2.putText(frame, f"Gesture {cls}  {conf:.0%}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 0), 2)
        if last_fired is not None:
            cv2.putText(frame, GESTURE_ACTIONS[last_fired].split("->")[1].strip(),
                        (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 2)
        cv2.imshow("GestureNet (ML) - press q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
