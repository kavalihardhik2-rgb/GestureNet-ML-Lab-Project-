"""Webcam ROI preprocessing so live hand crops match the training dataset.

Training images in Sign-Language-Digits-Dataset are tight, square crops of a
hand against a plain light-grey background. This module segments the hand from
a webcam ROI using classical OpenCV image processing (no deep learning):
  1. YCrCb skin-colour thresholding + morphological opening/closing.
  2. Keep only the largest contour (the hand) and reject tiny noise.
  3. Replace non-hand background pixels with plain light grey (200, 200, 200).
  4. Crop to a square bounding box around the hand with ~15% padding.
  5. Normalise brightness/contrast via CLAHE on the LAB L-channel.
  6. Resize to the requested output size (64x64 for inference, 100x100 for saving).
"""
import cv2
import numpy as np

from config import IMG_SIZE

# Standard YCrCb skin-tone bounds (OpenCV channel order: Y, Cr, Cb)
LOWER_SKIN = np.array([0, 133, 77], dtype=np.uint8)
UPPER_SKIN = np.array([255, 173, 127], dtype=np.uint8)
BG_GREY = 200  # light-grey background value matching the training dataset


def preprocess_hand(roi_bgr, output_size=IMG_SIZE):
    """Segment and normalise the hand inside a BGR ROI.

    Returns an RGB uint8 image of shape (output_size, output_size, 3),
    or None if no hand contour is detected.
    """
    if roi_bgr is None or roi_bgr.size == 0:
        return None

    # 1. Skin segmentation in YCrCb colour space
    ycrcb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, LOWER_SKIN, UPPER_SKIN)

    # Morphological opening removes small background speckles; closing fills holes
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    # 2. Keep only the largest contour (assumed to be the hand)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    min_area = 0.02 * roi_bgr.shape[0] * roi_bgr.shape[1]
    if cv2.contourArea(largest) < min_area:
        return None

    hand_mask = np.zeros_like(mask)
    cv2.drawContours(hand_mask, [largest], -1, 255, thickness=cv2.FILLED)

    # 3. Replace non-skin background with plain light grey (200, 200, 200)
    cleaned = np.full_like(roi_bgr, BG_GREY)
    cleaned[hand_mask == 255] = roi_bgr[hand_mask == 255]

    # 4. Crop to a square bounding box with ~15% padding on each side
    x, y, w, h = cv2.boundingRect(largest)
    cx, cy = x + w // 2, y + h // 2
    half = max(1, int(max(w, h) * 0.5 * 1.30))
    side = 2 * half

    # Place the overlapping ROI region onto a light-grey square canvas so
    # out-of-bounds edges stay light grey and aspect ratio is never distorted
    square = np.full((side, side, 3), BG_GREY, dtype=np.uint8)
    src_x1, src_y1 = max(0, cx - half), max(0, cy - half)
    src_x2, src_y2 = min(cleaned.shape[1], cx + half), min(cleaned.shape[0], cy + half)
    dst_x1, dst_y1 = src_x1 - (cx - half), src_y1 - (cy - half)
    dst_x2, dst_y2 = dst_x1 + (src_x2 - src_x1), dst_y1 + (src_y2 - src_y1)
    square[dst_y1:dst_y2, dst_x1:dst_x2] = cleaned[src_y1:src_y2, src_x1:src_x2]

    # 5. Normalise brightness and contrast with CLAHE on the L channel in LAB
    lab = cv2.cvtColor(square, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_chan = clahe.apply(l_chan)
    normalised_bgr = cv2.cvtColor(cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

    # 6. Resize to target size and convert to RGB
    resized_bgr = cv2.resize(normalised_bgr, (output_size, output_size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
