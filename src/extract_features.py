"""Step 2: extract hand-crafted features for every split and cache them to disk.

By default, adds 3 augmented copies of every training image (random rotation,
shift, scale and brightness) to make the classifier more robust to webcam
variations. Validation and test images are never augmented.
"""
import argparse
import time

import cv2
import numpy as np

from config import OUT_DIR, SEED
from data import load_dataset, split_dataset
from features import extract_groups

AUGMENT_COPIES = 3


def augment_image(img, rng):
    """Return one randomly augmented copy of an RGB float32 image in [0, 1]."""
    h, w = img.shape[:2]
    angle = rng.uniform(-12.0, 12.0)
    scale = rng.uniform(0.9, 1.1)
    dx = rng.uniform(-4.0, 4.0)
    dy = rng.uniform(-4.0, 4.0)
    brightness = rng.uniform(0.8, 1.2)

    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    mat[0, 2] += dx
    mat[1, 2] += dy
    aug = cv2.warpAffine(img, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return np.clip(aug * brightness, 0.0, 1.0).astype(np.float32)


def augment_training_set(Xs, ys, copies=AUGMENT_COPIES):
    """Keep all original training images and append `copies` augmented versions."""
    rng = np.random.default_rng(SEED)
    aug_X = [Xs]
    aug_y = [ys]
    for _ in range(copies):
        aug_X.append(np.stack([augment_image(img, rng) for img in Xs]))
        aug_y.append(ys)
    return np.concatenate(aug_X, axis=0), np.concatenate(aug_y, axis=0)


def main():
    parser = argparse.ArgumentParser(description="Extract features for GestureNet.")
    parser.add_argument("--no-augment", action="store_true",
                        help="Disable training data augmentation.")
    args = parser.parse_args()
    augment = not args.no_augment

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    X, y = load_dataset()
    splits = dict(zip(["train", "val", "test"], split_dataset(X, y)))

    if augment:
        Xtr, ytr = splits["train"]
        splits["train"] = augment_training_set(Xtr, ytr)

    arrays = {}
    t = time.time()
    for name, (Xs, ys) in splits.items():
        groups = extract_groups(Xs)
        for g, f in groups.items():
            arrays[f"{name}_{g}"] = f
        arrays[f"{name}_y"] = ys
        print(f"{name:5s}: {len(ys)} images  ->  " +
              ", ".join(f"{g} {f.shape[1]}" for g, f in groups.items()))
    np.savez_compressed(OUT_DIR / "features.npz", **arrays)
    print(f"Saved outputs/features.npz in {time.time() - t:.1f}s")


if __name__ == "__main__":
    main()
