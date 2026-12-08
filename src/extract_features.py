"""Step 2: extract hand-crafted features for every split and cache them to disk."""
import time

import numpy as np

from config import OUT_DIR
from data import load_dataset, split_dataset
from features import extract_groups


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    X, y = load_dataset()
    splits = dict(zip(["train", "val", "test"], split_dataset(X, y)))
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
