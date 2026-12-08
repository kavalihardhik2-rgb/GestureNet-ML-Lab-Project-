"""Loading and splitting the Sign Language Digits hand-gesture dataset."""
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

from config import CUSTOM_DATA_DIR, DATA_DIR, IMG_SIZE, SEED, TEST_FRAC, VAL_FRAC

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def load_image(path, size=IMG_SIZE):
    """Read an image as RGB, resize it and scale pixels to [0, 1]."""
    img = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def _load_folder(root_dir, size):
    """Load all class folders (0-9) from root_dir into lists X, y."""
    X, y = [], []
    for class_dir in sorted(p for p in root_dir.iterdir() if p.is_dir()):
        if not class_dir.name.isdigit():
            continue
        label = int(class_dir.name)
        for f in sorted(class_dir.iterdir()):
            if f.suffix.lower() in IMAGE_EXTS:
                X.append(load_image(f, size))
                y.append(label)
    return X, y


def _count_base_images(data_dir=DATA_DIR):
    """Count images in the base dataset so custom images can be kept train-only."""
    if not data_dir.exists():
        return 0
    return sum(
        1
        for class_dir in data_dir.iterdir()
        if class_dir.is_dir() and class_dir.name.isdigit()
        for f in class_dir.iterdir()
        if f.suffix.lower() in IMAGE_EXTS
    )


def load_dataset(data_dir=DATA_DIR, size=IMG_SIZE, custom_dir=CUSTOM_DATA_DIR):
    """Return X (N, size, size, 3) and y (N,); the label is the folder name 0-9.

    Also appends any user-collected images from data/custom/<class>/ if present.
    """
    X, y = _load_folder(data_dir, size)
    if custom_dir is not None and custom_dir.exists():
        Xc, yc = _load_folder(custom_dir, size)
        X.extend(Xc)
        y.extend(yc)
    return np.stack(X), np.array(y, dtype=np.int64)


def split_dataset(X, y):
    """Stratified 70 / 15 / 15 train / validation / test split with a fixed seed.

    Any custom images appended after the base dataset are placed ONLY in the
    training split so validation and test metrics stay directly comparable.
    """
    n_base = _count_base_images(DATA_DIR)
    has_custom = 0 < n_base < len(X)
    X_base, y_base = (X[:n_base], y[:n_base]) if has_custom else (X, y)

    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X_base, y_base, test_size=TEST_FRAC, stratify=y_base, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=VAL_FRAC / (1 - TEST_FRAC), stratify=y_tmp,
        random_state=SEED)

    if has_custom:
        X_train = np.concatenate([X_train, X[n_base:]], axis=0)
        y_train = np.concatenate([y_train, y[n_base:]], axis=0)
        perm = np.random.default_rng(SEED).permutation(len(X_train))
        X_train, y_train = X_train[perm], y_train[perm]

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


if __name__ == "__main__":
    X, y = load_dataset()
    (Xtr, ytr), (Xva, yva), (Xte, yte) = split_dataset(X, y)
    print(f"Total images: {len(X)}   image shape: {X.shape[1:]}")
    print(f"Train: {len(Xtr)}   Validation: {len(Xva)}   Test: {len(Xte)}")
    print("Images per class:", np.bincount(y).tolist())
