"""Hand-crafted feature extraction: the heart of the classical ML pipeline.

Four complementary descriptors are computed from every image:
  HOG        - Histogram of Oriented Gradients: finger edges and hand shape
  LBP        - Local Binary Patterns on a 4x4 grid: local skin/texture patterns
  Color hist - HSV hue/saturation histogram: skin colour vs. background
  Hu moments - 7 shape moments of the segmented hand silhouette (rotation/scale invariant)
"""
import numpy as np
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog, local_binary_pattern
from skimage.filters import threshold_otsu
from skimage.measure import moments_central, moments_hu, moments_normalized

LBP_P, LBP_R, LBP_GRID = 8, 1, 4


def hog_features(gray):
    return hog(gray, orientations=9, pixels_per_cell=(8, 8),
               cells_per_block=(2, 2), block_norm="L2-Hys")


def lbp_features(gray):
    lbp = local_binary_pattern((gray * 255).astype(np.uint8), LBP_P, LBP_R, "uniform")
    n_bins = LBP_P + 2
    h, w = lbp.shape
    gh, gw = h // LBP_GRID, w // LBP_GRID
    feats = []
    for i in range(LBP_GRID):
        for j in range(LBP_GRID):
            cell = lbp[i * gh:(i + 1) * gh, j * gw:(j + 1) * gw]
            hist, _ = np.histogram(cell, bins=n_bins, range=(0, n_bins), density=True)
            feats.append(hist)
    return np.concatenate(feats)


def color_features(rgb):
    hsv = rgb2hsv(rgb)
    hist, _, _ = np.histogram2d(hsv[..., 0].ravel(), hsv[..., 1].ravel(),
                                bins=(8, 4), range=((0, 1), (0, 1)), density=True)
    return hist.ravel() / (hist.sum() + 1e-8)


def hu_features(gray):
    """Segment the hand with Otsu's threshold, then compute log-scaled Hu moments."""
    try:
        t = threshold_otsu(gray)
    except ValueError:
        t = 0.5
    mask = gray < t  # the hand is darker than the plain light background
    if mask.mean() > 0.5:  # if most of the image is "hand", flip the mask
        mask = ~mask
    mask = mask.astype(np.float64)
    mu = moments_central(mask)
    hu = moments_hu(moments_normalized(mu))
    return -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)


FEATURE_FUNCS = {
    "HOG": lambda rgb, gray: hog_features(gray),
    "LBP": lambda rgb, gray: lbp_features(gray),
    "Color": lambda rgb, gray: color_features(rgb),
    "Hu": lambda rgb, gray: hu_features(gray),
}


def extract_one(rgb, groups=tuple(FEATURE_FUNCS)):
    """Feature vector for one RGB image in [0, 1]."""
    gray = rgb2gray(rgb)
    return np.concatenate([FEATURE_FUNCS[g](rgb, gray) for g in groups])


def extract_groups(X):
    """Return a dict {group name: (N, d) feature matrix} for a batch of images."""
    out = {g: [] for g in FEATURE_FUNCS}
    for rgb in X:
        gray = rgb2gray(rgb)
        for g, fn in FEATURE_FUNCS.items():
            out[g].append(fn(rgb, gray))
    return {g: np.asarray(v, dtype=np.float32) for g, v in out.items()}


def combine(groups_dict, groups=tuple(FEATURE_FUNCS)):
    return np.hstack([groups_dict[g] for g in groups])


if __name__ == "__main__":
    from data import load_dataset
    X, y = load_dataset()
    feats = extract_groups(X[:5])
    for g, f in feats.items():
        print(f"{g:6s} -> {f.shape[1]} features")
    print("Total  ->", combine(feats).shape[1], "features per image")
