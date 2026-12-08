"""Step 4: feature engineering study (ablation).

Which hand-crafted features matter? The tuned SVM pipeline is trained on each
feature group alone and on combinations, and scored with 5-fold cross-validation
on the training set. Also reports how many PCA components are kept.
"""
import json

import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import CV_FOLDS, OUT_DIR, SEED
from models import make_pipeline

FEATURE_SETS = [
    ("Hu moments", ["Hu"]),
    ("Color histogram", ["Color"]),
    ("LBP", ["LBP"]),
    ("HOG", ["HOG"]),
    ("HOG + LBP", ["HOG", "LBP"]),
    ("All features", ["HOG", "LBP", "Color", "Hu"]),
]


def main():
    npz = np.load(OUT_DIR / "features.npz")
    y = npz["train_y"]
    params = json.loads((OUT_DIR / "training_results.json").read_text())["SVM (RBF kernel)"]["best_params"]
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)

    results = {}
    for name, groups in FEATURE_SETS:
        X = np.hstack([npz[f"train_{g}"] for g in groups])
        pipe = make_pipeline(SVC(kernel="rbf", C=params["C"], gamma=params["gamma"]))
        scores = cross_val_score(pipe, X, y, cv=cv, n_jobs=-1)
        results[name] = {"dims": int(X.shape[1]), "cv_mean": round(float(scores.mean()), 4),
                         "cv_std": round(float(scores.std()), 4)}
        print(f"{name:16s} {X.shape[1]:5d} features  CV accuracy {scores.mean():.4f} ± {scores.std():.4f}")

    # PCA: explained variance curve on all features
    X_all = np.hstack([npz[f"train_{g}"] for g in ["HOG", "LBP", "Color", "Hu"]])
    pca = PCA(svd_solver="full").fit(StandardScaler().fit_transform(X_all))
    cum = np.cumsum(pca.explained_variance_ratio_)
    k95 = int(np.searchsorted(cum, 0.95) + 1)
    print(f"PCA: {X_all.shape[1]} features -> {k95} components keep 95% of the variance")
    results["_pca"] = {"original_dims": int(X_all.shape[1]), "components_95": k95,
                       "cumulative_variance": [round(float(v), 4) for v in cum[:600]]}

    with open(OUT_DIR / "feature_study.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
