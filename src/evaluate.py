"""Step 5: final evaluation on the held-out test set, plus all report figures."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score)

import models  # noqa: F401  (silences a harmless scikit-learn FutureWarning)
from config import MODEL_DIR, OUT_DIR
from data import load_dataset, split_dataset
from train import load_split

plt.rcParams.update({"figure.dpi": 130, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
INK, MUTED, BLUE, GREY = "#1f2328", "#6e7781", "#2563eb", "#9ca3af"
FILE_NAMES = {
    "Gaussian Naive Bayes": "gaussian_naive_bayes", "K-Nearest Neighbours": "k-nearest_neighbours",
    "Decision Tree": "decision_tree", "Random Forest": "random_forest",
    "Logistic Regression": "logistic_regression", "SVM (RBF kernel)": "svm",
    "XGBoost": "xgboost", "Soft-Voting Ensemble": "ensemble",
}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT_DIR / name)
    plt.close(fig)


def plot_model_comparison(test):
    names = sorted(test, key=lambda n: test[n]["accuracy"])
    accs = [test[n]["accuracy"] * 100 for n in names]
    best = max(test, key=lambda n: test[n]["accuracy"])
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    bars = ax.barh(names, accs, color=[BLUE if n == best else GREY for n in names], height=0.6)
    for b, a in zip(bars, accs):
        ax.text(b.get_width() + 0.6, b.get_y() + b.get_height() / 2, f"{a:.1f}%",
                va="center", fontsize=9, color=INK)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Test accuracy (%)", color=MUTED)
    ax.set_title("ML algorithms compared on the held-out test set", loc="left",
                 fontweight="bold", color=INK)
    save(fig, "model_comparison.png")


def plot_cv(train_res):
    names = [n for n in train_res if isinstance(train_res[n], dict) and "cv_folds" in train_res[n]]
    names = sorted(names, key=lambda n: train_res[n]["cv_mean"])
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.boxplot([np.array(train_res[n]["cv_folds"]) * 100 for n in names], vert=False, widths=0.5)  # horizontal boxes
    ax.set_yticks(range(1, len(names) + 1), names)
    ax.set_xlabel("5-fold cross-validation accuracy (%)", color=MUTED)
    ax.set_title("Cross-validation scores of the tuned models", loc="left",
                 fontweight="bold", color=INK)
    save(fig, "cross_validation.png")


def plot_confusion(cm, title, name):
    fig, ax = plt.subplots(figsize=(5.4, 4.9))
    ax.imshow(cm, cmap="Blues")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9,
                    color="white" if cm[i, j] > cm.max() / 2 else INK)
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xlabel("Predicted gesture", color=MUTED)
    ax.set_ylabel("True gesture", color=MUTED)
    ax.set_title(title, loc="left", fontweight="bold", color=INK)
    save(fig, name)


def plot_feature_study():
    path = OUT_DIR / "feature_study.json"
    if not path.exists():
        return
    fs = json.loads(path.read_text())
    names = [n for n in fs if not n.startswith("_")]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    accs = [fs[n]["cv_mean"] * 100 for n in names]
    bars = ax.barh(names, accs, xerr=[fs[n]["cv_std"] * 100 for n in names],
                   color=[BLUE if n == "All features" else GREY for n in names], height=0.6)
    for b, a, n in zip(bars, accs, names):
        ax.text(b.get_width() + fs[n]["cv_std"] * 100 + 1.5, b.get_y() + b.get_height() / 2,
                f"{a:.1f}%  ({fs[n]['dims']} features)", va="center", fontsize=8.5, color=INK)
    ax.set_xlim(0, 118)
    ax.set_xlabel("SVM 5-fold CV accuracy (%)", color=MUTED)
    ax.set_title("Feature engineering study: which features matter?", loc="left",
                 fontweight="bold", color=INK)
    save(fig, "feature_study.png")

    pca = fs["_pca"]
    cum = np.array(pca["cumulative_variance"]) * 100
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.plot(np.arange(1, len(cum) + 1), cum, color=BLUE, lw=2)
    ax.axhline(95, color=MUTED, ls="--", lw=1)
    ax.axvline(pca["components_95"], color=MUTED, ls="--", lw=1)
    ax.text(pca["components_95"] + 8, 60,
            f"{pca['components_95']} components\nkeep 95% variance\n(from {pca['original_dims']} features)",
            fontsize=9, color=INK)
    ax.set_xlabel("Number of principal components", color=MUTED)
    ax.set_ylabel("Cumulative variance (%)", color=MUTED)
    ax.set_title("PCA dimensionality reduction", loc="left", fontweight="bold", color=INK)
    ax.grid(alpha=0.25)
    save(fig, "pca_variance.png")


def plot_samples(X, y, pred, n=12):
    idx = np.random.default_rng(0).choice(len(X), n, replace=False)
    fig, axes = plt.subplots(2, n // 2, figsize=(12, 4.4))
    for ax, i in zip(axes.ravel(), idx):
        ax.imshow(X[i]); ax.axis("off")
        ax.set_title(f"true {y[i]} / pred {pred[i]}", fontsize=9,
                     color="#15803d" if pred[i] == y[i] else "#b91c1c")
    fig.suptitle("Sample test predictions (final model)", x=0.02, ha="left",
                 fontweight="bold", color=INK)
    save(fig, "sample_predictions.png")


def plot_dataset_examples(X, y):
    fig, axes = plt.subplots(1, 10, figsize=(13, 1.9))
    for c, ax in enumerate(axes):
        ax.imshow(X[np.where(y == c)[0][0]]); ax.axis("off")
        ax.set_title(f"class {c}", fontsize=9, color=INK)
    save(fig, "dataset_examples.png")


def plot_hog_example(X):
    from skimage.color import rgb2gray
    from skimage.feature import hog
    gray = rgb2gray(X[0])
    _, vis = hog(gray, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                 visualize=True)
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.8))
    for ax, im, t in zip(axes, [X[0], gray, vis], ["Original", "Grayscale", "HOG features"]):
        ax.imshow(im, cmap=None if im.ndim == 3 else "gray"); ax.axis("off")
        ax.set_title(t, fontsize=10, color=INK)
    save(fig, "hog_visualisation.png")


def main():
    npz = np.load(OUT_DIR / "features.npz")
    Xte_f, yte = load_split(npz, "test")
    train_res = json.loads((OUT_DIR / "training_results.json").read_text())
    final_name = train_res["_final_model"]

    test, lines = {}, []
    for name, fname in FILE_NAMES.items():
        model = joblib.load(MODEL_DIR / f"{fname}.joblib")
        pred = model.predict(Xte_f)
        test[name] = {
            "accuracy": round(float(accuracy_score(yte, pred)), 4),
            "precision": round(float(precision_score(yte, pred, average="macro")), 4),
            "recall": round(float(recall_score(yte, pred, average="macro")), 4),
            "macro_f1": round(float(f1_score(yte, pred, average="macro")), 4),
        }
        lines.append(f"{name:22s} acc {test[name]['accuracy']:.4f}  "
                     f"F1 {test[name]['macro_f1']:.4f}")
        if name == final_name:
            final_pred = pred
    print("\n".join(lines))

    cm = confusion_matrix(yte, final_pred)
    report = classification_report(yte, final_pred, digits=4,
                                   target_names=[f"gesture_{i}" for i in range(10)])
    print(f"\nFinal model: {final_name}\n{report}")
    (OUT_DIR / "classification_report.txt").write_text(
        "Test-set results for all models\n" + "\n".join(lines) +
        f"\n\nFinal model: {final_name}\n\n{report}")
    with open(OUT_DIR / "test_results.json", "w") as f:
        json.dump(test, f, indent=2)

    X, y = load_dataset()
    _, _, (Xte, _) = split_dataset(X, y)
    plot_model_comparison(test)
    plot_cv(train_res)
    plot_confusion(cm, f"{final_name} — test confusion matrix", "confusion_matrix.png")
    plot_feature_study()
    plot_samples(Xte, yte, final_pred)
    plot_dataset_examples(X, y)
    plot_hog_example(X)
    print("Figures saved to", OUT_DIR)


if __name__ == "__main__":
    main()
