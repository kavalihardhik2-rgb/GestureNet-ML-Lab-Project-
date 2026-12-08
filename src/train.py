"""Step 3: tune and train the seven ML algorithms, then build a soft-voting ensemble.

For each algorithm, GridSearchCV tries every hyperparameter combination with
5-fold stratified cross-validation on the training set. The best setting is
refitted on the full training set, checked on the validation set and saved.
The three best models (by validation accuracy) are combined into an ensemble.
"""
import json
import time

import joblib
import numpy as np
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from config import CV_FOLDS, MODEL_DIR, OUT_DIR, SEED
from features import FEATURE_FUNCS
from models import MODELS, make_pipeline


def load_split(npz, name):
    X = np.hstack([npz[f"{name}_{g}"] for g in FEATURE_FUNCS])
    return X, npz[f"{name}_y"]


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    npz = np.load(OUT_DIR / "features.npz")
    Xtr, ytr = load_split(npz, "train")
    Xva, yva = load_split(npz, "val")
    print(f"Training features: {Xtr.shape}")

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    results, fitted = {}, {}
    for name, (clf, grid) in MODELS.items():
        t = time.time()
        search = GridSearchCV(make_pipeline(clf), grid, cv=cv, scoring="accuracy",
                              n_jobs=-1, refit=True)
        search.fit(Xtr, ytr)
        best = search.best_estimator_
        i = search.best_index_
        fold_scores = [search.cv_results_[f"split{k}_test_score"][i] for k in range(CV_FOLDS)]
        val_acc = accuracy_score(yva, best.predict(Xva))
        results[name] = {
            "best_params": {k.replace("clf__", ""): v for k, v in search.best_params_.items()},
            "cv_mean": round(float(search.best_score_), 4),
            "cv_std": round(float(np.std(fold_scores)), 4),
            "cv_folds": [round(float(s), 4) for s in fold_scores],
            "val_accuracy": round(float(val_acc), 4),
            "pca_components": int(best.named_steps["pca"].n_components_),
            "tuning_seconds": round(time.time() - t, 1),
        }
        fitted[name] = best
        joblib.dump(best, MODEL_DIR / f"{name.split(' (')[0].replace(' ', '_').lower()}.joblib", compress=3)
        print(f"{name:22s} CV {search.best_score_:.4f} ± {np.std(fold_scores):.4f} | "
              f"val {val_acc:.4f} | {search.best_params_} | {time.time() - t:.0f}s")

    # Ensemble: soft voting over the three best single models on the validation set
    top3 = sorted(results, key=lambda n: results[n]["val_accuracy"], reverse=True)[:3]
    ensemble = VotingClassifier([(n, fitted[n]) for n in top3], voting="soft", n_jobs=1)
    ensemble.fit(Xtr, ytr)
    val_acc = accuracy_score(yva, ensemble.predict(Xva))
    results["Soft-Voting Ensemble"] = {"members": top3, "val_accuracy": round(float(val_acc), 4)}
    joblib.dump(ensemble, MODEL_DIR / "ensemble.joblib", compress=3)
    print(f"Ensemble of {top3}: val {val_acc:.4f}")

    # The final model used by predict.py / webcam_demo.py: best on validation
    final = max(results, key=lambda n: results[n]["val_accuracy"])
    joblib.dump(ensemble if final == "Soft-Voting Ensemble" else fitted[final],
                MODEL_DIR / "final_model.joblib", compress=3)
    results["_final_model"] = final
    print("Final model:", final)

    with open(OUT_DIR / "training_results.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
