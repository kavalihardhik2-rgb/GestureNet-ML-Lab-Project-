"""The seven classical ML algorithms compared in GestureNet, each with its search grid.

Every model is wrapped in the same pipeline:
    StandardScaler -> PCA (95% variance) -> classifier
so scaling and PCA are fitted inside each cross-validation fold (no data leakage).
"""
import os
import warnings

from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from config import PCA_VARIANCE, SEED

# newer scikit-learn warns that SVC(probability=True) will change in future; harmless here
warnings.filterwarnings("ignore", category=FutureWarning)
os.environ.setdefault("PYTHONWARNINGS", "ignore::FutureWarning")  # also for parallel workers


def make_pipeline(clf):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=PCA_VARIANCE, svd_solver="full", random_state=SEED)),
        ("clf", clf),
    ])


# name -> (estimator, hyperparameter grid searched with GridSearchCV)
MODELS = {
    "Gaussian Naive Bayes": (
        GaussianNB(),
        {"clf__var_smoothing": [1e-9, 1e-6, 1e-3]}),
    "K-Nearest Neighbours": (
        KNeighborsClassifier(),
        {"clf__n_neighbors": [1, 3, 5, 7, 9], "clf__weights": ["uniform", "distance"]}),
    "Decision Tree": (
        DecisionTreeClassifier(random_state=SEED),
        {"clf__max_depth": [10, 20, None], "clf__min_samples_leaf": [1, 3, 5],
         "clf__criterion": ["gini", "entropy"]}),
    "Random Forest": (
        RandomForestClassifier(random_state=SEED, n_jobs=-1),
        {"clf__n_estimators": [200, 500], "clf__max_features": ["sqrt", "log2"]}),
    "Logistic Regression": (
        LogisticRegression(max_iter=5000, random_state=SEED),
        {"clf__C": [0.0001, 0.001, 0.01, 0.1, 1]}),
    "SVM (RBF kernel)": (
        SVC(kernel="rbf", probability=True, random_state=SEED),
        {"clf__C": [1, 10, 100], "clf__gamma": ["scale", 1e-3, 1e-4, 3e-5]}),
    "XGBoost": (
        XGBClassifier(n_estimators=200, tree_method="hist", random_state=SEED,
                      n_jobs=-1, verbosity=0),
        {"clf__max_depth": [3, 6], "clf__learning_rate": [0.3]}),
}
