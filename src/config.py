"""Central configuration for GestureNet (Machine Learning edition)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "Sign-Language-Digits-Dataset" / "Dataset"
CUSTOM_DATA_DIR = ROOT / "data" / "custom"
OUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"

IMG_SIZE = 64          # every image is resized to IMG_SIZE x IMG_SIZE
NUM_CLASSES = 10
SEED = 42
VAL_FRAC = 0.15        # held out for model selection checks
TEST_FRAC = 0.15       # held out, used once at the very end
CV_FOLDS = 5           # k-fold cross-validation inside GridSearchCV
PCA_VARIANCE = 0.95    # PCA keeps enough components for 95% of the variance

# Each hand gesture (ASL digit sign) is mapped to a computer command,
# which turns the classifier into a human-computer interface.
GESTURE_ACTIONS = {
    0: "Fist (0)        -> Pause / Stop",
    1: "One (1)         -> Select / Click",
    2: "Two (2)         -> Scroll up",
    3: "Three (3)       -> Scroll down",
    4: "Four (4)        -> Volume up",
    5: "Open palm (5)   -> Play / Resume",
    6: "Six (6)         -> Volume down",
    7: "Seven (7)       -> Next track / slide",
    8: "Eight (8)       -> Previous track / slide",
    9: "Nine (9)        -> Screenshot",
}
