# GestureNet: Hand Gesture Classification for Human–Computer Interaction

Machine Learning Lab Project · Domain: Image Classification

GestureNet recognises 10 static hand gestures from images using **classical
Machine Learning algorithms**. Hand-crafted features (HOG, LBP, colour
histograms and Hu moments) are extracted from each image and reduced with PCA.
Seven ML algorithms are then tuned with GridSearchCV and 5-fold
cross-validation, and the best models are combined in a soft-voting ensemble.
Each recognised gesture is mapped to a computer command (play, pause, scroll,
volume and so on), so the classifier works as a touch-free interface.

No deep learning is used. The whole pipeline is built with scikit-learn,
scikit-image and XGBoost.

## 1. Dataset

**Sign Language Digits Dataset** (Turkey Ankara Ayrancı Anadolu High School;
project leads Zeynep Dikle and Arda Mavi)

- Source: https://github.com/ardamavi/Sign-Language-Digits-Dataset
- License: Apache 2.0
- 2,062 RGB images at 100 × 100 px; 10 classes (hand signs for digits 0–9); about 205 images per class
- 218 participants contributed 10 images each, taken against a plain background
- Citation: Mavi, A. (2020). *A New Dataset and Proposed Convolutional Neural
  Network Architecture for Classification of American Sign Language Digits.*
  arXiv:2011.08927

The dataset is included in `data/`, so the project runs offline.

| Class | Gesture | Mapped HCI command |
|---|---|---|
| 0 | Fist | Pause / Stop |
| 1 | One finger | Select / Click |
| 2 | Two fingers | Scroll up |
| 3 | Three fingers | Scroll down |
| 4 | Four fingers | Volume up |
| 5 | Open palm | Play / Resume |
| 6 | Six | Volume down |
| 7 | Seven | Next track / slide |
| 8 | Eight | Previous track / slide |
| 9 | Nine | Screenshot |

**Data split:** stratified 70 / 15 / 15 split (train 1,442 / validation 310 / test 310)
with a fixed random seed of 42. Hyperparameters are chosen by cross-validation
on the training set, the validation set is used to pick the final model, and
the test set is used only once, for the final scores.


### Dataset preview

| 0 | 1 | 2 | 3 | 4 |
|:-:|:-:|:-:|:-:|:-:|
| <img src="data/Sign-Language-Digits-Dataset/Examples/example_0.JPG" width="100"> | <img src="data/Sign-Language-Digits-Dataset/Examples/example_1.JPG" width="100"> | <img src="data/Sign-Language-Digits-Dataset/Examples/example_2.JPG" width="100"> | <img src="data/Sign-Language-Digits-Dataset/Examples/example_3.JPG" width="100"> | <img src="data/Sign-Language-Digits-Dataset/Examples/example_4.JPG" width="100"> |

| 5 | 6 | 7 | 8 | 9 |
|:-:|:-:|:-:|:-:|:-:|
| <img src="data/Sign-Language-Digits-Dataset/Examples/example_5.JPG" width="100"> | <img src="data/Sign-Language-Digits-Dataset/Examples/example_6.JPG" width="100"> | <img src="data/Sign-Language-Digits-Dataset/Examples/example_7.JPG" width="100"> | <img src="data/Sign-Language-Digits-Dataset/Examples/example_8.JPG" width="100"> | <img src="data/Sign-Language-Digits-Dataset/Examples/example_9.JPG" width="100"> |

### Gestures and their commands

| Class | Hand sign | Mapped HCI command |
|---|---|---|
| 0 | Fingertips touch the thumb ("O" shape) | Pause / Stop |
| 1 | Index finger up | Select / Click |
| 2 | Index + middle finger ("V") | Scroll up |
| 3 | Thumb + index + middle finger | Scroll down |
| 4 | Four fingers up, thumb folded | Volume up |
| 5 | Open palm, all fingers spread | Play / Resume |
| 6 | Thumb touches the little finger | Volume down |
| 7 | Thumb touches the ring finger | Next track / slide |
| 8 | Thumb touches the middle finger | Previous track / slide |
| 9 | Thumb touches the index finger | Screenshot |

Show your hand the way these example images do when you use the webcam demo.
The command mapping is defined in `src/config.py`; change it to suit your application.

## 2. Methodology

```
Image → Resize 64×64 → Feature extraction (HOG + LBP + Colour + Hu)
      → StandardScaler → PCA (95% variance) → ML classifier → Gesture → Command
```

### 2.1 Feature engineering

| Feature | What it captures | Length |
|---|---|---|
| HOG (Histogram of Oriented Gradients) | Edges and outline of the hand and fingers | 1,764 |
| LBP (Local Binary Patterns, 4×4 grid) | Local texture patterns of skin and folds | 160 |
| HSV colour histogram | Skin colour against the background | 32 |
| Hu moments | Shape of the segmented hand silhouette (rotation- and scale-invariant) | 7 |
| **Total** | | **1,963** |

### 2.2 Dimensionality reduction
Features are standardised, then **PCA** keeps the 417 principal components that
explain 95% of the variance, cutting the dimensions by 79%. Scaling and PCA are
fitted inside every cross-validation fold, so no information leaks from
validation data.

### 2.3 Algorithms and hyperparameter tuning
Each algorithm is tuned with **GridSearchCV using 5-fold stratified cross-validation**:

| Algorithm | Hyperparameters searched | Best setting |
|---|---|---|
| Gaussian Naive Bayes | var_smoothing | 1e-9 |
| K-Nearest Neighbours | k = 1–9, weights | k = 9, uniform |
| Decision Tree | max_depth, min_samples_leaf, criterion | depth 10, leaf 3, entropy |
| Random Forest | n_estimators, max_features | 500 trees, sqrt |
| Logistic Regression | C | 0.001 |
| SVM (RBF kernel) | C, gamma | C = 10, gamma = 1e-4 |
| XGBoost | max_depth, learning_rate | depth 3, lr 0.3 |

### 2.4 Ensemble
A **soft-voting ensemble** averages the predicted probabilities of the three
best models on the validation set: SVM, Logistic Regression and Random Forest.

## 3. Results

### 3.1 Algorithm comparison (held-out test set, 310 images)

| Model | 5-fold CV accuracy | Test accuracy | Test macro F1 |
|---|---|---|---|
| Decision Tree | 52.2% ± 2.3 | 51.3% | 0.515 |
| Gaussian Naive Bayes | 62.3% ± 1.5 | 60.3% | 0.606 |
| Random Forest | 77.7% ± 1.9 | 73.9% | 0.735 |
| XGBoost | 77.5% ± 1.1 | 75.5% | 0.750 |
| K-Nearest Neighbours | 77.2% ± 1.3 | 77.1% | 0.775 |
| Logistic Regression | 86.0% ± 1.6 | 84.8% | 0.849 |
| Soft-Voting Ensemble | – | 90.3% | 0.904 |
| **SVM (RBF kernel), final model** | **90.3% ± 2.0** | **91.3%** | **0.913** |

**The SVM with an RBF kernel is the best model, at 91.3% test accuracy.** It
suits this problem because the PCA features are high-dimensional and the
classes are separated by curved boundaries, which the RBF kernel handles well.
Single decision trees overfit the 417 PCA dimensions. Random Forest and
XGBoost improve on them but still trail the margin-based models. The ensemble
does not beat the SVM alone, because its weaker members pull the average
down.

### 3.2 Feature engineering study (SVM, 5-fold CV)

| Features used | Length | CV accuracy |
|---|---|---|
| Hu moments only | 7 | 14.6% |
| Colour histogram only | 32 | 13.7% |
| LBP only | 160 | 71.5% |
| HOG only | 1,764 | 89.2% |
| HOG + LBP | 1,924 | 90.2% |
| All features | 1,963 | 90.3% |

HOG carries most of the information, because gestures differ mainly in finger
shape. LBP adds about 1 point. Colour and Hu moments alone are near chance
(10%), because every class has the same skin colour and similar overall
silhouettes.

### 3.3 Errors
The SVM is perfect or nearly perfect on 0, 1, 5 and 9. Most of its mistakes
are between **6, 7 and 8**: these signs all use three raised fingers and differ
only in which finger touches the thumb.

### 3.4 Figures (`outputs/`)
- `dataset_examples.png`: one image per class
- `hog_visualisation.png`: an image and its HOG features
- `pca_variance.png`: PCA cumulative explained variance
- `feature_study.png`: accuracy by feature group
- `cross_validation.png`: 5-fold CV scores for every algorithm
- `model_comparison.png`: test accuracy for every algorithm
- `confusion_matrix.png`: SVM test confusion matrix
- `sample_predictions.png`: example predictions
- `classification_report.txt`, `test_results.json`, `training_results.json`: all numbers

## 4. How to run

```bash
pip install -r requirements.txt
cd src
python data.py               # 1. dataset statistics and split sizes
python extract_features.py   # 2. extract HOG / LBP / colour / Hu features (about 10 s)
python train.py              # 3. GridSearchCV for 7 algorithms + ensemble (about 6 min)
python feature_study.py      # 4. feature ablation and PCA analysis (about 1 min)
python evaluate.py           # 5. test-set metrics and all figures
python predict.py ../data/Sign-Language-Digits-Dataset/Examples/example_3.JPG
python webcam_demo.py        # live demo (needs a webcam), press q to quit
```

Trained models are already saved in `models/`, so steps 3 and 4 are optional.
`evaluate.py`, `predict.py` and `webcam_demo.py` work straight away.

## 5. Project structure

```
GestureNet/
├── data/Sign-Language-Digits-Dataset/   dataset (Apache 2.0)
├── models/                              trained models (.joblib), final_model = SVM
├── outputs/                             features, metrics, figures
├── src/
│   ├── config.py            paths, settings, gesture → command map
│   ├── data.py              loading, preprocessing, stratified split
│   ├── features.py          HOG, LBP, colour histogram, Hu moments
│   ├── extract_features.py  extracts and caches features
│   ├── models.py            7 algorithms + hyperparameter grids
│   ├── train.py             GridSearchCV, ensemble, saving models
│   ├── feature_study.py     feature ablation + PCA analysis
│   ├── evaluate.py          test metrics and figures
│   ├── predict.py           classify a single image
│   └── webcam_demo.py       real-time HCI demo
├── requirements.txt
└── README.md
```

## 6. Limitations and future work

- **Controlled backgrounds.** All images were taken against plain light
  backgrounds, so accuracy drops with cluttered backgrounds or poor lighting.
  Segmenting the hand with skin-colour thresholding before extracting features
  would help.
- **Similar gestures.** Gestures 6, 7 and 8 are easily confused. Features
  focused on fingertip positions, such as contour convexity defects, could
  separate them better.
- **Possible participant overlap.** The file names do not identify
  participants, so the same person can appear in both training and test data.
  Accuracy on completely new users may be lower.
- **Static gestures only.** Dynamic gestures such as swipes would need features
  computed over a sequence of frames.
- **Data augmentation.** Adding rotated and shifted copies of the training
  images improved SVM validation accuracy by about 1 point in our tests. It was
  left out to keep training fast.
