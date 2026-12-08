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
explain 95% of the variance, cutting the dimensions by 79%. Scaling and
