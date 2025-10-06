# %%
"""
Lab Task: Facial Expression Classification (FER-2013)
Notebook: LBP+KNN, HOG+LinearSVC (mini-Xception removed)
Authors: Cleaned helper script
Instructions: Put the FER-2013 folder under ./fer2013/versions/1 with train/test subfolders.
Dependencies: numpy, pandas, scikit-image, scikit-learn, opencv-python, joblib, gradio (optional)
"""

# 1. Imports & configuration
import os
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report
from skimage.feature import local_binary_pattern, hog
from skimage import exposure
import cv2
import joblib
from sklearn.utils.class_weight import compute_class_weight

# Paths
MODEL_DIR = './models'
os.makedirs(MODEL_DIR, exist_ok=True)

# 2. Load FER-2013 from image folders (with named labels)
def load_fer2013_from_images(base_folder='./fer2013/versions/1', subset='train', max_samples=None):
    """
    Load images from FER-2013 folder structure:
        base_folder/subset/emotion_name/*.jpg
    Returns X (num,48,48), y (num,)
    """
    import glob
    X, y = [], []
    subset_folder = os.path.join(base_folder, subset.lower())
    # EMOTIONS order used later for display
    EMOTIONS = ['surprise', 'sad', 'neutral', 'happy', 'fear', 'disgust', 'angry']
    label_map = {name.lower(): idx for idx, name in enumerate(EMOTIONS)}
    
    for label_name in os.listdir(subset_folder):
        label_folder = os.path.join(subset_folder, label_name)
        if not os.path.isdir(label_folder):
            continue
        files = glob.glob(os.path.join(label_folder, '*'))
        if max_samples:
            files = files[:max_samples]
        for f in files:
            img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, (48,48))
            X.append(img)
            # label folder names may differ in case or spelling; try lowercased mapping
            lab = label_name.lower()
            if lab in label_map:
                y.append(label_map[lab])
            else:
                # fallback: use index 6 (angry) if unknown
                y.append(label_map.get(lab, 6))
    
    X = np.array(X)
    y = np.array(y)
    return X, y


# 3. Feature extraction: LBP
from skimage.feature import local_binary_pattern

def extract_lbp_features(imgs, P=8, R=1, block_rows=4, block_cols=4):
    """
    imgs: array (N,48,48)
    compute LBP per-image, split into blocks (block_rows x block_cols), compute hist for each block, concatenate
    returns (N, H*blocks) vector
    """
    n = len(imgs)
    H = 256  # full LBP patterns for P=8
    features = []
    for img in imgs:
        lbp_img = local_binary_pattern(img, P, R, method='default').astype(np.uint8)
        # split into blocks
        h, w = lbp_img.shape
        br, bc = block_rows, block_cols
        bh = h // br
        bw = w // bc
        hist_blocks = []
        for r in range(br):
            for c in range(bc):
                block = lbp_img[r*bh:(r+1)*bh, c*bw:(c+1)*bw]
                hist, _ = np.histogram(block.ravel(), bins=H, range=(0, H))
                hist = hist.astype(float)
                hist = hist / (hist.sum() + 1e-6)
                hist_blocks.append(hist)
        feat = np.concatenate(hist_blocks)
        features.append(feat)
    return np.array(features)


# 4. Feature extraction: HOG
from skimage.feature import hog

def extract_hog_features(imgs, pixels_per_cell=(8,8), cells_per_block=(2,2), orientations=9):
    feats = []
    for img in imgs:
        fd = hog(img, orientations=orientations, pixels_per_cell=pixels_per_cell,
                 cells_per_block=cells_per_block, block_norm='L2-Hys', feature_vector=True)
        feats.append(fd)
    return np.array(feats)


# 5. Training pipeline (image folders) - only LBP+KNN and HOG+LinearSVC
def train_all_models(base_folder='./fer2013/versions/1', max_train=None, val_size=0.1, random_state=42):
    """
    Train LBP+KNN and HOG+SVC on images in the FER-2013 folder.
    base_folder: path to folder containing 'train' and 'test' subfolders
    max_train: max number of training images to load (per label folder applied in loader)
    val_size: fraction of training data used as validation
    """
    print('Loading training data from image folders...')
    X, y = load_fer2013_from_images(base_folder, subset='train', max_samples=max_train)

    # Split into training and validation
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=val_size, random_state=random_state, stratify=y
    )

    # --- LBP + KNN ---
    print('Extracting LBP features...')
    Xtr_lbp = extract_lbp_features(X_train, P=8, R=1, block_rows=4, block_cols=4)
    Xval_lbp = extract_lbp_features(X_val, P=8, R=1, block_rows=4, block_cols=4)
    print('Training KNN...')
    knn = KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
    t0 = time.time()
    knn.fit(Xtr_lbp, y_train)
    t_knn = time.time() - t0
    ypred_knn = knn.predict(Xval_lbp)
    acc_knn = accuracy_score(y_val, ypred_knn)
    joblib.dump(knn, os.path.join(MODEL_DIR, 'knn_lbp.joblib'))
    print(f"KNN LBP accuracy (val): {acc_knn:.4f}  train_time_s: {t_knn:.2f}")

    # --- HOG + LinearSVC ---
    print('Extracting HOG features...')
    Xtr_hog = extract_hog_features(X_train)
    Xval_hog = extract_hog_features(X_val)
    print('Training LinearSVC...')
    svc = LinearSVC(max_iter=5000)
    t0 = time.time()
    svc.fit(Xtr_hog, y_train)
    t_svc = time.time() - t0
    ypred_svc = svc.predict(Xval_hog)
    acc_svc = accuracy_score(y_val, ypred_svc)
    joblib.dump(svc, os.path.join(MODEL_DIR, 'svc_hog.joblib'))
    print(f"LinearSVC HOG accuracy (val): {acc_svc:.4f}  train_time_s: {t_svc:.2f}")

    # Return results
    results = {
        'knn': {
            'acc': float(acc_knn),
            'train_time_s': t_knn
        },
        'svc': {
            'acc': float(acc_svc),
            'train_time_s': t_svc
        }
    }

    return results


# 6. Inference helpers: run the two models on a single face image and return label, confidence, latency
EMOTIONS = ['surprise', 'sad', 'neutral', 'happy', 'fear', 'disgust', 'angry']

def preprocess_face_for_models(face_img):
    """
    face_img: grayscale or RGB image
    Returns 48x48 grayscale image ready for feature extraction
    """
    if len(face_img.shape) == 3:  # RGB
        face = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    else:
        face = face_img.copy()
    face = cv2.resize(face, (48,48))
    return face

def predict_all(face_img, knn, svc):
    """
    Run LBP+KNN and HOG+SVC on a single face image.
    Returns dictionary of label, confidence, and latency for each model.
    """
    face = preprocess_face_for_models(face_img)
    out = {}

    # LBP + KNN
    t0 = time.time()
    ft_lbp = extract_lbp_features(np.expand_dims(face,0))
    if hasattr(knn, 'predict_proba'):
        probs_knn = knn.predict_proba(ft_lbp)[0]
    else:
        pred = knn.predict(ft_lbp)[0]
        probs_knn = np.zeros(len(EMOTIONS))
        probs_knn[pred] = 1.0
    lab = int(np.argmax(probs_knn))
    out['knn'] = {'label': EMOTIONS[lab], 'conf': float(probs_knn[lab]), 'latency_ms': (time.time()-t0)*1000.0}

    # HOG + SVC
    t0 = time.time()
    ft_hog = extract_hog_features(np.expand_dims(face,0))
    if hasattr(svc, 'decision_function'):
        dec = svc.decision_function(ft_hog)
        try:
            exp = np.exp(dec - np.max(dec))
            probs = exp / exp.sum(axis=1, keepdims=True)
            probs = probs[0]
        except Exception:
            probs = np.zeros(len(EMOTIONS))
            probs[svc.predict(ft_hog)[0]] = 1.0
    else:
        probs = np.zeros(len(EMOTIONS))
        probs[svc.predict(ft_hog)[0]] = 1.0
    lab = int(np.argmax(probs))
    out['svc'] = {'label': EMOTIONS[lab], 'conf': float(probs[lab]), 'latency_ms': (time.time()-t0)*1000.0}

    return out


# 8. Running the models
print("Starting models training...")
results = train_all_models(max_train=2000)  # small number for quick test
print("Training finished. Results:")
print(results)