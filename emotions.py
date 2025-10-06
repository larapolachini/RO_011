# infer_face_all.py
import time
import numpy as np
import cv2
import joblib
from tensorflow.keras.models import load_model
from test import EMOTIONS, preprocess_face_for_models, extract_lbp_features, extract_hog_features

# --- Load models ---
knn_path = './models/knn_lbp.joblib'
svc_path = './models/svc_hog.joblib'
cnn_path = './fer2013_mini_XCEPTION.119-0.65.hdf5'  # path to your pre-trained CNN

knn = joblib.load(knn_path)
svc = joblib.load(svc_path)
cnn = load_model(cnn_path, compile=False)

# Load your face image
img_path = 'picture.png'
img = cv2.imread(img_path)
if img is None:
    raise FileNotFoundError(f"Image not found: {img_path}")

# Preprocess
face = preprocess_face_for_models(img)

# --- LBP + KNN ---
t0 = time.time()
ft_lbp = extract_lbp_features(np.expand_dims(face, 0))
if hasattr(knn, 'predict_proba'):
    probs_knn = knn.predict_proba(ft_lbp)[0]
else:
    pred = knn.predict(ft_lbp)[0]
    probs_knn = np.zeros(len(EMOTIONS))
    probs_knn[pred] = 1.0
lab_knn = int(np.argmax(probs_knn))
latency_knn = (time.time() - t0) * 1000

# --- HOG + SVC ---
t0 = time.time()
ft_hog = extract_hog_features(np.expand_dims(face,0))
if hasattr(svc, 'decision_function'):
    dec = svc.decision_function(ft_hog)
    try:
        exp = np.exp(dec - np.max(dec))
        probs_svc = exp / exp.sum(axis=1, keepdims=True)
        probs_svc = probs_svc[0]
    except Exception:
        probs_svc = np.zeros(len(EMOTIONS))
        probs_svc[svc.predict(ft_hog)[0]] = 1.0
else:
    probs_svc = np.zeros(len(EMOTIONS))
    probs_svc[svc.predict(ft_hog)[0]] = 1.0
lab_svc = int(np.argmax(probs_svc))
latency_svc = (time.time() - t0) * 1000

# --- CNN (mini-Xception) ---
t0 = time.time()
x = face.astype('float32') / 255.0
x = x[np.newaxis, ..., np.newaxis]  # add batch and channel
probs_cnn = cnn.predict(x, verbose=0)[0]
lab_cnn = int(np.argmax(probs_cnn))
latency_cnn = (time.time() - t0) * 1000

# --- Display results ---
print(f"{'Model':<10} | {'Prediction':<10} | {'Confidence':<10} | {'Latency (ms)':<12}")
print("-"*50)
print(f"{'LBP+KNN':<10} | {EMOTIONS[lab_knn]:<10} | {probs_knn[lab_knn]:<10.2f} | {latency_knn:<12.1f}")
print(f"{'HOG+SVC':<10} | {EMOTIONS[lab_svc]:<10} | {probs_svc[lab_svc]:<10.2f} | {latency_svc:<12.1f}")
print(f"{'CNN':<10} | {EMOTIONS[lab_cnn]:<10} | {probs_cnn[lab_cnn]:<10.2f} | {latency_cnn:<12.1f}")
