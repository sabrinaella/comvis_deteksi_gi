import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from sklearn.metrics import classification_report, accuracy_score, f1_score

from src.vit_classifier import train_vit, predict_vit


print("Program started (ViT)")

# ======================
# LOAD FEATURES
# ======================

# 🔹 pilih salah satu:

# ===== RESNET FEATURE =====
# X_train = np.load("features/resnet_train.npy")
# X_test = np.load("features/resnet_test.npy")

# ===== EFFICIENTNET FEATURE =====
X_train = np.load("features/effnet_train.npy")
X_test = np.load("features/effnet_test.npy")

y_train = np.load("features/train_labels.npy")
y_test = np.load("features/test_labels.npy")

print("Features loaded")
print("Shape:", X_train.shape)

# ======================
# TRAIN
# ======================
print("\nTraining ViT classifier...")

model = train_vit(
    X_train,
    y_train,
    input_dim=X_train.shape[1],
    epochs=10,
    batch_size=32
)

print("Training finished")

# ======================
# EVALUATION
# ======================
print("\nEvaluating...")

pred = predict_vit(model, X_test)

# metrics
acc = accuracy_score(y_test, pred)
f1 = f1_score(y_test, pred, average="weighted")

print("\n=== METRICS ===")
print("Accuracy :", acc)
print("F1 Score :", f1)

print("\n=== CLASSIFICATION REPORT ===\n")
print(classification_report(y_test, pred))