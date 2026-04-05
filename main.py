import numpy as np
from sklearn.metrics import classification_report

from src.vit_classifier import train_vit, predict_vit


print("Program started")

# ======================
# LOAD FEATURES
# ======================

# 🔹 pilih salah satu:

# ResNet
X_train = np.load("features/resnet_train.npy")
X_test = np.load("features/resnet_test.npy")

# EfficientNet
#X_train = np.load("features/effnet_train.npy")
#X_test = np.load("features/effnet_test.npy")

y_train = np.load("features/train_labels.npy")
y_test = np.load("features/test_labels.npy")

print("Features loaded")
print("Shape:", X_train.shape)

# ======================
# TRAIN
# ======================

print("Training ViT classifier...")

model = train_vit(
    X_train,
    y_train,
    input_dim=X_train.shape[1],
    epochs=10
)

print("Training finished")

# ======================
# EVALUATION
# ======================

pred = predict_vit(model, X_test)

print("\nClassification Report:\n")
print(classification_report(y_test, pred))