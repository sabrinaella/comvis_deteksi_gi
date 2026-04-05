import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from torchvision import datasets
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, accuracy_score, f1_score

from src.preprocessing import get_transform
from src.models.resnet50_classifier import ResNet50Classifier
from src.models.efficientnet_classifier import EfficientNetClassifier
from src.training.train_cnn import train_model


print("Program started (CNN)")

# ======================
# ARGUMENT
# ======================
MODEL_NAME = sys.argv[1] if len(sys.argv) > 1 else "resnet"
FT_MODE = sys.argv[2] if len(sys.argv) > 2 else "noft"

print(f"Model: {MODEL_NAME}")
print(f"Fine-tune: {FT_MODE}")

# ======================
# DEVICE
# ======================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ======================
# DATASET
# ======================
transform = get_transform()

train_dataset = datasets.ImageFolder("Dataset_split/train", transform=transform)
test_dataset = datasets.ImageFolder("Dataset_split/test", transform=transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

print("Dataset loaded")

# ======================
# MODEL
# ======================
if MODEL_NAME == "resnet":
    model = ResNet50Classifier(num_classes=8)
elif MODEL_NAME == "efficientnet":
    model = EfficientNetClassifier(num_classes=8)
else:
    raise ValueError("Model tidak valid")

# ======================
# FINE-TUNING
# ======================
if FT_MODE == "ft":
    print("Applying Fine-Tuning...")

    if MODEL_NAME == "resnet":
        for param in model.model.parameters():
            param.requires_grad = False

        for param in model.model.fc.parameters():
            param.requires_grad = True

    elif MODEL_NAME == "efficientnet":
        for param in model.model.parameters():
            param.requires_grad = False

        for param in model.model.classifier.parameters():
            param.requires_grad = True

else:
    print("No Fine-Tuning (full training)")

# ======================
# TRAIN
# ======================
print("\nTraining CNN...")

model = train_model(model, train_loader, epochs=10)

print("Training finished")

# ======================
# EVALUATION
# ======================
model.eval()
model.to(device)

preds, targets = [], []

with torch.no_grad():
    for x, y in test_loader:
        x = x.to(device)
        y = y.to(device)

        out = model(x)
        pred = torch.argmax(out, dim=1)

        preds.extend(pred.cpu().numpy())
        targets.extend(y.cpu().numpy())

# ======================
# METRICS
# ======================
acc = accuracy_score(targets, preds)
f1 = f1_score(targets, preds, average="weighted")

print("\n=== METRICS ===")
print("Accuracy :", acc)
print("F1 Score :", f1)

print("\n=== CLASSIFICATION REPORT ===\n")
print(classification_report(targets, preds))