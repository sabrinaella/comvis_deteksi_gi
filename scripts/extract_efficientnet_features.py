import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import numpy as np

from torchvision import datasets
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.preprocessing import get_transform
from src.feature_extraction_efficientnet import get_efficientnet_feature_extractor


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = get_transform()

train_dataset = datasets.ImageFolder("Dataset_split/train", transform=transform)
test_dataset = datasets.ImageFolder("Dataset_split/test", transform=transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

model = get_efficientnet_feature_extractor().to(device)
model.eval()  


def extract(loader):

    features = []
    labels = []

    with torch.no_grad():

        for images, target in tqdm(loader):

            images = images.to(device)

            output = model(images)  # (B, 1280)

            features.append(output.cpu().numpy())
            labels.append(target.numpy())

    return np.concatenate(features), np.concatenate(labels)


print("Extracting train features...")
train_feat, train_lbl = extract(train_loader)

print("Extracting test features...")
test_feat, test_lbl = extract(test_loader)

# 🔥 pastikan folder ada
os.makedirs("features", exist_ok=True)

np.save("features/effnet_train.npy", train_feat)
np.save("features/effnet_test.npy", test_feat)

np.save("features/train_labels.npy", train_lbl)
np.save("features/test_labels.npy", test_lbl)

print("EfficientNet features saved.")