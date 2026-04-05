import torch.nn as nn
import torchvision.models as models


class ResNet50Classifier(nn.Module):
    def __init__(self, num_classes=8):
        super().__init__()

        self.model = models.resnet50(
            weights=models.ResNet50_Weights.IMAGENET1K_V1
        )

        # ganti layer terakhir (FC)
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)