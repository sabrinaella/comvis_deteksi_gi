import torch
import torch.nn as nn
import torchvision.models as models


def get_efficientnet_feature_extractor():

    model = models.efficientnet_b0(
        weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1
    )

    # ambil feature + avgpool, buang classifier
    feature_extractor = nn.Sequential(
        model.features,   # (B, 1280, 7, 7)
        model.avgpool,    # (B, 1280, 1, 1)
        nn.Flatten()      # (B, 1280)
    )

    feature_extractor.eval()

    return feature_extractor