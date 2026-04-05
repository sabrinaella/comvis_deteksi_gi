import torch
import torch.nn as nn
import torchvision.models as models


def get_resnet50_feature_extractor():

    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)

    # hapus layer classifier (fc)
    feature_extractor = nn.Sequential(
        *list(model.children())[:-1],
        nn.Flatten()
    )

    feature_extractor.eval()

    return feature_extractor