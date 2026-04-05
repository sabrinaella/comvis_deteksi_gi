import torch
import torch.nn as nn
import torchvision.models as models


class EfficientNet_ViT(nn.Module):
    def __init__(self, num_classes=8, embed_dim=256):
        super().__init__()

        effnet = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1
        )

        self.backbone = effnet.features

        self.proj = nn.Linear(1280, embed_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=4,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=4)

        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        x = self.backbone(x)              # (B, 1280, 7, 7)
        x = x.flatten(2).transpose(1, 2) # (B, 49, 1280)
        x = self.proj(x)
        x = self.transformer(x)
        x = x.mean(dim=1)

        return self.classifier(x)