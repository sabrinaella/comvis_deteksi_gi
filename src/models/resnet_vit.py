import torch
import torch.nn as nn
import torchvision.models as models


class ResNet50_ViT(nn.Module):
    def __init__(self, num_classes=8, embed_dim=256):
        super().__init__()

        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])

        self.proj = nn.Linear(2048, embed_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=4,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=4)

        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        x = self.backbone(x)              # (B, 2048, 7, 7)
        x = x.flatten(2).transpose(1, 2) # (B, 49, 2048)
        x = self.proj(x)
        x = self.transformer(x)
        x = x.mean(dim=1)

        return self.classifier(x)