import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from tqdm import tqdm


class ViTClassifier(nn.Module):
    def __init__(
        self,
        input_dim,
        embed_dim=256,
        num_heads=4,
        depth=4,
        num_classes=8
    ):
        super().__init__()

        self.embedding = nn.Linear(input_dim, embed_dim)

        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, 2, embed_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)

        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        B = x.shape[0]

        x = self.embedding(x)
        x = x.unsqueeze(1)

        cls_tokens = self.cls_token.expand(B, -1, -1)

        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed

        x = self.transformer(x)

        cls = x[:, 0]

        return self.classifier(cls)


# =========================
# TRAIN
# =========================

def train_vit(X_train, y_train, input_dim, epochs=10, batch_size=32):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.long)

    dataset = torch.utils.data.TensorDataset(X_train, y_train)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = ViTClassifier(input_dim=input_dim).to(device)

    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        loop = tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}", leave=True)

        for x, y in loop:
            x, y = x.to(device), y.to(device)

            pred = model(x)
            loss = F.cross_entropy(pred, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            loop.set_postfix(loss=loss.item())

        print(f"Epoch {epoch+1} Total Loss: {total_loss:.4f}")

    return model


# =========================
# PREDICT
# =========================

def predict_vit(model, X_test):

    device = next(model.parameters()).device

    X_test = torch.tensor(X_test, dtype=torch.float32).to(device)

    model.eval()
    preds = []

    with torch.no_grad():
        for i in tqdm(range(len(X_test)), desc="Predicting"):
            x = X_test[i].unsqueeze(0)

            logits = model(x)
            pred = torch.argmax(logits, dim=1)

            preds.append(pred.item())

    return preds