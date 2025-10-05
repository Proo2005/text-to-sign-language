import torch
import torch.nn as nn
import numpy as np
import os

class TextToPoseModel(nn.Module):
    def __init__(self, vocab_size, pose_dim, hidden_dim=256, n_layers=2, n_heads=4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.transformer = nn.Transformer(
            d_model=hidden_dim,
            nhead=n_heads,
            num_encoder_layers=n_layers,
            num_decoder_layers=n_layers,
            batch_first=True
        )
        self.output = nn.Linear(hidden_dim, pose_dim)

    def forward(self, text_tokens, tgt_len):
        src = self.embedding(text_tokens)
        tgt = torch.zeros(text_tokens.size(0), tgt_len, src.size(-1)).to(src.device)
        out = self.transformer(src, tgt)
        return self.output(out)

# ---- Vocabulary ----
vocab = {"HELLO":0, "LOVE":1}

pose_dim = (33+21+21)*3
DATASET_DIR = "dataset"
data_pairs = {
    "HELLO":"dataset/hello.npy",
    "LOVE":"dataset/love.npy"
}

# ---- Load dataset ----
dataset = []
for text, path in data_pairs.items():
    pose = np.load(path)
    pose_tensor = torch.tensor(pose, dtype=torch.float32)
    tokens = torch.tensor([[vocab[w] for w in text.split()]], dtype=torch.long)
    dataset.append((tokens, pose_tensor))

# ---- Model ----
model = TextToPoseModel(vocab_size=len(vocab), pose_dim=pose_dim)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()

# ---- Training ----
for epoch in range(50):
    total_loss=0
    for text_tokens, pose_tensor in dataset:
        optimizer.zero_grad()
        output = model(text_tokens, pose_tensor.shape[0])
        loss = criterion(output.squeeze(), pose_tensor)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

torch.save(model.state_dict(), "model/text_to_pose_model.pth")
print("✅ Model saved successfully.")
