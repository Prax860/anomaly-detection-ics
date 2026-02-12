# =========================================================
# SWaT IDS TRAINING (MEMORY-OPTIMIZED VERSION)
# Sliding windows created dynamically (NO RAM EXPLOSION)
# =========================================================

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from pathlib import Path


# =========================================================
# PATH SETUP
# =========================================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "processed"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] Using device: {device}")

WINDOW_SIZE = 30
BATCH_SIZE = 64


# =========================================================
# MEMORY-MAPPED DATA LOADING
# =========================================================
print("[INFO] Loading datasets with memory mapping...")

X_train_np = np.load(DATA_DIR / "X_train.npy", mmap_mode="r")
X_test_np  = np.load(DATA_DIR / "X_test.npy",  mmap_mode="r")

n_features = X_train_np.shape[2]
seq_len = WINDOW_SIZE

print("Train shape:", X_train_np.shape)
print("Test shape :", X_test_np.shape)


# =========================================================
# DATASET CLASS (LAZY WINDOW LOADING)
# =========================================================
class WindowDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = torch.tensor(self.data[idx], dtype=torch.float32)
        return x


train_loader = DataLoader(
    WindowDataset(X_train_np),
    batch_size=BATCH_SIZE,
    shuffle=True,
    pin_memory=True
)

test_loader = DataLoader(
    WindowDataset(X_test_np),
    batch_size=128,
    shuffle=False
)


# =========================================================
# LSTM AUTOENCODER
# =========================================================
class LSTMAutoencoder(nn.Module):
    def __init__(self, n_features, hidden_dim=64, latent_dim=32):
        super().__init__()

        self.encoder = nn.LSTM(n_features, hidden_dim, batch_first=True)
        self.latent = nn.Linear(hidden_dim, latent_dim)

        self.decoder_input = nn.Linear(latent_dim, hidden_dim)
        self.decoder = nn.LSTM(hidden_dim, n_features, batch_first=True)

    def forward(self, x):
        seq_len = x.size(1)

        enc,_ = self.encoder(x)
        z = self.latent(enc[:,-1,:])

        dec_in = self.decoder_input(z).unsqueeze(1).repeat(1,seq_len,1)
        out,_ = self.decoder(dec_in)

        return out


# =========================================================
# HYBRID CNN + LSTM AUTOENCODER
# =========================================================
class HybridCNNAutoencoder(nn.Module):
    def __init__(self, n_features, hidden_dim=64, latent_dim=32):
        super().__init__()

        self.cnn = nn.Conv1d(n_features, n_features, kernel_size=3, padding=1)

        self.encoder = nn.LSTM(n_features, hidden_dim, batch_first=True)
        self.latent = nn.Linear(hidden_dim, latent_dim)

        self.decoder_input = nn.Linear(latent_dim, hidden_dim)
        self.decoder = nn.LSTM(hidden_dim, n_features, batch_first=True)

    def forward(self, x):
        seq_len = x.size(1)

        x = x.permute(0,2,1)
        x = self.cnn(x)
        x = x.permute(0,2,1)

        enc,_ = self.encoder(x)
        z = self.latent(enc[:,-1,:])

        dec_in = self.decoder_input(z).unsqueeze(1).repeat(1,seq_len,1)
        out,_ = self.decoder(dec_in)

        return out


# =========================================================
# TRAINING FUNCTION
# =========================================================
def train_model(model, loader, epochs=10):
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    model.train()
    for epoch in range(epochs):
        total_loss = 0

        for x in loader:
            x = x.to(device)

            optimizer.zero_grad()
            out = model(x)

            loss = criterion(out, x)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}: {total_loss/len(loader):.6f}")

    return model


# =========================================================
# TRAIN MODELS
# =========================================================
print("\n[INFO] Training LSTM Autoencoder...")
lstm_model = train_model(LSTMAutoencoder(n_features), train_loader)

print("\n[INFO] Training Hybrid CNN Autoencoder...")
hybrid_model = train_model(HybridCNNAutoencoder(n_features), train_loader)


# =========================================================
# ERROR COMPUTATION
# =========================================================
def get_errors(model, loader):
    model.eval()
    errors = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)

            recon = model(batch)
            mse = ((batch - recon)**2).mean(dim=(1,2))

            errors.extend(mse.cpu().numpy())

    return np.array(errors)


print("\n[INFO] Calculating reconstruction errors...")

train_errors = get_errors(hybrid_model, train_loader)
test_errors  = get_errors(hybrid_model, test_loader)


# =========================================================
# THRESHOLD + ANOMALY DETECTION
# =========================================================
threshold = train_errors.mean() + 3*train_errors.std()

anomalies = (test_errors > threshold).astype(int)

print("\n========== RESULTS ==========")
print("Threshold:", threshold)
print("Anomalies detected:", anomalies.sum())
print("=============================")


# =========================================================
# SAVE ERRORS FOR DASHBOARD
# =========================================================
print("\n[INFO] Saving reconstruction errors...")

np.save(DATA_DIR / "train_errors.npy", train_errors)
np.save(DATA_DIR / "test_errors.npy", test_errors)

print("Saved: train_errors.npy, test_errors.npy")
print("[INFO] Training Complete ✅")

