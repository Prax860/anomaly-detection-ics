# =========================================================
# SWaT IDS PREPROCESSING PIPELINE
# Loads data → Cleans → Converts → Scales → Sliding Windows
# =========================================================

from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler


# =========================================================
# PATH SETUP
# =========================================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

print("\n[INFO] Loading datasets...")

# =========================================================
# LOAD DATA
# =========================================================
normal = pd.read_csv(DATA_DIR / "normal.csv")
attack = pd.read_csv(DATA_DIR / "attack.csv")

print("Normal shape:", normal.shape)
print("Attack shape:", attack.shape)


# =========================================================
# CLEAN COLUMN NAMES (IMPORTANT FOR SWaT)
# =========================================================
normal.columns = normal.columns.str.strip()
attack.columns = attack.columns.str.strip()


# =========================================================
# AUTO-DETECT LABEL COLUMN
# =========================================================
label_col = None
for col in normal.columns:
    if "attack" in col.lower():
        label_col = col
        break

print("Label column:", label_col)


# =========================================================
# DROP NON-FEATURE COLUMNS
# =========================================================
drop_cols = ["Timestamp"]

if label_col:
    drop_cols.append(label_col)

X_normal = normal.drop(columns=drop_cols, errors="ignore")
X_attack = attack.drop(columns=drop_cols, errors="ignore")

print("Feature shape (normal):", X_normal.shape)
print("Feature shape (attack):", X_attack.shape)

print("\nFirst columns:")
print(X_normal.columns[:10])


# =========================================================
# CONVERT NON-NUMERIC VALUES
# =========================================================
print("\n[INFO] Converting columns to numeric...")

X_normal = X_normal.apply(pd.to_numeric, errors="coerce")
X_attack = X_attack.apply(pd.to_numeric, errors="coerce")


# =========================================================
# HANDLE MISSING VALUES
# =========================================================
print("[INFO] Handling missing values...")

X_normal = X_normal.ffill().fillna(0)
X_attack = X_attack.ffill().fillna(0)

print("Any NaNs in normal:", X_normal.isna().sum().sum())
print("Any NaNs in attack:", X_attack.isna().sum().sum())


# =========================================================
# SCALE FEATURES (FIT ONLY ON NORMAL DATA)
# =========================================================
print("\n[INFO] Scaling features...")

scaler = MinMaxScaler()

X_normal_scaled = scaler.fit_transform(X_normal)
X_attack_scaled = scaler.transform(X_attack)

print("Scaled normal shape:", X_normal_scaled.shape)
print("Scaled attack shape:", X_attack_scaled.shape)


# =========================================================
# SLIDING WINDOW CREATION (FAST VERSION)
# =========================================================
print("\n[INFO] Creating sliding windows...")

WINDOW_SIZE = 30


def create_windows(data, window_size):
    """
    Creates sliding windows efficiently using numpy.
    Output shape: (num_windows, window_size, num_features)
    """
    n_samples = data.shape[0] - window_size + 1
    n_features = data.shape[1]

    windows = np.lib.stride_tricks.sliding_window_view(
        data, (window_size, n_features)
    )

    windows = windows.reshape(n_samples, window_size, n_features)
    return windows


X_train = create_windows(X_normal_scaled, WINDOW_SIZE)
X_test = create_windows(X_attack_scaled, WINDOW_SIZE)

print("Train windows:", X_train.shape)
print("Test windows:", X_test.shape)


print("\n[INFO] Preprocessing Complete ✅")
# =========================================================
# SAVE PROCESSED DATA
# =========================================================
print("\n[INFO] Saving processed datasets...")

OUTPUT_DIR = BASE_DIR / "processed"
OUTPUT_DIR.mkdir(exist_ok=True)

# Save sliding windows
np.save(OUTPUT_DIR / "X_train.npy", X_train)
np.save(OUTPUT_DIR / "X_test.npy", X_test)

print("Saved:")
print(OUTPUT_DIR / "X_train.npy")
print(OUTPUT_DIR / "X_test.npy")
print("Train:", X_train.shape)
print("Test :", X_test.shape)
