# ---------- Classical NN (PyTorch) ----------

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd

# ---------- Parameters ----------
SEED = 1
torch.manual_seed(SEED)
np.random.seed(SEED)


# Path to dataset (uploaded to Colab)
DATA_PATH = "/content/NF-UNSW-NB15.parquet"

# Map dataset columns to expected names
COLUMN_MAP = {
    "PROTOCOL": "ipv4_proto",
    "L7_PROTO": "l7_proto",
    "TCP_FLAGS": "tcp_flags",
    "OUT_PKTS": "out_pkts",
    "IN_PKTS": "in_pkts",
    "IN_BYTES": "in_bytes",
    "OUT_BYTES": "out_bytes",
    "FLOW_DURATION_MILLISECONDS": "flow_duration",
    "Label": "label"
}

# Load dataset
df = pd.read_parquet(DATA_PATH)
df = df.rename(columns=COLUMN_MAP)

# Select only needed columns
FEATURE_COLS = [
    "ipv4_proto", "l7_proto", "tcp_flags",
    "out_pkts", "in_pkts", "in_bytes",
    "out_bytes", "flow_duration"
]
LABEL_COL = "label"

print("Columns after renaming:", df.columns.tolist()[:15])
print("Dataset shape:", df.shape)
df.head()


# ---------- Split features and labels ----------
X = df_bal[FEATURE_COLS].values.astype(float)
y = df_bal[LABEL_COL].values.astype(int)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.15, stratify=y, random_state=SEED
)

# Scale features
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert to PyTorch tensors
X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32)
X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test.reshape(-1, 1), dtype=torch.float32)

# ---------- Define the model ----------
class SimpleNN(nn.Module):
    def _init_(self, input_dim):
        super(SimpleNN, self)._init_()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 32)
        self.out = nn.Linear(32, 1)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.sigmoid(self.out(x))
        return x

# ---------- Model, Loss, Optimizer ----------
model = SimpleNN(len(FEATURE_COLS))
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# DataLoader
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# ---------- Training Loop ----------
EPOCHS = 200  # start smaller for faster runs
for epoch in range(EPOCHS):
    model.train()
    running_loss = 0
    for xb, yb in train_loader:
        optimizer.zero_grad()
        pred = model(xb)
        loss = criterion(pred, yb)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {running_loss/len(train_loader):.4f}")

# ---------- Evaluation ----------
model.eval()
with torch.no_grad():
    y_pred = model(X_test_tensor)
    y_pred_class = (y_pred.numpy() > 0.5).astype(int)

print("\n--- PyTorch NN Results ---")
print(classification_report(y_test, y_pred_class, digits=4))