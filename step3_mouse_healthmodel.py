"""
Mouse HealthModel: preprocessing + training
Data: GSE99791 (Mouse BodyMap, 36 expression samples)
Flow: FPKM -> TPM -> pre-train HealthModel

Usage (from the repository root):
    python3 step3_mouse_healthmodel.py

Goals:
1. Preprocess the mouse transcriptome data
2. Pre-train a mouse HealthModel (expression prediction)
3. Check that the pipeline runs end to end on mouse data
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler
from torch.optim import Adam

from HealthModel import HealthModel, build_edge_index, split

ROOT = Path(__file__).resolve().parent
MOUSE = ROOT / "datasets" / "mouse"
SPLIT = "train"
RAW_DIR = MOUSE / "raw" / SPLIT
PROC_DIR = MOUSE / "processed" / SPLIT
OUT_DIR = MOUSE / "output"
PROC_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

META_COLS = {
    "chr", "start", "end", "strand", "Length", "Copies",
    "Annotation/Divergence",
}


def resolve_expression_matrix(raw_dir: Path) -> Path:
    """Canonical path: raw/{split}/expression_matrix.txt.gz"""
    canonical = raw_dir / "expression_matrix.txt.gz"
    if canonical.exists() and canonical.stat().st_size > 0:
        return canonical
    for candidate in sorted(raw_dir.glob("*.txt.gz")):
        if candidate.name != "expression_matrix.txt.gz" and candidate.stat().st_size > 0:
            return candidate
    raise FileNotFoundError(
        f"Missing expression file: {raw_dir}/expression_matrix.txt.gz\n"
        f"  see {raw_dir}/dataset_info.txt"
    )

HIDDEN_DIM = 8
DROPOUT = 0.3
LR = 1e-4
EPOCHS = 50
SEED = 42
DEVICE = torch.device("cpu")

np.random.seed(SEED)
torch.manual_seed(SEED)

# ============================================================
# 1. Load and convert FPKM to TPM
# ============================================================
print("=" * 55)
print("[1/4] Loading mouse FPKM data...")
print(f"  split: {SPLIT}  ({RAW_DIR})")

MOUSE_FPKM = resolve_expression_matrix(RAW_DIR)
print(f"  Expression file: {MOUSE_FPKM.name}")

raw = pd.read_csv(MOUSE_FPKM, sep="\t", index_col=0, compression="gzip")
print(f"  Raw shape: {raw.shape}  (genes x columns)")

# Drop genome annotation columns (including numeric start/end/Length/Copies)
expr_cols = [c for c in raw.columns if c not in META_COLS]
df = raw[expr_cols].apply(pd.to_numeric, errors="coerce")
print(f"  Expression columns: {df.shape[1]} samples")

zero_sum = df.sum(axis=0) == 0
if zero_sum.any():
    dropped = list(df.columns[zero_sum])
    df = df.loc[:, ~zero_sum]
    print(f"  Dropped all-zero samples: {dropped}")

# FPKM to TPM: TPM_i = (FPKM_i / sum(FPKM)) * 1e6
tpm = df.div(df.sum(axis=0), axis=1) * 1e6
print("  FPKM -> TPM done")

tpm = tpm.T
print(f"  Shape after transpose: {tpm.shape}  (samples x genes)")
print(f"  Samples: {list(tpm.index[:5])}...")

# ============================================================
# 2. Feature selection
# ============================================================
print("\n[2/4] Feature selection...")

miss_rate = tpm.isnull().mean(axis=0)
tpm = tpm.loc[:, miss_rate <= 0.15]
print(f"  After missing-value filter: {tpm.shape[1]} genes")

nonzero = (tpm > 0).sum(axis=0)
tpm = tpm.loc[:, nonzero >= 3]
print(f"  After removing all-zero genes: {tpm.shape[1]} genes")

tpm_log = np.log2(tpm.values.astype(np.float32) + 1)

n_top = min(3000, tpm_log.shape[1])
gene_var = tpm_log.var(axis=0)
top_idx = np.argsort(gene_var)[-n_top:]
top_genes = tpm.columns[top_idx]
tpm_log = tpm_log[:, top_idx]
print(f"  High-variance genes kept: {n_top}")

# ============================================================
# 3. KNN imputation + z-score standardization
# ============================================================
print("\n[3/4] Preprocessing...")

imputer = KNNImputer(n_neighbors=3)
scaler = StandardScaler()

X = imputer.fit_transform(tpm_log)
X = scaler.fit_transform(X).astype(np.float32)
print(f"  Processed data: {X.shape}")

# Same simplification as step2: the first n_reg genes are the regulators and all genes are targets
# (so the targets include the regulators themselves)
n_reg = min(200, n_top // 3)
n_target = n_top
print(f"  Regulators: {n_reg}  Targets: {n_target} (all genes)")

np.save(PROC_DIR / "mouse_X.npy", X)
np.save(PROC_DIR / "top_genes.npy", np.array(top_genes))
with open(PROC_DIR / "preprocessor.pkl", "wb") as f:
    pickle.dump(
        {
            "scaler": scaler,
            "imputer": imputer,
            "n_reg": n_reg,
            "n_target": n_target,
            "top_genes": list(top_genes),
        },
        f,
    )

# ============================================================
# 4. Pre-train the mouse HealthModel
# ============================================================
print("\n[4/4] Pre-training the mouse HealthModel...")

tr, va, te = split(len(X))
edge_index = build_edge_index(X[tr, :n_reg], thr=0.3, max_e=400).to(DEVICE)
print(f"  train/val/test: {len(tr)}/{len(va)}/{len(te)}")
print(f"  Edges: {edge_index.shape[1]}")

model = HealthModel(n_reg, n_target, HIDDEN_DIM, DROPOUT).to(DEVICE)
opt = Adam(model.parameters(), lr=LR)
mse = nn.MSELoss()

best_val = float("inf")
best_state = None
train_history = []

for ep in range(EPOCHS):
    model.train()
    losses = []
    for i in tr:
        x = torch.tensor(X[i, :n_reg], dtype=torch.float32).unsqueeze(1).to(DEVICE)
        y = torch.tensor(X[i], dtype=torch.float32).to(DEVICE)
        opt.zero_grad()
        _, pred = model(x, edge_index)
        loss = mse(pred, y)
        loss.backward()
        opt.step()
        losses.append(loss.item())

    model.eval()
    val_l = []
    with torch.no_grad():
        for i in va:
            x = torch.tensor(X[i, :n_reg], dtype=torch.float32).unsqueeze(1).to(DEVICE)
            y = torch.tensor(X[i], dtype=torch.float32).to(DEVICE)
            _, pred = model(x, edge_index)
            val_l.append(mse(pred, y).item())

    val_mse = np.mean(val_l) if val_l else float("inf")
    train_history.append(
        {
            "epoch": ep + 1,
            "train_mse": round(np.mean(losses), 4),
            "val_mse": round(val_mse, 4),
        }
    )

    if val_mse < best_val:
        best_val = val_mse
        best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if (ep + 1) % 10 == 0:
        print(
            f"  Epoch [{ep + 1}/{EPOCHS}]  "
            f"Train MSE={np.mean(losses):.4f}  Val MSE={val_mse:.4f}"
        )

if best_state is None:
    raise RuntimeError("Training produced no valid model; check the data and the split")

model.load_state_dict(best_state)
torch.save(best_state, OUT_DIR / "MouseHealthModel.pth")

model.eval()
test_l = []
with torch.no_grad():
    for i in te:
        x = torch.tensor(X[i, :n_reg], dtype=torch.float32).unsqueeze(1).to(DEVICE)
        y = torch.tensor(X[i], dtype=torch.float32).to(DEVICE)
        _, pred = model(x, edge_index)
        test_l.append(mse(pred, y).item())

test_mse = np.mean(test_l) if test_l else float("nan")

# ============================================================
# Results
# ============================================================
print("\n" + "=" * 55)
print("Mouse HealthModel training finished.")
print("=" * 55)
print(f"  Dataset:        GSE99791 Mouse BodyMap")
print(f"  Samples:        {len(X)} (train {len(tr)} / val {len(va)} / test {len(te)})")
print(f"  Genes:          {n_top}")
print(f"  Regulators:     {n_reg}")
print(f"  Best val MSE:   {best_val:.4f}")
print(f"  Test MSE:       {test_mse:.4f}")

results = {
    "dataset": "GSE99791",
    "n_samples": len(X),
    "n_genes": n_top,
    "n_reg": n_reg,
    "n_target": n_target,
    "best_val_mse": round(best_val, 4),
    "test_mse": round(test_mse, 4),
    "train_history": train_history,
}
with open(OUT_DIR / "mouse_results.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"\nResults saved to: {OUT_DIR}/mouse_results.json")
print(f"Processed data: {PROC_DIR}/")
