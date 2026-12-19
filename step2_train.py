"""
Step 2: train HealthModel + DQSurv
Requires: step1_preprocess.py has been run

Usage (from the repository root):
    python step2_train.py

Expected runtime: about 2-4 hours on a laptop CPU (large dataset)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pickle
import json
import threading
from datetime import datetime
from pathlib import Path
from torch.optim import Adam
from torch_geometric.nn import GATConv

# ============================================================
# Paths
# ============================================================
ROOT    = Path(__file__).resolve().parent
HUMAN   = ROOT / "datasets" / "human"
PROC    = HUMAN / "processed"
OUT_DIR = HUMAN / "model_output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CANCER_TYPES = ["BLCA","BRCA","HNSC","KIRC","LGG",
                "LIHC","LUAD","LUSC","OV","STAD"]

# ============================================================
# Hyperparameters
# ============================================================
HIDDEN_DIM      = 8
DROPOUT         = 0.3
LR              = 1e-4
EPOCHS_PRETRAIN = 50
EPOCHS_FINETUNE = 100
DEVICE          = torch.device("cpu")
HEARTBEAT_SEC   = 60


class Heartbeat:
    """Background timer: print a timestamp ping every minute."""

    def __init__(self, interval=HEARTBEAT_SEC):
        self.interval = interval
        self.phase = "starting"
        self._stop = threading.Event()
        self._thread = None

    def set_phase(self, phase):
        self.phase = phase

    def _run(self):
        while not self._stop.wait(self.interval):
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{ts}] heartbeat — still running ({self.phase})", flush=True)

    def start(self):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{ts}] heartbeat timer started (every {self.interval}s)", flush=True)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)


heartbeat = Heartbeat()
heartbeat.start()

# ============================================================
# Model definition
# ============================================================
class HealthModel(nn.Module):
    def __init__(self, n_reg, n_target, hidden=8, dropout=0.3):
        super().__init__()
        self.n_reg = n_reg
        self.hidden = hidden
        self.gat = GATConv(1, hidden, heads=1, dropout=dropout)
        self.fc  = nn.Linear(n_reg * hidden, n_target)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        lat = F.elu(self.gat(x, edge_index))
        lat = self.drop(lat)
        pred = self.fc(lat.view(-1))
        return lat, pred


class DQSurv(nn.Module):
    def __init__(self, n_reg, n_target, hidden=8, surv_hidden=64, dropout=0.3):
        super().__init__()
        self.gat  = GATConv(1, hidden, heads=1, dropout=dropout)
        lat_dim   = n_reg * hidden
        self.fc1  = nn.Linear(n_reg + lat_dim, surv_hidden)
        self.fc2  = nn.Linear(surv_hidden, surv_hidden // 2)
        self.out  = nn.Linear(surv_hidden // 2, 1)
        self.aux  = nn.Linear(lat_dim, n_target)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, edge_index, health_lat):
        lat = F.elu(self.gat(x, edge_index))
        lat = self.drop(lat)
        reg_change = (health_lat - lat).view(-1)
        h = torch.cat([x.view(-1), reg_change])
        h = F.relu(self.fc1(h)); h = self.drop(h)
        h = F.relu(self.fc2(h)); h = self.drop(h)
        log_haz = self.out(h).squeeze()
        pred_m  = self.aux(lat.view(-1))
        return log_haz, pred_m, lat


def cox_loss(log_haz, surv_t, event):
    order   = torch.argsort(surv_t, descending=True)
    log_haz = log_haz[order]; event = event[order]
    lcs     = torch.logcumsumexp(log_haz, dim=0)
    return -torch.mean((log_haz - lcs) * event)


def c_index(risk, surv, evt):
    n = len(risk); conc = total = 0
    for i in range(n):
        for j in range(n):
            if evt[i] and surv[i] < surv[j]:
                total += 1
                if risk[i] > risk[j]: conc += 1
                elif risk[i] == risk[j]: conc += 0.5
    return conc / total if total else 0.5


def build_edge_index(X, thr=0.225, max_e=800):
    corr = np.abs(np.corrcoef(X.T))
    n    = corr.shape[0]
    rows, cols = np.where((corr > thr) & (np.eye(n) == 0))
    if len(rows) > max_e * 2:
        idx = np.random.choice(len(rows), max_e * 2, replace=False)
        rows, cols = rows[idx], cols[idx]
    return torch.tensor(np.stack([rows, cols]), dtype=torch.long)


def split(arr, r=(0.8, 0.1, 0.1)):
    n   = len(arr); idx = np.random.permutation(n)
    t1  = int(n * r[0]); t2 = int(n * (r[0]+r[1]))
    return idx[:t1], idx[t1:t2], idx[t2:]

# ============================================================
# Load data
# ============================================================
heartbeat.set_phase("loading data")
print("="*55)
print("Loading preprocessed data...")

X_gtex = np.load(PROC / "gtex_X.npy")
print(f"  GTEx: {X_gtex.shape}")

cancer = {}
for c in CANCER_TYPES:
    cancer[c] = {
        "X":    np.load(PROC / f"{c}_X.npy"),
        "surv": np.load(PROC / f"{c}_surv.npy"),
        "evt":  np.load(PROC / f"{c}_event.npy"),
    }
    print(f"  {c}: {cancer[c]['X'].shape}")

X_pog  = np.load(PROC / "pog570_X.npy")
s_pog  = np.load(PROC / "pog570_surv.npy")
e_pog  = np.load(PROC / "pog570_event.npy")
print(f"  POG570: {X_pog.shape}")

n_genes  = X_gtex.shape[1]
n_target = n_genes  # simplification: every gene is a prediction target

# Number of regulator genes (paper: 425 TFs + 375 lincRNAs = 800)
# Simplification: the first 800 genes are used as regulators
n_reg = min(800, n_genes)
print(f"\n  Genes: {n_genes}  Regulators: {n_reg}")

# ============================================================
# Build the graph
# ============================================================
heartbeat.set_phase("building graph")
print("\nBuilding the regulator network...")
tr_idx, va_idx, te_idx = split(X_gtex)
edge_index = build_edge_index(X_gtex[tr_idx, :n_reg]).to(DEVICE)
print(f"  Edges: {edge_index.shape[1]}")

# ============================================================
# Pre-train HealthModel
# ============================================================
heartbeat.set_phase("pretraining HealthModel")
print("\n" + "="*55)
print(f"Pre-training HealthModel  (epochs={EPOCHS_PRETRAIN})")

health_model = HealthModel(n_reg, n_target, HIDDEN_DIM, DROPOUT).to(DEVICE)
opt_h = Adam(health_model.parameters(), lr=LR)
mse   = nn.MSELoss()

best_val, best_state = float("inf"), None

for ep in range(EPOCHS_PRETRAIN):
    heartbeat.set_phase(f"pretraining HealthModel epoch {ep + 1}/{EPOCHS_PRETRAIN}")
    health_model.train()
    losses = []
    for i in tr_idx:
        x = torch.tensor(X_gtex[i, :n_reg], dtype=torch.float32).unsqueeze(1).to(DEVICE)
        y = torch.tensor(X_gtex[i],          dtype=torch.float32).to(DEVICE)
        opt_h.zero_grad()
        _, pred = health_model(x, edge_index)
        loss = mse(pred, y); loss.backward(); opt_h.step()
        losses.append(loss.item())

    health_model.eval()
    val_l = []
    with torch.no_grad():
        for i in va_idx:
            x = torch.tensor(X_gtex[i, :n_reg], dtype=torch.float32).unsqueeze(1).to(DEVICE)
            y = torch.tensor(X_gtex[i],          dtype=torch.float32).to(DEVICE)
            _, pred = health_model(x, edge_index)
            val_l.append(mse(pred, y).item())

    val_mse = np.mean(val_l)
    if val_mse < best_val:
        best_val = val_mse
        best_state = {k: v.clone() for k, v in health_model.state_dict().items()}

    if (ep+1) % 10 == 0:
        print(f"  Epoch [{ep+1}/{EPOCHS_PRETRAIN}]  "
              f"Train MSE={np.mean(losses):.4f}  Val MSE={val_mse:.4f}")

health_model.load_state_dict(best_state)
torch.save(best_state, OUT_DIR / "HealthModel.pth")
print(f"  Best val MSE: {best_val:.4f}  -> saved")

# ============================================================
# Fine-tune DQSurv (one model per cancer type)
# ============================================================
heartbeat.set_phase("finetuning DQSurv")
print("\n" + "="*55)
print(f"Fine-tuning DQSurv  (epochs={EPOCHS_FINETUNE})")

results = {}
health_model.eval()

for cname in CANCER_TYPES:
    heartbeat.set_phase(f"finetuning DQSurv — {cname}")
    X  = cancer[cname]["X"]
    St = cancer[cname]["surv"]
    Ev = cancer[cname]["evt"]
    tr, va, te = split(X)

    dqsurv = DQSurv(n_reg, n_target, HIDDEN_DIM, dropout=DROPOUT).to(DEVICE)
    dqsurv.gat.load_state_dict(health_model.gat.state_dict())
    opt_d = Adam(dqsurv.parameters(), lr=LR)

    init_cox = init_aux = None
    best_ci  = 0.0
    best_ds  = None

    for ep in range(EPOCHS_FINETUNE):
        heartbeat.set_phase(
            f"finetuning DQSurv — {cname} epoch {ep + 1}/{EPOCHS_FINETUNE}"
        )
        dqsurv.train()
        health_model.eval()

        all_lh, all_pm, all_tm, all_st, all_ev = [], [], [], [], []
        hlats = []
        with torch.no_grad():
            for i in tr:
                xh = torch.tensor(X_gtex[0, :n_reg], dtype=torch.float32).unsqueeze(1).to(DEVICE)
                hl, _ = health_model(xh, edge_index)
                hlats.append(hl.detach())

        for idx_i, i in enumerate(tr):
            xc = torch.tensor(X[i, :n_reg], dtype=torch.float32).unsqueeze(1).to(DEVICE)
            yt = torch.tensor(X[i],          dtype=torch.float32).to(DEVICE)
            lh, pm, _ = dqsurv(xc, edge_index, hlats[idx_i])
            all_lh.append(lh); all_pm.append(pm); all_tm.append(yt)
            all_st.append(St[i]); all_ev.append(Ev[i])

        lh_t  = torch.stack(all_lh)
        pm_t  = torch.stack(all_pm)
        tm_t  = torch.stack(all_tm)
        st_t  = torch.tensor(all_st, dtype=torch.float32).to(DEVICE)
        ev_t  = torch.tensor(all_ev, dtype=torch.float32).to(DEVICE)

        lc = cox_loss(lh_t, st_t, ev_t)
        la = mse(pm_t, tm_t)
        if init_cox is None: init_cox, init_aux = lc.detach(), la.detach()
        w_c = 0.5 * lc / (init_cox + 1e-8)
        w_a = 0.5 * la / (init_aux + 1e-8)
        l2  = sum(p.pow(2).sum() for p in dqsurv.parameters())
        loss = w_c * lc + w_a * la + 1e-4 * l2

        opt_d.zero_grad(); loss.backward(); opt_d.step()

        # Validation
        if (ep+1) % 20 == 0:
            dqsurv.eval()
            val_haz = []
            with torch.no_grad():
                for i in va:
                    xc = torch.tensor(X[i, :n_reg], dtype=torch.float32).unsqueeze(1).to(DEVICE)
                    xh = torch.tensor(X_gtex[0, :n_reg], dtype=torch.float32).unsqueeze(1).to(DEVICE)
                    hl, _ = health_model(xh, edge_index)
                    lh, _, _ = dqsurv(xc, edge_index, hl)
                    val_haz.append(lh.item())
            ci = c_index(np.array(val_haz), St[va], Ev[va])
            if ci > best_ci:
                best_ci = ci
                best_ds = {k: v.clone() for k, v in dqsurv.state_dict().items()}
            if (ep+1) % 40 == 0:
                print(f"  {cname} Epoch[{ep+1}/{EPOCHS_FINETUNE}] "
                      f"Loss={loss.item():.4f}  Val C-index={ci:.4f}")

    # Test set
    if best_ds:
        dqsurv.load_state_dict(best_ds)
    dqsurv.eval()
    test_haz = []
    with torch.no_grad():
        for i in te:
            xc = torch.tensor(X[i, :n_reg], dtype=torch.float32).unsqueeze(1).to(DEVICE)
            xh = torch.tensor(X_gtex[0, :n_reg], dtype=torch.float32).unsqueeze(1).to(DEVICE)
            hl, _ = health_model(xh, edge_index)
            lh, _, _ = dqsurv(xc, edge_index, hl)
            test_haz.append(lh.item())

    ci_test = c_index(np.array(test_haz), St[te], Ev[te])
    results[cname] = {"n": len(X), "c_index": round(ci_test, 4)}
    print(f"  {cname}  test C-index = {ci_test:.4f}  (n={len(X)})")
    torch.save(best_ds or dqsurv.state_dict(), OUT_DIR / f"DQSurv_{cname}.pth")

# ============================================================
# micro C-index (the paper's main metric)
# ============================================================
total_n   = sum(v["n"] for v in results.values())
micro_c   = sum(v["n"] * v["c_index"] for v in results.values()) / total_n

print("\n" + "="*55)
print("Final results")
print("="*55)
for c, v in results.items():
    print(f"  {c:5s}  C-index={v['c_index']:.4f}  (n={v['n']})")
print(f"\n  micro C-index = {micro_c:.4f}")
print(f"  Reported in the paper = 0.661")

results["micro_c_index"] = round(micro_c, 4)
with open(OUT_DIR / "results.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"\nResults saved to {OUT_DIR}/results.json")
print("Training finished.")
heartbeat.stop()
ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
print(f"[{ts}] heartbeat timer stopped", flush=True)
