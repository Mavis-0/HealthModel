"""
Step 1: data preprocessing
Data folder: datasets/human/

Usage (from the repository root):
    python step1_preprocess.py

Output: processed arrays written to datasets/human/processed/
Expected runtime: 10-20 minutes (mostly reading the large input files)
"""

import pandas as pd
import numpy as np
import pickle
import os
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer

# ============================================================
# Paths
# ============================================================
ROOT = Path(__file__).resolve().parent
HUMAN = ROOT / "datasets" / "human"
RAW   = HUMAN / "raw"
OUT   = HUMAN / "processed"
OUT.mkdir(parents=True, exist_ok=True)

GTEX_EXPR    = RAW / "gtex_RSEM_gene_tpm.gz"
GTEX_PHENO   = RAW / "TcgaTargetGTEX_phenotype.txt.gz"
TCGA_EXPR    = RAW / "tcga_RSEM_gene_tpm.gz"
SURVIVAL_DIR = ROOT / "datasets" / "tcga" / "survival"
POG_EXPR     = RAW / "POG570_TPM_expression.txt.gz"
POG_DEMO     = RAW / "Table_S1_Demographics.xlsx"

CANCER_TYPES = ["BLCA","BRCA","HNSC","KIRC","LGG",
                "LIHC","LUAD","LUSC","OV","STAD"]

# ============================================================
# 1. Load GTEx healthy samples
# ============================================================
print("="*55)
print("[1/5] Loading GTEx healthy-sample expression...")
print("  (large file, about 2-5 minutes)")

gtex = pd.read_csv(GTEX_EXPR, sep="\t", index_col=0, compression="gzip", encoding_errors="ignore")
# rows = genes, columns = samples -> transpose
gtex = gtex.T
print(f"  GTEx raw shape: {gtex.shape}  (samples x genes)")

# Read the phenotype file and keep only GTEx healthy samples
pheno = pd.read_csv(GTEX_PHENO, sep="\t", index_col=0, compression="gzip", encoding_errors="ignore")
print(f"  Phenotype columns: {list(pheno.columns[:8])}")

# Find the column that marks GTEx samples (its name differs between releases)
study_col = None
for col in ["_study", "study", "Dataset", "_dataset"]:
    if col in pheno.columns:
        study_col = col
        break

if study_col:
    healthy_idx = pheno[pheno[study_col].str.upper().str.contains("GTEX", na=False)].index
else:
    # Fallback: GTEx sample IDs start with GTEX
    healthy_idx = gtex.index[gtex.index.str.startswith("GTEX")]

gtex_healthy = gtex.loc[gtex.index.isin(healthy_idx)]

# Drop tissues with fewer than 10 samples (as in the paper)
if study_col and "_primary_site" in pheno.columns:
    site_counts = pheno.loc[pheno.index.isin(healthy_idx), "_primary_site"].value_counts()
    valid_sites  = site_counts[site_counts >= 10].index
    valid_idx    = pheno[pheno["_primary_site"].isin(valid_sites)].index
    gtex_healthy = gtex_healthy.loc[gtex_healthy.index.isin(valid_idx)]

print(f"  GTEx healthy samples (after filtering): {gtex_healthy.shape}")

# ============================================================
# 2. Load TCGA cancer samples
# ============================================================
print("\n[2/5] Loading TCGA cancer-sample expression...")
print("  (large file, about 2-5 minutes)")

tcga = pd.read_csv(TCGA_EXPR, sep="\t", index_col=0, compression="gzip", encoding_errors="ignore")
tcga = tcga.T
print(f"  TCGA raw shape: {tcga.shape}  (samples x genes)")

cancer_data = {}
for cancer in CANCER_TYPES:
    surv_file = SURVIVAL_DIR / f"{cancer}_survival.txt"
    surv = pd.read_csv(surv_file, sep="\t", index_col=0)
    surv = surv.dropna(subset=["OS", "OS.time"])
    common = tcga.index.intersection(surv.index)
    cancer_data[cancer] = {
        "expr": tcga.loc[common],
        "surv_time": surv.loc[common, "OS.time"].values.astype(np.float32),
        "event":     surv.loc[common, "OS"].values.astype(np.float32),
    }
    n_dead = int(surv.loc[common, "OS"].sum())
    print(f"  {cancer}: {len(common)} samples  (deaths={n_dead})")

# ============================================================
# 3. Shared genes and feature selection
# ============================================================
print("\n[3/5] Feature selection...")

# Shared genes
common_genes = gtex_healthy.columns
for cancer in CANCER_TYPES:
    common_genes = common_genes.intersection(cancer_data[cancer]["expr"].columns)
print(f"  Genes shared by GTEx and TCGA: {len(common_genes)}")

gtex_healthy = gtex_healthy[common_genes]
for cancer in CANCER_TYPES:
    cancer_data[cancer]["expr"] = cancer_data[cancer]["expr"][common_genes]

# Keep the 8000 most variable genes (the paper's setting)
n_top = min(8000, len(common_genes))
gene_var  = gtex_healthy.var(axis=0)
top_genes = gene_var.nlargest(n_top).index

gtex_healthy = gtex_healthy[top_genes]
for cancer in CANCER_TYPES:
    cancer_data[cancer]["expr"] = cancer_data[cancer]["expr"][top_genes]
print(f"  High-variance genes kept: {len(top_genes)}")

# Drop genes with more than 15% missing values
miss_rate  = gtex_healthy.isnull().mean(axis=0)
keep_genes = miss_rate[miss_rate <= 0.15].index
gtex_healthy = gtex_healthy[keep_genes]
for cancer in CANCER_TYPES:
    cancer_data[cancer]["expr"] = cancer_data[cancer]["expr"][keep_genes]
print(f"  After missing-value filter: {len(keep_genes)} genes")

# ============================================================
# 4. KNN imputation + z-score standardization
# ============================================================
print("\n[4/5] KNN imputation + z-score standardization (about 5 minutes)...")

imputer = KNNImputer(n_neighbors=5)
scaler  = StandardScaler()

X_gtex = imputer.fit_transform(gtex_healthy.values.astype(np.float32))
X_gtex = scaler.fit_transform(X_gtex)
print(f"  GTEx done: {X_gtex.shape}")

for cancer in CANCER_TYPES:
    X = cancer_data[cancer]["expr"].values.astype(np.float32)
    X = imputer.transform(X)
    X = scaler.transform(X)
    cancer_data[cancer]["X"] = X
    print(f"  {cancer} done: {X.shape}")

# ============================================================
# 5. POG570 (skipped for now; main experiment first)
# ============================================================
print("\n[5/5] Skipping POG570 for now...")
X_pog     = np.zeros((1, len(keep_genes)), dtype=np.float32)
pog_surv  = np.zeros(1, dtype=np.float32)
pog_event = np.zeros(1, dtype=np.float32)

# ============================================================
# Save
# ============================================================
print("\nSaving processed data to datasets/human/processed/...")

np.save(OUT / "gtex_X.npy", X_gtex)

for cancer in CANCER_TYPES:
    np.save(OUT / f"{cancer}_X.npy",    cancer_data[cancer]["X"])
    np.save(OUT / f"{cancer}_surv.npy", cancer_data[cancer]["surv_time"])
    np.save(OUT / f"{cancer}_event.npy",cancer_data[cancer]["event"])

np.save(OUT / "pog570_X.npy",     X_pog)
np.save(OUT / "pog570_surv.npy",  pog_surv)
np.save(OUT / "pog570_event.npy", pog_event)

with open(OUT / "gene_list.txt", "w") as f:
    f.write("\n".join(keep_genes))

with open(OUT / "preprocessor.pkl", "wb") as f:
    pickle.dump({"scaler": scaler, "imputer": imputer,
                 "gene_list": list(keep_genes)}, f)

print("\n" + "="*55)
print("Preprocessing finished.")
print(f"Output folder: {OUT}")
print(f"Genes: {len(keep_genes)}")
print(f"GTEx healthy samples: {X_gtex.shape[0]}")
for cancer in CANCER_TYPES:
    print(f"  {cancer}: {cancer_data[cancer]['X'].shape[0]} samples")
print(f"POG570: {X_pog.shape[0]} samples")
print("\nNext: python step2_train.py")
