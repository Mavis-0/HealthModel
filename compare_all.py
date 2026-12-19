from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC
from sklearn.feature_selection import RFE
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.io import loadmat
from scipy.stats import spearmanr, ttest_ind
import warnings
warnings.filterwarnings('ignore')

_BENCHMARK_HUMAN = Path(__file__).resolve().parent / "datasets" / "benchmark" / "human"
_BENCHMARK_MOUSE = Path(__file__).resolve().parent / "datasets" / "benchmark" / "mouse"
_DATA_DIR = _BENCHMARK_HUMAN


# ══════════════════════════════════════════════════
# 1. Dataset loading
# ══════════════════════════════════════════════════
def _normalize_binary_labels(y_arr):
    y_flat = np.asarray(y_arr).ravel()
    if np.any(y_flat == -1):
        return pd.Series(np.where(y_flat == -1, 0, 1).astype(int))
    return pd.Series(y_flat.astype(int))


def load_mat_dataset(path):
    mat = loadmat(path)
    x_key = "X" if "X" in mat else "x"
    y_key = "Y" if "Y" in mat else "y"
    if x_key not in mat or y_key not in mat:
        raise ValueError(f"{path.name} has no X/Y variables")

    X_arr = np.asarray(mat[x_key], dtype=float)
    y = _normalize_binary_labels(mat[y_key])
    if y.nunique() != 2:
        raise ValueError(
            f"{path.name} has {y.nunique()} classes; this script only supports binary classification"
        )

    n_features = X_arr.shape[1]
    feat_names = [f"f{i}" for i in range(n_features)]
    X_raw = pd.DataFrame(X_arr, columns=feat_names)
    scaler = StandardScaler()
    X = pd.DataFrame(scaler.fit_transform(X_raw), columns=feat_names)
    return X, y


def _parse_cls_labels(path):
    labels = None
    for line in path.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) == 3 and all(p.replace("-", "").isdigit() for p in parts):
            continue
        ints = []
        ok = True
        for part in parts:
            try:
                ints.append(int(float(part)))
            except ValueError:
                ok = False
                break
        if ok and len(ints) > 3:
            labels = ints
    if labels is None:
        raise ValueError(f"{path.name}: could not parse class labels")
    return labels


def load_gsea_res_dataset(res_path, cls_path):
    labels = _parse_cls_labels(cls_path)
    n_samples = len(labels)

    lines = res_path.read_text().splitlines()
    data_start = None
    for i, line in enumerate(lines):
        if line.strip().isdigit():
            data_start = i + 1
            break
    if data_start is None:
        raise ValueError(f"{res_path.name} is missing the gene-count line")

    gene_names = []
    rows = []
    for line in lines[data_start:]:
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 4:
            continue
        gene_names.append(parts[0])
        vals = []
        for j in range(2, min(len(parts), 2 + 2 * n_samples), 2):
            try:
                vals.append(float(parts[j]))
            except ValueError:
                vals.append(np.nan)
        if len(vals) != n_samples:
            continue
        rows.append(vals)

    if not rows:
        raise ValueError(f"{res_path.name}: no expression matrix parsed")

    X_arr = np.asarray(rows, dtype=float).T
    y = pd.Series(labels).astype(int)
    if y.nunique() != 2:
        raise ValueError(
            f"{cls_path.name} has {y.nunique()} classes; this script only supports binary classification"
        )

    feat_names = [f"g{i}" for i in range(X_arr.shape[1])]
    X_raw = pd.DataFrame(X_arr, columns=feat_names)
    scaler = StandardScaler()
    X = pd.DataFrame(scaler.fit_transform(X_raw), columns=feat_names)
    return X, y


def discover_datasets(data_dir=_DATA_DIR):
    datasets = []
    seen_res = set()

    for mat_path in sorted(data_dir.glob("*.mat")):
        datasets.append((mat_path.stem, lambda p=mat_path: load_mat_dataset(p)))

    for cls_path in sorted(data_dir.glob("*.cls")):
        res_path = cls_path.with_suffix(".res")
        if not res_path.exists():
            continue
        seen_res.add(res_path.resolve())
        datasets.append((
            cls_path.stem,
            lambda rp=res_path, cp=cls_path: load_gsea_res_dataset(rp, cp),
        ))

    for res_path in sorted(data_dir.glob("*.res")):
        if res_path.resolve() in seen_res:
            continue
        cls_path = res_path.with_suffix(".cls")
        if cls_path.exists():
            continue
        print(f"  [skipped] {res_path.name} (no matching .cls file)")

    return datasets


# ══════════════════════════════════════════════════
# 2. Evaluation (mAcc = best accuracy among 4 classifiers)
# ══════════════════════════════════════════════════
def calc_macc(X_sub, y, cv=5):
    if isinstance(X_sub, pd.DataFrame):
        X_sub = X_sub.values
    if X_sub.shape[1] == 0:
        return 0.0
    cv_split = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    classifiers = [
        make_pipeline(StandardScaler(), LinearSVC(max_iter=2000)),
        GaussianNB(),
        DecisionTreeClassifier(random_state=42),
        KNeighborsClassifier(n_neighbors=1)
    ]
    scores = []
    for clf in classifiers:
        try:
            s = cross_val_score(clf, X_sub, y, cv=cv_split,
                                scoring='accuracy').mean()
            scores.append(s)
        except Exception:
            scores.append(0.0)
    return max(scores)


# ══════════════════════════════════════════════════
# 3. McTwo
# ══════════════════════════════════════════════════
def mctwo(X, y, relevance_threshold=0.3, redundancy_threshold=0.7):
    scores = {}
    for col in X.columns:
        corr, _ = spearmanr(X[col], y)
        scores[col] = abs(corr)

    relevant = [f for f, s in scores.items() if s > relevance_threshold]

    selected_mcone = []
    for f in sorted(relevant, key=lambda x: scores[x], reverse=True):
        redundant = False
        for s in selected_mcone:
            corr, _ = spearmanr(X[f], X[s])
            if abs(corr) > redundancy_threshold:
                redundant = True
                break
        if not redundant:
            selected_mcone.append(f)

    print(f"  After McOne filter: {len(selected_mcone)} features")

    selected_final = []
    best_score = 0
    candidates = selected_mcone.copy()

    for _ in range(len(candidates)):
        best_new = None
        for f in candidates:
            if f in selected_final:
                continue
            trial = selected_final + [f]
            knn = KNeighborsClassifier(n_neighbors=1)
            score = cross_val_score(
                knn, X[trial].values, y,
                cv=StratifiedKFold(5, shuffle=True, random_state=42),
                scoring='accuracy'
            ).mean()
            if score > best_score:
                best_score = score
                best_new = f
        if best_new is None:
            break
        selected_final.append(best_new)

    return selected_final, best_score


# ══════════════════════════════════════════════════
# 4. RIFS
# ══════════════════════════════════════════════════
def ttest_rank(X, y):
    pos = X[y == 1]
    neg = X[y == 0]
    pvals = []
    for col in X.columns:
        _, p = ttest_ind(pos[col], neg[col])
        pvals.append(p)
    ranked = pd.Series(pvals, index=X.columns).sort_values()
    return ranked.index.tolist()


def sIFS(X, y, ranked_features, start_k, stop_depth=4):
    subset = [ranked_features[start_k]]
    best_subset = subset.copy()
    best_score = calc_macc(X[subset], y)
    decrease_count = 0

    for i in range(start_k + 1, len(ranked_features)):
        f = ranked_features[i]
        trial = subset + [f]
        score = calc_macc(X[trial], y)

        if score >= best_score:
            best_score = score
            subset = trial
            best_subset = trial.copy()
            decrease_count = 0
        else:
            decrease_count += 1
            subset = trial
            if decrease_count >= stop_depth:
                break

    return best_subset, best_score


def rifs(X, y, K_percent=0.3, stop_depth=4):
    ranked = ttest_rank(X, y)
    n_features = len(ranked)
    K = max(1, int(n_features * K_percent))
    start_positions = np.random.choice(n_features, size=K, replace=False)

    best_features = []
    best_score = 0

    for k in start_positions:
        features, score = sIFS(X, y, ranked, int(k), stop_depth)
        if score > best_score:
            best_score = score
            best_features = features

    return best_features, best_score


# ══════════════════════════════════════════════════
# 5. TriVote
# ══════════════════════════════════════════════════
def trivote(X, y, max_runs=10, target_macc=0.92,
            target_fnum=15, keep_ratio=0.3, rfe_features=8):
    best_features = []
    best_macc = 0.0

    for run in range(max_runs):
        cols = X.columns.tolist()
        np.random.shuffle(cols)
        X_s = X[cols]

        svc = LinearSVC(max_iter=2000, random_state=run)
        svc.fit(X_s, y)
        weights = np.abs(svc.coef_[0])
        threshold = np.percentile(weights, (1 - keep_ratio) * 100)
        s1 = X_s.columns[weights >= threshold].tolist()
        if not s1:
            continue

        n_rfe = min(rfe_features, len(s1))
        svc2 = LinearSVC(max_iter=2000, random_state=run)
        rfe = RFE(estimator=svc2, n_features_to_select=n_rfe, step=1)
        rfe.fit(X_s[s1], y)
        s2 = [s1[i] for i, selected in enumerate(rfe.support_) if selected]
        if not s2:
            continue

        macc = calc_macc(X_s[s2], y)

        if macc > best_macc:
            best_macc = macc
            best_features = s2

        if macc >= target_macc and len(s2) <= target_fnum:
            break

    return best_features, best_macc


# ══════════════════════════════════════════════════
# 6. Comparison on one dataset
# ══════════════════════════════════════════════════
def run_comparison(dataset_name, X, y):
    print("\n" + "=" * 60)
    print(f"Dataset: {dataset_name}")
    print("=" * 60)
    print(f"  Samples: {X.shape[0]}")
    print(f"  Features: {X.shape[1]}")
    print(f"  Class counts: {y.value_counts().to_dict()}")

    print("\n" + "─" * 60)
    print("[McTwo] running...")
    mctwo_features, _ = mctwo(X, y)
    mctwo_macc = calc_macc(X[mctwo_features], y)
    print(f"  Features selected: {len(mctwo_features)}")
    print(f"  mAcc (4 classifiers): {mctwo_macc:.4f}")
    print(f"  Selected features: {mctwo_features}")

    print("\n" + "─" * 60)
    print("[RIFS] running...")
    np.random.seed(42)
    rifs_features, _ = rifs(X, y, K_percent=0.3, stop_depth=4)
    rifs_macc = calc_macc(X[rifs_features], y)
    print(f"  Features selected: {len(rifs_features)}")
    print(f"  mAcc (4 classifiers): {rifs_macc:.4f}")
    print(f"  Selected features: {rifs_features}")

    print("\n" + "─" * 60)
    print("[TriVote] running...")
    np.random.seed(42)
    trivote_features, _ = trivote(X, y)
    trivote_macc = calc_macc(X[trivote_features], y)
    print(f"  Features selected: {len(trivote_features)}")
    print(f"  mAcc (4 classifiers): {trivote_macc:.4f}")
    print(f"  Selected features: {trivote_features}")

    print("\n" + "─" * 60)
    print("[Baseline] all features, running...")
    baseline_macc = calc_macc(X, y)
    print(f"  Features: {X.shape[1]}")
    print(f"  mAcc: {baseline_macc:.4f}")

    return {
        "dataset": dataset_name,
        "samples": X.shape[0],
        "features": X.shape[1],
        "baseline_macc": baseline_macc,
        "mctwo_n": len(mctwo_features),
        "mctwo_macc": mctwo_macc,
        "rifs_n": len(rifs_features),
        "rifs_macc": rifs_macc,
        "trivote_n": len(trivote_features),
        "trivote_macc": trivote_macc,
    }


def main():
    print("=" * 60)
    print("Comparison of three feature-selection methods: McTwo / RIFS / TriVote")
    print("=" * 60)
    print(f"\n[data] scanning: {_DATA_DIR}")

    datasets = discover_datasets()
    if not datasets:
        print("  No usable dataset found (*.mat, or a *.cls/*.res pair)")
        return

    print(f"  Found {len(datasets)} dataset(s): "
          f"{', '.join(name for name, _ in datasets)}")

    results = []
    skipped = []

    for name, loader in datasets:
        try:
            X, y = loader()
            results.append(run_comparison(name, X, y))
        except Exception as exc:
            skipped.append((name, str(exc)))
            print(f"\n[skipped] {name}: {exc}")

    print("\n" + "=" * 60)
    print("Summary table")
    print("=" * 60)
    if results:
        summary = pd.DataFrame(results).set_index("dataset")
        summary.columns = [
            "samples", "features", "baseline mAcc",
            "McTwo n", "McTwo mAcc",
            "RIFS n", "RIFS mAcc",
            "TriVote n", "TriVote mAcc",
        ]
        print(summary.round(4).to_string())

    if skipped:
        print("\nSkipped datasets:")
        for name, reason in skipped:
            print(f"  - {name}: {reason}")

    print("\nDONE!")


if __name__ == "__main__":
    main()
