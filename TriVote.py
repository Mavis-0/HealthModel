import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.svm import LinearSVC
from sklearn.feature_selection import RFE
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import warnings
warnings.filterwarnings('ignore')

# ── 1. Load data ──────────────────────────────────────
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)
print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")

# ── 2. Standardize ─────────────────────────────────────
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

# ── 3. Evaluation: mAcc over 4 classifiers ───────────────────
def calc_macc(X_sub, y, cv=5):
    if X_sub.shape[1] == 0:
        return 0.0
    classifiers = [
        make_pipeline(StandardScaler(), LinearSVC(max_iter=2000)),
        GaussianNB(),
        DecisionTreeClassifier(random_state=42),
        KNeighborsClassifier(n_neighbors=1)
    ]
    scores = []
    cv_split = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    for clf in classifiers:
        try:
            s = cross_val_score(clf, X_sub, y, cv=cv_split, scoring='accuracy').mean()
            scores.append(s)
        except:
            scores.append(0.0)
    return max(scores)

# ── 4. Step 1: filter by LinearSVC weights ──────────────────────
def step1_svm_filter(X, y, keep_ratio=0.3):
    svc = LinearSVC(max_iter=2000, random_state=42)
    svc.fit(X, y)
    weights = np.abs(svc.coef_[0])
    threshold = np.percentile(weights, (1 - keep_ratio) * 100)
    selected = X.columns[weights >= threshold].tolist()
    print(f"  Features left after step 1: {len(selected)}")
    return selected

# ── 5. Step 2: SVM-RFE recursive elimination ────────────────────────
def step2_svm_rfe(X, y, n_features=10):
    n_features = min(n_features, X.shape[1])
    svc = LinearSVC(max_iter=2000, random_state=42)
    rfe = RFE(estimator=svc, n_features_to_select=n_features, step=1)
    rfe.fit(X, y)
    selected = X.columns[rfe.support_].tolist()
    print(f"  Features left after step 2: {len(selected)}")
    return selected

# ── 6. Step 3: check accuracy ─────────────────────────────
def step3_validate(X, y, cv=5):
    macc = calc_macc(X, y, cv=cv)
    print(f"  Step 3 accuracy (mAcc): {macc:.4f}")
    return macc

# ── 7. TriVote main function ──────────────────────────────────
def trivote(X, y,
            max_runs=10,
            target_macc=0.90,
            target_fnum=20,
            keep_ratio=0.3,
            rfe_features=10):

    best_features = []
    best_macc = 0.0

    for run in range(max_runs):
        print(f"\n── Round {run+1} ──────────────────────")

        # Shuffle the feature order each round (a random restart)
        cols = X.columns.tolist()
        np.random.shuffle(cols)
        X_shuffled = X[cols]

        # Step 1
        s1 = step1_svm_filter(X_shuffled, y, keep_ratio=keep_ratio)
        if len(s1) == 0:
            print("  Step 1 selected no features; skipping")
            continue

        # Step 2
        n_rfe = min(rfe_features, len(s1))
        s2 = step2_svm_rfe(X_shuffled[s1], y, n_features=n_rfe)
        if len(s2) == 0:
            print("  Step 2 selected no features; skipping")
            continue

        # Step 3
        macc = step3_validate(X_shuffled[s2], y)

        # Update the best solution
        if macc > best_macc:
            best_macc = macc
            best_features = s2
            print(f"  New best: features={len(s2)}, mAcc={macc:.4f}")

        # Stop early once the target is met
        if macc >= target_macc and len(s2) <= target_fnum:
            print(f"\n  Target reached; stopping early.")
            break

    return best_features, best_macc

# ── 8. Run TriVote ────────────────────────────────────
print("\n══════════════════════════════════════")
print("Running TriVote")
print("══════════════════════════════════════")

np.random.seed(42)
final_features, final_macc = trivote(
    X_scaled, y,
    max_runs=10,
    target_macc=0.92,
    target_fnum=15,
    keep_ratio=0.3,
    rfe_features=8
)

# ── 9. Results ───────────────────────────────────────
print(f"\n══════════════════════════════════════")
print(f"Final result")
print(f"══════════════════════════════════════")
print(f"Features selected: {len(final_features)}")
print(f"Final mAcc:        {final_macc:.4f}")
print(f"Selected features:")
for i, f in enumerate(final_features):
    print(f"  {i+1}. {f}")

# ── 10. Compare with all features ──────────────────────────────
print(f"\n── For comparison: accuracy with all {X.shape[1]} features ──")
full_macc = calc_macc(X_scaled, y)
print(f"All-feature mAcc: {full_macc:.4f}")
print(f"TriVote reaches {final_macc:.4f} with {len(final_features)} features")
print(f"Features removed: {X.shape[1]-len(final_features)}")