import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
from scipy.stats import spearmanr

# ── 1. Load data ──────────────────────────────────────
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)
print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")

# ── 2. McOne: filter irrelevant features ─────────────────────────
def mcone(X, y, relevance_threshold=0.3, redundancy_threshold=0.7):
    # Step 1: drop features weakly associated with the label
    scores = {}
    for col in X.columns:
        corr, _ = spearmanr(X[col], y)
        scores[col] = abs(corr)
    
    relevant = [f for f, s in scores.items() if s > relevance_threshold]
    print(f"\nFeatures left after McOne step 1: {len(relevant)}")
    
    # Step 2: drop features that are redundant with each other
    selected = []
    for f in sorted(relevant, key=lambda x: scores[x], reverse=True):
        redundant = False
        for s in selected:
            corr, _ = spearmanr(X[f], X[s])
            if abs(corr) > redundancy_threshold:
                redundant = True
                break
        if not redundant:
            selected.append(f)
    
    print(f"Features left after McOne step 2: {len(selected)}")
    return selected

# ── 3. Second stage: find a small good feature set with KNN ────────────────
def wrapper_search(X, y, candidates):
    selected = []
    best_score = 0
    
    for _ in range(len(candidates)):
        best_new = None
        for f in candidates:
            if f in selected:
                continue
            trial = selected + [f]
            knn = KNeighborsClassifier(n_neighbors=1)
            score = cross_val_score(
                knn, X[trial], y, cv=5, scoring='accuracy'
            ).mean()
            if score > best_score:
                best_score = score
                best_new = f
        
        if best_new is None:
            break
        selected.append(best_new)
        print(f"  +feature: {best_new[:30]:<30} | accuracy now: {best_score:.4f}")
    
    return selected, best_score

# ── 4. Run ──────────────────────────────────────────
print("\n── McOne filter ──")
candidates = mcone(X, y)

print("\n── Searching for the best feature set ──")
final_features, final_score = wrapper_search(X, y, candidates)

print(f"\n══════════════════════════════")
print(f"Features selected: {len(final_features)}")
print(f"Final accuracy:    {final_score:.4f}")
print(f"Selected features: {final_features}")
