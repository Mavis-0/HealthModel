import random
import time
from pathlib import Path
from urllib.error import HTTPError, URLError

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.datasets import fetch_openml
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

OPENML_DATA_ID = 45087  # "Colon" (Alon et al. 1999): 62 samples x 2000 genes
OPENML_DATA_NAME = "Colon"
OPENML_DATA_VERSION = 1
CSV_MIRROR_URLS = [
    "https://mldata-static.ml.tu-berlin.de/repository/data/download/csv/colon-cancer-kent-ridge/",
    "https://mldata-static.ml.tu-berlin.de/repository/data/download/csv/colon-cancer-kent-ridge",
]
LOCAL_DATA_CANDIDATES = [
    Path("colon-cancer-kent-ridge.csv"),
    Path("data/colon-cancer-kent-ridge.csv"),
    Path("colon.csv"),
    Path("data/colon.csv"),
]
CV_SPLITS = 10
CV_RANDOM_STATE = 42
SEARCH_RANDOM_SEED = 42
STARTING_RATIO = 0.1
NO_IMPROVEMENT_PATIENCE = 3
MAX_RANDOM_STARTS = 20


def _load_from_openml() -> tuple[pd.DataFrame, pd.Series]:
    """Try OpenML API by ID, then by name/version."""
    try:
        data = fetch_openml(data_id=OPENML_DATA_ID, as_frame=True, parser="auto")
        print(f"Data source: OpenML API (data_id={OPENML_DATA_ID})")
        return data.data, data.target
    except (HTTPError, URLError, TimeoutError, OSError) as err:
        print(f"Download by data_id failed: {err}")
        print("Falling back to download by dataset name and version...")

    data = fetch_openml(
        name=OPENML_DATA_NAME,
        version=OPENML_DATA_VERSION,
        as_frame=True,
        parser="auto",
    )
    print(
        f"Data source: OpenML API (name='{OPENML_DATA_NAME}', version={OPENML_DATA_VERSION})"
    )
    return data.data, data.target


def _load_from_csv_mirrors() -> tuple[pd.DataFrame, pd.Series]:
    """Try mirror URLs that directly host CSV content."""
    for url in CSV_MIRROR_URLS:
        try:
            df = pd.read_csv(url, header=None)
            print(f"Data source: CSV mirror ({url})")
            return df.iloc[:, :-1], df.iloc[:, -1]
        except Exception as err:
            print(f"CSV mirror failed: {url} | {err}")

    raise RuntimeError("All CSV mirrors are unavailable.")


def _load_from_local_csv() -> tuple[pd.DataFrame, pd.Series]:
    """Try manually downloaded local CSV files."""
    for path in LOCAL_DATA_CANDIDATES:
        if path.exists():
            df = pd.read_csv(path, header=None)
            print(f"Data source: local file ({path})")
            return df.iloc[:, :-1], df.iloc[:, -1]

    raise RuntimeError(
        "Could not load the Colon dataset from OpenML or a CSV mirror. "
        "Download colon-cancer-kent-ridge.csv into the repository root or data/ and try again."
    )


def load_real_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load Colon dataset with robust fallback paths."""
    print("Loading the Colon dataset (about 2000 features)...")

    try:
        X, y = _load_from_openml()
    except (HTTPError, URLError, TimeoutError, OSError) as err:
        print(f"Download by name also failed: {err}")
        print("Trying the CSV mirrors...")
        try:
            X, y = _load_from_csv_mirrors()
        except RuntimeError:
            X, y = _load_from_local_csv()

    y_encoded = LabelEncoder().fit_transform(y)
    y_series = pd.Series(y_encoded, name="target")

    print(f"Data loaded. Samples: {X.shape[0]}, features: {X.shape[1]}")
    return X, y_series


def get_t_test_ranking(X: pd.DataFrame, y: pd.Series) -> np.ndarray:
    """Rank features by absolute t-test statistic."""
    X_val = X.values
    y_val = y.values
    t_scores = []

    for feature_idx in range(X_val.shape[1]):
        group0 = X_val[y_val == 0, feature_idx]
        group1 = X_val[y_val == 1, feature_idx]
        t_stat, _ = stats.ttest_ind(group0, group1)
        t_scores.append(abs(t_stat))

    return np.argsort(t_scores)[::-1]


def rifs_algorithm(
    X: pd.DataFrame,
    y: pd.Series,
    p_starting: float = STARTING_RATIO,
    n_repeats: int = NO_IMPROVEMENT_PATIENCE,
) -> tuple[list[int], float]:
    """Run the RIFS incremental feature selection process."""
    X_arr = X.values
    y_arr = y.values
    n_features = X_arr.shape[1]

    print("Ranking features by t-test...")
    ranked_indices = get_t_test_ranking(X, y)

    num_start_points = max(1, int(n_features * p_starting))
    start_candidates = list(range(num_start_points))
    random.Random(SEARCH_RANDOM_SEED).shuffle(start_candidates)
    test_starts = start_candidates[:MAX_RANDOM_STARTS]

    best_overall_acc = 0.0
    best_feature_subset: list[int] = []
    clf_search = KNeighborsClassifier(n_neighbors=1)
    cv = StratifiedKFold(
        n_splits=CV_SPLITS, shuffle=True, random_state=CV_RANDOM_STATE
    )

    print(f"Starting the RIFS search: incremental selection from {len(test_starts)} random starting points...")

    for i, start_rank_idx in enumerate(test_starts, start=1):
        current_subset = [int(ranked_indices[start_rank_idx])]
        current_best_acc = float(
            np.mean(cross_val_score(clf_search, X_arr[:, current_subset], y_arr, cv=cv))
        )
        no_improvement_count = 0

        for next_feat_rank in range(n_features):
            feat_idx = int(ranked_indices[next_feat_rank])
            if feat_idx in current_subset:
                continue

            candidate_subset = current_subset + [feat_idx]
            acc = float(
                np.mean(
                    cross_val_score(clf_search, X_arr[:, candidate_subset], y_arr, cv=cv)
                )
            )

            if acc > current_best_acc:
                current_best_acc = acc
                current_subset = candidate_subset
                no_improvement_count = 0
            else:
                no_improvement_count += 1

            if no_improvement_count >= n_repeats:
                break

        if current_best_acc > best_overall_acc:
            best_overall_acc = current_best_acc
            best_feature_subset = current_subset

        print(
            f"Progress: {i}/{len(test_starts)} | start rank: {start_rank_idx} "
            f"| best Acc so far: {best_overall_acc:.4f}"
        )

    return best_feature_subset, best_overall_acc


def evaluate_final(X: pd.DataFrame, y: pd.Series, feature_indices: list[int]) -> None:
    """Evaluate selected features with multiple classifiers."""
    X_sel = X.values[:, feature_indices]
    models = {
        "1-NN": KNeighborsClassifier(n_neighbors=1),
        "SVM (Linear)": SVC(kernel="linear"),
        "Naive Bayes": GaussianNB(),
    }
    cv = StratifiedKFold(
        n_splits=CV_SPLITS, shuffle=True, random_state=CV_RANDOM_STATE
    )

    print("\n--- RIFS result on the Colon dataset ---")
    for name, clf in models.items():
        acc = np.mean(cross_val_score(clf, X_sel, y.values, cv=cv))
        print(f"{name} accuracy: {acc:.4f}")


def main() -> None:
    X_raw, y = load_real_data()
    X_scaled = pd.DataFrame(
        StandardScaler().fit_transform(X_raw),
        columns=X_raw.columns,
    )

    start_time = time.time()
    best_feats, best_acc = rifs_algorithm(
        X_scaled, y, p_starting=STARTING_RATIO, n_repeats=NO_IMPROVEMENT_PATIENCE
    )

    print(f"\nSearch finished. Features selected: {len(best_feats)} | RIFS search Acc: {best_acc:.4f}")
    evaluate_final(X_scaled, y, best_feats)
    print(f"Total time: {time.time() - start_time:.2f}s")


if __name__ == "__main__":
    main()
    