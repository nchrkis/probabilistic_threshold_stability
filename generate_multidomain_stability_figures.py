"""
generate_multidomain_stability_figures.py

Threshold-Decision Stability of Probabilistic Classifiers:
Multi-Dataset Study

Accompanies the article
    N. Christakis and D. Drikakis,
    "Exact Kullback-Leibler Boundaries for Threshold-Decision Stability in
    Probabilistic Classifiers", submitted to Mathematics (MDPI).

Author:
    Nicholas Christakis

Purpose:
    This single script reproduces every computational result, table and
    figure of the article, including the additional analyses of the revised
    version.

    The study evaluates how threshold decisions from probabilistic classifiers
    change when the training sample grows progressively. For each dataset, each
    repeated-holdout repetition uses a fixed held-out validation set and nested
    training prefixes. Predicted probabilities at consecutive training sizes
    are compared through the Bernoulli Kullback-Leibler (KL) displacement.

Datasets:
    The script expects five preprocessed CSV files in the data directory
    (default: the working directory). Each file must contain a header row, and
    the final column must be the binary target variable.

    1. pdac.csv                Target: cancer = 1, no cancer = 0
    2. credit_card.csv         Target: default payment yes = 1, no = 0
    3. electrical_grid.csv     Target: stable = 0, unstable = 1
    4. machine_failure.csv     Target: failure = 1, no failure = 0
    5. banknotes.csv           Target: forged = 1, not forged = 0

Models:
    1. Logistic regression
    2. Random forest
    3. XGBoost
    4. Artificial neural network (one-hidden-layer MLPClassifier)

Main diagnostic quantities:
    For a validation instance x and consecutive training sizes n and n_next,

        p_prev(x) = predicted probability after training on n samples
        p_curr(x) = predicted probability after training on n_next samples

        D_step(x)          = KL(Bern(p_curr(x)) || Bern(p_prev(x)))
        C_exact(x; tau)    = KL(Bern(tau) || Bern(p_prev(x)))
        C_Pinsker(x; tau)  = 2 * |p_prev(x) - tau|^2
        rho_exact          = D_step / max(C_exact, 1e-12)
        rho_Pinsker        = D_step / max(C_Pinsker, 1e-12)

    If a threshold decision flips, D_step >= C_exact >= C_Pinsker holds up to
    numerical tolerance. These are deterministic implementation checks. The
    substantive empirical quantities are flip incidence, KL displacement,
    boundary-normalised ratios and their relationship to predictive
    performance.

Additional analyses (revised version of the article):
    * repetition-level flip incidence (mean, SD, 95% t-interval), counts of
      comparisons and flips, incidence at the final transition;
    * corrective versus error-introducing flips, with a check of the identity
      (corrective - error-introducing) = N_val * (Acc_k - Acc_{k-1});
    * boundary-coincident flips and sensitivity of median rho_exact to the
      regularisation constant epsilon;
    * margin-based comparison: |dp|, t = |dp| / |p_prev - tau|,
      Phi = rho_exact / t^2 and Spearman correlations (Proposition 2);
    * accuracy of the local limit of the exact/Pinsker ratio (Proposition 1)
      and share of flips inside the 5% range;
    * ANN training diagnostics (iterations, best epoch, class counts of the
      internal early-stopping split, warnings, spread of predictions);
    * the ANN refitted without early stopping (all other settings unchanged);
    * training-only Platt (sigmoid) calibration: three-fold stratified
      cross-validation inside each training prefix, average of the three
      calibrated fold models; the validation set is never used;
    * predictive performance by training size (Figure 9).

Thresholds:
    tau in {0.3, 0.5, 0.7}

Outputs (all written to outputs/<run_id>/):
    run_info.json                              settings, package versions, runtimes
    tables/dataset_summary.csv
    tables/progressive_mc_results_summary.csv
    tables/theorem_points_long.csv
    tables/progressive_summary_by_dataset_model_tau.csv
    tables/overall_stability_by_dataset_model_tau.csv
    tables/final_performance_by_dataset_model_tau.csv
    tables/flip_counts_dispersion_by_dataset_model_tau.csv
    tables/epsilon_sensitivity_by_dataset_model_tau.csv
    tables/epsilon_sensitivity_by_tau.csv
    tables/margin_kl_comparison_by_dataset_model_tau.csv
    tables/margin_kl_comparison_by_tau.csv
    tables/local_limit_bands.csv
    tables/local_limit_band_flips_by_dataset_model.csv
    tables/ann_training_diagnostics.csv
    tables/ann_training_diagnostics_summary.csv
    tables/ann_early_stopping_comparison.csv
    tables/calibration_sensitivity.csv
    tables/performance_by_training_size.csv
    tables/mean_flip_incidence_by_model_tau.csv
    tables/illustrative_flips.csv
    tables/key_results_summary.txt

    figures/fig1_exact_vs_pinsker_boundaries.png
    figures/fig2_flip_incidence_heatmaps_all_thresholds.png
    figures/fig3_median_rho_exact_heatmaps_all_thresholds.png
    figures/fig4_stability_performance_tradeoff_tau0p5.png
    figures/fig5_exact_to_pinsker_boundary_ratio_tau0p5.png
    figures/fig6_progressive_flip_rate_tau0p5.png
    figures/fig7_progressive_kl_displacement_tau0p5.png
    figures/fig8_final_auroc_brier_tau0p5.png
    figures/fig9_performance_and_stability_by_step_tau0p5.png
    figures/supplementary/   (ROC curves and threshold-certificate scatter plots)

Figure colour-scale convention:
    Figure 2 uses one common linear colour range across the three threshold
    panels; Figure 3 uses one common logarithmic normalisation. Equal colours
    therefore represent equal values in all panels.

Reproducibility notes:
    - The global seed is fixed at RANDOM_SEED_GLOBAL = 42 (permutation seed
      42 + dataset index).
    - Each repetition uses the repetition index as the random state of the
      split, of the class-aware prefix ordering and of every model.
    - Feature scaling is fitted on the training pool only and applied to the
      validation set; the same fitted scaler is used for all nested prefixes
      within a repetition.
    - Predicted probabilities are clipped to [1e-12, 1 - 1e-12] before KL
      calculations; inequality checks use tolerance 1e-10.
    - The additional analyses use separate model objects with the same seeds,
      so they do not change any of the main results.
    - The article was produced with Python 3.12.10, NumPy 1.26.4,
      pandas 3.0.0, SciPy 1.11.4, scikit-learn 1.5.1 and XGBoost 2.1.0
      (see requirements.txt). Other XGBoost versions can change the XGBoost
      results in the third decimal place.

Usage:
    python generate_multidomain_stability_figures.py
    python generate_multidomain_stability_figures.py --data-dir path/to/csvs

    Optional switches (the defaults reproduce the article):
        --no-calibration     skip the training-only calibration analysis
        --no-ann-no-es       skip the ANN refitted without early stopping
        --datasets ...       run a subset of the datasets
        --repetitions N      number of repetitions (default 20)
"""

from __future__ import annotations

import argparse
import json
import platform
import time
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402
import xgboost  # noqa: E402

from matplotlib.colors import LogNorm  # noqa: E402
from scipy import stats  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

from sklearn.base import clone  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.model_selection import StratifiedKFold, train_test_split  # noqa: E402
from sklearn.preprocessing import MinMaxScaler  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    roc_curve,
    roc_auc_score,
    accuracy_score,
    recall_score,
    precision_score,
    f1_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
)


# =============================================================================
# SETTINGS
# =============================================================================

RANDOM_SEED_GLOBAL = 42
N_REPETITIONS = 20
VAL_SIZE = 0.30

TAUS = [0.3, 0.5, 0.7]
MAIN_TAU = 0.5

EPS = 1e-12
VIOL_TOL = 1e-10

# Additional analyses
EPS_GRID = [1e-15, 1e-12, 1e-9, 1e-6]   # epsilon-sensitivity of median rho_exact
COINCIDENT_TOL = 1e-15                  # boundary-coincident: |p_prev - tau| <= 1e-15
PHI_BAND = (0.9, 1.1)                   # Phi "close to one"
CALIBRATION_FOLDS = 3
LOCAL_BAND_TOLERANCES = (0.05, 0.10)

warnings.filterwarnings("ignore", category=ConvergenceWarning)

sns.set_style("white")

# Style of Figures 1, 4, 8 and of the supplementary figures (unchanged).
plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 600,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
})

# Style of the revised Figures 2, 3, 5, 6, 7 and 9 (larger fonts, full labels).
REVISED_STYLE = {
    "figure.dpi": 110,
    "savefig.dpi": 600,
    "font.size": 12,
    "axes.titlesize": 13,
    "axes.labelsize": 12.5,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
}


# =============================================================================
# DATASET CONFIGURATION
# =============================================================================

DATASETS = {
    "pdac": {
        "file": "pdac.csv",
        "label": "PDAC",
        "sector": "Medical diagnostics",
        "target_description": "cancer = 1, no cancer = 0",
        "train_sizes": [100, 110, 120, 130, 140],
    },
    "credit_card": {
        "file": "credit_card.csv",
        "label": "Credit card default",
        "sector": "Finance",
        "target_description": "default payment yes = 1, no = 0",
        "train_sizes": [100, 250, 500, 1_000, 2_000],
    },
    "electrical_grid": {
        "file": "electrical_grid.csv",
        "label": "Electrical grid",
        "sector": "Energy systems",
        "target_description": "stable = 0, unstable = 1",
        "train_sizes": [100, 250, 500, 1_000, 2_000],
    },
    "machine_failure": {
        "file": "machine_failure.csv",
        "label": "Machine failure",
        "sector": "Predictive maintenance",
        "target_description": "failure = 1, no failure = 0",
        "train_sizes": [100, 250, 500, 1_000, 2_000],
    },
    "banknotes": {
        "file": "banknotes.csv",
        "label": "Banknote authentication",
        "sector": "Security",
        "target_description": "forged = 1, not forged = 0",
        "train_sizes": [100, 150, 250, 400, 700],
    },
}

# Full order: fixes the permutation seed (42 + index) of every dataset.
ALL_DATASETS = list(DATASETS.keys())

# Datasets of the current run (all five unless --datasets is used).
DATASET_ORDER = list(ALL_DATASETS)
DATASET_LABELS = [DATASETS[k]["label"] for k in DATASET_ORDER]


# =============================================================================
# MODEL CONFIGURATION
# =============================================================================

MODEL_ORDER = ["logreg", "rf", "xgb", "ann"]

MODEL_LABELS = {
    "logreg": "Logistic regression",
    "rf": "Random forest",
    "xgb": "XGBoost",
    "ann": "ANN",
    "ann_noes": "ANN (no early stopping)",
}


# =============================================================================
# OUTPUT DIRECTORIES (set in main)
# =============================================================================

BASE_DIR: Path = Path("outputs")
FIGURES_DIR: Path = BASE_DIR / "figures"
SUPP_FIGURES_DIR: Path = FIGURES_DIR / "supplementary"
TABLES_DIR: Path = BASE_DIR / "tables"


def setup_output_dirs(root: Path) -> None:
    global BASE_DIR, FIGURES_DIR, SUPP_FIGURES_DIR, TABLES_DIR
    run_id = time.strftime("%Y%m%d_%H%M%S")
    BASE_DIR = root / run_id
    FIGURES_DIR = BASE_DIR / "figures"
    SUPP_FIGURES_DIR = FIGURES_DIR / "supplementary"
    TABLES_DIR = BASE_DIR / "tables"
    for directory in [BASE_DIR, FIGURES_DIR, SUPP_FIGURES_DIR, TABLES_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


# =============================================================================
# GENERAL HELPERS
# =============================================================================

def tau_tag(tau: float) -> str:
    return f"tau{str(tau).replace('.', 'p')}"


TARGET_MAPPING = {
    "0": 0, "1": 1, "no": 0, "yes": 1, "false": 0, "true": 1,
    "neg": 0, "pos": 1, "negative": 0, "positive": 1,
    "nocancer": 0, "no-cancer": 0, "no cancer": 0, "cancer": 1, "pdac": 1,
    "stable": 0, "unstable": 1,
    "failure": 1, "machine failure": 1, "no failure": 0, "nofailure": 0,
    "forged": 1, "not forged": 0, "not_forged": 0, "genuine": 0, "authentic": 0,
}


def coerce_binary_target(y: pd.Series) -> np.ndarray:
    """Convert the target column to a numpy array of binary 0/1 labels."""
    y_raw = y.copy()
    if y_raw.dtype == bool:
        return y_raw.astype(int).to_numpy()
    if np.issubdtype(y_raw.dtype, np.number):
        y_num = pd.to_numeric(y_raw, errors="coerce")
        if y_num.isna().any():
            raise ValueError("Target contains NaNs after numeric coercion.")
        unique_values = set(np.unique(y_num))
        if not unique_values.issubset({0, 1}):
            raise ValueError(
                "Numeric target values are not binary 0/1: "
                f"{sorted(list(unique_values))[:20]}"
            )
        return y_num.astype(int).to_numpy()
    y_str = y_raw.astype(str).str.strip().str.lower()
    observed = set(y_str.unique())
    if not observed.issubset(set(TARGET_MAPPING.keys())):
        raise ValueError(f"Unrecognized target labels: {sorted(list(observed))[:30]}")
    return y_str.map(TARGET_MAPPING).astype(int).to_numpy()


def bern_kl(p: np.ndarray, q: np.ndarray, eps: float = EPS) -> np.ndarray:
    """Compute KL(Bern(p) || Bern(q)) elementwise."""
    p = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    q = np.clip(np.asarray(q, dtype=float), eps, 1.0 - eps)
    return p * np.log(p / q) + (1.0 - p) * np.log((1.0 - p) / (1.0 - q))


def stratified_progressive_order(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Class-aware ordering of training-pool indices: shuffled class-0 and class-1
    indices are interleaved so that early prefixes stay close to the full
    training-pool class proportion.
    """
    y = y.astype(int)
    idx0 = np.where(y == 0)[0]
    idx1 = np.where(y == 1)[0]
    rng.shuffle(idx0)
    rng.shuffle(idx1)
    n = len(y)
    p1 = len(idx1) / max(n, 1)
    order = []
    i0 = 0
    i1 = 0
    for k in range(n):
        desired_ones = int(round(p1 * (k + 1)))
        take_one = i1 < desired_ones and i1 < len(idx1)
        if i0 >= len(idx0):
            take_one = True
        if i1 >= len(idx1):
            take_one = False
        if take_one:
            order.append(idx1[i1])
            i1 += 1
        else:
            order.append(idx0[i0])
            i0 += 1
    return np.asarray(order, dtype=int)


def get_training_sizes(pool_size: int, requested_sizes: list[int]) -> np.ndarray:
    """
    Keep requested training sizes that fit inside the training pool.
    If too few are valid, fall back to five increasing sizes.
    """
    valid = sorted({int(s) for s in requested_sizes if 2 <= int(s) < pool_size})
    if len(valid) >= 2:
        return np.asarray(valid, dtype=int)
    lower = max(20, int(0.20 * pool_size))
    upper = max(lower + 1, int(0.95 * pool_size))
    fallback = np.linspace(lower, upper, num=5).astype(int)
    fallback = sorted({int(s) for s in fallback if 2 <= int(s) < pool_size})
    if len(fallback) < 2:
        raise ValueError(f"Training pool too small for progressive study: {pool_size}")
    return np.asarray(fallback, dtype=int)


def build_models(random_state: int) -> dict[str, object]:
    """Build the four probabilistic classifiers used in the study."""
    return {
        "logreg": LogisticRegression(
            max_iter=5_000,
            solver="lbfgs",
            random_state=random_state,
        ),
        "rf": RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1,
        ),
        "xgb": XGBClassifier(
            n_estimators=500,
            max_depth=5,
            learning_rate=0.02,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            random_state=random_state,
            n_jobs=-1,
            eval_metric="logloss",
            verbosity=0,
        ),
        "ann": MLPClassifier(
            hidden_layer_sizes=(20,),
            activation="relu",
            solver="adam",
            max_iter=2_000,
            learning_rate_init=0.01,
            alpha=1e-4,
            random_state=random_state,
            early_stopping=True,
            n_iter_no_change=30,
            validation_fraction=0.15,
        ),
    }


def build_ann_no_early_stopping(random_state: int) -> MLPClassifier:
    """The ANN of build_models with early stopping switched off."""
    return MLPClassifier(
        hidden_layer_sizes=(20,),
        activation="relu",
        solver="adam",
        max_iter=2_000,
        learning_rate_init=0.01,
        alpha=1e-4,
        random_state=random_state,
        early_stopping=False,
        n_iter_no_change=30,
    )


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> dict[str, float]:
    """Compute threshold-dependent and threshold-free metrics."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    two_classes = len(np.unique(y_true)) == 2
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(specificity),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc": float(roc_auc_score(y_true, y_proba)) if two_classes else np.nan,
        "auprc": float(average_precision_score(y_true, y_proba)) if two_classes else np.nan,
        "brier": float(brier_score_loss(y_true, y_proba)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def load_dataset(dataset_key: str, config: dict, data_dir: Path) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """
    Load a preprocessed dataset. The final column is the binary target.
    A complete-case filter is applied and nonnumeric feature columns are
    one-hot encoded.
    """
    path = data_dir / config["file"]
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset file: {path.resolve()}")
    df = pd.read_csv(path).dropna().reset_index(drop=True)
    if df.shape[1] < 2:
        raise ValueError(f"{path} must contain at least one feature and one target column.")
    target_series = df.iloc[:, -1]
    feature_df = df.iloc[:, :-1].copy()
    feature_df = pd.get_dummies(feature_df, drop_first=False)
    feature_df = feature_df.apply(pd.to_numeric, errors="coerce")
    if feature_df.isna().any().any():
        bad_cols = feature_df.columns[feature_df.isna().any()].tolist()
        raise ValueError(
            f"Nonnumeric or NaN feature values remain after preprocessing in {path.name}. "
            f"Problem columns: {bad_cols[:20]}"
        )
    y = coerce_binary_target(target_series)
    unique_y = set(np.unique(y))
    if unique_y != {0, 1}:
        raise ValueError(f"{path.name} target must contain both classes 0 and 1. Found: {unique_y}")
    return feature_df.astype(float), y, df


# =============================================================================
# TRAINING-ONLY PLATT CALIBRATION
# =============================================================================

def _logit(s: np.ndarray) -> np.ndarray:
    s = np.clip(s, 1e-12, 1 - 1e-12)
    return np.log(s / (1 - s))


def calibrated_proba(base, X_train, y_train, X_val, random_state: int):
    """
    Platt (sigmoid) calibration fitted on the training prefix only.

    Three-fold stratified cross-validation inside the prefix: each fold model
    is fitted on two folds, a sigmoid is fitted on the logit of its predicted
    probabilities on the held-out fold, and the three calibrated predictors are
    averaged on the validation set. Returns None if a class has fewer than
    three training examples.
    """
    if np.bincount(y_train, minlength=2).min() < CALIBRATION_FOLDS:
        return None
    skf = StratifiedKFold(n_splits=CALIBRATION_FOLDS, shuffle=True, random_state=random_state)
    out = np.zeros(len(X_val))
    for tr, ho in skf.split(X_train, y_train):
        if len(np.unique(y_train[tr])) < 2:
            return None
        m = clone(base)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(X_train[tr], y_train[tr])
        platt = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        platt.fit(_logit(m.predict_proba(X_train[ho])[:, 1]).reshape(-1, 1), y_train[ho])
        out += platt.predict_proba(_logit(m.predict_proba(X_val)[:, 1]).reshape(-1, 1))[:, 1]
    return out / CALIBRATION_FOLDS


# =============================================================================
# PER-TRANSITION HELPERS
# =============================================================================

def transition_points_frame(
    dataset_key, config, model_key, tau, rep, prev_n, n,
    y_val, p_prev, p_curr, d_step, c_pinsker, c_exact, flip,
) -> pd.DataFrame:
    """Validation-instance diagnostics for one transition and threshold."""
    return pd.DataFrame({
        "dataset": dataset_key,
        "dataset_label": config["label"],
        "sector": config["sector"],
        "model": model_key,
        "model_label": MODEL_LABELS[model_key],
        "tau": tau,
        "rep": rep,
        "train_size_prev": int(prev_n),
        "train_size_curr": int(n),
        "val_row": np.arange(len(y_val), dtype=int),
        "y_true": np.asarray(y_val, dtype=int),
        "p_prev": p_prev,
        "p_curr": p_curr,
        "margin_prev": np.abs(p_prev - tau),
        "flip": flip.astype(int),
        "d_step": d_step,
        "c_pinsker": c_pinsker,
        "c_exact": c_exact,
        "rho_pinsker": d_step / np.maximum(c_pinsker, EPS),
        "rho_exact": d_step / np.maximum(c_exact, EPS),
        "boundary_ratio": c_exact / np.maximum(c_pinsker, EPS),
        "violates_pinsker": ((d_step + VIOL_TOL < c_pinsker) & flip).astype(int),
        "violates_exact": ((d_step + VIOL_TOL < c_exact) & flip).astype(int),
    })


def transition_records(dataset_key, model_key, variant, rep, prev_n, n, y_val, p_prev, p_curr) -> list[dict]:
    """Flip counts, corrective/error-introducing flips and accuracy identity."""
    d_step = bern_kl(p_curr, p_prev)
    rows = []
    for tau in TAUS:
        u0 = p_prev >= tau
        u1 = p_curr >= tau
        flip = u0 != u1
        correct0 = u0.astype(int) == y_val
        correct1 = u1.astype(int) == y_val
        n_corr = int(np.sum(flip & correct1 & ~correct0))
        n_intro = int(np.sum(flip & correct0 & ~correct1))
        acc0 = float(np.mean(correct0))
        acc1 = float(np.mean(correct1))
        rows.append({
            "dataset": dataset_key,
            "model": model_key,
            "variant": variant,
            "rep": rep,
            "train_size_prev": int(prev_n),
            "train_size_curr": int(n),
            "tau": tau,
            "n_val": int(len(y_val)),
            "flips": int(flip.sum()),
            "corrective": n_corr,
            "error_introducing": n_intro,
            "identity_ok": int(n_corr - n_intro == round(len(y_val) * (acc1 - acc0))),
            "d_step_mean": float(d_step.mean()),
        })
    return rows


def flip_only_frame(dataset_key, model_key, rep, prev_n, n, y_val, p_prev, p_curr) -> pd.DataFrame | None:
    """Flipped instances only (used for the ANN without early stopping)."""
    d_step = bern_kl(p_curr, p_prev)
    parts = []
    for tau in TAUS:
        flip = (p_prev >= tau) != (p_curr >= tau)
        if not flip.any():
            continue
        pf = p_prev[flip]
        parts.append(pd.DataFrame({
            "dataset": dataset_key,
            "model": model_key,
            "tau": tau,
            "rep": rep,
            "train_size_prev": int(prev_n),
            "train_size_curr": int(n),
            "y_true": y_val[flip],
            "p_prev": pf,
            "p_curr": p_curr[flip],
            "d_step": d_step[flip],
            "c_exact": bern_kl(np.full_like(pf, tau), pf),
            "c_pinsker": 2.0 * (pf - tau) ** 2,
        }))
    return pd.concat(parts, ignore_index=True) if parts else None


def performance_rows(dataset_key, model_key, variant, rep, n, y_val, proba) -> list[dict]:
    auc = float(roc_auc_score(y_val, proba))
    ap = float(average_precision_score(y_val, proba))
    brier = float(brier_score_loss(y_val, proba))
    return [{
        "dataset": dataset_key,
        "model": model_key,
        "variant": variant,
        "rep": rep,
        "train_size": int(n),
        "tau": tau,
        "auc": auc,
        "ap": ap,
        "brier": brier,
        "accuracy": float(np.mean((proba >= tau).astype(int) == y_val)),
    } for tau in TAUS]


def ann_diagnostic_row(dataset_key, model_key, rep, n, model, X_train, y_train, y_val, proba, wlist) -> dict:
    wcat: dict[str, int] = {}
    for w in wlist:
        wcat[w.category.__name__] = wcat.get(w.category.__name__, 0) + 1
    row = {
        "dataset": dataset_key,
        "model": model_key,
        "rep": rep,
        "train_size": int(n),
        "n_pos_train": int(y_train.sum()),
        "n_iter": int(model.n_iter_),
        "hit_max_iter": int(model.n_iter_ >= model.max_iter),
        "n_warnings": len(wlist),
        "warnings": json.dumps(wcat),
        "proba_sd": float(np.std(proba)),
        "proba_range": float(np.ptp(proba)),
        "proba_max": float(np.max(proba)),
        "auc": float(roc_auc_score(y_val, proba)),
    }
    if getattr(model, "early_stopping", False):
        # The internal split of MLPClassifier is stratified; its class counts are
        # fixed by the stratification and are reconstructed here.
        _, _, _, y_internal = train_test_split(
            X_train, y_train, test_size=model.validation_fraction,
            stratify=y_train, random_state=np.random.RandomState(rep),
        )
        scores = np.asarray(model.validation_scores_)
        row.update({
            "internal_val_size": int(len(y_internal)),
            "internal_val_pos": int(y_internal.sum()),
            "best_epoch": int(np.argmax(scores) + 1),
            "best_internal_acc": float(model.best_validation_score_),
            "first_internal_acc": float(scores[0]),
            "majority_rate_internal": float(max(y_internal.mean(), 1 - y_internal.mean())),
        })
    return row


# =============================================================================
# AGGREGATION HELPERS (MAIN RESULTS)
# =============================================================================

def aggregate_progressive_summary(df_summary: pd.DataFrame) -> pd.DataFrame:
    """Aggregate repetition-level results by dataset, model, threshold and training size."""
    df_ok = df_summary[df_summary["skipped_single_class_prefix"] == 0].copy()
    agg = (
        df_ok
        .groupby(["dataset", "dataset_label", "model", "model_label", "tau", "train_size"], as_index=False)
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            precision_mean=("precision", "mean"),
            precision_std=("precision", "std"),
            recall_mean=("recall", "mean"),
            recall_std=("recall", "std"),
            specificity_mean=("specificity", "mean"),
            specificity_std=("specificity", "std"),
            f1_mean=("f1", "mean"),
            f1_std=("f1", "std"),
            auc_mean=("auc", "mean"),
            auc_std=("auc", "std"),
            auprc_mean=("auprc", "mean"),
            auprc_std=("auprc", "std"),
            brier_mean=("brier", "mean"),
            brier_std=("brier", "std"),
            flip_rate_mean=("flip_rate_step", "mean"),
            flip_rate_std=("flip_rate_step", "std"),
            d_step_mean=("d_step_mean", "mean"),
            d_step_std=("d_step_mean", "std"),
            rho_pinsker_median_mean=("rho_pinsker_median", "mean"),
            rho_pinsker_median_std=("rho_pinsker_median", "std"),
            rho_exact_median_mean=("rho_exact_median", "mean"),
            rho_exact_median_std=("rho_exact_median", "std"),
            flips_sum=("flips_step", "sum"),
            violations_pinsker_sum=("violations_pinsker", "sum"),
            violations_exact_sum=("violations_exact", "sum"),
        )
    )
    return agg


def make_overall_stability_summary(df_points: pd.DataFrame) -> pd.DataFrame:
    """Summarise all validation-instance transition diagnostics by dataset, model and threshold."""
    groups = {key: g for key, g in df_points.groupby(["dataset", "model", "tau"], sort=False)}
    rows = []
    for dataset_key in DATASET_ORDER:
        for model_key in MODEL_ORDER:
            for tau in TAUS:
                df_all = groups.get((dataset_key, model_key, tau), df_points.iloc[0:0])
                df_flip = df_all[df_all["flip"] == 1]
                n_all = len(df_all)
                n_flip = len(df_flip)
                has = n_flip > 0

                def fstat(col, how, q=None):
                    if not has:
                        return np.nan
                    if how == "median":
                        return float(df_flip[col].median())
                    if how == "min":
                        return float(df_flip[col].min())
                    return float(df_flip[col].quantile(q))

                rows.append({
                    "dataset": dataset_key,
                    "dataset_label": DATASETS[dataset_key]["label"],
                    "model": model_key,
                    "model_label": MODEL_LABELS[model_key],
                    "tau": tau,
                    "total_comparisons": n_all,
                    "total_flips": n_flip,
                    "flip_incidence": n_flip / n_all if n_all > 0 else np.nan,
                    "violations_pinsker": int(df_flip["violates_pinsker"].sum()) if has else 0,
                    "violations_exact": int(df_flip["violates_exact"].sum()) if has else 0,
                    "d_step_median_flips": fstat("d_step", "median"),
                    "c_pinsker_median_flips": fstat("c_pinsker", "median"),
                    "c_exact_median_flips": fstat("c_exact", "median"),
                    "rho_pinsker_min": fstat("rho_pinsker", "min"),
                    "rho_pinsker_median": fstat("rho_pinsker", "median"),
                    "rho_pinsker_p10": fstat("rho_pinsker", "q", 0.10),
                    "rho_pinsker_p90": fstat("rho_pinsker", "q", 0.90),
                    "rho_exact_min": fstat("rho_exact", "min"),
                    "rho_exact_median": fstat("rho_exact", "median"),
                    "rho_exact_p10": fstat("rho_exact", "q", 0.10),
                    "rho_exact_p90": fstat("rho_exact", "q", 0.90),
                    "boundary_ratio_median": fstat("boundary_ratio", "median"),
                })
    return pd.DataFrame(rows)


def make_final_performance_table(agg: pd.DataFrame, overall: pd.DataFrame) -> pd.DataFrame:
    """Final-training-size performance for each dataset/model/tau merged with overall stability."""
    rows = []
    for dataset_key in DATASET_ORDER:
        for model_key in MODEL_ORDER:
            for tau in TAUS:
                df = agg[(agg["dataset"] == dataset_key) & (agg["model"] == model_key)
                         & np.isclose(agg["tau"], tau)].copy()
                if df.empty:
                    continue
                final_row = df.loc[df["train_size"].idxmax()].to_dict()
                ov = overall[(overall["dataset"] == dataset_key) & (overall["model"] == model_key)
                             & np.isclose(overall["tau"], tau)]
                if not ov.empty:
                    final_row["flip_incidence"] = float(ov["flip_incidence"].iloc[0])
                    final_row["rho_exact_median_overall"] = float(ov["rho_exact_median"].iloc[0])
                    final_row["rho_pinsker_median_overall"] = float(ov["rho_pinsker_median"].iloc[0])
                else:
                    final_row["flip_incidence"] = np.nan
                    final_row["rho_exact_median_overall"] = np.nan
                    final_row["rho_pinsker_median_overall"] = np.nan
                rows.append(final_row)
    return pd.DataFrame(rows)


# =============================================================================
# ADDITIONAL ANALYSES
# =============================================================================

def add_flip_quantities(f: pd.DataFrame) -> pd.DataFrame:
    """Margin, shift, t, regularised ratios and Phi for flipped instances."""
    f = f.copy()
    f["margin"] = (f["p_prev"] - f["tau"]).abs()
    f["abs_shift"] = (f["p_curr"] - f["p_prev"]).abs()
    f["t"] = f["abs_shift"] / f["margin"].where(f["margin"] > 0)
    f["rho_exact"] = f["d_step"] / np.maximum(f["c_exact"], EPS)
    f["rho_pinsker"] = f["d_step"] / np.maximum(f["c_pinsker"], EPS)
    f["phi"] = f["rho_exact"] / f["t"] ** 2
    f["coincident"] = (f["margin"] <= COINCIDENT_TOL) | (f["c_exact"] <= 0)
    return f


def summarise_flip_counts(trans: pd.DataFrame) -> pd.DataFrame:
    """Counts, repetition-level dispersion, final transition and corrective share."""
    tr = trans[trans["variant"] == "raw"]
    rows = []
    for (d, m, tau), g in tr.groupby(["dataset", "model", "tau"], sort=False):
        by_rep = g.groupby("rep")[["flips", "n_val"]].sum()
        per_rep = 100.0 * by_rep["flips"] / by_rep["n_val"]
        last = g[g["train_size_curr"] == g["train_size_curr"].max()]
        last_rate = 100.0 * last["flips"] / last["n_val"]
        r = len(per_rep)
        sd = per_rep.std(ddof=1)
        half = stats.t.ppf(0.975, r - 1) * sd / np.sqrt(r) if r > 1 else np.nan
        tot = int(g["flips"].sum())
        rows.append({
            "dataset": d,
            "model": m,
            "tau": tau,
            "n_val": int(g["n_val"].iloc[0]),
            "n_repetitions": r,
            "n_transitions": int(len(g)),
            "comparisons": int(g["n_val"].sum()),
            "flips": tot,
            "pooled_pct": 100.0 * tot / g["n_val"].sum(),
            "mean_pct": per_rep.mean(),
            "sd_pct": sd,
            "ci95_lo": per_rep.mean() - half,
            "ci95_hi": per_rep.mean() + half,
            "last_transition_mean_pct": last_rate.mean(),
            "last_transition_sd_pct": last_rate.std(ddof=1),
            "corrective": int(g["corrective"].sum()),
            "error_introducing": int(g["error_introducing"].sum()),
            "corrective_pct": 100.0 * g["corrective"].sum() / tot if tot else np.nan,
            "accuracy_identity_holds": int(g["identity_ok"].all()),
        })
    return pd.DataFrame(rows)


def summarise_epsilon(flips: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for (d, m, tau), g in flips.groupby(["dataset", "model", "tau"], sort=False):
        base = np.median(g["d_step"] / np.maximum(g["c_exact"], 1e-12))
        meds = [np.median(g["d_step"] / np.maximum(g["c_exact"], e)) for e in EPS_GRID]
        excl = g[g["c_exact"] >= 1e-12]
        med_ex = np.median(excl["d_step"] / excl["c_exact"]) if len(excl) else np.nan
        rows.append({
            "dataset": d,
            "model": m,
            "tau": tau,
            "flips": len(g),
            "p_prev_equal_tau": int((g["p_prev"] == tau).sum()),
            "boundary_coincident": int(g["coincident"].sum()),
            "c_exact_below_1e-12": int((g["c_exact"] < 1e-12).sum()),
            "c_exact_below_1e-6": int((g["c_exact"] < 1e-6).sum()),
            "median_rho_exact_eps_1e-12": base,
            "max_rel_change_over_eps_pct": 100.0 * max(abs(v / base - 1) for v in meds),
            "median_rho_exact_excluding_affected": med_ex,
            "rel_change_excluding_affected_pct": 100.0 * abs(med_ex / base - 1),
        })
    cell = pd.DataFrame(rows)
    main = cell[cell["model"].isin(MODEL_ORDER)]
    by_tau = []
    for tau, g in main.groupby("tau"):
        by_tau.append({
            "tau": tau,
            "flips": int(g["flips"].sum()),
            "p_prev_equal_tau": int(g["p_prev_equal_tau"].sum()),
            "boundary_coincident": int(g["boundary_coincident"].sum()),
            "c_exact_below_1e-12": int(g["c_exact_below_1e-12"].sum()),
            "c_exact_below_1e-6": int(g["c_exact_below_1e-6"].sum()),
            "max_rel_change_over_eps_pct": g["max_rel_change_over_eps_pct"].max(),
            "max_rel_change_excluding_affected_pct": g["rel_change_excluding_affected_pct"].max(),
        })
    by_tau = pd.DataFrame(by_tau)
    if not by_tau.empty:
        total = {"tau": "total"}
        for c in by_tau.columns[1:]:
            total[c] = by_tau[c].max() if c.startswith("max_") else int(by_tau[c].sum())
        by_tau = pd.concat([by_tau, pd.DataFrame([total])], ignore_index=True)
    return cell, by_tau


def _phi_outside(g: pd.DataFrame) -> float:
    return 100.0 * ((g["phi"] < PHI_BAND[0]) | (g["phi"] > PHI_BAND[1])).mean()


def summarise_margin(flips: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for (d, m, tau), g in flips.groupby(["dataset", "model", "tau"], sort=False):
        gg = g[~g["coincident"]]
        enough = len(gg) > 2
        rows.append({
            "dataset": d,
            "model": m,
            "tau": tau,
            "flips": len(g),
            "median_abs_shift": gg["abs_shift"].median(),
            "median_t": gg["t"].median(),
            "median_rho_exact": gg["rho_exact"].median(),
            "median_phi": gg["phi"].median(),
            "pct_phi_outside_band": _phi_outside(gg) if len(gg) else np.nan,
            "spearman_rho_abs_shift": stats.spearmanr(gg["rho_exact"], gg["abs_shift"])[0] if enough else np.nan,
            "spearman_rho_t": stats.spearmanr(gg["rho_exact"], gg["t"])[0] if enough else np.nan,
            "violations_rho_ge_t": int((gg["rho_exact"] < gg["t"] * (1 - 1e-9)).sum()),
        })
    cell = pd.DataFrame(rows)
    by_tau = []
    nc = flips[~flips["coincident"]]
    for tau in TAUS:
        c = cell[(cell["tau"] == tau) & cell["model"].isin(MODEL_ORDER) & (cell["flips"] > 0)]
        if c.empty:
            continue
        main_flips = nc[(nc["tau"] == tau) & nc["model"].isin(MODEL_ORDER)]
        all_flips = nc[nc["tau"] == tau]
        by_tau.append({
            "tau": tau,
            "cells_with_flips": len(c),
            "abs_shift_median_min": c["median_abs_shift"].min(),
            "abs_shift_median_max": c["median_abs_shift"].max(),
            "t_median_min": c["median_t"].min(),
            "t_median_max": c["median_t"].max(),
            "rho_median_min": c["median_rho_exact"].min(),
            "rho_median_max": c["median_rho_exact"].max(),
            "phi_median_min": c["median_phi"].min(),
            "phi_median_max": c["median_phi"].max(),
            "pct_phi_outside_main_models": _phi_outside(main_flips),
            "pct_phi_outside_incl_ann_no_es": _phi_outside(all_flips),
            "spearman_rho_abs_shift_min": c["spearman_rho_abs_shift"].min(),
            "spearman_rho_abs_shift_max": c["spearman_rho_abs_shift"].max(),
            "spearman_rho_t_min": c["spearman_rho_t"].min(),
            "violations_rho_ge_t": int(c["violations_rho_ge_t"].sum()),
        })
    return cell, pd.DataFrame(by_tau)


def pinsker_ratio(p0, tau):
    return bern_kl(tau, p0) / (2.0 * (p0 - tau) ** 2)


def _component_around_tau(grid, ok, tau):
    """Contiguous interval of grid points satisfying ok that touches tau."""
    lo_side = grid[(grid < tau)][::-1]
    lo_ok = ok[(grid < tau)][::-1]
    hi_side = grid[(grid > tau)]
    hi_ok = ok[(grid > tau)]
    lo_end = tau
    for p, good in zip(lo_side, lo_ok):
        if not good:
            break
        lo_end = p
    hi_end = tau
    for p, good in zip(hi_side, hi_ok):
        if not good:
            break
        hi_end = p
    return float(lo_end), float(hi_end)


def local_band(tau: float, tol: float) -> tuple[float, float]:
    """Range of p0 around tau where r(p0, tau) lies within tol of its limit."""
    lim = 1.0 / (4.0 * tau * (1.0 - tau))
    grid = np.linspace(1e-4, 1 - 1e-4, 200_001)
    grid = grid[np.abs(grid - tau) > 1e-6]
    ok = np.abs(pinsker_ratio(grid, tau) / lim - 1.0) <= tol
    return _component_around_tau(grid, ok, tau)


def guaranteed_band(tau: float, tol: float) -> tuple[float, float]:
    """Range of p0 certified by the two-sided bounds of Proposition 1."""
    lim = 1.0 / (4.0 * tau * (1.0 - tau))
    grid = np.linspace(1e-4, 1 - 1e-4, 200_001)
    grid = grid[np.abs(grid - tau) > 1e-6]
    lo = np.minimum(grid, tau)
    hi = np.maximum(grid, tau)
    v = lambda s: s * (1.0 - s)  # noqa: E731
    vmax = v(np.clip(0.5, lo, hi))
    vmin = np.minimum(v(lo), v(hi))
    lower_bound = 1.0 / (4.0 * vmax)
    upper_bound = 1.0 / (4.0 * vmin)
    ok = (np.abs(lower_bound / lim - 1.0) <= tol) & (np.abs(upper_bound / lim - 1.0) <= tol)
    return _component_around_tau(grid, ok, tau)


def summarise_local_band(flips: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, cell_rows = [], []
    tol5, tol10 = LOCAL_BAND_TOLERANCES
    for tau in TAUS:
        lo5, hi5 = local_band(tau, tol5)
        glo, ghi = guaranteed_band(tau, tol5)
        lo10, hi10 = local_band(tau, tol10)
        g_all = flips[flips["tau"] == tau]
        g_main = g_all[g_all["model"].isin(MODEL_ORDER)]
        rows.append({
            "tau": tau,
            "limit": 1.0 / (4.0 * tau * (1.0 - tau)),
            "within5_lo": lo5,
            "within5_hi": hi5,
            "guaranteed5_lo": glo,
            "guaranteed5_hi": ghi,
            "within10_lo": lo10,
            "within10_hi": hi10,
            "flips_main_models": len(g_main),
            "pct_flips_inside_5pct_main_models": 100.0 * g_main["p_prev"].between(lo5, hi5).mean() if len(g_main) else np.nan,
            "pct_flips_inside_5pct_incl_ann_no_es": 100.0 * g_all["p_prev"].between(lo5, hi5).mean() if len(g_all) else np.nan,
        })
        for (d, m), gm in g_all.groupby(["dataset", "model"], sort=False):
            cell_rows.append({
                "dataset": d,
                "model": m,
                "tau": tau,
                "flips": len(gm),
                "pct_inside_5pct": 100.0 * gm["p_prev"].between(lo5, hi5).mean(),
            })
    return pd.DataFrame(rows), pd.DataFrame(cell_rows)


def summarise_ann(ann: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (d, m, n), g in ann.groupby(["dataset", "model", "train_size"], sort=False):
        row = {
            "dataset": d,
            "model": m,
            "train_size": n,
            "fits": len(g),
            "n_pos_train_median": g["n_pos_train"].median(),
            "n_iter_median": g["n_iter"].median(),
            "n_iter_min": g["n_iter"].min(),
            "n_iter_max": g["n_iter"].max(),
            "hit_max_iter": int(g["hit_max_iter"].sum()),
            "n_warnings": int(g["n_warnings"].sum()),
            "proba_sd_mean": g["proba_sd"].mean(),
            "proba_max_median": g["proba_max"].median(),
            "auc_mean": g["auc"].mean(),
            "auc_sd": g["auc"].std(ddof=1),
            "reps_auc_below_0p5": int((g["auc"] < 0.5).sum()),
        }
        if "internal_val_size" in g and g["internal_val_size"].notna().any():
            row.update({
                "internal_val_size_median": g["internal_val_size"].median(),
                "internal_val_pos_min": g["internal_val_pos"].min(),
                "internal_val_pos_max": g["internal_val_pos"].max(),
                "best_epoch_median": g["best_epoch"].median(),
                "best_epoch_1_count": int((g["best_epoch"] == 1).sum()),
                "best_internal_acc_median": g["best_internal_acc"].median(),
                "majority_rate_internal_median": g["majority_rate_internal"].median(),
                "fits_best_acc_equal_majority": int(np.isclose(g["best_internal_acc"], g["majority_rate_internal"]).sum()),
            })
        rows.append(row)
    return pd.DataFrame(rows)


def summarise_early_stopping(counts: pd.DataFrame, perf: pd.DataFrame) -> pd.DataFrame:
    rows = []
    c = counts.set_index(["dataset", "model", "tau"])
    final = perf[(perf["variant"] == "raw") & (perf["tau"] == MAIN_TAU)]
    final = final[final.groupby(["dataset", "model"])["train_size"].transform("max") == final["train_size"]]
    auc = final.groupby(["dataset", "model"])["auc"].agg(["mean", "std"])
    for d in DATASET_ORDER:
        for tau in TAUS:
            if (d, "ann", tau) not in c.index or (d, "ann_noes", tau) not in c.index:
                continue
            rows.append({
                "dataset": d,
                "tau": tau,
                "flip_pct_with_early_stopping": c.loc[(d, "ann", tau), "pooled_pct"],
                "flip_pct_without_early_stopping": c.loc[(d, "ann_noes", tau), "pooled_pct"],
                "final_auc_with_early_stopping": auc.loc[(d, "ann"), "mean"],
                "final_auc_sd_with_early_stopping": auc.loc[(d, "ann"), "std"],
                "final_auc_without_early_stopping": auc.loc[(d, "ann_noes"), "mean"],
                "final_auc_sd_without_early_stopping": auc.loc[(d, "ann_noes"), "std"],
            })
    return pd.DataFrame(rows)


def summarise_calibration(trans: pd.DataFrame, perf: pd.DataFrame) -> pd.DataFrame:
    t = trans[trans["model"].isin(MODEL_ORDER)]
    inc = t.groupby(["dataset", "model", "variant", "tau"])[["flips", "n_val"]].sum()
    inc = (100.0 * inc["flips"] / inc["n_val"]).unstack("variant")
    if "platt" not in inc.columns:
        return pd.DataFrame()
    inc = inc.rename(columns={"raw": "flip_pct_uncalibrated", "platt": "flip_pct_platt"})
    inc["change_pp"] = inc["flip_pct_platt"] - inc["flip_pct_uncalibrated"]
    p = perf[perf["model"].isin(MODEL_ORDER)]
    p = p[p.groupby(["dataset", "model", "variant"])["train_size"].transform("max") == p["train_size"]]
    p = p.groupby(["dataset", "model", "variant", "tau"])[["auc", "brier"]].mean().unstack("variant")
    p.columns = [f"final_{a}_{'uncalibrated' if b == 'raw' else b}" for a, b in p.columns]
    out = inc.join(p).reset_index()
    out["dataset"] = pd.Categorical(out["dataset"], DATASET_ORDER, ordered=True)
    out["model"] = pd.Categorical(out["model"], MODEL_ORDER, ordered=True)
    return out.sort_values(["tau", "dataset", "model"]).reset_index(drop=True)


def summarise_performance_by_size(perf: pd.DataFrame) -> pd.DataFrame:
    p = perf[perf["tau"] == MAIN_TAU]
    out = p.groupby(["dataset", "model", "variant", "train_size"])[["auc", "ap", "brier", "accuracy"]].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    return out.reset_index()



def illustrative_flips_table() -> pd.DataFrame:
    """Worked examples of rho_exact = t^2 * Phi for illustrative flips (article Table 2)."""
    examples = [
        (0.5, 0.501, 0.490), (0.5, 0.60, 0.40), (0.5, 0.60, 0.05),
        (0.3, 0.35, 0.25), (0.3, 0.25, 0.35), (0.3, 0.35, 0.02), (0.3, 0.29, 0.60),
    ]
    rows = []
    for tau, p_prev, p_curr in examples:
        d_step = float(bern_kl(np.array([p_curr]), np.array([p_prev]))[0])
        c_exact = float(bern_kl(np.array([tau]), np.array([p_prev]))[0])
        abs_shift = abs(p_curr - p_prev)
        t = abs_shift / abs(p_prev - tau)
        rho = d_step / c_exact
        rows.append({"tau": tau, "p_prev": p_prev, "p_curr": p_curr, "abs_shift": abs_shift,
                     "t": t, "t_squared": t ** 2, "rho_exact": rho, "phi": rho / t ** 2})
    return pd.DataFrame(rows)


def mean_flip_incidence_by_model_tau(overall: pd.DataFrame) -> pd.DataFrame:
    """Unweighted mean flip incidence (%) over the datasets, by model and threshold (article Table 8)."""
    df = overall.copy()
    df["flip_incidence_pct"] = 100.0 * df["flip_incidence"]
    table = (df.groupby(["model", "model_label", "tau"], as_index=False)
               .agg(mean_flip_incidence_pct=("flip_incidence_pct", "mean"),
                    n_datasets=("dataset", "nunique")))
    table["model"] = pd.Categorical(table["model"], categories=MODEL_ORDER, ordered=True)
    return table.sort_values(["model", "tau"]).reset_index(drop=True)

def write_key_results(path: Path, counts, eps_tau, margin_tau, band, cal, ann_sum, es_cmp, overall) -> None:
    lines = ["Key results of the run (all percentages in %)", "=" * 60, ""]
    main_counts = counts[counts["model"].isin(MODEL_ORDER)]
    lines.append(f"Flipped validation instances checked (main models): {int(overall['total_flips'].sum()):,}")
    lines.append(f"Boundary violations (Pinsker / exact): {int(overall['violations_pinsker'].sum())} / "
                 f"{int(overall['violations_exact'].sum())}")
    lines.append(f"Accuracy identity holds in every transition: "
                 f"{bool(counts['accuracy_identity_holds'].all())}")
    lines.append("")
    sel = main_counts[(main_counts["tau"] == MAIN_TAU)]
    lines.append("Flip incidence at tau = 0.5: pooled; mean +/- SD [95% CI]; final transition; corrective share")
    for _, r in sel.iterrows():
        lines.append(f"  {r['dataset']:16s} {r['model']:7s} {r['pooled_pct']:6.2f}; "
                     f"{r['mean_pct']:.2f} +/- {r['sd_pct']:.2f} [{r['ci95_lo']:.2f}, {r['ci95_hi']:.2f}]; "
                     f"{r['last_transition_mean_pct']:.2f} +/- {r['last_transition_sd_pct']:.2f}; "
                     f"{r['corrective_pct']:.1f}")
    lines.append("")
    if not eps_tau.empty:
        lines.append("Epsilon sensitivity by tau:")
        lines.append(eps_tau.to_string(index=False))
        lines.append("")
    if not margin_tau.empty:
        lines.append("Margin versus KL comparison by tau:")
        lines.append(margin_tau.to_string(index=False))
        lines.append("")
    lines.append("Local limit of the exact/Pinsker ratio:")
    lines.append(band.to_string(index=False))
    lines.append("")
    if not cal.empty:
        c5 = cal[cal["tau"] == MAIN_TAU].dropna(subset=["flip_pct_platt"])
        rho, pval = stats.spearmanr(c5["flip_pct_uncalibrated"], c5["flip_pct_platt"])
        no_ann = c5[c5["model"] != "ann"]
        lines.append("Calibration (tau = 0.5): change in flip incidence "
                     f"{c5['change_pp'].min():+.2f} to {c5['change_pp'].max():+.2f} pp "
                     f"(without ANN {no_ann['change_pp'].min():+.2f} to {no_ann['change_pp'].max():+.2f}); "
                     f"Spearman uncalibrated vs calibrated = {rho:.2f} (p = {pval:.2g})")
        lines.append("")
    if not es_cmp.empty:
        lines.append("ANN with versus without early stopping:")
        lines.append(es_cmp.to_string(index=False))
        lines.append("")
    if not ann_sum.empty:
        lines.append("ANN training diagnostics:")
        lines.append(ann_sum.to_string(index=False))
    path.write_text("\n".join(lines), encoding="utf-8")


# =============================================================================
# PLOTTING HELPERS: FIGURES 1, 4, 8 AND SUPPLEMENTARY FIGURES
# =============================================================================

def plot_boundary_figure() -> None:
    """Figure 1: exact Bernoulli threshold boundary versus Pinsker certificate."""
    p_grid = np.linspace(1e-4, 1.0 - 1e-4, 2_000)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for tau in TAUS:
        tau_arr = np.full_like(p_grid, tau)
        c_exact = bern_kl(tau_arr, p_grid)
        c_pinsker = 2.0 * (np.abs(p_grid - tau) ** 2)
        axes[0].plot(p_grid, c_exact, linewidth=2, label=rf"Exact, $\tau={tau}$")
        axes[0].plot(p_grid, c_pinsker, linestyle="--", linewidth=2, label=rf"Pinsker, $\tau={tau}$")
        mask = np.abs(p_grid - tau) > 1e-3
        ratio = c_exact[mask] / np.maximum(c_pinsker[mask], EPS)
        axes[1].plot(p_grid[mask], ratio, linewidth=2, label=rf"$\tau={tau}$")
    axes[0].set_xlabel(r"Reference probability $p_0$")
    axes[0].set_ylabel("Boundary value")
    axes[0].legend()
    axes[1].set_xlabel(r"Reference probability $p_0$")
    axes[1].set_ylabel(r"$C_{\mathrm{exact}}/C_{\mathrm{Pinsker}}$")
    axes[1].set_yscale("log")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_exact_vs_pinsker_boundaries.png", bbox_inches="tight")
    plt.close(fig)


def plot_stability_performance_tradeoff(final_perf: pd.DataFrame) -> None:
    """Figure 4: flip incidence versus final AUROC at tau = 0.5."""
    df = final_perf[np.isclose(final_perf["tau"], MAIN_TAU)].copy()
    df["flip_percent"] = 100.0 * df["flip_incidence"]
    fig, ax = plt.subplots(figsize=(9, 6.2))
    df = df.rename(columns={"model_label": "Model", "dataset_label": "Dataset", "brier_mean": "Brier score"})
    sns.scatterplot(data=df, x="flip_percent", y="auc_mean", hue="Model", style="Dataset",
                    size="Brier score", sizes=(60, 220), alpha=0.85, ax=ax)
    ax.set_xlabel("Flip incidence (%)")
    ax.set_ylabel("Final AUROC")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_stability_performance_tradeoff_tau0p5.png", bbox_inches="tight")
    plt.close(fig)


def plot_final_auroc_brier(final_perf: pd.DataFrame) -> None:
    """Figure 8: final AUROC and Brier score by dataset and model."""
    df = final_perf[np.isclose(final_perf["tau"], MAIN_TAU)].copy()
    df["dataset_label"] = pd.Categorical(df["dataset_label"], categories=DATASET_LABELS, ordered=True)
    df["model_label"] = pd.Categorical(df["model_label"], categories=[MODEL_LABELS[m] for m in MODEL_ORDER],
                                       ordered=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
    sns.pointplot(data=df, x="dataset_label", y="auc_mean", hue="model_label", dodge=0.35, markers="o",
                  errorbar=None, linestyle="none", ax=axes[0])
    axes[0].set_xlabel("")
    axes[0].set_ylabel("AUROC")
    axes[0].set_ylim(0.0, 1.02)
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].legend_.remove()
    sns.pointplot(data=df, x="dataset_label", y="brier_mean", hue="model_label", dodge=0.35, markers="o",
                  errorbar=None, linestyle="none", ax=axes[1])
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Brier score")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig8_final_auroc_brier_tau0p5.png", bbox_inches="tight")
    plt.close(fig)


def aggregate_curves(curves, grid):
    """Interpolate ROC curves to a common FPR grid, preserving the origin (0, 0)."""
    interpolated = []
    for x, y in curves:
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        order = np.argsort(x)
        x = x[order]
        y = y[order]
        x[0] = 0.0
        y[0] = 0.0
        unique_x = [x[0]]
        unique_y = [y[0]]
        for xi, yi in zip(x[1:], y[1:]):
            if xi == unique_x[-1]:
                unique_y[-1] = max(unique_y[-1], yi)
            else:
                unique_x.append(xi)
                unique_y.append(yi)
        y_interp = np.interp(grid, np.asarray(unique_x), np.asarray(unique_y), left=0.0, right=1.0)
        y_interp[grid == 0.0] = 0.0
        interpolated.append(y_interp)
    values = np.vstack(interpolated)
    return values.mean(axis=0), values.std(axis=0)


def save_detail_theorem_scatter(df_flips: pd.DataFrame, dataset_key: str, model_key: str, tau: float) -> None:
    """Supplementary scatter of D_step against C_Pinsker for flipped instances."""
    df = df_flips[(df_flips["dataset"] == dataset_key) & (df_flips["model"] == model_key)
                  & np.isclose(df_flips["tau"], tau)]
    if df.empty:
        return
    x = df["c_pinsker"].to_numpy()
    y = df["d_step"].to_numpy()
    maxv = float(np.nanmax([np.nanmax(x), np.nanmax(y)]))
    if not np.isfinite(maxv) or maxv <= 0:
        maxv = 1.0
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    ax.scatter(x, y, s=8, alpha=0.35)
    ax.plot([0, maxv], [0, maxv], linestyle="--", linewidth=1.2, color="black")
    ax.set_xlabel(r"$C_{\mathrm{Pinsker}}=2|p_{\mathrm{prev}}-\tau|^2$")
    ax.set_ylabel(r"$D_{\mathrm{step}}$")
    fig.tight_layout()
    fig.savefig(SUPP_FIGURES_DIR / f"supp_theorem_{dataset_key}_{model_key}_{tau_tag(tau)}.png",
                bbox_inches="tight")
    plt.close(fig)


def save_detail_roc(curves, dataset_key: str, model_key: str) -> None:
    """Supplementary final ROC curve for a dataset/model pair."""
    if not curves:
        return
    fpr_grid = np.linspace(0.0, 1.0, 201)
    tpr_mean, tpr_std = aggregate_curves(curves, fpr_grid)
    lower = np.clip(tpr_mean - tpr_std, 0.0, 1.0)
    upper = np.clip(tpr_mean + tpr_std, 0.0, 1.0)
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    ax.plot(fpr_grid, tpr_mean, linewidth=2, label="Mean ROC")
    ax.fill_between(fpr_grid, lower, upper, alpha=0.25, label="Std band")
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1, color="gray")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(SUPP_FIGURES_DIR / f"supp_roc_{dataset_key}_{model_key}.png", bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# PLOTTING HELPERS: REVISED FIGURES 2, 3, 5, 6, 7 AND NEW FIGURE 9
# =============================================================================

def _heatmap_matrix(overall: pd.DataFrame, tau: float, value: str) -> pd.DataFrame:
    d = overall[np.isclose(overall["tau"], tau)]
    p = d.pivot(index="dataset", columns="model", values=value)
    p = p.reindex(index=DATASET_ORDER, columns=MODEL_ORDER)
    p.index = [DATASETS[k]["label"] for k in p.index]
    p.columns = [MODEL_LABELS[k] for k in p.columns]
    return p


def _format_heatmap_axis(ax, i: int, tau: float) -> None:
    ax.set_title(rf"$\tau={tau}$")
    ax.set_xlabel("Model")
    ax.set_ylabel("Dataset" if i == 0 else "")
    ax.tick_params(axis="x", rotation=30)
    for lab in ax.get_xticklabels():
        lab.set_ha("right")


def plot_flip_incidence_heatmaps(overall: pd.DataFrame) -> None:
    """Figure 2: flip incidence (%) with one common linear colour scale."""
    mats = [100.0 * _heatmap_matrix(overall, t, "flip_incidence") for t in TAUS]
    vals = np.concatenate([m.to_numpy(float).ravel() for m in mats])
    vals = vals[np.isfinite(vals)]
    vmax = float(vals.max()) if vals.size and vals.max() > 0 else 1.0
    fig, axes = plt.subplots(1, len(TAUS), figsize=(18, 6.2), sharey=True)
    for i, (ax, tau, m) in enumerate(zip(axes, TAUS, mats)):
        last = i == len(TAUS) - 1
        sns.heatmap(m, ax=ax, annot=True, fmt=".2f", cmap="Blues", vmin=0.0, vmax=vmax, cbar=last,
                    cbar_kws={"label": "Flip incidence (%)"} if last else None,
                    linewidths=0.5, linecolor="white", annot_kws={"size": 11})
        _format_heatmap_axis(ax, i, tau)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_flip_incidence_heatmaps_all_thresholds.png", bbox_inches="tight")
    plt.close(fig)


def plot_rho_exact_heatmaps(overall: pd.DataFrame) -> None:
    """Figure 3: median rho_exact with one common logarithmic colour normalisation."""
    mats = [_heatmap_matrix(overall, t, "rho_exact_median") for t in TAUS]
    vals = np.concatenate([m.to_numpy(float).ravel() for m in mats])
    vals = vals[np.isfinite(vals) & (vals > 0)]
    vmin, vmax = (float(vals.min()), float(vals.max())) if vals.size else (1.0, 2.0)
    vmin = max(vmin, EPS)
    if vmax <= vmin:
        vmax = vmin * 10.0
    norm = LogNorm(vmin=vmin, vmax=vmax)
    fig, axes = plt.subplots(1, len(TAUS), figsize=(18, 6.2), sharey=True)
    for i, (ax, tau, m) in enumerate(zip(axes, TAUS, mats)):
        last = i == len(TAUS) - 1
        annot = m.map(lambda x: "" if pd.isna(x) else f"{x:.2f}")
        hm = sns.heatmap(m, ax=ax, annot=annot, fmt="", cmap="viridis", norm=norm, cbar=last,
                         linewidths=0.5, linecolor="white", annot_kws={"size": 11})
        if last:
            hm.collections[0].colorbar.set_label(r"Median $\rho^{\varepsilon}_{\mathrm{exact}}$ (log scale)")
        _format_heatmap_axis(ax, i, tau)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_median_rho_exact_heatmaps_all_thresholds.png", bbox_inches="tight")
    plt.close(fig)


def plot_boundary_ratio_boxplot(df_flips: pd.DataFrame) -> None:
    """Figure 5: C_exact / C_Pinsker for flipped instances at tau = 0.5."""
    df = df_flips[np.isclose(df_flips["tau"], MAIN_TAU) & np.isfinite(df_flips["boundary_ratio"])
                  & (df_flips["boundary_ratio"] > 0)].copy()
    if df.empty:
        print("No flipped points available for boundary-ratio boxplot.")
        return
    df["Dataset"] = pd.Categorical(df["dataset"].map(lambda k: DATASETS[k]["label"]), DATASET_LABELS,
                                   ordered=True)
    df["Model"] = pd.Categorical(df["model"].map(MODEL_LABELS), [MODEL_LABELS[k] for k in MODEL_ORDER],
                                 ordered=True)
    fig, ax = plt.subplots(figsize=(13, 6.5))
    sns.boxplot(data=df, x="Dataset", y="boundary_ratio", hue="Model", ax=ax, showfliers=False, whis=1.5)
    ax.set_yscale("log")
    ax.axhline(1.0, color="grey", lw=1, ls="--")
    ax.set_xlabel("Dataset")
    ax.set_ylabel(r"$C_{\mathrm{exact}}/C_{\mathrm{Pinsker}}$ (flipped instances, $\tau=0.5$)")
    ax.tick_params(axis="x", rotation=20)
    ax.legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_exact_to_pinsker_boundary_ratio_tau0p5.png", bbox_inches="tight")
    plt.close(fig)


def plot_progressive_metric(agg, mean_col, std_col, ylabel, filename, scale=1.0) -> None:
    """Figures 6 and 7: per-transition quantity by dataset at tau = 0.5."""
    df = agg[np.isclose(agg["tau"], MAIN_TAU)]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    axf = axes.ravel()
    for i, dk in enumerate(DATASET_ORDER[:5]):
        ax = axf[i]
        d = df[df["dataset"] == dk]
        sizes = sorted(d["train_size"].unique())
        for mk in MODEL_ORDER:
            m = d[d["model"] == mk].sort_values("train_size")
            m = m[np.isfinite(m[mean_col])]
            if m.empty:
                continue
            x = m["train_size"].to_numpy(float)
            y = scale * m[mean_col].to_numpy(float)
            s = scale * m[std_col].fillna(0).to_numpy(float)
            ax.plot(x, y, marker="o", lw=1.8, label=MODEL_LABELS[mk])
            ax.fill_between(x, np.maximum(y - s, 0), y + s, alpha=0.15)
        ax.set_title(DATASETS[dk]["label"])
        ax.set_xlabel("Training size at end of transition")
        ax.set_ylabel(ylabel)
        ax.set_xticks(sizes[1:])
        ax.tick_params(axis="x", rotation=30)
        ax.set_ylim(bottom=0)
    for j in range(len(DATASET_ORDER[:5]), len(axf)):
        axf[j].axis("off")
    h, lab = axf[0].get_legend_handles_labels()
    axf[-1].legend(h, lab, title="Model", loc="center")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, bbox_inches="tight")
    plt.close(fig)


def plot_performance_and_stability_by_step(agg: pd.DataFrame) -> None:
    """Figure 9: AUROC by training size (top) and flip incidence by transition (bottom)."""
    df = agg[np.isclose(agg["tau"], MAIN_TAU)]
    ncol = len(DATASET_ORDER)
    fig, axes = plt.subplots(2, ncol, figsize=(4.4 * ncol, 8.5), sharex="col", squeeze=False)
    for j, dk in enumerate(DATASET_ORDER):
        d = df[df["dataset"] == dk]
        sizes = sorted(d["train_size"].unique())
        for mk in MODEL_ORDER:
            m = d[d["model"] == mk].sort_values("train_size")
            x = m["train_size"].to_numpy(float)
            a = m["auc_mean"].to_numpy(float)
            sa = m["auc_std"].fillna(0).to_numpy(float)
            axes[0, j].plot(x, a, marker="o", lw=1.8, label=MODEL_LABELS[mk])
            axes[0, j].fill_between(x, a - sa, np.minimum(a + sa, 1), alpha=0.12)
            f = m[np.isfinite(m["flip_rate_mean"])]
            xf = f["train_size"].to_numpy(float)
            y = 100 * f["flip_rate_mean"].to_numpy(float)
            s = 100 * f["flip_rate_std"].fillna(0).to_numpy(float)
            axes[1, j].plot(xf, y, marker="o", lw=1.8)
            axes[1, j].fill_between(xf, np.maximum(y - s, 0), y + s, alpha=0.12)
        axes[0, j].set_title(DATASETS[dk]["label"])
        axes[0, j].axhline(0.5, color="grey", lw=0.8, ls=":")
        axes[1, j].set_xlabel("Training size")
        axes[1, j].set_xticks(sizes)
        axes[1, j].tick_params(axis="x", rotation=40)
        axes[1, j].set_ylim(bottom=0)
    axes[0, 0].set_ylabel("Validation AUROC")
    axes[1, 0].set_ylabel(r"Flip incidence (%), $\tau=0.5$")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, title="Model", loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.12), frameon=True)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(FIGURES_DIR / "fig9_performance_and_stability_by_step_tau0p5.png", bbox_inches="tight")
    plt.close(fig)


def make_all_figures(agg, overall, final_perf, df_flips, final_roc_curves) -> None:
    """Generate all main and supplementary figures."""
    plot_boundary_figure()
    plot_stability_performance_tradeoff(final_perf)
    plot_final_auroc_brier(final_perf)
    with plt.rc_context(REVISED_STYLE):
        plot_flip_incidence_heatmaps(overall)
        plot_rho_exact_heatmaps(overall)
        plot_boundary_ratio_boxplot(df_flips)
        plot_progressive_metric(agg, "flip_rate_mean", "flip_rate_std", r"Flip rate (%), $\tau=0.5$",
                                "fig6_progressive_flip_rate_tau0p5.png", scale=100.0)
        plot_progressive_metric(agg, "d_step_mean", "d_step_std", r"Mean $D_{\mathrm{step}}$ (nats)",
                                "fig7_progressive_kl_displacement_tau0p5.png")
        plot_performance_and_stability_by_step(agg)
    for dataset_key in DATASET_ORDER:
        for model_key in MODEL_ORDER:
            save_detail_roc(final_roc_curves.get((dataset_key, model_key), []), dataset_key, model_key)
            for tau in TAUS:
                save_detail_theorem_scatter(df_flips, dataset_key, model_key, tau)


# =============================================================================
# MAIN EXPERIMENT
# =============================================================================

def empty_transition_values() -> dict:
    keys = ["train_size_prev", "flips_step", "flip_rate_step", "violations_pinsker", "violations_exact",
            "d_step_mean", "d_step_median", "d_step_flips_mean", "c_pinsker_flips_mean",
            "c_exact_flips_mean", "rho_pinsker_min", "rho_pinsker_median", "rho_pinsker_p10",
            "rho_pinsker_p90", "rho_exact_min", "rho_exact_median", "rho_exact_p10", "rho_exact_p90"]
    return {k: np.nan for k in keys}


def main_transition_values(prev_n, n_val, flip, d_step, c_pinsker, c_exact) -> dict:
    """Repetition-level transition summary (as in the original analysis)."""
    violations_pinsker = int(np.sum(flip & (d_step + VIOL_TOL < c_pinsker)))
    violations_exact = int(np.sum(flip & (d_step + VIOL_TOL < c_exact)))
    flips_step = int(np.sum(flip))
    values = empty_transition_values()
    values.update({
        "train_size_prev": int(prev_n),
        "flips_step": flips_step,
        "flip_rate_step": float(flips_step / n_val) if flips_step > 0 else 0.0,
        "violations_pinsker": violations_pinsker,
        "violations_exact": violations_exact,
        "d_step_mean": float(np.mean(d_step)),
        "d_step_median": float(np.median(d_step)),
    })
    if flips_step > 0:
        rho_pinsker = d_step[flip] / np.maximum(c_pinsker[flip], EPS)
        rho_exact = d_step[flip] / np.maximum(c_exact[flip], EPS)
        values.update({
            "d_step_flips_mean": float(np.mean(d_step[flip])),
            "c_pinsker_flips_mean": float(np.mean(c_pinsker[flip])),
            "c_exact_flips_mean": float(np.mean(c_exact[flip])),
            "rho_pinsker_min": float(np.min(rho_pinsker)),
            "rho_pinsker_median": float(np.median(rho_pinsker)),
            "rho_pinsker_p10": float(np.percentile(rho_pinsker, 10)),
            "rho_pinsker_p90": float(np.percentile(rho_pinsker, 90)),
            "rho_exact_min": float(np.min(rho_exact)),
            "rho_exact_median": float(np.median(rho_exact)),
            "rho_exact_p10": float(np.percentile(rho_exact, 10)),
            "rho_exact_p90": float(np.percentile(rho_exact, 90)),
        })
    return values


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Threshold-decision stability study (all results of the article).")
    ap.add_argument("--data-dir", default=".", help="folder with the five CSV files (default: current folder)")
    ap.add_argument("--output-dir", default="outputs", help="root folder for outputs (default: outputs)")
    ap.add_argument("--datasets", nargs="*", default=ALL_DATASETS, choices=ALL_DATASETS,
                    help="subset of datasets (default: all five)")
    ap.add_argument("--repetitions", type=int, default=N_REPETITIONS, help="repetitions (default 20)")
    ap.add_argument("--no-calibration", action="store_true", help="skip the training-only calibration analysis")
    ap.add_argument("--no-ann-no-es", action="store_true", help="skip the ANN refitted without early stopping")
    return ap.parse_args()


def main() -> None:
    global DATASET_ORDER, DATASET_LABELS
    args = parse_args()
    DATASET_ORDER = [k for k in ALL_DATASETS if k in args.datasets]
    DATASET_LABELS = [DATASETS[k]["label"] for k in DATASET_ORDER]
    n_repetitions = int(args.repetitions)
    run_calibration = not args.no_calibration
    run_ann_no_es = not args.no_ann_no_es
    data_dir = Path(args.data_dir)
    setup_output_dirs(Path(args.output_dir))
    t_start = time.time()

    dataset_summary_rows = []
    summary_rows = []
    points_frames: list[pd.DataFrame] = []
    final_roc_curves: dict[tuple[str, str], list] = defaultdict(list)

    trans_rows: list[dict] = []
    perf_rows: list[dict] = []
    ann_rows: list[dict] = []
    noes_flip_frames: list[pd.DataFrame] = []
    runtimes: dict[str, float] = {}

    print("=" * 90)
    print("Multi-domain threshold-decision stability experiment")
    print("=" * 90)
    print(f"Outputs will be written to: {BASE_DIR.resolve()}")
    if n_repetitions != N_REPETITIONS or DATASET_ORDER != ALL_DATASETS:
        print("Note: non-default repetitions or dataset subset; results will differ from the article.")
    print("=" * 90)

    for dataset_key in DATASET_ORDER:
        dataset_index = ALL_DATASETS.index(dataset_key)
        config = DATASETS[dataset_key]
        t_dataset = time.time()
        print(f"Loading dataset: {config['label']} ({config['file']})")
        X_full_raw, y_full, _ = load_dataset(dataset_key, config, data_dir)
        rng_global = np.random.default_rng(RANDOM_SEED_GLOBAL + dataset_index)
        perm = rng_global.permutation(len(y_full))
        X_full_raw = X_full_raw.iloc[perm].reset_index(drop=True)
        y_full = y_full[perm]
        n_total = len(y_full)
        n_features = X_full_raw.shape[1]
        n_positive = int(y_full.sum())
        n_negative = int(n_total - n_positive)
        dataset_summary_rows.append({
            "dataset": dataset_key,
            "dataset_label": config["label"],
            "sector": config["sector"],
            "file": config["file"],
            "n_instances": n_total,
            "n_features_after_encoding": n_features,
            "n_positive": n_positive,
            "n_negative": n_negative,
            "positive_rate": n_positive / n_total,
            "target_description": config["target_description"],
        })
        print(f"  n={n_total:,}, features={n_features:,}, positive={n_positive:,}, negative={n_negative:,}")

        for rep in range(n_repetitions):
            print(f"  Dataset={dataset_key}, repetition {rep + 1}/{n_repetitions} "
                  f"({time.time() - t_dataset:.0f} s)")
            idx_all = np.arange(n_total)
            idx_pool, idx_val = train_test_split(idx_all, test_size=VAL_SIZE, stratify=y_full, random_state=rep)
            X_pool_raw = X_full_raw.iloc[idx_pool].reset_index(drop=True)
            y_pool = y_full[idx_pool]
            X_val_raw = X_full_raw.iloc[idx_val].reset_index(drop=True)
            y_val = y_full[idx_val]
            scaler = MinMaxScaler()
            X_pool = scaler.fit_transform(X_pool_raw.values)
            X_val = scaler.transform(X_val_raw.values)
            order = stratified_progressive_order(y_pool, np.random.default_rng(rep))
            X_pool = X_pool[order]
            y_pool = y_pool[order]
            train_sizes = get_training_sizes(pool_size=len(y_pool), requested_sizes=config["train_sizes"])
            models = build_models(random_state=rep)

            # ------------------------------------------------------------------
            # Main models (and their training-only calibrated versions)
            # ------------------------------------------------------------------
            for model_key, model in models.items():
                prev_proba = None
                prev_n = None
                last_y_proba = None
                prev_platt = None
                prev_platt_n = None

                for n in train_sizes:
                    X_train = X_pool[:n]
                    y_train = y_pool[:n]

                    if len(np.unique(y_train)) < 2:
                        for tau in TAUS:
                            summary_rows.append({
                                "dataset": dataset_key,
                                "dataset_label": config["label"],
                                "model": model_key,
                                "model_label": MODEL_LABELS[model_key],
                                "tau": tau,
                                "rep": rep,
                                "train_size": int(n),
                                "skipped_single_class_prefix": 1,
                            })
                        continue

                    with warnings.catch_warnings(record=True) as wlist:
                        warnings.simplefilter("always")
                        model.fit(X_train, y_train)

                    y_proba = np.clip(model.predict_proba(X_val)[:, 1].astype(float), EPS, 1.0 - EPS)
                    auc_value = float(roc_auc_score(y_val, y_proba))
                    auprc_value = float(average_precision_score(y_val, y_proba))
                    brier_value = float(brier_score_loss(y_val, y_proba))

                    if model_key == "ann":
                        ann_rows.append(ann_diagnostic_row(dataset_key, model_key, rep, n, model,
                                                           X_train, y_train, y_val, y_proba, wlist))
                    perf_rows.extend(performance_rows(dataset_key, model_key, "raw", rep, n, y_val, y_proba))

                    if prev_proba is not None:
                        p_prev = np.clip(prev_proba, EPS, 1.0 - EPS)
                        p_curr = np.clip(y_proba, EPS, 1.0 - EPS)
                        d_step = bern_kl(p_curr, p_prev, eps=EPS)
                        trans_rows.extend(transition_records(dataset_key, model_key, "raw", rep, prev_n, n,
                                                             y_val, p_prev, p_curr))
                    else:
                        p_prev = p_curr = d_step = None

                    for tau in TAUS:
                        y_pred = (y_proba >= tau).astype(int)
                        metrics = compute_metrics(y_true=y_val, y_pred=y_pred, y_proba=y_proba)
                        # Threshold-free metrics are identical for all tau.
                        metrics["auc"] = auc_value
                        metrics["auprc"] = auprc_value
                        metrics["brier"] = brier_value

                        if prev_proba is None:
                            transition_values = empty_transition_values()
                        else:
                            c_pinsker = 2.0 * (np.abs(p_prev - tau) ** 2)
                            c_exact = bern_kl(np.full_like(p_prev, fill_value=tau), p_prev, eps=EPS)
                            flip = (p_prev >= tau).astype(int) != (p_curr >= tau).astype(int)
                            transition_values = main_transition_values(prev_n, len(y_val), flip, d_step,
                                                                        c_pinsker, c_exact)
                            points_frames.append(transition_points_frame(
                                dataset_key, config, model_key, tau, rep, prev_n, n,
                                y_val, p_prev, p_curr, d_step, c_pinsker, c_exact, flip))

                        summary_rows.append({
                            "dataset": dataset_key,
                            "dataset_label": config["label"],
                            "sector": config["sector"],
                            "model": model_key,
                            "model_label": MODEL_LABELS[model_key],
                            "tau": tau,
                            "rep": rep,
                            "train_size": int(n),
                            "skipped_single_class_prefix": 0,
                            **metrics,
                            **transition_values,
                        })

                    prev_proba = y_proba.copy()
                    prev_n = int(n)
                    last_y_proba = y_proba.copy()

                    # Training-only Platt calibration (separate model objects).
                    if run_calibration:
                        pc = calibrated_proba(model, X_train, y_train, X_val, rep)
                        if pc is not None:
                            pc = np.clip(pc, EPS, 1.0 - EPS)
                            perf_rows.extend(performance_rows(dataset_key, model_key, "platt", rep, n, y_val, pc))
                            if prev_platt is not None:
                                trans_rows.extend(transition_records(dataset_key, model_key, "platt", rep,
                                                                     prev_platt_n, n, y_val, prev_platt, pc))
                            prev_platt = pc
                            prev_platt_n = int(n)

                if last_y_proba is not None and len(np.unique(y_val)) == 2:
                    fpr, tpr, _ = roc_curve(y_val, last_y_proba)
                    final_roc_curves[(dataset_key, model_key)].append((fpr, tpr))

            # ------------------------------------------------------------------
            # ANN refitted without early stopping
            # ------------------------------------------------------------------
            if run_ann_no_es:
                model = build_ann_no_early_stopping(rep)
                prev_proba = None
                prev_n = None
                for n in train_sizes:
                    X_train = X_pool[:n]
                    y_train = y_pool[:n]
                    if len(np.unique(y_train)) < 2:
                        continue
                    with warnings.catch_warnings(record=True) as wlist:
                        warnings.simplefilter("always")
                        model.fit(X_train, y_train)
                    y_proba = np.clip(model.predict_proba(X_val)[:, 1].astype(float), EPS, 1.0 - EPS)
                    ann_rows.append(ann_diagnostic_row(dataset_key, "ann_noes", rep, n, model,
                                                       X_train, y_train, y_val, y_proba, wlist))
                    perf_rows.extend(performance_rows(dataset_key, "ann_noes", "raw", rep, n, y_val, y_proba))
                    if prev_proba is not None:
                        trans_rows.extend(transition_records(dataset_key, "ann_noes", "raw", rep, prev_n, n,
                                                             y_val, prev_proba, y_proba))
                        fr = flip_only_frame(dataset_key, "ann_noes", rep, prev_n, n, y_val, prev_proba, y_proba)
                        if fr is not None:
                            noes_flip_frames.append(fr)
                    prev_proba = y_proba
                    prev_n = int(n)

        runtimes[dataset_key] = time.time() - t_dataset
        print(f"  {config['label']} finished in {runtimes[dataset_key]:.0f} s")

    # =========================================================================
    # SAVE MAIN TABLES
    # =========================================================================

    df_dataset_summary = pd.DataFrame(dataset_summary_rows)
    df_summary = pd.DataFrame(summary_rows)
    df_points = pd.concat(points_frames, ignore_index=True)
    del points_frames

    dataset_summary_path = TABLES_DIR / "dataset_summary.csv"
    summary_path = TABLES_DIR / "progressive_mc_results_summary.csv"
    theorem_path = TABLES_DIR / "theorem_points_long.csv"
    df_dataset_summary.to_csv(dataset_summary_path, index=False)
    df_summary.to_csv(summary_path, index=False)
    df_points.to_csv(theorem_path, index=False)

    agg = aggregate_progressive_summary(df_summary)
    overall = make_overall_stability_summary(df_points)
    final_perf = make_final_performance_table(agg, overall)

    agg_path = TABLES_DIR / "progressive_summary_by_dataset_model_tau.csv"
    overall_path = TABLES_DIR / "overall_stability_by_dataset_model_tau.csv"
    final_perf_path = TABLES_DIR / "final_performance_by_dataset_model_tau.csv"
    agg.to_csv(agg_path, index=False)
    overall.to_csv(overall_path, index=False)
    final_perf.to_csv(final_perf_path, index=False)

    # Flipped instances only (main models), used by Figure 5, the supplementary
    # scatter plots and the additional analyses.
    df_flips_main = df_points[df_points["flip"] == 1].reset_index(drop=True)
    del df_points

    # =========================================================================
    # ADDITIONAL ANALYSES
    # =========================================================================

    print("Computing additional analyses ...")
    trans = pd.DataFrame(trans_rows)
    perf = pd.DataFrame(perf_rows)
    ann = pd.DataFrame(ann_rows)

    flip_cols = ["dataset", "model", "tau", "rep", "train_size_prev", "train_size_curr", "y_true",
                 "p_prev", "p_curr", "d_step", "c_exact", "c_pinsker"]
    flips_all = pd.concat([df_flips_main[flip_cols]] + [f[flip_cols] for f in noes_flip_frames],
                          ignore_index=True)
    flips_all = add_flip_quantities(flips_all)

    counts = summarise_flip_counts(trans)
    eps_cell, eps_tau = summarise_epsilon(flips_all)
    margin_cell, margin_tau = summarise_margin(flips_all)
    band, band_cell = summarise_local_band(flips_all)
    ann_sum = summarise_ann(ann) if not ann.empty else pd.DataFrame()
    es_cmp = summarise_early_stopping(counts, perf) if run_ann_no_es else pd.DataFrame()
    cal = summarise_calibration(trans, perf) if run_calibration else pd.DataFrame()
    perf_size = summarise_performance_by_size(perf)

    extra_tables = {
        "flip_counts_dispersion_by_dataset_model_tau.csv": counts,
        "epsilon_sensitivity_by_dataset_model_tau.csv": eps_cell,
        "epsilon_sensitivity_by_tau.csv": eps_tau,
        "margin_kl_comparison_by_dataset_model_tau.csv": margin_cell,
        "margin_kl_comparison_by_tau.csv": margin_tau,
        "local_limit_bands.csv": band,
        "local_limit_band_flips_by_dataset_model.csv": band_cell,
        "ann_training_diagnostics.csv": ann,
        "ann_training_diagnostics_summary.csv": ann_sum,
        "ann_early_stopping_comparison.csv": es_cmp,
        "calibration_sensitivity.csv": cal,
        "performance_by_training_size.csv": perf_size,
        "mean_flip_incidence_by_model_tau.csv": mean_flip_incidence_by_model_tau(overall),
        "illustrative_flips.csv": illustrative_flips_table(),
    }
    for name, table in extra_tables.items():
        if table is not None and not table.empty:
            table.to_csv(TABLES_DIR / name, index=False)
    write_key_results(TABLES_DIR / "key_results_summary.txt", counts, eps_tau, margin_tau, band, cal,
                      ann_sum, es_cmp, overall)

    # =========================================================================
    # GENERATE FIGURES
    # =========================================================================

    print("Generating figures ...")
    make_all_figures(agg=agg, overall=overall, final_perf=final_perf, df_flips=df_flips_main,
                     final_roc_curves=final_roc_curves)

    # =========================================================================
    # RUN INFORMATION
    # =========================================================================

    run_info = {
        "article": "Exact Kullback-Leibler Boundaries for Threshold-Decision Stability in "
                   "Probabilistic Classifiers (submitted to Mathematics)",
        "datasets": DATASET_ORDER,
        "repetitions": n_repetitions,
        "calibration_analysis": run_calibration,
        "ann_without_early_stopping": run_ann_no_es,
        "runtime_seconds_by_dataset": {k: round(v, 1) for k, v in runtimes.items()},
        "runtime_seconds_total": round(time.time() - t_start, 1),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "matplotlib": matplotlib.__version__,
            "seaborn": sns.__version__,
        },
        "machine": f"{platform.platform()} / {platform.processor()}",
    }
    (BASE_DIR / "run_info.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")

    # =========================================================================
    # COMPLETION MESSAGE
    # =========================================================================

    print("=" * 90)
    print("All runs complete.")
    print("=" * 90)
    print(f"Output directory: {BASE_DIR.resolve()}")
    print(f"Dataset summary: {dataset_summary_path}")
    print(f"Progressive summary: {summary_path}")
    print(f"Validation-instance stability data: {theorem_path}")
    print(f"Aggregated progressive summary: {agg_path}")
    print(f"Overall stability summary: {overall_path}")
    print(f"Final performance summary: {final_perf_path}")
    print(f"Additional-analysis tables and key_results_summary.txt: {TABLES_DIR}")
    print(f"Run information (versions, runtimes): {BASE_DIR / 'run_info.json'}")
    print(f"Figures directory: {FIGURES_DIR}")
    print("=" * 90)
    print("Main manuscript figures:")
    for path in sorted(FIGURES_DIR.glob("fig*.png")):
        print(f"  {path.name}")
    print("Supplementary figures:")
    for path in sorted(SUPP_FIGURES_DIR.glob("*.png")):
        print(f"  {path.name}")
    print("=" * 90)


if __name__ == "__main__":
    main()
