"""Train a leak-free Elastic Net epigenetic clock on GSE40279 and evaluate once on GSE87571."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pyaging as pya
import statsmodels.api as sm
from scipy.stats import f_oneway, mannwhitneyu, pearsonr, ttest_ind, ttest_rel, wilcoxon
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import ElasticNet, enet_path
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

try:
    from src.predict import predict_age as predict_age_from_weights
    from src.utils import get_peak_rss_mb
except ImportError:
    from predict import predict_age as predict_age_from_weights
    from utils import get_peak_rss_mb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

RANDOM_STATE = 42
TOP_K_CPGS = 5000
L1_RATIOS = [0.005, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7]
N_ALPHAS = 20
ALPHA_EPS = 2e-4
ALPHA_MIN_CAP = 0.025
N_BOOTSTRAP = 2000
CELL_TYPES = ["B", "NK", "CD4T", "CD8T", "Mono", "Neutro", "Eosino"]
IEAA_CELL_COVARS = ["B", "NK", "CD4T", "CD8T", "Mono", "Eosino"]


class TopAbsCorrSelector(BaseEstimator, TransformerMixin):
    """Select the top-k features by absolute Pearson correlation with y in chunks."""

    def __init__(self, k: int = TOP_K_CPGS, chunk_size: int = 50_000) -> None:
        self.k = k
        self.chunk_size = chunk_size

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TopAbsCorrSelector":
        y_arr = np.asarray(y, dtype=np.float64)
        if np.isnan(y_arr).any():
            raise ValueError("TopAbsCorrSelector requires NaN-free target y.")
        yc = y_arr - y_arr.mean()
        y_ss = float(np.dot(yc, yc))
        n_features = X.shape[1]
        r_abs = np.empty(n_features, dtype=np.float64)

        for start in range(0, n_features, self.chunk_size):
            end = min(start + self.chunk_size, n_features)
            blk = np.asarray(X[:, start:end], dtype=np.float64)
            if np.isnan(blk).any():
                raise ValueError("TopAbsCorrSelector requires NaN-free X; run imputation first.")
            blk -= blk.mean(axis=0, keepdims=True)
            num = blk.T @ yc
            den = np.sqrt((blk ** 2).sum(axis=0) * y_ss)
            r_abs[start:end] = np.abs(
                np.divide(num, den, out=np.zeros(end - start, dtype=np.float64), where=den > 0)
            )

        k_eff = min(self.k, n_features)
        idx = np.argpartition(r_abs, -k_eff)[-k_eff:]
        idx = idx[np.argsort(r_abs[idx])[::-1]]
        self.selected_indices_ = idx
        self.correlations_ = r_abs[idx]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        out = np.asarray(X[:, self.selected_indices_], dtype=np.float64)
        if np.isnan(out).any():
            raise ValueError("TopAbsCorrSelector.transform received NaNs; run imputation first.")
        return out


class ColumnMedianImputer(BaseEstimator, TransformerMixin):
    """Fast median imputer using training medians without copying huge clean arrays unnecessarily."""

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "ColumnMedianImputer":
        n_features = X.shape[1]
        medians = np.empty(n_features, dtype=np.float32)
        chunk = 50_000
        for start in range(0, n_features, chunk):
            end = min(start + chunk, n_features)
            blk = X[:, start:end]
            if np.isnan(blk).any():
                medians[start:end] = np.nanmedian(blk, axis=0).astype(np.float32)
            else:
                medians[start:end] = np.median(blk, axis=0).astype(np.float32)
        self.medians_ = np.nan_to_num(medians, nan=0.5)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not np.isnan(X).any():
            return X
        out = X.copy()
        nan_rows, nan_cols = np.where(np.isnan(out))
        out[nan_rows, nan_cols] = self.medians_[nan_cols]
        return out


class LeakFreeElasticNetCV:
    """Elastic Net clock with imputation, screening, and scaling strictly inside inner CV folds."""

    def __init__(
        self,
        k: int = TOP_K_CPGS,
        l1_ratios: list[float] | None = None,
        n_alphas: int = N_ALPHAS,
        eps: float = ALPHA_EPS,
        alpha_min_cap: float = ALPHA_MIN_CAP,
        n_splits: int = 5,
        max_iter: int = 10_000,
        tol: float = 1e-3,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.k = k
        self.l1_ratios = l1_ratios if l1_ratios is not None else list(L1_RATIOS)
        self.n_alphas = n_alphas
        self.eps = eps
        self.alpha_min_cap = alpha_min_cap
        self.n_splits = n_splits
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LeakFreeElasticNetCV":
        y = np.asarray(y, dtype=np.float64)
        n_bins = min(10, max(2, len(y) // 15))
        bins = pd.qcut(y, q=n_bins, labels=False, duplicates="drop")
        inner_skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)

        y_sd = float(np.std(y))
        alpha_grids = {
            l1: np.geomspace(y_sd / l1, min(self.alpha_min_cap, (y_sd / l1) * self.eps), self.n_alphas)
            for l1 in self.l1_ratios
        }
        sse_sum = {l1: np.zeros(self.n_alphas, dtype=np.float64) for l1 in self.l1_ratios}
        n_val_total = 0

        for in_tr, in_va in inner_skf.split(X, bins):
            imp = ColumnMedianImputer().fit(X[in_tr])
            X_itr = imp.transform(X[in_tr])
            X_iva = imp.transform(X[in_va])

            sel = TopAbsCorrSelector(k=self.k).fit(X_itr, y[in_tr])
            X_itr_sel = sel.transform(X_itr)
            X_iva_sel = sel.transform(X_iva)

            scaler = StandardScaler().fit(X_itr_sel)
            Xs_tr = scaler.transform(X_itr_sel)
            Xs_va = scaler.transform(X_iva_sel)

            y_mean = float(y[in_tr].mean())
            yc_tr = y[in_tr] - y_mean
            for l1 in self.l1_ratios:
                _, coefs, _ = enet_path(
                    Xs_tr,
                    yc_tr,
                    l1_ratio=l1,
                    alphas=alpha_grids[l1],
                    max_iter=self.max_iter,
                    tol=self.tol,
                )
                preds = Xs_va @ coefs + y_mean
                sse_sum[l1] += np.sum((y[in_va][:, None] - preds) ** 2, axis=0)
            n_val_total += len(in_va)

        best_mse = np.inf
        best_l1 = self.l1_ratios[0]
        best_alpha = float(alpha_grids[best_l1][0])
        best_alpha_idx = 0
        grid_summary = []

        for l1 in self.l1_ratios:
            mses = sse_sum[l1] / n_val_total
            idx = int(np.argmin(mses))
            rmse = float(np.sqrt(mses[idx]))
            grid_summary.append(
                {
                    "l1_ratio": float(l1),
                    "best_alpha": float(alpha_grids[l1][idx]),
                    "best_alpha_idx": idx,
                    "inner_rmse": rmse,
                }
            )
            if mses[idx] < best_mse:
                best_mse = float(mses[idx])
                best_l1 = float(l1)
                best_alpha = float(alpha_grids[l1][idx])
                best_alpha_idx = idx

        # Refit full outer training set with frozen inner-CV-selected hyperparameters
        self.imputer_ = ColumnMedianImputer().fit(X)
        X_imp = self.imputer_.transform(X)
        self.selector_ = TopAbsCorrSelector(k=self.k).fit(X_imp, y)
        X_sel = self.selector_.transform(X_imp)
        self.scaler_ = StandardScaler().fit(X_sel)
        Xs = self.scaler_.transform(X_sel)

        self.model_ = ElasticNet(
            alpha=best_alpha,
            l1_ratio=best_l1,
            max_iter=self.max_iter,
            tol=self.tol,
            random_state=self.random_state,
        ).fit(Xs, y)

        self.l1_ratio_ = best_l1
        self.alpha_ = best_alpha
        self.best_alpha_idx_ = best_alpha_idx
        self.inner_cv_rmse_ = float(np.sqrt(best_mse))
        self.grid_summary_ = grid_summary
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_imp = self.imputer_.transform(X)
        X_sel = self.selector_.transform(X_imp)
        Xs = self.scaler_.transform(X_sel)
        return self.model_.predict(Xs)


def bootstrap_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = N_BOOTSTRAP, seed: int = RANDOM_STATE
) -> dict[str, float]:
    """Compute point estimates and 95% bootstrap CIs for clock evaluation metrics."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = y_pred - y_true
    abs_err = np.abs(err)

    mae = float(np.mean(abs_err))
    medae = float(np.median(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    r, p_r = pearsonr(y_true, y_pred)
    bias = float(np.mean(err))
    mae_bias_corr = float(np.mean(np.abs(err - bias)))
    slope, intercept = np.polyfit(y_true, y_pred, 1)

    rng = np.random.default_rng(seed)
    n = len(y_true)
    boot_mae = np.empty(n_boot, dtype=np.float64)
    boot_mae_bc = np.empty(n_boot, dtype=np.float64)
    boot_medae = np.empty(n_boot, dtype=np.float64)
    boot_rmse = np.empty(n_boot, dtype=np.float64)
    boot_r = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        e = yp - yt
        ae = np.abs(e)
        boot_mae[b] = np.mean(ae)
        boot_mae_bc[b] = np.mean(np.abs(e - np.mean(e)))
        boot_medae[b] = np.median(ae)
        boot_rmse[b] = np.sqrt(np.mean(e ** 2))
        boot_r[b] = np.corrcoef(yt, yp)[0, 1]

    return {
        "n": int(n),
        "age_sd": float(np.std(y_true, ddof=1)),
        "mae": mae,
        "mae_ci_low": float(np.percentile(boot_mae, 2.5)),
        "mae_ci_high": float(np.percentile(boot_mae, 97.5)),
        "mae_bias_corrected": mae_bias_corr,
        "mae_bc_ci_low": float(np.percentile(boot_mae_bc, 2.5)),
        "mae_bc_ci_high": float(np.percentile(boot_mae_bc, 97.5)),
        "medae": medae,
        "medae_ci_low": float(np.percentile(boot_medae, 2.5)),
        "medae_ci_high": float(np.percentile(boot_medae, 97.5)),
        "rmse": rmse,
        "rmse_ci_low": float(np.percentile(boot_rmse, 2.5)),
        "rmse_ci_high": float(np.percentile(boot_rmse, 97.5)),
        "pearson_r": float(r),
        "pearson_r_ci_low": float(np.percentile(boot_r, 2.5)),
        "pearson_r_ci_high": float(np.percentile(boot_r, 97.5)),
        "pearson_p": float(p_r),
        "bias": bias,
        "slope": float(slope),
        "intercept": float(intercept),
    }


def oof_linear_recalibration(
    y_true: np.ndarray, y_pred: np.ndarray, n_splits: int = 5, seed: int = RANDOM_STATE
) -> tuple[dict[str, float], np.ndarray]:
    """Evaluate precision after 5-fold CV linear recalibration (y_true ~ y_pred) on target cohort."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    bins = pd.qcut(y_true, q=min(10, len(y_true) // 15), labels=False, duplicates="drop")
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    recal = np.empty_like(y_true)

    for tr, va in skf.split(y_pred, bins):
        s, b = np.polyfit(y_pred[tr], y_true[tr], 1)
        recal[va] = s * y_pred[va] + b

    m = bootstrap_metrics(y_true, recal, seed=seed)
    metrics = {
        "recal_mae": m["mae"],
        "recal_mae_ci_low": m["mae_ci_low"],
        "recal_mae_ci_high": m["mae_ci_high"],
        "recal_medae": m["medae"],
        "recal_rmse": m["rmse"],
        "recal_rmse_ci_low": m["rmse_ci_low"],
        "recal_rmse_ci_high": m["rmse_ci_high"],
    }
    return metrics, recal


def paired_clock_bootstrap(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
    clock_a: str,
    clock_b: str,
    scale_label: str,
    n_boot: int = N_BOOTSTRAP,
    seed: int = RANDOM_STATE,
) -> dict[str, object]:
    """Paired bootstrap CI and paired tests for MAE(A) - MAE(B) and r(A) - r(B) on identical samples."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred_a = np.asarray(y_pred_a, dtype=np.float64)
    y_pred_b = np.asarray(y_pred_b, dtype=np.float64)

    ae_a = np.abs(y_pred_a - y_true)
    ae_b = np.abs(y_pred_b - y_true)
    diff_ae = ae_a - ae_b
    mae_a = float(np.mean(ae_a))
    mae_b = float(np.mean(ae_b))
    delta_mae = float(np.mean(diff_ae))
    r_a = float(pearsonr(y_true, y_pred_a)[0])
    r_b = float(pearsonr(y_true, y_pred_b)[0])
    delta_r = r_a - r_b

    _, paired_t_p = ttest_rel(ae_a, ae_b)
    _, paired_wilcoxon_p = wilcoxon(ae_a, ae_b)

    rng = np.random.default_rng(seed)
    n = len(y_true)
    boot_dmae = np.empty(n_boot, dtype=np.float64)
    boot_dr = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_dmae[b] = np.mean(diff_ae[idx])
        yt = y_true[idx]
        boot_dr[b] = np.corrcoef(yt, y_pred_a[idx])[0, 1] - np.corrcoef(yt, y_pred_b[idx])[0, 1]

    return {
        "scale": scale_label,
        "comparison": f"{clock_a} - {clock_b}",
        "clock_a": clock_a,
        "clock_b": clock_b,
        "n": int(n),
        "mae_a": mae_a,
        "mae_b": mae_b,
        "delta_mae": delta_mae,
        "delta_mae_ci_low": float(np.percentile(boot_dmae, 2.5)),
        "delta_mae_ci_high": float(np.percentile(boot_dmae, 97.5)),
        "paired_t_p": float(paired_t_p),
        "paired_wilcoxon_p": float(paired_wilcoxon_p),
        "r_a": r_a,
        "r_b": r_b,
        "delta_r": delta_r,
        "delta_r_ci_low": float(np.percentile(boot_dr, 2.5)),
        "delta_r_ci_high": float(np.percentile(boot_dr, 97.5)),
    }


def predict_published_clocks(
    X: np.ndarray, probes: list[str], sample_ids: list[str]
) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    """Run Horvath 2013 and Hannum 2013 clocks via pyaging on subsetted probes."""
    clock_names = ["horvath2013", "hannum"]
    needed: set[str] = set()
    coverage: dict[str, dict[str, int]] = {}
    probe_set = set(probes)

    for cname in clock_names:
        model = pya.pred.load_clock(cname, device="cpu", verbose=False)
        feats = set(model.features)
        present = feats & probe_set
        needed.update(feats)
        coverage[cname] = {"total_cpgs": len(feats), "present_cpgs": len(present)}

    idx = [i for i, p in enumerate(probes) if p in needed]
    sub_probes = [probes[i] for i in idx]
    adata = ad.AnnData(X=np.asarray(X[:, idx], dtype=np.float32))
    adata.var_names = sub_probes
    adata.obs_names = sample_ids

    pya.pred.predict_age(adata, clock_names=clock_names, verbose=False)
    return adata.obs[clock_names].copy(), coverage


def estimate_blood_cell_proportions(
    X: np.ndarray,
    probes: list[str],
    train_medians: np.ndarray,
    ref_df: pd.DataFrame,
) -> tuple[pd.DataFrame, int]:
    """Estimate 7 blood cell proportions via EpiDISH Robust Partial Correlations (Huber RLM)."""
    probe_map = {p: i for i, p in enumerate(probes)}
    common = [c for c in ref_df.index if c in probe_map]
    idx = [probe_map[c] for c in common]
    ref_mat = ref_df.loc[common, CELL_TYPES].to_numpy(dtype=np.float64)

    X_sub = np.asarray(X[:, idx], dtype=np.float64).copy()
    if np.isnan(X_sub).any():
        med_sub = train_medians[idx]
        nan_r, nan_c = np.where(np.isnan(X_sub))
        X_sub[nan_r, nan_c] = med_sub[nan_c]

    X_design = sm.add_constant(ref_mat)
    props = np.empty((X_sub.shape[0], len(CELL_TYPES)), dtype=np.float64)
    huber = sm.robust.norms.HuberT(t=1.345)

    for s in range(X_sub.shape[0]):
        fit = sm.RLM(X_sub[s], X_design, M=huber).fit(maxiter=50)
        w = np.clip(fit.params[1:], 0.0, None)
        tot = float(w.sum())
        props[s] = w / tot if tot > 0 else np.full(len(CELL_TYPES), 1.0 / len(CELL_TYPES))

    out_df = pd.DataFrame(props, columns=CELL_TYPES)
    out_df["Gran"] = out_df["Neutro"] + out_df["Eosino"]
    return out_df, len(common)


def compute_ols_residual(
    df: pd.DataFrame, pred_col: str, covar_cols: list[str] | None = None
) -> np.ndarray:
    """Compute OLS residual of predicted age regressed on chronological age (+ optional covariates)."""
    y_pred = df[pred_col].to_numpy(dtype=np.float64)
    cols = ["age"] + (covar_cols if covar_cols is not None else [])
    X_design = sm.add_constant(df[cols].to_numpy(dtype=np.float64))
    fit = sm.OLS(y_pred, X_design).fit()
    return np.asarray(fit.resid, dtype=np.float64)


def run_sex_difference_test(
    df: pd.DataFrame,
    resid: np.ndarray,
    clock_label: str,
    metric_type: str,
    cohort_label: str,
    seed: int = RANDOM_STATE,
) -> dict[str, object]:
    """Compare Male vs Female residual age acceleration with Welch t, MWU, Cohen's d, bootstrap CI."""
    age = df["age"].to_numpy(dtype=np.float64)
    male_mask = df["sex"].to_numpy() == "Male"
    female_mask = df["sex"].to_numpy() == "Female"
    r_male = resid[male_mask]
    r_female = resid[female_mask]

    diff_mean = float(np.mean(r_male) - np.mean(r_female))
    t_stat, t_pval = ttest_ind(r_male, r_female, equal_var=False)
    u_stat, u_pval = mannwhitneyu(r_male, r_female, alternative="two-sided")

    pooled_sd = np.sqrt(
        ((len(r_male) - 1) * np.var(r_male, ddof=1) + (len(r_female) - 1) * np.var(r_female, ddof=1))
        / (len(r_male) + len(r_female) - 2)
    )
    cohens_d = float(diff_mean / pooled_sd) if pooled_sd > 0 else 0.0

    rng = np.random.default_rng(seed)
    boot_diff = np.empty(N_BOOTSTRAP, dtype=np.float64)
    for b in range(N_BOOTSTRAP):
        bm = rng.choice(r_male, size=len(r_male), replace=True)
        bf = rng.choice(r_female, size=len(r_female), replace=True)
        boot_diff[b] = np.mean(bm) - np.mean(bf)

    _, age_p = ttest_ind(age[male_mask], age[female_mask], equal_var=False)

    return {
        "cohort": cohort_label,
        "clock": clock_label,
        "metric": metric_type,
        "n_male": int(male_mask.sum()),
        "n_female": int(female_mask.sum()),
        "male_mean_age": float(np.mean(age[male_mask])),
        "female_mean_age": float(np.mean(age[female_mask])),
        "age_balance_welch_p": float(age_p),
        "male_mean_accel": float(np.mean(r_male)),
        "male_sd_accel": float(np.std(r_male, ddof=1)),
        "female_mean_accel": float(np.mean(r_female)),
        "female_sd_accel": float(np.std(r_female, ddof=1)),
        "diff_male_minus_female": diff_mean,
        "diff_ci_low": float(np.percentile(boot_diff, 2.5)),
        "diff_ci_high": float(np.percentile(boot_diff, 97.5)),
        "cohens_d": cohens_d,
        "welch_t": float(t_stat),
        "welch_p": float(t_pval),
        "mannwhitney_u": float(u_stat),
        "mannwhitney_p": float(u_pval),
        "resid_age_corr": float(pearsonr(age, resid)[0]),
    }


def analyze_cell_composition(df: pd.DataFrame, cohort_label: str) -> list[dict[str, object]]:
    """Summarize cell proportions by age and sex."""
    rows = []
    age = df["age"].to_numpy(dtype=np.float64)
    male_mask = df["sex"].to_numpy() == "Male"
    female_mask = df["sex"].to_numpy() == "Female"
    for cell in CELL_TYPES + ["Gran"]:
        vals = df[cell].to_numpy(dtype=np.float64)
        r_age, p_age = pearsonr(age, vals)
        m_vals = vals[male_mask]
        f_vals = vals[female_mask]
        t_sex, p_sex = ttest_ind(m_vals, f_vals, equal_var=False)
        rows.append(
            {
                "cohort": cohort_label,
                "cell_type": cell,
                "mean": float(np.mean(vals)),
                "sd": float(np.std(vals, ddof=1)),
                "corr_with_age": float(r_age),
                "corr_age_p": float(p_age),
                "male_mean": float(np.mean(m_vals)),
                "female_mean": float(np.mean(f_vals)),
                "diff_male_minus_female": float(np.mean(m_vals) - np.mean(f_vals)),
                "sex_welch_t": float(t_sex),
                "sex_welch_p": float(p_sex),
            }
        )
    return rows


def analyze_gse40279_confounding(train_df: pd.DataFrame) -> list[dict[str, object]]:
    """Quantify age, AgeAccel, and IEAA confounding across ethnicity and source in GSE40279."""
    rows: list[dict[str, object]] = []
    for factor in ["ethnicity", "source"]:
        if factor not in train_df.columns:
            continue
        groups = []
        for level, sub in train_df.groupby(factor):
            groups.append((str(level), sub))

        age_groups = [sub["age"].to_numpy(dtype=np.float64) for _, sub in groups]
        _, age_p = f_oneway(*age_groups)

        for clock_label, accel_col, ieaa_col in [
            ("ElasticNet (OOF CV)", "age_accel_elasticnet_oof", "ieaa_elasticnet_oof"),
            ("Horvath 2013 (pyaging)", "age_accel_horvath2013", "ieaa_horvath2013"),
            ("Hannum 2013 (pyaging)", "age_accel_hannum", "ieaa_hannum"),
        ]:
            accel_groups = [sub[accel_col].to_numpy(dtype=np.float64) for _, sub in groups]
            ieaa_groups = [sub[ieaa_col].to_numpy(dtype=np.float64) for _, sub in groups]
            _, accel_p = f_oneway(*accel_groups)
            _, ieaa_p = f_oneway(*ieaa_groups)
            for level, sub in groups:
                rows.append(
                    {
                        "factor": factor,
                        "level": level,
                        "n": int(len(sub)),
                        "age_mean": float(sub["age"].mean()),
                        "age_sd": float(sub["age"].std(ddof=1)),
                        "age_anova_p": float(age_p),
                        "clock": clock_label,
                        "age_accel_mean": float(sub[accel_col].mean()),
                        "age_accel_sd": float(sub[accel_col].std(ddof=1)),
                        "age_accel_anova_p": float(accel_p),
                        "ieaa_mean": float(sub[ieaa_col].mean()),
                        "ieaa_sd": float(sub[ieaa_col].std(ddof=1)),
                        "ieaa_anova_p": float(ieaa_p),
                    }
                )
    return rows


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    # ------------------------------------------------------------------
    # 1. Platform probe alignment (probe IDs only; no test data opened)
    # ------------------------------------------------------------------
    probes_train = (PROC_DIR / "gse40279_probes.txt").read_text(encoding="utf-8").splitlines()
    probes_test = (PROC_DIR / "gse87571_probes.txt").read_text(encoding="utf-8").splitlines()
    test_probe_set = set(probes_test)
    shared_train_idx = [i for i, p in enumerate(probes_train) if p in test_probe_set]
    shared_probes = [probes_train[i] for i in shared_train_idx]
    n_cg = sum(1 for p in shared_probes if p.startswith("cg"))
    n_ch = sum(1 for p in shared_probes if p.startswith("ch."))
    print(f"[align] Shared autosomal probes: {len(shared_probes):,} (cg*: {n_cg:,}, ch.*: {n_ch:,})")

    ref_df = pd.read_csv(PROC_DIR / "epidish_centDHSbloodDMC.csv").set_index("cpg_id")

    # ------------------------------------------------------------------
    # 2. Load training cohort GSE40279 ONLY
    # ------------------------------------------------------------------
    X_train_full = np.load(PROC_DIR / "gse40279_beta.npy")
    X_train = np.ascontiguousarray(X_train_full[:, shared_train_idx])
    del X_train_full
    gc.collect()

    meta_train = pd.read_csv(PROC_DIR / "gse40279_meta.csv")
    y_train = meta_train["age"].to_numpy(dtype=np.float64)
    age_bins = pd.qcut(y_train, q=10, labels=False)

    print(f"[train] Running 5-fold leak-free nested CV on GSE40279 (n={len(y_train)}, p={X_train.shape[1]:,})...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof_pred = np.empty_like(y_train)
    cv_folds_info = []

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X_train, age_bins), start=1):
        t_f = time.time()
        model = LeakFreeElasticNetCV()
        model.fit(X_train[tr_idx], y_train[tr_idx])
        oof_pred[va_idx] = model.predict(X_train[va_idx])
        en = model.model_
        fold_info = {
            "fold": fold_idx,
            "n_train": int(len(tr_idx)),
            "n_val": int(len(va_idx)),
            "l1_ratio": float(model.l1_ratio_),
            "alpha": float(model.alpha_),
            "best_alpha_idx": int(model.best_alpha_idx_),
            "n_alphas": N_ALPHAS,
            "at_alpha_boundary": bool(model.best_alpha_idx_ in (0, N_ALPHAS - 1)),
            "at_l1_boundary": bool(model.l1_ratio_ in (min(L1_RATIOS), max(L1_RATIOS))),
            "inner_cv_rmse": float(model.inner_cv_rmse_),
            "n_nonzero_cpgs": int(np.sum(en.coef_ != 0)),
            "fold_mae": float(np.mean(np.abs(y_train[va_idx] - oof_pred[va_idx]))),
            "elapsed_s": round(time.time() - t_f, 1),
        }
        cv_folds_info.append(fold_info)
        print(
            f"  fold {fold_idx}: MAE={fold_info['fold_mae']:.3f}, "
            f"l1={fold_info['l1_ratio']}, alpha={fold_info['alpha']:.4f} "
            f"(idx={fold_info['best_alpha_idx']}/{N_ALPHAS-1}), "
            f"nnz={fold_info['n_nonzero_cpgs']} ({fold_info['elapsed_s']}s)"
        )

    oof_metrics = bootstrap_metrics(y_train, oof_pred)
    print(
        f"[train CV] GSE40279 OOF: MAE={oof_metrics['mae']:.3f} "
        f"[{oof_metrics['mae_ci_low']:.3f}, {oof_metrics['mae_ci_high']:.3f}], "
        f"r={oof_metrics['pearson_r']:.4f} "
        f"[{oof_metrics['pearson_r_ci_low']:.4f}, {oof_metrics['pearson_r_ci_high']:.4f}]"
    )

    # Published clocks & EpiDISH cell composition on GSE40279
    pub_train_df, cov_train = predict_published_clocks(
        X_train, shared_probes, meta_train["sample_id"].tolist()
    )
    train_imputer = ColumnMedianImputer().fit(X_train)
    train_cells_df, n_epidish_cpgs = estimate_blood_cell_proportions(
        X_train, shared_probes, train_imputer.medians_, ref_df
    )

    train_out = pd.concat([meta_train.reset_index(drop=True), train_cells_df], axis=1)
    train_out["pred_elasticnet_oof"] = oof_pred
    train_out["pred_horvath2013"] = pub_train_df["horvath2013"].to_numpy()
    train_out["pred_hannum"] = pub_train_df["hannum"].to_numpy()

    for label_key, pred_col in [
        ("elasticnet_oof", "pred_elasticnet_oof"),
        ("horvath2013", "pred_horvath2013"),
        ("hannum", "pred_hannum"),
    ]:
        train_out[f"age_accel_{label_key}"] = compute_ols_residual(train_out, pred_col)
        train_out[f"ieaa_{label_key}"] = compute_ols_residual(train_out, pred_col, IEAA_CELL_COVARS)

    train_out.to_csv(RESULTS_DIR / "gse40279_oof_predictions.csv", index=False)

    confounding_rows = analyze_gse40279_confounding(train_out)
    pd.DataFrame(confounding_rows).to_csv(RESULTS_DIR / "gse40279_confounding.csv", index=False)

    # ------------------------------------------------------------------
    # 3. Fit final frozen Elastic Net model on full GSE40279
    # ------------------------------------------------------------------
    print("[train final] Fitting final leak-free Elastic Net clock on all 656 GSE40279 samples...")
    t_final = time.time()
    final_model = LeakFreeElasticNetCV()
    final_model.fit(X_train, y_train)
    final_en = final_model.model_
    sel_idx = final_model.selector_.selected_indices_
    sel_corrs = final_model.selector_.correlations_
    coefs = final_en.coef_
    nonzero_mask = coefs != 0

    print(
        f"[train final] Done in {time.time() - t_final:.1f}s: "
        f"l1_ratio={final_model.l1_ratio_}, alpha={final_model.alpha_:.4f} "
        f"(idx={final_model.best_alpha_idx_}/{N_ALPHAS-1}), "
        f"n_nonzero_cpgs={int(nonzero_mask.sum())}, intercept={final_en.intercept_:.3f}"
    )

    # Annotate selected CpGs with 450k manifest & verify chrX/chrY overlap in Horvath/Hannum
    manifest = pd.read_csv(PROC_DIR / "cpg_manifest.csv.gz").set_index("IlmnID")
    horvath_cpgs = set(pya.pred.load_clock("horvath2013", device="cpu", verbose=False).features)
    hannum_cpgs = set(pya.pred.load_clock("hannum", device="cpu", verbose=False).features)
    horvath_autosomal = sum(1 for c in horvath_cpgs if c in manifest.index)
    hannum_autosomal = sum(1 for c in hannum_cpgs if c in manifest.index)

    selected_cpg_ids = [shared_probes[i] for i in sel_idx[nonzero_mask]]
    coef_std_nz = coefs[nonzero_mask]
    train_mean_nz = final_model.scaler_.mean_[nonzero_mask]
    train_sd_nz = final_model.scaler_.scale_[nonzero_mask]
    train_median_nz = final_model.imputer_.medians_[sel_idx[nonzero_mask]]
    coef_beta_nz = coef_std_nz / train_sd_nz
    intercept_beta = float(final_en.intercept_ - np.sum(coef_std_nz * train_mean_nz / train_sd_nz))

    coef_df = pd.DataFrame(
        {
            "cpg_id": selected_cpg_ids,
            "coef_beta": coef_beta_nz,
            "abs_coef_beta": np.abs(coef_beta_nz),
            "coef_standardized": coef_std_nz,
            "abs_coef": np.abs(coef_std_nz),
            "train_median": train_median_nz,
            "train_mean": train_mean_nz,
            "train_sd": train_sd_nz,
            "train_abs_corr": sel_corrs[nonzero_mask],
            "in_horvath2013": [c in horvath_cpgs for c in selected_cpg_ids],
            "in_hannum2013": [c in hannum_cpgs for c in selected_cpg_ids],
        }
    ).sort_values("abs_coef", ascending=False)
    coef_df = coef_df.join(manifest, on="cpg_id")
    coef_df.to_csv(RESULTS_DIR / "model_coefficients.csv", index=False)
    coef_df.head(50).to_csv(RESULTS_DIR / "model_top_cpgs.csv", index=False)

    # Export standalone beta-scale clock CSV with folded intercept
    intercept_row = pd.DataFrame(
        [
            {
                "cpg_id": "(Intercept)",
                "coef_beta": intercept_beta,
                "train_median": np.nan,
                "coef_standardized": float(final_en.intercept_),
                "train_mean": np.nan,
                "train_sd": np.nan,
                "in_horvath2013": False,
                "in_hannum2013": False,
                "UCSC_RefGene_Name": "",
            }
        ]
    )
    weights_beta_cols = [
        "cpg_id",
        "coef_beta",
        "train_median",
        "coef_standardized",
        "train_mean",
        "train_sd",
        "in_horvath2013",
        "in_hannum2013",
        "UCSC_RefGene_Name",
    ]
    weights_beta_df = pd.concat([intercept_row, coef_df[weights_beta_cols]], ignore_index=True)
    weights_beta_path = RESULTS_DIR / "clock_weights_beta.csv"
    weights_beta_df.to_csv(weights_beta_path, index=False)
    print(f"[export] Wrote beta-scale clock ({len(coef_df)} CpGs, intercept_beta={intercept_beta:.4f}) to {weights_beta_path}")

    # Free training array before opening external test set
    del X_train
    gc.collect()

    # ------------------------------------------------------------------
    # 4. External test cohort GSE87571 — OPENED ONCE AT THE END
    # ------------------------------------------------------------------
    print("[external test] Opening GSE87571 once for final evaluation...")
    X_test_full = np.load(PROC_DIR / "gse87571_beta.npy")
    test_pos_map = {p: i for i, p in enumerate(probes_test)}
    shared_test_idx = [test_pos_map[p] for p in shared_probes]
    X_test = np.ascontiguousarray(X_test_full[:, shared_test_idx])
    del X_test_full
    gc.collect()

    meta_test = pd.read_csv(PROC_DIR / "gse87571_meta.csv")
    y_test = meta_test["age"].to_numpy(dtype=np.float64)

    pred_test_en = final_model.predict(X_test)
    pred_test_export, export_cov = predict_age_from_weights(X_test, shared_probes, weights_path=weights_beta_path)
    max_export_diff = float(np.max(np.abs(pred_test_en - pred_test_export)))
    assert export_cov["missing_cpgs"] == 0, f"Missing clock CpGs in test cohort: {export_cov}"
    assert max_export_diff < 1e-8, f"Exported beta-scale clock drifted from model.predict(): {max_export_diff}"
    print(f"[export check] Beta-scale CSV prediction matches pipeline.predict() (max |diff| = {max_export_diff:.2e} y)")

    pub_test_df, cov_test = predict_published_clocks(
        X_test, shared_probes, meta_test["sample_id"].tolist()
    )
    test_cells_df, _ = estimate_blood_cell_proportions(
        X_test, shared_probes, final_model.imputer_.medians_, ref_df
    )

    test_out = pd.concat([meta_test.reset_index(drop=True), test_cells_df], axis=1)
    test_out["pred_elasticnet"] = pred_test_en
    test_out["pred_horvath2013"] = pub_test_df["horvath2013"].to_numpy()
    test_out["pred_hannum"] = pub_test_df["hannum"].to_numpy()

    # Metrics on GSE40279 (reference) and GSE87571 (raw + bias-corrected + 5-fold OOF linear recalibration)
    metrics_rows = []
    train_ref_metrics = {
        "ElasticNet (OOF CV)": {
            **oof_metrics,
            **oof_linear_recalibration(y_train, oof_pred)[0],
        },
        "Horvath 2013 (pyaging)": {
            **bootstrap_metrics(y_train, train_out["pred_horvath2013"].to_numpy()),
            **oof_linear_recalibration(y_train, train_out["pred_horvath2013"].to_numpy())[0],
        },
        "Hannum 2013 (pyaging, in-cohort)": {
            **bootstrap_metrics(y_train, train_out["pred_hannum"].to_numpy()),
            **oof_linear_recalibration(y_train, train_out["pred_hannum"].to_numpy())[0],
        },
    }
    for label, m in train_ref_metrics.items():
        metrics_rows.append({"cohort": "GSE40279 (Train/CV)", "clock": label, **m})

    test_clocks = {
        "ElasticNet (Ours)": "pred_elasticnet",
        "Horvath 2013 (pyaging)": "pred_horvath2013",
        "Hannum 2013 (pyaging)": "pred_hannum",
    }
    test_metrics_dict = {}
    recal_preds_dict = {}
    sex_test_rows = []
    for label, col in test_clocks.items():
        yp = test_out[col].to_numpy(dtype=np.float64)
        recal_m, recal_p = oof_linear_recalibration(y_test, yp)
        recal_preds_dict[label] = recal_p
        m = {
            **bootstrap_metrics(y_test, yp),
            **recal_m,
        }
        test_metrics_dict[label] = m
        metrics_rows.append({"cohort": "GSE87571 (External Test)", "clock": label, **m})

        key_short = col.replace("pred_", "")
        resid_raw = compute_ols_residual(test_out, col)
        resid_ieaa = compute_ols_residual(test_out, col, IEAA_CELL_COVARS)
        test_out[f"age_accel_{key_short}"] = resid_raw
        test_out[f"ieaa_{key_short}"] = resid_ieaa

        sex_raw = run_sex_difference_test(test_out, resid_raw, label, "AgeAccel (Unadjusted)", "GSE87571 (External Test)")
        sex_ieaa = run_sex_difference_test(test_out, resid_ieaa, label, "IEAA (Cell-adjusted)", "GSE87571 (External Test)")
        sex_test_rows.extend([sex_raw, sex_ieaa])

        # Adult >=20y sensitivity check
        adult_df = test_out[test_out["age"] >= 20.0].reset_index(drop=True)
        sex_adult_raw = run_sex_difference_test(
            adult_df,
            compute_ols_residual(adult_df, col),
            label,
            "AgeAccel (>=20y)",
            "GSE87571 (Adults >=20y)",
        )
        sex_adult_ieaa = run_sex_difference_test(
            adult_df,
            compute_ols_residual(adult_df, col, IEAA_CELL_COVARS),
            label,
            "IEAA (>=20y)",
            "GSE87571 (Adults >=20y)",
        )
        sex_test_rows.extend([sex_adult_raw, sex_adult_ieaa])

        print(
            f"[test] {label:24s}: MAE={m['mae']:.3f} [{m['mae_ci_low']:.3f}, {m['mae_ci_high']:.3f}], "
            f"recal_MAE={m['recal_mae']:.3f} [{m['recal_mae_ci_low']:.3f}, {m['recal_mae_ci_high']:.3f}], "
            f"r={m['pearson_r']:.4f}, bias={m['bias']:+.2f}"
        )
        print(
            f"  [AgeAccel] M-F={sex_raw['diff_male_minus_female']:+.3f}y (p={sex_raw['welch_p']:.3e}) | "
            f"[IEAA] M-F={sex_ieaa['diff_male_minus_female']:+.3f}y (p={sex_ieaa['welch_p']:.3e})"
        )

    # GSE40279 OOF sex AgeAccel & IEAA
    sex_test_rows.append(
        run_sex_difference_test(
            train_out,
            train_out["age_accel_elasticnet_oof"].to_numpy(),
            "ElasticNet (OOF CV)",
            "AgeAccel (Unadjusted)",
            "GSE40279 (OOF CV)",
        )
    )
    sex_test_rows.append(
        run_sex_difference_test(
            train_out,
            train_out["ieaa_elasticnet_oof"].to_numpy(),
            "ElasticNet (OOF CV)",
            "IEAA (Cell-adjusted)",
            "GSE40279 (OOF CV)",
        )
    )

    # Benjamini-Hochberg FDR across all sex AgeAccel/IEAA tests
    _, sex_welch_fdr, _, _ = multipletests([r["welch_p"] for r in sex_test_rows], method="fdr_bh")
    _, sex_mwu_fdr, _, _ = multipletests([r["mannwhitney_p"] for r in sex_test_rows], method="fdr_bh")
    for row, fdr_w, fdr_m in zip(sex_test_rows, sex_welch_fdr, sex_mwu_fdr):
        row["welch_fdr_p"] = float(fdr_w)
        row["mannwhitney_fdr_p"] = float(fdr_m)

    # Direct sex-difference contrasts between clocks & cell-adjustment attenuation (GSE87571)
    sex_comparison_rows: list[dict[str, object]] = []
    for label, key_short in [
        ("ElasticNet (Ours)", "elasticnet"),
        ("Horvath 2013 (pyaging)", "horvath2013"),
        ("Hannum 2013 (pyaging)", "hannum"),
    ]:
        att_diff = test_out[f"age_accel_{key_short}"].to_numpy() - test_out[f"ieaa_{key_short}"].to_numpy()
        res_att = run_sex_difference_test(
            test_out,
            att_diff,
            label,
            "Attenuation (AgeAccel - IEAA)",
            "GSE87571 (External Test)",
        )
        sex_comparison_rows.append(res_att)
        print(
            f"  [Attenuation] {label:24s}: AgeAccel-IEAA M-F={res_att['diff_male_minus_female']:+.3f}y "
            f"[{res_att['diff_ci_low']:+.3f}, {res_att['diff_ci_high']:+.3f}] (p={res_att['welch_p']:.3e})"
        )

    for metric_name, prefix in [("AgeAccel (Unadjusted)", "age_accel"), ("IEAA (Cell-adjusted)", "ieaa")]:
        for label_a, key_a, label_b, key_b in [
            ("ElasticNet (Ours)", "elasticnet", "Horvath 2013 (pyaging)", "horvath2013"),
            ("ElasticNet (Ours)", "elasticnet", "Hannum 2013 (pyaging)", "hannum"),
            ("Horvath 2013 (pyaging)", "horvath2013", "Hannum 2013 (pyaging)", "hannum"),
        ]:
            diff_vec = test_out[f"{prefix}_{key_a}"].to_numpy() - test_out[f"{prefix}_{key_b}"].to_numpy()
            res_cmp = run_sex_difference_test(
                test_out,
                diff_vec,
                f"{label_a} - {label_b}",
                metric_name,
                "GSE87571 (External Test)",
            )
            sex_comparison_rows.append(res_cmp)
            print(
                f"  [Sex Contrast {metric_name}] {label_a} - {label_b}: "
                f"{res_cmp['diff_male_minus_female']:+.3f}y "
                f"[{res_cmp['diff_ci_low']:+.3f}, {res_cmp['diff_ci_high']:+.3f}] (p={res_cmp['welch_p']:.3e})"
            )

    # Paired bootstrap clock comparisons on identical GSE87571 samples
    paired_rows: list[dict[str, object]] = []
    clock_pairs = [
        ("ElasticNet (Ours)", "pred_elasticnet", "Horvath 2013 (pyaging)", "pred_horvath2013"),
        ("ElasticNet (Ours)", "pred_elasticnet", "Hannum 2013 (pyaging)", "pred_hannum"),
        ("Horvath 2013 (pyaging)", "pred_horvath2013", "Hannum 2013 (pyaging)", "pred_hannum"),
    ]
    for label_a, col_a, label_b, col_b in clock_pairs:
        raw_cmp = paired_clock_bootstrap(
            y_test,
            test_out[col_a].to_numpy(dtype=np.float64),
            test_out[col_b].to_numpy(dtype=np.float64),
            label_a,
            label_b,
            "Raw (Primary)",
        )
        recal_cmp = paired_clock_bootstrap(
            y_test,
            recal_preds_dict[label_a],
            recal_preds_dict[label_b],
            label_a,
            label_b,
            "OOF Linearly Recalibrated (uses test labels)",
        )
        paired_rows.extend([raw_cmp, recal_cmp])
        print(
            f"[paired Raw] {label_a} - {label_b}: "
            f"dMAE={raw_cmp['delta_mae']:+.3f}y [{raw_cmp['delta_mae_ci_low']:+.3f}, {raw_cmp['delta_mae_ci_high']:+.3f}] "
            f"(t p={raw_cmp['paired_t_p']:.3e}, Wilcoxon p={raw_cmp['paired_wilcoxon_p']:.3e})"
        )

    # Age-range sensitivity analysis on GSE87571
    age_subsets = [
        ("All (14-94 y)", np.ones(len(test_out), dtype=bool)),
        ("Adults (>=20 y)", test_out["age"].to_numpy() >= 20.0),
        ("Adolescents (<20 y)", test_out["age"].to_numpy() < 20.0),
        ("Range-matched (42-86 y)", (test_out["age"].to_numpy() >= 42.0) & (test_out["age"].to_numpy() <= 86.0)),
    ]
    range_rows = []
    for sub_label, mask in age_subsets:
        yt_sub = y_test[mask]
        for clock_label, col in test_clocks.items():
            yp_sub = test_out.loc[mask, col].to_numpy(dtype=np.float64)
            ms = bootstrap_metrics(yt_sub, yp_sub)
            range_rows.append({"subset": sub_label, "clock": clock_label, **ms})

    cell_rows = analyze_cell_composition(train_out, "GSE40279 (Train)") + analyze_cell_composition(
        test_out, "GSE87571 (External Test)"
    )
    _, cell_age_fdr, _, _ = multipletests([r["corr_age_p"] for r in cell_rows], method="fdr_bh")
    _, cell_sex_fdr, _, _ = multipletests([r["sex_welch_p"] for r in cell_rows], method="fdr_bh")
    for row, fdr_a, fdr_s in zip(cell_rows, cell_age_fdr, cell_sex_fdr):
        row["corr_age_fdr_p"] = float(fdr_a)
        row["sex_welch_fdr_p"] = float(fdr_s)

    test_out.to_csv(RESULTS_DIR / "gse87571_test_predictions.csv", index=False)
    pd.DataFrame(metrics_rows).to_csv(RESULTS_DIR / "metrics_table.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(RESULTS_DIR / "paired_clock_comparisons.csv", index=False)
    pd.DataFrame(sex_test_rows).to_csv(RESULTS_DIR / "age_acceleration_sex_tests.csv", index=False)
    pd.DataFrame(sex_comparison_rows).to_csv(RESULTS_DIR / "sex_acceleration_comparisons.csv", index=False)
    pd.DataFrame(range_rows).to_csv(RESULTS_DIR / "age_range_sensitivity.csv", index=False)
    pd.DataFrame(cell_rows).to_csv(RESULTS_DIR / "cell_composition_tests.csv", index=False)

    elapsed_s = round(time.time() - t_start, 2)
    peak_rss_mb = get_peak_rss_mb()

    summary_payload = {
        "config": {
            "random_state": RANDOM_STATE,
            "top_k_cpgs": TOP_K_CPGS,
            "l1_ratios": L1_RATIOS,
            "n_alphas": N_ALPHAS,
            "alpha_eps": ALPHA_EPS,
            "alpha_min_cap": ALPHA_MIN_CAP,
            "n_bootstrap": N_BOOTSTRAP,
            "shared_autosomal_probes": len(shared_probes),
            "shared_cg_probes": n_cg,
            "shared_ch_probes": n_ch,
            "epidish_reference_cpgs_total": int(len(ref_df)),
            "epidish_reference_cpgs_matched": int(n_epidish_cpgs),
        },
        "final_model": {
            "l1_ratio": float(final_model.l1_ratio_),
            "alpha": float(final_model.alpha_),
            "best_alpha_idx": int(final_model.best_alpha_idx_),
            "n_alphas": N_ALPHAS,
            "at_alpha_boundary": bool(final_model.best_alpha_idx_ in (0, N_ALPHAS - 1)),
            "at_l1_boundary": bool(final_model.l1_ratio_ in (min(L1_RATIOS), max(L1_RATIOS))),
            "inner_cv_rmse": float(final_model.inner_cv_rmse_),
            "intercept": float(final_en.intercept_),
            "intercept_beta": intercept_beta,
            "n_nonzero_cpgs": int(nonzero_mask.sum()),
            "overlap_horvath2013": int(coef_df["in_horvath2013"].sum()),
            "overlap_hannum2013": int(coef_df["in_hannum2013"].sum()),
            "inner_grid_summary": final_model.grid_summary_,
        },
        "published_clock_autosomal_check": {
            "horvath2013_autosomal_in_manifest": int(horvath_autosomal),
            "horvath2013_total": int(len(horvath_cpgs)),
            "hannum2013_autosomal_in_manifest": int(hannum_autosomal),
            "hannum2013_total": int(len(hannum_cpgs)),
        },
        "cv_folds": cv_folds_info,
        "published_clock_coverage": {"gse40279": cov_train, "gse87571": cov_test},
        "train_reference_metrics": train_ref_metrics,
        "external_test_metrics": test_metrics_dict,
        "paired_clock_comparisons": paired_rows,
        "age_range_sensitivity": range_rows,
        "sex_age_accel_tests": sex_test_rows,
        "sex_acceleration_comparisons": sex_comparison_rows,
        "cell_composition_tests": cell_rows,
        "gse40279_confounding": confounding_rows,
        "total_runtime_seconds": elapsed_s,
        "peak_rss_mb": peak_rss_mb,
    }
    (RESULTS_DIR / "metrics_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    print(f"[done] Full training and one-shot evaluation finished in {elapsed_s:.1f}s (peak RSS: {peak_rss_mb} MiB)")


if __name__ == "__main__":
    main()
