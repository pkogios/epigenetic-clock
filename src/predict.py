"""Apply the exported beta-scale Elastic Net epigenetic clock to new methylation data."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS_PATH = PROJECT_ROOT / "results" / "clock_weights_beta.csv"


def load_clock_weights(weights_path: Path | str = DEFAULT_WEIGHTS_PATH) -> tuple[float, pd.DataFrame]:
    """Load the beta-scale intercept and active CpG weights from CSV."""
    df = pd.read_csv(weights_path)
    intercept_mask = df["cpg_id"] == "(Intercept)"
    if int(intercept_mask.sum()) != 1:
        raise ValueError(f"Expected exactly one '(Intercept)' row in {weights_path}.")
    intercept_beta = float(df.loc[intercept_mask, "coef_beta"].iloc[0])
    weights_df = df.loc[~intercept_mask, ["cpg_id", "coef_beta", "train_median"]].copy()
    weights_df["coef_beta"] = weights_df["coef_beta"].astype(np.float64)
    weights_df["train_median"] = weights_df["train_median"].astype(np.float64)
    return intercept_beta, weights_df.reset_index(drop=True)


def predict_age(
    X: np.ndarray,
    probe_ids: Sequence[str],
    weights_path: Path | str = DEFAULT_WEIGHTS_PATH,
) -> tuple[np.ndarray, dict[str, int]]:
    """Predict chronological age from a (n_samples, n_probes) beta-value matrix."""
    intercept_beta, weights_df = load_clock_weights(weights_path)
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(f"Expected 2D matrix (n_samples, n_probes), got shape {X_arr.shape}.")
    if X_arr.shape[1] != len(probe_ids):
        raise ValueError(
            f"Column count ({X_arr.shape[1]}) does not match len(probe_ids) ({len(probe_ids)})."
        )

    probe_pos = {str(p): i for i, p in enumerate(probe_ids)}
    n_samples = X_arr.shape[0]
    n_clock = len(weights_df)
    aligned = np.empty((n_samples, n_clock), dtype=np.float64)
    matched = 0

    for j, row in enumerate(weights_df.itertuples(index=False)):
        pos = probe_pos.get(row.cpg_id)
        if pos is None:
            aligned[:, j] = row.train_median
        else:
            matched += 1
            col = X_arr[:, pos]
            nan_mask = np.isnan(col)
            if nan_mask.any():
                col = col.copy()
                col[nan_mask] = row.train_median
            aligned[:, j] = col

    coefs = weights_df["coef_beta"].to_numpy(dtype=np.float64)
    preds = intercept_beta + aligned @ coefs
    present = np.array([row.cpg_id in probe_pos for row in weights_df.itertuples(index=False)])
    abs_w = np.abs(coefs)
    missing_weight_frac = float(abs_w[~present].sum() / abs_w.sum()) if abs_w.sum() > 0 else 0.0
    coverage = {
        "matched_cpgs": matched,
        "total_cpgs": n_clock,
        "missing_cpgs": n_clock - matched,
        "missing_weight_frac": missing_weight_frac,
    }
    return preds, coverage


MISSING_WARN_FRAC = 0.05


def coverage_warnings(X: np.ndarray, coverage: dict) -> list[str]:
    """Return human-readable warnings about missing CpGs and value scale."""
    warnings = []
    missing_frac = coverage["missing_cpgs"] / coverage["total_cpgs"]
    if missing_frac > MISSING_WARN_FRAC or coverage["missing_weight_frac"] > MISSING_WARN_FRAC:
        warnings.append(
            f"{coverage['missing_cpgs']}/{coverage['total_cpgs']} clock CpGs missing "
            f"({missing_frac:.1%} of CpGs, {coverage['missing_weight_frac']:.1%} of total |weight|). "
            "They are filled with training medians, which biases predictions toward the training mean. "
            "Predictions may be off by years (e.g. EPIC/EPICv2 data)."
        )
    finite = X[np.isfinite(X)]
    if finite.size and (finite.min() < 0 or finite.max() > 1):
        warnings.append(
            "Input values fall outside [0, 1]: they look like M-values, but the clock expects beta values. "
            "Convert with beta = 2**M / (2**M + 1)."
        )
    return warnings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to methylation beta CSV (default: CpG IDs as index/first column, samples as columns).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output CSV path with sample_id and predicted_age.",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS_PATH,
        help="Path to exported beta-scale clock weights CSV.",
    )
    parser.add_argument(
        "--samples-as-rows",
        action="store_true",
        help="Set if rows are samples and columns are CpG IDs (default: CpGs as rows, samples as columns).",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.input, index_col=0)
    if args.samples_as_rows:
        sample_ids = [str(s) for s in df.index]
        probe_ids = [str(c) for c in df.columns]
        X = df.to_numpy(dtype=np.float64)
    else:
        probe_ids = [str(c) for c in df.index]
        sample_ids = [str(s) for s in df.columns]
        X = df.to_numpy(dtype=np.float64).T

    preds, cov = predict_age(X, probe_ids, weights_path=args.weights)
    out_df = pd.DataFrame({"sample_id": sample_ids, "predicted_age": preds})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output, index=False)
    print(
        f"[predict] Wrote {len(out_df)} predictions to {args.output} "
        f"(matched {cov['matched_cpgs']}/{cov['total_cpgs']} clock CpGs)"
    )
    for msg in coverage_warnings(X, cov):
        print(f"[predict] WARNING: {msg}")


if __name__ == "__main__":
    main()
