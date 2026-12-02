"""Unit and integration tests for leak-free Elastic Net CV and exported beta-scale prediction."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import coverage_warnings, load_clock_weights, predict_age
from src.train_and_evaluate import ColumnMedianImputer, LeakFreeElasticNetCV, TopAbsCorrSelector


class TestClockPipeline(unittest.TestCase):
    def test_top_abs_corr_selector_nan_guards(self) -> None:
        X = np.array([[0.1, 0.2], [np.nan, 0.4], [0.5, 0.6]])
        y = np.array([20.0, 30.0, 40.0])
        sel = TopAbsCorrSelector(k=2)
        with self.assertRaises(ValueError):
            sel.fit(X, y)

        X_clean = ColumnMedianImputer().fit_transform(X)
        sel.fit(X_clean, y)
        with self.assertRaises(ValueError):
            sel.transform(X)

    def test_leak_free_cv_null_signal_no_inflation(self) -> None:
        """Pure-noise high-dimensional data must not yield inflated inner-CV accuracy."""
        rng = np.random.default_rng(123)
        X = rng.uniform(0.0, 1.0, size=(80, 1000))
        y = rng.normal(50.0, 10.0, size=80)

        # In-fold selection on pure noise yields OOF predictions uncorrelated with y.
        from sklearn.model_selection import KFold

        kf = KFold(n_splits=4, shuffle=True, random_state=123)
        oof = np.empty_like(y)
        for tr, va in kf.split(X):
            m = LeakFreeElasticNetCV(
                k=50,
                l1_ratios=[0.1, 0.5],
                n_alphas=8,
                eps=1e-2,
                n_splits=3,
                random_state=123,
            ).fit(X[tr], y[tr])
            oof[va] = m.predict(X[va])

        r = float(np.corrcoef(y, oof)[0, 1])
        self.assertLess(abs(r), 0.30, f"Unexpectedly high correlation on pure noise: r={r:.3f}")

    def test_beta_scale_export_matches_standardized_model_synthetic(self) -> None:
        """Folded beta-scale weights + intercept must match pipeline.predict() identically."""
        rng = np.random.default_rng(7)
        n_train, n_test, n_probes = 90, 25, 120
        X_train = rng.uniform(0.05, 0.95, size=(n_train, n_probes))
        X_test = rng.uniform(0.05, 0.95, size=(n_test, n_probes))
        X_train[0, 3] = np.nan
        X_test[4, 10] = np.nan

        y_train = 25.0 + 30.0 * X_train[:, 0] - 15.0 * X_train[:, 5] + rng.normal(0.0, 1.5, size=n_train)
        probe_ids = [f"cg{i:08d}" for i in range(n_probes)]

        model = LeakFreeElasticNetCV(
            k=30,
            l1_ratios=[0.1, 0.5],
            n_alphas=10,
            eps=1e-3,
            n_splits=3,
            random_state=7,
        ).fit(X_train, y_train)

        sel_idx = model.selector_.selected_indices_
        coef_std = model.model_.coef_
        nz = coef_std != 0
        self.assertTrue(np.any(nz))

        scale = model.scaler_.scale_[nz]
        mean = model.scaler_.mean_[nz]
        coef_beta = coef_std[nz] / scale
        intercept_beta = float(model.model_.intercept_ - np.sum(coef_std[nz] * mean / scale))
        medians = model.imputer_.medians_[sel_idx[nz]]

        rows = [{"cpg_id": "(Intercept)", "coef_beta": intercept_beta, "train_median": np.nan}]
        for idx_nz, cb, med in zip(sel_idx[nz], coef_beta, medians):
            rows.append({"cpg_id": probe_ids[idx_nz], "coef_beta": float(cb), "train_median": float(med)})

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            w_path = tmp / "weights.csv"
            pd.DataFrame(rows).to_csv(w_path, index=False)

            pred_direct = model.predict(X_test)
            pred_export, cov = predict_age(X_test, probe_ids, weights_path=w_path)
            self.assertEqual(cov["matched_cpgs"], int(nz.sum()))
            self.assertEqual(cov["missing_cpgs"], 0)
            np.testing.assert_allclose(pred_export, pred_direct, atol=1e-10, rtol=0.0)

            # Verify CLI handles CpGs-as-rows CSV + missing probe imputation cleanly.
            sub_probes = probe_ids[:-1]  # drop one probe to exercise missing-probe imputation
            df_in = pd.DataFrame(X_test[:, :-1].T, index=sub_probes, columns=[f"S{i}" for i in range(n_test)])
            in_csv = tmp / "input_betas.csv"
            out_csv = tmp / "pred_out.csv"
            df_in.to_csv(in_csv)

            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.predict",
                    "--input",
                    str(in_csv),
                    "--output",
                    str(out_csv),
                    "--weights",
                    str(w_path),
                ],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("[predict]", proc.stdout)
            out_df = pd.read_csv(out_csv)
            self.assertEqual(len(out_df), n_test)
            self.assertTrue(np.all(np.isfinite(out_df["predicted_age"])))

    def test_exported_clock_reproduces_saved_gse87571_predictions(self) -> None:
        """If pipeline artifacts and processed GSE87571 exist, verify exact reproduction."""
        weights_path = PROJECT_ROOT / "results" / "clock_weights_beta.csv"
        preds_path = PROJECT_ROOT / "results" / "gse87571_test_predictions.csv"
        beta_path = PROJECT_ROOT / "data" / "processed" / "gse87571_beta.npy"
        probes_path = PROJECT_ROOT / "data" / "processed" / "gse87571_probes.txt"
        if not (weights_path.exists() and preds_path.exists() and beta_path.exists() and probes_path.exists()):
            self.skipTest("Saved artifacts or data/processed/gse87571_beta.npy not present.")

        _, w_df = load_clock_weights(weights_path)
        test_probes = probes_path.read_text(encoding="utf-8").splitlines()
        pos_map = {p: i for i, p in enumerate(test_probes)}
        clock_probes = w_df["cpg_id"].tolist()
        col_idx = [pos_map[p] for p in clock_probes]

        X_mmap = np.load(beta_path, mmap_mode="r")
        X_sub = np.asarray(X_mmap[:, col_idx], dtype=np.float64)
        pred_export, cov = predict_age(X_sub, clock_probes, weights_path=weights_path)
        self.assertEqual(cov["missing_cpgs"], 0)

        saved_df = pd.read_csv(preds_path)
        max_abs_diff = float(np.max(np.abs(pred_export - saved_df["pred_elasticnet"].to_numpy(dtype=np.float64))))
        self.assertLess(max_abs_diff, 1e-6, f"Exported beta weights drifted from pipeline: max diff={max_abs_diff}")

    def test_predict_warns_on_missing_cpgs_and_m_values(self) -> None:
        _, w_df = load_clock_weights()
        ids = w_df["cpg_id"].tolist()
        X = np.tile(w_df["train_median"].to_numpy(dtype=np.float64), (2, 1))
        _, cov = predict_age(X, ids)
        self.assertEqual(coverage_warnings(X, cov), [])
        _, cov_missing = predict_age(X[:, 200:], ids[200:])
        self.assertTrue(any("missing" in m for m in coverage_warnings(X[:, 200:], cov_missing)))
        X_m = np.log2(X / (1 - X))
        _, cov_m = predict_age(X_m, ids)
        self.assertTrue(any("M-values" in m for m in coverage_warnings(X_m, cov_m)))


if __name__ == "__main__":
    unittest.main()
