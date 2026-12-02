# Whole-Blood Epigenetic Clock in Public 450k Methylation Data

**TL;DR:** I trained an Elastic Net chronological age clock on 656 whole-blood Illumina 450k profiles (GSE40279) and tested it on an independent Swedish cohort (GSE87571, n = 729). Raw external MAE is **3.39 years** (95% CI 3.20 to 3.57, *r* = 0.989). On the same samples that is 0.51 y lower than Horvath 2013 (paired bootstrap CI 0.25 to 0.77), which is expected for a blood-trained clock against a pan-tissue one (Horvath is still better in teenagers), and 1.74 y lower than Hannum 2013 (1.49 to 2.00). The more interesting result: after adjusting for blood cell composition, the male minus female age acceleration of my clock is **smaller than Horvath's by 0.88 y** (0.26 to 1.52) and **smaller than Hannum's by 1.54 y** (1.03 to 2.00). Faster epigenetic aging in men is a known finding, so a tighter chronological fit seems to come with less of that signal. This is consistent with Zhang et al. (2019): lower chronological error does not make a better aging biomarker.

---

## Research Question

1. How accurately does an Elastic Net clock trained strictly within one whole-blood cohort (`GSE40279`) generalize to an independent lifespan cohort (`GSE87571`) when evaluated fairly against Horvath (2013) and Hannum (2013)?
2. How much of the sex difference in epigenetic age acceleration (`AgeAccel`) is driven by blood leukocyte composition (`IEAA` via EpiDISH deconvolution), and why can a more precise chronological clock lose biological signal?

## Datasets

All samples are human whole blood assayed on the Illumina HumanMethylation450 BeadChip (`GPL13534`). Intersecting autosomal `cg*` and `ch.*` probes (excluding `chrX`, `chrY`, and `rs*` SNPs) yielded **473,034 shared probes** (470,043 `cg*` + 2,991 `ch.*`).

| Role | GEO / Source | Reference | Samples Used | Age Range (Mean ± SD) | Sex (F / M) | Preprocessing in GEO |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Train / Nested CV** | [`GSE40279`](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE40279) | Hannum et al., *Mol Cell* 2013 ([10.1016/j.molcel.2012.10.016](https://doi.org/10.1016/j.molcel.2012.10.016)) | 656 | 19–101 y (64.0 ± 14.7) | 338 / 318 | Raw BeadStudio v3.2 |
| **External Test** | [`GSE87571`](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE87571) | Johansson et al., *PLOS ONE* 2013 ([10.1371/journal.pone.0067378](https://doi.org/10.1371/journal.pone.0067378)) | 729 (of 732) | 14–94 y (47.4 ± 20.9) | 388 / 341 | `minfi` SWAN-normalized |
| **Cell Reference** | [`EpiDISH`](https://github.com/sjczheng/EpiDISH) | Teschendorff et al., *BMC Bioinformatics* 2017 ([10.1186/s12859-017-1511-5](https://doi.org/10.1186/s12859-017-1511-5)) | 326 / 333 shared CpGs | — | — | Purified leukocyte reference (`centDHSbloodDMC.m`) |

- **Exclusions & cohort provenance:** Three `GSE87571` samples missing age or sex (`GSM2334015`, `GSM2334342`, `GSM2334619`) were removed, leaving 729 samples (0.13% missing methylation entries). Note that Johansson et al. (2013) reported *N* = 421 participants, whereas the 2016 `GSE87571` GEO deposit from the Northern Sweden Population Health Study (NSPHS) contains 732 samples; potential familial relatedness or repeated measures in NSPHS are unannotated in GEO.
- **Honest test-set history:** `GSE87571` was first evaluated in v1. Following independent code review, the pipeline was updated and `GSE87571` was re-evaluated (adding autosomal `ch.*` probes, moving screening/scaling strictly inside inner CV, and expanding the regularization grid so `alpha` optima sit inside the grid across all folds). Every change was motivated by training-side code review rather than test metrics, but because the test cohort was evaluated across revisions, `GSE87571` is not a pristine single-look test.

## Method

1. **Leak-Free Nested CV (`src/train_and_evaluate.py`):** Inside every outer and inner fold (5×5 age-decile-stratified CV on `GSE40279`), `ColumnMedianImputer`, `TopAbsCorrSelector(k=5000)`, and `StandardScaler` are fitted strictly on the training split before running `enet_path` across `l1_ratio` in `[0.005, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7]` and 20 log-spaced `alpha` values per `l1_ratio` (down to `min(0.025, (y_sd / l1_ratio) * 2e-4)`).
   - **Per-fold selections:** alpha is inside the grid in all 5 outer folds. l1_ratio sits at the lower bound (0.005) in 3 of 5 folds: with 5,000 correlated CpGs, inner CV prefers near-Ridge weighting. Per-fold values are in results/metrics_summary.json (cv_folds).
   - **Final frozen model:** Refitted on all 656 `GSE40279` samples, selecting **`l1_ratio = 0.05`**, **`alpha = 0.4826`** (idx `13/19`, interior in both parameters), and **2,242 non-zero probes**. Standardized weights and scaler parameters are folded into beta-scale coefficients and exported with the intercept (-14.2489) in [`results/clock_weights_beta.csv`](results/clock_weights_beta.csv).
2. **Published Baselines (`pyaging v0.6.3`):** Evaluated **Horvath 2013** (353/353 CpGs; `pyaging` applies published coefficients as-is without BMIQ normalization) and **Hannum 2013** (71/71 probes including both ch.* loci). Hannum's 71 coefficients were fit jointly with unpenalized covariates (sex, BMI, diabetes status, ethnicity, batch) and are published without those terms or an intercept, so pyaging applies only the methylation part. Together with the different normalization, this likely explains Hannum's +4 y raw bias on the test cohort, which is why its recalibrated MAE is also reported.
3. **Deconvolution & Age Acceleration:** Estimated 7 leukocyte proportions (`B`, `NK`, `CD4T`, `CD8T`, `Mono`, `Neutro`, `Eosino`) via Python EpiDISH Robust Partial Correlations (Huber RLM on 326 shared CpGs). Computed unadjusted `AgeAccel` (`pred_age ~ chrono_age`) and cell-adjusted `IEAA` (`pred_age ~ chrono_age + 6 non-redundant cell proportions`), with 2,000-resample 95% bootstrap CIs and Benjamini–Hochberg FDR correction across tests.

---

## Results

### 1. External Chronological Accuracy (`GSE87571`, n = 729)

Raw uncalibrated MAE on `GSE87571` is the primary external validation metric. OOF linear recalibration (`y_true ~ y_pred` fit via 5-fold CV on `GSE87571`) is reported separately as a secondary cohort-calibration check because it uses test labels.

| Cohort | Clock | n | Raw MAE (y) [95% CI] | RMSE (y) | Pearson *r* [95% CI] | Bias (y) | Slope | Recal. MAE (y, uses test labels OOF) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `GSE40279` (OOF CV) | **ElasticNet (Ours)** | 656 | **3.14** [2.91, 3.39] | 4.54 | **0.951** [0.932, 0.966] | +0.14 | 0.902 | 3.15 [2.90, 3.40] |
| `GSE40279` (Ref) | Horvath 2013 (`pyaging`) | 656 | 4.77 [4.46, 5.08] | 6.33 | 0.918 [0.900, 0.935] | -2.34 | 0.797 | 4.35 [4.05, 4.65] |
| **`GSE87571` (Test)** | **ElasticNet (Ours)** | **729** | **3.39** [3.20, 3.57] | **4.24** | **0.989** [0.987, 0.990] | +1.90 | 1.077 | 2.47 [2.33, 2.62] |
| **`GSE87571` (Test)** | Horvath 2013 (`pyaging`) | 729 | 3.90 [3.67, 4.15] | 5.05 | 0.971 [0.967, 0.975] | +0.33 | 0.979 | 3.85 [3.62, 4.10] |
| **`GSE87571` (Test)** | Hannum 2013 (`pyaging`) | 729 | 5.13 [4.89, 5.38] | 6.15 | 0.975 [0.972, 0.978] | +4.01 | 0.944 | 3.68 [3.47, 3.89] |

*Note: Hannum 2013 on `GSE40279` is omitted from the main table because `GSE40279` is its training cohort (in-cohort raw MAE = 5.51 y, r = 0.946; full details in [`results/metrics_table.csv`](results/metrics_table.csv)).*

- **Paired bootstrap comparison on identical test samples (n = 729):**
  - Raw ΔMAE (ElasticNet − Horvath): **−0.51 y** [−0.77, −0.25] (paired *t* p = 7.74e-05, Wilcoxon p = 2.21e-03); Δ*r* = +0.017 [+0.014, +0.021].
  - Raw ΔMAE (ElasticNet − Hannum): **−1.74 y** [−2.00, −1.49] (paired *t* p = 7.67e-37, Wilcoxon p = 4.14e-35); Δ*r* = +0.014 [+0.011, +0.016].
  - Recalibrated ΔMAE (uses test labels OOF): −1.39 y [−1.62, −1.15] vs. Horvath; −1.21 y [−1.41, −1.00] vs. Hannum.
- **Slope and age-dependent calibration drift:** On `GSE87571`, ElasticNet has a calibration slope of **1.077** (vs. 0.902 in CV), so error is not a uniform offset: bias flips from **−2.78 y** in adolescents (14–19 y, *n* = 100, MAE 3.39 y vs. Horvath 3.01 y) to **+2.65 y** in adults (≥20 y, *n* = 629, MAE 3.39 y) and **+3.10 y** in range-matched adults (42–86 y, *n* = 432, MAE 3.63 y, *r* = 0.967 vs. Horvath 0.904). Subtracting the mean bias alone only lowers test MAE from 3.39 to 2.95 y, whereas linear recalibration reaches 2.47 y. Possible causes of this slope drift (BeadStudio vs. minfi SWAN preprocessing and US vs. Swedish population differences) remain **untested hypotheses**.

![External validation comparison across Elastic Net, Horvath 2013, and Hannum 2013](figures/clock_comparison_test.png)

### 2. Selected Probes & Biological Overlap

The 2,242-probe clock recovers **67 of 71** Hannum probes and **33 of 353** Horvath CpGs, led by canonical aging loci `KLF14` (`cg08097417`, `cg14361627`, `cg07955995`, `cg08719712`), `ELOVL2` (`cg16867657`, training |*r*| = 0.859), `CNTN1`, `ACAP3`, `ANKRD34C`, `GFI1`, `TP73`, `CD248`, `FHL2`, `MBOAT4`, `IRF4`, and `ZIC1`.

![Top 20 Elastic Net CpGs and GSE40279 5-fold nested CV](figures/top_cpgs_and_cv.png)

### 3. Blood Cell Composition, Sex Acceleration (`AgeAccel` vs. `IEAA`), and the Accuracy–Biology Trade-Off

EpiDISH deconvolution on `GSE87571` recovers expected immunosenescence trends (`NK` *r* = +0.40, FDR *p* = 2.99e-28; `B` *r* = −0.30, FDR *p* = 9.80e-16; `CD4T` *r* = −0.29, FDR *p* = 5.30e-15) and sex shifts (`NK` Male +1.94%, FDR *p* = 5.93e-07; `Mono` Male +0.64%, FDR *p* = 4.99e-04; `CD4T` Female +1.45%, FDR *p* = 1.22e-03), while chronological age is balanced by sex (Male 48.0 y vs. Female 46.8 y, *p* = 0.43).

| Clock (`GSE87571`, 341 M / 388 F) | `AgeAccel` M − F [95% CI] | `IEAA` M − F [95% CI] | Cell Attenuation (`AgeAccel − IEAA`) [95% CI] | Welch *p* (`AgeAccel` / `IEAA`, FDR-adj.) |
| :--- | :---: | :---: | :---: | :---: |
| **ElasticNet (Ours)** | **+0.05** [−0.42, +0.56] | **−0.27** [−0.74, +0.24] | +0.32 [+0.21, +0.43] | 0.90 / 0.39 |
| Horvath 2013 (`pyaging`) | **+1.00** [+0.22, +1.77] | **+0.61** [−0.12, +1.32] | +0.39 [+0.12, +0.66] | 0.018 / 0.15 |
| Hannum 2013 (`pyaging`) | **+2.09** [+1.45, +2.71] | **+1.27** [+0.67, +1.85] | +0.82 [+0.54, +1.08] | 3.4e-09 / 1.2e-04 |

![Age acceleration residual by sex across clocks](figures/age_acceleration_by_sex.png)

- **Direct clock comparisons (without "significant vs. non-significant" fallacies):** Cell adjustment shifts the Male − Female difference downward across all clocks (+0.39 y [+0.12, +0.66] in Horvath; +0.82 y [+0.54, +1.08] in Hannum), though Horvath's `IEAA` estimate remains uncertain (+0.61 y [−0.12, +1.32]). Directly contrasting clocks on the same samples shows ElasticNet's IEAA sex difference is **0.88 y** smaller than Horvath's ([0.26, 1.52], unadjusted *p* = 0.0049) and **1.54 y** smaller than Hannum's ([1.03, 2.00], unadjusted *p* = 1.3e-09). Faster epigenetic aging in men is a known finding (Hannum et al. 2013 report it), which is why a weaker sex difference is read here as less biological signal rather than less bias. All 353 Horvath and 71 Hannum probes are autosomal (0 on `chrX`/`chrY`), ruling out sex-chromosome exclusion.
- **Why lower chronological MAE does not mean a better aging biomarker:** Zhang et al. (*Genome Medicine* 2019, [10.1186/s13073-019-0667-1](https://doi.org/10.1186/s13073-019-0667-1)) showed that as chronological-age predictors are trained on larger blood cohorts (335 up to 12,710 samples), their prediction error shrinks and their residuals lose association with mortality. They also found that clocks trained on small samples are more affected by blood cell composition. My clock was trained on only 656 samples, far from that scale, and sex differences are not mortality, so this is not a test of their result. The pattern here (tight chronological fit, weaker sex difference, and a cell-composition attenuation of +0.32 y [0.21, 0.43]) is consistent with it. This is why second- and third-generation clocks (PhenoAge, GrimAge, DunedinPACE) train on clinical biomarkers, mortality, or longitudinal pace of aging instead of chronological age alone.
- **Training confounding in `GSE40279`:** Age in `GSE40279` is strongly confounded with `ethnicity` (Caucasian 69.1 y vs. Hispanic 54.6 y, ANOVA *p* = 1.57e-37) and collection `source` (Boston 52.0 y to UCSD 70.0 y, *p* = 9.63e-29). ElasticNet OOF `AgeAccel` retains residual differences by ethnicity (+0.42 vs. −0.79 y, *p* = 5.7e-04; `IEAA` *p* = 1.3e-03) and source (*p* = 0.016; `IEAA` *p* = 0.067).

---

## Limitations & What Did Not Work

- **Calibration drift & normalization mismatch:** Test predictions show slope 1.077 (underpredicting adolescents `<20 y` by −2.78 y and overpredicting adults `42–86 y` by +3.10 y). Cross-cohort normalization (`BeadStudio` vs. `SWAN`) and ancestry differences are plausible drivers, not tested experimentally here.
- **EpiDISH deconvolution caveats:** Cell fractions are methylation-derived estimates rather than flow cytometry counts, and EpiDISH RPC produced near-zero eosinophils (mean 0.06% in `GSE87571`, 0.12% in `GSE40279`) and relatively high NK fractions (9.3% in `GSE87571`), a known sensitivity of reference-based RPC across preprocessing pipelines.
- **Hyperparameter boundary & solver warnings:** Expanding the grid made `alpha` interior in all 5 outer folds (`idx 14–17/19`), but `l1_ratio` still selected the lower bound (0.005) in 3/5 folds, and low-`l1_ratio` fits hit `max_iter = 10,000` with duality-gap `ConvergenceWarning`s.
- **Cohort & domain scope:** Cross-sectional whole blood only; `GSE87571` NSPHS familial relatedness is unannotated in GEO (which would narrow naive bootstrap CIs and *p*-values); training lacked ancestry/plate covariates.

## What I'd Do Next

1. **Same-normalization & harmonization test:** Re-normalize raw IDATs (or apply quantile/BMIQ alignment across cohorts) to test directly whether the 1.077 test slope collapses toward 1.0.
2. **2nd/3rd-generation & PC-based clocks:** Evaluate mortality/phenotype-trained clocks (PhenoAge, GrimAge, DunedinPACE) and PCA-stabilized clocks for technical-replicate reliability (ICC) and EPIC/EPICv2 probe portability.
3. **Production packaging:** Wrap [`src/predict.py`](src/predict.py) and [`results/clock_weights_beta.csv`](results/clock_weights_beta.csv) into a containerized CLI / Latch workflow with automatic missing-probe reporting and optional cell-deconvolution QC.

---

## Using the Exported Clock & Running from Scratch

### Apply the frozen beta-scale clock to your own data
[`results/clock_weights_beta.csv`](results/clock_weights_beta.csv) stores the beta-scale intercept (-14.2489) and 2,242 probe weights (`coef_beta = coef_std / train_sd`) plus training medians for missing-probe imputation:
```powershell
.\.venv\Scripts\python.exe -m src.predict --input your_betas.csv --output predictions.csv
```
Pass `--samples-as-rows` if rows are samples instead of CpG IDs. Missing clock CpGs are filled with the training median, which pulls predictions toward the training mean. The script warns when more than 5% of the clock CpGs or more than 5% of the total absolute weight is missing (typical for EPIC/EPICv2 data), and when values look like M-values rather than beta values. In a test, removing the 9% most heavily weighted CpGs moved predictions by 7 to 20 years, so treat a warning seriously.

### Reproduce the full pipeline
Tested on Windows 11 (CPU only, Python 3.14.3). `prepare_data.py` takes 214.4 s with 7,512.7 MiB peak RSS (`data/processed/prepare_stats.json`); `train_and_evaluate.py` takes 2,982.9 s (~49.7 min) with 4,572.0 MiB peak RSS (`results/metrics_summary.json`); `make_figures.py` takes ~5 s.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -u -m src.run_all
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
Pass `--skip-download` to `src.run_all` if `data/raw/` is already populated.
