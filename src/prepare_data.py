"""Parse raw GEO methylation matrices, EpiDISH blood reference, and metadata into clean arrays."""

from __future__ import annotations

import csv
import gc
import gzip
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rdata

try:
    from src.utils import get_peak_rss_mb
except ImportError:
    from utils import get_peak_rss_mb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROC_DIR = PROJECT_ROOT / "data" / "processed"

AUTOSOMES = {str(i) for i in range(1, 23)}


def normalize_sex_label(raw_value: str) -> str:
    """Validate and standardize sex metadata strings."""
    cleaned = raw_value.strip().lower()
    if cleaned in {"f", "female"}:
        return "Female"
    if cleaned in {"m", "male"}:
        return "Male"
    raise ValueError(f"Unexpected sex metadata value: {raw_value!r}")


def parse_manifest() -> tuple[set[str], pd.DataFrame]:
    """Parse Illumina 450k manifest and return autosomal cg*/ch.* probes + annotation frame."""
    manifest_path = RAW_DIR / "GPL13534_HumanMethylation450_15017482_v.1.1.csv.gz"
    rows = []
    with gzip.open(manifest_path, "rt", encoding="utf-8", errors="replace") as f:
        for _ in range(7):
            f.readline()
        reader = csv.DictReader(f)
        for row in reader:
            ilmn_id = row["IlmnID"]
            if ilmn_id.startswith("["):
                break
            chrom = row["CHR"].strip()
            if ilmn_id.startswith(("cg", "ch.")) and chrom in AUTOSOMES:
                rows.append(
                    {
                        "IlmnID": ilmn_id,
                        "CHR": chrom,
                        "MAPINFO": int(row["MAPINFO"]) if row["MAPINFO"].isdigit() else np.nan,
                        "Infinium_Design_Type": row["Infinium_Design_Type"].strip(),
                        "UCSC_RefGene_Name": row["UCSC_RefGene_Name"].strip(),
                        "UCSC_RefGene_Group": row["UCSC_RefGene_Group"].strip(),
                        "Relation_to_UCSC_CpG_Island": row["Relation_to_UCSC_CpG_Island"].strip(),
                    }
                )
    manifest_df = pd.DataFrame(rows).set_index("IlmnID")
    autosomal_probes = set(manifest_df.index)
    n_cg = sum(1 for p in autosomal_probes if p.startswith("cg"))
    n_ch = sum(1 for p in autosomal_probes if p.startswith("ch."))
    print(f"[manifest] Autosomal methylation probes: {len(autosomal_probes):,} (cg*: {n_cg:,}, ch.*: {n_ch:,})")
    return autosomal_probes, manifest_df


def parse_epidish_reference() -> None:
    """Convert EpiDISH centDHSbloodDMC.m.rda (333 CpGs x 7 blood cell types) to CSV."""
    rda_path = RAW_DIR / "centDHSbloodDMC.m.rda"
    parsed = rdata.parser.parse_file(rda_path)
    converted = rdata.conversion.convert(parsed)
    da = converted["centDHSbloodDMC.m"]
    ref_df = pd.DataFrame(
        da.values,
        index=[str(x) for x in da.coords["dim_0"].values],
        columns=[str(x) for x in da.coords["dim_1"].values],
    )
    ref_df.index.name = "cpg_id"
    ref_df.to_csv(PROC_DIR / "epidish_centDHSbloodDMC.csv")
    print(f"[epidish] Saved blood reference matrix: {ref_df.shape[0]} CpGs x {ref_df.shape[1]} cell types")


def parse_gse40279(autosomal_probes: set[str]) -> None:
    """Parse GSE40279 metadata and beta matrix into data/processed/."""
    gz_path = RAW_DIR / "GSE40279_series_matrix.txt.gz"
    sample_ids: list[str] = []
    chars: list[list[str]] = []
    table_begin_line = -1

    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as f:
        for idx, line in enumerate(f):
            s = line.rstrip("\r\n")
            if s == "!series_matrix_table_begin":
                table_begin_line = idx
                break
            if s.startswith("!Sample_geo_accession"):
                sample_ids = [p.strip('"') for p in s.split("\t")[1:]]
            elif s.startswith("!Sample_characteristics_ch1"):
                chars.append([p.strip('"') for p in s.split("\t")[1:]])

    if table_begin_line < 0 or not sample_ids:
        raise RuntimeError("Could not locate metadata or table start in GSE40279.")

    meta_records: list[dict[str, object]] = []
    for i, gsm in enumerate(sample_ids):
        rec: dict[str, object] = {"sample_id": gsm}
        for ch_row in chars:
            val = ch_row[i]
            if ":" in val:
                k, v = [x.strip() for x in val.split(":", 1)]
                kl = k.lower()
                if kl.startswith("age"):
                    rec["age"] = float(v)
                elif kl == "gender":
                    rec["sex"] = normalize_sex_label(v)
                elif kl == "source":
                    rec["source"] = v
                elif kl == "plate":
                    rec["plate"] = v
                elif kl == "ethnicity":
                    rec["ethnicity"] = v
                elif kl == "tissue":
                    rec["tissue"] = v
        meta_records.append(rec)

    meta_df = pd.DataFrame(meta_records)
    assert len(meta_df) == 656, f"Expected 656 GSE40279 samples, got {len(meta_df)}"
    assert meta_df["age"].notna().all(), "Unexpected missing ages in GSE40279"

    dtype_map = {gsm: np.float32 for gsm in sample_ids}
    df = pd.read_csv(
        gz_path,
        sep="\t",
        skiprows=table_begin_line + 1,
        na_values=["NA", "null", ""],
        dtype=dtype_map,
        low_memory=False,
    )
    df = df[df["ID_REF"] != "!series_matrix_table_end"].copy()
    df["ID_REF"] = df["ID_REF"].astype(str).str.strip('"')
    df = df[df["ID_REF"].isin(autosomal_probes)].drop_duplicates(subset=["ID_REF"])
    probes = df["ID_REF"].tolist()
    beta = df[sample_ids].to_numpy(dtype=np.float32).T  # (n_samples, n_probes)
    beta = np.ascontiguousarray(beta)

    del df
    gc.collect()

    np.save(PROC_DIR / "gse40279_beta.npy", beta)
    (PROC_DIR / "gse40279_probes.txt").write_text("\n".join(probes) + "\n", encoding="utf-8")
    meta_df.to_csv(PROC_DIR / "gse40279_meta.csv", index=False)

    nan_frac = float(np.isnan(beta).mean())
    print(
        f"[GSE40279] shape={beta.shape}, age=[{meta_df['age'].min():.1f}, {meta_df['age'].max():.1f}], "
        f"sex={meta_df['sex'].value_counts().to_dict()}, nan_frac={nan_frac:.6f}"
    )


def parse_gse87571(autosomal_probes: set[str]) -> dict[str, object]:
    """Parse GSE87571 metadata and split supplementary beta matrices into data/processed/."""
    series_gz = RAW_DIR / "GSE87571_series_matrix.txt.gz"
    sample_ids: list[str] = []
    titles: list[str] = []
    chars: list[list[str]] = []

    with gzip.open(series_gz, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.rstrip("\r\n")
            if s.startswith("!Sample_geo_accession"):
                sample_ids = [p.strip('"') for p in s.split("\t")[1:]]
            elif s.startswith("!Sample_title"):
                titles = [p.strip('"') for p in s.split("\t")[1:]]
            elif s.startswith("!Sample_characteristics_ch1"):
                chars.append([p.strip('"') for p in s.split("\t")[1:]])

    meta_records: list[dict[str, object]] = []
    for i, gsm in enumerate(sample_ids):
        x_id = titles[i].split()[0]
        rec: dict[str, object] = {"sample_id": gsm, "x_id": x_id}
        for ch_row in chars:
            val = ch_row[i]
            if ":" in val:
                k, v = [x.strip() for x in val.split(":", 1)]
                kl = k.lower()
                if kl == "age":
                    rec["age"] = np.nan if v.upper() == "NA" else float(v)
                elif kl == "gender":
                    if v.upper() == "NA":
                        rec["sex"] = np.nan
                    else:
                        rec["sex"] = normalize_sex_label(v)
                elif kl == "tissue":
                    rec["tissue"] = v
                elif kl == "disease state":
                    rec["disease_state"] = v
        meta_records.append(rec)

    meta_all = pd.DataFrame(meta_records)
    n_total = len(meta_all)
    meta_valid = meta_all.dropna(subset=["age", "sex"]).reset_index(drop=True)
    print(
        f"[GSE87571] total={n_total}, valid_age_sex={len(meta_valid)}, "
        f"dropped={n_total - len(meta_valid)}"
    )

    valid_x_set = set(meta_valid["x_id"])
    parts: list[pd.DataFrame] = []
    for part_name in ["GSE87571_matrix1of2.txt.gz", "GSE87571_matrix2of2.txt.gz"]:
        part_path = RAW_DIR / part_name
        with gzip.open(part_path, "rt", encoding="utf-8", errors="replace") as f:
            header = f.readline().rstrip("\r\n").split("\t")
        keep_cols = ["ID_REF"] + [c for c in header[1:] if not c.endswith(".1") and c in valid_x_set]
        dtype_map = {c: np.float32 for c in keep_cols if c != "ID_REF"}
        df_part = pd.read_csv(
            part_path,
            sep="\t",
            usecols=keep_cols,
            na_values=["NA", "null", ""],
            dtype=dtype_map,
            low_memory=False,
        )
        df_part["ID_REF"] = df_part["ID_REF"].astype(str)
        df_part = df_part[df_part["ID_REF"].isin(autosomal_probes)].drop_duplicates(subset=["ID_REF"])
        df_part = df_part.set_index("ID_REF")
        parts.append(df_part)
        print(f"  loaded {part_name}: {df_part.shape[0]:,} probes x {df_part.shape[1]} samples")

    common_probes = parts[0].index.intersection(parts[1].index)
    df_merged = pd.concat([parts[0].loc[common_probes], parts[1].loc[common_probes]], axis=1)
    del parts
    gc.collect()

    ordered_x = meta_valid["x_id"].tolist()
    missing_cols = set(ordered_x) - set(df_merged.columns)
    if missing_cols:
        raise RuntimeError(f"Missing sample columns in GSE87571 matrices: {sorted(missing_cols)}")

    probes = df_merged.index.tolist()
    beta = df_merged[ordered_x].to_numpy(dtype=np.float32).T  # (n_samples, n_probes)
    beta = np.ascontiguousarray(beta)

    del df_merged
    gc.collect()

    np.save(PROC_DIR / "gse87571_beta.npy", beta)
    (PROC_DIR / "gse87571_probes.txt").write_text("\n".join(probes) + "\n", encoding="utf-8")
    meta_valid.to_csv(PROC_DIR / "gse87571_meta.csv", index=False)

    nan_frac = float(np.isnan(beta).mean())
    print(
        f"[GSE87571] shape={beta.shape}, age=[{meta_valid['age'].min():.1f}, {meta_valid['age'].max():.1f}], "
        f"sex={meta_valid['sex'].value_counts().to_dict()}, nan_frac={nan_frac:.6f}"
    )
    return {
        "n_total": int(n_total),
        "n_valid": int(len(meta_valid)),
        "n_dropped": int(n_total - len(meta_valid)),
        "n_probes": int(beta.shape[1]),
        "nan_frac": nan_frac,
    }


def main() -> None:
    t0 = time.time()
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    autosomal_probes, manifest_df = parse_manifest()
    manifest_df.to_csv(PROC_DIR / "cpg_manifest.csv.gz", compression="gzip")
    parse_epidish_reference()
    parse_gse40279(autosomal_probes)
    gse87571_info = parse_gse87571(autosomal_probes)
    elapsed_s = round(time.time() - t0, 2)
    peak_rss_mb = get_peak_rss_mb()
    stats = {
        "manifest_autosomal_probes": int(len(autosomal_probes)),
        "gse87571": gse87571_info,
        "elapsed_seconds": elapsed_s,
        "peak_rss_mb": peak_rss_mb,
    }
    (PROC_DIR / "prepare_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(
        f"[done] All processed datasets written to data/processed/ "
        f"in {elapsed_s:.1f}s (peak RSS: {peak_rss_mb} MiB)"
    )


if __name__ == "__main__":
    main()
