"""Download raw GEO DNA methylation datasets and Illumina 450k manifest."""

from __future__ import annotations

import argparse
from pathlib import Path
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

FILES = {
    "GPL13534_HumanMethylation450_15017482_v.1.1.csv.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL13nnn/GPL13534/suppl/"
        "GPL13534_HumanMethylation450_15017482_v.1.1.csv.gz"
    ),
    "GSE40279_series_matrix.txt.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE40nnn/GSE40279/matrix/"
        "GSE40279_series_matrix.txt.gz"
    ),
    "GSE87571_series_matrix.txt.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE87nnn/GSE87571/matrix/"
        "GSE87571_series_matrix.txt.gz"
    ),
    "GSE87571_matrix1of2.txt.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE87nnn/GSE87571/suppl/"
        "GSE87571_matrix1of2.txt.gz"
    ),
    "GSE87571_matrix2of2.txt.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE87nnn/GSE87571/suppl/"
        "GSE87571_matrix2of2.txt.gz"
    ),
    "centDHSbloodDMC.m.rda": (
        "https://raw.githubusercontent.com/sjczheng/EpiDISH/master/data/"
        "centDHSbloodDMC.m.rda"
    ),
}


def download_file(url: str, dest: Path, force: bool = False) -> None:
    """Stream-download a file with size verification and atomic rename."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        total_header = resp.headers.get("Content-Length")
        expected_size = int(total_header) if total_header is not None else None

        if not force and dest.exists():
            existing_size = dest.stat().st_size
            if expected_size is not None and existing_size == expected_size:
                print(f"[skip] {dest.name} already complete ({existing_size:,} bytes)")
                return
            if expected_size is None and existing_size > 0:
                print(f"[skip] {dest.name} already exists ({existing_size:,} bytes)")
                return

        tmp_path = dest.with_suffix(dest.suffix + ".part")
        downloaded = 0
        chunk_size = 1024 * 1024  # 1 MiB
        next_report = 50 * 1024 * 1024  # report every 50 MiB
        print(
            f"[download] {dest.name} "
            f"({expected_size / (1024**2):.1f} MiB)" if expected_size else f"[download] {dest.name}"
        )
        with open(tmp_path, "wb") as f:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if downloaded >= next_report:
                    if expected_size:
                        pct = 100.0 * downloaded / expected_size
                        print(f"  {dest.name}: {downloaded / (1024**2):.1f} MiB ({pct:.1f}%)")
                    else:
                        print(f"  {dest.name}: {downloaded / (1024**2):.1f} MiB")
                    next_report += 50 * 1024 * 1024

    if expected_size is not None and downloaded != expected_size:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Incomplete download for {dest.name}: got {downloaded} bytes, expected {expected_size}"
        )
    tmp_path.replace(dest)
    print(f"[done] {dest.name} ({downloaded / (1024**2):.1f} MiB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    args = parser.parse_args()

    for filename, url in FILES.items():
        download_file(url, RAW_DIR / filename, force=args.force)


if __name__ == "__main__":
    main()
