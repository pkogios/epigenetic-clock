"""Run the complete epigenetic clock pipeline end-to-end."""

from __future__ import annotations

import argparse
import time

try:
    from src.download_data import main as download_main
    from src.make_figures import main as figures_main
    from src.prepare_data import main as prepare_main
    from src.train_and_evaluate import main as train_eval_main
except ImportError:
    from download_data import main as download_main
    from make_figures import main as figures_main
    from prepare_data import main as prepare_main
    from train_and_evaluate import main as train_eval_main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip downloading raw GEO/EpiDISH files if already present in data/raw/.",
    )
    args = parser.parse_args()

    t0 = time.time()
    if not args.skip_download:
        download_main()
    prepare_main()
    train_eval_main()
    figures_main()
    print(f"[all done] End-to-end pipeline completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
