"""CLI script to download and extract the UCI Beijing Multi-Site Air Quality Dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

from cist_gnn.data.download import UCI_BEIJING_ZIP_URL, download_beijing_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and extract the UCI Beijing Multi-Site Air Quality Dataset (12 stations)."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/beijing"),
        help="Destination directory for the 12 PRSA_Data_*.csv files (default: data/beijing).",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=UCI_BEIJING_ZIP_URL,
        help="UCI zip archive URL.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download and overwrite existing CSV files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Downloading UCI Beijing Air Quality dataset to {args.output_dir} ...")
    out_path = download_beijing_dataset(
        output_dir=args.output_dir,
        url=args.url,
        overwrite=args.overwrite,
    )
    csv_files = sorted(out_path.glob("PRSA_Data_*.csv"))
    print(f"Done! Found {len(csv_files)} station CSV files in {out_path.resolve()}:")
    for p in csv_files:
        print(f"  - {p.name}")


if __name__ == "__main__":
    main()
