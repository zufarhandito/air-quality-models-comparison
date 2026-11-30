"""Download and extraction helper for the UCI Beijing Multi-Site Air Quality Dataset (2013-2017)."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import requests

from cist_gnn.data.stations import BEIJING_STATIONS

UCI_BEIJING_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip"
)


def _extract_prsa_csvs_from_zip(zf: zipfile.ZipFile, out_dir: Path) -> int:
    """Recursively extract all PRSA_Data_*.csv files from a ZipFile (handles nested zip)."""
    extracted = 0
    for info in zf.infolist():
        if info.is_dir():
            continue
        name = Path(info.filename).name
        if name.startswith("PRSA_Data_") and name.endswith(".csv"):
            target_path = out_dir / name
            with zf.open(info) as src, target_path.open("wb") as dst:
                dst.write(src.read())
            extracted += 1
        elif name.lower().endswith(".zip"):
            nested_bytes = zf.read(info)
            with zipfile.ZipFile(io.BytesIO(nested_bytes)) as nested_zf:
                extracted += _extract_prsa_csvs_from_zip(nested_zf, out_dir)
    return extracted


def download_beijing_dataset(
    output_dir: str | Path = "data/beijing",
    url: str = UCI_BEIJING_ZIP_URL,
    overwrite: bool = False,
    timeout: int = 120,
) -> Path:
    """Download and extract all 12 UCI Beijing PRSA_Data_*.csv files into `output_dir`."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    expected_files = [out_path / s.csv_filename for s in BEIJING_STATIONS]
    if not overwrite and all(p.exists() for p in expected_files):
        return out_path

    response = requests.get(url, timeout=timeout)
    response.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        count = _extract_prsa_csvs_from_zip(zf, out_path)

    if count < len(BEIJING_STATIONS):
        raise RuntimeError(
            f"Expected {len(BEIJING_STATIONS)} PRSA_Data_*.csv files from archive, found {count}."
        )
    return out_path
