"""CLI script to generate thesis-ready 300-DPI PNG figures (Fig. 1, 5, 6, 7) from a run folder."""

from __future__ import annotations

import argparse
from pathlib import Path

from cist_gnn.visualization.plots import generate_all_figures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate 300-DPI PNG figures (Fig 1, 5, 6, 7) from a CIST-GNN output folder."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Path to training output directory (e.g., outputs/beijing_baseline).",
    )
    parser.add_argument("--station", type=int, default=0, help="Station index 0..11 for Figure 6 (default: 0).")
    parser.add_argument("--start-step", type=int, default=0, help="Start test step for Figure 6 (default: 0).")
    parser.add_argument("--steps", type=int, default=200, help="Number of hours to display in Figure 6 (default: 200).")
    parser.add_argument("--dpi", type=int, default=300, help="Output PNG DPI (default: 300).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = generate_all_figures(
        run_dir=args.run_dir,
        station_index=args.station,
        start_step=args.start_step,
        num_steps=args.steps,
        dpi=args.dpi,
    )
    print(f"Generated {len(paths)} figures in {(args.run_dir / 'figures').resolve()}:")
    for name, path in paths.items():
        print(f"  - {name}: {path}")


if __name__ == "__main__":
    main()
