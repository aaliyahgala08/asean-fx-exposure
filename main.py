"""Command-line entry point: run the whole analysis with one command.

python main.py                 # download (or reuse the cache), analyse, draw charts, write findings
python main.py --offline       # use only the cached data in data/raw
python main.py --refresh       # ignore the cache and download again
python main.py --no-figures    # skip the charts
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from src.cleaning import DataQualityError
from src.config import ConfigError, load_config
from src.data import DataFetchError
from src.pipeline import run_pipeline

DEFAULT_CONFIG = Path(__file__).resolve().parent / "config.yaml"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Measure corporate FX exposure to the US dollar across Southeast Asia."
    )
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG, help="path to config.yaml (default: next to main.py)"
    )
    parser.add_argument("--refresh", action="store_true", help="ignore cached data and download again")
    parser.add_argument(
        "--offline", action="store_true", help="use cached data only; fail if any year is missing"
    )
    parser.add_argument("--no-figures", action="store_true", help="skip drawing the charts")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=args.log_level, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S"
    )
    if args.refresh and args.offline:
        logging.error("--refresh and --offline cannot be combined")
        return 2
    try:
        cfg = load_config(args.config)
        results = run_pipeline(
            cfg, refresh=args.refresh, offline=args.offline, make_figures=not args.no_figures
        )
    except (ConfigError, DataFetchError, DataQualityError) as exc:
        logging.error("%s", exc)
        return 1
    logging.info("Done. Tables: %s", cfg.output.tables_dir)
    if results.figures:
        logging.info("Charts: %s", cfg.output.figures_dir)
    logging.info("Findings: %s", results.findings_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
