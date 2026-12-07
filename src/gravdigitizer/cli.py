"""Command-line interface for GravDigitizer."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from gravdigitizer.raster_inspector import inspect_directory


def _build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    parser = argparse.ArgumentParser(prog="gravdigitizer")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="inspect TIFF metadata in a directory",
    )
    inspect_parser.add_argument("input_dir", type=Path)
    inspect_parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/output/raster_inventory.csv"),
        help="CSV report path (default: %(default)s)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return its process exit code."""
    args = _build_parser().parse_args(argv)

    if not args.input_dir.is_dir():
        print(
            f"Error: input directory does not exist: {args.input_dir}",
            file=sys.stderr,
        )
        return 2

    try:
        processed, failed = inspect_directory(args.input_dir, args.output)
    except FileNotFoundError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2

    print(
        f"Processed {processed} TIFF file(s); failed {failed}. "
        f"CSV: {args.output}"
    )
    return 0
