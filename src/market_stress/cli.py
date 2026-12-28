"""Command line: ``market-stress run``."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="market-stress", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="download data if needed, run the test, write reports")
    run.add_argument("--refresh", action="store_true", help="download the data again")
    run.add_argument("--data-dir", type=Path, default=Path("data"))
    run.add_argument("--out-dir", type=Path, default=Path("reports"))
    args = parser.parse_args(argv)

    results = report.run(args.data_dir, args.out_dir, args.refresh)
    print(f"Tested {results['test_start']} to {results['sample_end']}. QLIKE, lower is better:")
    for name, row in sorted(results["forecasts"].items(), key=lambda item: item[1]["qlike"]):
        print(f"  {name:<16} {row['qlike']:.3f}")
    print(f"Full results: {args.out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
