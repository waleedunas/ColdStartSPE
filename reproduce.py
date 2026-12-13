#!/usr/bin/env python3
"""Reproduce the manuscript results from the published summary tables or bootstrap draws."""

import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def verify():
    manifest = ROOT / "SHA256SUMS"
    count = 0
    for line in manifest.read_text().splitlines():
        expected, relative = line.split("  ", 1)
        path = ROOT / relative
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Checksum mismatch: {relative}")
        count += 1
    print(f"Verified {count} release files.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reproduced",
        help="Directory for regenerated outputs",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Check the core archive using only the Python standard library",
    )
    parser.add_argument(
        "--bootstrap",
        choices=["primary", "matched", "all"],
        help="Also recompute intervals from Zenodo's 10,000 saved draws",
    )
    parser.add_argument(
        "--bank-dir",
        type=Path,
        default=ROOT / "bootstrap",
        help="Directory containing the bootstrap NPZ files",
    )
    args = parser.parse_args()
    verify()
    if args.verify_only:
        return
    from analysis import figures, tables

    tables.run(args.output / "tables")
    figures.run(args.output / "figures")
    if args.bootstrap:
        from analysis import bootstraps

        bootstraps.run(args.output / "intervals", args.bootstrap, args.bank_dir)
    print("Reproduced files:", args.output.resolve())


if __name__ == "__main__":
    main()
