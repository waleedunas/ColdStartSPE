"""Check an authorized historical study workspace against the final input hashes."""

import argparse
import csv
import hashlib
from pathlib import Path

CATALOG = Path(__file__).resolve().parent / "inputs"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study_root", type=Path)
    args = parser.parse_args()
    expected = {}
    for name, key in [
        ("withheld_inputs.csv", "relative_path"),
        ("final-analysis-inputs.csv", "study_path"),
    ]:
        with (CATALOG / name).open(newline="") as stream:
            for row in csv.DictReader(stream):
                path, digest = row[key], row["sha256"]
                if path in expected and expected[path] != digest:
                    raise ValueError(f"Conflicting reference digests for {path}")
                expected[path] = digest

    verified = 0
    for relative_path, digest in sorted(expected.items()):
        path = args.study_root / relative_path
        if not path.is_file():
            print(f"Missing  {relative_path}")
            continue
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != digest:
            print(f"Changed  {relative_path}")
            continue
        print(f"Matched  {relative_path}")
        verified += 1
    print(f"{verified} of {len(expected)} inputs matched.")
    return 0 if verified == len(expected) else 1


if __name__ == "__main__":
    raise SystemExit(main())
