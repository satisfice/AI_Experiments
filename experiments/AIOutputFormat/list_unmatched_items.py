#!/usr/bin/env python3
"""Print the items in the newest summarize run's _unique_items.txt that are not in
the reference list of organism common names (see build_reference_names.py).
Items go to stdout (UTF-8); the summary line goes to stderr."""
import argparse
import sys
from pathlib import Path

from file_io import find_results_file, companion_path, UNIQUE_ITEMS_FILENAME


def main() -> None:
    """Parse arguments, find the newest unique-items file, print unmatched items."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-t", "--folder", type=Path, default=Path("results"), help="Results folder (default: results)")
    parser.add_argument("-e", "--experiment", help="Use the newest run of this experiment (default: newest of any)")
    parser.add_argument("-r", "--reference", type=Path, default=Path("reference/organism_common_names.txt"),
                        help="Reference list (default: reference/organism_common_names.txt)")
    args = parser.parse_args()

    results = find_results_file(args.folder, args.experiment)
    if results is None:
        sys.exit(f"No summarize results file found in {args.folder}")
    items_file = companion_path(results, UNIQUE_ITEMS_FILENAME)
    reference = set(args.reference.read_text(encoding="utf-8").splitlines())
    unmatched = [item for item in items_file.read_text(encoding="utf-8").splitlines()
                 if item and item not in reference]
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(unmatched))
    print(f"{len(unmatched)} items in {items_file} are not in {args.reference}", file=sys.stderr)


if __name__ == "__main__":
    main()
