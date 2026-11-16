#!/usr/bin/env python3
"""No excess blank lines in AIOutputFormat's tracked Python files (PEP 8): at most 2
consecutive blank lines before top-level code, at most 1 before indented code, and none at
the end of a file. Refactors that remove a function tend to leave its surrounding blank
lines behind (summarize.py had a run of 8); this test catches them before a commit.

Run (from experiments/AIOutputFormat):
    python -m unittest tests.test_blank_lines -v
"""

import subprocess
import unittest
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

PROJECT_DIR = Path(__file__).resolve().parent.parent


def _blank_runs(lines: List[str]) -> Iterator[Tuple[int, int, Optional[str]]]:
    """(first line number, length, the line after the run or None at end of file) for every
    run of blank lines."""
    start = None
    for number, line in enumerate(lines + [None], start=1):
        is_blank = line is not None and not line.strip()
        if is_blank and start is None:
            start = number
        elif not is_blank and start is not None:
            yield start, number - start, line
            start = None


def _allowed_blank_lines(next_line: Optional[str]) -> int:
    """PEP 8: none at the end of a file, 1 before indented code, 2 before top-level code."""
    if next_line is None:
        return 0
    return 1 if next_line[:1] in (" ", "\t") else 2


def excess_blank_runs(text: str) -> List[Tuple[int, int, int]]:
    """(first blank line number, run length, allowed length) for every run of blank lines
    longer than PEP 8 allows."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()  # the final newline ends the last line; it is not a blank line
    runs = ((start, length, _allowed_blank_lines(after)) for start, length, after in _blank_runs(lines))
    return [run for run in runs if run[1] > run[2]]


def tracked_python_files() -> List[Path]:
    """Python files git tracks in this folder (falls back to every *.py if git is unavailable)."""
    try:
        listed = subprocess.run(["git", "ls-files", "*.py"], cwd=PROJECT_DIR, capture_output=True,
                                text=True, check=True).stdout.split()
        return [PROJECT_DIR / name for name in listed]
    except (OSError, subprocess.CalledProcessError):
        return sorted(PROJECT_DIR.rglob("*.py"))


class BlankLineTests(unittest.TestCase):

    def test_rule(self):
        self.assertEqual([], excess_blank_runs("import os\n\n\ndef f():\n    x = 1\n\n    return x\n"))
        self.assertEqual([(2, 3, 2)], excess_blank_runs("import os\n\n\n\ndef f():\n    pass\n"))
        self.assertEqual([(3, 2, 1)], excess_blank_runs("def f():\n    x = 1\n\n\n    return x\n"))
        self.assertEqual([(2, 1, 0)], excess_blank_runs("x = 1\n\n"))

    def test_tracked_files_have_no_excess_blank_lines(self):
        problems = []
        for path in tracked_python_files():
            for start, length, allowed in excess_blank_runs(path.read_text(encoding="utf-8")):
                problems.append(f"{path.relative_to(PROJECT_DIR)}:{start}: {length} blank lines (at most {allowed})")
        self.assertEqual([], problems, "\n" + "\n".join(problems))


if __name__ == "__main__":
    unittest.main()
