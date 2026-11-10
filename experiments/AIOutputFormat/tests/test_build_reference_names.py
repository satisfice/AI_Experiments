#!/usr/bin/env python3
"""Unit tests for the pure functions in build_reference_names.py
(no network, no archives).

Run (from experiments/AIOutputFormat):
    python -m unittest tests.test_build_reference_names -v
"""

import contextlib
import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import build_reference_names as brn  # noqa: E402


class NormalizeNameTests(unittest.TestCase):
    """normalize_name must match the experiment's item normalisation."""

    def test_lowercases_and_collapses_whitespace(self):
        self.assertEqual(brn.normalize_name("  Great   White\tShark "), "great white shark")

    def test_removes_parenthetical(self):
        self.assertEqual(brn.normalize_name("Camelopard (giraffe)"), "camelopard")

    def test_strips_nested_outer_quotes(self):
        self.assertEqual(brn.normalize_name("\"'Aardvark'\""), "aardvark")

    def test_keeps_internal_hyphens_and_apostrophes(self):
        self.assertEqual(brn.normalize_name("Black-capped Darwin's Finch"),
                         "black-capped darwin's finch")

    def test_empty_and_junk_become_empty(self):
        self.assertEqual(brn.normalize_name(""), "")
        self.assertEqual(brn.normalize_name("(unknown)"), "")


class KeepTests(unittest.TestCase):
    """_keep applies the --species-only rule and drops empty names."""

    def test_group_names_kept_by_default(self):
        self.assertTrue(brn._keep("sharks", "order", species_only=False))

    def test_group_names_dropped_when_species_only(self):
        self.assertFalse(brn._keep("sharks", "order", species_only=True))

    def test_species_kept_when_species_only(self):
        self.assertTrue(brn._keep("great white shark", "Species", species_only=True))

    def test_empty_name_never_kept(self):
        self.assertFalse(brn._keep("", "species", species_only=False))


class NcbiKingdomTests(unittest.TestCase):
    """_ncbi_kingdom maps NCBI lineages to GBIF-style kingdoms."""

    # 1 root -> 2759 Eukaryota -> 33208 Metazoa -> 100 -> 101
    #                         -> 500 (other eukaryote)
    PARENTS = {1: 1, 2759: 1, 33208: 2759, 100: 33208, 101: 100, 500: 2759, 900: 1}

    def test_animal_lineage(self):
        self.assertEqual(brn._ncbi_kingdom(101, self.PARENTS, {}), "Animalia")

    def test_other_eukaryote(self):
        self.assertEqual(brn._ncbi_kingdom(500, self.PARENTS, {}), "Eukaryota (other)")

    def test_no_kingdom_ancestor_is_unclassified(self):
        self.assertEqual(brn._ncbi_kingdom(900, self.PARENTS, {}), "unclassified")

    def test_memoises_visited_nodes(self):
        cache = {}
        brn._ncbi_kingdom(101, self.PARENTS, cache)
        self.assertEqual(cache[100], "Animalia")


class ParseArgsTests(unittest.TestCase):
    """parse_args validates --sources."""

    def test_default_uses_all_sources(self):
        self.assertEqual(brn.parse_args([]).source_list, ["gbif", "ncbi", "itis"])

    def test_unknown_source_rejected(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            brn.parse_args(["--sources", "gbif,wikipedia"])


if __name__ == "__main__":
    unittest.main()
