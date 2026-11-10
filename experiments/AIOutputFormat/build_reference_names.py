#!/usr/bin/env python3
"""Build a reference list of English common (vernacular) names of organisms.

The list is meant for comparison against the items returned by the animals
experiment (results/<experiment>_<timestamp>_unique_items.txt). It is written
in the same shape as those files: UTF-8, one name per line, lowercased,
deduplicated and sorted, so `comm`, `diff` or a Python set comparison works
directly.

Sources (all free and open; downloaded on first use and cached):
  gbif  GBIF Backbone Taxonomy, VernacularName.tsv + Taxon.tsv  (CC BY 4.0)
        https://hosted-datasets.gbif.org/datasets/backbone/current/backbone.zip
  ncbi  NCBI Taxonomy taxdump, names.dmp + nodes.dmp           (public domain)
        https://ftp.ncbi.nlm.nih.gov/pub/taxonomy/taxdump.tar.gz
  itis  Integrated Taxonomic Information System, SQLite build  (public domain)
        https://www.itis.gov/downloads/itisSqlite.zip

Outputs (in --output-dir, default reference/):
  organism_common_names.txt        names only, comparison-ready
  organism_common_names.tsv.gz     gzipped TSV: name, kingdom, rank, sources,
                                   scientific_name
  organism_common_names.meta.json  sources, download dates, licences, counts

Kingdoms are reported in GBIF style (Animalia, Plantae, Fungi, Bacteria,
Archaea, Chromista, Protozoa, Viruses, ...) for every source, so the TSV can be
filtered to animals later with e.g. `zcat ... | awk -F'\\t' '$2=="Animalia"'`.

Uses only the Python standard library.
"""

import argparse
import csv
import gzip
import io
import json
import re
import sqlite3
import sys
import tarfile
import time
import unicodedata
import urllib.request
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "reference"
DEFAULT_CACHE_DIR = DEFAULT_OUTPUT_DIR / "downloads"
OUTPUT_BASENAME = "organism_common_names"
USER_AGENT = "reference-name-builder/1.0 (python urllib)"
PROGRESS_EVERY = 500_000  # rows between progress lines when streaming big files


@dataclass(frozen=True)
class Source:
    """One downloadable taxonomy source."""
    key: str
    title: str
    url: str
    filename: str
    licence: str


SOURCES: Dict[str, Source] = {
    "gbif": Source("gbif", "GBIF Backbone Taxonomy",
                   "https://hosted-datasets.gbif.org/datasets/backbone/current/backbone.zip",
                   "backbone.zip", "CC BY 4.0 (cite: GBIF Secretariat, GBIF Backbone Taxonomy)"),
    "ncbi": Source("ncbi", "NCBI Taxonomy",
                   "https://ftp.ncbi.nlm.nih.gov/pub/taxonomy/taxdump.tar.gz",
                   "taxdump.tar.gz", "Public domain (US Government work)"),
    "itis": Source("itis", "Integrated Taxonomic Information System (ITIS)",
                   "https://www.itis.gov/downloads/itisSqlite.zip",
                   "itisSqlite.zip", "Public domain (US Government work)"),
}

# Ranks at or below species. Anything else (genus, family, order, class...)
# is a group name such as "sharks" or "oaks"; --species-only drops those.
SPECIES_RANKS = {
    "species", "subspecies", "variety", "subvariety", "form", "forma", "subform",
    "infraspecific name", "infrasubspecific name", "race", "stirps", "morph",
    "aberration", "natio", "strain", "isolate", "serotype", "serogroup",
    "biotype", "forma specialis", "cultivar", "pathovar", "species group",
    "species subgroup",
}

# NCBI tax_id -> GBIF-style kingdom. The nearest listed ancestor wins, so the
# more specific eukaryote groups must be checked before Eukaryota itself.
NCBI_KINGDOM_ROOTS = {
    33208: "Animalia",      # Metazoa
    33090: "Plantae",       # Viridiplantae
    2763: "Plantae",        # Rhodophyta (GBIF places red algae in Plantae)
    4751: "Fungi",
    2: "Bacteria",
    2157: "Archaea",
    10239: "Viruses",
    2759: "Eukaryota (other)",
}


@dataclass(frozen=True)
class NameRecord:
    """One common name attached to one taxon by one source."""
    name: str
    kingdom: str
    rank: str
    source: str
    scientific_name: str


def log(message: str) -> None:
    """Print a timestamped progress line immediately."""
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


# --------------------------------------------------------------------------
# Name normalisation (mirrors the experiment's item cleanup where relevant)
# --------------------------------------------------------------------------

_PARENTHETICAL_RE = re.compile(r"\s*\([^)]*\)")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_name(raw: str) -> str:
    """Normalise a vernacular name the way experiment items are normalised:
    Unicode NFC, parenthetical content removed (item_cleanup's
    Remove-Parenthetical), outer quotes stripped, whitespace collapsed,
    lowercased. Internal hyphens and apostrophes are kept
    ("black-capped chickadee", "darwin's finch"). Returns "" for junk."""
    name = unicodedata.normalize("NFC", raw or "")
    name = _PARENTHETICAL_RE.sub("", name)
    name = _WHITESPACE_RE.sub(" ", name).strip()
    while _is_quoted(name):
        name = name[1:-1].strip()
    return name.lower()


def _is_quoted(text: str) -> bool:
    """True if text is wrapped in a matching pair of single or double quotes."""
    return len(text) >= 2 and text[0] in "\"'" and text[-1] == text[0]


def is_species_rank(rank: str) -> bool:
    """True if the rank is species level or below (not a group name)."""
    return rank.strip().lower() in SPECIES_RANKS


# --------------------------------------------------------------------------
# Downloading
# --------------------------------------------------------------------------

def remote_size(url: str) -> Optional[int]:
    """Return the Content-Length of url via HEAD, or None if unavailable."""
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            length = response.headers.get("Content-Length")
            return int(length) if length else None
    except OSError as exc:
        log(f"  Could not check size of {url}: {exc}")
        return None


def download(source: Source, cache_dir: Path, offline: bool) -> Path:
    """Ensure source's archive is present in cache_dir; download if missing or
    if its size differs from the server's. Returns the local path."""
    target = cache_dir / source.filename
    if offline:
        return _offline_archive(source, target)
    expected = remote_size(source.url)
    if _cache_is_current(target, expected):
        log(f"{source.key}: using cached {target} ({target.stat().st_size / 1e6:,.0f} MB)")
        return target
    cache_dir.mkdir(parents=True, exist_ok=True)
    log(f"{source.key}: downloading {source.url} -> {target}")
    _stream_to_file(source.url, target, expected)
    return target


def _offline_archive(source: Source, target: Path) -> Path:
    """Return the cached archive for --offline, or exit if it is missing."""
    if not target.exists():
        sys.exit(f"--offline given but {target} does not exist")
    log(f"{source.key}: using cached {target} (offline)")
    return target


def _cache_is_current(target: Path, expected: Optional[int]) -> bool:
    """True if target exists and matches the server's size (or size is unknown)."""
    if not target.exists():
        return False
    return expected is None or target.stat().st_size == expected


class _DownloadProgress:
    """Logs download progress every 5% of the expected size."""

    def __init__(self, label: str, expected: Optional[int]):
        self.label, self.expected = label, expected or 0
        self.done, self.next_report = 0, 5

    def add(self, size: int) -> None:
        """Record size more bytes and log if another 5% step was crossed."""
        self.done += size
        if self.expected and self.done * 100 / self.expected >= self.next_report:
            log(f"  {self.label}: {self.next_report}% "
                f"({self.done / 1e6:,.0f} of {self.expected / 1e6:,.0f} MB)")
            self.next_report += 5


def _stream_to_file(url: str, target: Path, expected: Optional[int]) -> None:
    """Download url to target via a .part file, printing progress every 5%."""
    partial = target.with_suffix(target.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    progress = _DownloadProgress(target.name, expected)
    with urllib.request.urlopen(request, timeout=60) as response, open(partial, "wb") as out:
        while chunk := response.read(1 << 20):
            out.write(chunk)
            progress.add(len(chunk))
    partial.replace(target)
    log(f"  {target.name}: download complete ({progress.done / 1e6:,.0f} MB)")


# --------------------------------------------------------------------------
# GBIF Backbone Taxonomy
# --------------------------------------------------------------------------

def _zip_member(archive: zipfile.ZipFile, basename: str) -> str:
    """Find a member of archive by basename (archives may nest a folder)."""
    for member in archive.namelist():
        if member.rsplit("/", 1)[-1] == basename:
            return member
    raise FileNotFoundError(f"{basename} not found in {archive.filename}")


def _iter_tsv(archive: zipfile.ZipFile, basename: str) -> Iterator[Dict[str, str]]:
    """Stream rows of a headed TSV member of archive as dicts, with progress."""
    member = _zip_member(archive, basename)
    log(f"  reading {archive.filename}!{member}")
    with archive.open(member) as raw:
        text = io.TextIOWrapper(raw, encoding="utf-8", errors="replace", newline="")
        header = text.readline().rstrip("\r\n").split("\t")
        for count, line in enumerate(text, 1):
            if count % PROGRESS_EVERY == 0:
                log(f"    {basename}: {count:,} rows")
            yield dict(zip(header, line.rstrip("\r\n").split("\t")))


GBIF_ENGLISH_CODES = {"en", "eng", "english"}


def gbif_records(archive_path: Path) -> Iterator[NameRecord]:
    """English vernacular names from the GBIF Backbone, with kingdom and rank
    taken from Taxon.tsv. Two passes: vernaculars first (small), then only the
    taxa that have an English name."""
    with zipfile.ZipFile(archive_path) as archive:
        names_by_taxon = _gbif_english_names(archive)
        log(f"  GBIF: {len(names_by_taxon):,} taxa have English names; looking up their kingdom and rank")
        for row in _iter_tsv(archive, "Taxon.tsv"):
            yield from _gbif_taxon_records(row, names_by_taxon.get(row.get("taxonID", ""), ()))


def _gbif_english_names(archive: zipfile.ZipFile) -> Dict[str, Set[str]]:
    """Map GBIF taxonID -> set of English vernacular names."""
    names_by_taxon: Dict[str, Set[str]] = defaultdict(set)
    for row in _iter_tsv(archive, "VernacularName.tsv"):
        if row.get("language", "").lower() in GBIF_ENGLISH_CODES:
            names_by_taxon[row["taxonID"]].add(row.get("vernacularName", ""))
    return names_by_taxon


def _gbif_taxon_records(row: Dict[str, str], names: Iterable[str]) -> Iterator[NameRecord]:
    """NameRecords for each English name of one Taxon.tsv row."""
    scientific = row.get("canonicalName") or row.get("scientificName", "")
    kingdom = row.get("kingdom") or "incertae sedis"
    rank = row.get("taxonRank", "").lower()
    for name in names:
        yield NameRecord(name, kingdom, rank, "gbif", scientific)


# --------------------------------------------------------------------------
# NCBI Taxonomy
# --------------------------------------------------------------------------

NCBI_NAME_CLASSES = {"common name", "genbank common name", "blast name"}


def _iter_dmp(archive: tarfile.TarFile, member: str) -> Iterator[List[str]]:
    """Stream rows of an NCBI .dmp file (fields separated by '\\t|\\t')."""
    log(f"  reading {archive.name}!{member}")
    handle = archive.extractfile(member)
    if handle is None:
        raise FileNotFoundError(f"{member} not found in {archive.name}")
    for count, line in enumerate(io.TextIOWrapper(handle, encoding="utf-8", errors="replace"), 1):
        if count % PROGRESS_EVERY == 0:
            log(f"    {member}: {count:,} rows")
        yield line.rstrip("\t|\r\n").split("\t|\t")


def _ncbi_kingdom(tax_id: int, parents: Dict[int, int], cache: Dict[int, str]) -> str:
    """Walk up the NCBI tree to the nearest NCBI_KINGDOM_ROOTS ancestor,
    memoising every node visited. Nodes with no such ancestor are
    "unclassified"."""
    path = []
    node = tax_id
    while not _ncbi_walk_ends(node, parents, cache):
        path.append(node)
        node = parents[node]
    kingdom = cache.get(node) or NCBI_KINGDOM_ROOTS.get(node, "unclassified")
    for visited in path + [node]:
        cache[visited] = kingdom
    return kingdom


def _ncbi_walk_ends(node: int, parents: Dict[int, int], cache: Dict[int, str]) -> bool:
    """True if the kingdom walk stops at node: already known, a kingdom root,
    or the tree root (tax_id 1 is its own parent; unknown ids also stop)."""
    if node in cache or node in NCBI_KINGDOM_ROOTS:
        return True
    return parents.get(node, node) == node


def ncbi_records(archive_path: Path) -> Iterator[NameRecord]:
    """Common names from NCBI Taxonomy names.dmp ("common name", "genbank
    common name" and "blast name" classes; blast names are group names such
    as "birds"). NCBI common names are English."""
    with tarfile.open(archive_path, "r:gz") as archive:
        parents: Dict[int, int] = {}
        ranks: Dict[int, str] = {}
        for fields in _iter_dmp(archive, "nodes.dmp"):
            tax_id = int(fields[0])
            parents[tax_id] = int(fields[1])
            ranks[tax_id] = fields[2]
        common: List[Tuple[int, str]] = []
        scientific: Dict[int, str] = {}
        for fields in _iter_dmp(archive, "names.dmp"):
            tax_id, name_class = int(fields[0]), fields[3]
            if name_class in NCBI_NAME_CLASSES:
                common.append((tax_id, fields[1]))
            elif name_class == "scientific name":
                scientific[tax_id] = fields[1]
    log(f"  NCBI: {len(common):,} common names; resolving kingdoms")
    kingdom_cache: Dict[int, str] = {}
    for tax_id, name in common:
        yield NameRecord(name, _ncbi_kingdom(tax_id, parents, kingdom_cache),
                         ranks.get(tax_id, ""), "ncbi", scientific.get(tax_id, ""))


# --------------------------------------------------------------------------
# ITIS
# --------------------------------------------------------------------------

ITIS_QUERY = """
    SELECT v.vernacular_name, k.kingdom_name, t.rank_name, u.complete_name
    FROM vernaculars v
    JOIN taxonomic_units u ON u.tsn = v.tsn
    JOIN kingdoms k ON k.kingdom_id = u.kingdom_id
    JOIN taxon_unit_types t ON t.kingdom_id = u.kingdom_id AND t.rank_id = u.rank_id
    WHERE v.language = 'English'
"""


def _extract_itis_db(archive_path: Path) -> Path:
    """Extract the ITIS .sqlite file next to the archive (once) and return it."""
    with zipfile.ZipFile(archive_path) as archive:
        member = next((m for m in archive.namelist() if m.lower().endswith(".sqlite")), None)
        if member is None:
            raise FileNotFoundError(f"No .sqlite file inside {archive_path}")
        target = archive_path.parent / "itis" / Path(member).name
        info = archive.getinfo(member)
        if not target.exists() or target.stat().st_size != info.file_size:
            log(f"  extracting {archive_path}!{member} -> {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as src, open(target, "wb") as dst:
                while chunk := src.read(1 << 20):
                    dst.write(chunk)
        return target


def itis_records(archive_path: Path) -> Iterator[NameRecord]:
    """English vernacular names from ITIS with kingdom and rank."""
    db_path = _extract_itis_db(archive_path)
    log(f"  querying {db_path}")
    connection = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    try:
        for name, kingdom, rank, scientific in connection.execute(ITIS_QUERY):
            yield NameRecord(name, (kingdom or "").strip(), (rank or "").strip().lower(),
                             "itis", scientific or "")
    finally:
        connection.close()


READERS = {"gbif": gbif_records, "ncbi": ncbi_records, "itis": itis_records}


# --------------------------------------------------------------------------
# Merging and output
# --------------------------------------------------------------------------

@dataclass
class Merged:
    """Aggregated reference data. rows maps (name, kingdom, rank) to
    [set of sources, example scientific name]."""
    rows: Dict[Tuple[str, str, str], list]
    raw_counts: Dict[str, int]
    kept_counts: Dict[str, int]


def merge(records_by_source: Dict[str, Iterable[NameRecord]], species_only: bool) -> Merged:
    """Normalise and merge records from all sources, deduplicating on
    (name, kingdom, rank) and remembering which sources supplied each."""
    rows: Dict[Tuple[str, str, str], list] = {}
    raw_counts: Dict[str, int] = defaultdict(int)
    kept_counts: Dict[str, int] = defaultdict(int)
    for source, records in records_by_source.items():
        log(f"Processing {SOURCES[source].title} ({source})")
        for record in records:
            raw_counts[source] += 1
            name = normalize_name(record.name)
            if not _keep(name, record.rank, species_only):
                continue
            kept_counts[source] += 1
            entry = rows.setdefault((name, record.kingdom, record.rank), [set(), record.scientific_name])
            entry[0].add(source)
        log(f"  {source}: {raw_counts[source]:,} English names read, {kept_counts[source]:,} kept")
    return Merged(rows, dict(raw_counts), dict(kept_counts))


def _keep(name: str, rank: str, species_only: bool) -> bool:
    """True if a normalised name should go into the reference list."""
    if not name:
        return False
    return is_species_rank(rank) or not species_only


def write_outputs(merged: Merged, output_dir: Path, args: argparse.Namespace,
                  archives: Dict[str, Path]) -> Dict[str, Path]:
    """Write the .txt, .tsv and .meta.json outputs; return their paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {ext: output_dir / f"{OUTPUT_BASENAME}{ext}" for ext in (".txt", ".tsv.gz", ".meta.json")}

    unique_names = sorted({name for name, _, _ in merged.rows})
    with open(paths[".txt"], "w", encoding="utf-8", newline="\n") as out:
        out.writelines(name + "\n" for name in unique_names)
    log(f"Wrote {len(unique_names):,} unique names to {paths['.txt']}")

    _write_tsv_gz(merged, paths[".tsv.gz"])
    log(f"Wrote {len(merged.rows):,} name/kingdom/rank rows to {paths['.tsv.gz']}")

    paths[".meta.json"].write_text(json.dumps(
        _metadata(merged, args, archives, len(unique_names)), indent=2), encoding="utf-8")
    log(f"Wrote provenance to {paths['.meta.json']}")
    return paths


def _write_tsv_gz(merged: Merged, path: Path) -> None:
    """Write the name/kingdom/rank/sources/scientific_name table as gzipped
    TSV. The gzip header timestamp is fixed (mtime=0) so identical data gives
    an identical file, keeping git diffs quiet on rebuilds."""
    with open(path, "wb") as raw, \
            gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as zipped, \
            io.TextIOWrapper(zipped, encoding="utf-8", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
        writer.writerow(["name", "kingdom", "rank", "sources", "scientific_name"])
        for (name, kingdom, rank), (sources, scientific) in sorted(merged.rows.items()):
            writer.writerow([name, kingdom, rank, ",".join(sorted(sources)), scientific])


def _metadata(merged: Merged, args: argparse.Namespace, archives: Dict[str, Path],
              unique_count: int) -> dict:
    """Provenance and counts for the .meta.json sidecar."""
    by_kingdom: Dict[str, Set[str]] = defaultdict(set)
    for name, kingdom, _ in merged.rows:
        by_kingdom[kingdom].add(name)
    return {
        "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "language": "English",
        "speciesOnly": args.species_only,
        "normalisation": "NFC; parentheticals removed; outer quotes stripped; "
                         "whitespace collapsed; lowercased",
        "sources": {
            key: {
                "title": SOURCES[key].title, "url": SOURCES[key].url,
                "licence": SOURCES[key].licence,
                "archiveModified": datetime.fromtimestamp(
                    path.stat().st_mtime, timezone.utc).isoformat(timespec="seconds"),
                "namesRead": merged.raw_counts.get(key, 0),
                "namesKept": merged.kept_counts.get(key, 0),
            } for key, path in archives.items()
        },
        "uniqueNames": unique_count,
        "tsvRows": len(merged.rows),
        "uniqueNamesByKingdom": {k: len(v) for k, v in sorted(by_kingdom.items())},
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Build an English common-name reference list of organisms "
                    "from GBIF, NCBI and ITIS, for comparison with experiment results.",
        epilog="Example: python build_reference_names.py --sources gbif,ncbi")
    parser.add_argument("--sources", default="gbif,ncbi,itis",
                        help="Comma-separated sources to use: gbif, ncbi, itis (default: all)")
    parser.add_argument("--species-only", action="store_true",
                        help="Keep only species-level (and below) names; drop group names "
                             "such as 'sharks' or 'birds'")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help=f"Where to write outputs (default: {DEFAULT_OUTPUT_DIR})")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR,
                        help=f"Where downloaded archives are kept (default: {DEFAULT_CACHE_DIR})")
    parser.add_argument("--offline", action="store_true",
                        help="Do not contact the servers; use cached archives only")
    args = parser.parse_args(argv)
    args.source_list = [s.strip().lower() for s in args.sources.split(",") if s.strip()]
    unknown = [s for s in args.source_list if s not in SOURCES]
    if unknown or not args.source_list:
        parser.error(f"unknown or missing source(s): {', '.join(unknown) or '(none)'}; "
                     f"choose from {', '.join(SOURCES)}")
    return args


def main(argv: Optional[List[str]] = None) -> int:
    """Download (if needed), extract, merge and write the reference list."""
    args = parse_args(argv)
    started = time.monotonic()
    log(f"Sources: {', '.join(args.source_list)}; species only: {args.species_only}")
    archives = {key: download(SOURCES[key], args.cache_dir, args.offline) for key in args.source_list}
    readers = {key: READERS[key](path) for key, path in archives.items()}
    merged = merge(readers, args.species_only)
    write_outputs(merged, args.output_dir, args, archives)
    log(f"Done in {time.monotonic() - started:,.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
