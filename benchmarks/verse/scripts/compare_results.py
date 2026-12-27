#!/usr/bin/env python3
"""Compares the result files (idXML) of two searches:  compare_results.py A B

A and B are folders with idXML files, checksums.tsv files of raw records, or a record in an archive, written as FOLDER:RECORD, for example
../raw/h200-hla2:ProSE-hla2-90runs-cal-on-96threads-1. Exit code 1 if a file differs or is missing.

The checksum (first 20 hexadecimal digits of SHA-256) leaves out what differs between two searches with the same result: dates, run identifiers, file paths,
the name (ProSE or VerSE) and the version of the program, and the search settings, which include the GPU option. On Linux with x86-64 processors, the
checksums are those of ../raw; on macOS and Windows, compare with ProSE on the same machine, because the mathematical functions of the systems differ in the last digits."""
import csv, hashlib, os, re, sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rawdata

SETTING = re.compile(r'name="(Search:|ProSE:|VerSE:|spectra_data|in"|database|threads|gpu)')
DATE = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d")
VERSION = re.compile(r'(name="InferenceEngineVersion" value=")[^"]*'); SAME_VERSION = r"\g<1>3.7.0-pre-HEAD-2026-12-16"      # version of the program in the measurements


def checksum(path):
    """(checksum, lines, peptide-spectrum matches) of a file"""
    h = hashlib.sha256(); lines = matches = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if "<SearchParameters" in line or "</SearchParameters" in line or "<IdentificationRun" in line: continue
            if "<UserParam" in line and SETTING.search(line): continue
            if "<UserParam" in line: line = VERSION.sub(SAME_VERSION, line).replace('name="percolator" value="VerSE"', 'name="percolator" value="ProSE"')     # name of the search engine
            h.update(DATE.sub("DATE", line).encode()); lines += 1; matches += "<PeptideHit " in line
    return h.hexdigest()[:20], lines, matches


def folder(path):
    """[(file, checksum, lines, peptide-spectrum matches)] of the idXML files in a folder"""
    names = sorted(f for f in os.listdir(path) if f.endswith(".idXML"))
    with ProcessPoolExecutor(min(16, os.cpu_count() or 1)) as pool: return [(n, *c) for n, c in zip(names, pool.map(checksum, [os.path.join(path, n) for n in names]))]


def load(text):
    if os.path.isdir(text): return {n: c for n, c, _, _ in folder(text)}
    if os.path.isfile(text):
        with open(text) as f: return {r["file"]: r["checksum"] for r in csv.DictReader(f, delimiter="\t")}
    base, _, record = text.rpartition(":")
    if base and os.path.isdir(base) and (found := rawdata.Folder(base).checksums(record)): return found
    sys.exit(f"not found: {text}")


if __name__ == "__main__":
    if len(sys.argv) != 3: sys.exit(__doc__)
    a, b = load(sys.argv[1]), load(sys.argv[2]); names = sorted(a.keys() | b.keys()); different = [n for n in names if a.get(n) != b.get(n)]
    print(f"{len(names)} files compared, {len(names) - len(different)} identical"); print(*(f"different or missing: {n}" for n in different), sep="\n", end="\n" * bool(different))
    sys.exit(bool(different) or not names)
