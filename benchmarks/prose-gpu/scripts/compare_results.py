#!/usr/bin/env python3
"""Compares the result files (idXML) of two searches:  compare_results.py FOLDER_A FOLDER_B

The checksum (SHA-256) of a file leaves out what differs between two searches with the same result: dates, run identifiers,
file paths, the version of the program, and the search settings, which include the GPU option. Exit code 1 if a file differs or is missing."""
import hashlib, os, re, sys
from concurrent.futures import ProcessPoolExecutor

SETTING = re.compile(r'name="(Search:|ProSE:|spectra_data|in"|database|threads|gpu)')
DATE = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d")
VERSION = re.compile(r'(name="InferenceEngineVersion" value=")[^"]*')


def checksum(path):
    h = hashlib.sha256()
    with open(path, encoding="utf-8") as f:
        for line in f:
            if "<SearchParameters" in line or "</SearchParameters" in line or "<IdentificationRun" in line: continue
            if "<UserParam" in line and SETTING.search(line): continue
            h.update(DATE.sub("DATE", VERSION.sub(r"\1", line)).encode())
    return h.hexdigest()


def folder(path):
    names = sorted(f for f in os.listdir(path) if f.endswith(".idXML"))
    with ProcessPoolExecutor() as pool: return dict(zip(names, pool.map(checksum, [os.path.join(path, f) for f in names])))


if __name__ == "__main__":
    if len(sys.argv) != 3: sys.exit(__doc__)
    a, b = folder(sys.argv[1]), folder(sys.argv[2]); names = sorted(a.keys() | b.keys())
    different = [n for n in names if a.get(n) != b.get(n)]
    print(f"{len(names)} files compared, {len(names) - len(different)} identical"); [print("different or missing:", n) for n in different]
    sys.exit(bool(different) or not names)
