#!/usr/bin/env python3
"""Makes the databases of the note and compares them with the checksums in ../parameters/fasta.sha256.

  make_databases.py all DATA                      all databases of the benchmarks in DATA/databases: human-swissprot.fasta (from ../data),
                                                  human-swissprot-decoys.fasta, and, if fetch_data.py has downloaded the ocean database,
                                                  ocean-16.fasta and ocean-4.fasta
  make_databases.py subset N IN.fasta OUT.fasta   every N-th protein (N-th, 2N-th, ...), as in ocean-16.fasta and ocean-4.fasta
  make_databases.py decoys IN.fasta OUT.fasta     all proteins, then their reversed sequences (prefix rev_, an initial M stays in
                                                  place), for MSFragger; VerSE, ProSE, and Sage make their own"""
import hashlib, lzma, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__)); OCEAN = "GP15GP17_MAD.fasta.transdecoder.fasta"


def subset(n, source, target):
    k, keep = 0, False
    with open(source, "rb") as i, open(target, "wb") as o:
        for line in i:
            if line.startswith(b">"): k += 1; keep = k % n == 0
            if keep: o.write(line)


def decoys(source, target):
    with open(source, encoding="utf-8") as f: text = f.read()
    proteins = []
    for line in text.splitlines():
        if line[0] == ">": proteins.append([line[1:], ""])
        else: proteins[-1][1] += line.strip()
    with open(target, "w", encoding="utf-8", newline="\n") as o:
        o.write(text)
        for name, s in proteins:
            r = "M" + s[:0:-1] if s[0] == "M" else s[::-1]
            o.write(f">rev_{name}\n" + "".join(r[i:i + 60] + "\n" for i in range(0, len(r), 60)))


def all_databases(data):
    folder = os.path.join(data, "databases"); os.makedirs(folder, exist_ok=True); path = lambda name: os.path.join(folder, name)
    with open(os.path.join(HERE, "..", "parameters", "fasta.sha256")) as f: expected = {name: h for h, name in map(str.split, f)}
    def human(target):
        with lzma.open(os.path.join(HERE, "..", "data", "human-swissprot.fasta.xz")) as i, open(target, "wb") as o: shutil.copyfileobj(i, o)
    steps = [("human-swissprot.fasta", human), ("human-swissprot-decoys.fasta", lambda t: decoys(path("human-swissprot.fasta"), t))]
    if os.path.exists(path(OCEAN)): steps += [(f"ocean-{n}.fasta", lambda t, n=n: subset(n, path(OCEAN), t)) for n in (16, 4)]
    else: print(f"{OCEAN} is not in {folder}: ocean-16.fasta and ocean-4.fasta are left out (first: fetch_data.py ocean-database {data})")
    for name, make in steps:
        if not os.path.exists(path(name)): make(path(name))
        h = hashlib.sha256()
        with open(path(name), "rb") as f:
            while block := f.read(1 << 22): h.update(block)
        if h.hexdigest() != expected[name]: sys.exit(f"{path(name)}: the checksum is not that of the note")
        print(f"{path(name)}: checksum as in the note")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "all": all_databases(sys.argv[2])
    elif len(sys.argv) == 5 and sys.argv[1] == "subset": subset(int(sys.argv[2]), *sys.argv[3:])
    elif len(sys.argv) == 4 and sys.argv[1] == "decoys": decoys(*sys.argv[2:])
    else: sys.exit(__doc__)
