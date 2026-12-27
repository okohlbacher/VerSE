#!/usr/bin/env python3
"""Makes the databases of the note (checksums: ../parameters/fasta.sha256).

  make_databases.py subset N IN.fasta OUT.fasta   every N-th protein (N-th, 2N-th, ...): ocean-16.fasta and ocean-4.fasta from
                                                  GP15GP17_MAD.fasta.transdecoder.fasta (PXD082533) with N = 16 and N = 4
  make_databases.py decoys IN.fasta OUT.fasta     all proteins, then their reversed sequences (prefix rev_, an initial M stays in
                                                  place), for MSFragger; ProSE and Sage make their own decoys"""
import sys


def subset(n, source, target):
    k, keep = 0, False
    with open(source, "rb") as i, open(target, "wb") as o:
        for line in i:
            if line.startswith(b">"): k += 1; keep = k % n == 0
            if keep: o.write(line)


def decoys(source, target):
    text = open(source).read(); proteins = []
    for line in text.splitlines():
        if line[0] == ">": proteins.append([line[1:], ""])
        else: proteins[-1][1] += line.strip()
    with open(target, "w") as o:
        o.write(text)
        for name, s in proteins:
            r = "M" + s[:0:-1] if s[0] == "M" else s[::-1]
            o.write(f">rev_{name}\n" + "".join(r[i:i + 60] + "\n" for i in range(0, len(r), 60)))


if len(sys.argv) == 5 and sys.argv[1] == "subset": subset(int(sys.argv[2]), *sys.argv[3:])
elif len(sys.argv) == 4 and sys.argv[1] == "decoys": decoys(*sys.argv[2:])
else: sys.exit(__doc__)
