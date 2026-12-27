#!/usr/bin/env python3
"""Downloads the spectra of the note from PRIDE, checks them, unpacks and converts them (Linux, macOS).

  fetch_data.py SET DATA [--first N | --runs LIST] [--print] [--no-convert] [--delete] [--mzml]

SET            hla2 (353 runs), astrocyte (1), ocean6 (6), ocean87 (87), or ocean-database (FASTA file of the ocean metaproteomes)
DATA           folder; gets SET/raw/ (downloads), SET/mzpeak/ or SET/mzml/ (converted files), and databases/
--first N      only the first N runs, in the order of the searches (../parameters/runs.tsv)
--runs LIST    only these runs, for example 101-106 or 1,71,340 (positions in the same order)
--print        lists the files with their sizes and stops
--no-convert   downloads and checks only
--delete       deletes a downloaded file after its conversion
--mzml         set hla2: also makes the mzML files for the comparison with Sage and MSFragger

An interrupted download continues where it stopped, and runs that are already converted are not downloaded again. The size and the MD5 checksum of every file are
compared with the lists of PRIDE, for the set hla2 also the SHA-1 checksum. FileConverter and FileFilter of OpenMS must be in the PATH for the conversion."""
import argparse, hashlib, http.client, os, shutil, subprocess, sys, tarfile, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from rawdata import read_tsv

CONVERSION = {"hla2": ("ms2", "mzpeak", ".mzpeak"), "ocean6": ("ms2", "mzpeak", ".mzpeak"), "ocean87": ("all", "mzpeak", ".mzpeak"), "astrocyte": ("ms2ml", "mzml", ".mzML")}
CHUNK = 1 << 22


def correct(path, size, sums):
    """sums: {name of the algorithm: checksum given by PRIDE}"""
    if os.path.getsize(path) != size: return False
    found = {k: hashlib.new(k) for k in sums}
    with open(path, "rb") as f:
        while block := f.read(CHUNK):
            for h in found.values(): h.update(block)
    return all(h.hexdigest() == sums[k] for k, h in found.items())


def positions(text):
    """101-106 or 1,71,340 as a set of numbers"""
    ends = [[int(n) for n in part.split("-")] for part in text.split(",")]; return {n for e in ends for n in range(e[0], e[-1] + 1)}


def request(url, start, end, size):
    """Opens the bytes start to end - 1 of a file; returns (answer, first byte that it contains)"""
    r = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "verse-benchmarks/1.0", "Range": f"bytes={start}-{end - 1}"}), timeout=60)
    if r.status != 206: start, end = 0, size                               # the server ignores the range and sends the whole file
    if (r.headers.get("Content-Length") or str(end - start)) != str(end - start) or r.status == 206 and not r.headers.get("Content-Range", "").startswith(f"bytes {start}-"): r.close(); raise OSError("the server sent something else than the file")
    return r, start


def mend(url, part, other, size):
    """Loads the blocks again in which two downloads of a file differ"""
    with open(part, "r+b") as f, open(other, "rb") as g:
        for start in range(0, size, CHUNK):
            f.seek(start); block = f.read(CHUNK)
            if block == g.read(CHUNK): continue
            r, first = request(url, start, start + len(block), size)
            with r: r.read(start - first); block = r.read(len(block))
            f.seek(start); f.write(block)


def download(url, path, size, sums, attempts=8):
    """Downloads into path.part, continues an earlier part, and renames it after the check. PRIDE sometimes delivers a few wrong bytes. If the checksum is
    wrong, the file is therefore downloaded a second time, and the blocks in which the two copies differ a third time."""
    if os.path.exists(path) and os.path.getsize(path) == size: return      # was checked before it got its name
    part, other = path + ".part", path + ".other"; failed, last, wrong = 0, -1, 0      # failed: attempts without progress
    while failed < attempts and wrong < 4:
        have = os.path.getsize(part) if os.path.exists(part) else 0; failed = 0 if have > last >= 0 else failed + 1; last = have
        if have > size: os.remove(part); have = 0
        try:
            if have < size:
                r, start = request(url, have, size, size)
                with r, open(part, "ab" if start else "wb") as f: shutil.copyfileobj(r, f, CHUNK)
            if os.path.getsize(part) < size: continue
            good = correct(part, size, sums)
            if not good and os.path.exists(other): mend(url, part, other, size); good = correct(part, size, sums)
        except (OSError, http.client.HTTPException) as e: print(f"  {e} at {os.path.getsize(part) / 1e9 if os.path.exists(part) else 0:.2f} GB; next attempt", flush=True); time.sleep(min(60, 2 ** failed)); continue
        if good:
            os.replace(part, path)
            if os.path.exists(other): os.remove(other)
            return
        print("  size or checksum is wrong; one more download", flush=True); os.replace(part, other); wrong += 1; last = -1
    sys.exit(f"{url}: " + (f"wrong checksum after {wrong} downloads" if wrong == 4 else f"{attempts} attempts without progress; the same command continues the download"))


def unpack(path, folder):
    """Unpacks a .d.tar or .d.tar.gz file; returns the .d folder"""
    with tarfile.open(path) as t: t.extractall(folder, filter="data")
    found = [os.path.join(d, n) for d, names, _ in os.walk(folder) for n in names if n.endswith(".d")]
    if len(found) != 1: sys.exit(f"{path}: {len(found)} .d folders instead of one")
    return found[0]


def convert(path, run, data, name, mzml):
    kind, folder, ending = CONVERSION[name]; target = os.path.join(data, name, folder); script = os.path.join(HERE, "convert.sh"); result = os.path.join(target, run + ending)
    if not os.path.exists(result):
        temporary = os.path.join(data, name, "unpacked-" + run)
        try:
            source = path
            if ".d.tar" in os.path.basename(path):
                source = unpack(path, temporary); wanted = os.path.join(os.path.dirname(source), run + ".d")     # the converted file gets the name of the run
                if source != wanted: os.rename(source, wanted); source = wanted
            subprocess.run(["bash", script, kind, source, target], check=True, stdout=subprocess.DEVNULL)
        finally: shutil.rmtree(temporary, ignore_errors=True)
    if mzml and not os.path.exists(os.path.join(data, name, "mzml", run + ".mzML")): subprocess.run(["bash", script, "mzml", result, os.path.join(data, name, "mzml")], check=True, stdout=subprocess.DEVNULL)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("set", choices=[*CONVERSION, "ocean-database"]); p.add_argument("data"); p.add_argument("--first", type=int); p.add_argument("--runs", type=positions, metavar="LIST")
    for name in ("print", "no-convert", "delete", "mzml"): p.add_argument("--" + name, action="store_true")
    a = p.parse_args(); files = [r for r in read_tsv(os.path.join(HERE, "..", "parameters", "pride_files.tsv")) if r["set"] == a.set and (not a.runs or int(r["position"]) in a.runs)][:a.first]
    if a.mzml and a.set != "hla2": p.error("--mzml is for the set hla2")
    total = sum(int(r["bytes"]) for r in files); print(f"{a.set}: {len(files)} files, {total / 1e9:.1f} GB", flush=True)
    if a.print: print(*(f"{int(r['bytes']) / 1e9:8.2f} GB  {r['url']}" for r in files), sep="\n"); return
    database = a.set == "ocean-database"; folder = os.path.join(a.data, "databases" if database else os.path.join(a.set, "raw")); os.makedirs(folder, exist_ok=True)
    if not (database or a.no_convert) and not all(map(shutil.which, ("FileConverter", "FileFilter"))): sys.exit("FileConverter and FileFilter of OpenMS are not in the PATH (--no-convert: download only)")
    for k, r in enumerate(files, 1):
        path = os.path.join(folder, r["file"]); run = r["file"].split(".")[0]; ending = CONVERSION.get(a.set, ("", "", ""))[1:]
        converted = not database and os.path.exists(os.path.join(a.data, a.set, ending[0], run + ending[1])); ready = converted and (not a.mzml or os.path.exists(os.path.join(a.data, a.set, "mzml", run + ".mzML")))
        print(f"{k}/{len(files)} {r['file']}" + (": already converted" if ready else ": only the mzML file is missing" if converted else ""), flush=True)
        if ready: continue
        if not converted: download(r["url"], path, int(r["bytes"]), {k: r[k] for k in ("md5", "sha1") if r[k]})      # the mzML file is made from the mzPeak file
        if database or a.no_convert: continue
        convert(path, run, a.data, a.set, a.mzml)
        if a.delete and os.path.exists(path): os.remove(path)


if __name__ == "__main__": main()
