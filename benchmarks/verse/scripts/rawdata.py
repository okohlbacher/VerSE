#!/usr/bin/env python3
"""The raw records of the searches: format, writing, reading, and check (../raw/README.md explains the columns).

A folder of raw records contains results.tsv, with one row per search, and the files of each search: time.txt (measured times and memory),
log.txt (output of the program), checksums.tsv (result files), gpu.csv (load of the GPU). These files are in searches/RECORD/ or, to save space,
in searches.tar.xz, which contains the folders RECORD/. Both forms are read.

  python3 rawdata.py FOLDER...    compares results.tsv with the files of each search
"""
import csv, functools, io, os, re, sys, tarfile, zlib

COLUMNS = ("record program build machine node date search dataset set runs input database mass_calibration gpu threads setting repeat exit_code "
           "wall_s user_s sys_s max_rss_kB peak_memory_GiB ms2_spectra ms2_searched proteins peptides fragments psms output output_MB output_files use note").split()
NOTE_DATA = ("hla2", "ocean6", "ocean87", "astrocyte", "sage_test")      # data sets of the note (../parameters/runs.tsv)


def read_tsv(path):
    """Rows of a table as dictionaries; lines that start with # are comments"""
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader((line for line in f if not line.startswith("#")), delimiter="\t"))


def write_tsv(path, comment, columns, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("".join(f"# {line}\n" for line in comment.split("\n")))
        w = csv.writer(f, delimiter="\t", lineterminator="\n"); w.writerow(columns); w.writerows(rows)


# ---- what the files of a search contain
def log_values(text):
    """Numbers of spectra, proteins, peptides, and fragments from the log of ProSE or VerSE (None: not in the log)"""
    v = dict.fromkeys(("ms2_spectra", "ms2_searched", "proteins", "peptides", "fragments"))
    total = re.search(r"\] TOTAL +(\d+) ", text) or re.search(r"\] Input +: .*\((\d+) MS2 spectra\)", text)
    files = max([1] + [int(n) for n in re.findall(r"\] \[\d+/(\d+)\] Searching ", text)])
    if total: v["ms2_spectra"] = int(total[1])
    skipped = re.findall(r"Warning: (\d+) of \d+ MS2 spectra(?: of '.*?')? have a precursor charge outside", text)
    if total and len(skipped) in (0, files): v["ms2_searched"] = v["ms2_spectra"] - sum(map(int, skipped))
    if m := re.search(r"\((\d+) target \+ \d+ decoy proteins", text): v["proteins"] = int(m[1])
    if m := re.search(r"\] Fragment idx : (\d+) peptides / (\d+) fragments", text): v["peptides"], v["fragments"] = int(m[1]), int(m[2])
    return v


def spectra_per_file(text):
    """MS2 spectra of each file, from the table at the end of the log of a search of several files"""
    return [int(n) for n in re.findall(r"(?m)^\s*(?:[\d.]+\s+)?\[(?:VerSE|ProSE)\] +\S+\.(?:mzpeak|mzML|raw|d) +(\d+) +\d+ +[\d.]+%", text)]


def time_values(text):
    """Times and memory from time.txt: the output of time -v (Linux) or time -l (macOS), or four numbers: wall, user, and system time (s), memory (kB)"""
    def find(pattern, scale=1.): m = re.search(pattern, text); return m and float(m[1].replace(",", ".")) * scale
    if "Elapsed (wall clock)" in text:
        clock = re.search(r"m:ss\): ([\d:.]+)", text)[1].split(":")
        return dict(wall_s=sum(float(x) * 60 ** i for i, x in enumerate(reversed(clock))), user_s=find(r"User time \(seconds\): ([\d.]+)"), sys_s=find(r"System time \(seconds\): ([\d.]+)"), max_rss_kB=find(r"Maximum resident set size \(kbytes\): (\d+)"))
    if "peak memory footprint" in text:
        return dict(wall_s=find(r"([\d.,]+) real"), user_s=find(r"([\d.,]+) user"), sys_s=find(r"([\d.,]+) sys"), peak_memory_GiB=find(r"(\d+)  peak memory footprint", 2 ** -30))
    return dict(zip(("wall_s", "user_s", "sys_s", "max_rss_kB"), map(float, text.split()))) if text.split() else {}


# ---- writing
def record_name(r):
    """Name of a search within its folder: program-search-runs-..., for data that are not those of the note program-data-search-runs-..."""
    setting = re.sub(r"\W+", "-", r["setting"]).strip("-")
    if len(setting) > 30: setting = f"{setting[:20]}-{zlib.crc32(r['setting'].encode()):08x}"
    parts = [r["program"], "" if r["dataset"] in NOTE_DATA else re.sub(r"\W+", "-", r["dataset"]).strip("-"), r["search"], f"{r['runs']}run" + "s" * (str(r['runs']) != "1"), r["set"] and f"set{r['set']}", "original-scans" if "original" in r["input"] else "", "cal-" + ("on" if r["mass_calibration"] == "true" else "off"),
             r["gpu"] and f"gpu-{r['gpu']}", r["output"], setting, f"{r['threads']}threads", str(r["repeat"])]
    return "-".join(p for p in parts if p)


def order(r):
    return r["program"] != "ProSE", r["program"], r["dataset"], r["search"], r["mass_calibration"], r["input"], r["gpu"], int(r["runs"]), str(r["set"]), int(r["threads"]), r["build"], r["output"], int(r["repeat"])


def write_results(folder, comment, rows):
    used = [c for c in COLUMNS if any(r[c] != "" for r in rows)]
    write_tsv(os.path.join(folder, "results.tsv"), comment, used, [[r[c] for c in used] for r in rows])


def write_folder(folder, comment, rows, files):
    """files: {record: {name of the file: text}}. The archive does not depend on the time or the user."""
    os.makedirs(folder, exist_ok=True); write_results(folder, comment, rows)
    with tarfile.open(os.path.join(folder, "searches.tar.xz"), "w:xz", preset=9, format=tarfile.USTAR_FORMAT) as t:
        for record in sorted(files):
            for name in sorted(files[record]):
                data = files[record][name].encode(); info = tarfile.TarInfo(f"{record}/{name}"); info.size = len(data); info.mode = 0o644; t.addfile(info, io.BytesIO(data))


# ---- reading
class Folder:
    def __init__(self, path):
        self.path = path; self.name = os.path.basename(os.path.normpath(path))
        self.rows = [dict.fromkeys(COLUMNS, "") | r for r in read_tsv(os.path.join(path, "results.tsv"))]
        for r in self.rows: r["folder"] = self

    @functools.cached_property
    def archive(self):
        path = os.path.join(self.path, "searches.tar.xz")
        if not os.path.exists(path): return {}
        with tarfile.open(path) as t: return {i.name: t.extractfile(i).read().decode() for i in t if i.isfile()}

    def file(self, record, name):
        """Text of a file of a search, or None"""
        path = os.path.join(self.path, "searches", record, name)
        if os.path.exists(path):
            with open(path, encoding="utf-8", errors="replace") as f: return f.read()
        return self.archive.get(f"{record}/{name}")

    def checksums(self, record):
        text = self.file(record, "checksums.tsv"); return {r["file"]: r["checksum"] for r in csv.DictReader(io.StringIO(text or ""), delimiter="\t")}


def folders(paths):
    """All folders with a results.tsv below the given folders"""
    return [Folder(d) for path in paths for d in sorted({os.path.dirname(os.path.join(a, "results.tsv")) for a, _, names in os.walk(path) if "results.tsv" in names})]


def check(folder):
    """Compares results.tsv with time.txt, log.txt, and checksums.tsv; returns (values compared, differences)"""
    n, bad = 0, []
    for r in folder.rows:
        found = time_values(folder.file(r["record"], "time.txt") or ""); log = folder.file(r["record"], "log.txt")
        if log and r["program"] in ("ProSE", "VerSE"): found |= log_values(log)
        for key, value in found.items():
            if value is None or r[key] == "": continue
            n += 1; tolerance = {"peak_memory_GiB": .06, "wall_s": .025}.get(key, .006)   # rounding; M3 Ultra: wall_s includes the start of the program time
            if abs(float(r[key]) - value) > tolerance: bad.append(f"{folder.name}/{r['record']}: {key} {r[key]} in results.tsv, {value} in the files of the search")
        files = folder.checksums(r["record"])
        if files: n += 1; bad += [] if len(files) == int(r["runs"]) else [f"{folder.name}/{r['record']}: {len(files)} result files for {r['runs']} runs"]
    return n, bad


if __name__ == "__main__":
    if len(sys.argv) < 2: sys.exit(__doc__)
    result = [check(f) for f in folders(sys.argv[1:])]; problems = [b for _, bad in result for b in bad]
    print(f"{sum(n for n, _ in result)} values compared with the files of the searches, {len(problems)} differ"); print(*problems, sep="\n", end="")
    sys.exit(bool(problems))
