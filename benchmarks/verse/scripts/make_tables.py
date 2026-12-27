#!/usr/bin/env python3
"""Makes the tables of measurements (../tables) from the raw records (../raw or a folder of your own). Called by make_all.py.

Every value comes from a record: times and memory from results.tsv, which rawdata.check compares with the files of each search; numbers of
spectra, proteins, peptides, and fragments from the logs; the comparison of results from the checksums of the result files."""
import glob, os, re, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import rawdata, reduce_time_log
from rawdata import read_tsv, write_tsv

BYTES_PER_INDEX_ENTRY = 4        # constant of the source code of VerSE (FragmentIndex), not a measurement
SHARE = {"ocean-16.fasta": "1/16", "ocean-4.fasta": "1/4"}     # part of the proteins of PXD082533 (make_databases.py)
MAIN = ("ProSE", "VerSE")


def memory(r):
    """Peak memory in GiB: peak resident set size on Linux, peak memory footprint on macOS, peak working set on Windows"""
    return r["peak_memory_GiB"] and f"{float(r['peak_memory_GiB']):.3f}" or (r["max_rss_kB"] and f"{float(r['max_rss_kB']) / 2 ** 20:.3f}")


def cpu_time(r): return f"{float(r['user_s']) + float(r['sys_s']):.0f}" if r["user_s"] else ""
def wall(r): return f"{float(r['wall_s']):.2f}"
def program(r): return r["program"] + (", GPU off" if r["gpu"] == "off" else "")
def on_off(r): return r["mass_calibration"]


def machine_table(raw):
    """Rows of all machines.tsv; a machine that is described twice keeps the first row"""
    found = {}
    for folder in raw:
        for path in sorted(glob.glob(os.path.join(folder, "**", "machines.tsv"), recursive=True), key=lambda p: (p.count(os.sep), p)):
            for r in read_tsv(path): found.setdefault(r["machine"], r)
    return found


def make(raw, out):
    """raw: folders with raw records; out: folder for the tables. Returns the list of problems that rawdata.check found."""
    folders = rawdata.folders(raw)
    if not folders: sys.exit(f"no results.tsv in {', '.join(raw)}")
    os.makedirs(out, exist_ok=True); [os.remove(p) for p in glob.glob(os.path.join(out, "*.tsv"))]
    problems = [p for f in folders for p in rawdata.check(f)[1]]
    rows = [r for f in folders for r in f.rows if r["exit_code"] == "0"]; machines = machine_table(raw); place = {m: i for i, m in enumerate(machines)}
    missing = {r["machine"] for r in rows} - machines.keys()
    if missing: sys.exit(f"machines.tsv is missing or has no row for: {', '.join(sorted(missing))} (columns: as in the published raw/machines.tsv)")
    def table(name, comment, columns, content):
        if content: write_tsv(os.path.join(out, name + ".tsv"), comment, columns, content)
    columns = list(next(iter(machines.values())))
    table("machines", "Machines. threads: number of threads of both programs in the searches that are compared. gpu empty: machine without a GPU. M3 Ultra: CPU and GPU share the memory.\nA100: the machine has 64 cores; ProSE ran on two machines without a GPU with the same processors. prose_from: machine whose result files of ProSE were also used (Table S2).",
          columns, [[r[c] for c in columns] for r in machines.values()])

    # ---- which search belongs to which table
    usual = lambda r: r["program"] in MAIN and r["use"] != "extra" and r["threads"] == machines[r["machine"]]["threads"]
    hla = [r for r in rows if usual(r) and (r["dataset"], r["search"]) == ("hla2", "hla2")]
    ocean = [r for r in rows if usual(r) and r["dataset"] in ("ocean6", "ocean87") and r["search"] == "tryptic"]
    one = [r for r in rows if usual(r) and r["dataset"] == "astrocyte"]
    own = [r for r in rows if usual(r) and r["dataset"] not in ("hla2", "ocean6", "ocean87", "astrocyte", "sage_test")]
    formats = [r for r in rows if r["output"]]
    by_program = lambda r: (MAIN.index(r["program"]), r["gpu"] == "off")

    hla.sort(key=lambda r: (place[r["machine"]], r["gpu"] == "off", r["input"] != "mzPeak", r["mass_calibration"], int(r["runs"]), by_program(r), int(r["repeat"])))
    table("wall_times_hla2", "Tables 1, S1, and S4 (ProSE and VerSE), Figure 2, TOC graphic: searches of the HLA class II runs of PXD038782 (search hla2). One row per search.\nruns: the first n runs of the set hla2 in parameters/runs.tsv. build: commit or tag of the source code. Empty: not recorded.",
          ["machine", "input", "runs", "ms2_spectra", "mass_calibration", "program", "build", "repeat", "wall_s", "cpu_time_s", "peak_memory_GiB"],
          [[r["machine"], r["input"], r["runs"], r["ms2_spectra"], on_off(r), program(r), r["build"], r["repeat"], wall(r), cpu_time(r), memory(r)] for r in hla])
    ocean.sort(key=lambda r: (place[r["machine"]], r["database"] != "ocean-16.fasta", int(r["runs"]), r["set"], r["mass_calibration"], by_program(r), int(r["repeat"])))
    table("wall_times_ocean", "Tables 2, S5, and S9: searches of the ocean metaproteomes PXD082533 (search tryptic), mzPeak input.\ndatabase: share of the proteins of the study. Database 1/16: the first n runs of the set ocean6 in parameters/runs.tsv; 1/4: the set ocean87 (set empty) or one of its subsets.",
          ["machine", "database", "runs", "set", "ms2_spectra", "mass_calibration", "program", "build", "repeat", "wall_s", "cpu_time_s", "peak_memory_GiB"],
          [[r["machine"], SHARE.get(r["database"], r["database"]), r["runs"], r["set"], r["ms2_spectra"], on_off(r), program(r), r["build"], r["repeat"], wall(r), cpu_time(r), memory(r)] for r in ocean])
    searches = ["tryptic", "phospho", "semi", "hla1", "hla1-phospho", "hla2", "open"]; first = lambda s: searches.index(s) if s in searches else len(searches)
    one.sort(key=lambda r: (place[r["machine"]], first(r["search"]), r["search"], by_program(r), int(r["repeat"])))
    table("wall_times_one_run", "Table S3: one run (astrocytes, PXD064202, set astrocyte in parameters/runs.tsv) with other searches, mzML input, without mass calibration. VerSE: default setting of the GPU.\nsearch: name in parameters/searches.json.",
          ["machine", "search", "ms2_spectra", "program", "build", "repeat", "wall_s", "cpu_time_s", "peak_memory_GiB"],
          [[r["machine"], r["search"], r["ms2_spectra"], program(r), r["build"], r["repeat"], wall(r), cpu_time(r), memory(r)] for r in one])
    own.sort(key=lambda r: (place[r["machine"]], r["dataset"], r["search"], int(r["runs"]), r["mass_calibration"], by_program(r), int(r["repeat"])))
    table("wall_times_own", "Searches of other data sets.", ["machine", "dataset", "search", "database", "runs", "ms2_spectra", "mass_calibration", "program", "build", "repeat", "wall_s", "cpu_time_s", "peak_memory_GiB"],
          [[r["machine"], r["dataset"], r["search"], r["database"], r["runs"], r["ms2_spectra"], on_off(r), program(r), r["build"], r["repeat"], wall(r), cpu_time(r), memory(r)] for r in own])

    # ---- other programs, other numbers of threads
    engines, percolator = [], {(r["folder"].path, r["node"], r["date"], r["runs"]): r for r in rows if r["program"] == "Percolator"}
    for r in rows:
        other_threads = r["program"] in MAIN and (r["search"], r["input"]) == ("hla2", "mzML") and r["threads"] != machines[r["machine"]]["threads"]
        if r["program"] in ("Sage", "MSFragger") or other_threads:
            p = percolator.get((r["folder"].path, r["node"], r["date"], r["runs"])) if r["program"] == "MSFragger" else None
            step = re.search(r"search: +(\d+) ms", r["folder"].file(r["record"], "log.txt") or "") if r["program"] == "Sage" else None
            engines.append([r["machine"], (r["program"] + " " + r["build"]) if r["program"] not in MAIN else program(r), r["dataset"], r["runs"], r["threads"], on_off(r), r["setting"].replace("bucket_size ", ""),
                            f"{float(r['wall_s']) + (float(p['wall_s']) if p else 0):.2f}", p["wall_s"] if p else "", f"{int(step[1]) / 1000:.3f}" if step else "", cpu_time(r), memory(r)])
    engines.sort(key=lambda r: (r[2] != "hla2", r[4], r[1].split()[0] != "ProSE", r[1].split()[0] != "Sage", r[5], int(r[6] or 0)))
    table("search_engines", "Tables S4 (other programs) and S8, Methods S1: searches of the HLA class II runs (mzML). ProSE and VerSE with the usual number of threads: wall_times_hla2.tsv.\nMSFragger: wall_s includes Percolator (percolator_s). search_step_s: search step in the log of Sage, for the choice of bucket_size with 3 runs (set sage_test).",
          ["machine", "program", "dataset", "runs", "threads", "mass_calibration", "bucket_size", "wall_s", "percolator_s", "search_step_s", "cpu_time_s", "peak_memory_GiB"], engines)

    groups = defaultdict(list)
    for r in rows:
        if r["program"] in ("ProSE", "Sage") and r["search"] == "hla2" and r["dataset"] == "hla2": groups[machines[r["machine"]]["cpu"], r["input"], int(r["runs"]), r["program"], r["mass_calibration"]].append(r)
    threads, shown = [], set()
    for (cpu, inp, n, name, c), q in sorted(groups.items()):
        if len({r["threads"] for r in q}) > 1:
            shown |= {id(r) for r in q}
            for r in sorted(q, key=lambda r: (int(r["threads"]), int(r["repeat"]))): threads.append([cpu, inp, n, name, r["threads"], c, r["repeat"], wall(r), cpu_time(r), memory(r)])
    table("threads", "Table S8: programs that run on the CPU only, with different numbers of threads on machines with the same processors; HLA class II runs (search hla2).",
          ["cpu", "input", "runs", "program", "threads", "mass_calibration", "repeat", "wall_s", "cpu_time_s", "peak_memory_GiB"], threads)

    kinds = ["idXML", "idparquet", "parquet", "QPX"]
    formats.sort(key=lambda r: (place[r["machine"]], r["build"] != "5ea5a55773", kinds.index(r["output"]) if r["output"] in kinds else 9, int(r["repeat"])))
    table("output_formats", "Table S7: the same search with other output formats; HLA class II runs (mzPeak) with mass calibration.\noutput_MB: size of all output files (1 MB = 2^20 bytes), output_files: number of files.",
          ["machine", "runs", "build", "output", "repeat", "wall_s", "cpu_time_s", "peak_memory_GiB", "output_MB", "output_files"],
          [[r["machine"], r["runs"], r["build"], r["output"], r["repeat"], wall(r), cpu_time(r), memory(r), r["output_MB"], r["output_files"]] for r in formats])
    others = [r for r in rows if r["use"] == "extra" and not r["output"] and r["program"] in MAIN and id(r) not in shown]
    table("additional_searches", "Searches that are in no table of the note or of its Supporting Information; note: why.", ["machine", "program", "build", "dataset", "search", "database", "input", "runs", "ms2_spectra", "mass_calibration", "gpu", "threads", "repeat", "wall_s", "cpu_time_s", "peak_memory_GiB", "note"],
          [[r["machine"], r["program"], r["build"], r["dataset"], r["search"], r["database"], r["input"], r["runs"], r["ms2_spectra"], on_off(r), r["gpu"], r["threads"], r["repeat"], wall(r), cpu_time(r), memory(r), r["note"]] for r in others])

    # ---- result files of VerSE against those of ProSE
    prose = {}
    for r in rows:
        if r["program"] == "ProSE" and r["use"] != "extra": prose.setdefault((r["machine"], r["dataset"], r["search"], r["database"], r["input"], r["mass_calibration"], r["runs"], r["set"]), r["folder"].checksums(r["record"]))
    def reference(r, runs=None, part=None):
        for m in (r["machine"], machines[r["machine"]]["prose_from"]):
            found = prose.get((m, r["dataset"], r["search"], r["database"], r["input"], r["mass_calibration"], runs or r["runs"], r["set"] if part is None else part))
            if found: return found
    def same(a, b): return len(b), sum(a.get(f) == c for f, c in b.items())       # files of ProSE, identical ones of VerSE
    def twice(m, unit=""):
        n = sorted(set(m)); return ", ".join(map(str, n)) + unit + ("" if len(m) == len(n) else " (twice)" if len(n) == 1 else " (twice each)")
    found, sets = defaultdict(list), []
    whole = {r["machine"]: r for r in ocean if r["program"] == "VerSE" and r["dataset"] == "ocean87" and not r["set"]}
    for r in hla + ocean + one + own:
        if r["program"] != "VerSE": continue
        key = place[r["machine"]], r["gpu"] == "off", r["input"] != "mzPeak", r["mass_calibration"] == "true", ["hla2", "ocean6", "ocean87", "astrocyte"].index(r["dataset"]) if r in hla + ocean + one else 9, r["machine"], r["input"], r["mass_calibration"], r["dataset"]
        if r["dataset"] == "ocean87" and not r["set"]: continue
        b = reference(r); a = r["folder"].checksums(r["record"])
        if not a or not b: continue
        found[key].append((int(r["runs"]), *same(a, b), r))
        if r["dataset"] == "ocean87" and r["machine"] in whole:
            w = whole[r["machine"]]; found[key].append((int(r["runs"]), *same(w["folder"].checksums(w["record"]), b), r))
    searched = {(r["machine"], r["set"]) for r in ocean if r["program"] == "VerSE"}
    for r in ocean:                           # sets that VerSE searched only among all 87 runs
        if r["program"] != "ProSE" or not r["set"] or r["machine"] not in whole or (r["machine"], r["set"]) in searched: continue
        w = whole[r["machine"]]; found[place[r["machine"]], False, r["input"] != "mzPeak", r["mass_calibration"] == "true", 2.5, r["machine"], r["input"], r["mass_calibration"], "ocean87, only among all"].append((int(r["runs"]), *same(w["folder"].checksums(w["record"]), r["folder"].checksums(r["record"])), r))
    comparison = []
    for key, q in sorted(found.items(), key=lambda x: x[0][:5]):
        n = [x[0] for x in q]; d = key[-1]
        label = (f"{len({x[3]['set'] for x in q})} sets of {n[0]} ocean runs, searched alone" + (" and among all 87 runs" if len(n) > len({x[3]["set"] for x in q}) else "") if d == "ocean87" else f"{len(q)} other sets of {n[0]} ocean runs, searched among all 87 runs" if d.startswith("ocean87,") else twice(n, " ocean runs") if d == "ocean6"
                 else f"astrocyte run, {len({x[3]['search'] for x in q})} searches of Table S3".replace(" 1 searches", " 1 search") + (" (twice each)" if len(n) == 2 * len({x[3]["search"] for x in q}) else "") if d == "astrocyte" else twice(n) + ("" if d == "hla2" else f" ({d})")) + (", GPU off" if key[1] else "")
        comparison.append([key[-4], key[-3], key[-2], label, sum(x[1] for x in q), sum(x[2] for x in q)])
    table("result_comparison", "Table S2: result files (idXML) of VerSE compared with those of ProSE on the same processors, by the checksums of compare_results.py.", ["machine", "input", "mass_calibration", "sets_of_runs", "files_compared", "files_identical"], comparison)
    for r in ocean:                           # sets of the ocean runs that ProSE searched, against the search of all runs with VerSE
        if r["program"] == "ProSE" and r["set"] and r["machine"] in whole:
            w = whole[r["machine"]]; sets.append([r["machine"], r["set"], r["runs"], r["ms2_spectra"], wall(r), *same(w["folder"].checksums(w["record"]), r["folder"].checksums(r["record"]))])
    table("ocean_sets", "Table S9: sets of the ocean runs that ProSE searched, compared with the search of all 87 runs with VerSE; database 1/4.", ["machine", "set", "runs", "ms2_spectra", "prose_wall_s", "files_compared", "files_identical"], sets)

    # ---- numbers of spectra, proteins, peptides, fragments; sizes of the files
    counts = []
    def count(name, value, note):
        if value not in (None, ""): counts.append([name, value, note])
    def largest(q, column): return max((int(r[column]) for r in q if r[column]), default=None)
    whole_hla = [r for r in hla if r["runs"] == "353"]; files = [r for f in raw for p in [os.path.join(f, "input-files.tsv")] if os.path.exists(p) for r in read_tsv(p)]
    size = lambda d: sum(int(r["bytes"]) for r in files if (r["dataset"], r["input"]) == (d, "mzPeak")) or None
    count("hla2_ms2_spectra", largest([r for r in whole_hla if r["input"] == "mzPeak"], "ms2_spectra"), "353 runs"); count("hla2_ms2_spectra_searched", largest(whole_hla, "ms2_searched"), "353 runs; precursor charge 2 to 5 or not recorded")
    count("hla2_mzpeak_bytes", size("hla2"), "size of the 353 mzPeak files (raw/input-files.tsv)"); count("hla2_proteins", largest(whole_hla, "proteins"), "without decoys")
    count("hla2_peptides", largest(whole_hla, "peptides"), "with decoys and oxidized forms; 353 runs"); count("hla2_index_entries", largest(whole_hla, "fragments"), "fragments in the index; 353 runs")
    count("bytes_per_index_entry", BYTES_PER_INDEX_ENTRY, "constant of the source code")
    count("astrocyte_ms2_spectra", largest(one, "ms2_spectra"), "1 run")
    for db, share in SHARE.items():
        q = [r for r in ocean if r["database"] == db]; count(f"ocean_proteins_{share}", largest(q, "proteins"), "without decoys"); count(f"ocean_peptides_{share}", largest(q, "peptides"), "with decoys and modified forms; searches of two or more runs")
    count("ocean87_mzpeak_bytes", size("ocean87"), "size of the 87 mzPeak files, MS1 and MS2 spectra (raw/input-files.tsv)"); count("ocean87_ms2_spectra", largest([r for r in ocean if r["runs"] == "87"], "ms2_spectra"), "87 runs")
    # spectra that Sage skips: number of spectra of the three test runs from a log of VerSE, spectra searched by Sage from its log
    test = [r for r in rows if r["dataset"] == "sage_test" and r["program"] == "Sage"]; log = next((t for r in whole_hla if r["input"] == "mzML" and (t := r["folder"].file(r["record"], "log.txt"))), None)
    if test and log:
        listed = read_tsv(os.path.join(HERE, "..", "parameters", "runs.tsv")); names = [r["run"] for r in listed if r["set"] == "sage_test"]; per_file = rawdata.spectra_per_file(log)
        best = max(test, key=lambda r: int(r["setting"].split()[-1])); ms, rate = map(int, re.search(r"search: +(\d+) ms \((\d+) spectra/s\)", best["folder"].file(best["record"], "log.txt")).groups())
        count("sage_test_spectra", sum(per_file[int(r["position"]) - 1] for r in listed if r["set"] == "hla2" and r["run"] in names), "3 runs of the set sage_test, mzML")
        count("sage_test_spectra_searched", round(ms * rate / 1000), "of these, searched by Sage: length of its search step multiplied by its spectra per second, both from its log (accuracy about 0.01%)")
    table("counts", "Sizes of the data sets and of the searches, from the log files of the searches unless noted.", ["quantity", "value", "note"], counts)

    # ---- profiles
    profile, load, steps = [], [], []
    for f in folders:
        path = next((p for p in (os.path.join(f.path, n) for n in ("time-log.tsv.gz", "time-log.tsv")) if os.path.exists(p)), None)
        if not path or load: continue
        t = reduce_time_log.reduce(path); r = max((r for r in f.rows if "time-log" in r["build"]), key=lambda r: int(r["runs"]), default=f.rows[0]); m = r["machine"]; events = t["steps"]; what = f"time log of VerSE, search of {r['runs']} runs"
        profile += [["log_search_start_s", m, f"{t['search'][0]:.5f}", what], ["log_search_end_s", m, f"{t['search'][1]:.5f}", what], ["log_end_s", m, f"{t['end']:.5f}", what]]
        load = [[f"{i * reduce_time_log.STEP:.1f}", f"{c:.3f}", f"{g:.2f}"] for i, (c, g) in enumerate(zip(t["cpu"], t["gpu"]))]
        order = ["read_in", "read_out", "prep_in", "prep_out", "cal_in", "cal_out", None, "gpu_out", "search_out", "perc_wait", "perc_in", "write_in", "write_out"]
        steps = [[k + 1] + ["" if (x := t["first_batch"].get(k) if e is None else events[k].get(e)) is None else f"{x:.3f}" for e in order] for k in sorted(events)]
    table("load", "Figure 3a and 3b: load of the machine in steps of 0.1 s during one search (profiles.tsv: log_...).\ntime_s: start of the step. busy_cpu_cores: CPU time of VerSE per second. gpu_percent: share of the step in which the GPU computes for VerSE.", ["time_s", "busy_cpu_cores", "gpu_percent"], load)
    table("steps", "Figure 3c: steps of the runs in the same search, in s from the start of the program. run: position in the set hla2 of parameters/runs.tsv.\nbatches: from the first batch sent to the GPU to the last one received; score: native score of the last batches and rescoring, from batches_end to score_end.",
          ["run", "read_start", "read_end", "prepare_start", "prepare_end", "calibrate_start", "calibrate_end", "batches_start", "batches_end", "score_end", "percolator_wait", "percolator_start", "write_start", "write_end"], steps)
    machine_of = lambda text, default: (re.search(r"on the (.+?) machine", text.split("\n")[0]) or [0, default])[1]
    for base in raw:
        for path in sorted(glob.glob(os.path.join(base, "**", "gpu-trace-calibration-on.txt"), recursive=True)):
            text = open(path, encoding="utf-8").read(); q = re.search(r"search phase ([\d.]+) to ([\d.]+) s .*?, ([\d.]+) s in the search phase", text); m = machine_of(text, "")
            own_code = text.split("== search")[1].split("== end")[0]; share = sum(float(x) for x in re.findall(r"([\d.]+)  OpenMS::(?:Deisotoper::|markEnvelopeStarts)", own_code))
            profile += [["trace_search_start_s", m, q[1], "NVIDIA Nsight Systems, search of 353 runs with mass calibration"], ["trace_search_end_s", m, q[2], "the same"], ["trace_gpu_busy_in_search_s", m, q[3], "the same; time with at least one kernel on the GPU"],
                        ["trace_deisotoping_percent", m, f"{share:.2f}", "the same; share of the CPU samples of the search phase in OpenMS::Deisotoper and OpenMS::markEnvelopeStarts"]]
        for path in sorted(glob.glob(os.path.join(base, "**", "cpu-samples.txt"), recursive=True)):
            if m := re.search(r"([\d.]+)  OpenMS::FragmentIndex::queryPeaks::", open(path, encoding="utf-8").read()):
                profile.append(["cpu_samples_counting_percent", "", m[1], "share of the CPU samples in the loop of OpenMS::FragmentIndex::queryPeaks that counts shared fragments; 6 runs, 32 threads, build of VerSE with the counting function of ProSE"])
    table("profiles", "Figure 3 and section What Limits the Speed: values from the profiles. Times in s from the start of the program.\nThe search phase lasts from the first to the last batch on the GPU.", ["quantity", "machine", "value", "note"], profile)
    return problems


if __name__ == "__main__":
    if len(sys.argv) != 3: sys.exit("make_tables.py RAW TABLES")
    bad = make([sys.argv[1]], sys.argv[2]); print(*bad, sep="\n"); sys.exit(bool(bad))
