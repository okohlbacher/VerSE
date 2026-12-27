#!/usr/bin/env python3
"""The tables of the note and of its Supporting Information, and the numbers of the text, from ../tables. Called by make_all.py and by figures.py."""
import os, sys
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from statistics import mean

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from rawdata import read_tsv

RUNS = [1, 2, 5, 10, 20, 45, 90, 353]            # sizes of the sets of HLA class II runs


# ---- number formats of the note
def num(x, digits=0): return f"{Decimal(repr(round(x, 6))).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP):,}"      # 14.95 -> 15.0
def seconds(x, missing="–"): return missing if x is None else num(x, 1) if x < 99.95 else num(x)
def duration(x): return f"{num(x, 1)} s" if x < 99.95 else f"{num(x / 60, 1)} min"
def minutes(x): return f"{num(x / 60)} min"
def spectra(rows): return num(int(rows[0]["ms2_spectra"])) if rows[0]["ms2_spectra"] else "–"
def times(x): return "–" if x is None else num(x) if x >= 9.95 else num(x, 1) if x >= .995 else num(x, 2)
def three_digits(x): return num(int(float(f"{x:.3g}")))
def on_off(x): return {"true": "on", "false": "off"}[x]
def ratio(a, b): return a / b if a and b else None
def wall(rows): return mean(float(r["wall_s"]) for r in rows) if rows else None
def memory(rows): return max((float(r["peak_memory_GiB"]) for r in rows if r["peak_memory_GiB"]), default=None)
def whole(x, missing="–"): return missing if x is None else num(x)


SEARCHES = {"tryptic": "Tryptic; Oxidation (M), Acetyl (protein N-term)", "phospho": "as before, and Phospho (S, T, Y)", "semi": "Semi-tryptic; Oxidation (M), Acetyl (protein N-term)",
            "hla1": "No enzyme, 8–12 residues, charge 1–3; Oxidation (M)", "hla1-phospho": "as before, and Phospho (S, T, Y)", "hla2": "No enzyme, 8–25 residues; Oxidation (M)", "open": "Tryptic, open (−150 to +500 Da); Oxidation (M)"}
RESCORING = {"ProSE": "Percolator", "VerSE": "Percolator", "Sage": "linear discriminant analysis", "MSFragger": "Percolator 3.7.1"}

# Notes below the tables of the note; they describe the published measurements
NOTES = {
    "Table 1": "cal., mass calibration; n.m., not measured. ProSE runs on the CPU only. VerSE: mean of two measurements; ProSE: one measurement. On Linux, only VerSE was bound to CPU cores, one per thread (Methods S1). Input is mzPeak unless marked. CPU and GPU of the Apple M3 Ultra share 256 GB of memory. The RTX 5070 machine ran Windows 11, the M3 Ultra macOS, all others Linux. For the A100, ProSE ran on another machine with the same processors, and only for 90 runs (Table S1). On the RTX 5070 machine, the whole index does not fit into the main memory (63 GB); there, ProSE ran in its low-memory mode, the fastest setting that fits.",
    "Table 2": "n.m., not measured. 96 threads, mzPeak input. The databases are subsets: every 16th (2.4 million) or every 4th (9.7 million) protein of the database of the study. VerSE: mean of two measurements with 2.4 million proteins, one measurement with 9.7 million proteins; ProSE: one measurement. For the 87 runs, part of the input was read from the local disk during the search.",
    "Table S1": "Speedup: wall time of ProSE divided by the mean of the two wall times of VerSE. MS2 spectra per s: MS2 spectra in the files divided by the same mean. n.m., not measured. For a single run, both programs leave out peptides that no spectrum of the run can match, so the index is smaller. The mzPeak and mzML rows are not a like-for-like comparison of the formats: the mzML files contain only the {searched} spectra that ProSE and VerSE searched; the mzPeak files contain all MS2 spectra. GPU off: VerSE with -Search:gpu off, one measurement, in the column of the first measurement; the speedup then compares both programs without a GPU. –, no second measurement or no speedup. A100: jobs of other users ran on the other 32 cores of the machine; ProSE ran, only for 90 runs, with 32 threads on machines with the same processors that ran nothing else. Machines as in Table 1.",
    "Table S2": "SHA-256 checksums of the idXML files without dates, run identifiers, file paths, the name and version of the program, and the recorded search settings, which include the GPU option. The A100 and the A30, which have the same processors, were compared with the same files of ProSE.",
    "Table S3": "Other settings as in Methods S1. VerSE searched on the GPU, except for the tryptic search, which is so small that it stays on the CPU by default. VerSE: mean of two measurements; ProSE: one measurement.",
    "Table S4": "Run times only. All programs received the same {searched} spectra and the same proteins (settings: Methods S1). They differ in scoring and rescoring, and Sage and MSFragger skip spectra with fewer than 15 peaks (for Sage, {sage_skip}% of the spectra in a test with three runs). Only VerSE used the GPU. Sage ran with the index setting that gave the shortest search step of five values (bucket_size 4,194,304; Methods S1). VerSE: mean of two measurements; others: one measurement.",
    "Table S5": "Settings and runs of the sets: Methods S1. Speedup as in Table S1. n.m., not measured; –, no second measurement. The input was in the file cache, except for the 87 runs.",
    "Table S7": "First 90 HLA class II runs (mzPeak input) with mass calibration, 64 threads. 1st, 2nd: two measurements. idXML (option -out, the default of all other searches): one file per run. idparquet (-out): one folder with four Parquet files per run. parquet (-out_parquet): the same tables per run and once more for all runs together. QPX (-out_qpx): the format of quantms, one Parquet file per run and one for all runs together. Output: size of all files (1 MB = 2^20^ bytes). Build 5ea5a55773 is that of the times of VerSE in all other tables; the QPX output was measured with the later commit 531ed23b2e.",
    "Table S8": "Same searches as in Tables S1 and S4. 1st, 2nd: measurements on different machines of the same type; –, not measured, or (Sage) no such setting. With 192 threads, two threads share a core. ProSE and Sage run on the CPU only.",
    "Table S9": "Database with every 4th protein of the study, no mass calibration, 96 threads. The sets consist of every tenth file of the 87 (parameters/runs.tsv). VerSE searched all 87 runs, which include these sets, in one call ({oc_all_gpu}, Table S5); its result files were compared with those of ProSE. Sets 1 and 2 are also in Tables 2 and S5, and all five in Table S2."}


class Report:
    """tables: folder made by make_tables.py"""
    def __init__(self, tables):
        read = lambda name: read_tsv(p) if os.path.exists(p := os.path.join(tables, name + ".tsv")) else []
        def group(name, *columns):
            g = defaultdict(list)
            for r in read(name): g[tuple(r[c] for c in columns)].append(r)
            return dict(g)
        self.machines = {r["machine"]: r for r in read("machines")}
        self.hla = group("wall_times_hla2", "machine", "input", "runs", "mass_calibration", "program"); self.ocean = group("wall_times_ocean", "machine", "database", "runs", "set", "mass_calibration", "program")
        self.one = group("wall_times_one_run", "machine", "search", "program"); self.own = group("wall_times_own", "machine", "dataset", "search", "database", "runs", "mass_calibration", "program")
        self.engines, self.threads, self.formats, self.sets, self.identical, self.load, self.steps = map(read, ("search_engines", "threads", "output_formats", "ocean_sets", "result_comparison", "load", "steps"))
        self.count = {r["quantity"]: float(r["value"]) for r in read("counts")}; self.profile = {r["quantity"]: float(r["value"]) for r in read("profiles")}
        self.log_machine = next((r["machine"] for r in read("profiles") if r["quantity"] == "log_end_s"), None)
        self.measured = [m for m in self.machines if any(k[0] == m and k[4].startswith("VerSE") for k in self.hla)]

    def t(self, machine, inp, runs, cal, program): return wall(self.hla.get((machine, inp, str(runs), cal, program)))
    def speedup(self, machine, inp, runs, cal): return ratio(self.t(machine, inp, runs, cal, "ProSE"), self.t(machine, inp, runs, cal, "VerSE"))

    def tables(self):
        """{name: (title, column titles, alignment, rows)}; tables without data are left out"""
        out = {}
        def table(name, title, head, align, rows):
            if rows: assert all(len(r) == len(head) == len(align) for r in rows), name; out[name] = (title, head, align, rows)

        rows = []
        for m in self.measured:
            d = self.machines[m]; shared = "Apple" in d["gpu"]; first = [d["gpu"] + (f", {d['gpu_memory_GB']} GB" if d["gpu_memory_GB"] and not shared else ""), f"{d['cpu']}, {d['threads']}"]
            sizes = [("mzPeak", n) for n in (90, 353) if any((m, "mzPeak", str(n), c, "VerSE") in self.hla for c in ("true", "false"))]
            sizes = sizes or [("mzPeak", max(int(k[2]) for k in self.hla if k[0] == m and k[1] == "mzPeak"))] if any(k[:2] == (m, "mzPeak") for k in self.hla) else []
            for inp, n in sizes + [("mzML", 353)] * any(k[:3] == (m, "mzML", "353") for k in self.hla):
                rows.append(first + [str(n) + (" (mzML)" if inp == "mzML" else "")]); first = ["", ""]
                for c in ("true", "false"): rows[-1] += [seconds(self.t(m, inp, n, c, "ProSE"), "n.m."), seconds(self.t(m, inp, n, c, "VerSE"), "n.m."), times(self.speedup(m, inp, n, c))]
        table("Table 1", "Wall times (s) of ProSE and VerSE for the HLA class II runs", ["GPU", "CPU, threads of both programs", "Runs", "ProSE, cal.", "VerSE, cal.", "Speedup", "ProSE, no cal.", "VerSE, no cal.", "Speedup"], "lllrrrrrr", rows)

        for k, m in enumerate(dict.fromkeys(key[0] for key in self.ocean)):
            rows, detail = [], []; get = lambda key, p: self.ocean.get(key + (p,), [])
            for key in dict.fromkeys(key[:5] for key in self.ocean if key[0] == m and key[5] == "VerSE"):      # sets that VerSE searched
                _, db, n, part, c = key; cpu, gpu = get(key, "ProSE"), get(key, "VerSE"); x = times(ratio(wall(cpu), wall(gpu))); ms2 = int(gpu[0]["ms2_spectra"] or 0); label = n + (f" (set {part})" if part else "")
                proteins = num(self.count["ocean_proteins_" + db] / 1e6, 1) if "ocean_proteins_" + db in self.count else db
                rows.append([proteins, label, num(ms2 / 1e6, 1), on_off(c), seconds(wall(cpu), "n.m."), seconds(wall(gpu)), x])
                detail.append([proteins, label, on_off(c), num(ms2), seconds(wall(cpu), "n.m."), seconds(wall(gpu[:1])), seconds(wall(gpu[1:2])), x, whole(memory(cpu), "n.m."), whole(memory(gpu))])
            more = f", {m}" * (k > 0)
            table("Table 2" + more, f"Wall times (s) of ProSE and VerSE for tryptic searches of the ocean metaproteomes (Orbitrap Astral) on the {m} machine", ["Proteins (million)", "Runs", "MS2 spectra (million)", "Mass calibration", "ProSE", "VerSE", "Speedup"], "llrlrrr", rows)
            table("Table S5" + more, f"Wall times (s) and peak resident set size (RSS) for the ocean metaproteomes (PXD082533) on the {m} machine", ["Proteins (million)", "Runs", "Mass calib.", "MS2 spectra in the files", "ProSE", "VerSE, 1st", "VerSE, 2nd", "Speedup", "RSS, ProSE (GiB)", "RSS, VerSE (GiB)"], "llrrrrrrrr", detail)

        rows = []; name = lambda m, inp, off="": m + (", mzML" if inp == "mzML" else "") + off; rate = lambda q: three_digits(int(q[0]["ms2_spectra"]) / wall(q)) if q[0]["ms2_spectra"] else "–"
        for m, inp in [(m, "mzPeak") for m in self.measured] + [(m, "mzML") for m in self.measured]:
            for c in ("false", "true"):
                for n in sorted({int(k[2]) for k in self.hla if k[:2] == (m, inp) and k[3] == c}):
                    if q := self.hla.get((m, inp, str(n), c, "VerSE")): rows.append([name(m, inp), on_off(c), str(n), spectra(q), seconds(self.t(m, inp, n, c, "ProSE"), "n.m."), seconds(wall(q[:1])), seconds(wall(q[1:2])), times(self.speedup(m, inp, n, c)), rate(q)])
        for (m, inp, n, c, program), q in self.hla.items():      # VerSE without its GPU against ProSE
            if program == "VerSE, GPU off": cpu = self.t(m, inp, n, c, "ProSE"); rows.append([name(m, inp, ", GPU off"), on_off(c), n, spectra(q), seconds(cpu, "n.m."), seconds(wall(q[:1])), seconds(wall(q[1:2])), times(ratio(cpu, wall(q))), rate(q)])
        table("Table S1", "Wall times (s) for the HLA class II runs of PXD038782", ["Machine", "Mass calibration", "Runs", "MS2 spectra in the files", "ProSE", "VerSE, 1st", "VerSE, 2nd", "Speedup", "MS2 spectra per s"], "lrrrrrrrr", rows)

        table("Table S2", "Result files of VerSE compared with those of ProSE on the same processors", ["Machine", "Input", "Mass calibration", "Sets of runs", "Files compared", "Files identical"], "llllrr",
              [[r["machine"], r["input"], on_off(r["mass_calibration"]), r["sets_of_runs"], num(int(r["files_compared"])), num(int(r["files_identical"]))] for r in self.identical])

        for k, m in enumerate(dict.fromkeys(key[0] for key in self.one)):
            q = {s: (wall(self.one.get((m, s, "ProSE"))), wall(self.one.get((m, s, "VerSE")))) for s in dict.fromkeys(key[1] for key in self.one if key[0] == m)}; ms2 = next(int(r[0]["ms2_spectra"] or 0) for key, r in self.one.items() if key[0] == m)
            table("Table S3" + f", {m}" * (k > 0), f"One timsTOF run (human astrocytes, PXD064202; {num(ms2)} MS2 spectra) with other search spaces on the {m} machine ({self.machines[m]['threads']} threads, mzML input), without mass calibration",
                  ["Search space", "ProSE (s)", "VerSE (s)", "Speedup"], "lrrr", [[SEARCHES.get(s, s), seconds(a, "n.m."), seconds(b, "n.m."), times(ratio(a, b))] for s, (a, b) in q.items()])

        others = [r for r in self.engines if r["runs"] == "353" and r["dataset"] == "hla2" and r["program"].split()[0] not in ("ProSE", "VerSE")]
        for k, m in enumerate(dict.fromkeys(r["machine"] for r in others)):
            threads = self.machines[m]["threads"]; q = [(p, self.hla.get((m, "mzML", "353", "false", p), [])) for p in ("VerSE", "ProSE")] + [(r["program"], [r]) for r in others if (r["machine"], r["threads"]) == (m, threads)]
            table("Table S4" + f", {m}" * (k > 0), f"Search of all 353 runs without mass calibration by different search engines on the {m} machine ({threads} threads, mzML input)", ["Program", "Rescoring", "Wall time (s)", "Peak RSS (GiB)"], "llrr",
                  [[p, RESCORING.get(p.split()[0], ""), seconds(wall(r)), whole(memory(r))] for p, r in q if r])

        rows = []; g = defaultdict(list)
        for r in self.formats: g[r["machine"], r["runs"], r["build"], r["output"]].append(r)
        for (m, n, build, output), q in g.items(): rows.append([build, output, seconds(wall(q[:1])), seconds(wall(q[1:2])), whole(memory(q)), num(mb := float(q[0]["output_MB"]), 1 if mb < 9.95 else 0), num(int(q[0]["output_files"]))])
        table("Table S7", f"Output formats of VerSE on the {' and '.join(dict.fromkeys(k[0] for k in g))} machine", ["Build of VerSE", "Output format", "1st (s)", "2nd (s)", "Peak RSS (GiB)", "Output (MB)", "Files"], "llrrrrr", rows)

        rows = []; g = defaultdict(lambda: defaultdict(list))
        for r in self.threads: g[r["cpu"], r["input"], r["runs"], r["program"], r["threads"]][r["mass_calibration"]].append(r)
        for key, q in g.items(): rows.append([*key] + [seconds(wall(q[c][i:i + 1])) for c in ("false", "true") for i in (0, 1)])
        rows.sort(key=lambda r: (r[0], r[3], int(r[4])))
        table("Table S8", "Wall times (s) of programs without GPU support for the HLA class II runs with different numbers of threads", ["Processors", "Input", "Runs", "Program", "Threads", "No cal., 1st", "No cal., 2nd", "Cal., 1st", "Cal., 2nd"], "lllllrrrr", rows)

        for k, m in enumerate(dict.fromkeys(r["machine"] for r in self.sets)):
            q = [r for r in self.sets if r["machine"] == m]; total = lambda c: sum(float(r[c]) for r in q)
            rows = [[r["set"], r["runs"], num(int(r["ms2_spectra"])), seconds(float(r["prose_wall_s"])), r["files_compared"], r["files_identical"]] for r in q]
            if len(q) > 1: rows.append(["all", num(total("runs")), num(total("ms2_spectra")), seconds(total("prose_wall_s")), num(total("files_compared")), num(total("files_identical"))])
            table("Table S9" + f", {m}" * (k > 0), f"Sets of the ocean metaproteomes that ProSE searched on the {m} machine", ["Set", "Runs", "MS2 spectra in the files", "ProSE (s)", "Files compared with VerSE", "Files identical"], "lrrrrr", rows)

        rows = []
        for key in dict.fromkeys(k[:6] for k in self.own):
            cpu, gpu = (wall(self.own.get(key + (p,))) for p in ("ProSE", "VerSE")); m, data, search, db, n, c = key; rows.append([m, data, search, db, n, on_off(c), seconds(cpu, "n.m."), seconds(gpu, "n.m."), times(ratio(cpu, gpu))])
        table("Other searches", "Wall times (s) of ProSE and VerSE for other data", ["Machine", "Data", "Search", "Database", "Runs", "Mass calibration", "ProSE", "VerSE", "Speedup"], "llllrlrrr", rows)
        return dict(sorted(out.items(), key=lambda t: (not t[0].startswith("Table"), t[0].startswith("Table S"), t[0])))

    def notes(self):
        """Notes of the published tables"""
        return {k: v.replace("{searched}", num(self.count["hla2_ms2_spectra_searched"])).replace("{sage_skip}", self.numbers()["sage_skip"][0]).replace("{oc_all_gpu}", self.numbers()["oc_all_gpu"][0]) for k, v in NOTES.items()}

    def numbers(self):
        """Numbers of the text: {name: (value, meaning)}. Numbers whose measurements are missing are left out."""
        c, p, t, x = self.count, self.profile, self.t, self.speedup; out = {}
        def add(name, meaning, value):
            try: v = value()
            except (KeyError, IndexError, StopIteration, TypeError, ZeroDivisionError, ValueError): return
            if v not in (None, "–"): out[name] = (v, meaning)
        def spread(groups): return num(max(100 * (max(v) - min(v)) / min(v) for v in ([float(r["wall_s"]) for r in q] for q in groups) if len(v) > 1))
        def engine(program, threads, cal="false"): return duration(float(next(r["wall_s"] for r in self.engines if r["program"].startswith(program) and (r["machine"], r["threads"], r["mass_calibration"], r["runs"], r["dataset"]) == ("H200", threads, cal, "353", "hla2"))))
        def ocean(share, runs, part, cal, program): return wall(self.ocean["H200", share, runs, part, cal, program])
        def ocean_x(*key): return times(ratio(ocean(*key, "ProSE"), ocean(*key, "VerSE")))
        def one(search, program): return wall(self.one["H100", search, program])
        def one_x(search): return times(ratio(one(search, "ProSE"), one(search, "VerSE")))
        def in_search(column): a, b = p["log_search_start_s"], p["log_search_end_s"]; return num(mean(float(r[column]) for r in self.load if int(10 * a) <= round(10 * float(r["time_s"])) < int(10 * b) + 1))
        single = lambda: [v for m in self.measured for cal in ("true", "false") if (v := x(m, "mzPeak", 1, cal))]
        cpu_s = lambda: mean(float(r["cpu_time_s"]) for r in self.hla["H200", "mzPeak", "353", "true", "VerSE"])
        off = lambda: t("H200", "mzPeak", 90, "true", "VerSE, GPU off")

        add("h200_cores", "threads on the H200 machine", lambda: self.machines["H200"]["threads"]); add("h100_cores", "threads on the H100 machine", lambda: self.machines["H100"]["threads"]); add("a100_cores", "threads on the A100 machine", lambda: self.machines["A100"]["threads"])
        # data sets and search spaces
        add("ms2_all_M", "million MS2 spectra in the 353 HLA class II runs", lambda: num(c["hla2_ms2_spectra"] / 1e6, 1)); add("ms2_M", "million of them searched", lambda: num(c["hla2_ms2_spectra_searched"] / 1e6, 1))
        add("one_ms2", "MS2 spectra in the first run", lambda: num(int(self.hla["H200", "mzPeak", "1", "true", "VerSE"][0]["ms2_spectra"]))); add("hla_ms2_per_run", "MS2 spectra per HLA class II run", lambda: num(round(c["hla2_ms2_spectra"] / 353, -3)))
        add("proteins", "human proteins", lambda: num(c["hla2_proteins"])); add("pep_M", "million peptides, HLA class II searches", lambda: num(c["hla2_peptides"] / 1e6)); add("frag_G", "billion entries of their fragment index", lambda: num(c["hla2_index_entries"] / 1e9, 1))
        add("index_GB", "size of this index in GB", lambda: num(c["hla2_index_entries"] * c["bytes_per_index_entry"] / 1e9)); add("mzpeak_GB", "size of the 353 mzPeak files in GB", lambda: num(c["hla2_mzpeak_bytes"] / 1e9)); add("read_s", "seconds to read them at 2 GB/s", lambda: num(c["hla2_mzpeak_bytes"] / 2e9))
        add("astro_ms2", "MS2 spectra of the astrocyte run", lambda: num(c["astrocyte_ms2_spectra"])); add("oc_ms2_M", "million MS2 spectra in the 87 ocean runs", lambda: num(c["ocean87_ms2_spectra"] / 1e6, 1)); add("oc_ms2_per_run", "MS2 spectra per ocean run", lambda: num(round(c["ocean87_ms2_spectra"] / 87, -3)))
        for key, share in (("oc16", "1/16"), ("oc4", "1/4")):
            add(key + "_prot", f"proteins of the ocean database {share}", lambda: num(c["ocean_proteins_" + share])); add(key + "_prot_M", "the same in million", lambda: num(c["ocean_proteins_" + share] / 1e6, 1)); add(key + "_pep_M", "million peptides of this database", lambda: num(c["ocean_peptides_" + share] / 1e6))
        add("oc_bytes_GB", "size of the 87 ocean files in GB", lambda: num(c["ocean87_mzpeak_bytes"] / 1e9)); add("oc_bytes_GiB", "the same in GiB", lambda: num(c["ocean87_mzpeak_bytes"] / 2 ** 30))
        # HLA class II searches
        for key, cal, text in (("cal", "true", "with"), ("nocal", "false", "without")):
            add(f"h200_{key}_cpu", f"ProSE, 353 runs, H200 machine, {text} mass calibration", lambda: duration(t("H200", "mzPeak", 353, cal, "ProSE"))); add(f"h200_{key}_gpu", "VerSE, the same", lambda: duration(t("H200", "mzPeak", 353, cal, "VerSE"))); add(f"h200_{key}_x", "speedup, the same", lambda: times(x("H200", "mzPeak", 353, cal)))
        add("h200_cal_rate", "MS2 spectra per second, VerSE, 353 runs, H200 machine, with mass calibration", lambda: three_digits(c["hla2_ms2_spectra"] / t("H200", "mzPeak", 353, "true", "VerSE")))
        add("h200_mzml_gpu", "VerSE, 353 runs as mzML, H200 machine, without mass calibration", lambda: duration(t("H200", "mzML", 353, "false", "VerSE")))
        for key, m in (("h200", "H200"), ("h100", "H100"), ("a100", "A100"), ("a30", "A30"), ("rtx5070", "RTX 5070"), ("studio", "M3 Ultra")): add(key + "_90_x", f"speedup, 90 runs, {m}, with mass calibration", lambda: times(x(m, "mzPeak", 90, "true")))
        add("one_min", "smallest speedup for a single run", lambda: times(min(single()))); add("one_max", "largest speedup for a single run", lambda: times(max(single())))
        add("cpu_90_cal", "ProSE, 90 runs, H200 machine, with mass calibration", lambda: duration(t("H200", "mzPeak", 90, "true", "ProSE"))); add("gpu_off_90", "VerSE without its GPU, the same", lambda: duration(off())); add("gpu_off_x", "speedup of VerSE without its GPU, the same", lambda: times(ratio(t("H200", "mzPeak", 90, "true", "ProSE"), off()))); add("h200_90_gpu", "VerSE, the same", lambda: duration(t("H200", "mzPeak", 90, "true", "VerSE")))
        add("spread", "largest difference between two measurements of VerSE, five or more HLA class II runs (%)", lambda: spread(q for k, q in self.hla.items() if k[4] == "VerSE" and int(k[2]) >= 5)); add("oc_spread", "the same for the ocean runs (%)", lambda: spread(q for k, q in self.ocean.items() if k[5] == "VerSE"))
        add("h200_rss", "peak memory in GiB, VerSE, 353 runs as mzML, with mass calibration", lambda: num(memory(self.hla["H200", "mzML", "353", "true", "VerSE"]))); add("cpu_rss", "the same for ProSE", lambda: num(memory(self.hla["H200", "mzML", "353", "true", "ProSE"]))); add("gpu_off_rss", "the same for VerSE without its GPU", lambda: num(memory(self.hla["H200", "mzML", "353", "true", "VerSE, GPU off"])))
        add("h200_rss_mzpeak", "peak memory in GiB, VerSE, 353 runs as mzPeak, with mass calibration", lambda: num(memory(self.hla["H200", "mzPeak", "353", "true", "VerSE"]))); add("cpu_rss_mzpeak", "the same for ProSE", lambda: num(memory(self.hla["H200", "mzPeak", "353", "true", "ProSE"])))
        # other programs and numbers of threads
        add("sage_min", "Sage, 353 runs, 96 threads", lambda: engine("Sage", "96")); add("msf_min", "MSFragger with Percolator, the same", lambda: engine("MSFragger", "96")); add("sage192", "Sage, 192 threads", lambda: engine("Sage", "192"))
        add("cpu192_cal", "ProSE, 192 threads, with mass calibration", lambda: engine("ProSE", "192", "true")); add("cpu192_nocal", "ProSE, 192 threads, without mass calibration", lambda: engine("ProSE", "192"))
        add("sage_skip", "spectra that Sage skips in the test with three runs (%)", lambda: num(100 * (1 - c["sage_test_spectra_searched"] / c["sage_test_spectra"]), 1))
        # ocean metaproteomes
        add("oc16_1_x", "speedup, 1 ocean run, database 1/16", lambda: ocean_x("1/16", "1", "", "false")); add("oc16_6_x", "speedup, 6 runs", lambda: ocean_x("1/16", "6", "", "false")); add("oc16_6_cal_x", "speedup, 6 runs, with mass calibration", lambda: ocean_x("1/16", "6", "", "true"))
        for key, part in (("oc_b0", "1"), ("oc_b1", "2")):
            add(key + "_cpu", f"ProSE, set {part} of 9 ocean runs, database 1/4", lambda: minutes(ocean("1/4", "9", part, "false", "ProSE"))); add(key + "_gpu", "VerSE, the same", lambda: duration(ocean("1/4", "9", part, "false", "VerSE"))); add(key + "_x", "speedup, the same", lambda: ocean_x("1/4", "9", part, "false"))
        add("oc_all_gpu", "VerSE, 87 ocean runs, database 1/4", lambda: duration(ocean("1/4", "87", "", "false", "VerSE"))); add("oc_rss", "its peak memory in GiB", lambda: num(memory(self.ocean["H200", "1/4", "87", "", "false", "VerSE"])))
        for key, name in (("oc_rss_max", "VerSE"), ("oc_rss_prose", "ProSE")): add(key, f"largest peak memory in GiB, {name}, searches with database 1/4", lambda: num(memory([r for k, q in self.ocean.items() if (k[0], k[1], k[5]) == ("H200", "1/4", name) for r in q])))
        add("oc_sets_h", "ProSE, five sets of nine ocean runs together, in h", lambda: num((sum(float(r["prose_wall_s"]) for r in self.sets) or None) / 3600, 1)); add("oc_sets_files", "their result files, compared with the search of all 87 runs with VerSE", lambda: num(sum(int(r["files_compared"]) for r in self.sets) or None))
        # one run
        add("tryptic_cpu", "ProSE, astrocyte run, tryptic search", lambda: duration(one("tryptic", "ProSE"))); add("tryptic_gpu", "VerSE, the same", lambda: duration(one("tryptic", "VerSE")))
        for s in ("tryptic", "phospho", "hla2", "open"): add(s + "_x", f"speedup, astrocyte run, search {s}", lambda: one_x(s))
        # comparison of the results
        add("ident_files", "result files compared (Table S2)", lambda: num(sum(int(r["files_compared"]) for r in self.identical) or None)); add("ident_same", "of these, identical", lambda: num(sum(int(r["files_identical"]) for r in self.identical) or None))
        # profiles
        add("prof_cpu", "CPU samples in the counting of shared fragments (%), build of VerSE with the counting function of ProSE", lambda: num(p["cpu_samples_counting_percent"])); add("h100_busy", "busy CPU cores in the search phase, H100 machine", lambda: in_search("busy_cpu_cores")); add("h100_gpu", "load of the GPU in the search phase, H100 machine (%)", lambda: in_search("gpu_percent"))
        add("h200_gpu", "the same, H200 machine (%)", lambda: num(100 * p["trace_gpu_busy_in_search_s"] / (p["trace_search_end_s"] - p["trace_search_start_s"]))); add("h200_start", "start of the search phase, H200 machine", lambda: num(p["trace_search_start_s"]) + " s"); add("cpu_top_share", "CPU samples of its search phase in the deisotoping (%)", lambda: num(p["trace_deisotoping_percent"]))
        add("h200_cpu_s", "CPU time in s, VerSE, 353 runs, H200 machine, with mass calibration", lambda: num(cpu_s())); add("h200_floor", "this time divided by the number of threads", lambda: duration(cpu_s() / int(self.machines["H200"]["threads"])))
        return out

    def markdown(self, published=True):
        """All tables; for the published measurements also their notes and the numbers of the text"""
        lines = []; numbers, notes = (self.numbers(), self.notes()) if published else ({}, {})
        for name, (title, head, align, rows) in self.tables().items():
            lines += [f"## {name}. {title}", "", *("| " + " | ".join(r) + " |" for r in [head, [":--" if a == "l" else "--:" for a in align], *rows]), ""] + ([notes[name], ""] if name in notes else [])
        if numbers: lines += ["## Numbers of the text", "", "| Name | Value | Meaning |", "|:--|--:|:--|", *(f"| {k} | {v} | {m} |" for k, (v, m) in numbers.items()), ""]
        return "\n".join(lines)


if __name__ == "__main__": print(Report(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "tables")).markdown())
