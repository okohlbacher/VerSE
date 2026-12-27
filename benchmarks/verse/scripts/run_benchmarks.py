#!/usr/bin/env python3
"""Runs the benchmarks of the note on one machine (Linux, macOS) and writes raw records in the format of ../raw.

  run_benchmarks.py --list                          all benchmarks: searches, and times and memory of the published records
  run_benchmarks.py --only hla2 --print             the command lines; nothing is run
  run_benchmarks.py --only hla2 one-run --prose PATH/ProSE --verse PATH/VerSE --data DATA --records MYRECORDS --machine NAME --threads 32
  make_all.py --raw MYRECORDS                       tables and figures from the new records

DATA is the folder made by fetch_data.py and make_databases.py. A search that is already in MYRECORDS is not repeated, so an interrupted benchmark can be
continued with the same command. Without --only, all benchmarks run that are possible with the given programs."""
import argparse, itertools, json, os, re, shlex, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import rawdata, run_search
from run_search import PARAMETERS

SPACE = ("program", "dataset", "search", "input", "database", "gpu", "setting", "output", "set", "threads", "mass_calibration", "runs")


def load():
    with open(os.path.join(PARAMETERS, "benchmarks.json")) as f: found = json.load(f)
    return {k: v for k, v in found.items() if k != "about"}


def expand(benchmark, a):
    """All searches of a benchmark as rows of results.tsv, with the numbers of the first run and of the repeats"""
    for s in benchmark["searches"]:
        s = dict(input="mzPeak", database="human-swissprot.fasta", gpu="auto" if s["program"] == "VerSE" else "", setting="", output="", set="", threads=a.threads) | s
        for values in itertools.product(*(s[k] if isinstance(s[k], list) else [s[k]] for k in SPACE)):
            row = {k: str(v).lower() if isinstance(v, bool) else str(v) for k, v in zip(SPACE, values)}
            if a.max_runs and int(row["runs"]) > a.max_runs or a.search and row["search"] not in a.search: continue
            if row["program"] == "ProSE" and a.prose_setting: row["setting"] = a.prose_setting
            for repeat in range(1, (a.repeats or s["repeats"]) + 1): yield dict.fromkeys(rawdata.COLUMNS, "") | row | dict(repeat=str(repeat), machine=a.machine), s.get("first", 1)


def files(row, first, data):
    """Input files of a search"""
    listed = [r for r in rawdata.read_tsv(os.path.join(PARAMETERS, "runs.tsv")) if r["set"] == row["dataset"] and (not row["set"] or r["subset"] == row["set"])]
    folder = "hla2" if row["dataset"] == "sage_test" else row["dataset"]; kind = row["input"]
    return [os.path.join(data, folder, kind.lower(), f"{r['run']}.{'mzML' if kind == 'mzML' else 'mzpeak'}") for r in listed[first - 1:first - 1 + int(row["runs"])]]


def engine_steps(row, runs, a, folder):
    """Sage, MSFragger: (program, version, command line) of each step; writes the parameter files into the folder"""
    fasta = os.path.abspath(os.path.join(a.data, "databases", row["database"])); threads = int(row["threads"]); runs = [os.path.abspath(r) for r in runs]
    if row["program"] == "Sage":
        with open(os.path.join(PARAMETERS, "sage.json")) as f: settings = json.load(f)
        settings["database"]["bucket_size"] = int(row["setting"].split()[-1]); path = os.path.join(folder, "sage.json")
        if not a.print:
            with open(path, "w") as f: json.dump(settings, f, indent=2)
        return [("Sage", "0.14.7", [a.sage, "--disable-telemetry-i-dont-want-to-improve-sage", "-f", fasta, "-o", os.path.join(folder, "results"), path, *runs])]
    path = os.path.join(folder, "fragger.params")
    if not a.print:
        with open(os.path.join(PARAMETERS, "fragger.params")) as f: text = f.read()
        with open(path, "w") as f: f.write(re.sub(r"(?m)^num_threads = .*", f"num_threads = {threads}", text.replace("= DATABASE", "= " + fasta)))
        for name in os.listdir(os.path.dirname(fasta)):       # an index of an earlier search would shorten the time
            if name.startswith(os.path.basename(fasta)) and name.endswith(".pepindex"): os.remove(os.path.join(os.path.dirname(fasta), name))
    # MSFragger writes its .pin files next to the mzML files; Percolator then rescores threads/3 runs at a time with 3 threads each
    rescore = ('"$0" --only-psms --no-terminate --post-processing-tdc --no-analytics --num-threads 3 --protein-decoy-pattern rev_ --results-psms "$1_target_psms.tsv" --decoy-results-psms "$1_decoy_psms.tsv" "$1.pin"')
    return [("MSFragger", "4.5", ["java", "-Xmx" + a.java_memory, "-jar", a.msfragger, path, *runs]),
            ("Percolator", "3.7.1", ["bash", "-c", f"program=$1; shift; printf '%s\\0' \"$@\" | xargs -0 -P {max(1, threads // 3)} -n 1 bash -c {shlex.quote(rescore)} \"$program\"", "bash", a.percolator, *(os.path.splitext(r)[0] for r in runs)])]


def run(name, benchmark, a):
    """Runs or prints the searches of one benchmark; returns the number of failed searches"""
    folder = os.path.join(a.records, name); done = {r["record"] for r in rawdata.read_tsv(p) if r["exit_code"] == "0" and (name != "time-log" or run_search.LOG_PATCH in r["build"])} if os.path.exists(p := os.path.join(folder, "results.tsv")) and not a.print else set(); failed = 0
    programs = dict(ProSE=a.prose, VerSE=a.verse, Sage=a.sage, MSFragger=a.msfragger)
    for row, first in expand(benchmark, a):
        program, runs = programs[row["program"]], files(row, first, a.data); path = row["program"]
        if not program:
            if a.print: program = f"PATH/{path}"; setattr(a, path.lower(), program)
            else: print(f"{name}: {path} not given, search left out: {rawdata.record_name(row)}"); continue
        lacking = [t for t in ([a.nsys] if "profiler" in benchmark else ["java", a.percolator] if row["program"] == "MSFragger" else []) if not shutil.which(t)]
        if lacking and not a.print: print(f"{name}: {', '.join(lacking)} not found, search left out: {rawdata.record_name(row)}"); continue
        if name in ("time-log", "gpu-trace", "cpu-samples", "output-formats", "threads"): row["use"] = "extra"
        row["record"] = rawdata.record_name(row); fasta = os.path.join(a.data, "databases", row["database"]); target = os.path.join(folder, "searches", row["record"])
        ours = row["program"] in ("ProSE", "VerSE"); steps = [] if ours else engine_steps(row, runs, a, target) if a.print else None
        if a.print:
            words = run_search.command(program, runs, os.path.join(target, "results"), fasta, row["threads"], row["search"], row["mass_calibration"] == "true", row["gpu"], row["setting"], row["output"] or "idXML") if ours else []
            if "profiler" in benchmark: words = [a.nsys, *benchmark["profiler"], "-o", os.path.join(target, "recording"), "-f", "true", *words]
            for w in [words] if ours else [c for _, _, c in steps]: print(("VERSE_TIME_LOG=" + shlex.quote(os.path.join(folder, "time-log.tsv")) + " " if name == "time-log" else "") + shlex.join(w))
            continue
        if row["record"] in done: print(f"{name}: {row['record']} is already in {folder}"); continue
        missing = [f for f in [program, fasta, *runs] if not os.path.exists(f)]
        if missing: print(f"{name}: {row['record']} left out, {len(missing)} files missing, for example {missing[0]}"); failed += 1; continue
        os.makedirs(folder, exist_ok=True); run_search.describe_machine(a.records, a.machine, a.threads); print(f"{name}: {row['record']}", end=" ", flush=True)
        if "profiler" in benchmark: result = profile(name, benchmark, a, row, program, runs, fasta, folder, target)
        elif ours:
            log = os.path.join(os.path.abspath(folder), "time-log.tsv") if name == "time-log" else None
            result = run_search.search(program, runs, fasta, folder, row | dict(build=run_search.build_of(program)), a.bind, a.keep, log)
        else: result = engines(a, row, runs, fasta, folder, target)
        failed += result["exit_code"] != 0; print(f"{result['wall_s']} s" + f", exit code {result['exit_code']}, see {target}" * (result["exit_code"] != 0))
        if name == "time-log" and result["exit_code"] == 0 and run_search.LOG_PATCH not in result["build"]: print(f"{name}: VerSE wrote no time log, because it was compiled without patches/time-log.patch (REPRODUCE.md, section 7)"); failed += 1
    return failed


def engines(a, row, runs, fasta, folder, target):
    shutil.rmtree(target, ignore_errors=True); os.makedirs(target); run_search.read_all([fasta, *runs])
    for program, version, words in engine_steps(row, runs, a, target):
        record = row["record"].replace("MSFragger", program); path = os.path.join(folder, "searches", record); code, values = run_search.measure(words, path, int(row["threads"]), environment=dict(RAYON_NUM_THREADS=row["threads"]))
        result = run_search.add_record(folder, row | dict(record=record, program=program, build=version), values, code)
        if code: break
    if not a.keep: shutil.rmtree(os.path.join(target, "results"), ignore_errors=True)
    return result


def profile(name, benchmark, a, row, program, runs, fasta, folder, target):
    """Records a search with NVIDIA Nsight Systems and reduces the recording; such searches are not used for wall times"""
    shutil.rmtree(target, ignore_errors=True); out = os.path.join(target, "results"); os.makedirs(out); run_search.read_all([program, fasta, *runs]); recording = os.path.join(target, "recording")
    words = run_search.command(program, runs, out, fasta, row["threads"], row["search"], row["mass_calibration"] == "true", row["gpu"], row["setting"])
    code, values = run_search.measure([a.nsys, *benchmark["profiler"], "-o", recording, "-f", "true", *words], target, int(row["threads"]), row["program"] == "VerSE" and a.bind != "none"); shutil.rmtree(out)
    if code == 0:
        subprocess.run([a.nsys, "export", "--type", "sqlite", "-q", "true", "-f", "true", "-o", recording + ".sqlite", recording + ".nsys-rep"], check=True); calibration = "on" if row["mass_calibration"] == "true" else "off"
        script, result = ("reduce_gpu_trace.py", f"gpu-trace-calibration-{calibration}.txt") if name == "gpu-trace" else ("reduce_cpu_samples.py", "cpu-samples.txt")
        with open(os.path.join(folder, result), "w") as f: subprocess.run([sys.executable, "-I", os.path.join(HERE, script), recording + ".sqlite", f"{row['runs']} HLA class II runs with {row['program']} on the {a.machine} machine, mass calibration {calibration}"], stdout=f, check=True)
        os.remove(recording + ".sqlite")
    return run_search.add_record(folder, row | dict(build=run_search.build_of(program), note="recorded with the profiler: not for wall times"), values, code)


def overview():
    """Table of the benchmarks with times and memory from the published records"""
    a = argparse.Namespace(threads=0, machine="", repeats=0, max_runs=0, search=None, prose_setting=""); key = lambda r: tuple(r[k] for k in SPACE if k != "threads" and (k, r["program"]) != ("setting", "ProSE")); lines = ["| Benchmark | Content | For | Searches | Published times (all searches together) | Largest memory |", "|---|---|---|--:|---|--:|"]
    for name, b in load().items():
        wanted = {key(r) for r, _ in expand(b, a)}; times, memory = {}, 0
        for f in b["raw"]:
            path = os.path.join(HERE, "..", "raw", f, "results.tsv")
            for r in rawdata.read_tsv(path) if os.path.exists(path) else []:
                r = dict.fromkeys(rawdata.COLUMNS, "") | r
                if key(r) in wanted or r["program"] == "Percolator" and name == "engines":
                    if name == "threads" and r["use"] != "extra" and f != "h200-other-engines" or name == "engines" and r["threads"] == "192" or name == "threads" and f == "h200-other-engines" and r["threads"] != "192" or name == "time-log" and "time-log" not in r["build"]: continue
                    q = times.setdefault(r["machine"], {}); q[r["program"]] = q.get(r["program"], 0) + float(r["wall_s"]); memory = max(memory, float(r["peak_memory_GiB"] or 0), float(r["max_rss_kB"] or 0) / 2 ** 20)
        text = lambda s: f"{s / 3600:.1f} h" if s >= 5400 else f"{s / 60:.0f} min" if s >= 90 else f"{s:.0f} s"
        lines.append(f"| {name} | {b['text']} | {b['for']} | {sum(1 for _ in expand(b, a))} | " + ("; ".join(f"{m}: " + ", ".join(f"{p} {text(s)}" for p, s in q.items()) for m, q in times.items()) or "–") + f" | {f'{memory:.0f} GiB' if memory else '–'} |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); names = list(load())
    p.add_argument("--list", action="store_true"); p.add_argument("--print", action="store_true"); p.add_argument("--only", nargs="+", choices=names, metavar="NAME", default=names, help=", ".join(names))
    p.add_argument("--data", default="DATA"); p.add_argument("--records", default="MYRECORDS"); p.add_argument("--machine", default="own machine", help="name in the tables"); p.add_argument("--threads", type=int, help="threads of ProSE and VerSE; default: number of CPU cores")
    p.add_argument("--repeats", type=int, help="measurements of every search; default: as in the note"); p.add_argument("--max-runs", type=int, help="leave out searches of more runs")
    p.add_argument("--search", nargs="+", metavar="SEARCH", choices=run_search.searches(), help="only these searches, for example tryptic"); p.add_argument("--prose-setting", default="", help="further options of ProSE, for example '-Search:low_memory true' if the memory does not hold its index")
    p.add_argument("--prose", help="path of ProSE"); p.add_argument("--verse", help="path of VerSE"); p.add_argument("--sage", help="path of Sage 0.14.7"); p.add_argument("--msfragger", help="path of MSFragger-4.5.jar"); p.add_argument("--percolator", default="percolator", help="path of Percolator 3.7.1")
    p.add_argument("--nsys", default="nsys", help="path of NVIDIA Nsight Systems"); p.add_argument("--java-memory", default="900G", help="memory for MSFragger; default: 900G"); p.add_argument("--bind", choices=["none", "verse", "both"], default="verse", help="programs that are restricted to CPU cores (Linux)"); p.add_argument("--keep", action="store_true", help="keep the result files")
    a = p.parse_args()
    if a.list: print(overview()); return 0
    if not a.print and sys.platform not in ("linux", "darwin"): sys.exit("The measurements need Linux or macOS; --print shows the command lines for Windows (REPRODUCE.md)")
    a.threads = a.threads or run_search.core_count(); failed = 0; benchmarks = load()
    for name in a.only:
        if a.print: print(f"# {name}: {benchmarks[name]['text']}")
        failed += run(name, benchmarks[name], a)
    if failed: print(f"{failed} searches failed or were not possible")
    return bool(failed)


if __name__ == "__main__": sys.exit(main())
