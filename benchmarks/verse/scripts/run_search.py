#!/usr/bin/env python3
"""Runs and times one search with VerSE or ProSE (Linux, macOS) and adds it to a folder of raw records, in the format of ../raw.

  run_search.py PROGRAM FASTA SEARCH FOLDER RUN... [options]

PROGRAM     path of VerSE or ProSE
SEARCH      name in ../parameters/searches.json (tryptic, hla2, ...)
FOLDER      gets results.tsv, machines.tsv, and searches/RECORD/ with the times, the log, and the checksums of the result files
RUN...      spectra files, all searched in one call

All input is read once before the search, so that it is in the file cache. On Linux, VerSE is restricted to as many CPU cores as threads, one
hardware thread each, and ProSE is not restricted, as in the note (--bind changes this). The result files are deleted after their checksums
were calculated, unless --keep is given. The script stops if FOLDER already contains a record with the same name for other files or another machine.
Then:  env/bin/python scripts/make_all.py --raw FOLDER"""
import argparse, contextlib, functools, json, os, platform, re, shlex, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import compare_results, rawdata

PARAMETERS = os.path.join(HERE, "..", "parameters"); LOG_PATCH = "time-log.patch"; MACHINE = "machine gpu gpu_memory_GB cpu threads main_memory_GiB os compiler nvidia_driver prose_from".split()


# ---- command lines
def searches():
    """Names of the searches in searches.json"""
    with open(os.path.join(PARAMETERS, "searches.json")) as f: return [k for k in json.load(f) if k != "common"]


def options(search, calibration, gpu="", setting=""):
    """Options of the search: those of the search replace the common ones; setting: further options as text"""
    with open(os.path.join(PARAMETERS, "searches.json")) as f: sets = json.load(f)
    merged, key = {}, None
    for word in sets["common"] + sets[search] + shlex.split(setting):
        if word.startswith("-Search:"): key = word; merged[key] = []
        else: merged[key].append(word)
    merged["-Search:calibration:enabled"] = ["true" if calibration else "false"]
    if gpu: merged["-Search:gpu"] = [gpu]
    return [w for k, v in merged.items() for w in [k, *v]]


def command(program, runs, out, fasta, threads, search, calibration, gpu="", setting="", output="idXML"):
    """Command line; output: idXML, idparquet, parquet, or QPX"""
    stem = lambda r: os.path.splitext(os.path.basename(r))[0]
    target = {"QPX": ["-out_qpx", out], "parquet": ["-out_parquet", out]}.get(output) or ["-out", *(os.path.join(out, f"{stem(r)}.{output}") for r in runs)]
    return [program, "-in", *runs, *target, "-database", fasta, "-threads", str(threads), *options(search, calibration, gpu, setting)]


# ---- machine
def text_of(*words):
    with contextlib.suppress(OSError, subprocess.SubprocessError): return subprocess.run(words, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True, timeout=60).stdout.strip()
    return ""


@functools.lru_cache(None)
def cores():
    """One hardware thread of every CPU core that may be used (Linux)"""
    found = {}
    for c in sorted(os.sched_getaffinity(0)):
        with open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list") as f: found.setdefault(f.read(), c)
    return list(found.values())


def core_count(): return len(cores()) if sys.platform == "linux" else int(text_of("sysctl", "-n", "hw.physicalcpu") or os.cpu_count())


def describe_machine(folder, name, threads):
    """Adds the machine to machines.tsv in the folder"""
    path = os.path.join(folder, "machines.tsv"); rows = rawdata.read_tsv(path) if os.path.exists(path) else []
    if any(r["machine"] == name for r in rows): return
    gpu = (text_of("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits").split("\n")[0] + ",,").split(",")[:3]
    memory = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30); cpu = text_of("sysctl", "-n", "machdep.cpu.brand_string")
    if sys.platform == "linux":
        with open("/proc/cpuinfo") as f: info = f.read()
        cpu = (re.search(r"model name\s*: (.*)", info) or [0, platform.machine()])[1]; sockets = len(set(re.findall(r"physical id\s*: (\d+)", info))); cpu = f"{sockets} × {cpu}" if sockets > 1 else cpu
    if cpu.startswith("Apple"): gpu = [cpu, str(memory), ""]
    system = f"macOS {platform.mac_ver()[0]}" if sys.platform == "darwin" else platform.system()
    rows.append(dict(machine=name, gpu=gpu[0].strip(), gpu_memory_GB=str(round(int(gpu[1]) * 2 ** 20 / 1e9)) if gpu[1].strip().isdigit() and not cpu.startswith("Apple") else gpu[1], cpu=cpu, threads=threads, main_memory_GiB=memory, os=system, compiler="", nvidia_driver=gpu[2].strip(), prose_from=""))
    rawdata.write_tsv(path, "Machines of the searches; columns as in the published machines.tsv. Complete or correct the entries by hand if necessary.", MACHINE, [[r[c] for c in MACHINE] for r in rows])


# ---- one measurement
def read_all(files):
    """Reads files once, so that they are in the file cache"""
    def read(path):
        with open(path, "rb", buffering=0) as f:
            while f.read(1 << 24): pass
    paths = [os.path.join(d, n) for p in files if os.path.isdir(p) for d, _, names in os.walk(p) for n in names] + [p for p in files if os.path.isfile(p)]
    with ThreadPoolExecutor(8) as pool: list(pool.map(read, paths))


def measure(words, folder, threads, bind=False, gpu=False, environment=None):
    """Runs a command; writes time.txt, log.txt, and gpu.csv into the folder; returns (exit code, times and memory)"""
    os.makedirs(folder, exist_ok=True); times, monitor = os.path.join(folder, "time.txt"), None; env = dict(os.environ, OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS="1", OPENMS_DISABLE_UPDATE_CHECK="1") | (environment or {})
    set_cores = None
    if bind and sys.platform == "linux":
        chosen = set(cores()[:threads]); set_cores = lambda: os.sched_setaffinity(0, chosen)
        if len(chosen) < threads: sys.exit(f"only {len(chosen)} CPU cores available for {threads} threads (--bind none: no restriction)")
    if gpu and shutil.which("nvidia-smi"):
        with open(os.path.join(folder, "gpu.csv"), "w") as f: monitor = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used", "--format=csv,nounits", "-lms", "500"], stdout=f, stderr=subprocess.DEVNULL)
    mac = sys.platform == "darwin"         # time -l gives the peak memory footprint, which includes the memory of the GPU
    try:
        with open(os.path.join(folder, "log.txt"), "w") as log:
            start = time.monotonic(); process = subprocess.Popen((["/usr/bin/time", "-l", "-o", os.path.abspath(times)] if mac else []) + words, stdout=log, stderr=subprocess.STDOUT, env=env, preexec_fn=set_cores)
            _, status, usage = os.wait4(process.pid, 0); wall = time.monotonic() - start; process.returncode = code = os.waitstatus_to_exitcode(status)
    finally:
        if monitor: monitor.terminate(); monitor.wait()
    if not mac:
        with open(times, "w") as f: f.write(f"{wall:.2f}\t{usage.ru_utime:.2f}\t{usage.ru_stime:.2f}\t{usage.ru_maxrss}\n")
    with open(times) as f: return code, rawdata.time_values(f.read())


def build_of(program):
    """Version and commit of the program"""
    m = re.search(r"Version: *(\S+)(?:.*Revision: *(\w+))?", text_of(program, "--help")); return f"{m[1]} ({m[2]})" if m and m[2] else m[1] if m else ""


def add_record(folder, row, values, code, files=()):
    """Completes a row with the measured values and the numbers from the log, and writes results.tsv again"""
    path = os.path.join(folder, "searches", row["record"]); log = ""
    with contextlib.suppress(OSError), open(os.path.join(path, "log.txt"), encoding="utf-8", errors="replace") as f: log = f.read()
    row = dict.fromkeys(rawdata.COLUMNS, "") | row | dict(exit_code=code, date=time.strftime("%Y-%m-%d"))
    row |= {k: f"{v:.3f}" if k == "peak_memory_GiB" else f"{v:.0f}" if k == "max_rss_kB" else f"{v:.2f}" for k, v in values.items()}
    if row["program"] in ("ProSE", "VerSE"): row |= {k: "" if v is None else v for k, v in rawdata.log_values(log).items()}
    if files:
        row["psms"] = sum(f[3] for f in files)
        with open(os.path.join(path, "checksums.tsv"), "w") as f: f.write("file\tchecksum\tlines\tpsms\n" + "".join("\t".join(map(str, x)) + "\n" for x in files))
    path = os.path.join(folder, "results.tsv"); rows = [dict.fromkeys(rawdata.COLUMNS, "") | r for r in rawdata.read_tsv(path) if r["record"] != row["record"]] if os.path.exists(path) else []
    rows = sorted(rows + [{k: str(v) for k, v in row.items()}], key=rawdata.order); rawdata.write_results(folder, "Raw records of the searches; columns: README.md of the published raw records.", rows); return row


def names_of_input(words):
    """Names of the spectra files and of the database in a command line"""
    last = next(i for i, w in enumerate(words) if i > words.index("-in") and w.startswith("-")); return [os.path.basename(w) for w in [*words[words.index("-in") + 1:last], words[words.index("-database") + 1]]]


def other_search(folder, row, words):
    """What differs if the folder already contains a record with this name of another search, or an empty text"""
    path = os.path.join(folder, "results.tsv"); old = next((r for r in rawdata.read_tsv(path) if r["record"] == row["record"]), None) if os.path.exists(path) else None
    if not old: return ""
    if old["machine"] != row["machine"]: return f"machine {old['machine']}"
    with contextlib.suppress(OSError), open(os.path.join(folder, "searches", row["record"], "command.txt"), encoding="utf-8") as f: return "" if names_of_input(shlex.split(f.read())) == names_of_input(words) else "other files"
    return ""


def search(program, runs, fasta, folder, row, bind="verse", keep=False, time_log=None):
    """One search with ProSE or VerSE; row: columns of results.tsv that describe it; time_log: file for the time log of VerSE. Returns the complete row."""
    row = dict.fromkeys(rawdata.COLUMNS, "") | row | dict(runs=len(runs)); row["record"] = row["record"] or rawdata.record_name(row); path = os.path.join(folder, "searches", row["record"]); out = os.path.join(path, "results")
    shutil.rmtree(path, ignore_errors=True); os.makedirs(out); read_all([program, fasta, *runs]); verse = row["program"] == "VerSE"; output = row["output"] or "idXML"
    words = command(program, runs, out, fasta, row["threads"], row["search"], row["mass_calibration"] == "true", row["gpu"], row["setting"], output)
    with open(os.path.join(path, "command.txt"), "w") as f: f.write(shlex.join(words) + "\n")
    if time_log and os.path.exists(time_log): os.remove(time_log)
    code, values = measure(words, path, int(row["threads"]), bind == "both" or bind == "verse" and verse, verse, dict(VERSE_TIME_LOG=time_log) if time_log else None)
    if time_log and os.path.exists(time_log): row["build"] += " + " + LOG_PATCH      # only a program with the patch writes the log
    if row["output"]:
        files = [os.path.join(d, n) for d, _, names in os.walk(out) for n in names]; row |= dict(output_files=len(files), output_MB=round(sum(os.path.getsize(p) for p in files) / 2 ** 20, 1))
    row = add_record(folder, row, values, code, compare_results.folder(out) if output == "idXML" and code == 0 else ())
    if not keep: shutil.rmtree(out)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("program", "fasta", "search", "folder"): p.add_argument(name, **(dict(choices=searches(), metavar="search") if name == "search" else {}))
    p.add_argument("runs", nargs="+"); p.add_argument("--threads", type=int, default=core_count(), help="default: number of CPU cores"); p.add_argument("--calibration", action="store_true", help="with mass calibration")
    p.add_argument("--gpu", choices=["auto", "always", "off"], help="for VerSE only; default: auto"); p.add_argument("--setting", default="", help="further options, as one text")
    p.add_argument("--repeat", type=int, default=1, help="number of the measurement"); p.add_argument("--machine", default="own machine", help="name in the tables"); p.add_argument("--dataset", default="own", help="name of the data in the tables")
    p.add_argument("--bind", choices=["none", "verse", "both"], default="verse", help="programs that are restricted to CPU cores (Linux)"); p.add_argument("--keep", action="store_true", help="keep the result files"); p.add_argument("--print", action="store_true", help="print the command line and stop")
    a = p.parse_args(); name = "ProSE" if os.path.basename(a.program).lower().startswith("prose") else "VerSE"
    if name == "ProSE" and a.gpu: p.error("--gpu is an option of VerSE")
    gpu = a.gpu or ("auto" if name == "VerSE" else "")
    if a.print: print(shlex.join(command(a.program, a.runs, "RESULTS", a.fasta, a.threads, a.search, a.calibration, gpu, a.setting))); return 0
    if sys.platform not in ("linux", "darwin"): sys.exit("The measurement needs Linux or macOS; --print shows the command line for Windows (REPRODUCE.md)")
    for path in [a.program, a.fasta, *a.runs]:
        if not os.path.exists(path): sys.exit(f"not found: {path}")
    row = dict(program=name, build=build_of(a.program), machine=a.machine, search=a.search, dataset=a.dataset, input=os.path.splitext(a.runs[0])[1].lstrip(".").replace("mzpeak", "mzPeak"),
                 database=os.path.basename(a.fasta), mass_calibration=str(a.calibration).lower(), gpu=gpu, threads=str(a.threads), setting=a.setting, repeat=str(a.repeat), runs=str(len(a.runs)))
    row["record"] = rawdata.record_name(dict.fromkeys(rawdata.COLUMNS, "") | row); other = other_search(a.folder, row, command(a.program, a.runs, "RESULTS", a.fasta, a.threads, a.search, a.calibration, gpu, a.setting))
    if other: sys.exit(f"{a.folder} already contains the record {row['record']} of another search ({other}). Choose another folder, --dataset, or --repeat.")
    os.makedirs(a.folder, exist_ok=True); describe_machine(a.folder, a.machine, a.threads); row = search(a.program, a.runs, a.fasta, a.folder, row, a.bind, a.keep)
    print(f"{row['record']}: {row['wall_s']} s, exit code {row['exit_code']}, {row['ms2_spectra']} MS2 spectra, {row['psms']} matches written"); return int(row["exit_code"])


if __name__ == "__main__": sys.exit(main())
