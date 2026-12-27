#!/usr/bin/env python3
"""Runs and times one ProSE search (Linux, macOS) and adds a row to OUT/results.tsv.

  run_search.py PROSE FASTA SEARCH OUT RUN... [--threads N] [--calibration] [--gpu auto|always|off] [--repeat K] [--print]

SEARCH      name in ../parameters/prose.json (hla2, tryptic, ...)
RUN...      spectra files, all searched in one call (order: ../parameters/runs.tsv)
--gpu       for the GPU version only (auto: its default); leave it out for the CPU version, which does not have the option.
            On Linux, it also binds the program to N CPU cores, one hardware thread each, as in the note.
--print     prints the command line and stops

The result files go to OUT/idXML-K. The input is read once before the start, so that it is in the file cache.
"""
import argparse, json, os, resource, shlex, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))


def options(search, calibration, gpu):
    """Options of the search: those of the search replace the common ones"""
    with open(os.path.join(HERE, "..", "parameters", "prose.json")) as f: sets = json.load(f)
    merged, key = {}, None
    for word in sets["common"] + sets[search]:
        if word.startswith("-Search:"): key = word; merged[key] = []
        else: merged[key].append(word)
    merged["-Search:calibration:enabled"] = ["true" if calibration else "false"]
    if gpu: merged["-Search:gpu"] = [gpu]
    return [w for k, v in merged.items() for w in [k, *v]]


def one_thread_per_core(n):
    cores = {}
    for c in sorted(os.sched_getaffinity(0)):
        with open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list") as f: cores.setdefault(f.read(), c)
    if len(cores) < n: sys.exit(f"only {len(cores)} CPU cores available")
    return set(list(cores.values())[:n])


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
for name in ("prose", "fasta", "search", "out"): p.add_argument(name)
p.add_argument("runs", nargs="+"); p.add_argument("--threads", type=int, default=os.cpu_count()); p.add_argument("--calibration", action="store_true")
p.add_argument("--gpu", choices=["auto", "always", "off"]); p.add_argument("--repeat", type=int, default=1); p.add_argument("--print", action="store_true")
a = p.parse_args()

folder = os.path.join(a.out, f"idXML-{a.repeat}")
results = [os.path.join(folder, os.path.splitext(os.path.basename(r))[0] + ".idXML") for r in a.runs]
command = [a.prose, "-in", *a.runs, "-out", *results, "-database", a.fasta, "-threads", str(a.threads), *options(a.search, a.calibration, a.gpu)]
if a.print: print(shlex.join(command)); sys.exit()

os.makedirs(folder, exist_ok=True)
for path in [a.fasta, *a.runs]:
    with open(path, "rb") as f:
        while f.read(1 << 26): pass
bind = None
if a.gpu and sys.platform == "linux": cores = one_thread_per_core(a.threads); bind = lambda: os.sched_setaffinity(0, cores)
env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), OPENBLAS_NUM_THREADS="1", OPENMS_DISABLE_UPDATE_CHECK="1")
with open(os.path.join(a.out, f"log-{a.repeat}.txt"), "w") as log:
    start = time.monotonic(); code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, preexec_fn=bind).returncode; wall = time.monotonic() - start
u = resource.getrusage(resource.RUSAGE_CHILDREN); rss = u.ru_maxrss / 2 ** (30 if sys.platform == "darwin" else 20)
table = os.path.join(a.out, "results.tsv"); new = not os.path.exists(table)
with open(table, "a") as f:
    if new: f.write("search\truns\tmass_calibration\tgpu\tthreads\trepeat\texit_code\twall_s\tcpu_time_s\tmax_rss_GiB\n")
    f.write(f"{a.search}\t{len(a.runs)}\t{str(a.calibration).lower()}\t{a.gpu or 'CPU version'}\t{a.threads}\t{a.repeat}\t{code}\t{wall:.2f}\t{u.ru_utime + u.ru_stime:.0f}\t{rss:.3f}\n")
print(f"{wall:.2f} s, exit code {code}"); sys.exit(code)
