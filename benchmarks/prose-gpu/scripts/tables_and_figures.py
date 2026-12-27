#!/usr/bin/env python3
"""Recalculates the tables and numbers of the note and of its Supporting Information from ../tables, and draws Figures 2 and 3.

  python3 tables_and_figures.py              tables and numbers as Markdown to standard output
  python3 tables_and_figures.py --plot DIR   the same, and Figure-2 and Figure-3 (pdf, png) into DIR (needs matplotlib)
"""
import csv, os, sys
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from statistics import mean

TABLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tables")
RUNS = [1, 2, 5, 10, 20, 45, 90, 353]


def read(name):
    with open(os.path.join(TABLES, name + ".tsv"), encoding="utf-8") as f:
        return list(csv.DictReader((l for l in f if not l.startswith("#")), delimiter="\t"))


# ---- number formats of the note
def num(x, digits=0):
    return f"{Decimal(repr(round(x, 6))).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP):,}"


def seconds(x): return "" if x is None else num(x, 1) if x < 99.95 else num(x)
def duration(x): return f"{num(x, 1)} s" if x < 99.95 else f"{num(x / 60, 1)} min"
def times(x): return "" if x is None else num(x) if x >= 9.95 else num(x, 1) if x >= .995 else num(x, 2)
def on_off(x): return {"true": "on", "false": "off"}[x]


# ---- measurements: key -> list of rows (one per repeat)
def group(rows, *columns):
    g = defaultdict(list)
    for r in rows: g[tuple(r[c] for c in columns)].append(r)
    return g


machines = {r["machine"]: r for r in read("machines")}
hla = group(read("wall_times_hla2"), "machine", "input", "runs", "mass_calibration", "program")
ocean = group(read("wall_times_ocean"), "database", "runs", "set", "mass_calibration", "program")
one_run = group(read("wall_times_one_run"), "search", "program")
engines = read("search_engines")
count = {r["quantity"]: float(r["value"]) for r in read("counts")}
profile = {r["quantity"]: float(r["value"]) for r in read("profiles")}


def wall(rows): return mean(float(r["wall_s"]) for r in rows) if rows else None
def t(machine, inp, runs, cal, program): return wall(hla.get((machine, inp, str(runs), cal, program)))


def ratio(cpu, gpu): return cpu / gpu if cpu and gpu else None
def speedup(m, inp, runs, cal): return ratio(t(m, inp, runs, cal, "CPU version"), t(m, inp, runs, cal, "GPU version"))


def tables():
    out = {}
    rows = []
    for m in machines:
        keys = [("mzPeak", n) for n in (90, 353) if any((m, "mzPeak", str(n), c, "GPU version") in hla for c in ("true", "false"))]
        keys += [("mzML", 353)] if (m, "mzML", "353", "true", "GPU version") in hla else []
        for inp, n in keys:
            r = [m, machines[m]["threads"], str(n) + (" (mzML)" if inp == "mzML" else "")]
            for c in ("true", "false"):
                r += [seconds(t(m, inp, n, c, "CPU version")), seconds(t(m, inp, n, c, "GPU version")), times(speedup(m, inp, n, c))]
            rows.append(r)
    out["Table 1"] = (["Machine", "Threads", "Runs", "CPU, cal.", "GPU, cal.", "Speedup", "CPU, no cal.", "GPU, no cal.", "Speedup"], rows)

    rows, detail = [], []
    for db, n, s, c in dict.fromkeys(k[:4] for k in ocean):
        cpu, gpu = (ocean.get((db, n, s, c, p), []) for p in ("CPU version", "GPU version"))
        x, ms2, label = times(ratio(wall(cpu), wall(gpu))), int((gpu or cpu)[0]["ms2_spectra"]), n + (f" (set {s})" if s else "")
        proteins = num(count["ocean_proteins_" + db] / 1e6, 1)
        rss = lambda q: num(max(float(r["max_rss_GiB"]) for r in q)) if q else ""
        rows.append([proteins, label, num(ms2 / 1e6, 1), on_off(c), seconds(wall(cpu)), seconds(wall(gpu)), x])
        detail.append([proteins, label, on_off(c), num(ms2), seconds(wall(cpu)), *[seconds(wall(gpu[i:i + 1])) for i in (0, 1)], x, rss(cpu), rss(gpu)])
    out["Table 2"] = (["Proteins (million)", "Runs", "MS2 spectra (million)", "Mass calibration", "CPU version", "GPU version", "Speedup"], rows)

    rows, rate = [], lambda q: num(int(float(f"{int(q[0]['ms2_spectra']) / wall(q):.3g}")))     # three significant digits
    for m, inp in [(m, "mzPeak") for m in machines] + [(m, "mzML") for m in machines]:
        for c in ("false", "true"):
            for n in RUNS:
                gpu = hla.get((m, inp, str(n), c, "GPU version"))
                if gpu: rows.append([m + (", mzML" if inp == "mzML" else ""), on_off(c), str(n), num(int(gpu[0]["ms2_spectra"])), seconds(t(m, inp, n, c, "CPU version")),
                                     *[seconds(wall(gpu[i:i + 1])) for i in (0, 1)], times(speedup(m, inp, n, c)), rate(gpu)])
    for (m, inp, n, c, program), q in hla.items():   # control: the GPU version without its GPU against the CPU version
        if program == "GPU version, GPU off":
            cpu = t(m, inp, n, c, "CPU version"); rows.append([m + (", mzML" if inp == "mzML" else "") + ", GPU off", on_off(c), n, num(int(q[0]["ms2_spectra"])), seconds(cpu), seconds(wall(q[:1])), seconds(wall(q[1:2])), times(ratio(cpu, wall(q))), rate(q)])
    out["Table S1"] = (["Machine", "Mass calibration", "Runs", "MS2 spectra in the files", "CPU version", "GPU version, 1st", "GPU version, 2nd", "Speedup", "MS2 spectra per s"], rows)
    out["Table S2"] = (["Machine", "Input", "Mass calibration", "Sets of runs", "Files compared", "Files identical"],
                       [[r["machine"], r["input"], on_off(r["mass_calibration"]), r["sets_of_runs"], num(int(r["files_compared"])), num(int(r["files_identical"]))] for r in read("result_comparison")])
    rows = []
    for s in dict.fromkeys(k[0] for k in one_run):
        a, b = wall(one_run[s, "CPU version"]), wall(one_run[s, "GPU version"]); rows.append([s, seconds(a), seconds(b), times(ratio(a, b))])
    out["Table S3"] = (["Search space", "CPU version (s)", "GPU version (s)", "Speedup"], rows)
    gib = lambda q: f"{max(float(r['max_rss_GiB']) for r in q):.0f}"
    rows = [[p + " of ProSE", seconds(wall(q)), gib(q)] for p in ("GPU version", "CPU version") for q in [hla["H200", "mzML", "353", "false", p]]]
    rows += [[r["program"], seconds(float(r["wall_s"])), gib([r])] for r in engines if r["runs"] == "353" and r["threads"] == "96" and "of ProSE" not in r["program"]]
    out["Table S4"] = (["Program", "Wall time (s)", "Peak RSS (GiB)"], rows)
    out["Table S5"] = (["Proteins (million)", "Runs", "Mass calib.", "MS2 spectra in the files", "CPU version", "GPU version, 1st", "GPU version, 2nd", "Speedup", "RSS, CPU version (GiB)", "RSS, GPU version (GiB)"], detail)
    return out


def numbers():
    """Numbers of the text that are not in a table"""
    load = read("load_h100"); a, b = profile["h100_search_start_s"], profile["h100_search_end_s"]
    search = [r for r in load if int(10 * a) <= round(10 * float(r["time_s"])) < int(10 * b) + 1]
    cpu_s = mean(float(r["cpu_time_s"]) for r in hla["H200", "mzPeak", "353", "true", "GPU version"])
    spread = lambda groups: max(100 * (max(v) - min(v)) / min(v) for v in ([float(r["wall_s"]) for r in q] for q in groups) if len(v) > 1)
    engine = lambda p, th, cal="false": duration(float(next(r["wall_s"] for r in engines if r["program"].startswith(p) and (r["threads"], r["mass_calibration"], r["runs"]) == (th, cal, "353"))))
    rss = lambda p: f"{max(float(r['max_rss_GiB']) for r in hla['H200', 'mzML', '353', 'true', p]):.0f}"
    single = [x for m in machines for c in ("true", "false") if (x := speedup(m, "mzPeak", 1, c))]
    off = wall(hla["H200", "mzPeak", "90", "true", "GPU version, GPU off"])
    n = {
        "pep_M": num(count["hla2_peptides"] / 1e6), "frag_G": num(count["hla2_index_entries"] / 1e9, 1), "index_GB": num(count["hla2_index_entries"] * count["bytes_per_index_entry"] / 1e9),
        "ms2_all_M": num(count["hla2_ms2_spectra"] / 1e6, 1), "ms2_M": num(count["hla2_ms2_spectra_searched"] / 1e6, 1), "proteins": num(count["hla2_proteins"]), "astro_ms2": num(count["astrocyte_ms2_spectra"]),
        "mzpeak_GB": num(count["hla2_mzpeak_bytes"] / 1e9), "read_s": num(count["hla2_mzpeak_bytes"] / 2e9), "hla_ms2_per_run": num(round(count["hla2_ms2_spectra"] / 353, -3)),
        "one_ms2": num(int(hla["H200", "mzPeak", "1", "true", "GPU version"][0]["ms2_spectra"])), "one_min": times(min(single)), "one_max": times(max(single)),
        "ident_files": num(sum(int(r["files_compared"]) for r in read("result_comparison"))),
        "prof_cpu": num(profile["cpu_profile_counting_percent"]), "cpu_top_share": num(profile["h200_deisotoping_percent"]), "h200_start": num(profile["h200_search_start_s"]) + " s",
        "h200_gpu": num(100 * profile["h200_gpu_busy_in_search_s"] / (profile["h200_search_end_s"] - profile["h200_search_start_s"])),
        "h100_busy": num(mean(float(r["busy_cpu_cores"]) for r in search)), "h100_gpu": num(mean(float(r["gpu_percent"]) for r in search)),
        "h200_cpu_s": num(cpu_s), "h200_floor": duration(cpu_s / 96), "h200_mzpeak_cal": duration(t("H200", "mzPeak", 353, "true", "GPU version")),
        "h200_rss": rss("GPU version"), "cpu_rss": rss("CPU version"),
        "sage_min": engine("Sage", "96"), "msf_min": engine("MSFragger", "96"), "sage192": engine("Sage", "192"), "cpu192_cal": engine("CPU version", "192", "true"), "cpu192_nocal": engine("CPU version", "192"),
        "spread": num(spread(q for k, q in hla.items() if k[4] == "GPU version" and int(k[2]) >= 5)), "oc_spread": num(spread(q for k, q in ocean.items() if k[4] == "GPU version")),
        "oc16_pep_M": num(count["ocean_peptides_1/16"] / 1e6), "oc4_pep_M": num(count["ocean_peptides_1/4"] / 1e6), "oc16_prot": num(count["ocean_proteins_1/16"]), "oc4_prot": num(count["ocean_proteins_1/4"]), "oc_bytes_GB": num(count["ocean_mzpeak_bytes"] / 1e9), "oc_bytes_GiB": num(count["ocean_mzpeak_bytes"] / 2 ** 30),
        "sage_skip": num(100 * count["sage_test_spectra_skipped"] / count["sage_test_spectra"], 1)}
    whole = ocean["1/4", "87", "", "false", "GPU version"]; ms2 = count["ocean87_ms2_spectra"]
    n |= {"oc_ms2_M": num(ms2 / 1e6, 1), "oc_ms2_per_run": num(round(ms2 / 87, -3)), "gpu_off_90": duration(off), "gpu_off_x": times(ratio(t("H200", "mzPeak", 90, "true", "CPU version"), off))}
    if whole: n |= {"oc_all_gpu": duration(wall(whole)), "oc_rss": num(float(whole[0]["max_rss_GiB"]))}
    return n


# ---- figures
INK, MUTE, GRID = "#1c1c1c", "#555555", "#e3e3e3"
CPU, GPU = "#257de0", "#f47230"
READ, PREPARE, SCORE, WAIT = "#a9cdf5", "#5b9fe8", "#1a4f92", "#dcdcdc"
STYLE = {"H200": ("#009e7f", "o"), "H100": ("#c2185b", "s"), "A100": ("#6d4fd0", "D"), "A30": ("#b8860b", "^"), "M3 Ultra": ("#257de0", "v"), "RTX 5070": ("#5b6b00", "P")}


def pyplot():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 7, "pdf.fonttype": 42, "svg.fonttype": "none", "axes.linewidth": .5,
                         "xtick.major.width": .5, "ytick.major.width": .5, "xtick.major.size": 2.5, "ytick.major.size": 0})
    return plt


def bare(ax):
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#999999")


def figure2(note=None):
    """Speedup by number of runs; note: {calibration: text in the upper left corner}"""
    plt = pyplot(); fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75), sharey=True)
    fig.subplots_adjust(left=.062, right=.985, top=.90, bottom=.145, wspace=.05)
    top = max([80] + [10 * (int(x / 10) + 1) for m in machines for i in ("mzPeak", "mzML") for n in RUNS for c in ("true", "false") if (x := speedup(m, i, n, c))])
    for ax, cal, title in zip(axes, ("true", "false"), ("a   With mass calibration", "b   Without mass calibration")):
        ax.set_xscale("log"); ax.set_xlim(.85, 1050); ax.set_ylim(0, top); ax.set_xticks(RUNS); ax.set_xticklabels(map(str, RUNS)); ax.minorticks_off()
        ax.grid(axis="y", color=GRID, lw=.5); ax.set_axisbelow(True); bare(ax); ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Number of runs in one search"); ax.text(0, 1.045, title, transform=ax.transAxes, fontsize=7.5, fontweight="bold", color=INK)
        labels = []
        for m in machines:
            color, mark = STYLE[m]
            line = [(n, x) for n in RUNS if (x := speedup(m, "mzPeak", n, cal))]
            if line:
                ax.plot(*zip(*line), color=color, lw=1.4, marker=mark, ms=4.6, mec="white", mew=.6, zorder=3, clip_on=False); labels.append((line[-1][1], line[-1][0], m, False))
            if (x := speedup(m, "mzML", 353, cal)) and not speedup(m, "mzPeak", 353, cal):   # mzML only where mzPeak was not measured
                ax.plot(353, x, color=color, lw=0, marker=mark, ms=5, mfc="white", mec=color, mew=1.2, zorder=3); labels.append((x, 353, m, True))
        last = -99
        for x, n, m, mzml in sorted(labels):
            y = max(x, last + top * .05) if n >= 20 else x; last = y if n >= 20 else last
            ax.annotate(f"{m}: {x:.0f}×" + (" (mzML)" if mzml else ""), (n, x), (n / 1.18 if mzml else n * 1.18, y), textcoords="data", fontsize=6.6, color=INK, va="center", ha="right" if mzml else "left")
        if note and note.get(cal): ax.text(.93, top * .975, note[cal], fontsize=6.3, color="#b00020", va="top", ha="left", wrap=True)
    axes[0].set_ylabel("Speedup over the CPU version"); return fig


def figure3(a=30, b=35):
    """Load of the H100 machine over time, and the steps of the runs between a and b seconds"""
    plt = pyplot(); from matplotlib.patches import Rectangle
    fig = plt.figure(figsize=(7.0, 2.95)); gs = fig.add_gridspec(2, 2, left=.05, right=.985, top=.925, bottom=.205, wspace=.075, hspace=.42, width_ratios=[1, 1.05])
    load = read("load_h100"); x = [float(r["time_s"]) + .05 for r in load]; end = profile["h100_end_s"]; cores = int(machines["H100"]["threads"])
    smooth = lambda v: [mean(v[max(0, i - 1):i + 2]) for i in range(len(v))]
    for k, (column, top, ticks, color, title, unit) in enumerate((("busy_cpu_cores", cores, [0, 16, 32, 48, 64], CPU, f"a   Busy CPU cores (of {cores})", ""), ("gpu_percent", 100, [0, 50, 100], GPU, "b   GPU: share of time in which it computes", "%"))):
        ax = fig.add_subplot(gs[k, 0]); ax.fill_between(x, 0, [min(v, top) for v in smooth([float(r[column]) for r in load])], color=color, lw=0, alpha=.85)
        ax.set_xlim(0, end); ax.set_ylim(0, top); ax.set_yticks(ticks); ax.set_yticklabels([f"{v}{unit}" for v in ticks]); ax.grid(axis="y", color="white", lw=.4, alpha=.6); bare(ax)
        ax.text(0, 1.06, title, transform=ax.transAxes, fontsize=7.2, fontweight="bold"); ax.axvspan(a, b, fc="none", ec=INK, lw=.7); ax.set_xticks(range(0, int(end) + 1, 10)); ax.set_xlabel("Time (s)" if k else "", labelpad=1)
        for q in ("h100_search_start_s", "h100_search_end_s"): ax.axvline(profile[q], color=MUTE, lw=.6, ls=(0, (3, 2)))
    ax = fig.add_subplot(gs[:, 1])
    runs = [{k: float(v) for k, v in r.items()} for r in read("steps_h100")]
    runs = [r for r in runs if r["read_start"] < b and r["write_end"] > a and (r["score_end"] > a or a < r["write_start"] < b)]   # without those that only wait for the writers
    shown = runs[::3]
    def bar(row, start, stop, color):
        start, stop = max(a, start), min(b, stop)
        if stop > start: ax.add_patch(Rectangle((start, row + .14), stop - start, .72, fc=color, ec="none"))
    for k, r in enumerate(shown):
        bar(k, r["read_start"], r["write_end"], WAIT); bar(k, r["read_start"], r["read_end"], READ); bar(k, r["prepare_start"], r["prepare_end"], PREPARE)
        bar(k, r["calibrate_start"], r["calibrate_end"], PREPARE)
        bar(k, r["batches_start"], r["batches_end"], GPU); bar(k, r["batches_end"], r["score_end"], SCORE); bar(k, r["write_start"], r["write_end"], SCORE)
        bar(k, r["percolator_wait"], r["percolator_start"], WAIT)
    ax.set_xlim(a, b); ax.set_ylim(len(shown), 0); ax.set_yticks([]); bare(ax); ax.set_xticks(range(a, b + 1)); ax.set_xlabel("Time (s)", labelpad=1)
    ax.text(0, 1.024, f"c   Steps of the runs between {a} and {b} s ({len(shown)} of {len(runs)} runs shown)", transform=ax.transAxes, fontsize=7.2, fontweight="bold")
    key = ((READ, "read (step 1)"), (PREPARE, "prepare, calibrate (2, 3)"), (GPU, "batches, native score (4–8)"), (SCORE, "rescore, write (9, 10)"), (WAIT, "wait"))
    fig.legend([Rectangle((0, 0), 1, 1, fc=c, ec="none") for c, _ in key], [q for _, q in key], loc="lower center", ncol=5, frameon=False, fontsize=6.6, handlelength=1.4, handleheight=1.1, columnspacing=2.2, bbox_to_anchor=(.5, .0))
    return fig


if __name__ == "__main__":
    for title, (head, rows) in tables().items():
        print(f"\n## {title}\n\n| " + " | ".join(head) + " |\n|" + "---|" * len(head)); [print("| " + " | ".join(r) + " |") for r in rows]
    print("\n## Numbers in the text\n"); [print(f"- {k}: {v}") for k, v in numbers().items()]
    if "--plot" in sys.argv:
        out = sys.argv[sys.argv.index("--plot") + 1]; os.makedirs(out, exist_ok=True)
        for name, fig in (("Figure-2", figure2()), ("Figure-3", figure3())): [fig.savefig(os.path.join(out, f"{name}.{e}"), dpi=300) for e in ("pdf", "png")]
