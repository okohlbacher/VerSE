#!/usr/bin/env python3
"""Draws Figures 1 to 3 and the TOC graphic of the note from ../tables (PDF, SVG, and PNG). Called by make_all.py. Needs matplotlib.

  python3 figures.py TABLES FOLDER"""
import os, sys
from collections import defaultdict
from statistics import mean

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from report import RUNS, Report

INK, MUTE, GRID = "#1c1c1c", "#555555", "#e3e3e3"
CPU, GPU = "#257de0", "#f47230"
READ, PREPARE, SCORE, WAIT = "#a9cdf5", "#5b9fe8", "#1a4f92", "#dcdcdc"
STYLE = {"H200": ("#009e7f", "o"), "H100": ("#c2185b", "s"), "A100": ("#6d4fd0", "D"), "A30": ("#b8860b", "^"), "M3 Ultra": ("#257de0", "v"), "RTX 5070": ("#5b6b00", "P")}
MORE = [("#1c1c1c", "X"), ("#8a4b08", "h"), ("#0b7285", "<"), ("#a61e4d", ">")]        # other machines
WINDOW = 30, 35                                  # section of Figure 3c, in s
PNG_DPI = 600


def pyplot():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    known = {f.name for f in font_manager.fontManager.ttflist}      # the figures of the note use Arial; Liberation Sans has the same widths
    plt.rcParams.update({"font.family": [f for f in ("Arial", "Liberation Sans", "DejaVu Sans") if f in known], "font.size": 7, "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "verse", "axes.linewidth": .5,
                         "xtick.major.width": .5, "ytick.major.width": .5, "xtick.major.size": 2.5, "ytick.major.size": 0})
    return plt


def bare(ax):
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#999999")


def figure1():
    """Path of the spectra through VerSE: a drawing without measurements"""
    from matplotlib.patches import FancyBboxPatch, Rectangle
    plt = pyplot(); CPU, GPU, FILE = ("#e3eefc", "#257de0"), ("#fde8dc", "#f47230"), ("#f3f3f3", "#8a8a8a"); PREP, POST = PREPARE, SCORE
    W, H = 7.0, 3.98
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    bw, gap = 1.0, .16; X = [.1 + i * (bw + gap) for i in range(6)]
    def t(x, y, s, size=6.2, weight="normal", color=INK, ha="center", va="center", **k): ax.text(x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va, linespacing=1.12, **k)
    def rect(x, y, w, h, fc, ec, lw=.9, r=.05, ls="-", z=2): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
    def box(x, y, title, sub, c, h=.56, w=bw):
        rect(x, y, w, h, c[0], c[1]); n = sub.count("\n") + 1 if sub else 0
        t(x + w / 2, y + h - .115 if n else y + h / 2, title, 7, "bold", zorder=3)
        if n: t(x + w / 2, y + (h - .19) / 2 + .015, sub, 6.1, color="#333333", zorder=3)
    def arrow(*p, ls="-"):
        ax.plot([a for a, _ in p[:-1]] + [p[-1][0]], [b for _, b in p[:-1]] + [p[-1][1]], color="#444444", lw=.9, ls=ls, zorder=1.5, solid_capstyle="butt")
        ax.annotate("", p[-1], p[-2], arrowprops=dict(arrowstyle="-|>", color="#444444", lw=0, mutation_scale=7, shrinkA=0, shrinkB=0), zorder=4)
    def waiting(x, y, s):                      # a buffer: runs that wait
        for k in range(3): ax.add_patch(Rectangle((x - .13 + .05 * k, y + .015 * k), .1, .1, fc="white", ec=MUTE, lw=.6, zorder=3 - .1 * k))
        t(x + .12, y + .065, s, 6.1, color=MUTE, ha="left")
    # bands
    y1, y2, y3 = 3.02, 1.60, .44
    ax.add_patch(Rectangle((.03, 2.66), W - .06, 1.27, fc="#f4f8fe", ec="none", zorder=0)); t(.1, 3.81, "CPU: before the GPU", 7.2, "bold", "#1b5fae", "left")
    ax.add_patch(Rectangle((X[2] - .07, 1.47), W - .03 - X[2] + .07, 1.13, fc="#fff5ef", ec="none", zorder=0)); t(X[2], 2.47, "GPU: batches of several runs", 7.2, "bold", "#b84a10", "left")
    ax.add_patch(Rectangle((X[2] - .07, .30), W - .03 - X[2] + .07, 1.11, fc="#f4f8fe", ec="none", zorder=0)); t(X[2] + bw / 2 + .1, 1.24, "CPU: after the GPU", 7.2, "bold", "#1b5fae", "left")
    # row 1
    box(X[0], y1, "Spectra files", "mzML, mzPeak,\n.raw, .d", FILE)
    box(X[1], y1, "1  Read", "up to 10 runs at a time,\nahead of the search", CPU)
    box(X[2], y1, "2  Prepare", "deisotope,\nfilter peaks", CPU)
    box(X[3], y1, "3  Calibrate", "10% of the spectra\nthrough steps 4–8", CPU)
    box(X[4], y1, "4  Make batches", "up to 2,048 spectra\nof one run", CPU)
    for i in range(4): arrow((X[i] + bw, y1 + .28), (X[i + 1], y1 + .28))
    waiting(X[1] + bw - .32, 2.76, "up to 40 runs, read or waiting"); waiting(X[3] + .3, 2.76, "up to 6 runs, in steps 2–3\nor waiting")
    # once per search
    rect(X[5] - .07, 1.52, bw + .12, 2.38, "none", MUTE, .7, .05, (0, (4, 2.5)), 1); t(X[5] + bw / 2, 3.785, "Once per search\nor database part", 5.9, "bold", MUTE)
    box(X[5], 3.46, "Protein database", "", FILE, .22); box(X[5], 2.76, "Peptides", "add decoys, digest,\nmodify, sort by mass", CPU, .56)
    box(X[5], y2, "Fragment index", "fragments of all\npeptides, stays in GPU\nmemory for all runs", GPU, .68)
    arrow((X[5] + bw / 2, 3.46), (X[5] + bw / 2, 3.32)); arrow((X[5] + bw / 2, 2.76), (X[5] + bw / 2, y2 + .68))
    # GPU
    sx = X[4] + .06
    for k, a in enumerate("AABBCCDD"):
        ax.add_patch(Rectangle((sx + k * .112, 2.33), .098, .13, fc="white", ec=GPU[1], lw=.7, zorder=3)); t(sx + k * .112 + .049, 2.392, a, 5.4, zorder=4)
    t(sx - .06, 2.392, "2–8 batches at a time", 6.1, color=MUTE, ha="right")
    arrow((X[4] + bw / 2, y1), (X[4] + bw / 2, 2.46)); arrow((X[4] + bw / 2, 2.33), (X[4] + bw / 2, y2 + .56))
    box(X[4], y2, "5  Count", "shared fragments of\nall peptides within the\nprecursor tolerance", GPU, .56)
    box(X[3], y2, "6  Select", "50 best peptides\nper spectrum", GPU); box(X[2], y2, "7  Score", "preliminary score of\nthe 50 candidates", GPU)
    arrow((X[5], y2 + .28), (X[4] + bw, y2 + .28)); arrow((X[4], y2 + .28), (X[3] + bw, y2 + .28)); arrow((X[3], y2 + .28), (X[2] + bw, y2 + .28))
    # row 3
    arrow((X[2] + bw / 2, y2), (X[2] + bw / 2, y3 + .56))
    box(X[2], y3, "8  Native score", "of all candidates that\ncan be among the best", CPU); box(X[3], y3, "9  Rescore", "features, proteins,\nPercolator, FDR", CPU)
    box(X[4], y3, "10  Write", "up to 2 runs\nat a time", CPU); box(X[5], y3, "Results", "idXML,\none file per run", FILE)
    for i in (2, 3, 4): arrow((X[i] + bw, y3 + .28), (X[i + 1], y3 + .28))
    # inset: runs overlap
    x0, x1 = .1, X[2] - .17; rect(x0 - .02, .30, x1 - x0 + .02, 2.30, "white", "#bdbdbd", .7, .04, "-", 1)
    t(x0 + .06, 2.47, "Several runs at the same time", 6.6, "bold", ha="left")
    rows = [("A", 0, .30, .28, .30, .55), ("B", .06, .36, .28, .34, .50), ("C", .12, .42, .30, .36, .46), ("D", .20, .52, .30, .34, .42), ("E", .42, .50, .30, .32, .30), ("F", .55, .56, .28, .28, .22)]
    k = 1.0; bx = x0 + .22
    for i, (n, s, r, p, g, f) in enumerate(rows):
        y = 2.20 - i * .185; x = bx + s * k; t(x0 + .11, y + .055, n, 6)
        for j, (w, c) in enumerate(((r, READ), (p, PREP), (g, None), (f, POST))):
            w *= .92
            if x + w > x1 - .05: w = max(0, x1 - .05 - x)
            if c: ax.add_patch(Rectangle((x, y), max(0, w - .015), .11, fc=c, ec="none", zorder=3))
            else:
                m = 5
                for q in range(m): ax.add_patch(Rectangle((x + q * w / m, y), w / m - .014, .11, fc=GPU[1], ec="none", zorder=3))
            x += w
    ax.annotate("", (x1 - .05, 1.13), (bx, 1.13), arrowprops=dict(arrowstyle="-|>", color=MUTE, lw=.6, mutation_scale=6, shrinkA=0, shrinkB=0)); t(x1 - .05, 1.06, "time", 6.1, color=MUTE, ha="right")
    for i, (c, s) in enumerate(((READ, "read (1)"), (PREP, "prepare, calibrate (2, 3)"), (GPU[1], "batches, native score (4–8)"), (POST, "rescore, write (9, 10)"))):
        y = .87 - i * .145; ax.add_patch(Rectangle((x0 + .07, y - .045), .13, .09, fc=c, ec="none")); t(x0 + .27, y, s, 6.1, ha="left")
    # key
    x = X[2]
    for c, s, w in ((CPU, "CPU", .5), (GPU, "GPU", .5), (FILE, "files", .5)): rect(x, .10, .16, .11, c[0], c[1], .8, .02); t(x + .21, .155, s, 6, ha="left"); x += w
    for q in range(3): ax.add_patch(Rectangle((x + .05 * q, .10 + .012 * q), .09, .09, fc="white", ec=MUTE, lw=.6, zorder=3 - .1 * q))
    t(x + .25, .155, "runs in progress or waiting for the next step", 6, ha="left"); return fig


def figure2(report):
    """Speedup by number of runs"""
    machines, speedup = report.machines, report.speedup; shown = [m for m in report.measured if any(speedup(m, i, n, c) for i in ("mzPeak", "mzML") for n in RUNS for c in ("true", "false"))]; style = dict(zip([m for m in shown if m not in STYLE], MORE * len(shown))) | STYLE
    plt = pyplot(); fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75), sharey=True)
    fig.subplots_adjust(left=.062, right=.985, top=.90, bottom=.145, wspace=.05)
    top = max([80] + [10 * (int(x / 10) + 1) for m in shown for i in ("mzPeak", "mzML") for n in RUNS for c in ("true", "false") if (x := speedup(m, i, n, c))])
    for ax, cal, title in zip(axes, ("true", "false"), ("a   With mass calibration", "b   Without mass calibration")):
        ax.set_xscale("log"); ax.set_xlim(.85, 1050); ax.set_ylim(0, top); ax.set_xticks(RUNS); ax.set_xticklabels(map(str, RUNS)); ax.minorticks_off()
        ax.grid(axis="y", color=GRID, lw=.5); ax.set_axisbelow(True); bare(ax); ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Number of runs in one search"); ax.text(0, 1.045, title, transform=ax.transAxes, fontsize=7.5, fontweight="bold", color=INK)
        labels = []
        for m in shown:
            color, mark = style[m]
            line = [(n, x) for n in RUNS if (x := speedup(m, "mzPeak", n, cal))]
            if line:
                ax.plot(*zip(*line), color=color, lw=1.4, marker=mark, ms=4.6, mec="white", mew=.6, zorder=3, clip_on=False); labels.append((line[-1][1], line[-1][0], m + (f" ({machines[m]['threads']} threads)" if len(line) == 1 else ""), len(line) == 1))
            if (x := speedup(m, "mzML", 353, cal)) and not speedup(m, "mzPeak", 353, cal):   # mzML only where mzPeak was not measured
                ax.plot(353, x, color=color, lw=0, marker=mark, ms=5, mfc="white", mec=color, mew=1.2, zorder=3); labels.append((x, 353, m + " (mzML)", True))
        last = defaultdict(lambda: -99)          # labels at the same number of runs must not overlap
        for x, n, name, left in sorted(labels):   # single points: label on the left
            y = max(x, last[n] + top * .05)
            if not left: last[n] = y
            ax.annotate(f"{name}: {x:.0f}×", (n, x), (n / 1.18, x) if left else (n * 1.18, y), textcoords="data", fontsize=6.6, color=INK, va="center", ha="right" if left else "left", zorder=4, bbox=dict(fc="white", ec="none", pad=.5))
    axes[0].set_ylabel("Speedup over ProSE"); return fig


def figure3(report, a=WINDOW[0], b=WINDOW[1]):
    """Load of a machine over time, and the steps of the runs between a and b seconds"""
    plt = pyplot(); profile = report.profile; from matplotlib.patches import Rectangle
    fig = plt.figure(figsize=(7.0, 2.95)); gs = fig.add_gridspec(2, 2, left=.05, right=.985, top=.925, bottom=.205, wspace=.075, hspace=.42, width_ratios=[1, 1.05])
    load = report.load; x = [float(r["time_s"]) + .05 for r in load]; end = profile["log_end_s"]; cores = int(report.machines[report.log_machine]["threads"])
    smooth = lambda v: [mean(v[max(0, i - 1):i + 2]) for i in range(len(v))]
    for k, (column, top, ticks, color, title, unit) in enumerate((("busy_cpu_cores", cores, range(0, cores + 1, max(1, cores // 4)), CPU, f"a   Busy CPU cores (of {cores})", ""), ("gpu_percent", 100, [0, 50, 100], GPU, "b   GPU: share of time in which it computes", "%"))):
        ax = fig.add_subplot(gs[k, 0]); ax.fill_between(x, 0, [min(v, top) for v in smooth([float(r[column]) for r in load])], color=color, lw=0, alpha=.85)
        ax.set_xlim(0, end); ax.set_ylim(0, top); ax.set_yticks(ticks); ax.set_yticklabels([f"{v}{unit}" for v in ticks]); ax.grid(axis="y", color="white", lw=.4, alpha=.6); bare(ax)
        ax.text(0, 1.06, title, transform=ax.transAxes, fontsize=7.2, fontweight="bold"); ax.axvspan(a, b, fc="none", ec=INK, lw=.7); ax.set_xticks(range(0, int(end) + 1, 10)); ax.set_xlabel("Time (s)" if k else "", labelpad=1)
        for q in ("log_search_start_s", "log_search_end_s"): ax.axvline(profile[q], color=MUTE, lw=.6, ls=(0, (3, 2)))
    ax = fig.add_subplot(gs[:, 1])
    if end < b: a, b = int(end / 2), int(end / 2) + max(1, min(b - a, int(end / 4)))      # short searches
    runs = [{k: float(v) if v else None for k, v in r.items()} for r in report.steps]      # None: step left out, for example without mass calibration
    runs = [r for r in runs if None not in (r["read_start"], r["score_end"], r["write_start"], r["write_end"]) and r["read_start"] < b and r["write_end"] > a and (r["score_end"] > a or a < r["write_start"] < b)]   # without those that only wait for the writers
    shown = runs[::3 if len(runs) > 30 else 1]
    def bar(row, start, stop, color):
        if start is None or stop is None: return
        start, stop = max(a, start), min(b, stop)
        if stop > start: ax.add_patch(Rectangle((start, row + .14), stop - start, .72, fc=color, ec="none"))
    for k, r in enumerate(shown):
        bar(k, r["read_start"], r["write_end"], WAIT); bar(k, r["read_start"], r["read_end"], READ); bar(k, r["prepare_start"], r["prepare_end"], PREPARE)
        bar(k, r["calibrate_start"], r["calibrate_end"], PREPARE)
        bar(k, r["batches_start"], r["batches_end"], GPU); bar(k, r["batches_end"], r["score_end"], SCORE); bar(k, r["write_start"], r["write_end"], SCORE)
        bar(k, r["percolator_wait"], r["percolator_start"], WAIT)
    ax.set_xlim(a, b); ax.set_ylim(len(shown), 0); ax.set_yticks([]); bare(ax); ax.set_xticks(range(a, b + 1)); ax.set_xlabel("Time (s)", labelpad=1)
    ax.text(0, 1.024, f"c   Steps of the runs between {a} and {b} s ({len(shown)} of {len(runs)} runs shown)", transform=ax.transAxes, fontsize=7.2, fontweight="bold")
    key = ((READ, "read (step 1)"), (PREPARE, "prepare, calibrate (2, 3)"), (GPU, "batches, native score (4–8)"), (SCORE, "last native scores, rescore, write (8–10)"), (WAIT, "wait"))
    fig.legend([Rectangle((0, 0), 1, 1, fc=c, ec="none") for c, _ in key], [q for _, q in key], loc="lower center", ncol=5, frameon=False, fontsize=6.6, handlelength=1.4, handleheight=1.1, columnspacing=2.2, bbox_to_anchor=(.5, .0))
    return fig


def toc(report):
    """TOC graphic: the search of all 353 runs with mass calibration on the H200 machine"""
    from matplotlib.patches import Rectangle
    plt = pyplot(); cpu_s, gpu_s = (report.t("H200", "mzPeak", 353, "true", p) for p in ("ProSE", "VerSE"))
    label = f"353 immunopeptidomics runs, {report.machines['H200']['threads']} CPU threads, one NVIDIA H200,\nmass calibration, cached input"
    fig = plt.figure(figsize=(3.25, 1.75)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 3.25); ax.set_ylim(0, 1.75); ax.axis("off")
    ax.text(.12, 1.56, "VerSE: VERy fast peptide Search Engine", fontsize=8.6, fontweight="bold", va="center")
    ax.text(.12, 1.31, label, fontsize=6.4, color=MUTE, va="center", linespacing=1.25)
    w = 2.3
    for y, s, c, n, v in ((.79, cpu_s, CPU, "ProSE", f"{cpu_s / 60:.0f} min"), (.36, gpu_s, GPU, "VerSE", f"{gpu_s:.0f} s")):
        ax.text(.12, y + .29, n, fontsize=7.2, va="center"); ax.add_patch(Rectangle((.12, y), w * s / cpu_s, .2, fc=c, ec="none")); ax.text(.12 + w * s / cpu_s + .06, y + .1, v, fontsize=9, fontweight="bold", va="center")
    ax.text(.12, .15, "All compared result files identical", fontsize=6.6, color=MUTE, va="center"); return fig


def draw(tables, folder):
    """Draws every figure whose measurements are in the tables; returns their names"""
    report = Report(tables); os.makedirs(folder, exist_ok=True); done = []
    has = lambda *key: report.t(*key) is not None
    figures = [("Figure-1", lambda: figure1(), True), ("Figure-2", lambda: figure2(report), any(report.speedup(m, i, n, c) for m in report.measured for i in ("mzPeak", "mzML") for n in RUNS for c in ("true", "false"))),
               ("Figure-3", lambda: figure3(report), bool(report.load)), ("TOC-graphic", lambda: toc(report), has("H200", "mzPeak", 353, "true", "ProSE") and has("H200", "mzPeak", 353, "true", "VerSE"))]
    for name, figure, possible in figures:
        if not possible: continue
        fig = figure(); done.append(name)
        for kind, metadata in (("pdf", {"CreationDate": None}), ("svg", {"Date": None}), ("png", {})): fig.savefig(os.path.join(folder, f"{name}.{kind}"), dpi=PNG_DPI, metadata=metadata)     # files without a date
        pyplot().close(fig)
    return done


if __name__ == "__main__":
    if len(sys.argv) != 3: sys.exit(__doc__)
    print("drawn:", ", ".join(draw(sys.argv[1], sys.argv[2])))
