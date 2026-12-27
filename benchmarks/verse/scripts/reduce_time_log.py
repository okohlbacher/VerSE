#!/usr/bin/env python3
"""Load of CPU and GPU over time, and the steps of every run, from the time log of VerSE (Figure 3).

  python3 reduce_time_log.py time-log.tsv.gz    prints the times of the search phase and the mean loads

The time log is written by VerSE with patches/time-log.patch if VERSE_TIME_LOG=FILE is set. Columns: time (s), event, run (from 0; -1: none),
user time and system time of the process (s; -1: not recorded with this event), number of the batch (-1: none) in the last column.
Events of a run: read_in, read_out, prep_in, prep_out, cal_in, cal_out, gpu_out (last batch received), search_out, perc_wait, perc_in, write_in,
write_out. Events of a batch: b_sent, b_back, g_begin, g_done (start and end of its computation, clock of the GPU); cb_...: the same for the
batches of the mass calibration. run_in, run_out: start and end of the program. On Apple Silicon, g_begin and g_done are missing; the load of the
GPU is then the share of time with at least one batch between b_sent and b_back, which also includes waiting."""
import collections, gzip, sys

STEP = .1                                     # width of the time steps in s


def merge(intervals):
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]: out[-1][1] = max(out[-1][1], b)
        else: out.append([a, b])
    return out


def reduce(path):
    """end: end of the program (s); search: start and end of the search phase (first batch sent to last batch received); cpu: busy cores, gpu: load
    in %, both per time step; steps: {run: {event: time}}; first_batch: {run: time}"""
    rows = []
    with (gzip.open if path.endswith(".gz") else open)(path, "rt") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) == 7: rows.append((float(c[0]), c[1], int(c[2]), float(c[3]), float(c[4]), int(c[6])))
    rows.sort(key=lambda r: r[0]); end = next((r[0] for r in rows if r[1] == "run_out"), rows[-1][0])
    runs = {r[2] for r in rows if r[2] >= 0}
    if len(runs) == 1: rows = [(*r[:2], *runs, *r[3:]) for r in rows]      # in a search of one run, its batches are written with run -1
    steps, batches, first_batch = collections.defaultdict(dict), collections.defaultdict(dict), {}
    for t, event, run, _, _, batch in rows:
        if event == "b_sent": first_batch.setdefault(run, t)      # of the search, not of the calibration
        if event.startswith("cb_"): event = event[1:]
        if run >= 0 and batch >= 0 and event[:2] in ("b_", "g_"): batches[batch][event] = t
        elif run >= 0 and event != "tick": steps[run].setdefault(event, t)
    sent = merge((b["b_sent"], b["b_back"]) for b in batches.values() if "b_sent" in b and "b_back" in b)
    computing = merge((b["g_begin"], b["g_done"]) for b in batches.values() if "g_begin" in b and "g_done" in b) or sent
    n = int(end / STEP) + 1; gpu = [0.] * n
    for a, b in computing:
        for i in range(int(a / STEP), min(n, int(b / STEP) + 1)): gpu[i] += 100 * (max(0, min(b, (i + 1) * STEP) - max(a, i * STEP)) / STEP)
    # CPU time of the process at the borders of the time steps, interpolated
    known = [(r[0], r[3] + r[4]) for r in rows if r[3] >= 0]; border, k = [], 0
    for i in range(n + 1):
        x = i * STEP
        while k + 1 < len(known) and known[k + 1][0] < x: k += 1
        if k + 1 >= len(known): border.append(known[-1][1]); continue
        (a, u), (b, v) = known[k], known[k + 1]; border.append(u + (v - u) * (0 if b == a else min(1, max(0, (x - a) / (b - a)))))
    return dict(end=end, search=(sent[0][0], sent[-1][1]) if sent else (0., end), cpu=[(b - a) / STEP for a, b in zip(border, border[1:])], gpu=gpu, steps=steps, first_batch=first_batch)


if __name__ == "__main__":
    if len(sys.argv) != 2: sys.exit(__doc__)
    r = reduce(sys.argv[1]); a, b = r["search"]; i, j = int(a / STEP), int(b / STEP) + 1
    print(f"program {r['end']:.1f} s, search phase {a:.1f} to {b:.1f} s; mean in the search phase: {sum(r['cpu'][i:j]) / (j - i):.0f} busy CPU cores, GPU load {sum(r['gpu'][i:j]) / (j - i):.0f} %")
