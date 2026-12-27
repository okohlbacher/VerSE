#!/usr/bin/env python3
"""Work of the GPU and CPU samples by step of one search, from a recording of NVIDIA Nsight Systems; writes the format of ../raw/h200-gpu-trace.

  nsys export --type sqlite -q true -o trace.sqlite trace.nsys-rep
  python3 reduce_gpu_trace.py trace.sqlite [NOTE] > gpu-trace.txt      NOTE: first line of the output, for example the machine and the search

The recording (see ../REPRODUCE.md) contains the kernels on the GPU and one CPU sample per thread every 16 ms. The search phase lasts from the first to the
last kernel that runs more than 1000 times. The assignment to steps goes by function names in the call stack; the first matching line of STEPS decides."""
import collections, re, sqlite3, sys

STEPS = [("wait", r"gomp_(team_|thread_|mutex|sem|barrier)|do_spin|do_wait|futex|sched_yield|pthread_(cond|mutex)|__lll_lock"),     # innermost function only
         ("percolator", r"[Pp]ercolator|CrossValidation|SVM|l2_svm|ssl|Rescor|rescor|annotatePin|PinFeat|PSMDescription|Normalizer"),
         ("protein mapping", r"PeptideIndexing|AhoCorasick|buildProteinMapping|ProteinMapping|ACTrie|ACSpawn|mapPeptides"),
         ("ion priors", r"annotateIonPriors|IonPrior"),
         ("peak annotation", r"annotateFragmentPeaks|collectRunStatistics|postProcessHits|FalseDiscoveryRate|applyRescoredPsmFDR|tdcQValues|PreFdr|bestRescored|keepTopHits|updateFinalStats|RunStat"),
         ("ion priors", r"FragmentIonLikelihoodModel|localPeakDensities|localFragmentEvidence|PeakIntensityPredictor"),
         ("scoring", r"leanIonSeries|Residue::|ResidueDB|AASequence|scoreSpectra|scoreCand|HyperScore|TheoreticalSpectrumGenerator|PostScor|scoreOne"),
         ("preprocess", r"preprocess|filterLocalPeaks|Deisotop|Normalizer|NLargest|WindowMower"),
         ("read", r"MzPeak|parquet|arrow|loadMS2Spectra|ZSTD|MzML"), ("write idXML", r"IdXML|storeIdent|XMLHandler"),
         ("index, GPU host", r"FragmentIndex|Gpu|cuda|CUDA|cuEvent|nvidia"), ("free memory", r"release|~|_M_destroy|clear|_int_free|munmap"),
         ("results, sorting", r"PeptideHit|PeptideIdent|MetaInfo|DataValue|ProteinIdent|introsort|merge_sort|__move_merge"), ("system, libc", r"^0x|kernel|libc")]
STEPS = [(name, re.compile(pattern)) for name, pattern in STEPS]
OWN = re.compile(r"OpenMS::|percolator|arrow|parquet|zstd|mzpeak", re.I)


def short(name): return re.sub(r"\(.*", "", re.sub(r"<.*?>", "", name.replace("(anonymous namespace)::", "")))[-80:]


def busy(intervals):
    total, last = 0, 0
    for a, b in sorted(intervals):
        if b > last: total += b - max(a, last); last = b
    return total


def step(names):
    if STEPS[0][1].search(names[0]): return "wait"
    return next((n for n, p in STEPS[1:] if any(p.search(x) for x in names)), "other")


def stacks(db):
    """(sample, [functions, innermost first])"""
    sample, frames = None, []
    for i, symbol in db.execute("select id, symbol from SAMPLING_CALLCHAINS order by id, stackDepth"):
        if i != sample:
            if frames: yield sample, frames
            sample, frames = i, []
        frames.append(symbol)
    if frames: yield sample, frames


def main(path):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True); text = dict(db.execute("select id, value from StringIds"))
    kernels = [(a, b, text[n]) for a, b, n in db.execute("select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start")]
    time, calls, first, last = collections.Counter(), collections.Counter(), {}, {}
    for a, b, n in kernels: time[n] += b - a; calls[n] += 1; first.setdefault(n, a); last[n] = b
    print("kernels (name, s, calls, first s, last s)")
    for n, t in time.most_common(25): print(f"  {n:40} {t / 1e9:8.2f} {calls[n]:8d} {first[n] / 1e9:8.2f} {last[n] / 1e9:8.2f}")
    search = [n for n in time if calls[n] > 1000] or list(time); a0, a1 = min(first[n] for n in search), max(last[n] for n in search)
    samples = dict(db.execute("select id, start from COMPOSITE_EVENTS")); begin, end = min(samples.values(), default=0), max(max(samples.values(), default=0), a1)
    in_all, in_search = busy([k[:2] for k in kernels]) / 1e9, busy([k[:2] for k in kernels if k[0] >= a0]) / 1e9; length = (a1 - a0) / 1e9
    print(f"wall (samples) {(end - begin) / 1e9:.2f} s; search phase {(a0 - begin) / 1e9:.2f} to {(a1 - begin) / 1e9:.2f} s = {length:.2f} s, after it {(end - a1) / 1e9:.2f} s; "
          f"GPU busy {in_all:.2f} s in all, {in_search:.2f} s in the search phase = {100 * in_search / length:.0f} %")
    gaps, stop = [], None
    for a, b, _ in kernels:
        if a < a0: continue
        if stop and a - stop > 5e7: gaps.append((a - stop) / 1e9)
        stop = max(stop or 0, b)
    print(f"gaps without a kernel > 0.05 s in the search phase: {len(gaps)}, {sum(gaps):.2f} s, longest {max(gaps, default=0):.2f} s")
    for kind, n, size, t in db.execute("select copyKind, count(*), sum(bytes) / 1e9, sum(end - start) / 1e9 from CUPTI_ACTIVITY_KIND_MEMCPY group by copyKind"):
        print(f"copy kind {kind}: {n} copies, {size:.2f} GB, {t:.2f} s")       # 1: to the GPU, 2: from the GPU
    count, functions = collections.Counter(), collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    for i, frames in stacks(db):
        if i not in samples: continue
        phase = "start" if samples[i] < a0 else "search" if samples[i] <= a1 else "end"; names = [text.get(x, "?") for x in frames]
        count[phase] += 1; functions[phase][step(names)][next((short(x) for x in names if OWN.search(x)), "- " + short(names[0]))] += 1
    for phase in ("start", "search", "end"):
        n = count[phase] or 1; print(f"== {phase}: {n} samples = {n * .016:.0f} CPU s at one per 16 ms")
        for name, m in sorted(functions[phase].items(), key=lambda x: -sum(x[1].values())):
            print(f" {100 * sum(m.values()) / n:5.1f} %  {name}")
            for function, k in m.most_common(12 if phase == "search" else 4):
                if k / n > .003: print(f"        {100 * k / n:5.2f}  {function}")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3): sys.exit(__doc__)
    if len(sys.argv) == 3: print("#", sys.argv[2])
    main(sys.argv[1])
