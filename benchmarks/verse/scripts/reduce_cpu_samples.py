#!/usr/bin/env python3
"""Share of the CPU samples by function, from a recording of NVIDIA Nsight Systems with call stacks (--backtrace=dwarf); writes the format of ../raw/cpu-samples.

  nsys export --type sqlite -q true -o samples.sqlite samples.nsys-rep
  python3 reduce_cpu_samples.py samples.sqlite [NOTE] > cpu-samples.txt      NOTE: first line of the output

Samples with fewer than three frames have no usable stack and are left out. Time in libraries (libc, libstdc++, Arrow, kernel) is added to the function of
OpenMS, mzPeak, or Percolator that called them."""
import collections, functools, re, sqlite3, sys

OWN = re.compile(r"OpenMS|ercolator|mzpeak|MzPeak")


def main(path):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True); text = dict(db.execute("select id, value from StringIds")); total = 0
    kinds, own, inclusive, caused, others = (collections.Counter() for _ in range(5))

    @functools.lru_cache(None)
    def short(i):                             # without template arguments and parameters
        name = re.sub(r"\[clone[^\]]*\]", "", text.get(i, "?").replace("(anonymous namespace)::", "")); depth, out = 0, ""
        for c in name:
            if c in "<(": depth += 1
            elif c in ">)": depth = max(0, depth - 1)
            elif not depth: out += c
        return re.sub(r"\s+", " ", out).strip()[-70:]

    def add(frames):
        nonlocal total
        if len(frames) < 3: return
        total += 1; names = [short(s) for s, _, _ in frames]; module = text.get(frames[0][1], "?").split("/")[-1]; mine = [i for i, f in enumerate(frames) if OWN.search(text.get(f[0], ""))]
        kind = ("kernel" if frames[0][2] else "alloc" if any("operator new" in x for x in names[:6]) else "free" if any("operator delete" in x for x in names[:6])
                else module.split(".so")[0] if not mine or mine[0] > 0 else "own code")
        kinds[kind] += 1
        if not mine: others[f"{kind} | {module} | " + " < ".join(names[1:5])[:150]] += 1; return
        chain = [names[i] for i in mine]; own[chain[0] + "  [self + libraries]"] += 1
        if kind != "own code": caused[f"{kind} | " + " < ".join(dict.fromkeys(chain))[:190]] += 1
        for x in set(chain): inclusive[x] += 1

    sample, frames = None, []
    for i, symbol, module, kernel in db.execute("select id, symbol, module, coalesce(kernelMode, 0) from SAMPLING_CALLCHAINS order by id, stackDepth"):
        if i != sample: add(frames); sample, frames = i, []
        frames.append((symbol, module, kernel))
    add(frames); print(total, "samples with a stack")
    for title, counter, n in (("kind of the innermost frame", kinds, 20), ("own function with the libraries it calls directly", own, 60), ("inclusive", inclusive, 90),
                              ("library time by the own functions that cause it", caused, 90), ("no own frame", others, 25)):
        print("==", title)
        for name, k in counter.most_common(n): print(f"{100 * k / total:6.2f}  {name}")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3): sys.exit(__doc__)
    if len(sys.argv) == 3: print("#", sys.argv[2])
    main(sys.argv[1])
