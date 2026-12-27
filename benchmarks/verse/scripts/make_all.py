#!/usr/bin/env python3
"""Makes all tables, numbers, and figures of the note from the raw records.

  python3 make_all.py                                 from ../raw into ../tables, ../results.md, and ../figures
  python3 make_all.py --raw FOLDER [FOLDER...]        from your own records (run_benchmarks.py, run_search.py) into FOLDER-results;
                                                      with several folders, their searches are put together, for example ../raw FOLDER
Options: --out FOLDER (other place for the results), --no-figures (needs no matplotlib), --check (compares new tables with the included ones)"""
import argparse, filecmp, os, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import make_tables
from report import Report


def make(raw, out, figures=True, published=True):
    problems = make_tables.make(raw, os.path.join(out, "tables")); report = Report(os.path.join(out, "tables"))
    if problems: sys.exit("results.tsv does not agree with the files of the searches:\n" + "\n".join(problems))
    head = "# Tables and numbers\n\n" + ("Made by scripts/make_all.py from raw/. The numbers of the tables and names of the figures are those of the note and its Supporting Information." if published else "Made by scripts/make_all.py.") + "\n\n"
    with open(os.path.join(out, "results.md"), "w", encoding="utf-8") as f: f.write(head + report.markdown(published))
    print(f"{len(os.listdir(os.path.join(out, 'tables')))} tables of measurements in {os.path.join(out, 'tables')}, tables and numbers of the text in {os.path.join(out, 'results.md')}")
    if figures:
        try: import matplotlib
        except ImportError: sys.exit("No figures: this Python has no matplotlib. Use env/bin/python (quick start in README.md) or --no-figures")
        import figures as draw
        print(f"{', '.join(draw.draw(os.path.join(out, 'tables'), os.path.join(out, 'figures')))} in {os.path.join(out, 'figures')}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", nargs="+"); p.add_argument("--out"); p.add_argument("--no-figures", action="store_true"); p.add_argument("--check", action="store_true"); a = p.parse_args()
    if a.check:
        with tempfile.TemporaryDirectory() as t:
            make([os.path.join(ROOT, "raw")], t, False); names = ["results.md"] + sorted("tables/" + n for n in set(os.listdir(os.path.join(ROOT, "tables"))) | set(os.listdir(os.path.join(t, "tables"))))
            other = [n for n in names if not all(os.path.exists(os.path.join(d, n)) for d in (ROOT, t)) or not filecmp.cmp(os.path.join(ROOT, n), os.path.join(t, n), False)]
        print(f"{len(names) - len(other)} of {len(names)} files are the same as the included ones", *other, sep="\n"); return bool(other)
    raw = a.raw or [os.path.join(ROOT, "raw")]; make([os.path.normpath(r) for r in raw], a.out or (os.path.normpath(a.raw[-1]) + "-results" if a.raw else ROOT), not a.no_figures, not a.raw); return 0


if __name__ == "__main__": sys.exit(main())
