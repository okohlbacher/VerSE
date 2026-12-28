#!/usr/bin/env python3
# Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
# SPDX-License-Identifier: BSD-3-Clause
"""Reads what the thread sanitizer reported in the tests (weekly, .github/workflows/verse-weekly.yml) and fails unless all of it is known
to be false.

  check_races.py FILE...     (log_path of the sanitizer, which runs with exitcode=0 for this)
"""
import collections
import pathlib
import re
import sys

# An access by a thread of the parallel mode of libstdc++, in its own code (not in a function of OpenMS that it calls: that can be a real one)
PARALLEL_MODE = (r"^  (?:Previous )?(?:atomic )?(?:write|read) of size [^\n]*\n(?:    #\d+ [^\n]*/include/c\+\+/[^\n]*\n)*?"
                 r"    #\d+ [^\n]*\b__gnu_parallel::")

FALSE_REPORTS = (
    ("the captured variables of two tasks, one after the other in memory that the OpenMP runtime reuses",
     r"Location is heap block [^\n]*\n    #0 malloc [^\n]*\n    #1 [^\n]*libomp\.so"),
    ("the parallel mode of libstdc++: its threads write equal values, and read one element more than they use",
     PARALLEL_MODE + r"[\s\S]*?" + PARALLEL_MODE),
    ("an exception of a library that is not instrumented (Arrow) went through a function of the sanitizer",
     r"ThreadSanitizer: thread [^\n]* finished with ignores enabled"),
)


def main(files):
    known, unknown = collections.Counter(), {}
    for file in files:
        text = pathlib.Path(file).read_text(encoding="utf-8", errors="replace")
        for report in re.split(r"^={18}\n|^ThreadSanitizer: reported \d+ warnings\n", text, flags=re.M):
            if "ThreadSanitizer" not in report:
                continue
            why = next((why for why, pattern in FALSE_REPORTS if re.search(pattern, report, re.M | re.I)), None)
            if why:
                known[why] += 1
            else:
                summary = re.search(r"^SUMMARY: .*", report, re.M)
                unknown.setdefault(summary.group() if summary else report, report)
    for why, number in known.items():
        print(f"{number} false reports: {why}")
    for report in unknown.values():
        print("=" * 18 + "\n" + report)
    print(f"{len(unknown)} places with a report that is not known to be false")
    return 1 if unknown else 0


if __name__ == "__main__":
    sys.exit(main(file for file in sys.argv[1:] if pathlib.Path(file).exists()))
