#!/usr/bin/env python3
# Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
# SPDX-License-Identifier: BSD-3-Clause
"""The coverage gate of VerSE (weekly, .github/workflows/verse-weekly.yml): Linux, no GPU back end, the class tests and tool tests of VerSE.

  check_coverage.py BUILD PROFILES [--raise]     (after the tests: the folders of the build and of their *.profraw files)

It writes PROFILES/coverage.lcov, and fails if
- a file is below its floor in coverage-floors.tsv (percent of its lines and of its branches), or has no floor
- a function that no test executes is not in coverage-ledger.tsv (file, name, how many have this name, and the rows of the tests that will
  execute it or a reason: trivial, other platform, driver, guard, size, to delete)
- more than 15 lines of the ledger give a reason instead of a row
--raise lifts the floors to half a point below the present values (after a release; none is lowered).
"""
import collections
import pathlib
import re
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = str(HERE.parents[2]) + "/"
FLOORS = HERE / "coverage-floors.tsv"
LEDGER = HERE / "coverage-ledger.tsv"
SLACK = 0.5
CORE = ("src/topp/VerSE.cpp", "src/openms/source/ANALYSIS/ID/VERSE", "src/openms/include/OpenMS/ANALYSIS/ID/VERSE",
        "src/openms/source/ANALYSIS/ID/FragmentIndex.cpp", "src/openms/include/OpenMS/ANALYSIS/ID/FragmentIndex.h",
        *(f"src/openms/source/ANALYSIS/ID/GPU/{name}.h" for name in ("CandidateScorer", "DeviceClaim", "DevicePlan", "FragmentCounter", "FragmentCounterCommon")))
REASONS = ("trivial", "other platform", "driver", "guard", "size", "to delete")
MAX_REASONS = 15


def plain(name):
    """The name of a function without its arguments, template arguments and namespaces; a lambda or OpenMP region after the function it is in"""
    openmp = "omp_outlined" in name
    name = name.replace("(anonymous namespace)::", "").replace("operator()", "[call]")
    name = re.sub(r"'lambda\d*'|\$_\d+|\{lambda.*?\}", "[lambda]", name)
    for brackets in (r"\([^()]*\)", r"<[^<>]*>"):
        while re.search(brackets, name):
            name = re.sub(brackets, "", name)
    name = re.sub(r"\[abi:\w+\]|\s*\bconst\b|\[clone.*|\.omp_outlined.*", "", name).replace("[lambda]::[call]", "[lambda]")
    name = re.sub(r"\b(OpenMS|Internal)::", "", name)
    name = name.replace("operator ", "operator_").split()[-1]  # (without a return type)
    return name + (" [OpenMP region]" if openmp else "")


def object_maps(reports):
    """Order by mapped source size, independent of execution counts and filesystem order.

    LLVM can discard matching inline definitions from later objects. Keep all
    per-object function records for the ledger, including uncalled functions.
    """
    paths = {ROOT + path for path in CORE}
    directories = tuple(path + "/" for path in paths if pathlib.Path(path).is_dir())
    sizes, functions = {}, {}
    for program, report in reports:
        sizes[program] = 0
        include = False
        for line in report.splitlines():
            kind, _, value = line.partition(":")
            if kind == "SF":
                file = value
                include = file in paths or file.startswith(directories)
            elif include and kind == "LF":
                sizes[program] += int(value)
            elif include and kind == "FN":
                start, name = value.split(",", 1)
                functions.setdefault((file, name), [int(start), 0])
            elif include and kind == "FNDA":
                count, name = value.split(",", 1)
                entry = functions[file, name]
                entry[1] = max(entry[1], int(count))  # copies share a profile
    return sorted(sizes, key=lambda program: (-sizes[program], str(program))), functions


def export(build, profiles):
    """Use LLVM's source summaries. Counting DA/BRDA records directly gives
    different denominators, notably for template instantiations and macros.
    """
    profile, lcov = profiles / "verse.profdata", profiles / "coverage.lcov"
    subprocess.run(["llvm-profdata", "merge", "-sparse", "-o", profile, *sorted(profiles.glob("*.profraw"))], check=True)
    programs = [build / "lib/libOpenMS.so", build / "bin/VerSE", *(build / "src/tests/class_tests/bin").glob("*_test")]
    command = ["llvm-cov", "export", "-format=lcov", "-num-threads=1", f"-instr-profile={profile}"]
    sources = ["-sources", *(ROOT + path for path in CORE)]
    reports = ((p, subprocess.run([*command, p, *sources], stdout=subprocess.PIPE, text=True, check=True).stdout)
               for p in programs)
    ordered, functions = object_maps(reports)
    with open(lcov, "w", encoding="utf-8") as out:
        subprocess.run([*command, ordered[0], *(f"-object={p}" for p in ordered[1:]), *sources], stdout=out, check=True)
    return lcov, functions


def read(lcov, object_functions=None):
    """file -> (percent of lines, percent of branches), and the functions (file, name) that no test executes"""
    percent, functions = {}, {}
    file, values = "", {}
    for line in pathlib.Path(lcov).read_text(encoding="utf-8").splitlines():
        key, _, value = line.rstrip("\n").partition(":")
        if key == "SF":
            file, values = value.removeprefix(ROOT), {}
        elif key == "FN":
            start, mangled = value.split(",", 1)
            functions[(file, mangled)] = [int(start), 0]
        elif key == "FNDA":
            count, mangled = value.split(",", 1)
            functions[(file, mangled)][1] += int(count)
        elif key in ("LF", "LH", "BRF", "BRH"):
            values[key] = int(value)
        elif key == "end_of_record" and values.get("LF"):
            percent[file] = tuple(100.0 * values.get(hit, 0) / values[found] if values.get(found) else 100.0
                                  for found, hit in (("LF", "LH"), ("BRF", "BRH")))
    for (path, name), (start, count) in (object_functions or {}).items():
        entry = functions.setdefault((path.removeprefix(ROOT), name), [start, 0])
        entry[1] = max(entry[1], count)
    # a function is one place in a file: its instances (templates, several programs) count together
    mangled = sorted({name for _, name in functions})
    symbols = [re.sub(r"^.*[:;](?=_Z)", "", name) for name in mangled]  # (the file in front of a local function)
    demangled = subprocess.run(["c++filt"], input="\n".join(symbols), capture_output=True, text=True, check=True).stdout.splitlines()  # (llvm-cxxfilt does not know all lambdas)
    names = dict(zip(mangled, map(plain, demangled)))
    places = collections.defaultdict(int)
    for (file, name), (start, count) in functions.items():
        places[(file, start, names[name])] += count
    return percent, collections.Counter((file, name) for (file, _, name), count in places.items() if count == 0)


def table(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.split("\t") for line in lines if line and not line.startswith("#")]


def main(build, profiles, lift):
    percent, unexecuted = read(*export(pathlib.Path(build), pathlib.Path(profiles)))
    floors = {file: (float(lines), float(branches)) for file, lines, branches in table(FLOORS)} if FLOORS.exists() else {}
    if lift:
        floors = {file: tuple(max(old, round(new - SLACK, 1)) for old, new in zip(floors.get(file, (0.0, 0.0)), values))
                  for file, values in percent.items()}
        FLOORS.write_text("# file, floor of the lines in percent, floor of the branches in percent (check_coverage.py --raise)\n"
                          + "".join(f"{file}\t{lines:.1f}\t{branches:.1f}\n" for file, (lines, branches) in sorted(floors.items())), encoding="utf-8")
    errors = []
    for file, values in sorted(percent.items()):
        print(f"{file}: lines {values[0]:.1f} %, branches {values[1]:.1f} %")
        if file not in floors:
            errors.append(f"{file} has no floor in {FLOORS.name}")
            continue
        for what, value, floor in zip(("lines", "branches"), values, floors[file]):
            if value < floor:
                errors.append(f"{file}: {value:.1f} % of the {what} are executed, the floor is {floor:.1f} %")
    errors += [f"{file} has a floor, but is not in the report" for file in sorted(set(floors) - set(percent))]

    ledger = table(LEDGER)[1:]
    for (file, name), number in sorted(unexecuted.items()):
        listed = sum(int(line[2]) for line in ledger if line[0] == file and f"::{name}".endswith(f"::{line[1]}"))
        if number > listed:
            errors.append(f"no test executes {name} in {file} ({number} functions, {listed} in {LEDGER.name})")
    for file, name, _, why, *_ in ledger:
        if file in percent and not any(file == other and f"::{full}".endswith(f"::{name}") for other, full in unexecuted):
            print(f"{LEDGER.name}: {name} in {file} is executed now")
        if why not in REASONS and not re.fullmatch(r"([A-Z]+(-[A-Z]+)?-\d+[a-z]? ?)+", why):
            errors.append(f"{LEDGER.name}: '{why}' of {name} is neither a list of rows nor one of the reasons ({', '.join(REASONS)})")
    reasons = sum(line[3] in REASONS for line in ledger)
    if reasons > MAX_REASONS:
        errors.append(f"{LEDGER.name}: {reasons} functions with a reason instead of a test, at most {MAX_REASONS} are allowed")
    for error in errors:
        print("ERROR: " + error)
    return 1 if errors else 0


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[3:] not in ([], ["--raise"]):
        sys.exit(__doc__)
    sys.exit(main(*sys.argv[1:3], sys.argv[3:] == ["--raise"]))
