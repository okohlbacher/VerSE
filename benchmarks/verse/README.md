# Benchmarks of VerSE

Raw records, scripts, and parameters of the technical note *VerSE: VERy fast peptide Search Engine* and its Supporting Information. VerSE continues ProSE, the peptide search engine of OpenMS, with the same search, options, and results.

- **Make the tables and figures of the note** from the included records: one command, less than one minute (below).
- **Repeat the measurements** on your own computer: [`REPRODUCE.md`](REPRODUCE.md). The scripts write records in the same format, so the same command makes the same tables and figures from them.

## Quick start

Python 3.11 or later (tested with 3.11, 3.12, and 3.15) and matplotlib; nothing is downloaded from the internet apart from matplotlib.

    python3 -m venv env && env/bin/pip install -r requirements.txt
    env/bin/python scripts/make_all.py

This reads `raw/` and writes `tables/`, `results.md`, and `figures/` again. With the matplotlib version in `requirements.txt` and the font Arial, the PNG files are identical to those of the note; other versions or fonts change them slightly. Other calls:

    python3 scripts/make_all.py --no-figures                         # tables and numbers only, needs no matplotlib
    python3 scripts/make_all.py --check                              # makes the tables in a temporary folder and compares them with the included ones
    python3 scripts/rawdata.py raw                                   # compares the table of every benchmark with the files of its searches
    env/bin/python scripts/make_all.py --raw MYRECORDS               # tables and figures from your own measurements, into MYRECORDS-results
    env/bin/python scripts/make_all.py --raw raw MYRECORDS --out OUT # the published and your own measurements together

`env/bin/python` is the Python with matplotlib from the first command; all calls that draw figures need it. On Windows, use `python` instead of `python3` and `env\Scripts\python` instead of `env/bin/python`.

## What is where

| File or folder | Content |
|---|---|
| [`REPRODUCE.md`](REPRODUCE.md) | how to repeat all benchmarks, starting from the public spectra |
| `results.md` | all tables and all numbers quoted in the text |
| `raw/` | raw records of all 362 searches: times, memory, logs, and checksums of the result files; the columns are explained in [`raw/README.md`](raw/README.md) |
| `tables/` | tables of measurements made from `raw/`; the first lines of each file explain it |
| `figures/` | Figures 1 to 3 and the TOC graphic as PDF, PNG, and SVG |
| `scripts/` | all scripts (below) |
| `parameters/` | benchmarks (`benchmarks.json`), options of every search (`searches.json`), settings of Sage and MSFragger, runs and their order (`runs.tsv`), files in PRIDE (`pride_files.tsv`), checksums of the databases, origin of every figure and table (`items.tsv`) |
| `data/` | the human protein database; the other database is in PRIDE |
| `patches/` | time log of VerSE (for Figure 3); the changes with which ProSE was compiled on macOS and on Windows |

## Every figure and table: raw record, script, command

One command makes all of them: `env/bin/python scripts/make_all.py`. `make_tables.py` always comes first (`raw/` to `tables/`); the column Script names the script that then makes the figure or table. The last column is the name of the benchmark for new measurements: `python3 scripts/run_benchmarks.py --only NAME`.

| Item | Content | Raw records (`raw/`) | Tables (`tables/`) | Script (`scripts/`) | Benchmark |
|---|---|---|---|---|---|
| Figure 1 | Path of the spectra through VerSE | none (drawing without measurements) |  | figures.py |  |
| Figure 2 | Speedup by number of runs | h200-hla2, h100-hla2, a100-hla2, a30-hla2, m3ultra-hla2, rtx5070-hla2 | wall_times_hla2, machines | figures.py | hla2 |
| Figure 3 | Load of CPU and GPU, steps of the runs | h100-time-log | load, steps, profiles | reduce_time_log.py, figures.py | time-log |
| TOC graphic | Wall times for 353 runs | h200-hla2 | wall_times_hla2, machines | figures.py | hla2 |
| Table 1 | Wall times, HLA class II runs | h200-hla2, h200-hla2-mzml, h100-hla2, a100-hla2, a30-hla2, m3ultra-hla2, rtx5070-hla2 | wall_times_hla2, machines | report.py | hla2, hla2-mzml |
| Table 2 | Wall times, ocean metaproteomes | h200-ocean16, h200-ocean4 | wall_times_ocean, counts | report.py | ocean-16, ocean-4 |
| Methods S1 | Versions of all programs, input files, command lines, threads, profiles, and timing | sage-bucket-size, cpu-samples, h200-gpu-trace | search_engines, profiles | reduce_gpu_trace.py, reduce_cpu_samples.py | sage-bucket-size, gpu-trace, cpu-samples |
| Table S1 | All wall times for the HLA class II runs on six machines, with and without the GPU | h200-hla2, h200-hla2-mzml, h100-hla2, a100-hla2, a30-hla2, m3ultra-hla2, rtx5070-hla2 | wall_times_hla2 | report.py | hla2, gpu-off, hla2-mzml |
| Table S2 | Comparison of the result files of VerSE with those of ProSE | h200-hla2, h200-hla2-mzml, h100-hla2, a100-hla2, a30-hla2, m3ultra-hla2, rtx5070-hla2, h200-ocean16, h200-ocean4, h100-one-run | result_comparison | compare_results.py, report.py | hla2, gpu-off, hla2-mzml, ocean-16, ocean-4, one-run |
| Table S3 | One timsTOF run with seven search spaces | h100-one-run | wall_times_one_run | report.py | one-run |
| Table S4 | Run times and memory of VerSE, ProSE, Sage, and MSFragger | h200-hla2-mzml, h200-other-engines | wall_times_hla2, search_engines | report.py | hla2-mzml, engines |
| Table S5 | All wall times and memory for the ocean metaproteomes | h200-ocean16, h200-ocean4 | wall_times_ocean, counts | report.py | ocean-16, ocean-4 |
| Table S6 | Input, operations, and output of each step of VerSE | none (description of the program) |  |  |  |
| Table S7 | Time and size of four output formats | h100-output-formats | output_formats | report.py | output-formats |
| Table S8 | ProSE and Sage with different numbers of threads | epyc7543-prose-threads, a30-hla2, a100-hla2, h200-hla2-mzml, h200-other-engines | threads | report.py | threads, hla2, hla2-mzml, engines |
| Table S9 | Five sets of nine ocean metaproteomes searched with ProSE | h200-ocean4 | ocean_sets | report.py | ocean-4 |
| Numbers of the text | All values quoted in the text | all | all | report.py | all |

## Scripts

| Script | Task |
|---|---|
| `make_all.py` | everything from the raw records: calls the next three |
| `make_tables.py`, `report.py`, `figures.py` | `raw/` to `tables/`; tables and numbers of the text; figures |
| `rawdata.py` | reads, writes, and checks raw records |
| `reduce_time_log.py`, `reduce_gpu_trace.py`, `reduce_cpu_samples.py` | time log of VerSE; recordings of NVIDIA Nsight Systems |
| `fetch_data.py`, `convert.sh`, `make_databases.py` | downloads the spectra from PRIDE and checks them; converts them; makes the databases |
| `run_benchmarks.py` | runs one or all benchmarks, or prints their command lines |
| `run_search.py` | runs, times, and records a single search with ProSE or VerSE, also of your own data |
| `compare_results.py` | compares the result files of two searches |

All scripts need only the standard library of Python, and `figures.py` matplotlib. Making the tables and figures works on Linux, macOS, and Windows; downloading and measuring needs Linux or macOS (Windows: see `REPRODUCE.md`).

## Programs that were compared

| Name in the tables | Program |
|---|---|
| ProSE | ProSE of the OpenMS development version, which searches on the CPU only: commit e408622280 or 9a411ee438; the search code is the same in both. On the M3 Ultra and RTX 5070 machines with the patch in `patches/` |
| VerSE | commit 5ea5a55773 of <https://github.com/okohlbacher/VerSE>, with its default `-Search:gpu auto`, which chooses between GPU and CPU by the size of the search. The search code is that of the release `verse-v1.0.0` |
| VerSE, GPU off | the same program with `-Search:gpu off` |
| Sage, MSFragger | Sage 0.14.7; MSFragger 4.5 with Percolator 3.7.1 |

In commit 5ea5a55773, the program still has its earlier name, ProSE, and so do the logs in `raw/`. The QPX output (Table S7) was measured with commit 531ed23b2e, and the profile `raw/cpu-samples` with a build of VerSE that contained the counting function of ProSE; its commit was not recorded.

No measured value is typed into a script. The scripts contain two constants that are not measurements: the size of an entry of the fragment index (four bytes, from the source code of VerSE) and the reading speed of 2 GB/s that is assumed in one sentence of the note.

## Licence

BSD-3-Clause, as OpenMS. The protein sequences in `data/` are from UniProt (CC BY 4.0, see `data/README.md`).
