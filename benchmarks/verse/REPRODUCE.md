# Repeating the benchmarks

This guide starts from the public spectra and ends with the tables and figures of the note, made from your own measurements. To make them from the included records only, see [`README.md`](README.md).

All commands run in this folder, unless stated otherwise. `DATA` is a folder for spectra and databases, on a local disk if possible, and `MYRECORDS` a folder for the new records. Downloads and measurements need Linux or macOS; for Windows, see section 9.

    python3 -m venv env && env/bin/pip install -r requirements.txt      # matplotlib, for the figures
    python3 scripts/fetch_data.py astrocyte DATA          # spectra: here one run, 7.4 GB
    python3 scripts/make_databases.py all DATA            # databases
    python3 scripts/run_benchmarks.py --only one-run --prose PATH/ProSE --verse PATH/VerSE --data DATA --records MYRECORDS --machine "My computer"
    env/bin/python scripts/make_all.py --raw MYRECORDS    # tables and figures in MYRECORDS-results

This is the smallest benchmark (Table S3). The others need more time, memory, and disk space.

## 1. What each benchmark needs

`scripts/run_benchmarks.py --list` prints this table. The times are the sums of all searches in the published records, without download, conversion, and reading the input into the file cache. The largest memory is that of a single search and does not include the file cache.

| Benchmark | Content | For | Searches | Published times (all searches together) | Largest memory |
|---|---|---|--:|---|--:|
| hla2 | HLA class II runs, 1 to 353 runs in one search, mzPeak input | Tables 1, S1, S2; Figure 2; TOC graphic | 48 | H200: ProSE 2.6 h, VerSE 5 min; H100: ProSE 65 min, VerSE 9 min; A100: ProSE 1.9 h, VerSE 7 min; A30: ProSE 3.4 h, VerSE 9 min; M3 Ultra: ProSE 1.6 h, VerSE 9 min; RTX 5070: ProSE 8.0 h, VerSE 34 min | 144 GiB |
| gpu-off | VerSE without its GPU, 90 HLA class II runs | Tables S1, S2 | 2 | H200: VerSE 2 min; A100: VerSE 8 min; A30: VerSE 4 min; M3 Ultra: VerSE 5 min | 161 GiB |
| hla2-mzml | all 353 HLA class II runs, mzML input | Tables 1, S1, S2, S4 | 8 | H200: ProSE 1.7 h, VerSE 11 min | 175 GiB |
| one-run | one run (human astrocytes) with seven kinds of searches, mzML input | Tables S2, S3 | 21 | H100: ProSE 6 min, VerSE 2 min | 120 GiB |
| ocean-16 | 1 to 6 ocean metaproteomes, every 16th protein | Tables 2, S2, S5 | 15 | H200: ProSE 1.5 h, VerSE 5 min | 347 GiB |
| ocean-4 | ocean metaproteomes, every 4th protein: five sets of 9 runs with ProSE, two of them and all 87 runs with VerSE | Tables 2, S2, S5, S9 | 8 | H200: ProSE 9.7 h, VerSE 12 min | 481 GiB |
| engines | all 353 HLA class II runs with Sage and with MSFragger and Percolator, mzML input (Linux) | Table S4 | 2 | H200: MSFragger 35 min, Percolator 36 s, Sage 16 min | 371 GiB |
| sage-bucket-size | choice of bucket_size of Sage with three runs (1, 71, and 340), mzML input (Linux) | Methods S1 | 5 | 2 × EPYC 7443: Sage 31 min; 2 × EPYC 7543: Sage 19 min | 300 GiB |
| threads | ProSE with other numbers of threads: 90 HLA class II runs with 16, 32, and 64 threads; all 353 runs (mzML) with 192 threads, also with Sage | Table S8 | 9 | 2 × EPYC 7543: ProSE 3.8 h; H200: ProSE 1.6 h, Sage 13 min | 323 GiB |
| output-formats | 90 HLA class II runs with other output formats | Table S7 | 8 | H100: VerSE 5 min | 80 GiB |
| time-log | all 353 HLA class II runs with the time log; needs VerSE built with patches/time-log.patch | Figure 3 | 1 | H100: VerSE 2 min | 104 GiB |
| gpu-trace | all 353 HLA class II runs, recorded with NVIDIA Nsight Systems: work of the GPU and CPU samples (Linux) | section What Limits the Speed | 2 | – | – |
| cpu-samples | HLA class II runs 101 to 106 with ProSE, CPU samples with NVIDIA Nsight Systems (Linux) | section Introduction (share of the counting step) | 1 | – | – |

| Set of runs | Benchmarks | Download from PRIDE | Converted files |
|---|---|--:|--:|
| `hla2`: 353 timsTOF runs, PXD038782 | hla2, gpu-off, hla2-mzml, engines, sage-bucket-size, threads, output-formats, time-log, gpu-trace, cpu-samples | 814.6 GB (first 90 runs: 202.3 GB) | mzPeak 107.5 GB, mzML 171.4 GB |
| `astrocyte`: one timsTOF run, PXD064202 | one-run | 7.4 GB | one mzML file |
| `ocean6`: six Orbitrap Astral runs, PXD082533 | ocean-16 | 215.4 GB | mzPeak 91.9 GB |
| `ocean87`: 87 Orbitrap Astral runs, PXD082533 | ocean-4 | 2,187.6 GB (contains the six runs) | mzPeak 938.1 GB |
| ocean database, PXD082533 | ocean-16, ocean-4 | 11.0 GB | 0.7 and 2.8 GB |

The benchmark cpu-samples uses the runs 101 to 106 of the set `hla2`, and sage-bucket-size the runs 1, 71, and 340; all others use the first runs of their set.

With `--delete`, `fetch_data.py` deletes each download after its conversion. While a run is converted, its unpacked form and a temporary mzML file need additional space.

**Hardware.** The published times are from the machines in [`raw/machines.tsv`](raw/machines.tsv). Any other computer works too: VerSE uses an NVIDIA GPU with a driver of version 570 or later (Windows: 572), the GPU of an Apple Silicon Mac, or the CPU only. If the main or the GPU memory does not suffice, VerSE divides the database. ProSE needs up to 139 GiB for the HLA class II searches; with less memory, add `--prose-setting "-Search:low_memory true"`, as on the RTX 5070 machine. `--max-runs 90` leaves out the searches of all 353 runs.

## 2. Programs

| Program | Version | For |
|---|---|---|
| VerSE | <https://github.com/okohlbacher/VerSE>, release `verse-v1.0.0`: compiled packages for Linux, Windows, and macOS, or the source code. Measured was commit 5ea5a55773, whose search code is the same | all benchmarks |
| ProSE | <https://github.com/OpenMS/OpenMS>, commit 9a411ee438 or e408622280 (same search code) | comparison |
| FileConverter, FileFilter | OpenMS 3.7.0 (development version) or later | conversion of the spectra |
| Sage | 0.14.7 | engines, sage-bucket-size, threads |
| MSFragger, Percolator, Java | 4.5, 3.7.1, 21 | engines |
| NVIDIA Nsight Systems | 2024.6.2 | gpu-trace, cpu-samples |
| Python; matplotlib | 3.11 or later; `requirements.txt` | scripts; figures |

The programs of the note were compiled with GCC 13.3 and CUDA 12.8 (Linux), MSVC 14.44 and CUDA 12.8 (Windows), and Apple clang 21 (macOS). To compile ProSE (the libraries are listed in the documentation of OpenMS):

    git clone https://github.com/OpenMS/OpenMS && cd OpenMS && git checkout 9a411ee438
    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build --target ProSE FileConverter FileFilter

- **Use one of these two commits of ProSE.** OpenMS commit be96bf9961 (27 December 2026) changed the delta score; with it and later versions, the result files of ProSE differ from those of the note and of VerSE `verse-v1.0.0`.
- **Patches:** run `git apply` in the top folder of the source code; `PATH/patches` is the folder `patches` next to this file. In a subfolder, `git apply` skips the files without a message.
- **ProSE on macOS:** use commit e408622280 with `git apply PATH/patches/prose-macos-openmp.patch`. Without this change, ProSE can crash there when it searches several files.
- **ProSE on Windows:** `git apply PATH/patches/prose-windows-mimalloc.patch` and the CMake option `-DWITH_MIMALLOC=ON`.
- **VerSE:** the same steps with its own repository, `--target VerSE`, and the option `-DWITH_CUDA=ON` or, on macOS, `-DWITH_METAL=ON`.

MSFragger is not included; its authors provide it under their own licence.

## 3. Spectra and databases

    python3 scripts/fetch_data.py hla2 DATA --print              # files and sizes only
    python3 scripts/fetch_data.py hla2 DATA --first 90 --delete  # the first 90 runs: enough for Tables S1 and S2 and Figure 2 up to 90 runs
    python3 scripts/fetch_data.py hla2 DATA --mzml               # all 353 runs, also as mzML files
    python3 scripts/fetch_data.py hla2 DATA --runs 101-106       # only these runs: for cpu-samples
    python3 scripts/fetch_data.py hla2 DATA --runs 1,71,340 --mzml   # for sage-bucket-size
    python3 scripts/fetch_data.py ocean6 DATA
    python3 scripts/fetch_data.py ocean87 DATA
    python3 scripts/fetch_data.py ocean-database DATA
    python3 scripts/make_databases.py all DATA

`fetch_data.py` downloads the files from PRIDE, continues an interrupted download, compares the size and the MD5 checksum of every file with the lists of PRIDE, for the set `hla2` also the SHA-1 checksum, and converts the files with FileConverter and FileFilter, which must be in the `PATH`. PRIDE can deliver a file with a few wrong bytes; if the checksum is wrong, the script downloads the file a second time and repairs the places in which the two copies differ. Runs that are already converted are not downloaded again; the mzML files are made from the mzPeak files. `parameters/runs.tsv` gives the runs and their order; a search of *n* runs uses the first *n* (exceptions: section 1). `make_databases.py` compares every database with the checksum in `parameters/fasta.sha256`.

`raw/input-files.tsv` lists sizes and, for some files, checksums of the converted files that were searched. A different version of OpenMS can write files of a different size. What matters is the number of MS2 spectra in the log of the search and in the column `ms2_spectra`: 39,823 for the first run, 7,557,829 for 90 runs, and 32,050,210 for all 353 runs.

## 4. Measurements

    python3 scripts/run_benchmarks.py --only hla2 --print                      # the command line of every search; nothing is run
    python3 scripts/run_benchmarks.py --only hla2 gpu-off --prose PATH/ProSE --verse PATH/VerSE --data DATA --records MYRECORDS --machine "My server" --threads 64
    python3 scripts/run_benchmarks.py --only engines sage-bucket-size --sage PATH/sage --msfragger PATH/MSFragger-4.5.jar --percolator PATH/percolator --data DATA --records MYRECORDS --machine "My server" --threads 64

- Without `--only`, all benchmarks run for which the programs are given. Searches that are already in `MYRECORDS` are not repeated, so an interrupted benchmark continues with the same command.
- `--threads` is the number of threads of both programs (default: number of CPU cores), `--repeats` the number of measurements (default as in the note: VerSE twice, ProSE once), `--search` selects single searches, for example `--search tryptic`.
- Before every search, the scripts read all input files once, so that they are in the file cache. On Linux, VerSE is restricted to as many CPU cores as threads, one hardware thread each, and ProSE is not restricted, as in the note; `--bind both` or `--bind none` changes this.
- The result files are deleted after their checksums were calculated; `--keep` keeps them.
- `--machine` is the name in the tables. Check the row that the script writes into `MYRECORDS/machines.tsv`.

Single searches, also of your own data:

    python3 scripts/run_search.py PATH/VerSE human.fasta tryptic MYRECORDS/own RUN1.mzML RUN2.mzML --threads 32 --calibration --dataset "My data"

`--dataset` is the name of the data in the tables and part of the name of the record. The script stops if the folder already contains a record with this name for other files or another machine.

## 5. Comparison of the results

`make_all.py` compares the result files of VerSE with those of ProSE for all searches that both programs ran (Table S2). To compare two searches directly, name folders with idXML files or records:

    python3 scripts/compare_results.py MYRECORDS/hla2:ProSE-hla2-90runs-cal-on-64threads-1 MYRECORDS/hla2:VerSE-hla2-90runs-cal-on-gpu-auto-64threads-1
    python3 scripts/compare_results.py raw/h200-hla2:ProSE-hla2-90runs-cal-on-96threads-1 MYRECORDS/hla2:VerSE-hla2-90runs-cal-on-gpu-auto-64threads-1

**Expected:** all files are identical, provided that ProSE is one of the two commits in section 2. The comparison leaves out dates, run identifiers, file paths, the name and version of the program, and the recorded search settings; these include the GPU option. On Linux with x86-64 processors, the files are also identical to those of the note (second command), whatever the number of threads. On macOS and Windows, compare with ProSE on the same computer: the mathematical functions of the systems differ in the last digits, so the files differ from those made on Linux.

## 6. Tables and figures

    env/bin/python scripts/make_all.py --raw MYRECORDS                    # your measurements
    env/bin/python scripts/make_all.py --raw raw MYRECORDS --out BOTH     # together with those of the note

Tables and figures appear for all benchmarks that were run. Figure 2 needs ProSE and VerSE for the same runs, Figure 3 the time log. The TOC graphic is made only for the H200 machine.

## 7. Time log (Figure 3)

    git apply PATH/patches/time-log.patch       # in the top folder of the source code of VerSE, release verse-v1.0.0; then compile VerSE as in section 2
    python3 scripts/run_benchmarks.py --only time-log --verse PATH/VerSE --data DATA --records MYRECORDS --machine "My server" --threads 64
    python3 scripts/reduce_time_log.py MYRECORDS/time-log/time-log.tsv

`PATH/patches` is the folder `patches` next to this file. With this patch, VerSE writes the time of every step of every run and its CPU time into the file named by the environment variable `VERSE_TIME_LOG`. The log did not lengthen the search measurably (`raw/h100-time-log`: 63.8 and 63.0 s with the log, 63.5 and 63.1 s without). Expected for the H100 machine: search phase 6.4 to 60.5 s, 58 of 64 CPU cores busy, GPU computing for 44% of this time. On Apple Silicon, the log contains no computing times of the GPU, only the times at which batches were sent and received.

## 8. Profiles (section What Limits the Speed, Introduction)

    python3 scripts/run_benchmarks.py --only gpu-trace --verse PATH/VerSE --nsys PATH/nsys --data DATA --records MYRECORDS --machine "My server" --threads 96
    python3 scripts/run_benchmarks.py --only cpu-samples --prose PATH/ProSE --nsys PATH/nsys --data DATA --records MYRECORDS --machine "My server"

The benchmark cpu-samples needs the runs 101 to 106. The script records the search with NVIDIA Nsight Systems, exports the recording to SQLite, and reduces it with `reduce_gpu_trace.py` or `reduce_cpu_samples.py`. The options of the profiler are in `parameters/benchmarks.json`; `--print` shows the complete commands. Without the script:

    nsys profile -s process-tree --sampling-period=16000000 --cpuctxsw=none -t cuda --cuda-memory-usage=true -o trace -f true VerSE ...
    nsys profile -s process-tree --backtrace=dwarf --sampling-period=16000000 --cpuctxsw=none -t none -o samples -f true ProSE ...
    nsys export --type sqlite -q true -o trace.sqlite trace.nsys-rep && python3 scripts/reduce_gpu_trace.py trace.sqlite > gpu-trace.txt
    nsys export --type sqlite -q true -o samples.sqlite samples.nsys-rep && python3 scripts/reduce_cpu_samples.py samples.sqlite > cpu-samples.txt

Expected for the H200 machine: the search phase begins after 3.5 s, the GPU computes for 61% of it, and 14% of its CPU samples are in the deisotoping. In the published record of cpu-samples, 90% of the CPU samples are in the counting of shared fragments. That program was a build of VerSE with the counting function of ProSE; for ProSE itself, which this benchmark runs, the share can be different.

## 9. Windows

Tables and figures can be made on Windows as on the other systems. The spectra can be converted on Linux or macOS and copied. `run_benchmarks.py --print` and `run_search.py --print` show the command lines; replace the single quotation marks by double ones. For the note, the searches were run and recorded in this way:

- Both programs were bound to 12 logical processors, one per CPU core. The input files were read once before each search.
- ProSE ran with `-Search:low_memory true`, because its index does not fit into 63 GB of memory; VerSE ran with the environment variable `OMP_WAIT_POLICY=PASSIVE`.
- Wall time: end time minus start time of the process. Memory: peak working set.

For your own measurements, write one row per search into `MYRECORDS/hla2/results.tsv`, with tabs between the columns and at least the columns `record`, `program`, `build`, `machine`, `search`, `dataset`, `runs`, `input`, `database`, `mass_calibration`, `gpu`, `threads`, `repeat`, `exit_code`, and `wall_s` (for the number of spectra in the tables also `ms2_spectra`, from the log), and the computer into `MYRECORDS/machines.tsv` (columns as in `raw/machines.tsv`). `raw/rtx5070-hla2/results.tsv` is an example. `compare_results.py` works on Windows and compares the folders with the idXML files.

## 10. Why times can differ

- **File cache.** The published times assume that the input is already in the file cache. Reading the 107.5 GB of the 353 mzPeak files takes longer than the search itself. The search of all 87 ocean runs is the exception: its files did not fit into the cache, so part of them was read from the local disk during the search.
- **CPU.** With a fast GPU, the CPU determines the time (Figure 3). Fewer cores, lower clock rates, or other programs on the same computer lengthen the searches of VerSE. The H100 and A100 machines were shared with other users.
- **Cores.** VerSE starts more threads than given with `-threads`. Without the restriction to cores, it can use more CPU time than ProSE, and the comparison is no longer fair.
- **Free memory.** VerSE plans with the main memory that is free at its start. If other programs occupy it, VerSE can divide the database into parts, which takes longer; the results stay the same.
- **Repeats.** Two measurements of VerSE differed by up to 19% for five or more HLA class II runs and by up to 3% for the ocean runs.
- **Other processors.** ProSE on the A100 machine was measured on two machines without a GPU with the same processors. Two such machines gave times that differed by up to 1.8% for 90 runs (Table S8) and by up to 7.8% for 1 to 45 runs (`tables/additional_searches.tsv`).
