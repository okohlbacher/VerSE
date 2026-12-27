# Raw records of the searches

One folder per benchmark. `results.tsv` has one row per search, and `searches.tar.xz` (unpack with `tar xf`) contains the files that belong to each search. All tables and figures of the note follow from these records: `../scripts/make_all.py` (see `../README.md`). `python3 ../scripts/rawdata.py .` compares every `results.tsv` with the files of the searches.

| Folder | Machine | Searches | Used for |
|---|---|---|---|
| `h200-hla2` | H200, 96 threads | 1 to 353 HLA class II runs | Tables 1, S1, S2; Figure 2; TOC graphic |
| `h200-hla2-mzml` | H200, 96 threads | all 353 runs as mzML files | Tables 1, S1, S2, S4 |
| `h100-hla2` | H100, 64 threads | 1 to 353 HLA class II runs (ProSE: up to 90) | Tables 1, S1, S2; Figure 2 |
| `a100-hla2` | A100, 32 threads | 1 to 90 HLA class II runs (ProSE: 90 only) | Tables 1, S1, S2; Figure 2 |
| `a30-hla2` | A30, 64 threads | 1 to 90 HLA class II runs | Tables 1, S1, S2; Figure 2 |
| `m3ultra-hla2` | M3 Ultra, 32 threads | 1 to 90 HLA class II runs | Tables 1, S1, S2; Figure 2 |
| `rtx5070-hla2` | RTX 5070, 12 threads | 1 to 90 HLA class II runs | Tables 1, S1, S2; Figure 2 |
| `h200-ocean16`, `h200-ocean4` | H200, 96 threads | ocean metaproteomes with every 16th or every 4th protein | Tables 2, S2, S5, S9 |
| `h100-one-run` | H100, 64 threads | one run (astrocytes), seven kinds of searches | Tables S2, S3 |
| `h200-other-engines` | H200, 96 and 192 threads | Sage; MSFragger and Percolator; ProSE with 192 threads | Tables S4, S8 |
| `sage-bucket-size` | 2 × EPYC 7443 and 2 × EPYC 7543, 32 threads | Sage with five values of bucket_size | Methods S1 |
| `epyc7543-prose-threads` | 2 × EPYC 7543, 16 and 64 threads | ProSE, 90 HLA class II runs; with 64 threads also 1 to 45 runs | Table S8 (90 runs); Methods S4 (1 to 45 runs) |
| `h100-output-formats` | H100, 64 threads | VerSE, 90 HLA class II runs, four output formats | Table S7 |
| `h100-time-log` | H100, 64 threads | VerSE, 353 runs, with and without the time log; `time-log.tsv.gz` (columns: `../scripts/reduce_time_log.py`) | Figure 3 |
| `h200-gpu-trace` | H200, 96 threads | VerSE, 353 runs, work of the GPU and CPU samples | section What Limits the Speed |
| `cpu-samples` | 32 threads | six runs, CPU samples by function | Introduction |

`machines.tsv` describes the machines. `input-files.tsv` lists the spectra files that were searched, with their sizes and, where they were recorded, SHA-256 checksums.

## Columns of results.tsv

A folder contains only the columns it needs. An empty field was not recorded or does not apply.

| Column | Meaning |
|---|---|
| `record` | name of the search and of its folder in `searches.tar.xz` |
| `program`, `build` | ProSE, VerSE, Sage, MSFragger, or Percolator; for ProSE and VerSE the commit of the source code and, after `+`, the patch in `../patches`; for the others the version |
| `machine` | row in `machines.tsv` |
| `node` | neutral name of the computer; machines of the same type have different numbers |
| `date` | day of the search, where recorded |
| `search` | options of the search: name in `../parameters/searches.json` |
| `dataset`, `set`, `runs` | spectra: the first `runs` runs of this data set in `../parameters/runs.tsv`, or a subset of `ocean87` |
| `input`, `database` | format of the spectra files; FASTA file (`../parameters/fasta.sha256`) |
| `mass_calibration`, `gpu`, `threads`, `setting` | `true` or `false`; value of `-Search:gpu` (VerSE only); number of threads; further options |
| `repeat`, `exit_code` | number of the measurement; 0: the program ended normally |
| `wall_s`, `user_s`, `sys_s` | wall time, user time, and system time in s |
| `max_rss_kB` | Linux: peak resident set size |
| `peak_memory_GiB` | macOS: peak memory footprint, which includes the memory of the GPU. Windows: peak working set |
| `ms2_spectra`, `ms2_searched` | MS2 spectra in the files; those with a precursor charge that was searched |
| `proteins`, `peptides`, `fragments` | proteins without decoys; peptides and fragments in the index, with decoys and modified forms. If the database was searched in parts, `peptides` and `fragments` are sums over the parts, which overlap a little |
| `psms` | peptide–spectrum matches in the result files, targets and decoys together. This is not a number of identifications |
| `output`, `output_MB`, `output_files` | format, size (1 MB = 2^20 bytes), and number of the result files, where formats were compared |
| `use`, `note` | `extra`: not in Tables 1 to S5; explanation |

## Files of a search

| File | Content |
|---|---|
| `time.txt` | output of `time -v` (Linux) or `time -l` (macOS), or four numbers: wall time, user time, system time (s), and peak resident set size (kB). Missing for VerSE on the M3 Ultra and for the RTX 5070 machine, where the script that ran the searches wrote the values directly into the table |
| `log.txt` | output of the program; for most repeated measurements, only the log of the first was kept, and their numbers of spectra, peptides, and fragments are copied from it |
| `checksums.tsv` | checksum, lines, and matches of each result file (`../scripts/compare_results.py`) |
| `gpu.csv` | load and memory of the GPU every 0.5 s (`nvidia-smi`) |

VerSE was measured under its earlier program name, ProSE; its logs therefore carry this name. The column `program` tells the two programs apart. Names of folders and computers in the logs were replaced by neutral ones, and lines of the batch system were left out.

## Notes on single records

- **M3 Ultra:** `wall_s` includes the start of the program `time`, up to 0.02 s more than the value in `time.txt`.
- **A100:** the machine has 64 cores; VerSE used 32 of them, while jobs of other users ran on the others. ProSE ran on two machines without a GPU with the same processors. **H100:** shared with other users.
- **`h200-ocean4`, 87 runs:** the memory of the search was limited to 700 GiB, so part of the input was read from the local disk during the search.
- **`h200-hla2`, input `mzML, original scan numbers`:** another conversion of the same spectra. Its times and results cannot be compared with those of the other mzML files, so it is in no table of the note.
- **`cpu-samples`:** made with a build of VerSE that contained the counting function of ProSE. Its commit was not recorded. The runs were 6 of the 353 HLA class II runs.
- **`epyc7543-prose-threads`, 1 to 45 runs:** repeats of the searches of `a30-hla2` on another machine. They are in no table of the note, only in `../tables/additional_searches.tsv`.
