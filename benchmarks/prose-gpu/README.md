# Benchmarks of the GPU version of ProSE

Measurements, parameters, and scripts of the technical note *GPU Acceleration of the ProSE Peptide Search Engine* and its Supporting Information (SI). The programs compared are:

| Name in the tables | Program |
|---|---|
| CPU version | ProSE of the OpenMS development version, without GPU support: commit e408622280 (without mass calibration) or 9a411ee438 (with); the search code is the same in both |
| GPU version | ProSE of this repository, release `prose-gpu-v1.0.0`, with the default `-Search:gpu auto`, which chooses between GPU and CPU by the size of the search |
| GPU version, GPU off | the same program with `-Search:gpu off`, as a control (last rows of Table S1) |

On macOS, the CPU version contains one additional fix, for a crash when several files are searched in one call.

## Check the numbers

    python3 scripts/tables_and_figures.py              # all result tables and the numbers of the text, as Markdown
    python3 scripts/tables_and_figures.py --plot DIR   # also Figures 2 and 3 (needs matplotlib)

| File in `tables/` | Content | Used for |
|---|---|---|
| `machines.tsv` | GPU, CPU, threads, memory, compiler, driver | Table 1 |
| `wall_times_hla2.tsv` | every search of the HLA class II runs with ProSE | Tables 1, S1, S4; Figure 2 |
| `wall_times_ocean.tsv` | every search of the ocean metaproteomes | Tables 2, S5 |
| `wall_times_one_run.tsv` | one run with seven kinds of searches | Table S3 |
| `search_engines.tsv` | Sage and MSFragger; searches with 192 threads; choice of the index setting of Sage | Table S4, Methods S1 |
| `result_comparison.tsv` | comparison of the result files | Table S2 |
| `load_h100.tsv`, `steps_h100.tsv` | load of CPU and GPU, steps of the 353 runs | Figure 3 |
| `profiles.tsv`, `counts.tsv` | profiles; numbers of spectra, proteins, peptides, and fragments | text; Figure 3 (`profiles.tsv`); Tables 2, S5 (`counts.tsv`) |

Times are in seconds (`_s`), memory in GiB (`_GiB`, peak resident set size). Lines that start with `#` describe the table. An empty field was not measured or not recorded. Figure 1 and Table S6 contain no measurements.

## Repeat the searches

**1. Spectra.** `parameters/runs.tsv` lists the runs of each set in the order of the searches. Download them from [PRIDE](https://www.ebi.ac.uk/pride/) (PXD038782, PXD082533, PXD064202) and convert them with OpenMS:

    scripts/convert.sh ms2  RUN.d       mzpeak/        # sets hla2, ocean6 (RUN.raw), astrocyte
    scripts/convert.sh all  RUN.raw     mzpeak/        # set ocean87
    scripts/convert.sh mzml RUN.mzpeak  mzml/          # set hla2, for the comparison with Sage and MSFragger

The astrocyte run was searched as mzML file with MS2 spectra only (first two steps of `ms2`).

**2. Databases.** The human Swiss-Prot proteins (20,416 sequences, UniProt) and `GP15GP17_MAD.fasta.transdecoder.fasta` from PXD082533. Checksums: `parameters/fasta.sha256`.

    scripts/make_databases.py subset 16 GP15GP17_MAD.fasta.transdecoder.fasta ocean-16.fasta     # and 4 for ocean-4.fasta
    scripts/make_databases.py decoys human-swissprot.fasta human-swissprot-decoys.fasta          # for MSFragger only

**3. ProSE.** `parameters/prose.json` contains the options of each search. The script reads the input into the file cache, runs one search, and adds a row to `OUT/results.tsv`; `--print` shows the command line instead.

    scripts/run_search.py CPU/ProSE human-swissprot.fasta hla2 OUT-CPU RUNS... --threads 96 --calibration
    scripts/run_search.py GPU/ProSE human-swissprot.fasta hla2 OUT-GPU RUNS... --threads 96 --calibration --gpu auto
    scripts/run_search.py GPU/ProSE ocean-4.fasta tryptic OUT-OCEAN RUNS... --threads 96 --gpu auto
    scripts/compare_results.py OUT-CPU/idXML-1 OUT-GPU/idXML-1

Copy the spectra to a local disk first. The nine or fewer ocean runs fitted into the file cache; the 87 runs (938 GB, with 700 GiB of memory for the search) did not, so part of them was read from the local disk during the search. The search of all 353 HLA class II runs needs about 145 GiB of main memory, that of the 87 ocean runs about 370 GiB, in addition to the file cache.

**4. Sage and MSFragger** (`parameters/sage.json`, `parameters/fragger.params`; the call of Percolator is in the script). MSFragger is not included; its authors provide it under their own licence.

    scripts/run_engines.sh sage      sage          human-swissprot.fasta        OUT-SAGE 96 mzml/*.mzML
    scripts/run_engines.sh msfragger MSFragger.jar human-swissprot-decoys.fasta OUT-MSF  96 mzml/*.mzML

The scripts run on Linux and macOS and do the same as those of the measurements there, without the parts that belong to the batch system. On the Windows PC, a separate script ran the same searches; both versions were bound to 12 CPU cores, and the CPU version ran with `-Search:low_memory true`, because its index does not fit into the main memory. The profiles were recorded with NVIDIA Nsight Systems (`profiles.tsv`) and with a build of the GPU version that additionally writes a time log (`load_h100.tsv`, `steps_h100.tsv`); `tables/` contains the reduced data.
