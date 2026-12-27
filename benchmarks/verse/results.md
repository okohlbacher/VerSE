# Tables and numbers

Made by scripts/make_all.py from raw/. The numbers of the tables and names of the figures are those of the note and its Supporting Information.

## Table 1. Wall times (s) of ProSE and VerSE for the HLA class II runs

| GPU | CPU, threads of both programs | Runs | ProSE, cal. | VerSE, cal. | Speedup | ProSE, no cal. | VerSE, no cal. | Speedup |
| :-- | :-- | :-- | --: | --: | --: | --: | --: | --: |
| NVIDIA H200 NVL, 141 GB | 2 × AMD EPYC 9555, 96 | 90 | 813 | 12.3 | 66 | 622 | 11.4 | 55 |
|  |  | 353 | 3,377 | 35.3 | 96 | 3,088 | 31.3 | 99 |
|  |  | 353 (mzML) | 3,258 | 37.7 | 86 | 2,912 | 35.0 | 83 |
| NVIDIA H100 PCIe, 80 GB | 2 × AMD EPYC 9654, 64 | 90 | 1,039 | 21.2 | 49 | 852 | 20.0 | 43 |
|  |  | 353 | n.m. | 63.8 | – | n.m. | 57.0 | – |
| NVIDIA A100, 80 GB | 2 × AMD EPYC 7543, 32 | 90 | 3,821 | 32.6 | 117 | 2,945 | 29.4 | 100 |
| NVIDIA A30, 24 GB | 2 × AMD EPYC 7543, 64 | 90 | 3,253 | 50.8 | 64 | 2,785 | 39.1 | 71 |
| NVIDIA GeForce RTX 5070, 12 GB | AMD Ryzen 9 7900X, 12 | 90 | 8,119 | 274 | 30 | 7,112 | 190 | 38 |
| Apple M3 Ultra (Mac Studio) | Apple M3 Ultra, 32 | 90 | 1,567 | 44.6 | 35 | 1,295 | 40.0 | 32 |

cal., mass calibration; n.m., not measured. ProSE runs on the CPU only. VerSE: mean of two measurements; ProSE: one measurement. On Linux, only VerSE was bound to CPU cores, one per thread (Methods S1). Input is mzPeak unless marked. CPU and GPU of the Apple M3 Ultra share 256 GB of memory. The RTX 5070 machine ran Windows 11, the M3 Ultra macOS, all others Linux. For the A100, ProSE ran on another machine with the same processors, and only for 90 runs (Table S1). On the RTX 5070 machine, the whole index does not fit into the main memory (63 GB); there, ProSE ran in its low-memory mode, the fastest setting that fits.

## Table 2. Wall times (s) of ProSE and VerSE for tryptic searches of the ocean metaproteomes (Orbitrap Astral) on the H200 machine

| Proteins (million) | Runs | MS2 spectra (million) | Mass calibration | ProSE | VerSE | Speedup |
| :-- | :-- | --: | :-- | --: | --: | --: |
| 2.4 | 1 | 0.6 | off | 227 | 13.8 | 16 |
| 2.4 | 2 | 1.3 | off | 543 | 19.3 | 28 |
| 2.4 | 4 | 2.7 | off | 1,116 | 29.6 | 38 |
| 2.4 | 6 | 4.1 | off | 1,749 | 44.3 | 39 |
| 2.4 | 6 | 4.1 | on | 1,935 | 46.0 | 42 |
| 9.7 | 9 (set 1) | 4.8 | off | 6,964 | 51.6 | 135 |
| 9.7 | 9 (set 2) | 4.7 | off | 6,817 | 52.0 | 131 |
| 9.7 | 87 | 45.0 | off | n.m. | 595 | – |

n.m., not measured. 96 threads, mzPeak input. The databases are subsets: every 16th (2.4 million) or every 4th (9.7 million) protein of the database of the study. VerSE: mean of two measurements with 2.4 million proteins, one measurement with 9.7 million proteins; ProSE: one measurement. For the 87 runs, part of the input was read from the local disk during the search.

## Table S1. Wall times (s) for the HLA class II runs of PXD038782

| Machine | Mass calibration | Runs | MS2 spectra in the files | ProSE | VerSE, 1st | VerSE, 2nd | Speedup | MS2 spectra per s |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| H200 | off | 1 | 39,823 | 4.5 | 3.9 | 3.5 | 1.2 | 10,700 |
| H200 | off | 2 | 81,269 | 7.8 | 3.9 | 4.0 | 2.0 | 20,700 |
| H200 | off | 5 | 303,935 | 21.0 | 4.8 | 4.6 | 4.5 | 64,800 |
| H200 | off | 10 | 753,539 | 90.8 | 6.2 | 5.7 | 15 | 126,000 |
| H200 | off | 20 | 1,633,786 | 161 | 7.1 | 7.3 | 22 | 227,000 |
| H200 | off | 45 | 3,878,049 | 380 | 8.5 | 8.6 | 44 | 453,000 |
| H200 | off | 90 | 7,557,829 | 622 | 11.3 | 11.5 | 55 | 663,000 |
| H200 | off | 353 | 32,050,210 | 3,088 | 31.1 | 31.4 | 99 | 1,030,000 |
| H200 | on | 1 | 39,823 | 5.5 | 4.1 | 3.8 | 1.4 | 10,100 |
| H200 | on | 2 | 81,269 | 8.8 | 4.2 | 4.1 | 2.1 | 19,500 |
| H200 | on | 5 | 303,935 | 27.1 | 4.6 | 4.8 | 5.8 | 64,700 |
| H200 | on | 10 | 753,539 | 147 | 5.9 | 6.0 | 25 | 126,000 |
| H200 | on | 20 | 1,633,786 | 226 | 7.1 | 7.2 | 32 | 229,000 |
| H200 | on | 45 | 3,878,049 | 514 | 9.0 | 9.1 | 57 | 427,000 |
| H200 | on | 90 | 7,557,829 | 813 | 12.2 | 12.4 | 66 | 614,000 |
| H200 | on | 353 | 32,050,210 | 3,377 | 35.6 | 35.1 | 96 | 907,000 |
| H100 | off | 1 | 39,823 | 7.6 | 5.5 | 5.4 | 1.4 | 7,350 |
| H100 | off | 2 | 81,269 | 18.0 | 6.6 | 6.4 | 2.8 | 12,500 |
| H100 | off | 5 | 303,935 | 30.8 | 7.2 | 7.4 | 4.2 | 41,600 |
| H100 | off | 10 | 753,539 | 123 | 9.7 | 9.2 | 13 | 79,900 |
| H100 | off | 20 | 1,633,786 | 224 | 11.6 | 11.2 | 20 | 144,000 |
| H100 | off | 45 | 3,878,049 | 488 | 14.8 | 14.5 | 33 | 265,000 |
| H100 | off | 90 | 7,557,829 | 852 | 20.1 | 19.9 | 43 | 378,000 |
| H100 | off | 353 | 32,050,210 | n.m. | 57.3 | 56.8 | – | 562,000 |
| H100 | on | 1 | 39,823 | 10.1 | 5.9 | 6.0 | 1.7 | 6,730 |
| H100 | on | 2 | 81,269 | 14.7 | 7.0 | 6.6 | 2.2 | 12,000 |
| H100 | on | 5 | 303,935 | 34.6 | 7.7 | 7.4 | 4.6 | 40,200 |
| H100 | on | 10 | 753,539 | 195 | 9.9 | 10.0 | 20 | 75,800 |
| H100 | on | 20 | 1,633,786 | 281 | 11.7 | 11.5 | 24 | 141,000 |
| H100 | on | 45 | 3,878,049 | 604 | 15.6 | 15.6 | 39 | 249,000 |
| H100 | on | 90 | 7,557,829 | 1,039 | 21.0 | 21.5 | 49 | 356,000 |
| H100 | on | 353 | 32,050,210 | n.m. | 63.3 | 64.4 | – | 502,000 |
| A100 | off | 1 | 39,823 | n.m. | 7.8 | 6.8 | – | 5,440 |
| A100 | off | 2 | 81,269 | n.m. | 8.7 | 8.1 | – | 9,680 |
| A100 | off | 5 | 303,935 | n.m. | 9.2 | 9.5 | – | 32,500 |
| A100 | off | 10 | 753,539 | n.m. | 11.8 | 11.8 | – | 63,900 |
| A100 | off | 20 | 1,633,786 | n.m. | 14.5 | 14.6 | – | 113,000 |
| A100 | off | 45 | 3,878,049 | n.m. | 20.3 | 20.5 | – | 190,000 |
| A100 | off | 90 | 7,557,829 | 2,945 | 29.7 | 29.1 | 100 | 257,000 |
| A100 | on | 1 | 39,823 | n.m. | 7.0 | 7.2 | – | 5,630 |
| A100 | on | 2 | 81,269 | n.m. | 10.3 | 9.3 | – | 8,290 |
| A100 | on | 5 | 303,935 | n.m. | 10.2 | 9.2 | – | 31,400 |
| A100 | on | 10 | 753,539 | n.m. | 12.0 | 12.6 | – | 61,400 |
| A100 | on | 20 | 1,633,786 | n.m. | 15.1 | 15.1 | – | 108,000 |
| A100 | on | 45 | 3,878,049 | n.m. | 22.5 | 22.9 | – | 171,000 |
| A100 | on | 90 | 7,557,829 | 3,821 | 32.7 | 32.4 | 117 | 232,000 |
| A30 | off | 1 | 39,823 | 8.6 | 6.3 | 5.6 | 1.4 | 6,650 |
| A30 | off | 2 | 81,269 | 18.6 | 6.1 | 6.1 | 3.1 | 13,400 |
| A30 | off | 5 | 303,935 | 73.1 | 10.1 | 10.1 | 7.3 | 30,200 |
| A30 | off | 10 | 753,539 | 405 | 13.0 | 12.8 | 31 | 58,300 |
| A30 | off | 20 | 1,633,786 | 691 | 16.6 | 16.9 | 41 | 97,700 |
| A30 | off | 45 | 3,878,049 | 1,551 | 26.2 | 25.7 | 60 | 150,000 |
| A30 | off | 90 | 7,557,829 | 2,785 | 38.7 | 39.5 | 71 | 193,000 |
| A30 | on | 1 | 39,823 | 11.1 | 5.6 | 5.6 | 2.0 | 7,120 |
| A30 | on | 2 | 81,269 | 19.5 | 6.4 | 6.1 | 3.1 | 13,100 |
| A30 | on | 5 | 303,935 | 81.7 | 14.8 | 14.7 | 5.5 | 20,600 |
| A30 | on | 10 | 753,539 | 492 | 18.3 | 18.4 | 27 | 41,100 |
| A30 | on | 20 | 1,633,786 | 860 | 22.9 | 22.8 | 38 | 71,500 |
| A30 | on | 45 | 3,878,049 | 1,893 | 34.2 | 33.9 | 56 | 114,000 |
| A30 | on | 90 | 7,557,829 | 3,253 | 50.6 | 50.9 | 64 | 149,000 |
| RTX 5070 | off | 1 | 39,823 | 15.6 | 13.2 | 12.9 | 1.2 | 3,060 |
| RTX 5070 | off | 2 | 81,269 | 26.8 | 14.9 | 14.8 | 1.8 | 5,480 |
| RTX 5070 | off | 5 | 303,935 | 206 | 19.6 | 19.6 | 11 | 15,500 |
| RTX 5070 | off | 10 | 753,539 | 755 | 29.1 | 28.9 | 26 | 26,000 |
| RTX 5070 | off | 20 | 1,633,786 | 1,611 | 42.6 | 42.6 | 38 | 38,300 |
| RTX 5070 | off | 45 | 3,878,049 | 3,773 | 100 | 101 | 37 | 38,500 |
| RTX 5070 | off | 90 | 7,557,829 | 7,112 | 187 | 192 | 38 | 39,900 |
| RTX 5070 | on | 1 | 39,823 | 16.8 | 13.0 | 13.1 | 1.3 | 3,050 |
| RTX 5070 | on | 2 | 81,269 | 29.3 | 15.0 | 15.0 | 2.0 | 5,430 |
| RTX 5070 | on | 5 | 303,935 | 232 | 33.2 | 33.4 | 7.0 | 9,120 |
| RTX 5070 | on | 10 | 753,539 | 856 | 46.6 | 46.6 | 18 | 16,200 |
| RTX 5070 | on | 20 | 1,633,786 | 1,837 | 66.4 | 63.3 | 28 | 25,200 |
| RTX 5070 | on | 45 | 3,878,049 | 4,301 | 143 | 170 | 27 | 24,700 |
| RTX 5070 | on | 90 | 7,557,829 | 8,119 | 273 | 274 | 30 | 27,600 |
| M3 Ultra | off | 1 | 39,823 | 7.5 | 7.0 | 6.0 | 1.2 | 6,110 |
| M3 Ultra | off | 2 | 81,269 | 15.9 | 10.7 | 10.7 | 1.5 | 7,590 |
| M3 Ultra | off | 5 | 303,935 | 41.6 | 11.2 | 11.2 | 3.7 | 27,100 |
| M3 Ultra | off | 10 | 753,539 | 185 | 14.0 | 14.1 | 13 | 53,700 |
| M3 Ultra | off | 20 | 1,633,786 | 329 | 18.0 | 18.5 | 18 | 89,600 |
| M3 Ultra | off | 45 | 3,878,049 | 743 | 27.1 | 27.2 | 27 | 143,000 |
| M3 Ultra | off | 90 | 7,557,829 | 1,295 | 39.9 | 40.1 | 32 | 189,000 |
| M3 Ultra | on | 1 | 39,823 | 10.0 | 7.3 | 7.3 | 1.4 | 5,450 |
| M3 Ultra | on | 2 | 81,269 | 16.2 | 10.9 | 11.0 | 1.5 | 7,430 |
| M3 Ultra | on | 5 | 303,935 | 45.5 | 11.4 | 11.4 | 4.0 | 26,700 |
| M3 Ultra | on | 10 | 753,539 | 224 | 14.8 | 14.9 | 15 | 50,900 |
| M3 Ultra | on | 20 | 1,633,786 | 397 | 19.0 | 19.2 | 21 | 85,500 |
| M3 Ultra | on | 45 | 3,878,049 | 895 | 29.5 | 29.6 | 30 | 131,000 |
| M3 Ultra | on | 90 | 7,557,829 | 1,567 | 44.7 | 44.6 | 35 | 169,000 |
| H200, mzML | off | 353 | 20,123,215 | 2,912 | 35.1 | 34.9 | 83 | 575,000 |
| H200, mzML | on | 353 | 20,123,215 | 3,258 | 37.5 | 37.9 | 86 | 534,000 |
| H200, GPU off | off | 90 | 7,557,829 | 622 | 59.4 | – | 10 | 127,000 |
| H200, GPU off | on | 90 | 7,557,829 | 813 | 68.9 | – | 12 | 110,000 |
| H200, mzML, GPU off | off | 353 | 20,123,215 | 2,912 | 250 | – | 12 | 80,600 |
| H200, mzML, GPU off | on | 353 | 20,123,215 | 3,258 | 285 | – | 11 | 70,600 |
| A100, GPU off | off | 90 | 7,557,829 | 2,945 | 216 | – | 14 | 34,900 |
| A100, GPU off | on | 90 | 7,557,829 | 3,821 | 249 | – | 15 | 30,400 |
| A30, GPU off | off | 90 | 7,557,829 | 2,785 | 120 | – | 23 | 63,100 |
| A30, GPU off | on | 90 | 7,557,829 | 3,253 | 138 | – | 24 | 54,800 |
| M3 Ultra, GPU off | off | 90 | 7,557,829 | 1,295 | 149 | – | 8.7 | 50,800 |
| M3 Ultra, GPU off | on | 90 | 7,557,829 | 1,567 | 173 | – | 9.1 | 43,800 |

Speedup: wall time of ProSE divided by the mean of the two wall times of VerSE. MS2 spectra per s: MS2 spectra in the files divided by the same mean. n.m., not measured. For a single run, both programs leave out peptides that no spectrum of the run can match, so the index is smaller. The mzPeak and mzML rows are not a like-for-like comparison of the formats: the mzML files contain only the 20,123,215 spectra that ProSE and VerSE searched; the mzPeak files contain all MS2 spectra. GPU off: VerSE with -Search:gpu off, one measurement, in the column of the first measurement; the speedup then compares both programs without a GPU. –, no second measurement or no speedup. A100: jobs of other users ran on the other 32 cores of the machine; ProSE ran, only for 90 runs, with 32 threads on machines with the same processors that ran nothing else. Machines as in Table 1.

## Table S2. Result files of VerSE compared with those of ProSE on the same processors

| Machine | Input | Mass calibration | Sets of runs | Files compared | Files identical |
| :-- | :-- | :-- | :-- | --: | --: |
| H200 | mzPeak | off | 1, 2, 5, 10, 20, 45, 90, 353 (twice each) | 1,052 | 1,052 |
| H200 | mzPeak | off | 1, 2, 4, 6 ocean runs (twice each) | 26 | 26 |
| H200 | mzPeak | off | 2 sets of 9 ocean runs, searched alone and among all 87 runs | 36 | 36 |
| H200 | mzPeak | off | 3 other sets of 9 ocean runs, searched among all 87 runs | 27 | 27 |
| H200 | mzPeak | on | 1, 2, 5, 10, 20, 45, 90, 353 (twice each) | 1,052 | 1,052 |
| H200 | mzPeak | on | 6 ocean runs (twice) | 12 | 12 |
| H200 | mzML | off | 353 (twice) | 706 | 706 |
| H200 | mzML | on | 353 (twice) | 706 | 706 |
| H200 | mzPeak | off | 90, GPU off | 90 | 90 |
| H200 | mzPeak | on | 90, GPU off | 90 | 90 |
| H200 | mzML | off | 353, GPU off | 353 | 353 |
| H200 | mzML | on | 353, GPU off | 353 | 353 |
| H100 | mzPeak | off | 1, 2, 5, 10, 20, 45, 90 (twice each) | 346 | 346 |
| H100 | mzPeak | on | 1, 2, 5, 10, 20, 45, 90 (twice each) | 346 | 346 |
| H100 | mzML | off | astrocyte run, 7 searches of Table S3 (twice each) | 14 | 14 |
| A100 | mzPeak | off | 1, 2, 5, 10, 20, 45, 90 (twice each) | 346 | 346 |
| A100 | mzPeak | on | 1, 2, 5, 10, 20, 45, 90 (twice each) | 346 | 346 |
| A100 | mzPeak | off | 90, GPU off | 90 | 90 |
| A100 | mzPeak | on | 90, GPU off | 90 | 90 |
| A30 | mzPeak | off | 1, 2, 5, 10, 20, 45, 90 (twice each) | 346 | 346 |
| A30 | mzPeak | on | 1, 2, 5, 10, 20, 45, 90 (twice each) | 346 | 346 |
| A30 | mzPeak | off | 90, GPU off | 90 | 90 |
| A30 | mzPeak | on | 90, GPU off | 90 | 90 |
| RTX 5070 | mzPeak | off | 1, 2, 5, 10, 20, 45, 90 (twice each) | 346 | 346 |
| RTX 5070 | mzPeak | on | 1, 2, 5, 10, 20, 45, 90 (twice each) | 346 | 346 |
| M3 Ultra | mzPeak | off | 1, 2, 5, 10, 20, 45, 90 (twice each) | 346 | 346 |
| M3 Ultra | mzPeak | on | 1, 2, 5, 10, 20, 45, 90 (twice each) | 346 | 346 |
| M3 Ultra | mzPeak | off | 90, GPU off | 90 | 90 |
| M3 Ultra | mzPeak | on | 90, GPU off | 90 | 90 |

SHA-256 checksums of the idXML files without dates, run identifiers, file paths, the name and version of the program, and the recorded search settings, which include the GPU option. The A100 and the A30, which have the same processors, were compared with the same files of ProSE.

## Table S3. One timsTOF run (human astrocytes, PXD064202; 226,750 MS2 spectra) with other search spaces on the H100 machine (64 threads, mzML input), without mass calibration

| Search space | ProSE (s) | VerSE (s) | Speedup |
| :-- | --: | --: | --: |
| Tryptic; Oxidation (M), Acetyl (protein N-term) | 5.7 | 4.7 | 1.2 |
| as before, and Phospho (S, T, Y) | 23.8 | 5.6 | 4.2 |
| Semi-tryptic; Oxidation (M), Acetyl (protein N-term) | 31.4 | 7.9 | 4.0 |
| No enzyme, 8–12 residues, charge 1–3; Oxidation (M) | 14.8 | 4.5 | 3.3 |
| as before, and Phospho (S, T, Y) | 37.4 | 8.2 | 4.6 |
| No enzyme, 8–25 residues; Oxidation (M) | 92.9 | 9.7 | 9.6 |
| Tryptic, open (−150 to +500 Da); Oxidation (M) | 157 | 17.8 | 8.8 |

Other settings as in Methods S1. VerSE searched on the GPU, except for the tryptic search, which is so small that it stays on the CPU by default. VerSE: mean of two measurements; ProSE: one measurement.

## Table S4. Search of all 353 runs without mass calibration by different search engines on the H200 machine (96 threads, mzML input)

| Program | Rescoring | Wall time (s) | Peak RSS (GiB) |
| :-- | :-- | --: | --: |
| VerSE | Percolator | 35.0 | 119 |
| ProSE | Percolator | 2,912 | 139 |
| Sage 0.14.7 | linear discriminant analysis | 972 | 308 |
| MSFragger 4.5 | Percolator 3.7.1 | 2,146 | 371 |

Run times only. All programs received the same 20,123,215 spectra and the same proteins (settings: Methods S1). They differ in scoring and rescoring, and Sage and MSFragger skip spectra with fewer than 15 peaks (for Sage, 0.8% of the spectra in a test with three runs). Only VerSE used the GPU. Sage ran with the index setting that gave the shortest search step of five values (bucket_size 4,194,304; Methods S1). VerSE: mean of two measurements; others: one measurement.

## Table S5. Wall times (s) and peak resident set size (RSS) for the ocean metaproteomes (PXD082533) on the H200 machine

| Proteins (million) | Runs | Mass calib. | MS2 spectra in the files | ProSE | VerSE, 1st | VerSE, 2nd | Speedup | RSS, ProSE (GiB) | RSS, VerSE (GiB) |
| :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| 2.4 | 1 | off | 585,283 | 227 | 13.9 | 13.6 | 16 | 112 | 65 |
| 2.4 | 2 | off | 1,303,116 | 543 | 19.2 | 19.4 | 28 | 187 | 144 |
| 2.4 | 4 | off | 2,712,798 | 1,116 | 29.9 | 29.4 | 38 | 209 | 257 |
| 2.4 | 6 | off | 4,141,335 | 1,749 | 43.6 | 44.9 | 39 | 223 | 334 |
| 2.4 | 6 | on | 4,141,335 | 1,935 | 46.1 | 45.8 | 42 | 222 | 347 |
| 9.7 | 9 (set 1) | off | 4,774,000 | 6,964 | 51.6 | – | 135 | 356 | 481 |
| 9.7 | 9 (set 2) | off | 4,713,996 | 6,817 | 52.0 | – | 131 | 352 | 473 |
| 9.7 | 87 | off | 44,971,019 | n.m. | 595 | – | – | n.m. | 372 |

Settings and runs of the sets: Methods S1. Speedup as in Table S1. n.m., not measured; –, no second measurement. The input was in the file cache, except for the 87 runs.

## Table S7. Output formats of VerSE on the H100 machine

| Build of VerSE | Output format | 1st (s) | 2nd (s) | Peak RSS (GiB) | Output (MB) | Files |
| :-- | :-- | --: | --: | --: | --: | --: |
| 5ea5a55773 | idXML | 22.0 | 21.2 | 79 | 2,587 | 90 |
| 5ea5a55773 | idparquet | 30.0 | 29.5 | 78 | 225 | 360 |
| 5ea5a55773 | parquet | 39.4 | 39.9 | 79 | 434 | 364 |
| 531ed23b2e | idXML | 21.2 | 21.3 | 80 | 2,587 | 90 |
| 531ed23b2e | QPX | 25.3 | 24.8 | 79 | 213 | 91 |

First 90 HLA class II runs (mzPeak input) with mass calibration, 64 threads. 1st, 2nd: two measurements. idXML (option -out, the default of all other searches): one file per run. idparquet (-out): one folder with four Parquet files per run. parquet (-out_parquet): the same tables per run and once more for all runs together. QPX (-out_qpx): the format of quantms, one Parquet file per run and one for all runs together. Output: size of all files (1 MB = 2^20^ bytes). Build 5ea5a55773 is that of the times of VerSE in all other tables; the QPX output was measured with the later commit 531ed23b2e.

## Table S8. Wall times (s) of programs without GPU support for the HLA class II runs with different numbers of threads

| Processors | Input | Runs | Program | Threads | No cal., 1st | No cal., 2nd | Cal., 1st | Cal., 2nd |
| :-- | :-- | :-- | :-- | :-- | --: | --: | --: | --: |
| 2 × AMD EPYC 7543 | mzPeak | 90 | ProSE | 16 | 3,475 | – | 4,221 | – |
| 2 × AMD EPYC 7543 | mzPeak | 90 | ProSE | 32 | 2,945 | – | 3,821 | – |
| 2 × AMD EPYC 7543 | mzPeak | 90 | ProSE | 64 | 2,785 | 2,735 | 3,253 | 3,306 |
| 2 × AMD EPYC 9555 | mzML | 353 | ProSE | 96 | 2,912 | – | 3,258 | – |
| 2 × AMD EPYC 9555 | mzML | 353 | ProSE | 192 | 2,710 | – | 3,118 | – |
| 2 × AMD EPYC 9555 | mzML | 353 | Sage | 96 | 972 | – | – | – |
| 2 × AMD EPYC 9555 | mzML | 353 | Sage | 192 | 780 | – | – | – |

Same searches as in Tables S1 and S4. 1st, 2nd: measurements on different machines of the same type; –, not measured, or (Sage) no such setting. With 192 threads, two threads share a core. ProSE and Sage run on the CPU only.

## Table S9. Sets of the ocean metaproteomes that ProSE searched on the H200 machine

| Set | Runs | MS2 spectra in the files | ProSE (s) | Files compared with VerSE | Files identical |
| :-- | --: | --: | --: | --: | --: |
| 1 | 9 | 4,774,000 | 6,964 | 9 | 9 |
| 2 | 9 | 4,713,996 | 6,817 | 9 | 9 |
| 3 | 9 | 4,698,557 | 7,550 | 9 | 9 |
| 4 | 9 | 4,664,989 | 7,021 | 9 | 9 |
| 5 | 9 | 4,604,917 | 6,685 | 9 | 9 |
| all | 45 | 23,456,459 | 35,038 | 45 | 45 |

Database with every 4th protein of the study, no mass calibration, 96 threads. The sets consist of every tenth file of the 87 (parameters/runs.tsv). VerSE searched all 87 runs, which include these sets, in one call (9.9 min, Table S5); its result files were compared with those of ProSE. Sets 1 and 2 are also in Tables 2 and S5, and all five in Table S2.

## Numbers of the text

| Name | Value | Meaning |
|:--|--:|:--|
| h200_cores | 96 | threads on the H200 machine |
| h100_cores | 64 | threads on the H100 machine |
| a100_cores | 32 | threads on the A100 machine |
| ms2_all_M | 32.1 | million MS2 spectra in the 353 HLA class II runs |
| ms2_M | 20.1 | million of them searched |
| one_ms2 | 39,823 | MS2 spectra in the first run |
| hla_ms2_per_run | 91,000 | MS2 spectra per HLA class II run |
| proteins | 20,416 | human proteins |
| pep_M | 534 | million peptides, HLA class II searches |
| frag_G | 13.1 | billion entries of their fragment index |
| index_GB | 53 | size of this index in GB |
| mzpeak_GB | 108 | size of the 353 mzPeak files in GB |
| read_s | 54 | seconds to read them at 2 GB/s |
| astro_ms2 | 226,750 | MS2 spectra of the astrocyte run |
| oc_ms2_M | 45.0 | million MS2 spectra in the 87 ocean runs |
| oc_ms2_per_run | 517,000 | MS2 spectra per ocean run |
| oc16_prot | 2,422,587 | proteins of the ocean database 1/16 |
| oc16_prot_M | 2.4 | the same in million |
| oc16_pep_M | 257 | million peptides of this database |
| oc4_prot | 9,690,350 | proteins of the ocean database 1/4 |
| oc4_prot_M | 9.7 | the same in million |
| oc4_pep_M | 876 | million peptides of this database |
| oc_bytes_GB | 938 | size of the 87 ocean files in GB |
| oc_bytes_GiB | 874 | the same in GiB |
| h200_cal_cpu | 56.3 min | ProSE, 353 runs, H200 machine, with mass calibration |
| h200_cal_gpu | 35.3 s | VerSE, the same |
| h200_cal_x | 96 | speedup, the same |
| h200_nocal_cpu | 51.5 min | ProSE, 353 runs, H200 machine, without mass calibration |
| h200_nocal_gpu | 31.3 s | VerSE, the same |
| h200_nocal_x | 99 | speedup, the same |
| h200_cal_rate | 907,000 | MS2 spectra per second, VerSE, 353 runs, H200 machine, with mass calibration |
| h200_mzml_gpu | 35.0 s | VerSE, 353 runs as mzML, H200 machine, without mass calibration |
| h200_90_x | 66 | speedup, 90 runs, H200, with mass calibration |
| h100_90_x | 49 | speedup, 90 runs, H100, with mass calibration |
| a100_90_x | 117 | speedup, 90 runs, A100, with mass calibration |
| a30_90_x | 64 | speedup, 90 runs, A30, with mass calibration |
| rtx5070_90_x | 30 | speedup, 90 runs, RTX 5070, with mass calibration |
| studio_90_x | 35 | speedup, 90 runs, M3 Ultra, with mass calibration |
| one_min | 1.2 | smallest speedup for a single run |
| one_max | 2.0 | largest speedup for a single run |
| cpu_90_cal | 13.5 min | ProSE, 90 runs, H200 machine, with mass calibration |
| gpu_off_90 | 68.9 s | VerSE without its GPU, the same |
| gpu_off_x | 12 | speedup of VerSE without its GPU, the same |
| h200_90_gpu | 12.3 s | VerSE, the same |
| spread | 19 | largest difference between two measurements of VerSE, five or more HLA class II runs (%) |
| oc_spread | 3 | the same for the ocean runs (%) |
| h200_rss | 124 | peak memory in GiB, VerSE, 353 runs as mzML, with mass calibration |
| cpu_rss | 139 | the same for ProSE |
| gpu_off_rss | 175 | the same for VerSE without its GPU |
| h200_rss_mzpeak | 144 | peak memory in GiB, VerSE, 353 runs as mzPeak, with mass calibration |
| cpu_rss_mzpeak | 138 | the same for ProSE |
| sage_min | 16.2 min | Sage, 353 runs, 96 threads |
| msf_min | 35.8 min | MSFragger with Percolator, the same |
| sage192 | 13.0 min | Sage, 192 threads |
| cpu192_cal | 52.0 min | ProSE, 192 threads, with mass calibration |
| cpu192_nocal | 45.2 min | ProSE, 192 threads, without mass calibration |
| sage_skip | 0.8 | spectra that Sage skips in the test with three runs (%) |
| oc16_1_x | 16 | speedup, 1 ocean run, database 1/16 |
| oc16_6_x | 39 | speedup, 6 runs |
| oc16_6_cal_x | 42 | speedup, 6 runs, with mass calibration |
| oc_b0_cpu | 116 min | ProSE, set 1 of 9 ocean runs, database 1/4 |
| oc_b0_gpu | 51.6 s | VerSE, the same |
| oc_b0_x | 135 | speedup, the same |
| oc_b1_cpu | 114 min | ProSE, set 2 of 9 ocean runs, database 1/4 |
| oc_b1_gpu | 52.0 s | VerSE, the same |
| oc_b1_x | 131 | speedup, the same |
| oc_all_gpu | 9.9 min | VerSE, 87 ocean runs, database 1/4 |
| oc_rss | 372 | its peak memory in GiB |
| oc_rss_max | 481 | largest peak memory in GiB, VerSE, searches with database 1/4 |
| oc_rss_prose | 356 | largest peak memory in GiB, ProSE, searches with database 1/4 |
| oc_sets_h | 9.7 | ProSE, five sets of nine ocean runs together, in h |
| oc_sets_files | 45 | their result files, compared with the search of all 87 runs with VerSE |
| tryptic_cpu | 5.7 s | ProSE, astrocyte run, tryptic search |
| tryptic_gpu | 4.7 s | VerSE, the same |
| tryptic_x | 1.2 | speedup, astrocyte run, search tryptic |
| phospho_x | 4.2 | speedup, astrocyte run, search phospho |
| hla2_x | 9.6 | speedup, astrocyte run, search hla2 |
| open_x | 8.8 | speedup, astrocyte run, search open |
| ident_files | 8,517 | result files compared (Table S2) |
| ident_same | 8,517 | of these, identical |
| prof_cpu | 90 | CPU samples in the counting of shared fragments (%), build of VerSE with the counting function of ProSE |
| h100_busy | 58 | busy CPU cores in the search phase, H100 machine |
| h100_gpu | 44 | load of the GPU in the search phase, H100 machine (%) |
| h200_gpu | 61 | the same, H200 machine (%) |
| h200_start | 4 s | start of the search phase, H200 machine |
| cpu_top_share | 14 | CPU samples of its search phase in the deisotoping (%) |
| h200_cpu_s | 2,662 | CPU time in s, VerSE, 353 runs, H200 machine, with mass calibration |
| h200_floor | 27.7 s | this time divided by the number of threads |
