# VerSE

**VERy fast peptide Search Engine**

VerSE identifies peptides in mass spectra (MS/MS). It searches on the GPU, on NVIDIA cards (CUDA) and on Apple silicon (Metal), or on the CPU. VerSE continues ProSE, the peptide search engine of [OpenMS](https://www.openms.org/): it runs the same search with the same options, but faster. The results are those of ProSE, except for a few corrections, which the [CHANGELOG](CHANGELOG) lists under VerSE 1.0.1. Searches of many files are faster without a GPU as well.

The repository contains the development version of OpenMS of 27 December 2026 (commit [`27484a5507`](https://github.com/OpenMS/OpenMS/commit/27484a5507)) with VerSE in place of ProSE. VerSE 1.0.2 gives the results of VerSE 1.0.1, except for some searches of very large databases (see *Limits*). The results of VerSE 1.0.0 differ slightly. Search all files of a study with the same version. This is not an official OpenMS release.

## Speed

90 HLA class II runs, unspecific search of the human proteome (peptides of 8 to 25 residues) with mass calibration, which is on by default. ProSE is that of the OpenMS development version of 24 December 2026 (on the Mac, of 27 December), without changes. It searches on the CPU only and ran with the number and placement of threads that was the fastest of those tested on each computer. The times of VerSE were measured with VerSE 1.0.0 and one thread per CPU core.

| Computer | GPU | ProSE: CPU cores (threads) | ProSE (s) | VerSE: CPU cores | VerSE (s) | Speedup |
|---|---|---|---|---|---|---|
| Server | NVIDIA H200, 141 GB | 96 (192) | 796 | 96 | 12.3 | 65× |
| Server | NVIDIA H100, 80 GB | 112 (112) | 921 | 64 | 21.2 | 43× |
| Server | NVIDIA A100, 80 GB | 32 (64) | 2,184 | 32 | 32.6 | 67× |
| Server | NVIDIA A30, 24 GB | 32 (64) | 2,184 | 64 | 50.8 | 43× |
| Mac Studio | Apple M3 Ultra | 32 (28) | 1,584 | 32 | 44.6 | 35× |
| Windows PC | NVIDIA RTX 5070, 12 GB | 12 (24) | 6,851 | 12 | 274 | 25× |
| Server | none | 32 (64) | 2,184 | 64 | 138 | 16× |

- Times with a GPU are means of two searches. The other times come from one search, that of ProSE from its fastest.
- The time of ProSE in the rows for the A100, the A30, and the server without a GPU was measured on a server with the same two processors of 32 cores each. ProSE is faster there on one processor than on both.
- On the Windows PC, ProSE ran with `-Search:low_memory`, the faster of the two settings tested that fit into the memory. VerSE used the memory allocator mimalloc and `OMP_WAIT_POLICY=PASSIVE`; the packages from VerSE 1.0.1 on do both by themselves. The package of VerSE 1.0.0 did not contain mimalloc and took 1,211 s.

The speedup grows with the number of runs. On these computers with a GPU, VerSE searches a single run 1.1 to 2 times as fast as ProSE and ten runs 15 to 26 times as fast; 353 runs take 35 s instead of 56 min on the server with the H200. Tryptic searches and searches of small databases gain less: without a GPU, a tryptic run with 226,750 spectra takes 4.3 s instead of 6.6 s on a server with 64 CPU cores.

Without a GPU, an unspecific search of a few files (one to three in our tests) can take longer than with ProSE and `-Search:low_memory` if the free memory does not hold the whole index. With `-Search:low_memory true`, VerSE is as fast (see *Memory* below).

[`benchmarks/verse`](benchmarks/verse/README.md) contains the measurements of VerSE 1.0.0, the parameters, and the scripts. The tables there still show earlier measurements of ProSE, most of them slower than those above, so most speedups there are higher.

## Install

The [releases](https://github.com/okohlbacher/VerSE/releases) contain the program for the command line. [VerSE desktop](https://github.com/okohlbacher/VerSE-gui/releases) is an application with a graphical user interface that includes it.

| System | GPU | Needs |
|---|---|---|
| Linux, x86-64 (Ubuntu 22.04 or later, or another system with glibc 2.35 or later) | NVIDIA | driver 570 or later |
| Windows 10 or 11, x86-64 | NVIDIA | driver 572 or later |
| macOS 15 or later, Apple silicon | the GPU of the processor | nothing else |
| Linux, ARM (as above) | none, searches on the CPU | nothing else |

Tested with NVIDIA A30, A100, H100, H200, and RTX 5070 and with Apple M3 Ultra and M4 Max. The CUDA toolkit is needed only to build the program. Without a usable GPU, VerSE searches on the CPU.

Unpack the archive; the program is `bin/VerSE` in the folder `verse`.

- The macOS package is signed and notarized by Apple. macOS checks it online at the first start.
- To read Thermo `.raw` files, set the environment variable `DOTNET_ROOT` to the path of the folder `verse/dotnet`.

## Use

    VerSE -in run1.mzML run2.mzML -out run1.idXML run2.idXML -database human.fasta -threads 0

- **Give all files of a study to one call.** The fragment index is then built once, and the next file is read during a search; with 12 or more threads, several files are also searched and rescored at the same time.
- **`-threads 0`** uses all CPU cores; the default is one thread. The CPU cores still do the reading, the final scoring, and the rescoring, so their number matters with a GPU as well.
- **Coming from ProSE:** replace `ProSE` by `VerSE` in the command. The options are the same, except that `-Search:low_memory` needs a value (`auto`, `true`, or `false`). VerSE takes parameter files (`-ini`) of ProSE. A file written by ProSE or by VerSE 1.0.0 contains their values of `low_memory` and `rescoring:use_pi0`; remove these two entries to get the defaults of this version. In the results, `VerSE` takes the place of `ProSE`: as the search engine of runs without rescoring, and in the meta value `percolator` of rescored runs (the default), whose search engine is `Percolator`.
- **Output:** `-out` writes one idXML file per run. `-out_qpx DIR` writes the results as Parquet tables in the [QPX](https://github.com/bigbio/qpx) format instead; for large results, these take less than a tenth of the space.
- **`-Search:gpu auto`** is the default: open searches and large closed searches use the GPU, small closed searches the CPU. NVIDIA cards of the GTX and RTX 20 series cannot run open searches; the CPU does these. `always` uses the GPU for every search and stops with an error if there is none; `off` searches on the CPU.
- **Several GPUs:** by default, VerSE uses one NVIDIA card, the one with the most free memory. To use several cards, list them in `CUDA_VISIBLE_DEVICES`, e.g. `CUDA_VISIBLE_DEVICES=0,1`; cards whose memory another program uses are left out. A short open search uses fewer cards than listed.
- **Memory:** VerSE splits the database into parts if the main memory does not hold its index. If only the memory of the GPU is too small, VerSE splits the database if there is enough to search: three files, or more if there are many parts. On NVIDIA cards, one or two large files with 150,000 MS/MS spectra in total are also enough for a few parts. With less, the GPU searches without an index. The log states the plan and the reason. For an unspecific search of few spectra on the CPU, VerSE uses an index that needs less memory instead (`-Search:low_memory auto`), if that is faster. In a SLURM job, VerSE takes the requested memory as its limit.

`VerSE --helphelp` lists all options.

## Build

As for [OpenMS](https://openms.readthedocs.io), with these additional CMake options:

| Option | Default | |
|---|---|---|
| `WITH_CUDA` | on if a working CUDA toolkit (12 or later) is found | Linux and Windows |
| `WITH_METAL` | on for Apple silicon | needs no additional software |
| `WITH_MIMALLOC` | off | Windows: allocates memory through mimalloc, as the released package does |

## Limits

- The GPU finds and preselects the candidates; the CPU computes the final scores and rescores the hits. For many small files, this can take longer than the search itself.
- If the database is split into more than 8 parts, or into any number of parts with `-Search:calibration:recalibrate curve`, the masses are calibrated on a sample of the database, which changes about 1 % of the identifications. The number of parts depends on the memory and on the version of VerSE; the log states it.
- A file with fewer than 100 target PSMs has none at 1 % FDR, and one with slightly more can have none as well, because q-values are (decoys + 1) / targets. The log names such files.
- If the memory limit of a job is far below what the search needs, the system can still end VerSE without an error message.
- AMD and Intel GPUs are not supported.

## Licence and citation

OpenMS and this version are free software under the three-clause BSD licence. Please cite OpenMS: Pfeuffer, J., Bielow, C., Wein, S. *et al.* OpenMS 3 enables reproducible analysis of large-scale mass spectrometry data. *Nat Methods* (2024), [doi:10.1038/s41592-024-02197-7](https://doi.org/10.1038/s41592-024-02197-7).

The original README of OpenMS follows.

---

OpenMS
=======

[![License (3-Clause BSD)](https://img.shields.io/badge/License-BSD%203--Clause-blue.svg?logo=data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiPz4NCjwhLS0gR2VuZXJhdG9yOiBBZG9iZSBJbGx1c3RyYXRvciAyNC4xLjEsIFNWRyBFeHBvcnQgUGx1Zy1JbiAuIFNWRyBWZXJzaW9uOiA2LjAwIEJ1aWxkIDApICAtLT4NCjxzdmcgdmVyc2lvbj0iMS4xIiBpZD0iTGF5ZXJfMSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIiB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgeD0iMHB4IiB5PSIwcHgiDQoJIHZpZXdCb3g9IjAgMCA1MTIgNTEyIiBzdHlsZT0iZW5hYmxlLWJhY2tncm91bmQ6bmV3IDAgMCA1MTIgNTEyOyIgeG1sOnNwYWNlPSJwcmVzZXJ2ZSI+DQo8Zz4NCgk8cGF0aCBkPSJNMCwyNjcuMkMyLjQsMTI2LjksMTAwLjYsMjcuMSwyMjAuOCwxMUMzNjQuMS04LjIsNDg0LjcsODkuMyw1MDcuOSwyMTguNmMyMiwxMjIuNy00NS40LDIzNy41LTE1Ni41LDI4Mi45DQoJCWMtOS42LDMuOS0xNC45LDEuOC0xOC42LTcuOWMtMTguNC00Ny44LTM2LjgtOTUuNy01NS4xLTE0My41Yy0zLjItOC40LTEtMTMuNiw3LjItMTcuNGMyNS0xMS40LDQwLjYtMzAuNCw0NC43LTU3LjYNCgkJYzMuMS0yMC4yLTIuMy00MC44LTE0LjktNTYuOWMtMTIuNi0xNi4xLTMxLjQtMjYuMi01MS44LTI4Yy00MC4zLTMuNS03NC4xLDI0LjUtODAsNjEuNmMtNS40LDM0LjEsMTEuNSw2NS44LDQzLjMsODAuMg0KCQljOS45LDQuNSwxMS45LDguOSw4LjEsMTljLTE4LjUsNDguMS0zNyw5Ni4zLTU1LjQsMTQ0LjVjLTIuNyw3LjEtOC42LDkuNi0xNiw2LjdjLTU0LjMtMjEtMTA0LjctNjMtMTM1LjEtMTIyLjkNCgkJQzIsMzI4LjYsMS43LDI4OC44LDAsMjY3LjJMMCwyNjcuMnogTTIxLjYsMjY1LjJDMjIsMjcyLDIyLjIsMjgwLDIyLjksMjg4YzYuNSw3NC4zLDUxLjIsMTQ4LjIsMTM1LjMsMTg5LjENCgkJYzMuMywxLjUsNC41LDAuOCw1LjgtMi40YzE1LjQtNDAuNCwzMC45LTgwLjgsNDYuNS0xMjEuMWMxLjMtMy40LDAuNi01LTIuNS02LjljLTMyLjYtMjAuNi00OC44LTUwLjEtNDcuMS04OC44DQoJCWMxLTIyLjMsOS42LTQxLjgsMjQuNi01OC4xYzMxLTMzLjgsNzkuNS00MS4xLDExOS4zLTE4LjJjMzIuOSwxOSw1MS4yLDU1LjcsNDYuNyw5My4zYy0zLjcsMzEuNi0xOS45LDU1LjctNDcuMiw3Mi4xDQoJCWMtMi44LDEuNy0zLjYsMy0yLjQsNi4yYzE1LjcsNDAuNSwzMS4zLDgxLDQ2LjcsMTIxLjVjMS4yLDMuMiwyLjUsMy45LDUuOCwyLjRjMzYuNy0xNy4xLDY3LjMtNDEuNiw5MS03NC4zDQoJCUM0ODEuMiwzNTMsNDk2LDI5Ny41LDQ4OSwyMzYuNUM0NzQuOCwxMTUuMSwzNjUuNywxNC43LDIyNS4xLDMyQzExNS42LDQ1LjQsMjMuNSwxMzcuOCwyMS42LDI2NS4yTDIxLjYsMjY1LjJ6Ii8+DQo8L2c+DQo8L3N2Zz4NCg==&style=flat-square)](http://opensource.org/licenses/BSD-3-Clause)
[![Project Stats](https://www.openhub.net/p/open-ms/widgets/project_thin_badge.gif)](https://www.openhub.net/p/open-ms)
[![Discord Shield](https://img.shields.io/discord/832282841836159006?style=flat-square&message=Discord&color=5865F2&logo=Discord&logoColor=FFFFFF&label=Discord)](https://discord.gg/4TAGhqJ7s5)
[![Gitter](https://img.shields.io/static/v1?style=flat-square&message=on%20Gitter&color=ED1965&logo=Gitter&logoColor=FFFFFF&label=Chat)](https://gitter.im/OpenMS/OpenMS?utm_source=badge&utm_medium=badge&utm_campaign=pr-badge)
[![Install with bioconda](https://img.shields.io/conda/v/bioconda/pyopenms?color=44A833&logo=Anaconda&style=flat-square&label=Install%20with%20bioconda)](http://bioconda.github.io/recipes/openms-meta/README.html)
[![Install with conda](https://img.shields.io/conda/v/openms/pyopenms?color=44A833&label=Install%20with%20conda%3A%3Aopenms&logo=Anaconda&style=flat-square)](https://anaconda.org/openms)
[![Documentation](https://img.shields.io/static/v1?style=flat-square&message=ReadTheDocs&color=2C4AA8&logo=ReadTheDocs&logoColor=FFFFFF&label=Documentation)](https://openms.readthedocs.io)
[![API docs](https://img.shields.io/static/v1?style=flat-square&message=Doxygen&color=2C4AA8&logo=ReadTheDocs&logoColor=FFFFFF&label=API%20docs)](https://archive.openms.de/openms/Documentation/release/latest/html/index.html)
[![Open in Dev Containers](https://img.shields.io/static/v1?label=Dev%20Containers&message=Open&color=blue&logo=data:image/svg%2bxml;base64,PHN2ZyB3aWR0aD0iMTAwIiBoZWlnaHQ9IjEwMCIgZmlsbD0ibm9uZSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj48bWFzayBpZD0iYSIgbWFzay10eXBlPSJhbHBoYSIgbWFza1VuaXRzPSJ1c2VyU3BhY2VPblVzZSIgeD0iMCIgeT0iMCIgd2lkdGg9IjEwMCIgaGVpZ2h0PSIxMDAiPjxwYXRoIGZpbGwtcnVsZT0iZXZlbm9kZCIgY2xpcC1ydWxlPSJldmVub2RkIiBkPSJNNzEgOTloNWwyMC0xMGMzLTEgNC0zIDQtNVYxNmMwLTItMS00LTQtNUw3NiAxYTYgNiAwIDAgMC03IDFMMjkgMzggMTIgMjVIN2wtNiA1djZsMTUgMTRMMSA2NHY2bDYgNWg1bDE3LTEzIDQwIDM2IDIgMVptNC03Mkw0NSA1MGwzMCAyM1YyN1oiIGZpbGw9IiNmZmYiLz48L21hc2s+PGcgbWFzaz0idXJsKCNhKSI+PHBhdGggZD0iTTk2IDExIDc2IDFjLTMtMS01LTEtNyAxTDEgNjRjLTIgMS0yIDQgMCA2bDYgNWg1bDgxLTYyYzMtMiA3IDAgNyA0di0xYzAtMi0xLTQtNC01WiIgZmlsbD0iIzAwNjVBOSIvPjxnIGZpbHRlcj0idXJsKCNiKSI+PHBhdGggZD0iTTk2IDg5IDc2IDk5Yy0zIDEtNSAxLTctMUwxIDM2Yy0yLTEtMi00IDAtNmw2LTVoNWw4MSA2MmMzIDIgNyAwIDctNHYxYzAgMi0xIDQtNCA1WiIgZmlsbD0iIzAwN0FDQyIvPjwvZz48ZyBmaWx0ZXI9InVybCgjYykiPjxwYXRoIGQ9Ik03NiA5OWMtMyAxLTUgMS03LTEgMiAyIDYgMSA2LTNWNWMwLTQtNC01LTYtMyAyLTIgNC0yIDctMWwyMCAxMGMzIDEgNCAzIDQgNXY2OGMwIDItMSA0LTQgNUw3NiA5OVoiIGZpbGw9IiMxRjlDRjAiLz48L2c+PHBhdGggZmlsbC1ydWxlPSJldmVub2RkIiBjbGlwLXJ1bGU9ImV2ZW5vZGQiIGQ9Ik03MSA5OWg1bDIwLTEwYzMtMSA0LTMgNC01VjE2YzAtMi0xLTQtNC01TDc2IDFhNiA2IDAgMCAwLTcgMUwyOSAzOCAxMiAyNUg3bC02IDVjLTIgMi0yIDUgMCA2bDE1IDE0TDEgNjRjLTIgMS0yIDQgMCA2bDYgNWg1bDE3LTEzIDQwIDM2IDIgMVptNC03Mkw0NSA1MGwzMCAyM1YyN1oiIGZpbGw9InVybCgjZCkiIHN0eWxlPSJtaXgtYmxlbmQtbW9kZTpvdmVybGF5IiBvcGFjaXR5PSIuMyIvPjwvZz48ZGVmcz48ZmlsdGVyIGlkPSJiIiB4PSItOCIgeT0iMTYiIHdpZHRoPSIxMTYuNyIgaGVpZ2h0PSI5Mi4yIiBmaWx0ZXJVbml0cz0idXNlclNwYWNlT25Vc2UiIGNvbG9yLWludGVycG9sYXRpb24tZmlsdGVycz0ic1JHQiI+PGZlRmxvb2QgZmxvb2Qtb3BhY2l0eT0iMCIgcmVzdWx0PSJCYWNrZ3JvdW5kSW1hZ2VGaXgiLz48ZmVDb2xvck1hdHJpeCBpbj0iU291cmNlQWxwaGEiIHZhbHVlcz0iMCAwIDAgMCAwIDAgMCAwIDAgMCAwIDAgMCAwIDAgMCAwIDAgMTI3IDAiLz48ZmVPZmZzZXQvPjxmZUdhdXNzaWFuQmx1ciBzdGREZXZpYXRpb249IjQuMiIvPjxmZUNvbG9yTWF0cml4IHZhbHVlcz0iMCAwIDAgMCAwIDAgMCAwIDAgMCAwIDAgMCAwIDAgMCAwIDAgMC4yNSAwIi8+PGZlQmxlbmQgbW9kZT0ib3ZlcmxheSIgaW4yPSJCYWNrZ3JvdW5kSW1hZ2VGaXgiIHJlc3VsdD0iZWZmZWN0MV9kcm9wU2hhZG93Ii8+PGZlQmxlbmQgaW49IlNvdXJjZUdyYXBoaWMiIGluMj0iZWZmZWN0MV9kcm9wU2hhZG93IiByZXN1bHQ9InNoYXBlIi8+PC9maWx0ZXI+PGZpbHRlciBpZD0iYyIgeD0iNjAiIHk9Ii04IiB3aWR0aD0iNDcuOSIgaGVpZ2h0PSIxMTYuMiIgZmlsdGVyVW5pdHM9InVzZXJTcGFjZU9uVXNlIiBjb2xvci1pbnRlcnBvbGF0aW9uLWZpbHRlcnM9InNSR0IiPjxmZUZsb29kIGZsb29kLW9wYWNpdHk9IjAiIHJlc3VsdD0iQmFja2dyb3VuZEltYWdlRml4Ii8+PGZlQ29sb3JNYXRyaXggaW49IlNvdXJjZUFscGhhIiB2YWx1ZXM9IjAgMCAwIDAgMCAwIDAgMCAwIDAgMCAwIDAgMCAwIDAgMCAwIDEyNyAwIi8+PGZlT2Zmc2V0Lz48ZmVHYXVzc2lhbkJsdXIgc3RkRGV2aWF0aW9uPSI0LjIiLz48ZmVDb2xvck1hdHJpeCB2YWx1ZXM9IjAgMCAwIDAgMCAwIDAgMCAwIDAgMCAwIDAgMCAwIDAgMCAwIDAuMjUgMCIvPjxmZUJsZW5kIG1vZGU9Im92ZXJsYXkiIGluMj0iQmFja2dyb3VuZEltYWdlRml4IiByZXN1bHQ9ImVmZmVjdDFfZHJvcFNoYWRvdyIvPjxmZUJsZW5kIGluPSJTb3VyY2VHcmFwaGljIiBpbjI9ImVmZmVjdDFfZHJvcFNoYWRvdyIgcmVzdWx0PSJzaGFwZSIvPjwvZmlsdGVyPjxsaW5lYXJHcmFkaWVudCBpZD0iZCIgeDE9IjQ5LjkiIHkxPSIuMyIgeDI9IjQ5LjkiIHkyPSI5OS43IiBncmFkaWVudFVuaXRzPSJ1c2VyU3BhY2VPblVzZSI+PHN0b3Agc3RvcC1jb2xvcj0iI2ZmZiIvPjxzdG9wIG9mZnNldD0iMSIgc3RvcC1jb2xvcj0iI2ZmZiIgc3RvcC1vcGFjaXR5PSIwIi8+PC9saW5lYXJHcmFkaWVudD48L2RlZnM+PC9zdmc+)](https://vscode.dev/redirect?url=vscode://ms-vscode-remote.remote-containers/cloneInVolume?url=https://github.com/OpenMS/OpenMS)

[OpenMS](http://www.openms.org/)
is an open-source software C++ library for LC-MS data management and
analyses. It offers an infrastructure for rapid development of mass
spectrometry-related software. OpenMS is free software available under the
three-clause BSD license and runs under Windows, macOS, and Linux.

It comes with a vast variety of pre-built and ready-to-use tools for proteomics
and metabolomics data analysis (TOPPTools). Powerful 1D, 2D and 3D
visualization (TOPPView), the workflow editor TOPPAS and the other graphical
tools are developed in the companion repository
[OpenMS-TOPP-GUI](https://github.com/OpenMS/OpenMS-TOPP-GUI) and installed on top of OpenMS.

OpenMS offers analyses for various quantitation protocols, including label-free
quantitation, SILAC, iTRAQ, TMT, SRM, SWATH, etc.

It provides built-in algorithms for de novo identification and database search,
as well as adapters to other state-of-the-art tools like Comet, etc.
It supports easy integration of OpenMS built tools into workflow
engines like nextflow, Galaxy, and TOPPAS via the TOPPTools concept and
a unified parameter handling via a 'common tool description' (CTD) scheme.

With pyOpenMS, OpenMS offers Python bindings to a large part of the OpenMS API
to enable rapid algorithm development. OpenMS supports the Proteomics Standard
Initiative (PSI) formats for MS data. The main contributors of OpenMS are
currently the Eberhard-Karls-Universität in Tübingen, the Freie Universität
Berlin, and the ETH Zürich.

![Alt](https://repobeats.axiom.co/api/embed/f6f2225d0071dd56f77a66c997ea89c1396a035d.svg "Repobeats analytics image")

Table of Contents
--------
- [Features](#features)
- [Documentation](#documentation)
- [Building OpenMS](#building-openms)
- [Citation](#citation)

Features
--------
- Core C++ library under three-clause BSD licence using modern C++23
- Python bindings to the C++ API through pyOpenMS
- Major community file formats supported (mzML, mzXML, mzIdentXML, pepXML, mzTab, etc.)
- Over 150+ individual analysis tools (TOPP Tools), covering most MS and LC-MS data processing and mining tasks
- Powerful 1D, 2D and 3D visualization tools (TOPPView, from [OpenMS-TOPP-GUI](https://github.com/OpenMS/OpenMS-TOPP-GUI))
- Support for most MS identification and quantification workflows (targeted, DIA, label-free, isobaric and stable isotope labelled)
- Support for all major platforms (Windows [10, 11], macOS and Linux)

Documentation
-------------

Users and developers should start by reading the [OpenMS documentation](https://openms.readthedocs.io/en/latest) on ReadTheDocs (RTD).
The OpenMS API reference and advanced developer doxygen documentation can be browsed [here](https://archive.openms.de/openms/Documentation/release/latest/html/index.html).

The OpenMS RTD documentation aims at being an entry point for users and developers alike. It is trying to be mostly version-independent and therefore
only consists of one main branch. We may introduce tags for older releases in the future.

The OpenMS API reference has several endpoints:

1. [`nightly`](https://archive.openms.de/openms/Documentation/nightly/latest/html/index.html): OpenMS API reference and advanced developer documentation of nightly releases.
2. [`release/latest`](https://archive.openms.de/openms/Documentation/release/latest/html/index.html) : OpenMS API reference and advanced developer documentation of latest stable release.
3. [`release/${version}`](https://archive.openms.de/openms/Documentation/release/) : OpenMS API reference and advanced developer documentation of a specific release, from 3.6.0 on. Older releases are on [abibuilder](https://abibuilder.cs.uni-tuebingen.de/archive/openms/Documentation/release/).

Documentation for the Python bindings pyOpenMS can be found on the [pyOpenMS online documentation](https://pyopenms.readthedocs.io).

Building OpenMS
--------

For developers who want to build OpenMS from source:

- [Build on Linux](https://archive.openms.de/openms/Documentation/release/latest/html/install_linux.html) - Build instructions for Linux.
- [Build on Windows](https://archive.openms.de/openms/Documentation/release/latest/html/install_win.html) - Build instructions for Windows.
- [Build on macOS](https://archive.openms.de/openms/Documentation/release/latest/html/install_mac.html) - Build instructions for macOS.

The CMake presets build the third-party libraries with [vcpkg](https://vcpkg.io), as CI does: clone with
`--recurse-submodules` (or run `git submodule update --init vcpkg`) and configure with a preset, e.g.
`cmake --preset linux-x64-release` (`cmake --list-presets` lists them). Without a preset, OpenMS takes its
dependencies from system packages and `CMAKE_PREFIX_PATH` (`OPENMS_USE_VCPKG=OFF`, the default).

For more detailed instructions, see the [Developer Tutorial](https://archive.openms.de/openms/Documentation/release/latest/html/developer_tutorial.html).

Citation
--------
Please cite:

Pfeuffer, J., Bielow, C., Wein, S. et al. OpenMS 3 enables reproducible analysis of large-scale mass spectrometry data, Nat Methods 21, 365–367 (2024). https://doi.org/10.1038/s41592-024-02197-7

The file [AUTHORS](AUTHORS) contains a list of all authors who worked on OpenMS.
