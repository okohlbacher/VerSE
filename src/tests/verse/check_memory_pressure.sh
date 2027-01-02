#!/usr/bin/env bash
# Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
# SPDX-License-Identifier: BSD-3-Clause
# Exercise the CPU file queue with and without room for read-ahead. SLURM_MEM_PER_NODE
# changes the planner's estimate only. No allocation limit is imposed on the process.
set -euo pipefail
bin=$(cd "$1/bin" && pwd)
data=$(cd "$(dirname "$0")/../topp" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
export OPENMS_FAST_EXIT=0 OPENMS_DISABLE_UPDATE_CHECK=1 OMP_PROC_BIND=false
export OMP_NUM_THREADS=12 OMP_WAIT_POLICY=passive OPENBLAS_NUM_THREADS=1
unset SLURM_MEM_PER_CPU SLURM_MEM_PER_NODE
for run in {1..5}; do cp "$data/SimpleSearchEngine_1.mzML" "run$run.mzML"; done
for mode in regular constrained; do
  if [[ $mode == constrained ]]; then export SLURM_MEM_PER_NODE=1; fi
  "$bin/VerSE" -test -threads 12 -Search:rescore false -Search:gpu off -Search:low_memory false \
    -ini "$data/VerSE_1.ini" -in run*.mzML -out_qpx "$work/$mode" -database "$data/SimpleSearchEngine_1.fasta"
done
for run in {1..5}; do
  table="runs/run$run.psm.parquet"
  "$bin/ParquetDiff" -in1 "regular/$table" -schema psm -min_rows 3
  "$bin/ParquetDiff" -in1 "regular/$table" -in2 "constrained/$table"
done
