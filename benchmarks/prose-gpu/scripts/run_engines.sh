#!/bin/bash
# Searches the mzML files of the set hla2 with Sage or with MSFragger and Percolator, and times them (Linux; GNU time).
#   run_engines.sh sage      SAGE          human-swissprot.fasta        OUT THREADS RUN.mzML...
#   run_engines.sh msfragger MSFRAGGER.jar human-swissprot-decoys.fasta OUT THREADS RUN.mzML...
# Versions in the note: Sage 0.14.7, MSFragger 4.5 (needs a licence from its authors), Percolator 3.7.1 (in the PATH), Java 21.
# Percolator runs on THREADS/3 files at a time with 3 threads each. XMX: memory for Java (default 900G).
# MSFragger writes its .pin files next to the mzML files.
set -euo pipefail
[ $# -ge 6 ] || { sed -n '2,7p' "$0"; exit 1; }
engine=$1 program=$2 fasta=$(realpath "$3") out=$4 threads=$5; shift 5; parameters=$(realpath "$(dirname "$0")/../parameters")
mkdir -p "$out"; out=$(realpath "$out"); cat "$fasta" "$@" > /dev/null   # file cache
timed() { local name=$1; shift; /usr/bin/time -f "$name\t%e s\t%M kB" -a -o "$out/times.tsv" "$@" > "$out/$name.log" 2>&1; }
case $engine in
  sage)
    RAYON_NUM_THREADS=$threads timed sage "$program" --disable-telemetry-i-dont-want-to-improve-sage -f "$fasta" -o "$out" "$parameters/sage.json" "$@";;
  msfragger)
    rm -f "$fasta"*.pepindex   # an index of an earlier search would shorten the time
    sed -e "s#= DATABASE#= $fasta#" -e "s/^num_threads = .*/num_threads = $threads/" "$parameters/fragger.params" > "$out/fragger.params"
    timed msfragger java -Xmx"${XMX:-900G}" -jar "$program" "$out/fragger.params" "$@"
    rescore() { percolator --only-psms --no-terminate --post-processing-tdc --no-analytics --num-threads 3 --protein-decoy-pattern rev_ \
      --results-psms "$1_target_psms.tsv" --decoy-results-psms "$1_decoy_psms.tsv" "$1.pin"; }; export -f rescore
    printf '%s\0' "${@%.mzML}" > "$out/runs.list"
    timed percolator xargs -0 -a "$out/runs.list" -P $((threads / 3)) -I{} bash -c 'rescore "$1"' _ {};;
  *) sed -n '2,7p' "$0"; exit 1;;
esac
cat "$out/times.tsv"
