#!/bin/bash
# Conversion of the spectra files with FileConverter and FileFilter of OpenMS (both in the PATH).
#   convert.sh ms2  IN.d|IN.raw OUT   mzPeak with the MS2 spectra only (sets hla2, ocean6)
#   convert.sh all  IN.raw      OUT   mzPeak with all spectra (set ocean87)
#   convert.sh ms2ml IN.d       OUT   mzML with the MS2 spectra only (set astrocyte)
#   convert.sh mzml IN.mzpeak   OUT   mzML without the spectra of charge 1+, for the comparison with Sage and MSFragger (set hla2)
# OUT is a folder. Unpack .d.tar and .d.tar.gz first.
set -euo pipefail
[ $# = 3 ] || { sed -n '2,7p' "$0"; exit 1; }
in=${2%/} out=$3; name=$(basename "${in%.*}"); mkdir -p "$out"; tmp=$(mktemp -d "$out/tmp.XXXXXX"); trap 'rm -rf "$tmp"' EXIT
export OPENMS_DISABLE_UPDATE_CHECK=1 LC_ALL=C
case $1 in
  all) FileConverter -in "$in" -out "$tmp/x.mzpeak"; mv "$tmp/x.mzpeak" "$out/$name.mzpeak";;
  ms2) FileConverter -in "$in" -out "$tmp/a.mzML"; FileFilter -in "$tmp/a.mzML" -out "$tmp/b.mzML" -peak_options:level 2
       FileConverter -in "$tmp/b.mzML" -out "$tmp/x.mzpeak"; mv "$tmp/x.mzpeak" "$out/$name.mzpeak";;
  ms2ml) FileConverter -in "$in" -out "$tmp/a.mzML"; FileFilter -in "$tmp/a.mzML" -out "$tmp/b.mzML" -peak_options:level 2; mv "$tmp/b.mzML" "$out/$name.mzML";;
  mzml) FileConverter -in "$in" -out "$tmp/a.mzML"
       FileFilter -in "$tmp/a.mzML" -out "$tmp/b.mzML" -peak_options:rm_pc_charge 1 6 7 8 9 10
       # MSFragger needs consecutive scan numbers
       perl -pe 's/(<spectrum .*?\bid=")[^"]*/$1 . "scan=" . ++$n/e;
                 s/accession="MS:1002818" name="Bruker TDF nativeID format"/accession="MS:1000776" name="scan number only nativeID format"/' "$tmp/b.mzML" > "$tmp/c.mzML"
       FileFilter -in "$tmp/c.mzML" -out "$tmp/x.mzML" -peak_options:zlib_compression true
       # MSFragger stops at an instrument without a name. The replacement has the same length, so the index of the file stays valid.
       sed 's#<cvParam cvRef="MS" accession="MS:1000031" name="instrument model" />#<cvParam cvRef="MS" accession="MS:1003229" name="timsTOF" value="" />#' "$tmp/x.mzML" > "$tmp/y.mzML"; mv "$tmp/y.mzML" "$out/$name.mzML";;
  *) sed -n '2,7p' "$0"; exit 1;;
esac
