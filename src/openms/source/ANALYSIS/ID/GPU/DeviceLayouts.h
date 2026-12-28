// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// The layouts of what the host and a device exchange, checked by every compiler that reads them: that of the host, nvcc (included by
// both backends) and, in FragmentIndexLimits_test, for the structs of the same names in metal/FragmentCounter.metal.
#include "FragmentCounter.h"
#include "FragmentCounterCommon.h"

#include <cstddef>

namespace OpenMS::Internal::GPU
{
  static_assert(sizeof(Fragment) == 8 && offsetof(Fragment, peptide) == 0 && offsetof(Fragment, mz) == 4);
  static_assert(sizeof(MzWindow) == 8 && offsetof(MzWindow, lo) == 0 && offsetof(MzWindow, hi) == 4);
  static_assert(sizeof(Query) == 16 && offsetof(Query, first) == 0 && offsetof(Query, last) == 4 && offsetof(Query, window_begin) == 8 && offsetof(Query, window_end) == 12);
  static_assert(sizeof(PeptideCounter::ElectronQuery) == 28);
  static_assert(sizeof(Candidate) == 8 && offsetof(Candidate, peptide) == 0 && offsetof(Candidate, count) == 4);
  static_assert(sizeof(WindowList) == 16 && offsetof(WindowList, begin) == 0 && offsetof(WindowList, count) == 4 && offsetof(WindowList, series) == 8 && offsetof(WindowList, sorted) == 12);
  static_assert(sizeof(WindowTolerance) == 8 && offsetof(WindowTolerance, relative) == 0 && offsetof(WindowTolerance, absolute) == 4);
  static_assert(sizeof(Peptide) == 16 && offsetof(Peptide, protein) == 0 && offsetof(Peptide, mod_bits) == 4 && offsetof(Peptide, start) == 8
                && offsetof(Peptide, length) == 10 && offsetof(Peptide, mods) == 12);
  static_assert(sizeof(PeptideModel) == 4736 && offsetof(PeptideModel, residue_mass) == 0 && offsetof(PeptideModel, fixed_delta) == 1024
                && offsetof(PeptideModel, fixed_nterm) == 2048 && offsetof(PeptideModel, fixed_cterm) == 2056 && offsetof(PeptideModel, proton) == 2064
                && offsetof(PeptideModel, prefix_offsets) == 2072 && offsetof(PeptideModel, suffix_offsets) == 2096 && offsetof(PeptideModel, num_prefix) == 2128
                && offsetof(PeptideModel, min_ion_index) == 2144 && offsetof(PeptideModel, min_mz) == 2148 && offsetof(PeptideModel, max_mz) == 2152
                && offsetof(PeptideModel, clip_nterm_methionine) == 2156 && offsetof(PeptideModel, residue_mods) == 2160
                && offsetof(PeptideModel, nterm_mods) == 2676 && offsetof(PeptideModel, modifications) == 2688
                && sizeof(PeptideModel::Modification) == 16 && offsetof(PeptideModel::Modification, site) == 8 && sizeof(bool) == 1);
  // (CUDA only: the scoring)
  static_assert(sizeof(ScoreModel) == 624 && sizeof(ScoreModel::Series) == 16 && offsetof(ScoreModel::Series, intensity) == 8 && offsetof(ScoreModel::Series, prefix) == 12
                && offsetof(ScoreModel, num_series) == 256 && offsetof(ScoreModel, add_first_prefix_ion) == 264 && offsetof(ScoreModel, protons) == 272
                && offsetof(ScoreModel, mass_error_sd) == 344 && offsetof(ScoreModel, tolerance) == 352 && offsetof(ScoreModel, ppm) == 356
                && offsetof(ScoreModel, min_matched_ions) == 360 && offsetof(ScoreModel, keep) == 364 && offsetof(ScoreModel, max_ion_charge) == 368);
  static_assert(sizeof(ResidueWeights) == 2064 && offsetof(ResidueWeights, modification) == 1024 && offsetof(ResidueWeights, n_term) == 2048);
  static_assert(sizeof(ScoredSpectrum) == 20 && offsetof(ScoredSpectrum, first_peak) == 8 && offsetof(ScoredSpectrum, electron) == 16);
  static_assert(sizeof(RankedCandidate) == 8 && offsetof(RankedCandidate, count) == 4 && offsetof(RankedCandidate, query) == 6);
  static_assert(sizeof(CandidateScore) == 16 && offsetof(CandidateScore, matched) == 8);
  static_assert(sizeof(SpectrumScores) == 32 && offsetof(SpectrumScores, sumsq) == 8 && offsetof(SpectrumScores, best) == 16
                && offsetof(SpectrumScores, count) == 24 && offsetof(SpectrumScores, certain) == 28);
}
