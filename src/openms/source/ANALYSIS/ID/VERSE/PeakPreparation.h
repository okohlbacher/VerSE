// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer:  $
// $Authors: Raphael Förster $
// --------------------------------------------------------------------------

#pragma once

#include <OpenMS/KERNEL/Peak1D.h>

#include <cstdint>

namespace OpenMS::Internal
{
  /// The settings of preparePeaks()
  struct PeakPreparationRules
  {
    double tolerance = 0.0;     ///< of a fragment m/z, not negative and in the range of the deisotoper
    bool ppm = true;            ///< its unit (else Da)
    int max_charge = 3;         ///< of an envelope: 1 to 3
    unsigned int min_peaks = 2; ///< of an envelope: 2 to 10
    bool sum_intensity = true;  ///< the monoisotopic peak gets the intensity of its envelope
    double precursor_mass = 0.0; ///< neutral mass, the limit of that of a fragment (0 or less: not known)
    bool normalize = true;      ///< first set the most intense peak to 1
    bool rank_bins = true;      ///< find the bins of the intensity ranks
    Size window_top = 0;        ///< the peaks to score: the most intense ones of each 100 Th window (0: no such list)
    Size keep_n = 400;          ///< and at most so many of them
  };

  /// What preparePeaks() makes of a spectrum. The arrays belong to the calling thread, up to its next call.
  struct PreparedPeaks
  {
    const float* measured = nullptr;        ///< intensities of the peaks as given, normalized
    Size size = 0;                          ///< number of peaks after deisotoping, in ascending order of
    const double* mz = nullptr;             ///< their m/z (of the singly charged ion)
    const float* intensity = nullptr;       ///< their intensity
    const std::uint8_t* charge = nullptr;   ///< the charge of their envelope (0: none)
    const std::uint8_t* rank_bin = nullptr; ///< the bin of their intensity rank (FragmentIonLikelihoodModel::PeakLists)
    Size scored_size = 0;                   ///< number of peaks to score
    const UInt32* scored = nullptr;         ///< their places in the arrays above, in the order of the scored spectrum
  };

  /// Explicit choices let tests compare the supported vector implementations on one CPU.
  enum class PeakKernel { NATIVE, BASELINE, AVX2 };

  /**
    @brief The steps of VerSEAlgorithm::preprocessSpectra_() from the normalization to the last filter, for a usual spectrum

    The same peaks to the last bit as Normalizer, Deisotoper::deisotopeAndSingleCharge() (all charges from 1 on, falling
    isotope intensities, converted to charge one), PeakLists::assign(), VerSEAlgorithm::filterLocalPeaks_() and NLargest
    give one after the other, from arrays of numbers instead of spectra, with the vectors of the processor (AVX2, AVX-512).

    @return false, and nothing done, if the spectrum is not a usual one (no peak, more than 65,536 peaks, m/z not in order,
            or an intensity that is not a number, infinite, negative, or, to be normalized, 0) or the rules or the compiler
            are not supported
  */
  OPENMS_DLLAPI bool preparePeaks(const Peak1D* peaks, Size n, const PeakPreparationRules& rules, PreparedPeaks& result,
                                  PeakKernel kernel = PeakKernel::NATIVE);
}
