// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause

// Private header of VerSEAlgorithm (VerSEImpl.h), apart for VerSEScoring_test, which cannot link what VerSEImpl.h needs. Not installed.

#pragma once

#include <OpenMS/ANALYSIS/ID/VERSE/VerSEAlgorithm.h>
#include <OpenMS/CHEMISTRY/TheoreticalSpectrumGenerator.h>
#include <OpenMS/KERNEL/MSSpectrum.h>

namespace OpenMS
{
  struct VerSEAlgorithm::SpectrumGenerators_
  {
    TheoreticalSpectrumGenerator standard; ///< configured ion series
    TheoreticalSpectrumGenerator electron; ///< configured ion series plus c and z+1 ions
    bool by_activation = false;

    /// True if @p spectrum is matched against, and scored with, c and z+1 ions as well: its
    /// precursor was activated by electrons
    bool electronIons(const MSSpectrum& spectrum) const
    {
      return by_activation && isElectronActivated_(spectrum);
    }

    /// The generator for @p spectrum, chosen by the activation of its precursor
    const TheoreticalSpectrumGenerator& forSpectrum(const MSSpectrum& spectrum) const
    {
      return electronIons(spectrum) ? electron : standard;
    }
  };
}
