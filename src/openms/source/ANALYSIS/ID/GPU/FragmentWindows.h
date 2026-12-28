// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// The fragment windows of a spectrum for PeptideCounter::Staged. No call of a device: FragmentIndexLimits_test checks them in every build.
#include <OpenMS/CONCEPT/Constants.h>
#include <OpenMS/KERNEL/MSSpectrum.h>
#include <OpenMS/MATH/MathFunctions.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace OpenMS::Internal::GPU
{
  /// The windows of @p spectrum at the fragment charges 1 to @p fragment_charges appended to @p masses as a
  /// PeptideCounter::Staged holds them: the ends of the series, the last one first, then the series, each without the
  /// windows [m - t, m + t] outside [@p min_mz, @p max_mz]. Returns the most windows that hold one m/z, or more (0: at
  /// most @p few).
  inline size_t appendWindows(const MSSpectrum& spectrum, const uint16_t fragment_charges, const float tolerance, const bool ppm,
                              const float min_mz, const float max_mz, const size_t few, std::vector<float>& masses)
  {
    const auto half = [tolerance, ppm](const float mass) { return ppm ? Math::ppmToMass(tolerance, mass) : tolerance; };
    const size_t num_peaks = tolerance >= 0 ? spectrum.size() : 0; // (no window holds anything else) [B040]
    const bool scan = num_peaks * fragment_charges > few; // [B041]
    const size_t first = masses.size() + fragment_charges;
    masses.resize(first + num_peaks * fragment_charges);
    float* const from = masses.data() + first;
    float* to = from;
    size_t overlap = 0;
    for (uint16_t fragment_charge = 1; fragment_charge <= fragment_charges; ++fragment_charge)
    {
      float* begin = to;
      float* end = begin + num_peaks;
      for (size_t i = 0; i < num_peaks; ++i) // (as queryPeaks())
      {
        begin[i] = spectrum[i].getMZ() * (float)fragment_charge - ((fragment_charge - 1) * Constants::PROTON_MASS_U);
      }
      bool ascending = begin == end || (std::isfinite(*begin) && std::isfinite(end[-1])); // (false with a NaN)
      for (size_t i = 1; i < num_peaks; ++i) ascending &= begin[i - 1] <= begin[i];
      if (!ascending) // [B038]
      {
        end = std::remove_if(begin, end, [](const float m) { return !std::isfinite(m); }); // (match nothing)
        std::sort(begin, end);
      }
      end = std::partition_point(begin, end, [&](const float m) { return m - half(m) <= max_mz; }); // [B039]
      begin = std::partition_point(begin, end, [&](const float m) { return m + half(m) < min_mz; });
      size_t most = 0;
      for (const float *m = begin, *open = begin; scan && m < end; ++m)
      {
        while (*open + half(*open) < *m - half(*m)) ++open;
        most = std::max<size_t>(most, m - open + 1);
      }
      overlap += most;
      to = std::copy(begin, end, to);
      masses[first - fragment_charge] = std::bit_cast<float>(static_cast<uint32_t>(to - from));
    }
    masses.resize(first + (to - from));
    return overlap;
  }
}
