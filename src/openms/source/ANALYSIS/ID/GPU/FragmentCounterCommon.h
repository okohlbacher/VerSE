// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// What the CUDA (FragmentCounter.cu) and Metal (FragmentCounterMetal.mm) backends of FragmentCounter.h share. Plain C++17,
// included by the backends and by FragmentIndex.cpp (indexTakesWindows()). metal/FragmentCounter.metal repeats the key layout and
// the index constants in its own language.
#include "CandidateScorer.h" // OPENMS_GPU_HOST_DEVICE

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace OpenMS::Internal::GPU
{
  constexpr uint32_t BINS = 256; ///< of the count histograms; the last one holds all larger counts

  /// A GPU that has not finished its work, or a driver that has not made the context, after so many seconds hangs: the
  /// search goes on without it ('gpu' 'auto') or ends with an error
  constexpr double TIMEOUT_S = 300.0;

  // Sort key of a candidate: query << 48 | (0xFFFF - count) << 32 | peptide (by query, then descending count, then peptide)
  inline OPENMS_GPU_HOST_DEVICE uint64_t makeKey(uint32_t query, uint32_t count, uint32_t peptide)
  {
    return (uint64_t(query) << 48) | (uint64_t(0xFFFFu - count) << 32) | peptide;
  }
  inline OPENMS_GPU_HOST_DEVICE uint32_t keyQuery(uint64_t key) { return uint32_t(key >> 48); }
  inline OPENMS_GPU_HOST_DEVICE uint32_t keyCount(uint64_t key) { return 0xFFFFu - (uint32_t(key >> 32) & 0xFFFFu); }

  // PeptideCounter's fragment index (the slices are backend-specific: SLICE_BITS)
  constexpr uint32_t MZ_SHIFT = 9;     ///< m/z bins: 2^14 per octave, 30.5 to 61 ppm wide
  constexpr uint32_t GROUP_BITS = 6;   ///< bins per group: the entry's field of the bin within its group
  constexpr uint32_t GROUP = 1u << GROUP_BITS;
  /// The widest window the index takes, in bins of its lower bound (a window of W / w bins spans at most W / w + 1 of them;
  /// the margin to 63 covers the roundings of the bounds)
  constexpr double MAX_WINDOW_BINS = 56.0;
  /// Metal: the GPU builds an index projected (GPU_BUILD_PEPTIDE_BYTES a peptide) to at most this, else the CPU: very large
  /// fresh buffers can stall the driver in the GPU build
  constexpr size_t GPU_BUILD_MAX_BYTES = size_t(32) << 30;
  constexpr size_t GPU_BUILD_PEPTIDE_BYTES = 25 * sizeof(uint32_t);
  /// Index failures in a row after which the index is given up (while the peptide records are on the device)
  constexpr size_t MAX_INDEX_FAILURES = 3;

  /// The width of a window of fragment tolerance @p tolerance in m/z bins, at most: a ppm window against the bin at its own
  /// lower bound (a bin is at least 2^-15 of its m/z wide), a Da window against the narrowest bin it can reach, the one at
  /// @p min_mz
  inline double windowBins(float tolerance, bool ppm, float min_mz)
  {
    return ppm ? 2.0 * tolerance * 1e-6 * 32768.0 : 2.0 * tolerance / std::ldexp(1.0, std::ilogb(min_mz) - 14);
  }

  /// Whether the index takes the windows of fragment tolerance @p tolerance (wider ones: the counting kernel)
  inline bool indexTakesWindows(float tolerance, bool ppm, float min_mz) { return windowBins(tolerance, ppm, min_mz) <= MAX_WINDOW_BINS; }

  /// Half the width of a window of middle m is relative * m + absolute, in floats: Math::ppmToMass() as on the CPU
  struct WindowTolerance
  {
    float relative = 0.0f, absolute = 0.0f;
  };
  inline WindowTolerance windowTolerance(float tolerance, bool ppm)
  {
    return ppm ? WindowTolerance{tolerance / 1e6f, 0.0f} : WindowTolerance{0.0f, tolerance};
  }

  /// The windows of a query as the counting kernel takes them: mergeKernel sorts their lower and their upper bounds from
  /// entry sorted on (the index kernel takes the series as they are)
  struct WindowList
  {
    uint32_t begin, count, series, sorted;
  };
  /// The lists of the @p queries of @p jobs (ascending by query; consecutive queries share theirs) and
  /// ElectronQuery::sorted; returns the number of their windows
  template <typename Query, typename Job>
  size_t listWindows(Query* queries, const std::vector<Job>& jobs, std::vector<WindowList>& lists)
  {
    size_t total = 0;
    lists.clear();
    for (const Job& job : jobs)
    {
      Query* const query = queries + job.query;
      const uint32_t count = query->window_end - query->window_begin;
      if (lists.empty() || lists.back().begin != query->window_begin || lists.back().count != count || lists.back().series != query->series) // [B037]
      {
        lists.push_back({query->window_begin, count, query->series, uint32_t(total)});
        total += count;
      }
      query->sorted = lists.back().sorted;
    }
    return total;
  }

  /// requiredMemory(): the device memory kept beside the data (scratch, the runtime)
  constexpr size_t MEMORY_RESERVE = size_t(3) << 30;

  /// For the log
  inline double gib(size_t bytes) { return double(bytes) / double(size_t(1) << 30); }
}
