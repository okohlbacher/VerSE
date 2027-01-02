// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer:  $
// $Authors: Raphael Förster $
// --------------------------------------------------------------------------

#include "PeakPreparation.h"

#include <OpenMS/ANALYSIS/ID/FragmentIonLikelihoodModel.h>
#include <OpenMS/CONCEPT/Constants.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
  #include <immintrin.h>
  #define VERSE_PREPARATION_X86
#endif

namespace OpenMS::Internal
{
#if defined(__GNUC__) // (GCC and clang: the vectors of the kernels are theirs)
  namespace
  {
    constexpr UInt32 BLOCK = 16;       // the largest number of floats in a vector
    constexpr UInt32 RANKED = 80;      // ranks beyond the last boundary share the last bin
    constexpr UInt32 MAX_PEAKS = 65536; // (bounds the memory that a thread keeps)
    constexpr std::int32_t LANE_NUMBERS[BLOCK] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};

    // The bin of a peak by the number of peaks before it (FragmentIonLikelihoodModel::rankBin())
    struct RankBins
    {
      std::uint8_t bin[RANKED + 1];
      RankBins()
      {
        for (UInt32 before = 0; before <= RANKED; ++before) { bin[before] = static_cast<std::uint8_t>(FragmentIonLikelihoodModel::rankBin(before + 1)); }
      }
    };
    const RankBins RANK_BINS;

    // The working arrays of a thread, as long as its longest spectrum so far needs them
    struct Buffers
    {
      std::vector<double> mz, out_mz;
      std::vector<float> intensity, mz_float, width, sum, out_intensity;
      std::vector<std::int32_t> marks;
      std::vector<UInt32> places;
      std::vector<std::uint8_t> gone, charge, out_charge, bins, kept;
      std::vector<std::pair<double, UInt32>> moved[2], all_moved;

      void reserve(Size n)
      {
        n += 4 * BLOCK;
        if (mz.size() >= n) { return; }
        n += n / 2;
        out_mz.resize(n);
        for (auto* v : {&intensity, &mz_float, &width, &sum, &out_intensity}) { v->resize(n); }
        marks.resize(n);
        places.resize(n);
        for (auto* v : {&gone, &charge, &out_charge, &bins, &kept}) { v->resize(n); }
        for (auto* v : {&moved[0], &moved[1], &all_moved}) { v->resize(n); }
        mz.resize(n); // (last: its size tells that of all)
      }
    };

    // The places of the `count` most intense of n values (count < n) in descending order, of equal ones the lower place first
    const std::vector<UInt32>& mostIntense(const float* const value, const UInt32 n, const UInt32 count)
    {
      static thread_local std::vector<UInt32> places;
      places.resize(n);
      std::iota(places.begin(), places.end(), 0u);
      std::partial_sort(places.begin(), places.begin() + count, places.end(),
                        [value](const UInt32 a, const UInt32 b) { return value[a] > value[b] || (value[a] == value[b] && a < b); });
      places.resize(count);
      return places;
    }

    // Of the n peaks at the ascending @p places the `keep` most intense ones (keep < n) stay, of equal ones the first, in the
    // order that NLargest and a sort by m/z leave: peaks of equal m/z by falling intensity. Returns keep.
    UInt32 keepLargest(const double* const mz, const float* const intensity, UInt32* const places, const UInt32 n, const UInt32 keep)
    {
      static thread_local std::vector<std::pair<float, UInt32>> order;
      order.clear();
      for (UInt32 k = 0; k < n; ++k) { order.emplace_back(-intensity[places[k]], places[k]); }
      if (keep == 0) { return 0; }
      std::nth_element(order.begin(), order.begin() + (keep - 1), order.end());
      const std::pair<float, UInt32> last = order[keep - 1];
      UInt32 kept = 0;
      bool equal_mz = false;
      for (UInt32 k = 0; k < n; ++k)
      {
        const UInt32 i = places[k];
        if (last < std::make_pair(-intensity[i], i)) { continue; }
        equal_mz = equal_mz || (kept > 0 && mz[places[kept - 1]] == mz[i]);
        places[kept++] = i;
      }
      if (equal_mz)
      {
        std::sort(places, places + kept, [mz, intensity](const UInt32 a, const UInt32 b) {
          if (mz[a] != mz[b]) { return mz[a] < mz[b]; }
          return intensity[a] > intensity[b] || (intensity[a] == intensity[b] && a < b);
        });
      }
      return kept;
    }

    namespace Plain // the vectors that every processor of the build has
    {
  #define VERSE_TARGET
  #define VERSE_VECTOR 16
  #define VERSE_ANY(x) ((((Longs)(x))[0] | ((Longs)(x))[1]) != 0)
      typedef std::int64_t Longs __attribute__((vector_size(16)));
  #include "PeakPreparationKernels.h"
  #undef VERSE_TARGET
  #undef VERSE_VECTOR
  #undef VERSE_ANY
    }
  #if defined(VERSE_PREPARATION_X86)
    // (no fused multiply-add: -ffp-contract=off)
    namespace Avx2
    {
    #define VERSE_TARGET __attribute__((target("avx2")))
    #define VERSE_VECTOR 32
    #define VERSE_ANY(x) (_mm256_movemask_ps((__m256)(x)) != 0)
    #include "PeakPreparationKernels.h"
    #undef VERSE_TARGET
    #undef VERSE_VECTOR
    #undef VERSE_ANY
    }
    namespace Avx512
    {
    #define VERSE_TARGET __attribute__((target("avx2,avx512f,avx512bw,avx512dq,avx512vl")))
    #define VERSE_VECTOR 64
    #define VERSE_ANY(x) (_mm512_test_epi32_mask((__m512i)(x), (__m512i)(x)) != 0)
    #include "PeakPreparationKernels.h"
    #undef VERSE_TARGET
    #undef VERSE_VECTOR
    #undef VERSE_ANY
    }
  #endif

    decltype(&Plain::prepare) kernelOfProcessor()
    {
  #if defined(VERSE_PREPARATION_X86)
      __builtin_cpu_init();
      if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl")) { return &Avx512::prepare; }
      if (__builtin_cpu_supports("avx2")) { return &Avx2::prepare; }
  #endif
      return &Plain::prepare;
    }
  }

  bool preparePeaks(const Peak1D* const peaks, const Size n, const PeakPreparationRules& rules, PreparedPeaks& result, PeakKernel kernel)
  {
    if (n == 0 || n > MAX_PEAKS || !(rules.tolerance >= 0.0) || rules.max_charge < 1 || rules.max_charge > 3 || rules.min_peaks < 2
        || rules.min_peaks > 10 || rules.window_top > 64)
    {
      return false;
    }
    static const auto native = kernelOfProcessor();
    auto prepare = native;
    if (kernel == PeakKernel::BASELINE) prepare = &Plain::prepare;
    if (kernel == PeakKernel::AVX2)
    {
#ifdef VERSE_PREPARATION_X86
      if (!__builtin_cpu_supports("avx2")) return false;
      prepare = &Avx2::prepare;
#else
      return false;
#endif
    }
    static thread_local Buffers buffers;
    buffers.reserve(n);
    return prepare(peaks, static_cast<UInt32>(n), rules, buffers, result);
  }
#else
  bool preparePeaks(const Peak1D*, Size, const PeakPreparationRules&, PreparedPeaks&, PeakKernel) { return false; }
#endif
}
