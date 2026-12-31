// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer:  $
// $Authors: Raphael Förster $
// --------------------------------------------------------------------------

// Included by PeakPreparation.cpp only, once per instruction set and each time in a namespace of its own (no #pragma once):
// VERSE_TARGET is the attribute of the functions, VERSE_VECTOR the size of a vector in bytes, VERSE_ANY(x) whether an
// element of the integer vector x is not 0.

typedef float Floats __attribute__((vector_size(VERSE_VECTOR)));
typedef std::int32_t Ints __attribute__((vector_size(VERSE_VECTOR)));
constexpr UInt32 LANES = VERSE_VECTOR / 4;

VERSE_TARGET static inline Floats load(const float* const from)
{
  Floats v;
  std::memcpy(&v, from, sizeof(v));
  return v;
}

// before[k] of all k < n: the values that come before value k in descending order, those larger, or as large and at a lower
// index. Counted over all pairs, for BLOCK values at a time. (value is read and before written up to a multiple of BLOCK)
VERSE_TARGET static void countBefore(const float* const value, const UInt32 n, UInt32* const before)
{
  constexpr UInt32 vectors = BLOCK / LANES;
  Ints lane[vectors];
  std::memcpy(lane, LANE_NUMBERS, sizeof(lane));
  for (UInt32 begin = 0; begin < n; begin += BLOCK)
  {
    Floats own[vectors];
    Ints count[vectors];
    for (UInt32 v = 0; v < vectors; ++v)
    {
      own[v] = load(value + begin + v * LANES);
      count[v] = Ints{};
    }
    const UInt32 end = std::min(n, begin + BLOCK);
    UInt32 i = 0;
    for (; i < begin; ++i)
    {
      for (UInt32 v = 0; v < vectors; ++v) { count[v] -= (Ints)(own[v] <= value[i]); }
    }
    for (; i < end; ++i)
    {
      const std::int32_t at = static_cast<std::int32_t>(i - begin);
      for (UInt32 v = 0; v < vectors; ++v) { count[v] -= (Ints)(own[v] < value[i]) | ((Ints)(own[v] == value[i]) & (Ints)(lane[v] > at)); }
    }
    for (; i < n; ++i)
    {
      for (UInt32 v = 0; v < vectors; ++v) { count[v] -= (Ints)(own[v] < value[i]); }
    }
    std::memcpy(before + begin, count, sizeof(count));
  }
}

// Candidates for the `first` most intense of n values (n > first): the values above one of `sample` values at equal
// distances, such that at least `first` are above it, not more than `enough` if the sample has such a value, else as few as
// it can tell. Where that is more than `most`, for many values are equal: these `first` values themselves. Returns their number,
// candidate and at are their values and places; 0: neither (a long list).
template <UInt32 sample, UInt32 most>
VERSE_TARGET static UInt32 candidates(const float* const value, const UInt32 n, const UInt32 first, const UInt32 aim, const UInt32 enough,
                                      float* const candidate, UInt32* const at)
{
  float taken[sample], descending[sample];
  UInt32 before[sample];
  for (UInt32 k = 0; k < sample; ++k) { taken[k] = value[static_cast<Size>(k) * n / sample]; }
  countBefore(taken, sample, before);
  for (UInt32 k = 0; k < sample; ++k) { descending[before[k]] = taken[k]; }
  // (every place before `low` has too few values above it, every place behind `high` too many)
  int low = 0, high = static_cast<int>(sample) - 1, r = static_cast<int>(std::min(sample - 1, sample * aim / n));
  UInt32 fewest = most + 1;
  float least = 0.0f;
  while (low <= high && fewest > enough)
  {
    const float threshold = descending[r];
    UInt32 above = 0;
    for (UInt32 i = 0; i < n; ++i) { above += value[i] > threshold ? 1u : 0u; }
    if (above < first)
    {
      low = r + 1;
      r = std::min(high, low + static_cast<int>((aim - above) * sample / n));
    }
    else
    {
      if (above < fewest)
      {
        fewest = above;
        least = threshold;
      }
      high = r - 1;
      r = std::max(low, high - static_cast<int>(static_cast<Size>(above - std::min(aim, above)) * sample / n));
    }
  }
  UInt32 count = 0;
  if (fewest > most)
  {
    // Fewer than `first` values are above the one at place low - 1: they, and of its equals those at the lowest indices
    if (low == 0) { return 0; }
    const float equal = descending[low - 1];
    UInt32 missing = first;
    for (UInt32 i = 0; i < n; ++i) { missing -= value[i] > equal ? 1u : 0u; }
    for (UInt32 i = 0; i < n; ++i)
    {
      candidate[count] = value[i];
      at[count] = i;
      const UInt32 taken = value[i] == equal && missing > 0 ? 1 : 0;
      missing -= taken;
      count += value[i] > equal ? 1 : taken;
    }
    return missing == 0 ? count : 0;
  }
  for (UInt32 i = 0; i < n; ++i)
  {
    candidate[count] = value[i];
    at[count] = i;
    count += value[i] > least ? 1 : 0;
  }
  return count;
}

// kept[i] = 1 for the `top` most intense of the n values, of equal ones those at the lower index
VERSE_TARGET static void keepMostIntense(const float* const value, const UInt32 n, const UInt32 top, std::uint8_t* const kept)
{
  constexpr UInt32 direct = 48, most = 128;
  if (n <= top)
  {
    std::memset(kept, 1, n);
    return;
  }
  UInt32 before[most];
  if (n <= direct)
  {
    countBefore(value, n, before);
    for (UInt32 i = 0; i < n; ++i) { kept[i] = before[i] < top ? 1 : 0; }
    return;
  }
  std::memset(kept, 0, n);
  float candidate[most + BLOCK];
  UInt32 at[most + BLOCK];
  if (const UInt32 count = candidates<32, most>(value, n, top, top + top / 2, 3 * top, candidate, at); count > 0)
  {
    countBefore(candidate, count, before);
    for (UInt32 k = 0; k < count; ++k) { kept[at[k]] = before[k] < top ? 1 : 0; }
    return;
  }
  for (const UInt32 i : mostIntense(value, n, top)) { kept[i] = 1; }
}

// The bins of the intensity ranks of the n values, as FragmentIonLikelihoodModel::PeakLists::assign()
VERSE_TARGET static void rankBins(const float* const value, const UInt32 n, std::uint8_t* const bins)
{
  constexpr UInt32 direct = 112, most = 256;
  UInt32 before[most];
  if (n <= direct)
  {
    countBefore(value, n, before);
    for (UInt32 i = 0; i < n; ++i) { bins[i] = RANK_BINS.bin[std::min(before[i], RANKED)]; }
    return;
  }
  std::memset(bins, RANK_BINS.bin[RANKED], n);
  float candidate[most + BLOCK];
  UInt32 at[most + BLOCK];
  if (const UInt32 count = candidates<64, most>(value, n, RANKED, 96, 120, candidate, at); count > 0)
  {
    countBefore(candidate, count, before);
    for (UInt32 k = 0; k < count; ++k) { bins[at[k]] = RANK_BINS.bin[std::min(before[k], RANKED)]; }
    return;
  }
  UInt32 rank = 0;
  for (const UInt32 i : mostIntense(value, n, RANKED)) { bins[i] = RANK_BINS.bin[rank++]; }
}

// See preparePeaks()
VERSE_TARGET static bool prepare(const Peak1D* const peaks, const UInt32 n, const PeakPreparationRules& rules, Buffers& b, PreparedPeaks& result)
{
  double* const mz = b.mz.data();
  float* const intensity = b.intensity.data();
  for (UInt32 i = 0; i < n; ++i)
  {
    mz[i] = peaks[i].getMZ();
    intensity[i] = peaks[i].getIntensity();
  }
  // (as integers positive numbers have the same order, and infinity and what is not a number come after them)
  std::int32_t largest = 0, unusual = !(mz[0] > 0.0) || !(mz[n - 1] < 1e6);
  const std::int32_t least = rules.normalize ? 1 : 0;
  for (UInt32 i = 0; i < n; ++i)
  {
    const std::int32_t bits = std::bit_cast<std::int32_t>(intensity[i]);
    largest = std::max(largest, bits);
    unusual |= (bits < least) | (bits >= 0x7f800000);
  }
  for (UInt32 i = 1; i < n; ++i) { unusual |= !(mz[i] >= mz[i - 1]); }
  if (unusual) { return false; }
  if (rules.normalize)
  {
    // (the quotient of two floats, rounded once, is that rounded to double first)
    const float most_intense = std::bit_cast<float>(largest);
    for (UInt32 i = 0; i < n; ++i) { intensity[i] = intensity[i] / most_intense; }
  }

  // Deisotoping. First the peaks that can be the monoisotopic one of an envelope, in float with a margin for the rounding
  // (see markEnvelopeStarts() in Deisotoper.cpp): a bit per charge with a peak within the tolerance of the second isotope
  // peak that is not more intense. Each vector of peaks is compared with its next, second next, ... neighbours until all of
  // these are too far away.
  const int charges = rules.max_charge;
  std::int32_t* const marks = b.marks.data();
  {
    float* const mz_float = b.mz_float.data();
    float* const width = b.width.data();
    const float relative = static_cast<float>((rules.ppm ? rules.tolerance * 1e-6 * (1.0 + 1e-6) : 0.0) + 4.8e-7);
    const float absolute = static_cast<float>((rules.ppm ? 0.0 : rules.tolerance * (1.0 + 1e-6)) + 1e-6);
    for (UInt32 i = 0; i < n; ++i)
    {
      mz_float[i] = static_cast<float>(mz[i]);
      width[i] = mz_float[i] * relative + absolute;
    }
    // (peaks at infinity after the last one end the comparisons, and have no neighbour: inf - inf is not a number)
    std::fill_n(mz_float + n, 2 * BLOCK, std::numeric_limits<float>::infinity());
    std::fill_n(intensity + n, 2 * BLOCK, 0.0f);
    std::fill_n(width + n, BLOCK, 0.0f);
    float spacing[3];
    for (int q = 1; q <= charges; ++q) { spacing[q - 1] = static_cast<float>(Constants::C13C12_MASSDIFF_U / q); }
    if (!(std::max(width[0], width[n - 1]) < spacing[charges - 1])) { std::fill_n(marks, n, 7); } // (a peak could be its own isotope peak)
    else
    {
      for (UInt32 begin = 0; begin < n; begin += LANES)
      {
        const Floats own_mz = load(mz_float + begin), own_intensity = load(intensity + begin), within = load(width + begin);
        Ints found = {};
        for (UInt32 k = 1;; ++k)
        {
          const Floats distance = load(mz_float + begin + k) - own_mz;
          const Ints near = (Ints)(distance - spacing[0] <= within);
          if (!VERSE_ANY(near)) { break; }
          const Ints not_stronger = (Ints)(load(intensity + begin + k) <= own_intensity);
          for (int c = 0; c < charges; ++c)
          {
            const Floats error = distance - spacing[c];
            found |= (Ints)(error <= within) & (Ints)(-error <= within) & not_stronger & (1 << c);
          }
        }
        std::memcpy(marks + begin, &found, sizeof(found));
      }
    }
  }
  UInt32* const starts = b.places.data();
  UInt32 num_starts = 0;
  for (UInt32 i = 0; i < n; ++i)
  {
    starts[num_starts] = i;
    num_starts += marks[i] != 0 ? 1 : 0;
  }

  // Then the envelopes, as Deisotoper::deisotopeAndSingleCharge(): the peaks they take away (the isotope peaks, and the
  // monoisotopic peaks of a charge above one, which move to the m/z of the singly charged ion) and the monoisotopic peaks
  constexpr UInt32 max_isotopes = 10;
  std::uint8_t* const gone = b.gone.data();
  std::uint8_t* const charge = b.charge.data();
  float* const sum = b.sum.data();
  std::memset(gone, 0, n);
  std::memset(charge, 0, n);
  std::memcpy(sum, intensity, n * sizeof(float));
  std::pair<double, UInt32>* const moved[2] = {b.moved[0].data(), b.moved[1].data()}; // of charge 2 and 3
  UInt32 num_moved[2] = {0, 0};
  for (UInt32 s = 0; s < num_starts; ++s)
  {
    const UInt32 i = starts[s];
    if (gone[i]) { continue; }
    const double own_mz = mz[i];
    const double tolerance = rules.ppm ? (rules.tolerance / 1e6) * own_mz : rules.tolerance;
    for (int q = charges; q >= 1; --q)
    {
      if (!(marks[i] & (1 << (q - 1)))) { continue; }
      if (rules.precursor_mass > 0.0 && (own_mz * q) - (Constants::PROTON_MASS_U * q) > rules.precursor_mass + tolerance) { continue; }
      UInt32 isotopes[max_isotopes];
      UInt32 num_isotopes = 1, from = i;
      float last = intensity[i];
      double total = last;
      for (; num_isotopes < max_isotopes; ++num_isotopes)
      {
        const double expected = own_mz + static_cast<double>(num_isotopes) * Constants::C13C12_MASSDIFF_U / static_cast<double>(q);
        while (from < n && mz[from] < expected) { ++from; } // (few steps: the peaks within 1 Th)
        // the peak at or above it or the one below, the one below if both are as close (MSSpectrum::findNearest())
        const UInt32 nearest = from == n || !(std::fabs(mz[from] - expected) < std::fabs(mz[from - 1] - expected)) ? from - 1 : from;
        if (!(mz[nearest] >= expected - tolerance && mz[nearest] <= expected + tolerance) || intensity[nearest] > last) { break; }
        isotopes[num_isotopes] = nearest;
        last = intensity[nearest];
        total += last;
      }
      if (num_isotopes < rules.min_peaks) { continue; }
      for (UInt32 k = 1; k < num_isotopes; ++k) { gone[isotopes[k]] = 1; }
      charge[i] = static_cast<std::uint8_t>(q);
      if (rules.sum_intensity) { sum[i] = static_cast<float>(total); }
      gone[i] = q > 1 ? 1 : 0; // (with a wide tolerance it can be its own isotope peak)
      if (q > 1)
      {
        moved[q - 2][num_moved[q - 2]++] = {own_mz * q - (q - 1) * Constants::PROTON_MASS_U, i};
      }
      break;
    }
  }

  // The remaining peaks and the moved ones, from the last on in the order of (m/z, place in the spectrum)
  UInt32 size = n + num_moved[0] + num_moved[1];
  for (UInt32 i = 0; i < n; ++i) { size -= gone[i]; }
  const std::pair<double, UInt32>* all_moved = moved[0];
  if (num_moved[1] > 0)
  {
    std::merge(moved[0], moved[0] + num_moved[0], moved[1], moved[1] + num_moved[1], b.all_moved.data());
    all_moved = b.all_moved.data();
  }
  double* const out_mz = b.out_mz.data() + 1; // (a peak that is gone is written in front of the others, and then written over)
  float* const out_intensity = b.out_intensity.data() + 1;
  std::uint8_t* const out_charge = b.out_charge.data() + 1;
  {
    std::ptrdiff_t to = static_cast<std::ptrdiff_t>(size) - 1;
    const auto put = [&](const double at, const UInt32 i)
    {
      out_mz[to] = at;
      out_intensity[to] = sum[i];
      out_charge[to] = charge[i];
    };
    UInt32 m = num_moved[0] + num_moved[1];
    for (UInt32 i = n; i > 0;)
    {
      --i;
      for (; m > 0 && !(mz[i] > all_moved[m - 1].first || (mz[i] == all_moved[m - 1].first && i > all_moved[m - 1].second)); --m, --to)
      {
        put(all_moved[m - 1].first, all_moved[m - 1].second);
      }
      put(mz[i], i);
      to -= gone[i] ? 0 : 1;
    }
    for (; m > 0; --m, --to) { put(all_moved[m - 1].first, all_moved[m - 1].second); } // (below an m/z of a proton)
  }
  std::fill_n(out_intensity + size, BLOCK, 0.0f);
  result.measured = intensity;
  result.size = size;
  result.mz = out_mz;
  result.intensity = out_intensity;
  result.charge = out_charge;

  if (rules.rank_bins)
  {
    rankBins(out_intensity, size, b.bins.data());
    result.rank_bin = b.bins.data();
  }
  result.scored_size = 0;
  if (rules.window_top == 0) { return true; }

  // The filters: the most intense peaks of each window, and the most intense ones of these
  std::uint8_t* const kept = b.kept.data();
  for (UInt32 begin = 0; begin < size;)
  {
    // the first peak 100 Th or more above the first one of the window: in growing steps, then by halves
    const double first = out_mz[begin];
    UInt32 low = begin + 1, high = low;
    for (UInt32 step = 32; high < size && out_mz[high] - first < 100.0; step *= 2)
    {
      low = high + 1;
      high = low + step;
    }
    high = std::min(high, size);
    while (low < high)
    {
      const UInt32 middle = (low + high) / 2;
      if (out_mz[middle] - first < 100.0) { low = middle + 1; }
      else { high = middle; }
    }
    keepMostIntense(out_intensity + begin, low - begin, static_cast<UInt32>(rules.window_top), kept + begin);
    begin = low;
  }
  UInt32* const scored = b.places.data();
  UInt32 num_scored = 0;
  for (UInt32 i = 0; i < size; ++i)
  {
    scored[num_scored] = i;
    num_scored += kept[i];
  }
  if (num_scored > rules.keep_n) { num_scored = keepLargest(out_mz, out_intensity, scored, num_scored, static_cast<UInt32>(rules.keep_n)); }
  result.scored_size = num_scored;
  result.scored = scored;
  return true;
}
