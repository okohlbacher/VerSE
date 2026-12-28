// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// Plain C++17 without OpenMS headers: included by nvcc (FragmentCounter.cu), FragmentIndex.cpp, VerSEScoring.cpp and HyperScore_test.
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#define OPENMS_GPU_HOST_DEVICE __host__ __device__
#else
#define OPENMS_GPU_HOST_DEVICE
#endif

namespace OpenMS::Internal::GPU
{
  /**
    @brief How the device scores the candidates of a search: as HyperScore::computeMassAccuracy() does with the ions of
    leanIonSeriesSpectrum() (VerSEScoring.cpp)

    Which ions match which peaks is exact. The device's exp, log1p and lgamma may differ from the CPU's in the last digits, so
    its scores only choose the candidates that can be among the best, which the CPU then scores itself. What is left of the
    others in the results, the z-score of the pool, is written as a float: SpectrumScores::certain tells whether it is the same
    float with any scores within the error bounds.
  */
  struct ScoreModel
  {
    static constexpr uint32_t MAX_ION_CHARGE = 8;
    static constexpr uint32_t MAX_CANDIDATES = 64; ///< of a spectrum: the bits of SpectrumScores::best
    static constexpr uint32_t MAX_QUERIES = 128;   ///< of a spectrum
    struct Series
    {
      double offset;
      float intensity;
      uint32_t prefix;
    };
    Series series[2][8];               ///< of the standard and of the electron-activated spectra
    uint32_t num_series[2];
    uint32_t add_first_prefix_ion[2];
    double protons[MAX_ION_CHARGE + 1]; ///< their mass by charge (a product here, which the device would fuse with the next sum)
    double mass_error_sd;              ///< ppm
    float tolerance;                   ///< absolute, or with ppm the ppm / 1e6f of Math::ppmToMass()
    uint32_t ppm;
    uint32_t min_matched_ions;         ///< a candidate with fewer is not reported
    uint32_t keep;                     ///< the best candidates that the CPU keeps
    uint8_t max_ion_charge[256];       ///< by precursor charge
  };

  /// Residue::getMonoWeight(Internal) by letter and of each of PeptideModel::modifications (a terminal one: its mass difference);
  /// NaN: not known
  struct ResidueWeights
  {
    double residue[128];
    double modification[128];
    double n_term, c_term; ///< of the fixed terminal modifications
  };

  /// A spectrum of a batch to be scored
  struct ScoredSpectrum
  {
    static constexpr uint32_t UNSORTED = 0xFFFFFFFF; ///< num_peaks: the peaks are not in order, the CPU scores its candidates
    uint32_t first_query, num_queries;
    uint32_t first_peak, num_peaks;
    uint32_t electron;
  };

  /// Rank of a query among those of its spectrum: a candidate of the same count at isotope errors -k and k, then at lower
  /// charges, comes first (FragmentIndex::trimHits()); the charge is in the low byte
  constexpr int MAX_RANKED_ISOTOPE_ERROR = 127;
  constexpr int MAX_RANKED_CHARGE = 255;
  inline uint32_t queryRank(int isotope_error, int charge)
  {
    return uint32_t(isotope_error < 0 ? -isotope_error : isotope_error) << 9 | uint32_t(isotope_error > 0) << 8 | uint32_t(charge);
  }

  /// Whether the device can order and score the candidates of a query of a spectrum with @p num_queries: 16 bits for the rank
  inline bool deviceRanks(int isotope_error, int charge, size_t num_queries)
  {
    return charge <= MAX_RANKED_CHARGE && isotope_error >= -MAX_RANKED_ISOTOPE_ERROR && isotope_error <= MAX_RANKED_ISOTOPE_ERROR && num_queries <= ScoreModel::MAX_QUERIES;
  }

  /// The candidates of a spectrum as FragmentIndex::trimHits() orders and cuts them
  struct RankedCandidate
  {
    uint32_t peptide;
    uint16_t count;
    uint16_t query; ///< among those of the spectrum
  };

  /// The score of a candidate (NaN: only the CPU tells) and its matched ions
  struct CandidateScore
  {
    double score;
    uint32_t matched;
  };

  /// The pool of the candidates of a spectrum
  struct SpectrumScores
  {
    double sum, sumsq;
    uint64_t best;    ///< a bit per candidate that can be among the ScoreModel::keep best reported ones, or the best one of another peptide than the first
    uint32_t count;
    uint32_t certain; ///< 0: the CPU scores all candidates
  };

  /// The score of a candidate from its ions, each series in ascending order: the peak MatchedIterator finds for an ion is the
  /// nearest one, whatever the ions before it matched
  class IonScorer
  {
  public:
    bool certain = true; ///< false: ions or matches that only the CPU tells
    uint32_t matched = 0;

    OPENMS_GPU_HOST_DEVICE IonScorer(const ScoreModel& model, const double* mz, const float* intensity, uint32_t num_peaks) :
      model_(model), mz_(mz), intensity_(intensity), num_peaks_(num_peaks) {}

    OPENMS_GPU_HOST_DEVICE void startSeries() { from_ = 0; }

    OPENMS_GPU_HOST_DEVICE void add(const double ion, const ScoreModel::Series& series)
    {
      uint32_t peak = from_; // the first one not below the ion
      for (uint32_t end = num_peaks_; peak < end;)
      {
        const uint32_t middle = peak + (end - peak) / 2;
        if (mz_[middle] < ion) peak = middle + 1; else end = middle; // [B110]
      }
      from_ = peak;
      // MatchedIterator compares the distances as floats, takes the first of equally near peaks, but starts at the last match
      const float allowed = model_.ppm ? model_.tolerance * float(ion) : model_.tolerance; // [B111]
      float distance = peak < num_peaks_ ? float(mz_[peak] - ion) : HUGE_VALF;
      if (peak > 0 && float(ion - mz_[peak - 1]) <= distance) // [B112]
      {
        const float below = float(ion - mz_[--peak]);
        if (below == distance && below <= allowed) certain = false; // [B113a]
        distance = below;
        for (; peak > 0 && float(ion - mz_[peak - 1]) == distance; --peak)
        {
          if (mz_[peak - 1] != mz_[peak] && distance <= allowed) certain = false; // [B113b]
        }
      }
      if (!(distance <= allowed)) return; // [B113c]
      const double error = (mz_[peak] - ion) / ion * 1e6 / model_.mass_error_sd;
      const double weight = exp(-0.5 * error * error);
      dot_product_ += weight * intensity_[peak] * series.intensity;
      (series.prefix ? prefix_ : suffix_) += weight;
      ++matched;
    }

    OPENMS_GPU_HOST_DEVICE double score() const
    {
      if (matched == 0) return 0.0; // [B113d]
      return log1p(dot_product_) + fmax(0.0, lgamma(prefix_ + 1.0)) + fmax(0.0, lgamma(suffix_ + 1.0));
    }

    /// How much score() can differ from the CPU's at most. The last places of log1p (1 ulp on the device) and lgamma (4): 16 of the score. The n =
    /// @p matched weights are at most 1, differ by exp (1 ulp on either side) and are summed in another order: their sums by n (n + 1) / 2 + 2 n
    /// epsilon, which lgamma multiplies by up to ln(n + 1). 8 (n + 2)^2 covers that and the dot product for more ions than a peptide has.
    OPENMS_GPU_HOST_DEVICE static double error(double score, uint32_t matched)
    {
      return DBL_EPSILON * (16.0 * score + 8.0 * (matched + 2.0) * (matched + 2.0));
    }

  private:
    const ScoreModel& model_;
    const double* mz_;
    const float* intensity_;
    uint32_t num_peaks_;
    uint32_t from_ = 0;
    double dot_product_ = 0.0, prefix_ = 0.0, suffix_ = 0.0;
  };

  /// The pool of @p count candidates from their scores and numbers of matched ions; @p certain: all of them are
  OPENMS_GPU_HOST_DEVICE inline SpectrumScores summarizeScores(const ScoreModel& model, const double* scores, const uint32_t* matched,
                                                               const uint32_t count, const bool certain)
  {
    SpectrumScores pool{0.0, 0.0, 0, count, certain};
    double error = 0.0;
    for (uint32_t k = 0; k < count; ++k)
    {
      pool.sum += scores[k];
      pool.sumsq += scores[k] * scores[k];
      error = fmax(error, IonScorer::error(scores[k], matched[k]));
    }
    if (!(pool.sumsq <= DBL_MAX)) // (peaks of infinite or no intensity) [B113e]
    {
      pool.certain = 0;
      return pool;
    }
    // The score of the last one kept, then all that may reach it: ties are for the CPU, which orders them by their sequences. At least
    // down to one below the best score: the candidates with that score may be one peptide with I or L in its places (the same ions), and
    // the runner-up of the delta score is another peptide (VerSEAlgorithm::CandidatePoolStats_::add())
    const double margin = fmax(1e-9, 2.0 * error); // (either score may be off by the error)
    double first = 0.0, last = 0.0;
    uint64_t taken = 0;
    for (uint32_t rank = 0; rank < model.keep || last >= first - margin; ++rank)
    {
      uint32_t next = count;
      for (uint32_t k = 0; k < count; ++k)
      {
        if ((taken >> k & 1) == 0 && matched[k] >= model.min_matched_ions && (next == count || scores[k] > scores[next])) next = k;
      }
      last = next == count ? 0.0 : scores[next];
      if (next == count) break; // (all are kept) [B113g]
      if (rank == 0) first = last;
      taken |= uint64_t(1) << next;
    }
    for (uint32_t k = 0; k < count; ++k)
    {
      if (matched[k] >= model.min_matched_ions && scores[k] >= last - margin) pool.best |= uint64_t(1) << k; // [B113f]
    }
    // CandidatePoolStats_::zScore() of those: the same float for all scores within the error (and the roundings of the sums)?
    if (pool.best == 0 || count < 2 || !certain) return pool; // [B113h]
    const double mean = pool.sum / count, square = pool.sumsq / count, variance = square - mean * mean;
    const double rounding = (count + 8) * DBL_EPSILON;
    const double variance_error = 4.0 * (mean * error + square * rounding);
    if (!(variance > 1e3 * variance_error)) // [B113i]
    {
      pool.certain = 0; // (e.g. all scores equal)
      return pool;
    }
    const double sd = sqrt(variance);
    for (uint32_t k = 0; k < count; ++k)
    {
      if ((pool.best >> k & 1) == 0) continue;
      const double z = (scores[k] - mean) / sd;
      const double z_error = fabs(z) * (variance_error / variance + 8.0 * DBL_EPSILON) + 2.0 * (error + mean * rounding) / sd;
      if (float(z - z_error) != float(z + z_error)) pool.certain = 0; // [B113j]
    }
    return pool;
  }
}
