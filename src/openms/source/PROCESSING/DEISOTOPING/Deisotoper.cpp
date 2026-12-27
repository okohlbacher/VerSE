// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer: Timo Sachsenberg $
// $Authors: Timo Sachsenberg $
// --------------------------------------------------------------------------


#include <OpenMS/CHEMISTRY/ISOTOPEDISTRIBUTION/CoarseIsotopePatternGenerator.h>
#include <OpenMS/CONCEPT/Constants.h>
#include <OpenMS/PROCESSING/DEISOTOPING/Deisotoper.h>
#include <OpenMS/PROCESSING/FILTERING/NLargest.h>
#include <OpenMS/PROCESSING/FILTERING/ThresholdMower.h>
#include <OpenMS/KERNEL/MSSpectrum.h>
#include <OpenMS/KERNEL/StandardTypes.h>
#include <OpenMS/MATH/MathFunctions.h>
#include <OpenMS/SYSTEM/SIMDe.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace OpenMS
{

namespace
{
  // Whether the m/z values of @p spec are finite and in ascending order: then the searches and the merge below give
  // what MSSpectrum::findNearest() and MSSpectrum::sortByPosition() give.
  bool sortedAndFinite(const MSSpectrum& spec)
  {
    for (Size i = 0; i < spec.size(); ++i)
    {
      if (!std::isfinite(spec[i].getMZ()) || (i > 0 && spec[i].getMZ() < spec[i - 1].getMZ())) { return false; }
    }
    return true;
  }

  // MSSpectrum::findNearest(mz, tolerance) of a spectrum that sortedAndFinite() accepts, when the peaks before @p from
  // all lie below @p mz: the same peak, found with a search from @p from on (exponential, then binary) instead of a
  // binary search over all peaks. @p from is set to the first peak at or above @p mz, where the search for a larger
  // m/z can start.
  Int findNearestFrom(const MSSpectrum& spec, const double mz, const double tolerance, Size& from)
  {
    const Size n = spec.size();
    Size lo = from, hi = from;
    for (Size step = 1; hi < n && spec[hi].getMZ() < mz; step *= 2)
    {
      lo = hi + 1;
      hi = lo + step;
    }
    hi = std::min(hi, n);
    from = static_cast<Size>(std::lower_bound(spec.begin() + lo, spec.begin() + hi, mz,
                                              [](const Peak1D& p, const double x) { return p.getMZ() < x; }) - spec.begin());
    // as MSSpectrum::findNearest(mz): the peak at or above mz or the one below, the one below if both are as close
    Size nearest = from;
    if (from == n) { nearest = n - 1; }
    else if (from > 0 && !(std::fabs(spec[from].getMZ() - mz) < std::fabs(spec[from - 1].getMZ() - mz))) { nearest = from - 1; }
    const double found_mz = spec[nearest].getMZ();
    return found_mz >= mz - tolerance && found_mz <= mz + tolerance ? static_cast<Int>(nearest) : -1;
  }

  // the working vectors of deisotopeAndSingleCharge(), kept per thread and reused from spectrum to spectrum
  struct DeisotopingBuffers
  {
    std::vector<size_t> mono_isotopic_peak, extensions;
    std::vector<int> features;
    std::vector<double> mono_iso_peak_intensity;
    std::vector<Size> iso_peak_count, select_idx;
    std::vector<std::pair<double, Size>> moved; // the peaks converted to charge one: new m/z, index
    std::vector<float> mz, intensity, width, spacing; // see markEnvelopeStarts()
    std::vector<std::uint8_t> starts;
  };

  // The bit of a charge in the marks of markEnvelopeStarts() (the eighth and all higher charges share one)
  std::uint8_t chargeBit(const int q, const int min_charge) { return static_cast<std::uint8_t>(1u << std::min(q - min_charge, 7)); }

  // Marks (buffers.starts, a bit per charge) the peaks of a spectrum that sortedAndFinite() accepts which can be the
  // monoisotopic peak of an envelope: those with a peak within the tolerance of their second isotope peak at a charge from min_charge to
  // max_charge, not more intense than them if @p decreasing. All other peaks fail the first test of every charge. It is
  // a superset, found in float with a margin for the rounding: the caller searches the marked peaks (about a tenth) in
  // double. Each block of peaks is compared with its next, second next, ... neighbours until these are too far away:
  // few steps, without searches and without branches on the peaks (by hand: GCC makes branches of the plain loops).
  void markEnvelopeStarts(const MSSpectrum& spec, const double tolerance, const bool ppm, const int min_charge, const int max_charge,
                          const bool decreasing, DeisotopingBuffers& buffers)
  {
    constexpr Size block = 8;
    const Size n = spec.size();
    // peaks at infinity after the last one: they end the comparisons of the last blocks (and give no hit: inf - inf is NaN)
    buffers.mz.assign(n + 3 * block, std::numeric_limits<float>::infinity());
    buffers.intensity.assign(n + 3 * block, 0.0f);
    buffers.width.assign(n + block, 0.0f);
    buffers.starts.assign(n + block, 0);
    float* const mz = buffers.mz.data();
    float* const intensity = buffers.intensity.data();
    float* const width = buffers.width.data();
    // the margin: the two m/z (at most about 1.1 apart) and their difference are rounded, by 2^-24 of the larger m/z each
    const float relative = static_cast<float>((ppm ? tolerance * 1e-6 * (1.0 + 1e-6) : 0.0) + 4.8e-7);
    const float absolute = static_cast<float>((ppm ? 0.0 : tolerance * (1.0 + 1e-6)) + 1e-6);
    for (Size i = 0; i < n; ++i)
    {
      mz[i] = static_cast<float>(spec[i].getMZ());
      intensity[i] = spec[i].getIntensity();
      width[i] = std::fabs(mz[i]) * relative + absolute;
    }
    buffers.spacing.clear();
    for (int q = min_charge; q <= max_charge; ++q) { buffers.spacing.push_back(static_cast<float>(Constants::C13C12_MASSDIFF_U / q)); }
    // every peak is marked if the tolerance is so wide that a peak can be its own second isotope peak, and if the tolerance
    // or an m/z is negative: the width above is that of the search in double only if neither is (a tolerance in ppm is
    // one of the m/z with its sign there)
    if (tolerance < 0.0 || mz[0] < 0.0f || !(std::max(width[0], width[n - 1]) < buffers.spacing.back()))
    {
      std::fill(buffers.starts.begin(), buffers.starts.end(), 255);
      return;
    }
    const simde__m128 farthest = simde_mm_set1_ps(buffers.spacing.front());
    const simde__m128 no_sign = simde_mm_castsi128_ps(simde_mm_set1_epi32(0x7fffffff));
    const simde__m128 check = simde_mm_castsi128_ps(simde_mm_set1_epi32(decreasing ? -1 : 0));
    for (Size begin = 0; begin < n; begin += block)
    {
      simde__m128 hit[2] = {simde_mm_setzero_ps(), simde_mm_setzero_ps()};
      int near = 1;
      for (Size k = 1; near != 0; ++k)
      {
        near = 0;
        for (Size half = 0; half < 2; ++half)
        {
          const Size at = begin + 4 * half;
          const simde__m128 within = simde_mm_loadu_ps(width + at);
          const simde__m128 distance = simde_mm_sub_ps(simde_mm_loadu_ps(mz + at + k), simde_mm_loadu_ps(mz + at));
          near |= simde_mm_movemask_ps(simde_mm_cmple_ps(simde_mm_sub_ps(distance, farthest), within));
          // (false if one is NaN; not cmpngt: the bundled SIMDe makes it "less or equal")
          const simde__m128 stronger = simde_mm_and_ps(simde_mm_cmpgt_ps(simde_mm_loadu_ps(intensity + at + k), simde_mm_loadu_ps(intensity + at)), check);
          for (Size c = 0; c < buffers.spacing.size(); ++c)
          {
            const simde__m128 error = simde_mm_and_ps(simde_mm_sub_ps(distance, simde_mm_set1_ps(buffers.spacing[c])), no_sign);
            const simde__m128 bit = simde_mm_castsi128_ps(simde_mm_set1_epi32(chargeBit(static_cast<int>(c), 0)));
            hit[half] = simde_mm_or_ps(hit[half], simde_mm_andnot_ps(stronger, simde_mm_and_ps(simde_mm_cmple_ps(error, within), bit)));
          }
        }
      }
      const simde__m128i marks = simde_mm_packs_epi32(simde_mm_castps_si128(hit[0]), simde_mm_castps_si128(hit[1]));
      simde_mm_storel_epi64(reinterpret_cast<simde__m128i*>(buffers.starts.data() + begin), simde_mm_packus_epi16(marks, marks));
    }
  }
}

// static
bool Deisotoper::isToleranceSupported(double fragment_tolerance, bool fragment_unit_ppm)
{
  // Mirror of the precondition enforced by deisotopeAndSingleCharge(): isotope
  // spacing is only resolvable up to 100 ppm / 0.1 Da. Single source of truth for
  // that limit so callers can gate on it instead of replicating the constants.
  return fragment_unit_ppm ? (fragment_tolerance <= 100.0) : (fragment_tolerance <= 0.1);
}

// static
void Deisotoper::deisotopeWithAveragineModel(MSSpectrum& spec,
  double fragment_tolerance,
  bool fragment_unit_ppm,
  int number_of_final_peaks,
  int min_charge,
  int max_charge,
  bool keep_only_deisotoped,
  unsigned int min_isopeaks,
  unsigned int max_isopeaks,
  bool make_single_charged,
  bool annotate_charge,
  bool annotate_iso_peak_count,
  bool add_up_intensity)
{
  OPENMS_PRECONDITION(spec.isSorted(), "Spectrum must be sorted.");

    if (!isToleranceSupported(fragment_tolerance, fragment_unit_ppm))
    {
        throw Exception::IllegalArgument(
                __FILE__,
                __LINE__,
                OPENMS_PRETTY_FUNCTION,
                "Fragment tolerance must not be greater than 100 ppm or 0.1 Da");
    }

  if (min_isopeaks < 2 || max_isopeaks < 2 || min_isopeaks > max_isopeaks)
  {
    throw Exception::IllegalArgument(__FILE__,
      __LINE__,
      OPENMS_PRETTY_FUNCTION,
      "Minimum/maximum number of isotopic peaks must be at least 2 (and min_isopeaks <= max_isopeaks).");
  }

  if (spec.empty()) { return; }

  // remove 0 intensity peaks
  ThresholdMower threshold_mower_filter;
  threshold_mower_filter.filterPeakSpectrum(spec);

  // discard low-intensity peaks
  if (number_of_final_peaks > 0)
  {
    // only keep number_of_final_peaks highest peaks
    NLargest nlargest_filter = NLargest(number_of_final_peaks);
    nlargest_filter.filterPeakSpectrum(spec);
    
    spec.sortByPosition();
  }

  // store additional information if specified
  Size charge_index(0);
  Size iso_peak_count_index(0);

  // reserve integer data array to store charge of peaks
  if (annotate_charge)
  {
    // expand to hold one additional integer data array to hold the charge
    spec.getIntegerDataArrays().resize(spec.getIntegerDataArrays().size() + 1);
    spec.getIntegerDataArrays().back().setName("charge");
    charge_index = spec.getIntegerDataArrays().size() - 1;
  }
  // reserve integer data array to store number of isotopic peaks for each isotopic pattern
  if (annotate_iso_peak_count)
  {
    spec.getIntegerDataArrays().resize(spec.getIntegerDataArrays().size() + 1);
    spec.getIntegerDataArrays().back().setName("iso_peak_count");
    iso_peak_count_index = spec.getIntegerDataArrays().size() - 1;
  }

  // during discovery phase, work on a constant reference (just to make sure we do not modify spec)
  const MSSpectrum& old_spectrum = spec;

  // determine charge seeds and extend them
  std::vector<Size> mono_isotopic_peak_charge(old_spectrum.size(), 0);
  std::vector<Int> features(old_spectrum.size(), -1);
  std::vector<double> mono_iso_peak_intensity(old_spectrum.size(), 0);
  std::vector<Size> iso_peak_count(old_spectrum.size(), 1);
  int feature_number = 0;

  std::vector<Size> extensions;

  // this should be a vector of vectors of length <= max_isopeaks to reflect multiple possible extensions, but for runtime, this is implemented as a flat vector
  std::vector<Size> clusters;
  // keeps track of the stored clusters sizes
  std::vector<Size> stored_cluster_size;
  std::vector<int> charges_of_extensions;

  const float averagine_check_threshold[7] = {0.0f, 0.0f, 0.05f, 0.1f, 0.2f, 0.4f, 0.6f};

  bool has_precursor_data(false);
  double precursor_mass(0);
  if (old_spectrum.getPrecursors().size() == 1)
  {
    // A charge of 0 means the precursor charge is unknown (see Precursor.h).
    // Only apply the precursor-mass constraint when a known charge yields a
    // valid positive neutral mass; otherwise the mass would be 0 (or negative)
    // and every positive-mass fragment cluster would be wrongly rejected.
    const int precursor_charge = old_spectrum.getPrecursors()[0].getCharge();
    if (precursor_charge != 0)
    {
      precursor_mass = (old_spectrum.getPrecursors()[0].getMZ() * precursor_charge) - (Constants::PROTON_MASS_U * precursor_charge);
      has_precursor_data = (precursor_mass > 0);
    }
  }

  for (size_t current_peak = 0; current_peak != old_spectrum.size(); ++current_peak)
  {
    // only process peaks which are not already in a cluster. Would form clusters identical to the cluster they are assigned to,
    // excluding its first peak(s), because only peaks with higher mz are considered for cluster-formation.
    if (features[current_peak] != -1) continue;

    const double current_mz = old_spectrum[current_peak].getMZ();
    const double current_intensity = old_spectrum[current_peak].getIntensity();
    const double tolerance_dalton = fragment_unit_ppm ? Math::ppmToMass(fragment_tolerance, current_mz) : fragment_tolerance;

    clusters.clear();
    stored_cluster_size.clear();
    charges_of_extensions.clear();

    for (int q = min_charge; q <= max_charge; ++q) // all charges are always considered -> order does not matter
    {      
      // try to extend isotopes from mono-isotopic peak

      // do not bother testing charges q (and masses m) with: m/q > precursor_mass/q (or m > precursor_mass)
      if (has_precursor_data)
      {
        double current_theo_mass = (current_mz * q) - (Constants::PROTON_MASS_U * q);
        if (current_theo_mass > (precursor_mass + tolerance_dalton))
        {
          continue;
        }
      }

      // fail early if you do not find a single extension
      const double expected_first_mz = current_mz + Constants::C13C12_MASSDIFF_U / static_cast<double>(q);
      Int p = old_spectrum.findNearest(expected_first_mz, tolerance_dalton);
      if (p == -1) // test for missing peak
      { 
        continue;
      }

      bool found_first_extension = true;

      bool has_min_isopeaks = true;

      extensions.clear();
      extensions.push_back(current_peak);

      // Save frequently used values for performance reasons
      std::vector<double> extensions_intensities = {current_intensity};
      
      // generate averagine distribution for peptide mass corresponding to current mz and charge
      std::vector<double> distr = CoarseIsotopePatternGenerator::approximateIntensities(q * (current_mz - Constants::PROTON_MASS_U), max_isopeaks);
      
      // sum of intensities of both observed and generated peaks is needed for normalization
      double spec_total_intensity = current_intensity;
      double dist_total_intensity = distr[0];

      for (UInt i = 1; i < max_isopeaks; ++i)
      {
        // find next extension (if not first; we found that already)
        if (found_first_extension)
        {
          found_first_extension = false;
        }
        else
        {
          const double expected_mz = current_mz + static_cast<double>(i) * Constants::C13C12_MASSDIFF_U / static_cast<double>(q);
          p = old_spectrum.findNearest(expected_mz, tolerance_dalton);

          if (p == -1)// test for missing peak
          {
            has_min_isopeaks = (i >= min_isopeaks);
            break;
          }
        }

        extensions_intensities.push_back(old_spectrum[p].getIntensity());

        // compare to averagine distribution

        // update sums of intensities
        spec_total_intensity += extensions_intensities.back();
        dist_total_intensity += distr[extensions.size()];

        // compute KL divergence (Sum over all x: P(x) * log(P(x) / Q(x));
        float KL = 0;
        for (unsigned int peak = 0; peak != extensions.size() + 1; ++peak)
        {
          // normalize spectrum intensities and averagine distribution intensities as this is a density measure and 
          // thresholds were probably determined for distributions adding up to 1
          double Px = extensions_intensities[peak] / spec_total_intensity;
          KL += Px * log(Px / (distr[peak] / dist_total_intensity));
        }

        // choose threshold corresponding to cluster size
        float curr_threshold = (extensions.size() + 1 >= 6) ? averagine_check_threshold[6] : averagine_check_threshold[extensions.size() + 1];
          
        // compare to threshold and stop extension if distribution does not fit well enough
        if (KL > curr_threshold)
        {
          has_min_isopeaks = (i >= min_isopeaks);
          break;
        }

        // if model check passed:
        extensions.push_back(p);

        if (annotate_iso_peak_count)
        {
          // with "+ 1" the monoisotopic peak is counted as well
          // current peak is the monoisotopic peak
          iso_peak_count[current_peak] = i + 1;
        }
      } // cluster has been formed

      if (has_min_isopeaks)
      {
        for (UInt i = 0; i != max_isopeaks; ++i)
        {
          clusters.push_back(i < extensions.size() ? extensions[i] : 0);
        }
        stored_cluster_size.push_back(extensions.size());
        charges_of_extensions.push_back(q);
      }
    } // all charges tested, clusters complete
    // if current_peak is possible monoisotopic peak, pick the best of its clusters and annotate peaks with a feature number
    if (!clusters.empty())
    {
      // pick cluster with largest size and highest charge (since all have the same monoisotopic peak)
      UInt best_idx = 0;
      if (stored_cluster_size.size() > 1)// more than one cluster was found
      {
        Size largest_size = 0;
        Int best_cluster_charge = min_charge;

        for (UInt i = 0; i != stored_cluster_size.size(); ++i)
        {
          if ((stored_cluster_size[i] > largest_size) || ((stored_cluster_size[i] == largest_size) && (charges_of_extensions[i] > best_cluster_charge)))
          {
            largest_size = stored_cluster_size[i];
            best_cluster_charge = charges_of_extensions[i];
            best_idx = i;
          }
        }
      }

      // save result
      mono_isotopic_peak_charge[current_peak] = charges_of_extensions[best_idx];
      for (UInt i = 0; i != stored_cluster_size[best_idx]; ++i)
      {
        features[clusters[best_idx * max_isopeaks + i]] = feature_number;

        if (add_up_intensity)
        {
          mono_iso_peak_intensity[current_peak] += old_spectrum[clusters[best_idx * max_isopeaks + i]].getIntensity();
        }
      }
      ++feature_number;
    }
  }

  // apply changes, i.e. select the indices which should survive
  std::vector<Size> select_idx;

  for (size_t i = 0; i != spec.size(); ++i)
  {

    Size z = mono_isotopic_peak_charge[i];
    if (annotate_charge)
    {
      spec.getIntegerDataArrays()[charge_index].push_back((int)z);
    }
    if (annotate_iso_peak_count)
    {
      spec.getIntegerDataArrays()[iso_peak_count_index].push_back((int)iso_peak_count[i]);
    }

    if (!keep_only_deisotoped)
    { // keep all unassigned peaks
      if (features[i] < 0) // this peak is not part of a cluster
      {
        select_idx.push_back(i);
        continue;
      }
    }

    if (z != 0) // this is a monoisotopic peak
    {
      if (add_up_intensity)
      {
        spec[i].setIntensity(mono_iso_peak_intensity[i]);
      }

      // convert mono-isotopic peak with charge assigned by deisotoping
      if (make_single_charged)
      {
        spec[i].setMZ(spec[i].getMZ() * z - (z - 1) * Constants::PROTON_MASS_U);
      }
      select_idx.push_back(i);
    }
  }

  // properly subsets all datapoints (incl. dataArrays)
  spec.select(select_idx);
  if (make_single_charged)
  {
    spec.sortByPosition();
  }
  return;
}

// static
void Deisotoper::deisotopeAndSingleCharge(MSSpectrum& spec,
                      double fragment_tolerance,
                      bool fragment_unit_ppm,
                      int min_charge,
                      int max_charge,
                      bool keep_only_deisotoped,
                      unsigned int min_isopeaks,
                      unsigned int max_isopeaks,
                      bool make_single_charged,
                      bool annotate_charge,
                      bool annotate_iso_peak_count,
                      bool use_decreasing_model,
                      unsigned int start_intensity_check,
                      bool add_up_intensity,
                      bool annotate_features)
{
  OPENMS_PRECONDITION(spec.isSorted(), "Spectrum must be sorted.");

    if (!isToleranceSupported(fragment_tolerance, fragment_unit_ppm))
    {
        throw Exception::IllegalArgument(
                __FILE__,
                __LINE__,
                OPENMS_PRETTY_FUNCTION,
                "Fragment tolerance must not be greater than 100 ppm or 0.1 Da");
    }

  if (min_isopeaks < 2 || max_isopeaks < 2 || min_isopeaks > max_isopeaks)
  {
    throw Exception::IllegalArgument(__FILE__,
		    __LINE__,
		    OPENMS_PRETTY_FUNCTION,
		    "Minimum/maximum number of isotopic peaks must be at least 2 (and min_isopeaks <= max_isopeaks).");
  }

  if (spec.empty())
  { 
    return; 
  }
  // the faster searches and merge below need it (it holds for a sorted spectrum, unless an m/z is not finite)
  const bool sorted_and_finite = min_charge > 0 && min_charge <= max_charge && sortedAndFinite(spec);

  Size charge_index{};
  Size iso_peak_count_index{}, feature_number_dataarray_index{};

  // reserve integer data array to store charge of peaks
  if (annotate_charge)
  {
    // expand to hold one additional integer data array to hold the charge
    spec.getIntegerDataArrays().resize(spec.getIntegerDataArrays().size() + 1);
    spec.getIntegerDataArrays().back().setName("charge");
    charge_index = spec.getIntegerDataArrays().size()-1;
  }
  // reserve integer data array to store number of isotopic peaks for each isotopic pattern
  if (annotate_iso_peak_count)
  {
    spec.getIntegerDataArrays().resize(spec.getIntegerDataArrays().size() + 1);
    spec.getIntegerDataArrays().back().setName("iso_peak_count");
    iso_peak_count_index = spec.getIntegerDataArrays().size()-1;
  }

  if (annotate_features)
  {
    spec.getIntegerDataArrays().resize(spec.getIntegerDataArrays().size() + 1);
    spec.getIntegerDataArrays().back().setName("feature_number");
    feature_number_dataarray_index = spec.getIntegerDataArrays().size() - 1;  
  }

  // during discovery phase, work on a constant reference (just to make sure we do not modify spec)
  const MSSpectrum& old_spectrum = spec;

  // the buffers of a spectrum of more than 2^16 peaks are not kept (bounds the memory a thread holds on to)
  static thread_local DeisotopingBuffers kept_buffers;
  DeisotopingBuffers own_buffers;
  DeisotopingBuffers& buffers = old_spectrum.size() <= 65536 ? kept_buffers : own_buffers;

  // determine charge seeds and extend them
  std::vector<size_t>& mono_isotopic_peak = buffers.mono_isotopic_peak;
  mono_isotopic_peak.assign(old_spectrum.size(), 0);
  std::vector<int>& features = buffers.features;
  features.assign(old_spectrum.size(), -1);
  std::vector<double>& mono_iso_peak_intensity = buffers.mono_iso_peak_intensity;
  mono_iso_peak_intensity.assign(old_spectrum.size(), 0);
  std::vector<Size>& iso_peak_count = buffers.iso_peak_count;
  iso_peak_count.assign(old_spectrum.size(), 1);
  int feature_number = 0;

  std::vector<size_t>& extensions = buffers.extensions;
  if (sorted_and_finite)
  {
    markEnvelopeStarts(old_spectrum, fragment_tolerance, fragment_unit_ppm, min_charge, max_charge,
                       use_decreasing_model && start_intensity_check <= 1, buffers);
  }

  bool has_precursor_data(false);
  double precursor_mass(0);
  if (old_spectrum.getPrecursors().size() == 1)
  {
    // A charge of 0 means the precursor charge is unknown (see Precursor.h).
    // Only apply the precursor-mass constraint when a known charge yields a
    // valid positive neutral mass; otherwise the mass would be 0 (or negative)
    // and every positive-mass fragment cluster would be wrongly rejected.
    const int precursor_charge = old_spectrum.getPrecursors()[0].getCharge();
    if (precursor_charge != 0)
    {
      precursor_mass = (old_spectrum.getPrecursors()[0].getMZ() * precursor_charge) - (Constants::PROTON_MASS_U * precursor_charge);
      has_precursor_data = (precursor_mass > 0);
    }
  }

  for (size_t current_peak = 0; current_peak != old_spectrum.size(); ++current_peak)
  {
    const double current_mz = old_spectrum[current_peak].getMZ();
    if (sorted_and_finite && !buffers.starts[current_peak]) { continue; } // no second isotope peak at any charge

    for (int q = max_charge; q >= min_charge; --q) // important: test charge hypothesis from high to low
    {
      // try to extend isotopes from mono-isotopic peak
      // if extension larger then min_isopeaks possible:
      //   - save charge q in mono_isotopic_peak[]
      //   - annotate_charge all isotopic peaks with feature number
      // only process peaks which have no assigned feature number (and a second isotope peak at this charge)
      if (features[current_peak] == -1 && (!sorted_and_finite || (buffers.starts[current_peak] & chargeBit(q, min_charge))))
      {
        bool has_min_isopeaks = true;
        const double tolerance_dalton = fragment_unit_ppm ? Math::ppmToMass(fragment_tolerance, current_mz) : fragment_tolerance;

        // do not bother testing charges q (and masses m) with: m/q > precursor_mass/q (or m > precursor_mass)
        if (has_precursor_data)
        {
          double current_theo_mass = (current_mz * q) - (Constants::PROTON_MASS_U * q);
          if (current_theo_mass > (precursor_mass + tolerance_dalton))
          {
            continue;
          }
        }

        extensions.clear();
        extensions.push_back(current_peak);
        Size search_from = current_peak; // the peaks before it lie below the expected m/z (findNearestFrom())
        for (unsigned int i = 1; i < max_isopeaks; ++i)
        {
          const double expected_mz = current_mz + static_cast<double>(i) * Constants::C13C12_MASSDIFF_U / static_cast<double>(q);
          const int p = sorted_and_finite && (search_from == 0 || old_spectrum[search_from - 1].getMZ() < expected_mz)
                          ? findNearestFrom(old_spectrum, expected_mz, tolerance_dalton, search_from)
                          : old_spectrum.findNearest(expected_mz, tolerance_dalton);
          if (p == -1) // test for missing peak
          {
            has_min_isopeaks = (i >= min_isopeaks);
            break;
          }
          else
          {
            // Possible improvement: include proper averagine model filtering
            // for now start at the peak with i = start_intensity_check to test hypothesis
            // if start_intensity_check = 0 or 1, start checking by comparing monoisotopic and second isotopic peak
            // if start_intensity_check = 2, start checking by comparing second isotopic peak with the third, etc.
            // Note: this is a common approach used in several other search engines
            if (use_decreasing_model && (i >= start_intensity_check) && (old_spectrum[p].getIntensity() > old_spectrum[extensions.back()].getIntensity()))
            {
              has_min_isopeaks = (i >= min_isopeaks);
              break;
            }
            // averagine check passed or skipped
            extensions.push_back(p);
            if (annotate_iso_peak_count)
            {
              iso_peak_count[current_peak] = i + 1; // with "+ 1" the monoisotopic peak is counted as well
            }
          }
        }

        if (has_min_isopeaks)
        {
          mono_isotopic_peak[current_peak] = q;
          // (used with add_up_intensity; it starts from the peak's own intensity, not from 0: the sum of zeros keeps its sign)
          double envelope_intensity = old_spectrum[current_peak].getIntensity();
          features[current_peak] = feature_number;
          for (Size e = 1; e < extensions.size(); ++e)
          {
            features[extensions[e]] = feature_number;
            envelope_intensity += old_spectrum[extensions[e]].getIntensity();
          }
          mono_iso_peak_intensity[current_peak] = envelope_intensity;
          ++feature_number;
        }
      }
    }
  }

  // (copies: the buffers are reused)
  const auto annotate = [&spec](Size array, const auto& values) { spec.getIntegerDataArrays()[array].std::vector<Int>::assign(values.begin(), values.end()); };
  if (annotate_features) { annotate(feature_number_dataarray_index, features); } // assign feature indices
  if (annotate_charge) { annotate(charge_index, mono_isotopic_peak); }
  if (annotate_iso_peak_count) { annotate(iso_peak_count_index, iso_peak_count); }

  // apply changes, i.e. select the indices which should survive
  std::vector<Size>& select_idx = buffers.select_idx;
  std::vector<std::pair<double, Size>>& moved = buffers.moved;
  select_idx.resize(spec.size());
  moved.clear();
  Size kept = 0;
  for (size_t i = 0; i != spec.size(); ++i)
  {
    const Size z = mono_isotopic_peak[i];
    if (z == 0)
    {
      select_idx[kept] = i;
      kept += (!keep_only_deisotoped && features[i] < 0) ? 1 : 0; // keep all unassigned peaks
      continue;
    }
    if (add_up_intensity)
    {
      spec[i].setIntensity(mono_iso_peak_intensity[i]);
    }
    // convert mono-isotopic peak with charge assigned by deisotoping
    if (make_single_charged && z > 1)
    {
      spec[i].setMZ(spec[i].getMZ() * z - (z - 1) * Constants::PROTON_MASS_U);
      if (sorted_and_finite)
      {
        moved.emplace_back(spec[i].getMZ(), i);
        continue;
      }
    }
    select_idx[kept++] = i;
  }
  select_idx.resize(kept);

  // The order of spec.select() followed by spec.sortByPosition() (a stable sort by m/z): the other peaks are in order
  // already, so the few converted ones are sorted and merged in from the end (of peaks of the same m/z the one that came
  // first in the spectrum first).
  if (sorted_and_finite)
  {
    std::sort(moved.begin(), moved.end());
    Size rest = select_idx.size(), to = rest + moved.size();
    select_idx.resize(to);
    for (Size m = moved.size(); m > 0;)
    {
      const Size i = rest > 0 ? select_idx[rest - 1] : 0;
      if (rest > 0 && std::make_pair(spec[i].getMZ(), i) > moved[m - 1]) { select_idx[--to] = i; --rest; }
      else { select_idx[--to] = moved[--m].second; }
    }
    // (select() puts the peaks into storage of their number: written in place, they kept the storage of all peaks of the
    // spectrum, a sixth more than they need in an Astral run, for as long as the caller keeps the spectrum)
    spec.select(select_idx);
    return;
  }
  // properly subsets all datapoints (incl. dataArrays)
  spec.select(select_idx);
  spec.sortByPosition();
  return;
}
} // namespace
