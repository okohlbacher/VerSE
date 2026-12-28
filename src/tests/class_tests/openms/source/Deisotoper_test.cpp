// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
// 
// --------------------------------------------------------------------------
// $Maintainer: Timo Sachsenberg $
// $Authors: Andreas Bertsch $
// --------------------------------------------------------------------------

#include <OpenMS/CONCEPT/ClassTest.h>
#include <OpenMS/test_config.h>

///////////////////////////

#include <iostream>
#include <OpenMS/CHEMISTRY/AASequence.h>
#include <OpenMS/CHEMISTRY/ISOTOPEDISTRIBUTION/CoarseIsotopePatternGenerator.h>
#include <OpenMS/CHEMISTRY/TheoreticalSpectrumGenerator.h>
#include <OpenMS/CONCEPT/Constants.h>
#include <OpenMS/MATH/MathFunctions.h>
#include <OpenMS/PROCESSING/DEISOTOPING/Deisotoper.h>
#include <OpenMS/FORMAT/MzMLFile.h>
#include <OpenMS/KERNEL/MSExperiment.h>
#include <OpenMS/KERNEL/MSSpectrum.h>
#include <OpenMS/METADATA/Precursor.h>
#include <OpenMS/SYSTEM/File.h>
#include <OpenMS/SYSTEM/SystemSettings.h>

#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

///////////////////////////

namespace
{
  using namespace OpenMS;

  // Deisotoper::deisotopeAndSingleCharge() as it was before its searches were made faster, a plain copy: every peak is
  // tried at every charge with MSSpectrum::findNearest(), the kept peaks are selected and sorted by m/z again.
  void plainDeisotopeAndSingleCharge(MSSpectrum& spec, double fragment_tolerance, bool fragment_unit_ppm, int min_charge, int max_charge,
                                     bool keep_only_deisotoped, unsigned int min_isopeaks, unsigned int max_isopeaks,
                                     bool make_single_charged, bool annotate_charge, bool annotate_iso_peak_count,
                                     bool use_decreasing_model, unsigned int start_intensity_check, bool add_up_intensity,
                                     bool annotate_features)
  {
    if (spec.empty()) { return; }
    Size charge_index{}, iso_peak_count_index{}, feature_number_index{};
    const auto new_array = [&spec](const char* name) {
      spec.getIntegerDataArrays().resize(spec.getIntegerDataArrays().size() + 1);
      spec.getIntegerDataArrays().back().setName(name);
      return spec.getIntegerDataArrays().size() - 1;
    };
    if (annotate_charge) { charge_index = new_array("charge"); }
    if (annotate_iso_peak_count) { iso_peak_count_index = new_array("iso_peak_count"); }
    if (annotate_features) { feature_number_index = new_array("feature_number"); }

    const MSSpectrum& old_spectrum = spec;
    std::vector<size_t> mono_isotopic_peak(old_spectrum.size(), 0);
    std::vector<int> features(old_spectrum.size(), -1);
    std::vector<double> mono_iso_peak_intensity(old_spectrum.size(), 0);
    std::vector<Size> iso_peak_count(old_spectrum.size(), 1);
    int feature_number = 0;
    std::vector<size_t> extensions;

    bool has_precursor_data(false);
    double precursor_mass(0);
    if (old_spectrum.getPrecursors().size() == 1)
    {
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
      if (add_up_intensity) { mono_iso_peak_intensity[current_peak] = old_spectrum[current_peak].getIntensity(); }
      for (int q = max_charge; q >= min_charge; --q)
      {
        if (features[current_peak] != -1) { continue; }
        bool has_min_isopeaks = true;
        const double tolerance_dalton = fragment_unit_ppm ? Math::ppmToMass(fragment_tolerance, current_mz) : fragment_tolerance;
        if (has_precursor_data)
        {
          const double current_theo_mass = (current_mz * q) - (Constants::PROTON_MASS_U * q);
          if (current_theo_mass > (precursor_mass + tolerance_dalton)) { continue; }
        }
        extensions.clear();
        extensions.push_back(current_peak);
        for (unsigned int i = 1; i < max_isopeaks; ++i)
        {
          const double expected_mz = current_mz + static_cast<double>(i) * Constants::C13C12_MASSDIFF_U / static_cast<double>(q);
          const int p = old_spectrum.findNearest(expected_mz, tolerance_dalton);
          if (p == -1
              || (use_decreasing_model && (i >= start_intensity_check)
                  && (old_spectrum[p].getIntensity() > old_spectrum[extensions.back()].getIntensity())))
          {
            has_min_isopeaks = (i >= min_isopeaks);
            break;
          }
          extensions.push_back(p);
          if (annotate_iso_peak_count) { iso_peak_count[current_peak] = i + 1; }
        }
        if (has_min_isopeaks)
        {
          mono_isotopic_peak[current_peak] = q;
          for (unsigned int i = 0; i != extensions.size(); ++i)
          {
            features[extensions[i]] = feature_number;
            if (add_up_intensity && (i != 0)) { mono_iso_peak_intensity[current_peak] += old_spectrum[extensions[i]].getIntensity(); }
          }
          ++feature_number;
        }
      }
    }

    std::vector<Size> select_idx;
    for (size_t i = 0; i != spec.size(); ++i)
    {
      const Size z = mono_isotopic_peak[i];
      if (annotate_features) { spec.getIntegerDataArrays()[feature_number_index].push_back(features[i]); }
      if (annotate_charge) { spec.getIntegerDataArrays()[charge_index].push_back(static_cast<int>(z)); }
      if (annotate_iso_peak_count) { spec.getIntegerDataArrays()[iso_peak_count_index].push_back(static_cast<int>(iso_peak_count[i])); }
      if (add_up_intensity) { spec[i].setIntensity(mono_iso_peak_intensity[i]); }
      if (!keep_only_deisotoped && features[i] < 0)
      {
        select_idx.push_back(i);
        continue;
      }
      if (z == 0) { continue; }
      if (make_single_charged) { spec[i].setMZ(spec[i].getMZ() * z - (z - 1) * Constants::PROTON_MASS_U); }
      select_idx.push_back(i);
    }
    spec.select(select_idx);
    spec.sortByPosition();
  }

  // Whether two spectra hold the same peaks (bit by bit; two intensities that are not numbers count as equal) and data arrays
  bool samePeaksAndArrays(const MSSpectrum& a, const MSSpectrum& b)
  {
    if (a.size() != b.size()) { return false; }
    for (Size i = 0; i < a.size(); ++i)
    {
      const double mz_a = a[i].getMZ(), mz_b = b[i].getMZ();
      const float intensity_a = a[i].getIntensity(), intensity_b = b[i].getIntensity();
      if (std::memcmp(&mz_a, &mz_b, sizeof(double)) != 0) { return false; }
      if (std::memcmp(&intensity_a, &intensity_b, sizeof(float)) != 0 && !(std::isnan(intensity_a) && std::isnan(intensity_b))) { return false; }
    }
    return a.getIntegerDataArrays() == b.getIntegerDataArrays() && a.getFloatDataArrays() == b.getFloatDataArrays()
           && a.getStringDataArrays() == b.getStringDataArrays();
  }

  // Random peaks between @p low and @p high, most of them in isotope envelopes whose peaks lie in, just inside the ends
  // of and just outside the tolerance window. @p odd adds peaks of equal m/z and intensities that are equal, zero,
  // infinite or not a number.
  MSSpectrum randomIsotopeSpectrum(std::mt19937& rng, Size peaks, double low, double high, double tolerance, bool ppm, bool odd)
  {
    const auto pick = [&rng](Size n) { return std::uniform_int_distribution<Size>(0, n - 1)(rng); };
    // (@p to may be below @p from: a tolerance in ppm is negative at a negative m/z)
    const auto uniform = [&rng](double from, double to) { return from + (to - from) * std::uniform_real_distribution<double>()(rng); };
    const auto intensity = [&]() -> float {
      if (odd)
      {
        switch (pick(12))
        {
          case 0: return std::numeric_limits<float>::quiet_NaN();
          case 1: return 0.0f;
          case 2: return -0.0f;
          case 3: return std::numeric_limits<float>::infinity();
          case 4: case 5: case 6: case 7: return static_cast<float>(1 + pick(3)); // equal intensities
          default: break;
        }
      }
      return static_cast<float>(std::exp(uniform(0.0, 10.0)));
    };
    MSSpectrum spectrum;
    while (spectrum.size() < peaks)
    {
      const double mz = uniform(low, high);
      spectrum.emplace_back(mz, intensity());
      if (odd && pick(10) == 0) { spectrum.emplace_back(mz, intensity()); } // the same m/z again
      if (pick(4) == 0) { continue; } // a peak of its own
      const int q = static_cast<int>(1 + pick(6));
      const double width = ppm ? Math::ppmToMass(tolerance, mz) : tolerance;
      const Size members = 1 + pick(5);
      float last = spectrum.back().getIntensity();
      for (Size i = 1; i <= members && spectrum.size() < peaks; ++i)
      {
        // (the window as the deisotoper computes it)
        const double expected = mz + static_cast<double>(i) * Constants::C13C12_MASSDIFF_U / static_cast<double>(q);
        // (inside and outside by a millionth of the tolerance: far more than the rounding in double precision, far less
        // than what single precision resolves)
        double at = expected;
        switch (pick(8))
        {
          case 0: at = expected + width * (1.0 - 1e-6); break;
          case 1: at = expected - width * (1.0 - 1e-6); break;
          case 2: at = expected + width * (1.0 + 1e-6); break;
          case 3: at = expected - width * (1.0 + 1e-6); break;
          case 4: break;
          default: at = expected + uniform(-width, width); break;
        }
        // mostly falling intensities, as the model of the deisotoper expects them
        const float next = pick(4) == 0 ? intensity() : (pick(5) == 0 ? last : last * static_cast<float>(uniform(0.3, 1.0)));
        spectrum.emplace_back(at, next);
        last = next;
      }
    }
    spectrum.sortByPosition();
    return spectrum;
  }
}

START_TEST(Deisotoper, "$Id$")

/////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////

using namespace OpenMS;
using namespace std;

		    
START_SECTION(static void deisotopeAndSingleChargeMSSpectrum(MSSpectrum& in,
                                          double fragment_tolerance, 
                                          bool fragment_unit_ppm,
                                          int min_charge = 1, 
                                          int max_charge = 3,
                                          bool keep_only_deisotoped = false,
                                          unsigned int min_isopeaks = 3, 
                                          unsigned int max_isopeaks = 10,
                                          bool make_single_charged = true,
                                          bool annotate_charge = false))
{
   MSSpectrum two_patterns{
     // one charge one pattern
     {100.0, 1.0},
     {100.0 + Constants::C13C12_MASSDIFF_U, 1.0},
     {100.0 + 2.0 * Constants::C13C12_MASSDIFF_U, 1.0},
     // one charge two pattern
     {200.0, 1.0},
     {200.0 + 0.5 * Constants::C13C12_MASSDIFF_U, 1.0},
     {200.0 + 2.0 * 0.5 * Constants::C13C12_MASSDIFF_U, 1.0}
   };

   MSSpectrum theo0 = two_patterns;
   Deisotoper::deisotopeAndSingleCharge(theo0, 
		   10.0, 
		   true, 
		   1, 
		   2, 
		   true, 
		   2,
		   10,
		   false, 
		   true);

   TEST_EQUAL(theo0.size(), 2); // two peaks after deisotoping
   TEST_REAL_SIMILAR(theo0[0].getMZ(), 100); 
   TEST_REAL_SIMILAR(theo0[1].getMZ(), 200); 

   theo0 = two_patterns;
   Deisotoper::deisotopeAndSingleCharge(theo0, 
		   10.0, 
		   true, 
		   1, 
		   2, 
		   true, 
		   2,
		   10,
		   true,  // convert to charge 1
		   true);

   TEST_EQUAL(theo0.size(), 2); // two peaks after deisotoping
   TEST_REAL_SIMILAR(theo0[0].getMZ(), 100); 
   TEST_REAL_SIMILAR(theo0[1].getMZ(), 400.0 - Constants::PROTON_MASS_U); 

   // create a theoretical spectrum generator 
   // and configure to add isotope patterns
   TheoreticalSpectrumGenerator spec_generator;
   Param param = spec_generator.getParameters();
   param.setValue("isotope_model", "coarse");
   param.setValue("max_isotope", 3);
   param.setValue("add_a_ions", "false");
   param.setValue("add_b_ions", "false");
   param.setValue("add_losses", "false");
   param.setValue("add_precursor_peaks", "false");
   spec_generator.setParameters(param);
   MSSpectrum theo1;
   AASequence peptide1 = AASequence::fromString("PEPTIDE");
   spec_generator.getSpectrum(theo1, peptide1, 1, 2);// charge 1..2
   TEST_EQUAL(theo1.size(), 36);
   theo1.sortByPosition();
   Deisotoper::deisotopeAndSingleCharge(theo1, 
		   10.0, 
		   true, 
		   1, 
		   2, 
		   true, 
		   2,
		   10,
		   false, 
		   true);
   // create theoretical spectrum without isotopic peaks for comparison to the deisotoped one
   param.setValue("isotope_model", "none");  // disable additional isotopes
   spec_generator.setParameters(param);
   MSSpectrum theo1_noiso;
   spec_generator.getSpectrum(theo1_noiso, peptide1, 1, 2); // charge 1..2
   TEST_EQUAL(theo1.size(), theo1_noiso.size()); // same number of peaks after deisotoping

   // load data with small intensity satellite peaks (e.g., amidation)
   MSExperiment input1;
   MzMLFile().load(OPENMS_GET_TEST_DATA_PATH("Deisotoper_input1.mzML"), input1);
   Deisotoper::deisotopeAndSingleCharge(input1[0], 
		   0.01,  // Da
		   false, 
		   1, 
		   3, 
		   false, 
		   2,
		   10,
		   false, 
		   true,
       false, // no iso peak count annotation
       true, // decreasing isotope model
       2, // enforce only starting from second peak
       true);
   std::string temp_file1 = SystemSettings::getTempDirectory() + "/" + File::getUniqueName() + "_Deisotoper_output1.mzML";
   MzMLFile().store(temp_file1, input1);
   File::remove(temp_file1);

   // load data with small intensity satellite peaks (e.g., amidation)
   MSExperiment input2;
   std::string input2_path = OPENMS_GET_TEST_DATA_PATH("Deisotoper_input2.mzML");
   if (File::exists(input2_path))
   {
     MzMLFile().load(input2_path, input2);
   }
   else
   {
     // Fallback: reuse input1 dataset if the second input is not available
     MzMLFile().load(OPENMS_GET_TEST_DATA_PATH("Deisotoper_input1.mzML"), input2);
   }
   Deisotoper::deisotopeAndSingleCharge(input2[0], 
		   0.01,  // Da
		   false, 
		   1, 
		   3, 
		   false, 
		   2,
		   10,
		   false, 
		   true,
       false, // no iso peak count annotation
       true, // decreasing isotope model
       2, // enforce only starting from second peak
       true);
   std::string temp_file2 = SystemSettings::getTempDirectory() + "/" + File::getUniqueName() + "_Deisotoper_output2.mzML";
   MzMLFile().store(temp_file2, input2);
   File::remove(temp_file2);

   // Regression test for issue #10067: a precursor with unknown charge (0) must
   // not activate the precursor-mass constraint (which would use a zero mass and
   // reject every fragment cluster, emptying the spectrum with keep_only_deisotoped).
   {
     MSSpectrum base{
       // one doubly-charged isotope cluster (0.5 Da spacing)
       {200.0, 1.0},
       {200.0 + 0.5 * Constants::C13C12_MASSDIFF_U, 1.0},
       {200.0 + 1.0 * Constants::C13C12_MASSDIFF_U, 1.0}
     };

     // (a) no precursor: cluster is detected and collapsed to its monoisotopic peak
     MSSpectrum s = base;
     Deisotoper::deisotopeAndSingleCharge(s, 10.0, true, 1, 2, true, 2, 10, false, true);
     TEST_EQUAL(s.size(), 1);
     const MSSpectrum without_precursor = s;

     // (b) precursor present but charge unknown (0): must behave like (a), not empty the spectrum
     s = base;
     Precursor prec_unknown;
     prec_unknown.setMZ(200.0);
     prec_unknown.setCharge(0);
     s.setPrecursors({prec_unknown});
     Deisotoper::deisotopeAndSingleCharge(s, 10.0, true, 1, 2, true, 2, 10, false, true);
     TEST_EQUAL(s.size(), without_precursor.size());
     TEST_REAL_SIMILAR(s[0].getMZ(), without_precursor[0].getMZ());
     TEST_REAL_SIMILAR(s[0].getMZ(), 200.0);
     TEST_TRUE(s.getIntegerDataArrays() == without_precursor.getIntegerDataArrays());
     TEST_EQUAL(s.getIntegerDataArrays()[0][0], 2);

     // (c) known precursor charge large enough to keep the fragment cluster: cluster retained
     //     and annotated with the detected charge (2)
     s = base;
     Precursor prec_known;
     prec_known.setMZ(2000.0);
     prec_known.setCharge(2);
     s.setPrecursors({prec_known});
     Deisotoper::deisotopeAndSingleCharge(s, 10.0, true, 1, 2, true, 2, 10, false, true);
     TEST_EQUAL(s.size(), 1);
     TEST_EQUAL(s.getIntegerDataArrays().size(), 1);
     TEST_EQUAL(s.getIntegerDataArrays()[0].size(), 1);
     TEST_EQUAL(s.getIntegerDataArrays()[0][0], 2);

     // (d) known precursor charge whose neutral mass is below the fragment cluster: the
     //     constraint is still functional and rejects the cluster (empty with keep_only)
     s = base;
     Precursor prec_low;
     prec_low.setMZ(100.0);
     prec_low.setCharge(1);
     s.setPrecursors({prec_low});
     Deisotoper::deisotopeAndSingleCharge(s, 10.0, true, 1, 2, true, 2, 10, false, true);
     TEST_EQUAL(s.size(), 0);

     // (e) retention mode (keep_only_deisotoped=false) with an unassigned peak and unknown
     //     precursor charge: the cluster collapses to its monoisotopic peak and the
     //     unrelated peak is retained rather than dropped
     MSSpectrum base_plus = base;
     Peak1D lone;
     lone.setIntensity(1.0);
     lone.setMZ(600.0);
     base_plus.push_back(lone);
     base_plus.sortByPosition();
     MSSpectrum retained_without_precursor = base_plus;
     Deisotoper::deisotopeAndSingleCharge(retained_without_precursor, 10.0, true, 1, 2, false, 2, 10, false, true);
     s = base_plus;
     s.setPrecursors({prec_unknown});
     Deisotoper::deisotopeAndSingleCharge(s, 10.0, true, 1, 2, false, 2, 10, false, true);
     TEST_EQUAL(s.size(), 2);
     TEST_REAL_SIMILAR(s[0].getMZ(), 200.0);
     TEST_REAL_SIMILAR(s[1].getMZ(), 600.0);
     TEST_EQUAL(s.size(), retained_without_precursor.size());
     TEST_REAL_SIMILAR(s[0].getMZ(), retained_without_precursor[0].getMZ());
     TEST_REAL_SIMILAR(s[1].getMZ(), retained_without_precursor[1].getMZ());
     TEST_TRUE(s.getIntegerDataArrays() == retained_without_precursor.getIntegerDataArrays());
     TEST_EQUAL(s.getIntegerDataArrays()[0][0], 2);
     TEST_EQUAL(s.getIntegerDataArrays()[0][1], 0);
   }
}
END_SECTION

START_SECTION(static void deisotopeWithAveragineModel(MSSpectrum& spectrum,
                                                      double fragment_tolerance,
                                                      bool fragment_unit_ppm))
{
  // spectrum with one isotopic pattern
  MSSpectrum spec;
  CoarseIsotopePatternGenerator gen(5);
  IsotopeDistribution distr = gen.estimateFromPeptideWeight(700);
  double base_mz1 = distr[0].getMZ();
  for (auto it = distr.begin(); it != distr.end(); ++it)
  {
    if (it->getIntensity() != 0)
    {
      it->setIntensity(it->getIntensity() * 10);
      spec.push_back(*it);
    }
  }
  spec.sortByPosition();
  MSSpectrum theo(spec);
  Deisotoper::deisotopeWithAveragineModel(theo, 10.0, true);
  TEST_EQUAL(theo.size(), 1);
  TEST_REAL_SIMILAR(theo[0].getMZ(), base_mz1);

  // Peaks before and after spectrum should not be chosen
  // Shows a fault of the old algorithm occurring with e.g. deamination
  double correct_monoiso = theo.getBasePeak()->getMZ();
  double deamin_mz = spec.front().getMZ() - OpenMS::Constants::NEUTRON_MASS_U;
  Peak1D deamin_peak = Peak1D(deamin_mz, 0.06f);
  spec.push_back(deamin_peak);
  spec.sortByPosition();
  theo = spec;
  MSSpectrum theo1(spec);
  Deisotoper::deisotopeWithAveragineModel(theo, 10.0, true, 5000, 1, 3, true);//keep only deisotoped
  TEST_REAL_SIMILAR(theo.front().getMZ(), correct_monoiso);
  Deisotoper::deisotopeAndSingleCharge(theo1, 10.0, true, 1, 3, true);
  TEST_NOT_EQUAL(theo1.front().getMZ(), correct_monoiso);// passes -> not equal

  // Test a peak with zero intensitiy
  double add_mz = spec.back().getMZ() + OpenMS::Constants::C13C12_MASSDIFF_U;
  Peak1D add_peak(add_mz, 0.0);
  spec.push_back(add_peak);
  theo = spec;
  Deisotoper::deisotopeWithAveragineModel(theo, 10.0, true);
  TEST_NOT_EQUAL(theo.back().getIntensity(), 0.0);// the new peak should be removed

  // Additional peaks that only fit m/z - wise should not disturb cluster formation
  spec.back().setIntensity(20);// intensity is a lot too high to fit correct distribution
  theo = spec;
  Deisotoper::deisotopeWithAveragineModel(theo, 10.0, true, -1);// do not remove low intensities
  TEST_EQUAL(theo.size(), 3);
  TEST_REAL_SIMILAR(theo.back().getMZ(), add_mz);// last peak is still there

  // spectrum with two isotopic patterns
  distr = gen.estimateFromPeptideWeight(500);
  double base_mz2 = distr[0].getMZ();
  for (auto it = distr.begin(); it != distr.end(); ++it)
  {
    if (it->getIntensity() != 0)
    {
      it->setMZ((it->getMZ() + OpenMS::Constants::PROTON_MASS_U) / 2);// set to charge 2
      spec.push_back((*it));
    }
  }
  theo = spec;
  theo.sortByPosition();
  Deisotoper::deisotopeWithAveragineModel(theo, 10.0, true, 5000, 1, 3, true);// keep only deisotoped
  TEST_EQUAL(theo.size(), 2);
  TEST_EQUAL(theo[0].getMZ(), base_mz2);
  TEST_EQUAL(theo[1].getMZ(), base_mz1);

  // Add unassignable peaks
  Peak1D peak1(550, 0.8f);
  spec.push_back(peak1);
  Peak1D peak2(600, 0.9f);
  spec.push_back(peak2);
  spec.sortByPosition();
  theo = spec;
  Deisotoper::deisotopeWithAveragineModel(theo, 10.0, true, -1);// do not remove low intensities
  TEST_EQUAL(theo.size(), 6);                                      // two spectra, one peak before, one after one spectrum, and two unassignable peaks

  // keep only deisotoped
  theo = spec;
  Deisotoper::deisotopeWithAveragineModel(theo, 10.0, true, 5000, 1, 3, true); // keep only deisotoped
  TEST_EQUAL(theo.size(), 2);

  // test with complete theoretical spectrum

  // create a theoretical spectrum generator
  // and configure to add isotope patterns
  TheoreticalSpectrumGenerator spec_generator;
  Param param = spec_generator.getParameters();
  param.setValue("isotope_model", "coarse");
  param.setValue("max_isotope", 3);
  param.setValue("add_a_ions", "false");
  param.setValue("add_b_ions", "false");
  param.setValue("add_losses", "false");
  param.setValue("add_precursor_peaks", "false");
  spec_generator.setParameters(param);
  param.setValue("isotope_model", "coarse");
  spec_generator.setParameters(param);

  AASequence peptide1 = AASequence::fromString("PEPTIDE");

  theo.clear(true);
  spec_generator.getSpectrum(theo, peptide1, 1, 2);// charge 1..2
  Deisotoper::deisotopeWithAveragineModel(theo, 10.0, true);

  // create theoretical spectrum without isotopic peaks for comparison to the deisotoped one
  param.setValue("isotope_model", "none");// disable additional isotopes
  spec_generator.setParameters(param);
  MSSpectrum theo_noiso;
  spec_generator.getSpectrum(theo_noiso, peptide1, 1, 2);// charge 1..2
  TEST_EQUAL(theo.size(), theo_noiso.size());            // same number of peaks after deisotoping

  // simpler tests with patterns where all isotopic peaks have the same intensity
  MSSpectrum two_patterns;
  Peak1D p;
  two_patterns.clear(true);
  p.setIntensity(1.0);

  // first pattern
  p.setMZ(100.0);
  two_patterns.push_back(p);
  p.setMZ(100.0 + Constants::C13C12_MASSDIFF_U);
  two_patterns.push_back(p);
  p.setMZ(100.0 + 2.0 * Constants::C13C12_MASSDIFF_U);
  two_patterns.push_back(p);

  // second pattern
  p.setMZ(200.0);
  two_patterns.push_back(p);
  p.setMZ(200.0 + 0.5 * Constants::C13C12_MASSDIFF_U);
  two_patterns.push_back(p);
  p.setMZ(200.0 + 2.0 * 0.5 * Constants::C13C12_MASSDIFF_U);
  two_patterns.push_back(p);
  theo = two_patterns;
  Deisotoper::deisotopeWithAveragineModel(theo, 10.0, true);
  TEST_EQUAL(theo.size(), 6);// all six peaks remain, since the patterns should not be similar to averagine model

  // Test with a section of an actual spectrum
  MzMLFile file;
  PeakMap exp;
  file.load(OPENMS_GET_TEST_DATA_PATH("Deisotoper_test_in.mzML"), exp);
  theo.clear(true);
  theo = exp.getSpectrum(0);// copy for readability
  theo1.clear(true);
  theo1 = exp.getSpectrum(0);// for next test
  Size ori_size = theo.size();
  Deisotoper::deisotopeWithAveragineModel(theo, 10.0, true, 5000, 1, 3, true);// keep only deisotoped
  TEST_NOT_EQUAL(theo.size(), ori_size);
  file.load(OPENMS_GET_TEST_DATA_PATH("Deisotoper_test_out.mzML"), exp);
  TEST_EQUAL(theo, exp.getSpectrum(0));

  // Test if the algorithm also works if we do not remove the low (and zero) intensity peaks
  Deisotoper::deisotopeWithAveragineModel(theo1, 10.0, true, -1, 1, 3, true);// do not remove low intensity peaks beforehand, but keep only deisotoped
  TEST_EQUAL(theo1.size(), 104);

  // Regression test for issue #10067: a precursor with unknown charge (0) must
  // not activate the precursor-mass constraint (which would use a zero mass and
  // reject every fragment cluster, emptying the spectrum with keep_only_deisotoped).
  {
    // build a single doubly-charged isotope cluster (~m/z 500) that matches the averagine model
    CoarseIsotopePatternGenerator cluster_gen(5);
    IsotopeDistribution cluster_distr = cluster_gen.estimateFromPeptideWeight(1000);
    MSSpectrum base;
    for (auto it = cluster_distr.begin(); it != cluster_distr.end(); ++it)
    {
      if (it->getIntensity() != 0)
      {
        Peak1D pk;
        pk.setMZ((it->getMZ() + Constants::PROTON_MASS_U) / 2.0);// charge 2
        pk.setIntensity(it->getIntensity() * 10);
        base.push_back(pk);
      }
    }
    base.sortByPosition();

    // (a) no precursor: cluster is detected and collapsed to its monoisotopic peak
    MSSpectrum s = base;
    Deisotoper::deisotopeWithAveragineModel(s, 10.0, true, 5000, 1, 3, true, 2, 10, true, true);// annotate charge
    TEST_EQUAL(s.size(), 1);
    const MSSpectrum without_precursor = s;

    // (b) precursor present but charge unknown (0): must behave like (a), not empty the spectrum
    s = base;
    Precursor prec_unknown;
    prec_unknown.setMZ(500.0);
    prec_unknown.setCharge(0);
    s.setPrecursors({prec_unknown});
    Deisotoper::deisotopeWithAveragineModel(s, 10.0, true, 5000, 1, 3, true, 2, 10, true, true);
    TEST_EQUAL(s.size(), without_precursor.size());
    TEST_REAL_SIMILAR(s[0].getMZ(), without_precursor[0].getMZ());
    TEST_TRUE(s.getIntegerDataArrays() == without_precursor.getIntegerDataArrays());
    TEST_EQUAL(s.getIntegerDataArrays()[0][0], 2);

    // (c) known precursor charge large enough to keep the fragment cluster: cluster retained
    //     and annotated with the detected charge (2)
    s = base;
    Precursor prec_known;
    prec_known.setMZ(2000.0);
    prec_known.setCharge(2);
    s.setPrecursors({prec_known});
    Deisotoper::deisotopeWithAveragineModel(s, 10.0, true, 5000, 1, 3, true, 2, 10, true, true);// annotate charge
    TEST_EQUAL(s.size(), 1);
    TEST_EQUAL(s.getIntegerDataArrays().size(), 1);
    TEST_EQUAL(s.getIntegerDataArrays()[0].size(), 1);
    TEST_EQUAL(s.getIntegerDataArrays()[0][0], 2);

    // (d) known precursor charge whose neutral mass is below the fragment cluster: the
    //     constraint is still functional and rejects the cluster (empty with keep_only)
    s = base;
    Precursor prec_low;
    prec_low.setMZ(100.0);
    prec_low.setCharge(1);
    s.setPrecursors({prec_low});
    Deisotoper::deisotopeWithAveragineModel(s, 10.0, true, 5000, 1, 3, true);
    TEST_EQUAL(s.size(), 0);

    // (e) retention mode (keep_only_deisotoped=false) with an unassigned peak and unknown
    //     precursor charge: the unrelated peak is retained rather than dropped
    MSSpectrum base_plus = base;
    Peak1D lone;
    lone.setIntensity(50.0);
    lone.setMZ(800.0);
    base_plus.push_back(lone);
    base_plus.sortByPosition();
    MSSpectrum retained_without_precursor = base_plus;
    Deisotoper::deisotopeWithAveragineModel(retained_without_precursor, 10.0, true, -1, 1, 3, false, 2, 10, true, true);
    s = base_plus;
    s.setPrecursors({prec_unknown});
    Deisotoper::deisotopeWithAveragineModel(s, 10.0, true, -1, 1, 3, false, 2, 10, true, true);// keep unassigned peaks and annotate charge
    TEST_EQUAL(s.size(), 2);
    TEST_REAL_SIMILAR(s[0].getMZ(), 800.0);// the unassigned peak survived (sorts before the converted monoisotopic peak)
    TEST_EQUAL(s.size(), retained_without_precursor.size());
    TEST_REAL_SIMILAR(s[0].getMZ(), retained_without_precursor[0].getMZ());
    TEST_REAL_SIMILAR(s[1].getMZ(), retained_without_precursor[1].getMZ());
    TEST_TRUE(s.getIntegerDataArrays() == retained_without_precursor.getIntegerDataArrays());
    TEST_EQUAL(s.getIntegerDataArrays()[0][0], 0);
    TEST_EQUAL(s.getIntegerDataArrays()[0][1], 2);
  }
}
END_SECTION

START_SECTION((static bool isToleranceSupported(double fragment_tolerance, bool fragment_unit_ppm)))
{
  // Non-throwing mirror of the deisotopeAndSingleCharge() precondition (<= 100 ppm / <= 0.1 Da).
  // ppm: supported iff tolerance <= 100
  TEST_EQUAL(Deisotoper::isToleranceSupported(100.0, true), true)
  TEST_EQUAL(Deisotoper::isToleranceSupported(20.0, true), true)
  TEST_EQUAL(Deisotoper::isToleranceSupported(100.0001, true), false)
  TEST_EQUAL(Deisotoper::isToleranceSupported(150.0, true), false)
  // Da: supported iff tolerance <= 0.1
  TEST_EQUAL(Deisotoper::isToleranceSupported(0.1, false), true)
  TEST_EQUAL(Deisotoper::isToleranceSupported(0.02, false), true)
  TEST_EQUAL(Deisotoper::isToleranceSupported(0.10001, false), false)
  TEST_EQUAL(Deisotoper::isToleranceSupported(0.5, false), false)
}
END_SECTION

START_SECTION(([EXTRA] both algorithms refuse a tolerance above 100 ppm or 0.1 Da and envelopes of less than two peaks, and leave the spectrum as it is))
{
  const MSSpectrum spectrum{{200.0, 10.0f}, {200.0 + Constants::C13C12_MASSDIFF_U, 8.0f}, {300.0, 5.0f}};
  const auto refused = [&spectrum](bool averagine, double tolerance, bool ppm, unsigned int min_isopeaks, unsigned int max_isopeaks)
  {
    MSSpectrum s = spectrum;
    try
    {
      if (averagine) { Deisotoper::deisotopeWithAveragineModel(s, tolerance, ppm, 5000, 1, 3, false, min_isopeaks, max_isopeaks); }
      else { Deisotoper::deisotopeAndSingleCharge(s, tolerance, ppm, 1, 3, false, min_isopeaks, max_isopeaks); }
    }
    catch (const Exception::IllegalArgument&)
    {
      return s == spectrum;
    }
    return false;
  };
  for (const bool averagine : {false, true})
  {
    TEST_EQUAL(refused(averagine, 100.0, true, 2, 2), false) // (at the limits)
    TEST_EQUAL(refused(averagine, 0.1, false, 2, 2), false)
    TEST_EQUAL(refused(averagine, 100.1, true, 2, 10), true)
    TEST_EQUAL(refused(averagine, 0.11, false, 2, 10), true)
    TEST_EQUAL(refused(averagine, 10.0, true, 1, 10), true)
    TEST_EQUAL(refused(averagine, 10.0, true, 1, 1), true)
    TEST_EQUAL(refused(averagine, 10.0, true, 3, 2), true)
  }
}
END_SECTION

/////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////


START_SECTION((regression: precursor mass constraint uses atomic mass units for unequal charges))
{
  // A precursor at m/z 500 with charge 2 has neutral mass 997.985447 Da.
  // Singly charged fragments at m/z 998.5 and 999.5 lie below and above
  // that mass, respectively. Using the proton mass in kg accepts both.
  Precursor precursor;
  precursor.setMZ(500.0);
  precursor.setCharge(2);

  for (const double fragment_mz : {998.5, 999.5})
  {
    MSSpectrum base;
    for (Size i = 0; i < 3; ++i)
    {
      Peak1D peak;
      peak.setMZ(fragment_mz + i * Constants::C13C12_MASSDIFF_U);
      peak.setIntensity(100.0 / (i + 1));
      base.push_back(peak);
    }

    // Ensure the isotope pattern itself is detected without a precursor limit.
    MSSpectrum unconstrained = base;
    Deisotoper::deisotopeAndSingleCharge(unconstrained, 10.0, true, 1, 1, true, 3, 10, false, true);
    TEST_EQUAL(unconstrained.size(), 1);
    TEST_REAL_SIMILAR(unconstrained[0].getMZ(), fragment_mz);
    TEST_EQUAL(unconstrained.getIntegerDataArrays()[0][0], 1);

    for (const bool fragment_unit_ppm : {false, true})
    {
      for (const bool keep_only_deisotoped : {false, true})
      {
        MSSpectrum spectrum = base;
        spectrum.setPrecursors({precursor});
        Deisotoper::deisotopeAndSingleCharge(spectrum,
          fragment_unit_ppm ? 10.0 : 0.01, fragment_unit_ppm,
          1, 1, keep_only_deisotoped, 3, 10, false, true);

        const bool below_precursor_mass = fragment_mz == 998.5;
        const Size expected_size = below_precursor_mass ? 1 : (keep_only_deisotoped ? 0 : 3);
        TEST_EQUAL(spectrum.size(), expected_size);
        TEST_EQUAL(spectrum.getIntegerDataArrays().size(), 1);
        TEST_EQUAL(spectrum.getIntegerDataArrays()[0].getName(), "charge");
        TEST_EQUAL(spectrum.getIntegerDataArrays()[0].size(), expected_size);
        for (Size i = 0; i < spectrum.size(); ++i)
        {
          TEST_REAL_SIMILAR(spectrum[i].getMZ(), base[i].getMZ());
          TEST_EQUAL(spectrum.getIntegerDataArrays()[0][i], below_precursor_mass ? 1 : 0);
        }
      }
    }
  }
}
END_SECTION

START_SECTION(([EXTRA] deisotopeAndSingleCharge: the envelope starts marked in single precision give the peaks of the plain algorithm))
{
  // The deisotoper first marks, in single precision and with a margin for the rounding, the peaks that have a second
  // isotope peak at some charge, and searches only those in double precision. Whatever the marks leave out must fail
  // the first test of the plain algorithm.
  const auto both = [](const MSSpectrum& input, MSSpectrum& fast, double tolerance, bool ppm, int min_charge, int max_charge,
                       bool keep_only_deisotoped, unsigned int min_isopeaks, unsigned int max_isopeaks, bool make_single_charged,
                       bool annotate_charge, bool annotate_iso_peak_count, bool use_decreasing_model,
                       unsigned int start_intensity_check, bool add_up_intensity, bool annotate_features) {
    MSSpectrum plain = input;
    fast = input;
    Deisotoper::deisotopeAndSingleCharge(fast, tolerance, ppm, min_charge, max_charge, keep_only_deisotoped, min_isopeaks, max_isopeaks,
                                         make_single_charged, annotate_charge, annotate_iso_peak_count, use_decreasing_model,
                                         start_intensity_check, add_up_intensity, annotate_features);
    plainDeisotopeAndSingleCharge(plain, tolerance, ppm, min_charge, max_charge, keep_only_deisotoped, min_isopeaks, max_isopeaks,
                                  make_single_charged, annotate_charge, annotate_iso_peak_count, use_decreasing_model,
                                  start_intensity_check, add_up_intensity, annotate_features);
    return samePeaksAndArrays(fast, plain);
  };

  // 1. The ends of the tolerance window. A second isotope peak a millionth of the tolerance inside an end is found, one
  //    as far outside is not: also where single precision cannot tell the two apart (at m/z 60,000 its values are 0.004
  //    apart, 40 times the smallest tolerance here), and for a first peak in the last places of a block of eight. A
  //    partner that is more intense ends the envelope; one that is as intense or not a number does not.
  {
    Size wrong = 0, pairs = 0;
    for (const double mz : {0.75, 3.0, 131.07, 1023.9, 2047.99, 4096.001, 16383.7, 59999.9})
    {
      for (const bool ppm : {true, false})
      {
        for (const double tolerance : ppm ? std::vector<double>{1.0, 20.0, 100.0} : std::vector<double>{0.0001, 0.02, 0.1})
        {
          for (int q = 1; q <= 6; ++q)
          {
            const double spacing = Constants::C13C12_MASSDIFF_U / static_cast<double>(q);
            const double width = ppm ? Math::ppmToMass(tolerance, mz) : tolerance;
            if (!(width < 0.4 * spacing)) { continue; } // (the partner must be the peak nearest to the expected m/z)
            for (const double offset : {-width * (1.0 + 1e-6), -width * (1.0 - 1e-6), width * (1.0 - 1e-6), width * (1.0 + 1e-6)})
            {
              const bool inside = std::fabs(offset) < width;
              for (const float partner : {1.0f, 2.0f, 3.0f, std::numeric_limits<float>::quiet_NaN()})
              {
                for (const Size before : {0, 5, 7, 8})
                {
                  MSSpectrum input;
                  for (Size i = 0; i < before; ++i) { input.emplace_back(mz - 30.0 + 3.0 * static_cast<double>(i), 1.0f); } // (far below)
                  input.emplace_back(mz, 2.0f);
                  input.emplace_back(mz + spacing + offset, partner);
                  MSSpectrum one_charge, all_charges;
                  const bool same = both(input, one_charge, tolerance, ppm, q, q, false, 2, 10, false, true, false, true, 1, false, false)
                                    && both(input, all_charges, tolerance, ppm, 1, 6, false, 2, 10, false, true, false, true, 1, false, false);
                  const Size kept = before + (inside && !(partner > 2.0f) ? 1 : 2);
                  ++pairs;
                  if (!same || one_charge.size() != kept) { ++wrong; }
                }
              }
            }
          }
        }
      }
    }
    TEST_TRUE(pairs > 10000)
    TEST_EQUAL(wrong, 0)
  }

  // 2. Random spectra with all options: ppm and Da, charges up to 6 (and more charges than the marks have bits),
  //    with and without annotations and other data arrays, equal m/z, equal intensities and ones that are not numbers.
  {
    std::mt19937 rng(20261225);
    const auto pick = [&rng](Size n) { return std::uniform_int_distribution<Size>(0, n - 1)(rng); };
    // the usual range; a crowded one (many neighbours within an isotope spacing); high m/z (single precision is coarse
    // there, and a tolerance in ppm exceeds the isotope spacing: every peak is marked); around zero; in between
    const double ranges[5][2] = {{100.0, 2000.0}, {500.0, 510.0}, {20000.0, 60000.0}, {-2.0, 3.0}, {1500.0, 9000.0}};
    const double tolerances_ppm[6] = {1.0, 5.0, 10.0, 20.0, 50.0, 100.0};
    const double tolerances_da[6] = {0.001, 0.005, 0.01, 0.02, 0.05, 0.1};
    Size different = 0, compared = 0, deisotoped = 0;
    for (Size round = 0; round < 12000; ++round)
    {
      const bool ppm = pick(2) == 0;
      const double tolerance = ppm ? tolerances_ppm[pick(6)] : tolerances_da[pick(6)];
      const double* range = ranges[round % 5];
      // every size up to 40 (the marks are made in blocks of eight peaks), then up to 400
      const Size peaks = round % 3 == 0 ? 1 + (round / 3) % 40 : 40 + pick(360);
      MSSpectrum input = randomIsotopeSpectrum(rng, peaks, range[0], range[1], tolerance, ppm, round % 4 == 0);
      if (round % 97 == 0) { input.emplace_back(std::numeric_limits<double>::infinity(), 1.0f); } // sorted, but not finite: no marks
      if (round % 6 == 0) // with a precursor: fragments above its mass form no envelope
      {
        Precursor precursor;
        precursor.setMZ(0.5 * (range[0] + range[1]));
        precursor.setCharge(static_cast<Int>(pick(4))); // (0: unknown, no limit)
        input.setPrecursors({precursor});
      }
      if (round % 5 == 0) // with data arrays, which follow the peaks
      {
        input.getFloatDataArrays().resize(1);
        input.getStringDataArrays().resize(1);
        input.getIntegerDataArrays().resize(1);
        for (Size i = 0; i < input.size(); ++i)
        {
          input.getFloatDataArrays()[0].push_back(static_cast<float>(i));
          input.getStringDataArrays()[0].push_back(std::to_string(i));
          input.getIntegerDataArrays()[0].push_back(static_cast<Int>(i));
        }
      }
      const int min_charge = static_cast<int>(1 + pick(3));
      int max_charge = min_charge + static_cast<int>(pick(7 - min_charge)); // up to 6
      if (round % 11 == 0) { max_charge = min_charge + 9; }                // ten charges: the last three share a bit of the marks
      if (round % 101 == 0) { max_charge = min_charge - 1; }               // no charge at all
      const unsigned int min_isopeaks = static_cast<unsigned int>(2 + pick(3));
      const unsigned int max_isopeaks = static_cast<unsigned int>(min_isopeaks + pick(11 - min_isopeaks));
      const bool keep_only_deisotoped = pick(2) == 0, make_single_charged = pick(2) == 0, annotate_charge = pick(2) == 0;
      const bool annotate_iso_peak_count = pick(2) == 0, use_decreasing_model = pick(4) != 0, add_up_intensity = pick(2) == 0;
      const bool annotate_features = pick(2) == 0;
      const unsigned int start_intensity_check = static_cast<unsigned int>(pick(4));
      MSSpectrum fast;
      const bool same = both(input, fast, tolerance, ppm, min_charge, max_charge, keep_only_deisotoped, min_isopeaks, max_isopeaks,
                             make_single_charged, annotate_charge, annotate_iso_peak_count, use_decreasing_model, start_intensity_check,
                             add_up_intensity, annotate_features);
      ++compared;
      if (!same) { ++different; }
      if (!keep_only_deisotoped && fast.size() < input.size()) { ++deisotoped; } // isotope peaks were removed
    }
    TEST_EQUAL(compared, 12000)
    TEST_TRUE(deisotoped > 1500) // (the comparison is not one of unchanged spectra)
    TEST_EQUAL(different, 0)

    // the search as VerSE runs it (charges 1 to 3, two peaks, summed intensities, check from the first peak on)
    different = 0;
    for (Size round = 0; round < 3000; ++round)
    {
      const bool ppm = round % 2 == 0;
      const double tolerance = ppm ? 20.0 : 0.02;
      const MSSpectrum input = randomIsotopeSpectrum(rng, 100 + pick(500), 100.0, 2000.0, tolerance, ppm, false);
      MSSpectrum fast;
      if (!both(input, fast, tolerance, ppm, 1, 3, false, 2, 10, true, round % 4 == 0, false, true, 1, true, false)) { ++different; }
    }
    TEST_EQUAL(different, 0)

    // more than 65,536 peaks: the working memory is not kept
    const MSSpectrum large = randomIsotopeSpectrum(rng, 70000, 100.0, 2000.0, 10.0, true, true);
    MSSpectrum fast;
    TEST_TRUE(both(large, fast, 10.0, true, 1, 6, false, 2, 10, true, true, true, true, 1, true, true))
    TEST_TRUE(fast.size() < large.size())
  }

  // 3. A peak converted to charge one that lands exactly on the m/z of another peak: the one that came first in the
  //    spectrum stays first, as in a stable sort (the converted peaks are merged into the others).
  {
    // m/z 500 at charge 2 becomes 1000 - proton (both products are exact); the other peak comes later in the spectrum
    const double up = 500.0 * 2.0 - Constants::PROTON_MASS_U;
    const MSSpectrum later{{500.0, 10.0f}, {500.0 + Constants::C13C12_MASSDIFF_U / 2.0, 5.0f}, {up, 7.0f}};
    MSSpectrum fast;
    TEST_TRUE(both(later, fast, 0.01, false, 1, 2, false, 2, 10, true, true, false, true, 1, false, false))
    ABORT_IF(fast.size() != 2 || fast.getIntegerDataArrays().size() != 1)
    TEST_EQUAL(fast[0].getMZ() == up && fast[1].getMZ() == up, true)
    TEST_EQUAL(fast[0].getIntensity(), 10.0f)
    TEST_EQUAL(fast[1].getIntensity(), 7.0f)
    TEST_EQUAL(fast.getIntegerDataArrays()[0][0], 2)
    TEST_EQUAL(fast.getIntegerDataArrays()[0][1], 0)

    // below the mass of a proton the conversion lowers the m/z: m/z 0.75 at charge 2 becomes 1.5 - proton, where a
    // peak earlier in the spectrum lies
    const double down = 0.75 * 2.0 - Constants::PROTON_MASS_U;
    const MSSpectrum earlier{{down, 7.0f}, {0.75, 10.0f}, {0.75 + Constants::C13C12_MASSDIFF_U / 2.0, 5.0f}};
    TEST_TRUE(both(earlier, fast, 0.01, false, 1, 2, false, 2, 10, true, true, false, true, 1, false, false))
    ABORT_IF(fast.size() != 2 || fast.getIntegerDataArrays().size() != 1)
    TEST_EQUAL(fast[0].getMZ() == down && fast[1].getMZ() == down, true)
    TEST_EQUAL(fast[0].getIntensity(), 7.0f)
    TEST_EQUAL(fast[1].getIntensity(), 10.0f)
    TEST_EQUAL(fast.getIntegerDataArrays()[0][0], 0)
    TEST_EQUAL(fast.getIntegerDataArrays()[0][1], 2)
  }

  // 4. A negative tolerance in ppm at a negative m/z is a positive width in the search (Math::ppmToMass() multiplies the
  //    two): no peak may be left out by the marks, which are made for a tolerance and m/z that are not negative.
  {
    const MSSpectrum envelope{{-492.86654242200512, 100.0f}, {-491.86318758420515, 50.0f}, {-490.85983274640512, 20.0f}};
    MSSpectrum fast;
    TEST_TRUE(both(envelope, fast, -20.0, true, 1, 2, false, 2, 10, false, false, false, true, 1, true, false))
    ABORT_IF(fast.size() != 1)
    TEST_EQUAL(fast[0].getIntensity(), 170.0f)
    std::mt19937 rng(20261226);
    Size different = 0, deisotoped = 0;
    for (Size round = 0; round < 300; ++round)
    {
      const MSSpectrum input = randomIsotopeSpectrum(rng, 20 + round, -2000.0, -100.0, -20.0, true, false);
      if (!both(input, fast, -20.0, true, 1, 3, false, 2, 10, round % 2 == 0, true, false, true, 1, true, false)) { ++different; }
      if (fast.size() < input.size()) { ++deisotoped; }
    }
    TEST_EQUAL(different, 0)
    TEST_TRUE(deisotoped > 250)
    // one of the two negative: no width, and no envelope
    const MSSpectrum positive{{490.85983274640512, 100.0f}, {491.86318758420515, 50.0f}, {492.86654242200512, 20.0f}};
    TEST_TRUE(both(positive, fast, -20.0, true, 1, 2, false, 2, 10, false, false, false, true, 1, true, false))
    TEST_EQUAL(fast.size(), 3)
    TEST_TRUE(both(envelope, fast, 20.0, true, 1, 2, false, 2, 10, false, false, false, true, 1, true, false))
    TEST_EQUAL(fast.size(), 3)
  }

  // 5. The peaks that are left take storage of their number. Written into the storage of the spectrum, they kept that of
  //    all its peaks for as long as the caller keeps the spectrum (VerSE: the fragment evidence of a whole run).
  {
    std::mt19937 rng(5);
    MSSpectrum spectrum = randomIsotopeSpectrum(rng, 3000, 100.0, 2000.0, 10.0, true, false);
    const Size peaks = spectrum.size();
    Deisotoper::deisotopeAndSingleCharge(spectrum, 10.0, true, 1, 3, false, 2, 10, true, false, false, true, 1, true, false);
    TEST_TRUE(spectrum.size() < peaks)
    std::vector<Peak1D> storage;
    spectrum.swap(storage); // (MSSpectrum does not export capacity())
    TEST_EQUAL(storage.capacity(), storage.size())
  }
}
END_SECTION

END_TEST
