// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
// 
// --------------------------------------------------------------------------
// $Maintainer: Timo Sachsenberg $
// $Authors: Timo Sachsenberg, Chris Bielow $
// --------------------------------------------------------------------------

#include <OpenMS/CONCEPT/ClassTest.h>

///////////////////////////
#include <OpenMS/ANALYSIS/ID/HyperScore.h>
///////////////////////////

#include <OpenMS/CHEMISTRY/AASequence.h>

#include <OpenMS/KERNEL/MSSpectrum.h>
#include <OpenMS/KERNEL/MSExperiment.h>
#include <OpenMS/CHEMISTRY/TheoreticalSpectrumGenerator.h>

#include "../../../../openms/source/ANALYSIS/ID/GPU/CandidateScorer.h"

#include <cmath>
#include <limits>
#include <random>

using namespace OpenMS;
using namespace std;

namespace
{
  using namespace OpenMS::Internal::GPU;

  /// What is wrong in the pool of candidates whose scores are @p exact, while the device has them with errors: a mark for each candidate
  /// that the CPU may report, and the same z-scores if the pool is certain
  Size wrongInPool(const ScoreModel& model, const SpectrumScores& pool, const vector<double>& exact, const vector<uint32_t>& ions)
  {
    vector<double> reportable;
    double sum = 0.0, sumsq = 0.0;
    for (Size k = 0; k < exact.size(); ++k)
    {
      sum += exact[k];
      sumsq += exact[k] * exact[k];
      if (ions[k] >= model.min_matched_ions) reportable.push_back(exact[k]);
    }
    sort(reportable.rbegin(), reportable.rend());
    const double kept = reportable.empty() ? 0.0 : reportable[min<Size>(reportable.size(), model.keep) - 1];
    const auto other = find_if(reportable.begin(), reportable.end(), [&](const double score) { return score < reportable[0]; }); // (for the delta score)
    const double last = min(kept, other == reportable.end() ? kept : *other);
    const auto z = [&](double score, double sum, double sumsq) // CandidatePoolStats_::zScore()
    {
      const double n = double(exact.size()), mean = sum / n, var = max(0.0, sumsq / n - mean * mean);
      return exact.size() < 2 || var <= 0.0 ? 0.0f : float((score - mean) / sqrt(var));
    };
    Size wrong = pool.count != exact.size();
    for (Size k = 0; k < exact.size(); ++k)
    {
      const bool best = (pool.best >> k & 1) != 0;
      wrong += ions[k] >= model.min_matched_ions && exact[k] >= last && !best;
      wrong += best && ions[k] < model.min_matched_ions;
      wrong += best && pool.certain != 0 && z(exact[k], sum, sumsq) != z(exact[k], pool.sum, pool.sumsq);
    }
    return wrong;
  }

  /// A spectrum of @p mz with the names @p names and the intensities @p intensities (1 without)
  PeakSpectrum spectrumOf(const vector<double>& mz, const vector<string>& names, const vector<float>& intensities = {})
  {
    PeakSpectrum spectrum;
    spectrum.getStringDataArrays().emplace_back();
    for (Size i = 0; i < mz.size(); ++i)
    {
      spectrum.emplace_back(mz[i], intensities.empty() ? 1.0f : intensities[i]);
      spectrum.getStringDataArrays()[0].push_back(names.empty() ? "" : names[i]);
    }
    return spectrum;
  }
}

START_TEST(HyperScore, "$Id$")

/////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////

HyperScore* ptr = nullptr;
HyperScore* null_ptr = nullptr;

TheoreticalSpectrumGenerator tsg;
Param param = tsg.getParameters();
param.setValue("add_metainfo", "true");
tsg.setParameters(param);

START_SECTION(HyperScore())
{
  ptr = new HyperScore();
  TEST_NOT_EQUAL(ptr, null_ptr)
}
END_SECTION

START_SECTION(~HyperScore())
{
  delete ptr;
}
END_SECTION

START_SECTION((static double computeMassAccuracy(double fragment_mass_tolerance, bool fragment_mass_tolerance_unit_ppm, const PeakSpectrum &exp_spectrum, const PeakSpectrum &theo_spectrum, double mass_error_sd_ppm, PSMDetail &detail)))
{
  // Exact matches score as HyperScore; a uniform error of one kernel SD weights every match by exp(-0.5).
  MSSpectrum theory;
  theory.getStringDataArrays().emplace_back();
  for (Size i = 0; i < 4; ++i)
  {
    theory.emplace_back(500.0 + i * 100.0, 1.0);
    theory.getStringDataArrays()[0].push_back(i < 2 ? "b2+" : "y2+");
  }
  HyperScore::PSMDetail detail, original;
  const double baseline = HyperScore::computeWithDetail(20.0, true, theory, theory, original);
  TEST_REAL_SIMILAR(HyperScore::computeMassAccuracy(20.0, true, theory, theory, 7.0, detail), baseline)
  TEST_EQUAL(detail.matched_prefix_ions, 2)
  TEST_EQUAL(detail.matched_suffix_ions, 2)
  TEST_REAL_SIMILAR(detail.mean_error, 0.0)
  for (double sign : {-1.0, 1.0})
  {
    MSSpectrum shifted = theory;
    for (auto& peak : shifted)
    {
      peak.setMZ(peak.getMZ() * (1.0 + sign * 7e-6));
    }
    const double weight = std::exp(-0.5);
    const double expected = std::log1p(4.0 * weight) + 2.0 * std::lgamma(2.0 * weight + 1.0);
    const double score = HyperScore::computeMassAccuracy(20.0, true, shifted, theory, 7.0, detail);
    TEST_REAL_SIMILAR(score, expected)
    TEST_TRUE(score < baseline)
    // the match counts and the error stay unweighted
    TEST_EQUAL(detail.matched_prefix_ions, 2)
    TEST_EQUAL(detail.matched_suffix_ions, 2)
    TEST_REAL_SIMILAR(detail.mean_error, 7.0)
    // a Da tolerance matches the same peaks; the kernel stays in ppm
    TEST_REAL_SIMILAR(HyperScore::computeMassAccuracy(0.02, false, shifted, theory, 7.0, detail), expected)
    TEST_REAL_SIMILAR(detail.mean_error, 0.00455)
  }
  // partial evidence (weight < 1) is no penalty: lgamma(1 + w) < 0 is clamped to 0
  MSSpectrum singleton;
  singleton.emplace_back(500.0035, 1.0);
  const double single = HyperScore::computeMassAccuracy(20.0, true, singleton, theory, 7.0, detail);
  TEST_REAL_SIMILAR(single, std::log1p(std::exp(-0.5)))
  TEST_TRUE(single > 0.0)
  TEST_REAL_SIMILAR(HyperScore::computeMassAccuracy(20.0, true, MSSpectrum {}, theory, 7.0, detail), 0.0)
  TEST_EQUAL(detail.matched_prefix_ions, 0)
  TEST_REAL_SIMILAR(detail.mean_error, 0.0)
  MSSpectrum outside;
  outside.emplace_back(100.0, 1.0);
  TEST_REAL_SIMILAR(HyperScore::computeMassAccuracy(20.0, true, outside, theory, 7.0, detail), 0.0)
  for (double invalid : {0.0, -1.0, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
  {
    TEST_EXCEPTION(Exception::InvalidParameter, HyperScore::computeMassAccuracy(20.0, true, theory, theory, invalid, detail))
    TEST_EXCEPTION(Exception::InvalidParameter, HyperScore::computeMassAccuracy(invalid, true, theory, theory, 7.0, detail))
  }
  theory.getStringDataArrays().clear();
  TEST_EXCEPTION(Exception::InvalidValue, HyperScore::computeMassAccuracy(20.0, true, theory, theory, 7.0, detail))

  // a TheoreticalSpectrumGenerator spectrum with multiply charged ions (ion names "b3++") is scored as HyperScore
  PeakSpectrum theo;
  tsg.getSpectrum(theo, AASequence::fromString("PEPTIDEK"), 1, 2);
  HyperScore::PSMDetail plain;
  TEST_REAL_SIMILAR(HyperScore::computeMassAccuracy(20.0, true, theo, theo, 7.0, detail), HyperScore::computeWithDetail(20.0, true, theo, theo, plain))
  TEST_EQUAL(detail.matched_prefix_ions, plain.matched_prefix_ions)
  TEST_EQUAL(detail.matched_suffix_ions, plain.matched_suffix_ions)
}
END_SECTION

START_SECTION((static double compute(double fragment_mass_tolerance, bool fragment_mass_tolerance_unit_ppm, const PeakSpectrum &exp_spectrum, const RichPeakSpectrum &theo_spectrum)))
{
  PeakSpectrum exp_spectrum;
  PeakSpectrum theo_spectrum;

  AASequence peptide = AASequence::fromString("PEPTIDE");
  
  // empty spectrum
  tsg.getSpectrum(theo_spectrum, peptide, 1, 1);
  TEST_REAL_SIMILAR(HyperScore::compute(0.1, false, exp_spectrum, theo_spectrum), 0.0);

  // full match, 11 identical masses, identical intensities (=1)
  tsg.getSpectrum(exp_spectrum, peptide, 1, 1);
  TEST_REAL_SIMILAR(HyperScore::compute(0.1, false, exp_spectrum, theo_spectrum), 13.8516496);
  TEST_REAL_SIMILAR(HyperScore::compute(10, true, exp_spectrum, theo_spectrum), 13.8516496);

  exp_spectrum.clear(true);
  theo_spectrum.clear(true);

  // no match
  tsg.getSpectrum(exp_spectrum, peptide, 1, 3);
  tsg.getSpectrum(theo_spectrum, AASequence::fromString("YYYYYY"), 1, 3);
  TEST_REAL_SIMILAR(HyperScore::compute(1e-5, false, exp_spectrum, theo_spectrum), 0.0);
  
  exp_spectrum.clear(true);
  theo_spectrum.clear(true);

  // full match, 33 identical masses, identical intensities (=1)
  tsg.getSpectrum(exp_spectrum, peptide, 1, 3);
  tsg.getSpectrum(theo_spectrum, peptide, 1, 3);
  TEST_REAL_SIMILAR(HyperScore::compute(0.1, false, exp_spectrum, theo_spectrum), 67.8210771);
  TEST_REAL_SIMILAR(HyperScore::compute(10, true, exp_spectrum, theo_spectrum), 67.8210771);

  // full match if ppm tolerance and partial match for Da tolerance
  for (Size i = 0; i < theo_spectrum.size(); ++i)
  {
    double mz = pow( theo_spectrum[i].getMZ(), 2);
    exp_spectrum[i].setMZ(mz);
    theo_spectrum[i].setMZ(mz + 9 * 1e-6 * mz); // +9 ppm error
  }

  TEST_REAL_SIMILAR(HyperScore::compute(0.1, false, exp_spectrum, theo_spectrum), 3.401197);
  TEST_REAL_SIMILAR(HyperScore::compute(10, true, exp_spectrum, theo_spectrum), 67.8210771);
}
END_SECTION

START_SECTION([EXTRA] experimental peak listed twice)
{
  // A second peak with the same m/z (as in merged or pseudo-MS/MS spectra) must not hide the peaks
  // above it: the score and the ion counts equal those of the spectrum without the copy.
  PeakSpectrum theo_spectrum, exp_spectrum;
  tsg.getSpectrum(theo_spectrum, AASequence::fromString("LISWYDNEFGYSNR"), 1, 1); // b2-b13, y1-y13
  for (const Peak1D& p : theo_spectrum)
  {
    exp_spectrum.push_back(p);
  }
  PeakSpectrum exp_dup = exp_spectrum;
  exp_dup.push_back(exp_spectrum[0]); // y1 twice, below all other ions
  exp_dup.sortByPosition();

  for (bool ppm : {true, false})
  {
    const double tol = ppm ? 10.0 : 0.01;
    HyperScore::PSMDetail d, d_dup;
    TEST_REAL_SIMILAR(HyperScore::computeWithDetail(tol, ppm, exp_spectrum, theo_spectrum, d), 45.7974749)
    TEST_REAL_SIMILAR(HyperScore::computeWithDetail(tol, ppm, exp_dup, theo_spectrum, d_dup), 45.7974749)
    TEST_EQUAL(d_dup.matched_prefix_ions, 12)
    TEST_EQUAL(d_dup.matched_suffix_ions, 13)
    TEST_REAL_SIMILAR(HyperScore::compute(tol, ppm, exp_dup, theo_spectrum), 45.7974749)
  }
}
END_SECTION

START_SECTION([EXTRA] computeWithDetail: mean fragment error in Da)
{
  // Every matched ion is 0.004 Da off. The mean error must be 0.004, not 0: an unqualified abs()
  // resolved to the integer overload where no header exported the double one (aarch64), which
  // truncated each error and made VerSE's fragment calibration keep the configured tolerance.
  PeakSpectrum theo_spectrum, exp_spectrum;
  tsg.getSpectrum(theo_spectrum, AASequence::fromString("PEPTIDER"), 1, 1);
  for (const Peak1D& p : theo_spectrum)
  {
    exp_spectrum.emplace_back(p.getMZ() + 0.004, p.getIntensity());
  }
  HyperScore::PSMDetail d;
  HyperScore::computeWithDetail(0.01, false, exp_spectrum, theo_spectrum, d);
  TEST_EQUAL(d.matched_prefix_ions + d.matched_suffix_ions, theo_spectrum.size())
  TEST_REAL_SIMILAR(d.mean_error, 0.004)
}
END_SECTION

START_SECTION((static double computeWithDetail(double fragment_mass_tolerance, bool fragment_mass_tolerance_unit_ppm, const PeakSpectrum &exp_spectrum, const PeakSpectrum &theo_spectrum, const std::vector<uint8_t> &theo_ion_series, PSMDetail &d)))
{
  // the ion series of TheoreticalSpectrumGenerator::getIonSeriesSpectrum() give the scores of the ion names, bit for bit
  PeakSpectrum named;
  tsg.getSpectrum(named, AASequence::fromString("PEPTM(Oxidation)IDEKR"), 1, 2);
  PeakSpectrum plain;
  std::vector<uint8_t> series;
  TEST_EQUAL(tsg.getIonSeriesSpectrum(plain, series, AASequence::fromString("PEPTM(Oxidation)IDEKR"), 1, 2), true)
  PeakSpectrum exp_spectrum;
  for (Size i = 0; i < named.size(); i += 2)
  {
    exp_spectrum.emplace_back(named[i].getMZ() * (1.0 + 3e-6 * (i % 5)) - 0.001 * (i % 3), 10.0f + i);
  }
  exp_spectrum.emplace_back(2000.0, 5.0f);
  for (const bool ppm : {true, false})
  {
    const double tol = ppm ? 10.0 : 0.02;
    HyperScore::PSMDetail d_named, d_plain;
    const double s_named = HyperScore::computeWithDetail(tol, ppm, exp_spectrum, named, d_named);
    const double s_plain = HyperScore::computeWithDetail(tol, ppm, exp_spectrum, plain, series, d_plain);
    TEST_EQUAL(s_named == s_plain && s_named > 0.0, true)
    TEST_EQUAL(d_named.matched_prefix_ions, d_plain.matched_prefix_ions)
    TEST_EQUAL(d_named.matched_suffix_ions, d_plain.matched_suffix_ions)
    TEST_EQUAL(d_named.mean_error == d_plain.mean_error, true)
    const double m_named = HyperScore::computeMassAccuracy(tol, ppm, exp_spectrum, named, 5.0, d_named);
    const double m_plain = HyperScore::computeMassAccuracy(tol, ppm, exp_spectrum, plain, series, 5.0, d_plain);
    TEST_EQUAL(m_named == m_plain && m_named > 0.0, true)
    TEST_EQUAL(d_named.matched_prefix_ions, d_plain.matched_prefix_ions)
    TEST_EQUAL(d_named.matched_suffix_ions, d_plain.matched_suffix_ions)
    TEST_EQUAL(d_named.mean_error == d_plain.mean_error, true)
  }
  HyperScore::PSMDetail d;
  TEST_REAL_SIMILAR(HyperScore::computeWithDetail(10.0, true, PeakSpectrum(), plain, series, d), 0.0)
  series.pop_back();
  TEST_EXCEPTION(Exception::InvalidSize, HyperScore::computeWithDetail(10.0, true, exp_spectrum, plain, series, d))
  TEST_EXCEPTION(Exception::InvalidSize, HyperScore::computeMassAccuracy(10.0, true, exp_spectrum, plain, series, 5.0, d))
}
END_SECTION

START_SECTION(([EXTRA] GPU/CandidateScorer.h: the matches of computeMassAccuracy(), scores within the bound, and pools that are certain only if their z-scores are))
{
  // The code of the device, here on the host
  using namespace OpenMS::Internal::GPU;
  std::mt19937 rng(7);
  const auto random = [&rng](double lo, double hi) { return std::uniform_real_distribution<double>(lo, hi)(rng); };
  const std::string letters = "ACDEFGHIKLMNPQRSTVWY";
  TheoreticalSpectrumGenerator generator;
  Param p = generator.getParameters();
  p.setValue("y_intensity", 0.7);
  generator.setParameters(p);
  ScoreModel model {};
  model.mass_error_sd = 7.0;
  model.min_matched_ions = 4;
  model.keep = 2;
  Size compared = 0, matched = 0, wrong = 0, uncertain = 0, by_chance = 0, pools = 0, uncertain_pools = 0, wrong_pools = 0;
  std::vector<double> exact, scores;
  std::vector<uint32_t> ions;
  for (int round = 0; round < 20000; ++round)
  {
    std::string text;
    const Size length = 2 + rng() % 29;
    for (Size i = 0; i < length; ++i) text += letters[rng() % (round % 7 == 0 ? 2 : letters.size())];
    PeakSpectrum theory;
    std::vector<uint8_t> series;
    generator.getIonSeriesSpectrum(theory, series, AASequence::fromString(text), 1, 1 + rng() % 3);
    const bool ppm = round % 2 == 0;
    const double tolerance = ppm ? 20.0 : 0.02;
    PeakSpectrum observed;
    for (const Peak1D& ion : theory)
    {
      const double delta = ppm ? ion.getMZ() * tolerance * 1e-6 : tolerance;
      const int kind = rng() % (round % 5 == 0 ? 7 : 6);
      if (kind == 1) observed.emplace_back(ion.getMZ(), random(1, 1000));
      if (kind == 2) observed.emplace_back(ion.getMZ() + random(-1.2, 1.2) * delta, random(1, 1000));
      if (kind == 3) for (int k = 0; k < 3; ++k) observed.emplace_back(ion.getMZ() + delta / 3, random(1, 1000));        // equal
      if (kind == 4) observed.emplace_back(ion.getMZ() + (rng() % 2 ? delta : -delta), random(1, 1000));                 // at the edge
      if (kind == 6) for (int k = -1; k <= 1; k += 2) observed.emplace_back(ion.getMZ() + k * delta / 2, random(1, 1000)); // equally near
    }
    for (int k = 0; k < 40; ++k) observed.emplace_back(random(100, 2000), random(1, 1000));
    observed.sortByPosition();
    std::vector<double> mz;
    std::vector<float> intensity;
    for (const Peak1D& peak : observed)
    {
      mz.push_back(peak.getMZ());
      intensity.push_back(peak.getIntensity());
    }
    model.ppm = ppm;
    model.tolerance = ppm ? float(tolerance) / 1e6f : float(tolerance);
    IonScorer scorer(model, mz.data(), intensity.data(), uint32_t(mz.size()));
    for (Size i = 0; i < theory.size(); ++i) scorer.add(theory[i].getMZ(), {0.0, theory[i].getIntensity(), series[i] == 0});
    if (!scorer.certain)
    {
      ++(round % 5 == 0 ? uncertain : by_chance);
      continue;
    }
    HyperScore::PSMDetail detail;
    const double expected = HyperScore::computeMassAccuracy(tolerance, ppm, observed, theory, series, 7.0, detail);
    ++compared;
    matched += scorer.matched;
    const double error = IonScorer::error(expected, scorer.matched);
    wrong += scorer.matched != Size(detail.matched_prefix_ions + detail.matched_suffix_ions) || std::fabs(scorer.score() - expected) > error;

    // Pools of up to 50 candidates, whose scores the device has with errors of up to the bound: what a pool says holds for the exact ones
    exact.push_back(expected);
    scores.push_back(scorer.matched == 0 ? expected : expected + random(-1, 1) * error);
    ions.push_back(scorer.matched);
    if (exact.size() < 1 + Size(round / 50 % 50)) continue;
    const SpectrumScores pool = summarizeScores(model, scores.data(), ions.data(), uint32_t(scores.size()), true);
    ++pools;
    if (pool.certain == 0) ++uncertain_pools;
    wrong_pools += wrongInPool(model, pool, exact, ions);
    exact.clear();
    scores.clear();
    ions.clear();
  }
  TEST_EQUAL(wrong, 0)
  TEST_EQUAL(wrong_pools, 0)
  TEST_EQUAL(compared > 15000, true)
  TEST_EQUAL(uncertain > 1000, true)
  TEST_EQUAL(by_chance < 100, true)
  TEST_EQUAL(matched > 100000, true)
  TEST_EQUAL(pools > 500, true)
  TEST_EQUAL(uncertain_pools < pools / 20, true)
  // equal scores: the z-score hangs on the last digits
  const double equal[] = {3.1, 3.1, 3.1};
  const uint32_t four[] = {4, 4, 4}, three[] = {3, 3, 3};
  TEST_EQUAL(summarizeScores(model, equal, four, 3, true).certain, 0)
  TEST_EQUAL(summarizeScores(model, equal, four, 3, true).best, 7)
  TEST_EQUAL(summarizeScores(model, equal, three, 3, true).certain, 1) // (nothing is reported)
  TEST_EQUAL(summarizeScores(model, equal, three, 3, true).best, 0)
  // The best ones have one score, as a peptide and its twins with I instead of L: the best one of the others is for the CPU, too (delta score)
  const double twins[] = {5.0, 9.0, 7.0, 9.0, 9.0, 7.0}, others[] = {5.0, 9.0, 7.0, 8.0, 6.0, 7.0};
  const uint32_t six[] = {6, 6, 6, 6, 6, 6};
  TEST_EQUAL(summarizeScores(model, twins, six, 6, true).best, 0b111110)
  TEST_EQUAL(summarizeScores(model, twins, six, 6, true).certain, 1)
  TEST_EQUAL(summarizeScores(model, others, six, 6, true).best, 0b001010)
  // Many matched ions: the errors exceed the least margin of the mask. The second and the third candidate of the CPU swap their places on the
  // device, with errors within the bound: both are for the CPU.
  const double error = IonScorer::error(5000.0, 1000);
  const double cpu[] = {5000.0, 4999.0 + 0.5 * error, 4999.0, 0.0, 0.0, 0.0};
  const double on_device[] = {cpu[0], cpu[1] - error, cpu[2] + error, 0.0, 0.0, 0.0};
  const uint32_t many[] = {1000, 1000, 1000, 4, 4, 4};
  TEST_EQUAL(on_device[2] - on_device[1] > 1e-9, true)
  TEST_EQUAL(summarizeScores(model, on_device, many, 6, true).best, 7)
  // not a number (a peak of infinite intensity, normalised): left to the CPU
  const double undefined[] = {3.0, std::numeric_limits<double>::quiet_NaN(), 2.0};
  TEST_EQUAL(summarizeScores(model, undefined, four, 3, true).certain, 0)
}
END_SECTION

START_SECTION(([EXTRA] scores without a match, with ions of one side only, and with more ions than the table of factorials has))
{
  string failed;
  for (const auto& [prefix, suffix] : vector<pair<Size, Size>>{{0, 0}, {1, 0}, {0, 1}, {3, 0}, {0, 3}, {2, 1}, {200, 200}, {400, 0}, {1022, 0}, {1023, 1}, {3, 1024}})
  {
    vector<double> mz, others;
    vector<string> names;
    vector<uint8_t> series;
    double expected = log1p(double(prefix + suffix)); // (all intensities are 1)
    for (Size i = 0; i < prefix + suffix; ++i)
    {
      mz.push_back(200.0 + i);
      names.push_back((i < prefix ? "b" : "y") + to_string(1 + (i < prefix ? i : i - prefix)) + "+");
      series.push_back(i < prefix ? 0 : 1);
      expected += log(double(1 + (i < prefix ? i : i - prefix))); // (of the factorials)
    }
    if (mz.empty()) { mz = {200.0}; names = {"b1+"}; series = {0}; others = {300.0}; }
    const PeakSpectrum theory = spectrumOf(mz, names), observed = spectrumOf(others.empty() ? mz : others, {});
    for (const bool ppm : {true, false})
    {
      const double tolerance = ppm ? 10.0 : 0.01;
      HyperScore::PSMDetail detail[4];
      const double scores[] = {HyperScore::compute(tolerance, ppm, observed, theory),
                               HyperScore::computeWithDetail(tolerance, ppm, observed, theory, detail[0]),
                               HyperScore::computeWithDetail(tolerance, ppm, observed, theory, series, detail[1]),
                               HyperScore::computeMassAccuracy(tolerance, ppm, observed, theory, 7.0, detail[2]),
                               HyperScore::computeMassAccuracy(tolerance, ppm, observed, theory, series, 7.0, detail[3])};
      bool right = true;
      for (const double score : scores) right = right && fabs(score - expected) <= 1e-12 * expected;
      for (const auto& d : detail) right = right && d.matched_prefix_ions == prefix && d.matched_suffix_ions == suffix && d.mean_error == 0.0;
      if (!right) failed += to_string(prefix) + " and " + to_string(suffix) + (ppm ? " ions, ppm; " : " ions, Da; ");
    }
  }
  TEST_STRING_EQUAL(failed, "")
}
END_SECTION

START_SECTION((static double compute(double fragment_mass_tolerance, bool fragment_mass_tolerance_unit_ppm, const PeakSpectrum& exp_spectrum, const DataArrays::IntegerDataArray& exp_charges, const PeakSpectrum& theo_spectrum, const DataArrays::IntegerDataArray& theo_charges, std::vector<double>& intensity_sum)))
{
  using Charges = DataArrays::IntegerDataArray;
  const auto charges = [](const vector<int>& values)
  {
    Charges array;
    array.assign(values.begin(), values.end());
    return array;
  };
  // by hand: the ions b2, b3, y1 and y2 of a peptide of 4 residues, b2 also at charge 2
  const PeakSpectrum theory = spectrumOf({100.0, 200.0, 300.0, 400.0, 500.0}, {"b2++", "b2+", "y1+", "b3+", "y2+"});
  const PeakSpectrum observed = spectrumOf({100.0, 200.0, 300.0, 400.0, 500.02}, {}, {5.0f, 10.0f, 30.0f, 20.0f, 40.0f});
  const Charges of_theory = charges({2, 1, 1, 1, 1});
  struct { vector<int> charges; double tolerance, score, score_of_bonds; vector<double> sums; } cases[] =
  {
    {{2, 1, 1, 1, 1}, 0.05, log1p(105.0) + log(6.0) + log(2.0), log1p(105.0) + log(2.0) + log(2.0), {0.0, 15.0, 60.0, 30.0}}, // (b2 is one bond)
    {{1, 1, 1, 1, 1}, 0.05, log1p(100.0) + log(2.0) + log(2.0), log1p(100.0) + log(2.0) + log(2.0), {0.0, 10.0, 60.0, 30.0}}, // no b2++
    {{2, 1, 2, 1, 1}, 0.01, log1p(35.0) + log(6.0), log1p(35.0) + log(2.0), {0.0, 15.0, 20.0, 0.0}},                         // no y ion
    {{3, 2, 3, 2, 2}, 0.05, 0.0, 0.0, {0.0, 0.0, 0.0, 0.0}},
  };
  for (const auto& c : cases)
  {
    TEST_REAL_SIMILAR(HyperScore::compute(c.tolerance, false, observed, charges(c.charges), theory, of_theory), c.score)
    vector<double> sums(4, 0.0);
    const double score = HyperScore::compute(c.tolerance, false, observed, charges(c.charges), theory, of_theory, sums);
    TEST_REAL_SIMILAR(score, c.score_of_bonds)
    TEST_TRUE(sums == c.sums)
  }
  // arrays that do not belong to the spectra
  vector<double> sums(4, 0.0), none;
  TEST_EQUAL(HyperScore::compute(0.05, false, observed, charges({1}), theory, of_theory), 0.0)
  TEST_EQUAL(HyperScore::compute(0.05, false, observed, of_theory, theory, charges({1})), 0.0)
  TEST_EQUAL(HyperScore::compute(0.05, false, observed, charges({1}), theory, of_theory, sums), 0.0)
  TEST_EQUAL(HyperScore::compute(0.05, false, observed, of_theory, theory, charges({1}), sums), 0.0)
  TEST_EQUAL(HyperScore::compute(0.05, false, observed, of_theory, theory, of_theory, none), 0.0)

  // generated: the scores of the peaks of equal charges without the arrays
  mt19937 rng(11);
  Size wrong = 0, matches = 0;
  for (Size round = 0; round < 400; ++round)
  {
    string sequence;
    for (Size i = 0; i < 6 + round % 20; ++i) sequence += "ADEFGHKLMNPQRSTVWY"[rng() % 18];
    PeakSpectrum ions;
    tsg.getSpectrum(ions, AASequence::fromString(sequence), 1, 1 + round % 3);
    const Charges& of_ions = ions.getIntegerDataArrays().at(0);
    PeakSpectrum peaks = spectrumOf({10.0}, {}), same = peaks, same_ions = spectrumOf({}, {});
    Charges of_peaks = charges({1});
    for (Size i = 0; i < ions.size(); ++i)
    {
      const bool crowded = (i > 0 && ions[i].getMZ() - ions[i - 1].getMZ() < 0.4) || (i + 1 < ions.size() && ions[i + 1].getMZ() - ions[i].getMZ() < 0.4);
      if (crowded || rng() % 3 == 0) continue;
      const int charge = round % 3 == 0 ? 1 : 1 + int(rng() % 3);
      const Peak1D peak(ions[i].getMZ() + 0.001 * int(rng() % 3) - 0.001, float(1 + rng() % 1000));
      peaks.push_back(peak);
      of_peaks.push_back(charge);
      if (charge != of_ions[i]) continue;
      ++matches;
      same.push_back(peak);
      same_ions.push_back(ions[i]);
      same_ions.getStringDataArrays()[0].push_back(ions.getStringDataArrays().at(0)[i]);
    }
    if (same_ions.empty()) continue;
    for (const bool ppm : {true, false})
    {
      const double tolerance = ppm ? 100.0 : 0.02;
      const double expected = HyperScore::compute(tolerance, ppm, same, same_ions);
      wrong += fabs(HyperScore::compute(tolerance, ppm, peaks, of_peaks, ions, of_ions) - expected) > 1e-9;
      vector<double> of_bonds(sequence.size(), 0.0);
      const double bonds = HyperScore::compute(tolerance, ppm, peaks, of_peaks, ions, of_ions, of_bonds);
      wrong += round % 3 == 0 ? fabs(bonds - expected) > 1e-9 : bonds > expected + 1e-9; // (one ion per bond at one charge)
    }
  }
  TEST_EQUAL(wrong, 0)
  TEST_TRUE(matches > 4000)
}
END_SECTION

START_SECTION(([EXTRA] GPU/CandidateScorer.h: the peak of an ion, and when only the CPU can tell it))
{
  ScoreModel model {};
  model.mass_error_sd = 7.0;
  const double nan = numeric_limits<double>::quiet_NaN();
  const float ppm = 10.0f / 1e6f, allowed = ppm * 500.0f; // at the ion 500
  const float more = nextafterf(allowed, 1.0f), less = nextafterf(0.25f, 0.0f);
  struct { string name; float ppm, tolerance; double ion; vector<double> mz; int peak; bool certain; } cases[] =
  {
    {"nearer to the lower peak", 0, 0.02f, 500.0, {499.99, 500.015}, 0, true},
    {"nearer to the upper peak", 0, 0.02f, 500.0, {499.985, 500.01}, 1, true},
    {"below all peaks", 0, 0.02f, 500.0, {500.01, 600.0}, 0, true},
    {"above all peaks", 0, 0.02f, 500.0, {400.0, 499.99}, 1, true},
    {"equally near peaks", 0, 1.0f, 500.0, {400.0, 499.5, 500.5}, 1, false},
    {"equally near peaks, too far", 0, 0.25f, 500.0, {400.0, 499.5, 500.5}, -1, true},
    {"two peaks of one m/z, below", 0, 1.0f, 500.0, {400.0, 499.75, 499.75}, 1, true},
    {"two peaks of one m/z, above", 0, 1.0f, 500.0, {400.0, 500.25, 500.25}, 1, true},
    {"two peaks of the m/z of the ion", 0, 1.0f, 500.0, {400.0, 500.0, 500.0}, 1, true},
    {"two peaks whose distances are one float, below", 0, 1.0f, 500.0, {400.0, 499.75, 499.75 + 1e-12}, 1, false},
    {"two peaks whose distances are one float, above", 0, 1.0f, 500.0, {400.0, 500.25, 500.25 + 1e-12}, 1, true},
    {"two peaks whose distances are one float, too far", 0, 0.125f, 500.0, {400.0, 499.75, 499.75 + 1e-12}, -1, true},
    {"at the tolerance, below", 0, 0.25f, 500.0, {499.75}, 0, true},
    {"at the tolerance, above", 0, 0.25f, 500.0, {500.25}, 0, true},
    {"a float step outside, below", 0, less, 500.0, {499.75}, -1, true},
    {"a float step outside, above", 0, less, 500.0, {500.25}, -1, true},
    {"ppm: at the tolerance, below", 10, ppm, 500.0, {500.0 - double(allowed)}, 0, true},
    {"ppm: at the tolerance, above", 10, ppm, 500.0, {500.0 + double(allowed)}, 0, true},
    {"ppm: a float step outside, below", 10, ppm, 500.0, {500.0 - double(more)}, -1, true},
    {"ppm: a float step outside, above", 10, ppm, 500.0, {500.0 + double(more)}, -1, true},
    {"an ion that is not a number", 0, 1.0f, nan, {400.0, 500.0}, -1, true},
    {"ppm: an ion that is not a number", 10, ppm, nan, {400.0, 500.0}, -1, true},
    {"no peak", 0, 1.0f, 500.0, {}, -1, true},
  };
  string failed;
  for (const auto& c : cases)
  {
    model.ppm = c.ppm > 0;
    model.tolerance = c.tolerance;
    const vector<float> intensity = {100.0f, 1000.0f, 10000.0f}; // (tells the peak)
    IonScorer scorer(model, c.mz.data(), intensity.data(), uint32_t(c.mz.size()));
    scorer.add(c.ion, {0.0, 1.0f, 1});
    // the ion counts 1 at most: no factorial
    const double error = c.peak < 0 ? 0.0 : (c.mz[c.peak] - c.ion) / c.ion * 1e6 / 7.0;
    const double expected = c.peak < 0 ? 0.0 : log1p(exp(-0.5 * error * error) * intensity[c.peak]);
    bool right = scorer.matched == (c.peak < 0 ? 0u : 1u) && scorer.certain == c.certain && fabs(scorer.score() - expected) <= IonScorer::error(expected, 1);
    if (!c.mz.empty() && c.ion == c.ion) // the CPU takes this peak, too
    {
      HyperScore::PSMDetail detail;
      const double cpu = HyperScore::computeMassAccuracy(c.ppm > 0 ? c.ppm : c.tolerance, c.ppm > 0, spectrumOf(c.mz, {}, intensity), spectrumOf({c.ion}, {"b1+"}), 7.0, detail);
      right = right && fabs(cpu - expected) <= IonScorer::error(expected, 1);
    }
    if (!right) failed += c.name + "; ";
  }
  TEST_STRING_EQUAL(failed, "")

  // A second series starts below the last ion of the first one
  model.ppm = 0;
  model.tolerance = 0.02f;
  const vector<double> mz = {200.0, 300.0, 700.0, 800.0};
  const vector<float> intensity = {1.0f, 10.0f, 100.0f, 1000.0f};
  IonScorer scorer(model, mz.data(), intensity.data(), 4);
  scorer.add(300.0, {0.0, 1.0f, 1});
  scorer.add(800.0, {0.0, 1.0f, 1});
  scorer.startSeries();
  scorer.add(200.0, {0.0, 0.5f, 0});
  scorer.add(700.0, {0.0, 0.5f, 0});
  TEST_EQUAL(scorer.matched, 4)
  TEST_TRUE(scorer.certain)
  TEST_REAL_SIMILAR(scorer.score(), log1p(1060.5) + 2.0 * log(2.0))
}
END_SECTION

START_SECTION(([EXTRA] GPU/CandidateScorer.h: the pool of the candidates of a spectrum))
{
  ScoreModel model {};
  model.mass_error_sd = 7.0;
  model.min_matched_ions = 4;
  model.keep = 2;
  const double inf = numeric_limits<double>::infinity(), nan = numeric_limits<double>::quiet_NaN();
  vector<double> many(64, 1.0);
  many[62] = 8.0;
  many[63] = 9.0;
  // The z-score of the third one changes from one float to the next between the scores low and high of the second one
  const auto z = [](const double score)
  {
    const double mean = (score + 1.0) / 3.0;
    return float((1.0 - mean) / sqrt((score * score + 1.0) / 3.0 - mean * mean));
  };
  double low = 0.25, high = 0.25 + 1e-6;
  TEST_TRUE(z(low) != z(high))
  const float at_low = z(low);
  for (int i = 0; i < 60; ++i)
  {
    const double middle = low + (high - low) / 2;
    (z(middle) == at_low ? low : high) = middle;
  }
  struct { string name; vector<double> scores; vector<uint32_t> few; bool certain; uint64_t best; uint32_t expected; } cases[] = // few: candidates with 3 ions
  {
    {"no candidate", {}, {}, true, 0, 1},
    {"one candidate", {5.0}, {}, true, 1, 1},
    {"one candidate, uncertain", {5.0}, {}, false, 1, 0},
    {"one candidate with few ions", {5.0}, {0}, true, 0, 1},
    {"fewer than are kept", {5.0, 9.0, 7.0}, {1, 2}, true, 0b001, 1},
    {"the best ones", {5.0, 9.0, 7.0, 4.0}, {}, true, 0b0110, 1},
    {"the best ones, uncertain", {5.0, 9.0, 7.0, 4.0}, {}, false, 0b0110, 0},
    {"the best one has few ions", {5.0, 9.0, 7.0, 4.0}, {1}, true, 0b0101, 1},
    {"a tie of the second and the third", {5.0, 9.0, 5.0, 4.0}, {}, true, 0b0111, 1},
    {"nearly a tie", {5.0 - 0.9e-9, 9.0, 5.0, 4.0}, {}, true, 0b0111, 1},
    {"no tie", {5.0 - 1.1e-9, 9.0, 5.0, 4.0}, {}, true, 0b0110, 1},
    {"64 candidates", many, {}, true, uint64_t(3) << 62, 1},
    {"all scores are 0", {0.0, 0.0, 0.0}, {}, true, 0b111, 0},
    {"at the edge of two floats", {0.0, low, 1.0}, {}, true, 0b110, 0},
    {"at the edge of two floats, above", {0.0, high, 1.0}, {}, true, 0b110, 0},
    {"beside the edge", {0.0, low - 1e-10, 1.0}, {}, true, 0b110, 1},
    {"beside the edge, above", {0.0, high + 1e-10, 1.0}, {}, true, 0b110, 1},
    // (without marks: the CPU scores all)
    {"not a number", {5.0, nan, 7.0, 4.0}, {}, true, 0, 0},
    {"not a number, few ions", {5.0, 9.0, 7.0, nan}, {3}, true, 0, 0},
    {"infinite", {5.0, inf, 7.0, 4.0}, {}, true, 0, 0},
    {"infinite and negative", {-inf, 9.0, 7.0, 4.0}, {}, true, 0, 0},
    {"infinite as a square", {5.0, 1e200, 7.0, 4.0}, {}, true, 0, 0},
  };
  string failed;
  for (const auto& c : cases)
  {
    vector<uint32_t> ions(c.scores.size(), 4);
    for (const uint32_t k : c.few) ions[k] = 3;
    const SpectrumScores pool = summarizeScores(model, c.scores.data(), ions.data(), uint32_t(c.scores.size()), c.certain);
    if (pool.best != c.best || pool.certain != c.expected || pool.count != c.scores.size())
    {
      failed += c.name + " (" + to_string(pool.best) + ", " + to_string(pool.certain) + "); ";
    }
  }
  TEST_STRING_EQUAL(failed, "")

  // A peak without a finite intensity: the CPU scores all candidates
  model.ppm = 0;
  model.tolerance = 0.02f;
  const vector<double> mz = {200.0, 300.0, 400.0};
  for (const float intensity : {numeric_limits<float>::infinity(), -numeric_limits<float>::infinity(), numeric_limits<float>::quiet_NaN()})
  {
    for (Size at = 0; at < 3; ++at) // the ion of this candidate matches it, those of the others match other peaks
    {
      vector<float> intensities = {5.0f, 7.0f, 9.0f};
      intensities[at] = intensity;
      double scores[3];
      const uint32_t ions[3] = {4, 4, 4};
      for (Size k = 0; k < 3; ++k)
      {
        IonScorer scorer(model, mz.data(), intensities.data(), 3);
        scorer.add(mz[k], {0.0, 1.0f, 1});
        scores[k] = scorer.score();
      }
      TEST_EQUAL(summarizeScores(model, scores, ions, 3, true).certain, 0)
    }
  }

  // Generated pools of scores that are equal or nearly so, which the device has with errors of up to the bound
  mt19937_64 rng(13);
  Size wrong = 0, ties = 0, certain = 0;
  vector<double> exact, scores;
  vector<uint32_t> ions;
  for (Size round = 0; round < 400000; ++round)
  {
    const Size count = 1 + rng() % 8;
    const uint32_t matched = round % 4 == 0 ? 1000 : 6; // (the bound is above or below 1e-9)
    model.keep = 1 + rng() % 3;
    exact.assign(count, 0.0);
    scores.assign(count, 0.0);
    ions.assign(count, matched);
    double error = 0.0;
    for (Size k = 0; k < count; ++k)
    {
      if (rng() % 6 == 0) ions[k] = 3 * (rng() % 2);
      if (ions[k] == 0) continue; // (0 on both sides)
      const Size other = rng() % count;
      if (other < k && ions[other] > 0)
      {
        exact[k] = exact[other] + (double(rng() % 9) / 4.0 - 1.0) * error; // -1 to 1 bounds from another one
        ++ties;
      }
      else exact[k] = 1.0 + double(rng() % 40) / 4.0;
      const double bound = IonScorer::error(exact[k], ions[k]);
      error = max(error, bound);
      scores[k] = exact[k] + 0.999 * (double(rng() % 5) / 2.0 - 1.0) * bound; // (at the bound itself the roundings decide)
    }
    const SpectrumScores pool = summarizeScores(model, scores.data(), ions.data(), uint32_t(count), true);
    wrong += wrongInPool(model, pool, exact, ions);
    certain += pool.certain;
  }
  TEST_EQUAL(wrong, 0)
  TEST_TRUE(ties > 500000)
  TEST_TRUE(certain > 200000 && certain < 390000)
}
END_SECTION

/////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////
END_TEST

