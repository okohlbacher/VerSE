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
    std::vector<double> reportable;
    double sum = 0.0, sumsq = 0.0;
    for (Size k = 0; k < exact.size(); ++k)
    {
      sum += exact[k];
      sumsq += exact[k] * exact[k];
      if (ions[k] >= model.min_matched_ions) reportable.push_back(exact[k]);
    }
    std::sort(reportable.rbegin(), reportable.rend());
    const double last = reportable.empty() ? 0.0 : reportable[std::min<Size>(reportable.size(), model.keep) - 1];
    const auto z = [&](double score, double sum, double sumsq) // CandidatePoolStats_::zScore()
    {
      const double n = double(exact.size()), mean = sum / n, var = std::max(0.0, sumsq / n - mean * mean);
      return exact.size() < 2 || var <= 0.0 ? 0.0f : float((score - mean) / std::sqrt(var));
    };
    for (Size k = 0; k < exact.size(); ++k)
    {
      const bool best = (pool.best >> k & 1) != 0;
      wrong_pools += ions[k] >= model.min_matched_ions && exact[k] >= last && !best;
      wrong_pools += best && ions[k] < model.min_matched_ions;
      wrong_pools += best && pool.certain != 0 && z(exact[k], sum, sumsq) != z(exact[k], pool.sum, pool.sumsq);
    }
    wrong_pools += pool.count != exact.size();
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

/////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////
END_TEST

