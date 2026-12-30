// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer: Oliver Kohlbacher $
// $Authors: Oliver Kohlbacher $
// --------------------------------------------------------------------------

#include <OpenMS/CONCEPT/ClassTest.h>
#include <OpenMS/test_config.h>
#include <OpenMS/VerSETestHelpers.h>

///////////////////////////////
#include <OpenMS/ANALYSIS/ID/VERSE/VerSEAlgorithm.h>
///////////////////////////////

#include <OpenMS/CHEMISTRY/ISOTOPEDISTRIBUTION/CoarseIsotopePatternGenerator.h>
#include <OpenMS/CONCEPT/Constants.h>
#include <OpenMS/FORMAT/FileHandler.h>
#include <OpenMS/KERNEL/MSExperiment.h>
#include <OpenMS/METADATA/PeptideIdentificationList.h>
#include <OpenMS/METADATA/ProteinIdentification.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace OpenMS;
using namespace std;

using Values = std::map<std::string, ParamValue>;
using Database = std::vector<FASTAFile::FASTAEntry>;

// The calibration pass on spectra with mass errors that are known, and the search of co-isolated precursors

class Search : public VerSEAlgorithm
{
public:
  explicit Search(const Values& values = {})
  {
    Param p = getParameters();
    p.setValue("precursor:mass_tolerance_lower", 20.0);
    p.setValue("precursor:mass_tolerance_upper", 20.0);
    p.setValue("modifications:fixed", vector<std::string>{});
    p.setValue("modifications:variable", vector<std::string>{});
    p.setValue("decoys", "ignore");
    p.setValue("rescore", "false");
    p.setValue("FDR:PSM", 0.0);
    p.setValue("gpu", "off");
    p.setValue("calibration:enabled", "true");
    p.setValue("calibration:subset_ratio", 1.0);
    for (const auto& [name, value] : values) { p.setValue(name, value); }
    setParameters(p);
  }
  using VerSEAlgorithm::last_calibration_result_;
  using VerSEAlgorithm::CalibrationResult_;
  using VerSEAlgorithm::MzRecalibration_;
  using VerSEAlgorithm::PeakCharges_;
  using VerSEAlgorithm::applyRecalibration_;
  using VerSEAlgorithm::measuredCoverage_;

  /// What a search of @p spectra logs as warning; its PSMs go to @p psms
  std::string warnings(PeakMap spectra, const Database& db, PeptideIdentificationList* const psms = nullptr)
  {
    std::ostringstream text;
    getGlobalLogWarn().insert(text);
    vector<ProteinIdentification> proteins;
    PeptideIdentificationList peptides;
    search(spectra, db, proteins, peptides);
    getGlobalLogWarn().remove(text);
    if (psms != nullptr) { *psms = peptides; }
    return text.str();
  }
};

/// The mass error (ppm) of spectrum i, that of the precursor or that of all fragments, with random numbers to use
using ErrorOf = std::function<double(Size, VerSETest::Random&)>;
/// @p offset +/- up to 1 ppm
static ErrorOf around(const double offset)
{
  return [offset](Size, VerSETest::Random& random) { return offset + (double(random.below(2001)) - 1000.0) / 1000.0; };
}

/// A spectrum per peptide with most of its ions, with random peaks among them, one per second
static PeakMap run(const vector<AASequence>& peptides, const ErrorOf& precursor_error, const ErrorOf& fragment_error)
{
  VerSETest::Random random(51);
  PeakMap spectra;
  for (Size i = 0; i < peptides.size(); ++i)
  {
    MSSpectrum spectrum = VerSETest::probe(peptides[i], 2, random, 5, 10);
    Precursor& precursor = spectrum.getPrecursors()[0];
    precursor.setMZ(precursor.getMZ() * (1.0 + 1e-6 * precursor_error(i, random)));
    for (Peak1D& peak : spectrum) { peak.setMZ(peak.getMZ() * (1.0 + 1e-6 * fragment_error(i, random))); }
    spectrum.sortByPosition();
    spectrum.setRT(double(i));
    spectrum.setNativeID("scan=" + std::to_string(i + 1));
    spectra.addSpectrum(spectrum);
  }
  return spectra;
}

static double measured(const ProteinIdentification& run, const std::string& name)
{
  return double(run.getSearchParameters().getMetaValue("calibration:" + name));
}

static bool contains(const std::string& text, const std::string& part)
{
  return text.find(part) != std::string::npos;
}

using VerSETest::peptides, VerSETest::database;

START_TEST(VerSECalibration, "$Id$")

START_SECTION(([EXTRA] a calibration needs calibration:min_psms PSMs, and without them the search has the configured tolerances))
{
  const vector<AASequence> sequences = peptides(30, 52);
  const Database db = database(sequences);
  const PeakMap spectra = run(sequences, around(2.0), around(2.0));
  PeptideIdentificationList enough, too_few, without;

  Search search_enough({{"calibration:min_psms", 30}});
  TEST_EQUAL(contains(search_enough.warnings(spectra, db, &enough), "insufficient"), false)
  TEST_TRUE(search_enough.last_calibration_result_.success)
  TEST_EQUAL(search_enough.last_calibration_result_.psms, 30)

  Search search_too_few({{"calibration:min_psms", 31}});
  TEST_TRUE(contains(search_too_few.warnings(spectra, db, &too_few), "[VerSE] Calibration: insufficient PSMs (30 < 31), using configured tolerances."))
  TEST_EQUAL(search_too_few.last_calibration_result_.success, false)
  Search({{"calibration:enabled", "false"}}).warnings(spectra, db, &without);
  TEST_EQUAL(without.size(), 30)
  for (PeptideIdentificationList* const psms : {&too_few, &without}) { for (PeptideIdentification& psm : *psms) { psm.setIdentifier(""); } }
  TEST_TRUE(too_few == without)

  // the better half of the PSMs, if it holds calibration:min_psms
  const vector<AASequence> twice = peptides(60, 52);
  const PeakMap more_spectra = run(twice, around(2.0), around(2.0));
  for (const auto& [min_psms, used] : vector<pair<int, Size>>{{30, 30}, {31, 60}})
  {
    Search search({{"calibration:min_psms", min_psms}});
    search.warnings(more_spectra, database(twice));
    TEST_EQUAL(search.last_calibration_result_.psms, used)
  }
}
END_SECTION

START_SECTION(([EXTRA] calibration:recalibrate curve: if the sample of the first pass has too few PSMs, the pass is done with all spectra))
{
  // 11,000 spectra, of which the first pass takes 10,000: 60 of a peptide, in all of the run, which the calibration needs, and others
  // that find nothing
  const vector<AASequence> sequences = peptides(60, 53);
  const PeakMap good = run(sequences, around(2.0), around(2.0));
  VerSETest::Random random(54);
  PeakMap spectra;
  for (Size i = 0; i < 11000; ++i)
  {
    MSSpectrum spectrum;
    if (i % 184 == 0 && i / 184 < 60) { spectrum = good[i / 184]; }
    else
    {
      spectrum.emplace_back(200.0 + double(random.below(1000)), 1.0f);
      spectrum.setMSLevel(2);
      Precursor precursor;
      precursor.setMZ(500.0 + double(random.below(100000)) / 100.0);
      precursor.setCharge(2);
      spectrum.setPrecursors({precursor});
    }
    spectrum.setRT(double(i));
    spectrum.setNativeID("scan=" + std::to_string(i + 1));
    spectra.addSpectrum(spectrum);
  }
  Search search({{"calibration:min_psms", 60}, {"calibration:recalibrate", "curve"}, {"fragment:query_spectrum", "raw"}});
  const std::string warnings = search.warnings(spectra, database(sequences));
  TEST_EQUAL(contains(warnings, "insufficient"), false)
  TEST_TRUE(search.last_calibration_result_.success)
  TEST_EQUAL(search.last_calibration_result_.psms, 60)
}
END_SECTION

START_SECTION(([EXTRA] a calibration with the database in 3 or 8 parts measures the errors of the whole one, and the search gives its PSMs))
{
  const vector<AASequence> sequences = peptides(2000, 55);
  const Database db = database(sequences); // 100 proteins
  const PeakMap spectra = run(sequences, around(8.0), around(8.0));
  NEW_TMP_FILE_EXT(const std::string file, ".mzML")
  FileHandler().storeExperiment(file, spectra, {FileTypes::MZML});
  VerSETest::Cases cases;
  for (const std::string recalibrate : {"none", "offset", "linear"})
  {
    PeptideIdentificationList whole;
    double whole_offset = 0.0;
    for (const int chunk_size : {100, 34, 13})
    {
      // (a fragment tolerance of 10 ppm: with an error of 8 +/- 1 ppm that is not corrected, it cuts none of the peaks)
      Search search({{"calibration:recalibrate", recalibrate}, {"database:chunk_size", chunk_size}, {"fragment:mass_tolerance", 10.0}});
      const auto result = search.searchWithModificationAnalysis(vector<std::string>{file}, db, vector<std::string>{}, "", false);
      const std::string name = recalibrate + ", " + std::to_string(chunk_size) + " proteins at a time";
      cases.check(name + ": in parts", result.shared.chunked, chunk_size < 100);
      PeptideIdentificationList psms = result.per_file.at(0).peptide_ids;
      const ProteinIdentification& run_id = result.per_file[0].protein_ids.at(0);
      for (PeptideIdentification& psm : psms) { psm.setIdentifier(""); }
      if (chunk_size == 100)
      {
        whole = psms;
        whole_offset = measured(run_id, "precursor_error_offset");
        cases.check(name + ": PSMs", psms.size() >= 1990, true);
        cases.check(name + ": precursor offset", std::fabs(whole_offset - 8.0) < 0.5, true);
        cases.check(name + ": fragment offset", std::fabs(measured(run_id, "fragment_error_offset") - 8.0) < 0.5, true);
        cases.check(name + ": residual errors", run_id.getSearchParameters().metaValueExists("calibration:recalibrate"), recalibrate != "none");
      }
      cases.check(name + ": the same offset", measured(run_id, "precursor_error_offset") == whole_offset, true);
      cases.check(name + ": the same PSMs", psms == whole, true);
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] with more than 8 parts, a curve or low_memory the calibration takes proteins from all of the database, as many as a part has))
{
  const vector<AASequence> sequences = peptides(2000, 55);
  const Database db = database(sequences); // 100 proteins
  struct Row { std::string reason; Values values; int chunk_size; Size parts, step; }; // (every step-th protein is taken)
  VerSETest::Cases cases;
  for (const Row& row : vector<Row>{
         {"too many", {}, 11, 10, 9},
         {"calibration:recalibrate curve takes several passes", {{"calibration:recalibrate", "curve"}}, 34, 3, 2},
         {"low_memory", {{"low_memory", "true"}, {"peptide:enzyme_specificity", "none"}, {"peptide:min_size", 10}, {"peptide:max_size", 16}}, 50, 2, 2}})
  {
    // the spectra of the proteins taken are 8 ppm off, the others 2 ppm
    const ErrorOf error = [&row](Size i, VerSETest::Random& random) { return around(i / 20 % row.step == 0 ? 8.0 : 2.0)(i, random); };
    NEW_TMP_FILE_EXT(const std::string file, ".mzML")
    FileHandler().storeExperiment(file, run(sequences, error, error), {FileTypes::MZML});
    Values values = row.values;
    values["database:chunk_size"] = row.chunk_size;
    std::ostringstream log;
    getGlobalLogInfo().insert(log);
    const auto result = Search(values).searchWithModificationAnalysis(vector<std::string>{file}, db, vector<std::string>{}, "", false);
    getGlobalLogInfo().remove(log);
    const std::string message = "Calibration on a sample of the database (" + std::to_string(row.chunk_size) + " proteins), not on all of its "
                                + std::to_string(row.parts) + " parts (" + row.reason + ")";
    cases.check(row.reason, contains(log.str(), message), true);
    const double offset = measured(result.per_file.at(0).protein_ids.at(0), "precursor_error_offset");
    cases.check(row.reason + ": the offset of the proteins taken", std::fabs(offset - 8.0) < 0.5, true);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] files that are searched next to each other are calibrated once each, with their own errors))
{
  const vector<AASequence> sequences = peptides(200, 56);
  const Database db = database(sequences);
  vector<std::string> files(4);
  for (Size f = 0; f < files.size(); ++f)
  {
    NEW_TMP_FILE_EXT(files[f], "_" + std::to_string(f) + ".mzML")
    // (each file has another number of spectra, by which the log names it)
    FileHandler().storeExperiment(files[f], run(vector<AASequence>(sequences.begin(), sequences.begin() + 150 + 10 * f), around(3.0 * f), around(2.0 * f)), {FileTypes::MZML});
  }
  VerSETest::Cases cases;
  vector<PeptideIdentificationList> expected;
  for (const int threads : {1, 12}) // one after the other; from 12 threads on next to each other
  {
    const VerSETest::ScopedThreads scope(threads);
    Search search({{"calibration:recalibrate", "offset"}});
    std::ostringstream log;
    getGlobalLogInfo().insert(log);
    const auto result = search.searchWithModificationAnalysis(files, db, vector<std::string>{}, "", false);
    getGlobalLogInfo().remove(log);
    for (Size f = 0; f < files.size(); ++f)
    {
      const std::string name = std::to_string(threads) + " thread(s), file " + std::to_string(f), n = std::to_string(150 + 10 * f);
      const std::string line = "[VerSE] Calibration: scoring " + n + " / " + n + " spectra";
      Size passes = 0;
      for (size_t at = log.str().find(line); at != std::string::npos; at = log.str().find(line, at + 1)) { ++passes; }
      cases.check(name + ": calibrations", passes, 1);
      cases.check(name + ": repeated", passes > 0 && contains(log.str().substr(log.str().find(line)), "<" + line), false); // (the log joins equal lines)
      cases.check(name + ": offset", std::fabs(measured(result.per_file.at(f).protein_ids.at(0), "precursor_error_offset") - 3.0 * double(f)) < 0.5, true);
      PeptideIdentificationList psms = result.per_file[f].peptide_ids;
      for (PeptideIdentification& psm : psms) { psm.setIdentifier(""); }
      if (threads == 1) { expected.push_back(psms); }
      cases.check(name + ": PSMs", psms.size() > 140 && psms == expected[f], true);
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] the peak lists of the ion priors get the corrected m/z, of an offset as of a curve))
{
  // (annotate:self_trained_ion_priors matches these peaks within the tolerance of the search, which is that of corrected peaks)
  Search search({{"annotate:self_trained_ion_priors", "true"}, {"calibration:recalibrate", "offset"}, {"decoys", "generate"}});
  MSSpectrum spectrum;
  for (const double mz : {200.0, 500.0, 1000.0}) { spectrum.emplace_back(mz, 1.0f); }
  spectrum.setMSLevel(2);
  Search::CalibrationResult_ calibration;
  calibration.success = true;
  for (const bool curve : {false, true})
  {
    calibration.fragment_recalibration.chunks = {{100.0, 10.0, 0.0, 100}}; // 10 ppm
    if (curve)
    {
      calibration.fragment_recalibration.chunks[0].s_lo = 10.0;
      calibration.fragment_recalibration.chunks[0].s_hi = 40.0;
    }
    PeakMap spectra;
    spectra.addSpectrum(spectrum);
    PeakMap query = spectra, evidence = spectra;
    FragmentIonLikelihoodModel::PeakLists lists;
    lists.reset(1);
    lists.assign(0, spectrum);
    Search::PeakCharges_ charges;
    charges.searched = {vector<uint8_t>(3, 1)};
    charges.deisotoped = charges.searched;
    search.applyRecalibration_(calibration, spectra, &query, &evidence, &lists, &charges);
    ABORT_IF(lists.peaks(0) != 3 || spectra[0].size() != 3)
    for (Size i = 0; i < 3; ++i)
    {
      const double before = spectrum[i].getMZ(), corrected = before - 1e-5 * before;
      TEST_EQUAL(std::fabs(spectra[0][i].getMZ() - corrected) < 1e-9 * before, true)
      TEST_EQUAL(float(lists.mz(0, i)), float(corrected))
    }
  }
}
END_SECTION

START_SECTION(([EXTRA] the median and the spread of the errors are those of the sorted values))
{
  VerSETest::Random random(57);
  const auto draw = [](const Size n, const std::function<double()>& value) { vector<double> v; for (Size i = 0; i < n; ++i) { v.push_back(value()); } return v; };
  const auto uniform = [&random]() { return double(random.below(1000001)) / 1000.0 - 500.0; };
  VerSETest::Cases cases;
  for (const auto& [name, errors] : vector<pair<std::string, vector<double>>>{
         {"one value", {3.5}}, {"two values", {-1.0, 4.0}}, {"equal values", vector<double>(100, 2.5)}, {"equal but one", {1, 1, 1, 1, 9}},
         {"1001 values", draw(1001, uniform)}, {"1000 values", draw(1000, uniform)},
         {"heavy tails", draw(501, [&]() { return random.below(5) == 0 ? 1.0e6 * uniform() : 0.001 * uniform(); })},
         {"values of several threads", draw(70000, uniform)}})
  {
    vector<double> sorted = errors, deviations;
    std::sort(sorted.begin(), sorted.end());
    const auto middle = [](const vector<double>& v) { return v.size() % 2 == 1 ? v[v.size() / 2] : (v[v.size() / 2 - 1] + v[v.size() / 2]) / 2.0; };
    const double median = middle(sorted);
    for (const double e : errors) { deviations.push_back(std::fabs(e - median)); }
    std::sort(deviations.begin(), deviations.end());
    const double sigma = 1.4826 * middle(deviations);
    const Size covered = std::count_if(errors.begin(), errors.end(), [&](const double e) { return e >= median - 4.0 * sigma && e <= median + 4.0 * sigma; });
    const vector<double> any(errors.size(), 500.0);
    using Model = Search::MzRecalibration_; // (MSVC refuses Search::MzRecalibration_::fit)
    const auto model = Model::fit(errors, any, any, 1, 1, false, true);
    cases.check(name + ": median", model.error(500.0, 500.0), median);
    cases.check(name + ": within 4 sigma", Search::measuredCoverage_(errors, false), double(covered) / double(errors.size()));
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] MzRecalibration_::fit finds an exact line and cubic again, and gives finite errors for points that determine none))
{
  using Model = Search::MzRecalibration_;
  vector<double> mzs, rts, line, cubic;
  const auto curve = [](const double mz) // in the coordinate of the model, from m/z 150 to 1950
  {
    const double lo = std::sqrt(150.0), hi = std::sqrt(1950.0), t = 2.0 * (std::sqrt(mz) - lo) / (hi - lo) - 1.0;
    return 3.0 + t * (-7.0 + t * (4.0 + t * 2.0));
  };
  for (Size i = 0; i < 6000; ++i)
  {
    mzs.push_back(150.0 + 0.3 * double(i) + (i == 5999 ? 0.3 : 0.0)); // 150 to 1950
    rts.push_back(double(i % 100));
    line.push_back(2.5 - 0.0025 * mzs.back());
    cubic.push_back(curve(mzs.back()));
  }
  const Model straight = Model::fit(line, mzs, rts, 1, 1, true, true), bent = Model::fit(cubic, mzs, rts, 1, 1000, false, true, nullptr, true);
  TEST_EQUAL(straight.chunks.size(), 1)
  TEST_EQUAL(bent.curve(), true)
  double off_line = 0.0, off_curve = 0.0;
  for (double mz = 150.0; mz <= 1950.0; mz += 50.0)
  {
    off_line = std::max(off_line, std::fabs(straight.error(mz, 50.0) - (2.5 - 0.0025 * mz)));
    off_curve = std::max(off_curve, std::fabs(bent.error(mz, 50.0) - curve(mz)));
  }
  TOLERANCE_ABSOLUTE(1e-9)
  TEST_REAL_SIMILAR(off_line, 0.0)
  TEST_REAL_SIMILAR(off_curve, 0.0)

  VerSETest::Cases cases;
  const vector<double> errors{1.0, 2.0, 4.0};
  constexpr double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
  struct Points { std::string name; vector<double> errors, mzs, rts; Size chunks, min_points, expected; };
  for (const Points& points : vector<Points>{
         {"no points", {}, {}, {}, 5, 1, 0},
         {"one point", {1.0}, {500.0}, {1.0}, 5, 1, 1},
         {"more chunks than points", errors, {300.0, 500.0, 900.0}, {1.0, 2.0, 3.0}, 100, 1, 3},
         {"min_points 0", errors, {300.0, 500.0, 900.0}, {1.0, 2.0, 3.0}, 2, 0, 2},
         {"one m/z", errors, {500.0, 500.0, 500.0}, {1.0, 2.0, 3.0}, 1, 1, 1},
         {"one retention time", errors, {300.0, 500.0, 900.0}, {7.0, 7.0, 7.0}, 3, 1, 3},
         {"an error that is no number", {1.0, nan, 4.0}, {300.0, 500.0, 900.0}, {1.0, 2.0, 3.0}, 1, 1, 0},
         {"an infinite m/z", errors, {300.0, 500.0, inf}, {1.0, 2.0, 3.0}, 1, 1, 0},
         {"an infinite retention time", errors, {300.0, 500.0, 900.0}, {-inf, 2.0, 3.0}, 1, 1, 0}})
  {
    for (const bool linear : {false, true})
    {
      const Model model = Model::fit(points.errors, points.mzs, points.rts, points.chunks, points.min_points, linear, true);
      const std::string name = points.name + (linear ? ", line" : ", median");
      cases.check(name + ": chunks", model.chunks.size(), points.expected);
      for (const double rt : {0.0, 1.5, 2.0, 7.0, 10.0}) { cases.check(name + ": finite", std::isfinite(model.error(700.0, rt)) && std::fabs(model.error(700.0, rt)) < 20.0, true); }
    }
    cases.check(points.name + ", curve", Model::fit(points.errors, points.mzs, points.rts, points.chunks, points.min_points, false, true, nullptr, true).active(), false);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] errors that a calibration cannot describe, or that the configured windows cut, give a warning))
{
  const vector<AASequence> sequences = peptides(200, 58);
  const Database db = database(sequences);
  const ErrorOf two_modes = [](const Size i, VerSETest::Random&) { return i % 5 < 3 ? 0.1 * double(i % 7) : 12.0; };
  const ErrorOf none = [](Size, VerSETest::Random&) { return 0.0; };
  // (a mode per peak, so that the best hit has both)
  const auto counter = std::make_shared<Size>(0);
  const ErrorOf two_modes_of_peaks = [counter](Size, VerSETest::Random&) { return ++*counter % 5 < 4 ? 0.01 * double(*counter % 7) : 12.0; };
  VerSETest::Cases cases;
  struct Case { std::string name; ErrorOf precursor, fragment; Values values; std::string warning; };
  for (const Case& c : vector<Case>{
         {"no error to warn of", around(1.0), around(1.0), {{"calibration:precursor_sigma_factor", 4.0}}, ""},
         {"two modes of the precursors", two_modes, around(0.0), {{"calibration:precursor_sigma_factor", 4.0}},
          "(heavy tails, or a mass offset that changes over the run): the configured precursor window is kept."},
         {"two modes of the fragments", around(0.0), two_modes_of_peaks, {}, "of the matched fragment peaks of the calibration PSMs: the configured fragment tolerance is kept."},
         {"no spread", none, around(0.0), {{"calibration:precursor_sigma_factor", 4.0}}, "Calibration: the precursor errors have (almost) zero spread"},
         {"a lower side below the error", around(8.0), around(0.0), {{"precursor:mass_tolerance_lower", 5.0}}, "precursor:mass_tolerance_lower 5.000 ppm is below the measured +"},
         {"an upper side below the error", around(-8.0), around(0.0), {{"precursor:mass_tolerance_upper", 5.0}}, "precursor:mass_tolerance_upper 5.000 ppm is below the measured "},
         {"a fragment tolerance below the error", around(0.0), around(8.0), {{"fragment:mass_tolerance", 5.0}}, "Calibration: the fragment tolerance 5"},
         {"a fragment tolerance in Da for high resolution", around(0.0), around(0.0), {{"fragment:mass_tolerance", 0.3}, {"fragment:mass_tolerance_unit", "Da"}},
          "are those of high-resolution MS2 spectra, but the fragment tolerance is given in Da"},
         {"a curve with a fragment tolerance in Da", around(0.0), around(0.0), {{"calibration:recalibrate", "curve"}, {"fragment:mass_tolerance", 0.02}, {"fragment:mass_tolerance_unit", "Da"}},
          "Calibration: calibration:recalibrate curve needs a ppm fragment tolerance; a line in m/z is fitted instead."}})
  {
    const std::string warnings = Search(c.values).warnings(run(sequences, c.precursor, c.fragment), db);
    if (c.warning.empty()) { cases.check(c.name, contains(warnings, "Calibration"), false); }
    else { cases.check(c.name, contains(warnings, c.warning), true); }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] chimeric:enabled: co-isolated precursors that give a PSM, and those that do not))
{
  // Peptides of the database at charge 2 in an isolation window of 80 Th, each less intense than the one before. The first is selected.
  const Database db{{"P", "", "AADEFSLTPEPKAAEEFSLTPEPKAGLDFSLTPEPKHHIDFVLSWRHPIDFVLSWR"}};
  const auto sequence = [](const std::string& s) { return AASequence::fromString(s); };
  const AASequence selected = sequence("AADEFSLTPEPK");
  const auto coisolated_search = [&](const vector<pair<std::string, int>>& in_survey, const vector<std::string>& in_spectrum, const Values& more)
  {
    MSSpectrum survey, spectrum;
    survey.setMSLevel(1);
    survey.setRT(1.0);
    survey.setNativeID("scan=1");
    double total = 1.0e7;
    DoubleList others; // as calibration:recalibrate leaves them: the PSMs of co-isolated precursors report these
    for (const auto& [peptide, charge] : in_survey)
    {
      const double mz = sequence(peptide).getMZ(charge);
      if (peptide != selected.toString()) { others.push_back(mz); }
      const IsotopeDistribution envelope = CoarseIsotopePatternGenerator(5).estimateFromPeptideWeight((mz - Constants::PROTON_MASS_U) * charge);
      for (Size k = 0; k < envelope.size(); ++k) { survey.emplace_back(mz + double(k) * Constants::C13C12_MASSDIFF_U / charge, float(total * envelope[k].getIntensity())); }
      total *= 0.6;
    }
    survey.sortByPosition();
    double intensity = 1000.0;
    for (const std::string& peptide : in_spectrum)
    {
      PeakSpectrum ions;
      TheoreticalSpectrumGenerator().getSpectrum(ions, sequence(peptide), 1, 1);
      for (const Peak1D& ion : ions) { spectrum.emplace_back(ion.getMZ(), float(intensity)); }
      intensity *= 0.6;
    }
    spectrum.sortByPosition();
    spectrum.setMSLevel(2);
    spectrum.setRT(2.0);
    spectrum.setNativeID("scan=2");
    Precursor precursor;
    precursor.setMZ(selected.getMZ(2));
    precursor.setCharge(2);
    precursor.setIsolationWindowLowerOffset(40.0);
    precursor.setIsolationWindowUpperOffset(40.0);
    spectrum.setPrecursors({precursor});
    spectrum.setMetaValue("observed_coisolated_mz", others);
    PeakMap spectra;
    if (!in_survey.empty()) { spectra.addSpectrum(survey); }
    spectra.addSpectrum(spectrum);
    Values values{{"calibration:enabled", "false"}, {"chimeric:enabled", "true"}};
    for (const auto& [name, value] : more) { values[name] = value; }
    PeptideIdentificationList psms;
    Search(values).warnings(spectra, db, &psms);
    std::string found;
    for (const PeptideIdentification& psm : psms)
    {
      const PeptideHit& hit = psm.getHits().at(0);
      // the rank, and whether the PSM has the m/z of its precursor
      found += (found.empty() ? "" : ", ") + hit.getSequence().toString() + " " + std::string(hit.getMetaValue(VerSEAlgorithm::CHIMERIC_RANK, "-").toString())
               + (std::fabs(psm.getMZ() - hit.getSequence().getMZ(hit.getCharge())) < 0.005 ? "" : " (another m/z)");
    }
    return found;
  };
  const std::string a = "AADEFSLTPEPK", b = "AAEEFSLTPEPK", c = "AGLDFSLTPEPK", d = "HHIDFVLSWR", e = "HPIDFVLSWR"; // (e has the y ions of d)
  VerSETest::Cases cases;
  cases.check("no survey scan", coisolated_search({}, {a, b}, {}), a + " 1");
  cases.check("no other precursor", coisolated_search({{a, 2}}, {a, b}, {}), a + " 1");
  cases.check("another precursor", coisolated_search({{a, 2}, {d, 2}}, {a, d}, {}), a + " 1, " + d + " 2");
  cases.check("three others", coisolated_search({{a, 2}, {b, 2}, {c, 2}, {d, 2}}, {a, b, c, d}, {}), a + " 1, " + b + " 2, " + c + " 2, " + d + " 2");
  cases.check("three others, one allowed", coisolated_search({{a, 2}, {b, 2}, {c, 2}, {d, 2}}, {a, b, c, d}, {{"chimeric:max_coisolated", 1}}), a + " 1, " + b + " 2");
  cases.check("another precursor, not with a database in parts", coisolated_search({{a, 2}, {d, 2}}, {a, d}, {{"database:chunk_size", 1}}), a + " -");
  cases.check("the peaks of another one are gone", coisolated_search({{a, 2}, {d, 2}, {e, 2}}, {a, d}, {}), a + " 1, " + d + " 2");
  cases.check("all peaks are of the selected one", coisolated_search({{a, 2}, {d, 2}}, {a}, {}), a + " 1");
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

END_TEST
