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
#include "../../../../openms/source/ANALYSIS/ID/VERSE/PeakPreparation.h"

///////////////////////////////
#include <OpenMS/ANALYSIS/ID/VERSE/VerSEAlgorithm.h>
///////////////////////////////

#include <OpenMS/ANALYSIS/ID/FragmentIndex.h>
#include <OpenMS/CHEMISTRY/ModificationsDB.h>
#include <OpenMS/CONCEPT/Constants.h>
#include <OpenMS/FORMAT/FileHandler.h>
#include <OpenMS/KERNEL/MSExperiment.h>
#include <OpenMS/METADATA/PeptideIdentificationList.h>
#include <OpenMS/METADATA/ProteinIdentification.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace OpenMS;
using namespace std;

using Values = std::map<std::string, ParamValue>;
using Database = std::vector<FASTAFile::FASTAEntry>;

// What a search makes of its parameters, its database and its spectra before the first spectrum is searched

constexpr double nan_value = std::numeric_limits<double>::quiet_NaN(), infinite = std::numeric_limits<double>::infinity();

class Search : public VerSEAlgorithm
{
public:
  explicit Search(const Values& values = {})
  {
    Param p = getParameters();
    p.setValue("modifications:fixed", vector<std::string>{});
    p.setValue("modifications:variable", vector<std::string>{});
    p.setValue("rescore", "false");
    p.setValue("FDR:PSM", 0.0);
    p.setValue("gpu", "off");
    p.setValue("calibration:enabled", "false");
    for (const auto& [name, value] : values) { p.setValue(name, value); }
    setParameters(p);
  }
  using VerSEAlgorithm::buildDecoyAugmentedDB_;
  using VerSEAlgorithm::DecoyStrategy_;
  using VerSEAlgorithm::DeisotopingSettings_;
  using VerSEAlgorithm::last_calibration_result_;
  using VerSEAlgorithm::mass_accuracy_score_;
  using VerSEAlgorithm::PeakCharges_;
  using VerSEAlgorithm::preprocessSearchedSpectra_;
  using VerSEAlgorithm::preprocessSpectra_;
  using VerSEAlgorithm::query_raw_spectrum_;
  using VerSEAlgorithm::resolveDecoyStrategy_;
  using VerSEAlgorithm::reuse_mode_;
  using VerSEAlgorithm::scoring_multiple_charges_;

  /// The PSMs of @p spectra (with no name of the run)
  PeptideIdentificationList psms(PeakMap spectra, const Database& db)
  {
    vector<ProteinIdentification> proteins;
    PeptideIdentificationList result;
    search(spectra, db, proteins, result);
    for (PeptideIdentification& psm : result) { psm.setIdentifier(""); }
    return result;
  }

  /// The database that is searched for @p db
  Database searched(const Database& db) const { return buildDecoyAugmentedDB_(db, resolveDecoyStrategy_(db)); }
};

static bool contains(const std::string& text, const std::string& part)
{
  return text.find(part) != std::string::npos;
}

/// The type and message of what @p f throws, "" without an exception
template <typename Function>
static std::string thrown(const Function& f)
{
  try
  {
    f();
  }
  catch (const Exception::BaseException& e)
  {
    return std::string(e.getName()) + ": " + e.what();
  }
  return "";
}

/// What setParameters() of an @p Algorithm throws for @p values
template <typename Algorithm>
static std::string refused(const Values& values)
{
  Algorithm algorithm;
  Param p = algorithm.getParameters();
  for (const auto& [name, value] : values) { p.setValue(name, value); }
  return thrown([&]() { algorithm.setParameters(p); });
}

// ---- spectra ----

using Peaks = vector<pair<double, float>>;

static MSSpectrum spectrumOf(const Peaks& peaks)
{
  MSSpectrum spectrum;
  for (const auto& [mz, intensity] : peaks) { spectrum.emplace_back(mz, intensity); }
  spectrum.setMSLevel(2);
  Precursor precursor;
  precursor.setMZ(500.0);
  precursor.setCharge(2);
  spectrum.setPrecursors({precursor});
  return spectrum;
}

/// "m/z intensity, ..." of the peaks, or only their m/z
static std::string text(const MSSpectrum& spectrum, const bool intensities = true)
{
  std::ostringstream s;
  for (const Peak1D& peak : spectrum)
  {
    s << (s.tellp() > 0 ? ", " : "") << peak.getMZ();
    if (intensities) { s << " " << peak.getIntensity(); }
  }
  return s.str();
}

/// The spectra after the preparation and the copies that a search makes on the way
struct Prepared
{
  PeakMap spectra, evidence, query;
  FragmentIonLikelihoodModel::PeakLists ions;
};

struct Settings
{
  double tolerance = 0.02;
  bool ppm = false;
  bool deisotope = true;
  int keep_n = 0, window_top = 20;
};

static Prepared prepared(const PeakMap& spectra, const Settings& s)
{
  Prepared p;
  p.spectra = spectra;
  Search::preprocessSpectra_(p.spectra, s.tolerance, s.ppm, s.deisotope, Size(s.keep_n), s.window_top, "auto", Search::DeisotopingSettings_{2, true, true}, &p.ions, false,
                             &p.evidence, &p.query);
  return p;
}

static Prepared prepared(const MSSpectrum& spectrum, const Settings& s)
{
  PeakMap spectra;
  spectra.addSpectrum(spectrum);
  return prepared(spectra, s);
}

/// @p n peaks from m/z 100 on, @p step Th apart, their intensities (1 to n) in random order
static MSSpectrum manyPeaks(const Size n, const double step, const uint64_t seed)
{
  VerSETest::Random random(seed);
  vector<float> intensities;
  for (Size i = 0; i < n; ++i) { intensities.push_back(float(i + 1)); }
  for (Size i = n; i > 1; --i) { std::swap(intensities[i - 1], intensities[random.below(i)]); }
  Peaks peaks;
  for (Size i = 0; i < n; ++i) { peaks.emplace_back(100.0 + step * double(i), intensities[i]); }
  return spectrumOf(peaks);
}

/// Spectra of @p peptides at charge 2, their fragments @p error ppm off
static PeakMap run(const vector<AASequence>& peptides, const double error = 0.0)
{
  VerSETest::Random random(61);
  PeakMap spectra;
  for (const AASequence& peptide : peptides)
  {
    MSSpectrum spectrum = VerSETest::probe(peptide, 2, random, 5, 10);
    for (Peak1D& peak : spectrum) { peak.setMZ(peak.getMZ() * (1.0 + 1e-6 * error)); }
    spectrum.setRT(double(spectra.size()));
    spectrum.setNativeID("scan=" + std::to_string(spectra.size() + 1));
    spectra.addSpectrum(spectrum);
  }
  return spectra;
}

START_TEST(VerSEPreparation, "$Id$")

/////////////////////////////////////////////////////////////

// ---- parameters ----

START_SECTION(([EXTRA] a modification of the file of custom modifications is searched by its name, an unknown one is refused))
{
  // (the first section: the modifications are read once per process)
  ABORT_IF(ModificationsDB::isInstantiated())
  NEW_TMP_FILE_EXT(const std::string file, ".xml")
  std::ofstream(file) << R"xml(<?xml version="1.0" encoding="utf-8"?>
<umod:unimod xmlns:umod="http://www.unimod.org/xmlns/schema/unimod_2" majorVersion="2" minorVersion="0">
  <umod:modifications>
    <umod:mod title="OwnLabel" full_name="a label of this test" approved="0" record_id="99990">
      <umod:specificity hidden="1" site="K" position="Anywhere" classification="Chemical derivative" spec_group="1"/>
      <umod:delta mono_mass="72.021129" avge_mass="72.0627" composition="H(4) C(3) O(2)">
        <umod:element symbol="H" number="4"/><umod:element symbol="C" number="3"/><umod:element symbol="O" number="2"/>
      </umod:delta>
    </umod:mod>
  </umod:modifications>
</umod:unimod>
)xml";
  ModificationsDB::initializeModificationsDB("CHEMISTRY/unimod.xml", file);
  TEST_REAL_SIMILAR(ModificationsDB::getInstance()->getModification("OwnLabel (K)")->getDiffMonoMass(), 72.021129)

  const vector<AASequence> labelled{AASequence::fromString("AEFGHILMNK(OwnLabel)"), AASequence::fromString("STVWYDEFGK(OwnLabel)")};
  const Database db{{"P", "", "AEFGHILMNKSTVWYDEFGKGGR"}};
  const PeptideIdentificationList found = Search({{"modifications:variable", vector<std::string>{"OwnLabel (K)"}}, {"decoys", "ignore"}}).psms(run(labelled), db);
  ABORT_IF(found.size() != 2)
  for (Size i = 0; i < 2; ++i) { TEST_EQUAL(found[i].getHits().at(0).getSequence().toString(), labelled[i].toString()) }
  TEST_EQUAL(Search({{"decoys", "ignore"}}).psms(run(labelled), db).size(), 0)
  for (const std::string kind : {"modifications:variable", "modifications:fixed"})
  {
    const std::string message = refused<VerSEAlgorithm>({{kind, vector<std::string>{"OtherLabel (K)"}}});
    TEST_TRUE(contains(message, "InvalidParameter") && contains(message, "OtherLabel (K)"))
  }
}
END_SECTION

START_SECTION(([EXTRA] a minimum may be equal to its maximum, but not larger))
{
  VerSETest::Cases cases;
  for (const auto& [min, max, value] : vector<tuple<std::string, std::string, int>>{
         {"precursor:min_charge", "precursor:max_charge", 3},
         {"precursor:isotope_error_min", "precursor:isotope_error_max", 1},
         {"peptide:min_size", "peptide:max_size", 12},
         {"peptide:min_mass", "peptide:max_mass", 900},
         {"fragment:min_mz", "fragment:max_mz", 500}})
  {
    const Values equal{{min, value}, {max, value}}, larger{{min, value + 1}, {max, value}};
    cases.check(min + ", index", refused<FragmentIndex>(equal), "");
    cases.check(min + ", search", refused<VerSEAlgorithm>(equal), "");
    cases.check(min + " larger, index", contains(refused<FragmentIndex>(larger), "InvalidParameter: " + min + " ("), true);
    cases.check(min + " larger, search", contains(refused<VerSEAlgorithm>(larger), "InvalidParameter: " + min + " ("), true);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] the precursor window must be finite and wider than zero, on both sides and in both units))
{
  VerSETest::Cases cases;
  const std::string lower = "precursor:mass_tolerance_lower", upper = "precursor:mass_tolerance_upper", unit = "precursor:mass_tolerance_unit";
  const auto check = [&cases](const std::string& name, const Values& values, const std::string& message)
  {
    for (const std::string& answer : {refused<FragmentIndex>(values), refused<VerSEAlgorithm>(values)})
    {
      cases.check(name, message.empty() ? answer.empty() : contains(answer, "InvalidParameter: ") && contains(answer, message), true);
    }
  };
  for (const std::string in : {"ppm", "Da"})
  {
    for (const auto& [side, other] : {pair(lower, upper), pair(upper, lower)})
    {
      for (const double value : {nan_value, infinite}) { check(side + " " + std::to_string(value) + " " + in, {{side, value}, {unit, in}}, "must be finite"); }
      for (const double value : {-infinite, -1.0}) { check(side + " " + std::to_string(value) + " " + in, {{side, value}, {unit, in}}, "'" + side + "'"); }
      check(side + " 0 " + in, {{side, 0.0}, {other, 1.0}, {unit, in}}, "");
    }
    check("both 0 " + in, {{lower, 0.0}, {upper, 0.0}, {unit, in}}, "zero width");
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] a value at the limit of its parameter is accepted, one a step outside is refused))
{
  VerSETest::Cases cases;
  const Param of_index = FragmentIndex().getParameters();
  for (const auto& [name, limit, outside] : vector<tuple<std::string, ParamValue, ParamValue>>{
         // of the index as well, whose entries hold them in fields of a few bits
         {"precursor:min_charge", 1, 0},
         {"precursor:max_charge", 20, 21},
         {"precursor:isotope_error_min", -5, -6},
         {"precursor:isotope_error_max", 5, 6},
         {"fragment:max_charge", 1, 0},
         {"fragment:max_charge", 10, 11},
         {"fragment:min_matched_ions", 0, -1},
         {"fragment:min_matched_ions", 1000, 1001},
         {"fragment:min_ion_index", 0, -1},
         {"modifications:variable_max_per_peptide", 0, -1},
         {"modifications:variable_max_per_peptide", 5, 6},
         {"peptide:missed_cleavages", 0, -1},
         {"report:top_hits", 1, 0},
         {"report:top_hits", 100, 101},
         {"scoring:max_candidates_per_spectrum", 1, 0},
         // of the search alone
         {"database:mass_bin_width", 16, 15},
         {"database:mass_bin_width", 512, 513},
         {"database:chunk_size", 0, -1},
         {"fragment:deisotope_min_peaks", 2, 1},
         {"fragment:deisotope_min_peaks", 10, 11},
         {"peaks:keep_n", 0, -1},
         {"peaks:window_top", 1, 0},
         {"scoring:mass_error_sd", 1e-6, 0.9e-6},
         {"calibration:min_psms", 1, 0},
         {"calibration:subset_ratio", 0.01, 0.009},
         {"calibration:subset_ratio", 1.0, 1.001},
         {"calibration:sigma_factor", 1.0, 0.99},
         {"calibration:recalibrate_rt_chunks", 1, 0},
         {"chimeric:max_coisolated", 1, 0},
         {"chimeric:top_hits", 1, 0},
         {"FDR:PSM", 0.0, -0.01},
         {"FDR:PSM", 1.0, 1.01},
         {"FDR:protein", 1.0, 1.01}})
  {
    const std::string named = name + " = " + limit.toString();
    cases.check(named, refused<VerSEAlgorithm>({{name, limit}}), "");
    const std::string message = refused<VerSEAlgorithm>({{name, outside}});
    cases.check(named + ", a step outside", contains(message, "InvalidParameter: ") && contains(message, "'" + name + "'"), true);
    if (of_index.exists(name))
    {
      cases.check(named + ", index", refused<FragmentIndex>({{name, limit}}), "");
      cases.check(named + ", index, a step outside", contains(refused<FragmentIndex>({{name, outside}}), "'" + name + "'"), true);
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] options that need another one, or a number, are refused without it))
{
  VerSETest::Cases cases;
  const vector<std::string> nothing, all{"ALL"}, fragments{Constants::UserParam::FRAGMENT_ANNOTATION_USERPARAM};
  const Values pooled{{"FDR:PSM_scope", "pooled"}, {"rescore", "true"}, {"decoys", "auto"}};
  const std::string needs = "IllegalArgument: FDR:PSM_scope pooled requires";
  struct Case { std::string name; Values base, more; std::string message; };
  for (const Case& c : vector<Case>{
         {"mass_error_sd NaN", {}, {{"scoring:mass_error_sd", nan_value}}, "InvalidParameter: scoring:mass_error_sd must be finite"},
         {"mass_error_sd infinite", {}, {{"scoring:mass_error_sd", infinite}}, "InvalidParameter: scoring:mass_error_sd must be finite"},
         {"mass_error_sd NaN, not used", {}, {{"scoring:mass_error_sd", nan_value}, {"scoring:method", "hyperscore"}}, ""},
         {"PeptDeep without annotation", {}, {{"peptdeep:enable", "true"}, {"annotate:PSM", nothing}}, "InvalidParameter: peptdeep:enable needs the fragment annotation"},
         {"PeptDeep with all annotations", {}, {{"peptdeep:enable", "true"}, {"annotate:PSM", all}}, ""},
         {"PeptDeep with the fragments", {}, {{"peptdeep:enable", "true"}, {"annotate:PSM", fragments}}, ""},
         {"pooled", pooled, {}, ""},
         {"pooled, reused models", pooled, {{"rescore_reuse:mode", "joint"}}, needs},
         {"pooled, no rescoring", pooled, {{"rescore", "false"}}, needs},
         {"pooled, RESET", pooled, {{"rescore_method", "reset"}}, needs},
         {"pooled, no decoys", pooled, {{"decoys", "ignore"}}, needs},
         {"pooled, open search", pooled, {{"precursor:mass_tolerance_lower", 100.0}, {"precursor:mass_tolerance_upper", 500.0}, {"precursor:mass_tolerance_unit", "Da"}}, needs}})
  {
    Values values = c.more;
    values.insert(c.base.begin(), c.base.end());
    const std::string answer = refused<VerSEAlgorithm>(values);
    cases.check(c.name, c.message.empty() ? answer : answer.substr(0, c.message.size()), c.message);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] what auto stands for depends on the fragment tolerance, up to 0.1 Da or 100 ppm, and an explicit value on nothing))
{
  VerSETest::Cases cases;
  const auto resolved = [](const double tolerance, const std::string& unit, const Values& more)
  {
    Values values{{"fragment:mass_tolerance", tolerance}, {"fragment:mass_tolerance_unit", unit}};
    values.insert(more.begin(), more.end());
    const Search search(values);
    return std::string(search.query_raw_spectrum_ ? "raw" : "processed") + (search.scoring_multiple_charges_ ? ", multiple" : ", single")
           + (search.mass_accuracy_score_ ? ", mass_accuracy" : ", hyperscore");
  };
  // the spectrum that is queried (the default: the filtered peaks, whatever the tolerance), the charges and the score
  cases.check("20 ppm, the defaults", resolved(20.0, "ppm", {}), "processed, single, mass_accuracy");
  cases.check("0.1 Da, the defaults", resolved(0.1, "Da", {}), "processed, single, hyperscore");
  const Values automatic{{"fragment:query_spectrum", "auto"}};
  cases.check("0.1 Da", resolved(0.1, "Da", automatic), "raw, single, hyperscore");
  cases.check("0.1001 Da", resolved(0.1001, "Da", automatic), "processed, multiple, hyperscore");
  cases.check("20 ppm", resolved(20.0, "ppm", automatic), "raw, single, mass_accuracy");
  cases.check("100 ppm", resolved(100.0, "ppm", automatic), "raw, single, mass_accuracy");
  cases.check("100.1 ppm", resolved(100.1, "ppm", automatic), "processed, multiple, hyperscore");
  cases.check("not deisotoped", resolved(20.0, "ppm", {{"fragment:query_spectrum", "auto"}, {"fragment:deisotope", "false"}}), "raw, multiple, mass_accuracy");
  const Values other{{"fragment:query_spectrum", "processed"}, {"scoring:fragment_charges", "multiple"}, {"scoring:method", "hyperscore"}};
  cases.check("20 ppm, explicit", resolved(20.0, "ppm", other), "processed, multiple, hyperscore");
  const Values wide{{"fragment:query_spectrum", "raw"}, {"scoring:fragment_charges", "single"}, {"scoring:method", "mass_accuracy"}};
  cases.check("0.5 Da, explicit", resolved(0.5, "Da", wide), "raw, single, mass_accuracy");
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] an option that does not apply to a search changes nothing))
{
  const vector<AASequence> sequences = VerSETest::peptides(60, 62);
  NEW_TMP_FILE_EXT(const std::string file, ".mzML")
  NEW_TMP_FILE_EXT(const std::string db, ".fasta")
  FileHandler().storeExperiment(file, run(sequences, 5.0), {FileTypes::MZML});
  FASTAFile().store(db, VerSETest::database(sequences)); // 3 proteins
  // the PSMs and the proteins with their scores
  const auto results = [&](const Search& search)
  {
    VerSEAlgorithm::SearchResult result = search.searchWithModificationAnalysis(file, db, "");
    for (PeptideIdentification& psm : result.peptide_ids) { psm.setIdentifier(""); }
    return pair(result.peptide_ids, result.protein_ids.at(0).getHits());
  };
  // (chimeric:enabled with a database in parts: VerSECalibration_test)
  VerSETest::Cases cases;
  struct Case { std::string name; Values values, ignored; };
  const Values open{{"precursor:mass_tolerance_lower", 100.0}, {"precursor:mass_tolerance_upper", 500.0}, {"precursor:mass_tolerance_unit", "Da"}, {"decoys", "ignore"}};
  for (const Case& c : vector<Case>{
         {"the calibration in an open search", open, {{"calibration:enabled", "true"}, {"calibration:min_psms", 10}, {"calibration:recalibrate", "offset"}}},
         {"the decoy parity report with parts", {{"database:chunk_size", 2}, {"decoys", "generate"}}, {{"decoy_parity_report", "true"}}},
         {"the protein FDR without decoys", {{"decoys", "ignore"}}, {{"FDR:protein", 0.01}}},
         {"the PSM FDR without decoys", {{"decoys", "ignore"}}, {{"FDR:PSM", 0.01}}}})
  {
    Values both = c.values;
    both.insert(c.ignored.begin(), c.ignored.end());
    const Search search(both);
    const auto expected = results(Search(c.values)), found = results(search);
    cases.check(c.name + ": PSMs", expected.first.size() >= 55 && expected.second.size() >= 3, true);
    cases.check(c.name, found == expected, true);
    cases.check(c.name + ": calibrated", search.last_calibration_result_.success, false);
  }
  cases.check("rescore_reuse with RESET", Search({{"rescore_method", "reset"}, {"rescore_reuse:mode", "joint"}}).reuse_mode_, "per_file");
  cases.check("rescore_reuse without RESET", Search({{"rescore_reuse:mode", "joint"}}).reuse_mode_, "joint");
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

// ---- database ----

START_SECTION(([EXTRA] decoys of a database are used from one decoy for two targets to two for one, and a marker inside an accession is none))
{
  const auto of = [](const Size targets, const Size decoys)
  {
    Database db = VerSETest::proteins(targets + decoys, 30, 63);
    for (Size i = 0; i < decoys; ++i) { db[i].identifier = "DECOY_" + db[i].identifier; }
    return db;
  };
  VerSETest::Cases cases;
  const Search search({{"decoys", "auto"}});
  for (const auto& [decoys, used] : vector<pair<Size, bool>>{{49, false}, {50, true}, {200, true}, {201, false}})
  {
    const std::string name = std::to_string(decoys) + " decoys for 100 targets";
    const Database db = of(100, decoys);
    Search::DecoyStrategy_ strategy;
    const std::string message = thrown([&]() { strategy = search.resolveDecoyStrategy_(db); });
    cases.check(name, message.empty(), used);
    if (used) { cases.check(name + ": used", strategy.have_decoys && !strategy.generate && !strategy.strip_existing && strategy.decoy_string == "DECOY_", true); }
    else { cases.check(name + ": message", contains(message, "InvalidParameter: decoys=auto: the protein database has " + std::to_string(decoys) + " decoy protein(s)"), true); }
  }
  Database inside = of(3, 0);
  inside[0].identifier = "sp|DECOY_1|X";
  inside[1].identifier = "P1_DECOY_X";
  Size targets = 0, decoys = 0;
  for (const FASTAFile::FASTAEntry& entry : search.searched(inside)) { ++(entry.identifier.compare(0, 6, "DECOY_") == 0 ? decoys : targets); }
  cases.check("a marker inside: targets", targets, 3);
  cases.check("a marker inside: decoys", decoys, 3);

  // decoys that are generated need a prefix, those of the database do not
  for (const std::string mode : {"auto", "generate"})
  {
    const Search no_prefix({{"decoys", mode}, {"decoy_prefix", ""}});
    cases.check(mode + ", no prefix", contains(thrown([&]() { no_prefix.searched(of(5, 0)); }), "InvalidParameter: decoy_prefix must be non-empty"), true);
  }
  cases.check("no prefix, decoys there", Search({{"decoys", "auto"}, {"decoy_prefix", ""}}).searched(of(5, 5)).size(), 10);
  cases.check("no prefix, no decoys", Search({{"decoys", "ignore"}, {"decoy_prefix", ""}}).searched(of(5, 5)).size(), 5);
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] the decoys are made by their rule, the same ones and in the same order with any number of threads))
{
  // by hand (Trypsin): the residues of a tryptic peptide before its last one reversed, the last peptide of a protein whole, an initial M
  // in its place if it can be clipped; keep_termini: the residues of every peptide reversed between the first and the last one, but
  // every K, R and P in its place
  VerSETest::Cases cases;
  for (const auto& [method, clip, sequence, decoy] : vector<tuple<std::string, std::string, std::string, std::string>>{
         {"reverse", "true", "MPEPTIDEKAARLLGK", "MEDITPEPKAARKGLL"},
         {"reverse", "false", "MPEPTIDEKAARLLGK", "EDITPEPMKAARKGLL"},
         {"keep_termini", "true", "MPEPTIDEKAARLLGK", "MPEPDITEKAARLGLK"}})
  {
    const Database made = Search({{"decoys", "generate"}, {"decoy_method", method}, {"peptide:clip_nterm_methionine", clip}}).searched({{"P", "", sequence}});
    ABORT_IF(made.size() != 2)
    cases.check(method + ", clip " + clip, made[made[0].identifier == "P" ? 1 : 0].sequence, decoy);
  }

  // From 256 entries of plain letters on the decoys are made in parallel: they are those of the halves, and the shuffled database is
  // that of one thread
  for (const std::string method : {"reverse", "keep_termini"})
  {
    const Search search({{"decoys", "generate"}, {"decoy_method", method}});
    for (const bool plain : {true, false})
    {
      Database all = VerSETest::proteins(257, 150, 64);
      if (!plain) { all[100].sequence[70] = '*'; }
      map<std::string, std::string> expected;
      for (const auto& [from, to] : {pair(0, 129), pair(129, 257)})
      {
        for (const FASTAFile::FASTAEntry& entry : search.searched(Database(all.begin() + from, all.begin() + to))) { expected[entry.identifier] = entry.sequence; }
      }
      cases.check(method + ": entries of the halves", expected.size(), 2 * 257);
      for (const int n : {255, 256, 257})
      {
        const std::string name = method + (plain ? ", " : ", a stop codon, ") + std::to_string(n) + " entries, ";
        const Database db(all.begin(), all.begin() + n);
        Database first;
        for (const int threads : {1, 2, 6})
        {
          const VerSETest::ScopedThreads scope(threads);
          const Database made = search.searched(db);
          Size wrong = 0;
          for (const FASTAFile::FASTAEntry& entry : made) { wrong += expected.at(entry.identifier) != entry.sequence; }
          cases.check(name + std::to_string(threads) + " threads: size", made.size(), Size(2 * n));
          cases.check(name + std::to_string(threads) + " threads: wrong", wrong, 0);
          if (threads == 1) { first = made; }
          cases.check(name + std::to_string(threads) + " threads: as with one", made == first, true);
        }
      }
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] decoy_parity_report gives the FNV-1a hash of the decoys in the order of their targets))
{
  // The decoys by hand (see the section before), their hash computed by a script
  const FASTAFile::FASTAEntry p1{"P1", "", "MPEPTIDEKAARLLGK"}, p2{"P2", "", "SEGALK"};
  VerSETest::Cases cases;
  for (const auto& [name, method, db, hash] : vector<tuple<std::string, std::string, Database, std::string>>{
         {"no entry", "reverse", {}, "cbf29ce484222325"},
         {"one entry", "reverse", {p1}, "b6b096e1e227e1ca"},
         {"two entries", "reverse", {p1, p2}, "20ed5eb9a03ebf3d"},
         {"two entries in the other order", "reverse", {p2, p1}, "455427df7812d309"},
         {"one entry, keep_termini", "keep_termini", {p1}, "ddeb6adb983c151c"}})
  {
    std::ostringstream log;
    getGlobalLogInfo().insert(log);
    Search({{"decoys", "generate"}, {"decoy_method", method}, {"decoy_parity_report", "true"}}).searched(db);
    getGlobalLogInfo().remove(log);
    const std::string before = "FNV-1a 64 of the decoy sequences in target order ";
    const size_t at = log.str().find(before);
    cases.check(name, at == std::string::npos ? "no report" : log.str().substr(at + before.size(), 16), hash);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] a database of no and of one entry))
{
  const vector<AASequence> sequences = VerSETest::peptides(20, 65);
  const Database one = VerSETest::database(sequences);
  const PeakMap spectra = run(sequences);
  VerSETest::Cases cases;
  for (const std::string decoys : {"auto", "generate", "ignore"})
  {
    Search search({{"decoys", decoys}});
    vector<ProteinIdentification> proteins;
    PeptideIdentificationList psms;
    PeakMap searched = spectra;
    cases.check(decoys + ", no entry", search.search(searched, Database{}, proteins, psms) == VerSEAlgorithm::ExitCodes::INPUT_FILE_EMPTY, true);
    cases.check(decoys + ", no entry: PSMs", psms.size(), 0);

    psms = search.psms(spectra, one);
    Size right = 0;
    for (const PeptideIdentification& psm : psms)
    {
      right += psm.getHits().at(0).getSequence() == sequences[Size(psm.getRT())];
    }
    cases.check(decoys + ", one entry", psms.size(), 20);
    cases.check(decoys + ", one entry: its peptides", right, 20);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

// ---- spectra ----

START_SECTION(([EXTRA] preprocessSpectra_: spectra of no, one and two peaks))
{
  // The peaks before the deisotoping and the filters, those searched at a high resolution (0.02 Da) and at a low one (0.5 Da). There the
  // last window of a spectrum keeps 20 peaks times its width / 100 Th, none of a single peak.
  VerSETest::Cases cases;
  struct Case { std::string name; Peaks peaks; std::string before, high, low; };
  for (const Case& c : vector<Case>{
         {"no peak", {}, "", "", ""},
         {"one", {{300, 5}}, "300 1", "300 1", ""},
         {"one without intensity", {{300, 0}}, "", "", ""},
         {"two, one without intensity", {{300, 5}, {400, 0}}, "300 1", "300 1", ""},
         {"two, 50 Th apart", {{300, 5}, {350, 10}}, "300 0.5, 350 1", "300 0.5, 350 1", "300 0.5, 350 1"},
         {"two, 150 Th apart", {{300, 5}, {450, 10}}, "300 0.5, 450 1", "300 0.5, 450 1", "300 0.5"},
         {"two of one m/z", {{300, 5}, {300, 10}}, "300 0.5, 300 1", "300 0.5, 300 1", ""},
         {"an ion and its isotope", {{300, 10}, {301.00335, 5}}, "300 1, 301.003 0.5", "300 1.5", ""},
         {"an ion of charge 2 and its isotope", {{300, 10}, {300.501677, 5}}, "300 1, 300.502 0.5", "598.993 1.5", ""}})
  {
    for (const bool high : {true, false})
    {
      Settings settings;
      settings.tolerance = high ? 0.02 : 0.5;
      const Prepared p = prepared(spectrumOf(c.peaks), settings);
      const std::string name = c.name + (high ? ", high resolution" : ", low resolution");
      cases.check(name, text(p.spectra[0]), high ? c.high : c.low);
      cases.check(name + ": before", text(p.query[0]), c.before);
      cases.check(name + ": after the deisotoping", text(p.evidence[0]), high ? c.high : c.before);
      cases.check(name + ": ion priors", p.ions.peaks(0), p.evidence[0].size());
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] preprocessSpectra_: the filters at the borders of the windows and at the numbers of peaks they keep))
{
  VerSETest::Cases cases;
  const Settings high{0.02, false, false, 0, 20}, low{0.5, false, false, 0, 20};
  const auto with = [](Settings settings, const int keep_n, const int window_top) { settings.keep_n = keep_n; settings.window_top = window_top; return settings; };
  struct Case { std::string name; Peaks peaks; Settings settings; std::string kept; };
  for (const Case& c : vector<Case>{
         {"a peak 100 Th after the first starts a window", {{100, 9}, {150, 5}, {200, 3}}, with(high, 0, 1), "100, 200"},
         {"a peak just below 100 Th does not", {{100, 9}, {150, 5}, {199.999, 3}}, with(high, 0, 1), "100"},
         {"window_top peaks", {{100, 3}, {110, 2}, {120, 1}}, with(high, 0, 3), "100, 110, 120"},
         {"one more than window_top", {{100, 1}, {110, 3}, {120, 2}}, with(high, 0, 2), "110, 120"},
         {"equal intensities", {{100, 1}, {110, 1}, {120, 1}}, with(high, 0, 2), "100, 110"},
         {"low resolution, a peak 100 Th after the first", {{100, 9}, {150, 5}, {200, 3}, {299, 2}}, with(low, 0, 1), "100, 200"},
         {"low resolution, just below 100 Th", {{100, 9}, {150, 5}, {199.999, 3}}, with(low, 0, 1), "100"},
         {"low resolution, a last window of 10 Th", {{100, 5}, {105, 7}, {110, 9}}, with(low, 0, 20), "105, 110"},
         {"keep_n above the number of peaks", {{100, 1}, {110, 2}, {120, 3}}, with(high, 4, 20), "100, 110, 120"},
         {"keep_n the number of peaks", {{100, 1}, {110, 2}, {120, 3}}, with(high, 3, 20), "100, 110, 120"},
         {"keep_n one less", {{100, 1}, {110, 3}, {120, 2}}, with(high, 2, 20), "110, 120"},
         {"keep_n 1", {{100, 1}, {110, 3}, {120, 2}}, with(high, 1, 20), "110"}})
  {
    cases.check(c.name, text(prepared(spectrumOf(c.peaks), c.settings).spectra[0], false), c.kept);
  }

  // peaks:keep_n 0: 400 peaks at a high resolution, 400 * sqrt(0.02 Da / tolerance) at a low one, but 60 at least (ppm: at m/z 500)
  const MSSpectrum many = manyPeaks(500, 3.0, 66);
  for (const auto& [tolerance, ppm, expected] : vector<tuple<double, bool, Size>>{
         {0.02, false, 400}, {0.1, false, 400}, {0.1001, false, 179}, {0.5, false, 80}, {0.889, false, 60}, {3.0, false, 60},
         {100.0, true, 400}, {100.1, true, 253}, {1000.0, true, 80}})
  {
    const std::string name = std::to_string(tolerance) + (ppm ? " ppm" : " Da");
    const MSSpectrum kept = prepared(many, {tolerance, ppm, false, 0, 1000}).spectra[0];
    float least = 1.0f;
    for (const Peak1D& peak : kept) { least = std::min(least, peak.getIntensity()); }
    cases.check(name + ": peaks", kept.size(), expected);
    cases.check(name + ": the most intense ones", least == float((501.0 - double(expected)) / 500.0), true);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] preprocessSpectra_: data arrays do not change the peaks and stay with them, and no list keeps storage it does not need))
{
  VerSETest::Cases cases;
  MSSpectrum plain = manyPeaks(300, 2.5, 67);
  for (Size i = 0; i < 300; i += 7) { plain.emplace_back(plain[i].getMZ() + Constants::C13C12_MASSDIFF_U / (i % 2 + 1), plain[i].getIntensity() * 0.5f); }
  plain.sortByPosition();
  MSSpectrum arrays = plain;
  arrays.getFloatDataArrays().resize(1);
  arrays.getStringDataArrays().resize(1);
  arrays.getIntegerDataArrays().resize(1);
  for (Size i = 0; i < arrays.size(); ++i)
  {
    arrays.getFloatDataArrays()[0].push_back(float(arrays[i].getMZ()));
    arrays.getStringDataArrays()[0].push_back(std::to_string(i));
    arrays.getIntegerDataArrays()[0].push_back(Int(i));
  }
  const auto same_peaks = [](const MSSpectrum& a, const MSSpectrum& b) { return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin()); };
  for (const double tolerance : {0.02, 0.5})
  {
    for (const bool deisotope : {true, false})
    {
      const std::string name = std::to_string(tolerance) + " Da" + (deisotope ? ", deisotoped" : "");
      const Settings settings{tolerance, false, deisotope, 0, 20};
      const Prepared without = prepared(plain, settings);
      Prepared with = prepared(arrays, settings);
      const MSSpectrum& kept = with.spectra[0];
      cases.check(name + ": peaks", !kept.empty() && kept.size() < plain.size() && same_peaks(kept, without.spectra[0]), true);
      cases.check(name + ": peaks before", same_peaks(with.query[0], without.query[0]), true);
      cases.check(name + ": peaks before the filters", same_peaks(with.evidence[0], without.evidence[0]), true);
      const auto& floats = kept.getFloatDataArrays().at(0);
      const auto& strings = kept.getStringDataArrays().at(0);
      const auto& integers = kept.getIntegerDataArrays().at(0);
      ABORT_IF(floats.size() != kept.size() || strings.size() != kept.size() || integers.size() != kept.size())
      Size wrong = 0;
      for (Size i = 0; i < kept.size(); ++i)
      {
        const Size from = Size(integers[i]);
        // (a deisotoped peak of charge 2 has another m/z)
        wrong += strings[i] != std::to_string(from) || floats[i] != float(plain[from].getMZ()) || (!deisotope && plain[from].getMZ() != kept[i].getMZ());
      }
      cases.check(name + ": entries of another peak", wrong, 0);

      // five bytes per peak for the ion priors, and no more than their peaks in the others
      cases.check(name + ": bytes of the ion priors", with.ions.memoryUsage() - with.evidence[0].size() * 5, sizeof(std::vector<float>) + sizeof(std::vector<std::uint8_t>));
      for (PeakMap* const spectra : {&with.spectra, &with.evidence, &with.query})
      {
        vector<Peak1D> peaks;
        spectra->getSpectra()[0].swap(peaks);
        cases.check(name + ": storage", peaks.capacity(), peaks.size());
      }
      cases.check(name + ": storage of the numbers", floats.capacity(), floats.size());
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

#if defined(__GNUC__)
START_SECTION(([EXTRA] global peak selection orders equal masses by intensity and keeps the earliest tied peaks))
{
  using namespace OpenMS::Internal;
  std::vector<Peak1D> peaks(7);
  const float intensity[] = {2, 6, 8, 8, 8, 4, 1};
  for (Size i = 0; i < peaks.size(); ++i)
  {
    peaks[i].setMZ(i < 4 ? 200.0 : 320.0);
    peaks[i].setIntensity(intensity[i]);
  }
  PeakPreparationRules rules;
  rules.window_top = 6;
  rules.normalize = false;
  rules.max_charge = 1;
  for (const PeakKernel kernel : {PeakKernel::NATIVE, PeakKernel::BASELINE})
  {
    PreparedPeaks result;
    for (const auto& expected : std::vector<std::vector<UInt32>>{{2, 3, 1, 0, 4, 5}, {2, 3, 1, 4}, {2, 3}, {}})
    {
      rules.keep_n = expected.size();
      const bool ready = preparePeaks(peaks.data(), peaks.size(), rules, result, kernel);
      ABORT_IF(!ready)
      TEST_EQUAL(result.size, peaks.size())
      TEST_EQUAL(result.scored_size, expected.size())
      TEST_TRUE(std::vector<UInt32>(result.scored, result.scored + result.scored_size) == expected)
    }
  }
}
END_SECTION

START_SECTION(([EXTRA] native and baseline peak selection agree for ties and unsampled maxima))
{
  using namespace OpenMS::Internal;
  // With 512 peaks the rank and window samples are at multiples of 8 and 16.
  // Leave them faint to force the exact fallback. Repeated m/z values exercise tie ordering.
  std::vector<Peak1D> peaks(512);
  for (Size i = 0; i < peaks.size(); ++i)
  {
    peaks[i].setMZ(200.0 + double(i / 2) * 0.125);
    peaks[i].setIntensity(i % 8 == 0 ? 1.0f : float(2 + i % 7));
  }
  PeakPreparationRules rules;
  rules.window_top = 64;
  rules.keep_n = 41;
  PreparedPeaks ref;
  const bool ready = preparePeaks(peaks.data(), peaks.size(), rules, ref, PeakKernel::BASELINE);
  ABORT_IF(!ready)
  TEST_EQUAL(ref.scored_size, 41)
  const std::vector<UInt32> expected(ref.scored, ref.scored + ref.scored_size);
  const std::vector<std::uint8_t> bins(ref.rank_bin, ref.rank_bin + ref.size);
  std::vector<PeakKernel> options{PeakKernel::NATIVE};
#if defined(__x86_64__) || defined(__i386__)
  if (__builtin_cpu_supports("avx2")) options.push_back(PeakKernel::AVX2);
#endif
  for (const PeakKernel option : options)
  {
    PreparedPeaks got;
    const bool ok = preparePeaks(peaks.data(), peaks.size(), rules, got, option);
    ABORT_IF(!ok)
    TEST_TRUE(std::vector<UInt32>(got.scored, got.scored + got.scored_size) == expected)
    TEST_TRUE(std::vector<std::uint8_t>(got.rank_bin, got.rank_bin + got.size) == bins)
  }
}
END_SECTION
#endif

START_SECTION(([EXTRA] preprocessSpectra_: spectra are prepared on arrays as they are step by step))
{
  // A spectrum with a data array is prepared step by step: peaks, copies, lists and charges have to be the same to the last bit
  VerSETest::Cases cases;
  VerSETest::Random random(69);
  PeakMap plain;
  for (Size s = 0; s < 400; ++s)
  {
    // up to 600 peaks, half of them in isotope envelopes, with intensities of a few steps in each second spectrum
    const Size n = 1 + random.below(600), steps = s % 2 == 0 ? 1000000 : 1 + random.below(30);
    Peaks peaks;
    while (peaks.size() < n)
    {
      const double mz = 100.0 + 1e-6 * double(random.below(1500000000));
      const Size charge = 1 + random.below(4), isotopes = random.below(2) * random.below(5);
      double intensity = double(1 + random.below(steps));
      for (Size i = 0; i <= isotopes; ++i)
      {
        peaks.emplace_back(mz * (1.0 + 1e-6 * (double(random.below(41)) - 20.0)) + double(i) * Constants::C13C12_MASSDIFF_U / double(charge), float(intensity));
        intensity = std::max(1.0, std::floor(intensity * double(random.below(12)) / 10.0));
      }
    }
    MSSpectrum spectrum = spectrumOf(peaks);
    spectrum.sortByPosition();
    Precursor precursor;
    precursor.setMZ(200.0 + double(random.below(1000)));
    precursor.setCharge(Int(random.below(5)));
    spectrum.setPrecursors({precursor});
    plain.addSpectrum(spectrum);
  }
  PeakMap arrays = plain;
  for (MSSpectrum& spectrum : arrays)
  {
    spectrum.getIntegerDataArrays().resize(1);
    spectrum.getIntegerDataArrays()[0].assign(spectrum.size(), 0);
  }
  for (const auto& [tolerance, ppm] : vector<pair<double, bool>>{{20.0, true}, {5.0, true}, {0.02, false}})
  {
    for (const int keep_n : {0, 60})
    {
      for (const int window_top : {20, 3})
      {
        PeakMap spectra[2] = {plain, arrays}, evidence[2], query[2];
        FragmentIonLikelihoodModel::PeakLists ions[2];
        Search::PeakCharges_ charges[2];
        for (const int i : {0, 1})
        {
          Search::preprocessSpectra_(spectra[i], tolerance, ppm, true, Size(keep_n), window_top, "auto", Search::DeisotopingSettings_{2, true, true}, &ions[i], false,
                                     &evidence[i], &query[i], &charges[i]);
        }
        const std::string name = std::to_string(tolerance) + (ppm ? " ppm, " : " Da, ") + std::to_string(keep_n) + " peaks, " + std::to_string(window_top) + " per window";
        Size wrong_peaks = 0, wrong_copies = 0, wrong_ions = 0, kept = 0;
        const auto differ = [](const MSSpectrum& a, const MSSpectrum& b) { return !std::equal(a.begin(), a.end(), b.begin(), b.end()); };
        for (Size s = 0; s < plain.size(); ++s)
        {
          kept += spectra[0][s].size();
          wrong_peaks += differ(spectra[0][s], spectra[1][s]);
          wrong_copies += differ(evidence[0][s], evidence[1][s]) || differ(query[0][s], query[1][s]);
          bool same = ions[0].peaks(s) == ions[1].peaks(s);
          for (Size i = 0; same && i < ions[0].peaks(s); ++i) { same = ions[0].mz(s, i) == ions[1].mz(s, i) && ions[0].rankBin(s, i) == ions[1].rankBin(s, i); }
          wrong_ions += !same;
        }
        cases.check(name + ": spectra with peaks", kept > plain.size(), true);
        cases.check(name + ": other peaks", wrong_peaks, 0);
        cases.check(name + ": other copies", wrong_copies, 0);
        cases.check(name + ": other lists for the ion priors", wrong_ions, 0);
        cases.check(name + ": charges", charges[0].searched == charges[1].searched && charges[0].deisotoped == charges[1].deisotoped, true);
      }
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] preprocessSpectra_: a peak of infinite intensity counts as none and leaves the others as they are))
{
  VerSETest::Cases cases;
  for (const double tolerance : {0.02, 0.5})
  {
    for (const vector<Size>& at : vector<vector<Size>>{{0}, {100}, {239}, {3, 100, 101}})
    {
      MSSpectrum with = manyPeaks(240, 2.0, 68), without = with;
      for (const Size i : at) { with[i].setIntensity(std::numeric_limits<float>::infinity()); }
      for (Size n = at.size(); n > 0; --n) { without.erase(without.begin() + at[n - 1]); }
      const std::string name = std::to_string(tolerance) + " Da, " + std::to_string(at.size()) + " from peak " + std::to_string(at[0]) + " on";
      const Prepared p = prepared(with, {tolerance, false, false, 0, 10}), expected = prepared(without, {tolerance, false, false, 0, 10});
      for (const PeakMap* const spectra : {&p.spectra, &p.evidence, &p.query})
      {
        cases.check(name + ": no number", std::any_of((*spectra)[0].begin(), (*spectra)[0].end(), [](const Peak1D& peak) { return !std::isfinite(peak.getIntensity()); }), false);
      }
      cases.check(name + ": peaks", text(p.spectra[0], false), text(expected.spectra[0], false));
      Size wrong = 0;
      for (Size i = 0; i < p.ions.peaks(0); ++i) { wrong += p.ions.rankBin(0, i) != expected.ions.rankBin(0, i); }
      cases.check(name + ": other ranks", wrong, 0);
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] preprocessSpectra_: an exception of a spectrum on any thread reaches the caller))
{
  // A data array with fewer entries than peaks is refused when the peaks are filtered
  VerSETest::Cases cases;
  for (const int threads : {1, 4})
  {
    const VerSETest::ScopedThreads scope(threads);
    for (const vector<Size>& bad : vector<vector<Size>>{{}, {0}, {25}, {49}, {1, 13, 26, 40}})
    {
      PeakMap spectra;
      for (Size i = 0; i < 50; ++i) { spectra.addSpectrum(manyPeaks(100, 2.0, i)); }
      for (const Size i : bad)
      {
        spectra[i].getIntegerDataArrays().resize(1);
        spectra[i].getIntegerDataArrays()[0].assign(3, 7);
      }
      const std::string name = std::to_string(threads) + " threads, " + std::to_string(bad.size()) + " bad from " + std::to_string(bad.empty() ? 0 : bad[0]) + " on";
      const std::string message = thrown([&]() { prepared(spectra, {0.02, false, false, 0, 20}); });
      cases.check(name, contains(message, "IntegerDataArray[0] size (3) does not match spectrum size (100)"), !bad.empty());
      cases.check(name + ": none", message.empty(), bad.empty());
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] peaks that are not sorted are, spectra by their retention times too, and profile spectra give a warning))
{
  const MSSpectrum sorted = manyPeaks(200, 3.0, 69);
  MSSpectrum unsorted = sorted;
  std::reverse(unsorted.begin(), unsorted.end());
  std::swap(unsorted[3], unsorted[150]);
  for (const double tolerance : {0.02, 0.5})
  {
    const Prepared expected = prepared(sorted, {tolerance}), found = prepared(unsorted, {tolerance});
    TEST_TRUE(expected.spectra[0].size() > 50)
    TEST_TRUE(found.spectra[0] == expected.spectra[0])
    TEST_TRUE(found.evidence[0] == expected.evidence[0])
    TEST_TRUE(found.query[0] == expected.query[0])
  }

  // (the third one is a survey spectrum, which does not count)
  PeakMap spectra;
  for (Size i = 0; i < 4; ++i)
  {
    spectra.addSpectrum(sorted);
    spectra[i].setRT(10.0 - double(i));
    if (i == 2) { spectra[i].setMSLevel(1); }
    spectra[i].setType(i == 0 ? SpectrumSettings::SpectrumType::CENTROID : SpectrumSettings::SpectrumType::PROFILE);
  }
  const auto warnings = [](PeakMap run)
  {
    std::ostringstream log;
    getGlobalLogWarn().insert(log);
    Search().preprocessSearchedSpectra_(run, "a.mzML", nullptr, nullptr, nullptr, nullptr);
    getGlobalLogWarn().remove(log);
    const size_t from = log.str().find("[VerSE]"), to = log.str().find(" profile spectra"); // (a colour may come first)
    return (to == std::string::npos ? "none" : log.str().substr(from, to - from)) + ", " + std::to_string(int(run[0].getRT()));
  };
  TEST_STRING_EQUAL(warnings(spectra), "[VerSE] Warning: 2 of 3 MS2 spectra of 'a.mzML' are recorded as, 7")
  for (MSSpectrum& spectrum : spectra) { spectrum.setType(SpectrumSettings::SpectrumType::CENTROID); }
  TEST_STRING_EQUAL(warnings(spectra), "none, 7")
}
END_SECTION

/////////////////////////////////////////////////////////////
END_TEST
