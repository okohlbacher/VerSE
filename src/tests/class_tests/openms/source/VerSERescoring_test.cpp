// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer: Oliver Kohlbacher $
// $Authors: Oliver Kohlbacher $
// --------------------------------------------------------------------------

#include <OpenMS/CONCEPT/ClassTest.h>
#include <OpenMS/test_config.h>
#include <OpenMS/VerSESearches.h>

///////////////////////////////
#include <OpenMS/ANALYSIS/ID/VERSE/VerSEAlgorithm.h>
///////////////////////////////

#include <OpenMS/ANALYSIS/ID/Percolator.h>
#include <OpenMS/FORMAT/FASTAFile.h>
#include <OpenMS/FORMAT/PercolatorInfile.h>
#include <OpenMS/CONCEPT/Constants.h>
#include <OpenMS/DATASTRUCTURES/ListUtils.h>
#include <OpenMS/METADATA/MetaInfoInterface.h>
#include <OpenMS/METADATA/MetaInfoRegistry.h>
#include <OpenMS/SYSTEM/TempFiles.h>
#ifdef WITH_ONNX
  #include <OpenMS/ANALYSIS/ID/PeptDeepRescoring.h>
  #include <OpenMS/openms_data_path.h>
#endif

#include "../../../../openms/source/ANALYSIS/ID/VERSE/OmpRootThread.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace OpenMS;
using namespace OpenMS::VerSETest;
using namespace std;
using Internal::VerSEAlgorithmHelpers::OmpRootThread; // (a std::thread that ran OpenMP tasks must not end: libomp)

// The features of the PSMs of a search and their rescoring by Percolator: of a file on its own, with the models of other files, and of
// all files together

using Result = VerSEAlgorithm::MultiFileSearchResult;
using Files = vector<std::string>;

struct Algorithm : VerSEAlgorithm
{
  using VerSEAlgorithm::bestRescoredHitFirst_;
  using VerSEAlgorithm::CandidatePoolStats_;
  using VerSEAlgorithm::dropDecoyTwins_;
  using VerSEAlgorithm::PercolatorTraining;
  using VerSEAlgorithm::rescoreWithPercolator_;
  using VerSEAlgorithm::rescoreWithReuseModel_;
  using VerSEAlgorithm::ReuseRun_;
  using VerSEAlgorithm::trainReuseModel_;
  using VerSEAlgorithm::transferSample_;
};

// The PSMs of a run
struct Run
{
  vector<ProteinIdentification> proteins;
  PeptideIdentificationList psms;
};

static Run search(PeakMap spectra, const vector<FASTAFile::FASTAEntry>& db, const Values& values = {})
{
  VerSEAlgorithm algo;
  configure(algo, values);
  Run found;
  algo.search(spectra, db, found.proteins, found.psms);
  return found;
}

// What a search says
struct Said
{
  Result result;
  std::string warnings;
};

static Said search(const Files& files, const vector<FASTAFile::FASTAEntry>& db, const Values& values)
{
  VerSEAlgorithm algo;
  configure(algo, values);
  std::ostringstream log;
  getGlobalLogWarn().insert(log);
  Said said;
  try { said.result = algo.searchWithModificationAnalysis(files, db, vector<std::string>{}, "", false); }
  catch (...)
  {
    getGlobalLogWarn().remove(log);
    throw;
  }
  getGlobalLogWarn().remove(log);
  said.warnings = log.str();
  return said;
}

static bool isDecoy(const PeptideIdentification& psm) { return !psm.getHits().empty() && psm.getHits()[0].isDecoy(); }

// The first @p targets target PSMs and @p decoys decoy PSMs of @p run
static Run part(const Run& run, Size targets, Size decoys)
{
  Run some;
  some.proteins = run.proteins;
  for (const PeptideIdentification& psm : run.psms)
  {
    Size& left = isDecoy(psm) ? decoys : targets;
    if (left == 0) { continue; }
    --left;
    some.psms.push_back(psm);
  }
  return some;
}

// The names of the meta values of the first hit
static std::string names(const Run& run)
{
  vector<std::string> keys;
  if (!run.psms.empty() && !run.psms[0].getHits().empty()) { run.psms[0].getHits()[0].getKeys(keys); }
  std::sort(keys.begin(), keys.end());
  return ListUtils::concatenate(keys, " ");
}

// How a file of several was rescored: "alone", "by the model of n", "all n together", by a reused model ("joint", "static", "own",
// "trained" on the file as the reused one does not fit), "pooled", or "not: " and the reason
static std::string way(const VerSEAlgorithm::PercolatorRescoring& outcome)
{
  const auto number = [&](const std::string& before) { return outcome.warning.substr(outcome.warning.find(before) + before.size(), 1); };
  if (!outcome.applied) { return "not: " + outcome.skipped_reason; }
  if (outcome.warning.starts_with("Percolator could not rescore this input on its own")) { return "by the model of " + number(" trained on the PSMs of the "); }
  if (outcome.warning.starts_with("Percolator could not rescore any input on its own")) { return "all " + number("All ") + " together"; }
  const std::string word = outcome.model.substr(0, outcome.model.find(' '));
  return word.empty() ? "alone" : word == "Pooled" ? "pooled" : word;
}

// Whether each numeric meta value of the hits is finite; the names of those that are not
static std::string notFinite(const PeptideIdentificationList& psms)
{
  std::set<std::string> bad;
  for (const PeptideIdentification& psm : psms)
  {
    for (const PeptideHit& hit : psm.getHits())
    {
      vector<std::string> keys;
      hit.getKeys(keys);
      for (const std::string& key : keys)
      {
        const DataValue& value = hit.getMetaValue(key);
        if (value.valueType() == DataValue::DOUBLE_VALUE && !std::isfinite(double(value))) { bad.insert(key); }
      }
      if (!std::isfinite(hit.getScore())) { bad.insert("score"); }
    }
  }
  return ListUtils::concatenate(vector<std::string>(bad.begin(), bad.end()), " ");
}

START_TEST(VerSERescoring, "$Id$")

const ScopedThreads threads_of_the_test(4);
// 2,789 spectra of a measured run, which Percolator can learn from. With as few as 2 matched ions, its poor spectra match decoys, too
const Values settings{{"modifications:fixed", vector<std::string>{"Carbamidomethyl (C)"}}, {"precursor:mass_tolerance_lower", 20.0}, {"precursor:mass_tolerance_upper", 20.0},
                      {"fragment:mass_tolerance", 10.0}, {"fragment:min_matched_ions", 2}};
const auto with = [&settings](const Values& more)
{
  Values all = more;
  all.insert(settings.begin(), settings.end());
  return all;
};
PeakMap spectra;
FileHandler().loadExperiment(OPENMS_GET_TEST_DATA_PATH("../../../topp/THIRDPARTY/DatabaseSuitability_in_spec.mzML"), spectra, {FileTypes::MZML});
for (Size i = 0; i < spectra.size(); ++i) { spectra[i].setRT(double(i)); } // (the file has none)
vector<FASTAFile::FASTAEntry> db;
FASTAFile().load(OPENMS_GET_TEST_DATA_PATH("../../../topp/THIRDPARTY/DatabaseSuitability_database.fasta"), db);
const Run searched = search(spectra, db, settings);

START_SECTION(([EXTRA] Percolator rescores a run with 100 PSMs and one decoy, and says why it does not rescore a smaller one))
{
  Cases cases;
  for (const auto& [targets, decoys, outcome] : vector<std::tuple<Size, Size, std::string>>{
         {69, 30, "Only 99 PSMs, Percolator rescoring needs at least 100."},
         {70, 30, "applied"},
         {100, 0, "No decoy PSMs for the target/decoy competition of Percolator."},
         {99, 1, "applied"}})
  {
    Run some = part(searched, targets, decoys);
    const Run before = some;
    const auto rescored = VerSEAlgorithm::rescoreWithPercolator(some.proteins, some.psms, 1);
    const std::string name = std::to_string(targets) + " targets, " + std::to_string(decoys) + " decoys";
    cases.check(name + ", PSMs", before.psms.size(), targets + decoys);
    cases.check(name, rescored.applied ? "applied" : rescored.skipped_reason.substr(0, outcome.size()), outcome);
    cases.check(name + ", unchanged", some.psms == before.psms, !rescored.applied);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] models for a run with other features: the run gets a model of its own))
{
  Algorithm algo;
  configure(algo, settings);
  Run a = part(searched, 300, 20), b = a;
  auto& parameters = b.proteins[0].getSearchParameters();
  parameters.setMetaValue("extra_features", parameters.getMetaValue("extra_features").toString() + ",one_more");
  for (PeptideIdentification& psm : b.psms) { for (PeptideHit& hit : psm.getHits()) { hit.setMetaValue("one_more", double(hit.getCharge())); } }

  const auto model = algo.trainReuseModel_({{0, &a.proteins, &a.psms}}, 1);
  Run fits = part(searched, 300, 20), own = b;
  const auto with_model = algo.rescoreWithReuseModel_(fits.proteins, fits.psms, 1, *model, false, 1, nullptr);
  TEST_STRING_EQUAL(way(with_model), "per_file") // (the name of the mode)
  TEST_TRUE(with_model.model.find("cross-fitted models trained on ") != std::string::npos)
  const auto on_its_own = algo.rescoreWithReuseModel_(b.proteins, b.psms, 1, *model, false, 1, nullptr);
  TEST_TRUE(on_its_own.applied)
  TEST_STRING_EQUAL(on_its_own.model, "trained on the file (its Percolator features differ from those of the models)")
  VerSEAlgorithm::rescoreWithPercolator(own.proteins, own.psms, 1);
  TEST_TRUE(b.psms == own.psms)
  TEST_FALSE(b.psms == fits.psms)
  TEST_STRING_EQUAL(b.proteins[0].getSearchParameters().getMetaValue("Percolator:rescore_reuse_model").toString(), on_its_own.model)

  Run small = part(searched, 60, 30), targets = part(searched, 200, 0);
  TEST_EXCEPTION_WITH_MESSAGE(Exception::MissingInformation, algo.trainReuseModel_({{0, &small.proteins, &small.psms}, {1, &targets.proteins, &targets.psms}}, 1),
                              "No run with at least 100 PSMs and decoy PSMs to train the models on.")
}
END_SECTION

START_SECTION(([EXTRA] two runs rescored at the same time get the scores they get alone, also with nested cross-validation))
{
  Cases cases;
  for (const int bins : {1, 2})
  {
    Param extra;
    extra.setValue("nested_xval_bins", bins);
    const auto rescore = [&](Run& some)
    {
      // (as the files of a search: with a section for what Percolator keeps for the process. Two calls without one must not overlap)
      StringList pin_names;
      PercolatorSerialSection section;
      section.enter = [&pin_names]() { for (const std::string& name : pin_names) { MetaInfoInterface::metaRegistry().registerName(name); } };
      section.leave = []() {};
      section.pin_names = &pin_names;
      return Algorithm::rescoreWithPercolator_(some.proteins, some.psms, 2, nullptr, Algorithm::PercolatorTraining(), extra, nullptr, &section).applied;
    };
    Run a = part(searched, 400, 30), b = part(searched, 250, 20);
    const Run a_before = a, b_before = b;
    const std::string name = std::to_string(bins) + " bin(s)";
    cases.check(name + ", a alone", rescore(a), true);
    cases.check(name + ", b alone", rescore(b), true);
    for (int round = 0; round < 5; ++round)
    {
      Run a2 = a_before, b2 = b_before;
      OmpRootThread other([&]() { rescore(b2); });
      rescore(a2);
      other.join();
      cases.check(name + ", a in round " + std::to_string(round), a2.psms == a.psms, true);
      cases.check(name + ", b in round " + std::to_string(round), b2.psms == b.psms, true);
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] rescore_method reset: the scores and the stem table are those of Percolator with the same options))
{
  const TempDir stem_directory;
  const std::string by_search = stem_directory.getPath() + "/run.reset_stems.tsv";
  std::string by_percolator;
  NEW_TMP_FILE_EXT(by_percolator, "_percolator.tsv")
  const Run rescored = search(spectra, db, with({{"rescore", "true"}, {"rescore_method", "reset"}, {"reset:salt", "12345"},
                                               {"reset:stem_table", stem_directory.getPath()}}));
  Run direct = search(spectra, db, with({{"report:top_hits", 2}})); // (what the rescoring gets: rescoring:top_hits)
  Algorithm::dropDecoyTwins_(direct.psms);
  Percolator percolator;
  Param p = percolator.getParameters();
  p.setValue("algorithm", "reset");
  p.setValue("reset:salt", "12345");
  p.setValue("reset:stem_table", by_percolator);
  percolator.setParameters(p);
  int lowest = 10, highest = 0;
  for (const PeptideIdentification& psm : direct.psms)
  {
    for (const PeptideHit& hit : psm.getHits())
    {
      lowest = std::min(lowest, hit.getCharge());
      highest = std::max(highest, hit.getCharge());
    }
  }
  percolator.rescorePSMs(direct.psms, PercolatorInfile::getFeatureSet(direct.proteins[0].getSearchParameters(), lowest, highest), VerSEAlgorithm::pinFeatureEnzyme("Trypsin", false), lowest, highest, "q-value", true);
  Size different = 0;
  const auto name_index = [](const std::string& name) { return MetaInfoInterface::metaRegistry().getIndex(name); };
  ABORT_IF(rescored.psms.size() != direct.psms.size() || direct.psms.size() < 500)
  for (Size i = 0; i < direct.psms.size(); ++i)
  {
    Algorithm::bestRescoredHitFirst_(direct.psms[i], name_index("MS:1001492"), name_index("MS:1001491"), name_index("MS:1001493")); // (of ties)
    const PeptideHit& a = rescored.psms[i].getHits()[0];
    const PeptideHit& b = direct.psms[i].getHits()[0];
    different += a.getScore() != b.getScore() || a.getMetaValue("MS:1001492") != b.getMetaValue("MS:1001492") || a.getSequence() != b.getSequence();
  }
  TEST_EQUAL(different, 0)
  const auto content = [](const std::string& name)
  {
    std::ifstream in(name);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  };
  TEST_TRUE(content(by_search).starts_with("# RESET stem table: salt 12345, "))
  TEST_TRUE(content(by_search).size() > 10000)
  TEST_TRUE(content(by_search) == content(by_percolator))
}
END_SECTION

Files files(5);
NEW_TMP_FILE_EXT(files[0], "_0.mzML")
NEW_TMP_FILE_EXT(files[1], "_1.mzML")
NEW_TMP_FILE_EXT(files[2], "_2.mzML")
NEW_TMP_FILE_EXT(files[3], "_3.mzML")
NEW_TMP_FILE_EXT(files[4], "_4.mzML")
{
  // the spectra first, first + step, ...; at most n
  const auto store = [&spectra](const std::string& name, Size first, Size step, Size n)
  {
    PeakMap some;
    for (Size i = first; i < spectra.size() && some.size() < n; i += step) { some.addSpectrum(spectra[i]); }
    FileHandler().storeExperiment(name, some, {FileTypes::MZML});
  };
  store(files[0], 0, 3, 200);           // too few PSMs for Percolator
  store(files[1], 0, 1, spectra.size());
  store(files[2], 1, 4, 170);           // too few
  store(files[3], 0, 2, spectra.size());
  MSSpectrum survey; // no spectrum to search
  survey.setMSLevel(1);
  survey.emplace_back(500.0, 1.0f);
  PeakMap empty;
  empty.addSpectrum(survey);
  FileHandler().storeExperiment(files[4], empty, {FileTypes::MZML});
}
const Size SMALL = 0, LARGE = 1, SMALL_2 = 2, LARGE_2 = 3, EMPTY = 4; // places in files

START_SECTION(([EXTRA] merged RESET results retain peptide q-values calculated per file))
{
  const Files inputs{files[LARGE], files[LARGE_2]};
  VerSEAlgorithm algo;
  configure(algo, with({{"rescore", "true"}, {"rescore_method", "reset"}, {"reset:salt", "12345"}, {"FDR:PSM", 0.0}}));
  auto result = algo.searchWithModificationAnalysis(inputs, db, {}, "", false);
  ABORT_IF(result.per_file.size() != inputs.size())
  const std::string reset_q = "RESET:peptide_q_value";
  const auto q_values = [&reset_q](const PeptideIdentificationList& ids)
  {
    std::multiset<std::tuple<std::string, std::string, double>> values;
    for (const auto& id : ids)
    {
      for (const auto& hit : id.getHits())
      {
        if (hit.metaValueExists(reset_q))
        {
          values.emplace(id.getSpectrumReference(), hit.getSequence().toString(), static_cast<double>(hit.getMetaValue(reset_q)));
        }
      }
    }
    return values;
  };
  auto expected = q_values(result.per_file[0].peptide_ids);
  const auto second = q_values(result.per_file[1].peptide_ids);
  ABORT_IF(expected.empty() || second.empty())
  expected.insert(second.begin(), second.end());

  const LogText log({&getGlobalLogWarn()});
  const auto merged = algo.mergeFileResults(result, inputs);
  TEST_TRUE(q_values(merged.peptide_ids) == expected)
  TEST_TRUE(log.str().find("rescore_method 'reset'") != std::string::npos)
}
END_SECTION

START_SECTION(([EXTRA] how several files are rescored depends on their sizes and the mode, each has its own outcome, and the log says what was not as asked))
{
  struct Case
  {
    std::string name;
    vector<Size> places;
    Values values;
    vector<std::string> ways;
    std::string warning; // part of the log; empty: the parts of the other cases are not there
  };
  const std::string too_few = "not: Only ", cannot = "rescore_reuse: cannot train the models (No run with at least 100 PSMs and decoy PSMs to train the models on.)";
  const vector<Case> table{
    {"small files first and last", {SMALL, LARGE, SMALL_2}, {}, {"by the model of 1", "alone", "by the model of 1"}, ""},
    {"two large files", {LARGE, SMALL, LARGE_2}, {}, {"alone", "by the model of 2", "alone"}, ""},
    {"only small files", {SMALL, SMALL_2}, {}, {"all 2 together", "all 2 together"}, ""},
    {"too few PSMs altogether", {SMALL_2, EMPTY}, {}, {too_few, too_few}, "Percolator cannot rescore the PSMs of all input files together either (Only "},
    {"no PSM in the first file", {EMPTY, SMALL, LARGE}, {}, {too_few, "by the model of 1", "alone"}, ""},
    {"joint", {SMALL, LARGE, SMALL_2, LARGE_2}, {{"rescore_reuse:mode", "joint"}}, {"by the model of 2", "joint", "by the model of 2", "joint"}, ""},
    {"joint, small files", {SMALL, SMALL_2}, {{"rescore_reuse:mode", "joint"}}, {"all 2 together", "all 2 together"}, cannot},
    {"static, trained on a large file", {LARGE, SMALL, LARGE_2}, {{"rescore_reuse:mode", "static"}}, {"static", "by the model of 2", "static"}, ""},
    {"static, trained on a small file", {SMALL, LARGE, LARGE_2}, {{"rescore_reuse:mode", "static"}}, {"by the model of 2", "alone", "alone"}, cannot},
    {"static, no shift allowed", {LARGE, LARGE_2}, {{"rescore_reuse:mode", "static"}, {"rescore_reuse:max_shift", 0.0}}, {"static", "trained"}, ""},
    {"own", {SMALL, LARGE}, {{"rescore_reuse:mode", "own"}}, {"by the model of 1", "own"}, cannot},
    {"reset", {SMALL, LARGE}, {{"rescore_method", "reset"}, {"reset:salt", "12345"}}, {too_few, "alone"}, "rescore_method 'reset' cannot score them with a model of the other files"},
    {"pooled", {SMALL, LARGE}, {{"FDR:PSM_scope", "pooled"}, {"FDR:PSM", 0.05}}, {"pooled", "pooled"}, ""}};
  Cases cases;
  for (const int threads : {1, 12}) // (from 12 on, several files are searched at a time)
  {
    const ScopedThreads scope(threads);
    for (const Case& c : table)
    {
      Values values = with(c.values);
      values["rescore"] = "true";
      Files some;
      for (const Size place : c.places) { some.push_back(files[place]); }
      const Said said = search(some, db, values);
      const std::string name = std::to_string(threads) + " threads, " + c.name;
      for (Size i = 0; i < c.ways.size(); ++i)
      {
        const std::string found = way(said.result.per_file[i].percolator);
        cases.check(name + ", file " + std::to_string(i), c.ways[i] == too_few ? found.substr(0, too_few.size()) : found, c.ways[i]);
      }
      if (!c.warning.empty()) { cases.check(name + ", its warning", said.warnings.find(c.warning) != std::string::npos, true); }
      else
      {
        for (const Case& other : table)
        {
          if (!other.warning.empty()) { cases.check(name + ", '" + other.warning + "'", said.warnings.find(other.warning) != std::string::npos, false); }
        }
      }
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")

  // a pool that Percolator cannot rescore is an error: there are no results without the filter that was asked for
  const Size few = search(Files{files[SMALL_2]}, db, settings).result.per_file[0].peptide_ids.size();
  TEST_EXCEPTION_WITH_MESSAGE(Exception::InvalidValue, search(Files{files[SMALL_2], files[EMPTY]}, db, with({{"rescore", "true"}, {"FDR:PSM_scope", "pooled"}, {"FDR:PSM", 0.05}})),
                              "the value 'Only " + std::to_string(few) + " PSMs, Percolator rescoring needs at least 100.' was used but is not valid; Percolator could not rescore the pooled inputs")
}
END_SECTION

START_SECTION(([EXTRA] the training sample of a file: all of it below its share, whole spectra in file order above))
{
  // spectra with 1, 3, 0 and 2 hits
  PeptideIdentificationList psms;
  for (Size i = 0; i < 4; ++i)
  {
    PeptideIdentification& psm = psms.emplace_back();
    psm.setSpectrumReference("scan=" + std::to_string(i + 1));
    psm.setRT(double(i));
    psm.setMZ(500.0);
    psm.getHits().resize(vector<Size>{1, 3, 0, 2}[i]);
  }
  const auto sample = [&psms](Size most, Size hits)
  {
    std::string rows;
    for (const Size row : Algorithm::transferSample_(psms, most, hits)) { rows += std::to_string(row) + " "; }
    return rows;
  };
  TEST_STRING_EQUAL(sample(6, 10), "0 1 3 ")
  TEST_STRING_EQUAL(sample(5, 2), "0 1 3 ") // (at most 2 hits of a spectrum count)
  TEST_STRING_EQUAL(sample(0, 2), "")
  const std::string five = sample(5, 10), one = sample(1, 10);
  TEST_TRUE(five == "1 3 " || five == "0 1 " || five == "0 3 ") // (which ones, the hash of the spectrum says)
  TEST_STRING_EQUAL(one, "0 ") // the only spectrum that fits
  TEST_TRUE(Algorithm::transferSample_(PeptideIdentificationList(), 5, 2).empty())
}
END_SECTION

START_SECTION(([EXTRA] the proteins of files of which the first has no PSM are those of the other files))
{
  Values values = with({{"FDR:protein", 0.5}, {"FDR:PSM", 0.05}});
  VerSEAlgorithm algo;
  configure(algo, values);
  const auto merged = [&](const Files& some)
  {
    Result result = algo.searchWithModificationAnalysis(some, db, vector<std::string>{}, "", false);
    return algo.mergeFileResults(result, some);
  };
  const auto proteins = [](const VerSEAlgorithm::MergedResult& result)
  {
    vector<std::string> lines;
    for (const ProteinHit& hit : result.protein_ids.at(0).getHits()) { lines.push_back(hit.getAccession() + " " + StringUtils::toStr(hit.getScore())); }
    std::sort(lines.begin(), lines.end());
    return lines;
  };
  const auto without = merged({files[LARGE], files[SMALL]}), first = merged({files[EMPTY], files[LARGE], files[SMALL]});
  ABORT_IF(without.protein_ids.size() != 1 || first.protein_ids.size() != 1)
  TEST_TRUE(without.protein_fdr_applied && first.protein_fdr_applied)
  TEST_TRUE(proteins(without).size() > 3)
  TEST_TRUE(proteins(first) == proteins(without))
  TEST_EQUAL(first.peptide_ids.size(), without.peptide_ids.size())
}
END_SECTION

START_SECTION(([EXTRA] the meta values of a PSM are those its options name))
{
  const auto small = proteins(5, 150, 31);
  const PeakMap few = run(Peptides(small), 5, 0, 4);
  const Values none{{"annotate:PSM", vector<std::string>{}}, {"annotate:self_trained_ion_priors", "false"}, {"annotate:local_fragment_evidence", "false"}};
  const std::string always = "delta_score isotope_error protein_references target_decoy";
  const std::string all = "complementary_ions_fraction delta_score fragment_mz_error_median_ppm hyperscore_zscore isotope_error ln_num_candidates longest_peptide_ion_sequence "
                          "matched_ion_current matched_ion_current_fraction matched_prefix_ions matched_prefix_ions_fraction matched_suffix_ions matched_suffix_ions_fraction "
                          "num_matched_peaks precursor_mz_error_ppm protein_references target_decoy";
  const auto sorted = [](const std::string& list)
  {
    StringList words = ListUtils::create<std::string>(list, ' ');
    std::sort(words.begin(), words.end());
    return ListUtils::concatenate(words, " ");
  };
  Cases cases;
  const auto check = [&](const std::string& option, const ParamValue& value, const std::string& expected)
  {
    Values values = none;
    values[option] = value;
    cases.check(option + " " + value.toString(), names(search(few, small, values)), sorted(expected));
  };
  check("annotate:PSM", vector<std::string>{}, always);
  check("annotate:PSM", vector<std::string>{"ALL"}, all);
  const Param defaults = VerSEAlgorithm().getDefaults();
  for (const std::string& option : defaults.getValidStrings("annotate:PSM"))
  {
    if (option != "ALL") { check("annotate:PSM", vector<std::string>{option}, option == "fragment_annotation" ? always : always + " " + option); } // (its peaks are no meta value)
  }
  check("annotate:self_trained_ion_priors", "true", always + " ion_prior_llr ion_prior_explained");
  check("annotate:local_fragment_evidence", "true", always + " chance_match_surprise mass_competition_evidence");
  TEST_STRING_EQUAL(cases.failed, "")

  // fragment_annotation: the peaks, with ALL as well
  Values values = none;
  TEST_TRUE(search(few, small, none).psms[0].getHits()[0].getPeakAnnotations().empty())
  for (const std::string option : {"ALL", "fragment_annotation"})
  {
    values["annotate:PSM"] = vector<std::string>{option};
    TEST_FALSE(search(few, small, values).psms[0].getHits()[0].getPeakAnnotations().empty())
  }
}
END_SECTION

START_SECTION(([EXTRA] rescoring:terminal_features: protein_nterm at the start of a protein, met_clipped behind its Met only))
{
  const vector<FASTAFile::FASTAEntry> one{{"P", "", "MAEFGHILDMSTPEVNLAYR"}};
  PeakMap few;
  Random random(5);
  const vector<pair<std::string, std::string>> expected{{"MAEFGHIL", "1 0"}, {"AEFGHILD", "0 1"}, {"FGHILDMS", "0 0"}, {"STPEVNLAY", "0 0"}}; // (the last behind another Met)
  for (const auto& [peptide, features] : expected)
  {
    MSSpectrum spectrum = probe(AASequence::fromString(peptide), 2, random);
    spectrum.setRT(double(few.size()));
    spectrum.setNativeID("scan=" + std::to_string(few.size() + 1));
    few.addSpectrum(spectrum);
  }
  const Run found = search(few, one, {{"enzyme", "unspecific cleavage"}, {"rescore", "false"}, {"rescoring:terminal_features", "true"}, {"modifications:variable", vector<std::string>{}},
                                      {"calibration:enabled", "false"}});
  Cases cases;
  cases.check("PSMs", found.psms.size(), expected.size());
  for (Size i = 0; i < std::min(found.psms.size(), expected.size()); ++i)
  {
    const PeptideHit& hit = found.psms[i].getHits().at(0);
    cases.check("peptide", hit.getSequence().toString(), expected[i].first);
    cases.check(expected[i].first, std::to_string(int(double(hit.getMetaValue("protein_nterm", -1.0)))) + " " + std::to_string(int(double(hit.getMetaValue("met_clipped", -1.0)))), expected[i].second);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] with no, one and two candidates every feature is finite))
{
  // proteins with one peptide each
  const vector<FASTAFile::FASTAEntry> one{{"P", "", "SAMPLEPEPTIDEK"}}, both{{"P", "", "SAMPLEPEPTIDEK"}, {"Q", "", "SAMPLEPEPTDIEK"}};
  const AASequence peptide = AASequence::fromString("SAMPLEPEPTIDEK"), other = AASequence::fromString("GGGGGGGGGGGGGK");
  Random random(1);
  PeakMap spectrum, foreign;
  spectrum.addSpectrum(probe(peptide, 2, random));
  foreign.addSpectrum(probe(other, 2, random));
  const Run single = search(spectrum, one, {{"decoys", "ignore"}});
  ABORT_IF(single.psms.size() != 1 || single.psms[0].getHits().size() != 1)
  const PeptideHit& hit = single.psms[0].getHits()[0];
  TEST_STRING_EQUAL(notFinite(single.psms), "")
  TEST_REAL_SIMILAR(double(hit.getMetaValue("delta_score")), hit.getScore()) // the next best one: none, 0
  TEST_EQUAL(double(hit.getMetaValue("hyperscore_zscore")), 0.0)
  TEST_REAL_SIMILAR(double(hit.getMetaValue("ln_num_candidates")), std::log(2.0)) // ln(1 + n)

  const Run two = search(spectrum, both, {{"decoys", "ignore"}, {"report:top_hits", 2}});
  ABORT_IF(two.psms.size() != 1 || two.psms[0].getHits().size() != 2)
  const vector<PeptideHit>& hits = two.psms[0].getHits();
  TEST_STRING_EQUAL(notFinite(two.psms), "")
  TEST_REAL_SIMILAR(double(hits[0].getMetaValue("delta_score")), hits[0].getScore() - hits[1].getScore())
  TEST_REAL_SIMILAR(double(hits[1].getMetaValue("delta_score")), hits[1].getScore() - hits[0].getScore())
  TEST_REAL_SIMILAR(double(hits[0].getMetaValue("hyperscore_zscore")), 1.0) // (of two values, each is one standard deviation from the mean)
  TEST_REAL_SIMILAR(double(hits[1].getMetaValue("hyperscore_zscore")), -1.0)
  TEST_REAL_SIMILAR(double(hits[0].getMetaValue("ln_num_candidates")), std::log(3.0))

  TEST_TRUE(search(foreign, both).psms.empty())

  Algorithm::CandidatePoolStats_ pool;
  TEST_EQUAL(pool.zScore(3.0), 0.0)
  TEST_EQUAL(pool.deltaScore(), 0.0)
  pool.add(5.0, peptide);
  pool.add(5.0, other);
  TEST_EQUAL(pool.zScore(5.0), 0.0) // equal scores: no deviation to divide by
  TEST_EQUAL(pool.deltaScore(5.0, peptide), 0.0)
}
END_SECTION

START_SECTION(([EXTRA] the ion priors are trained with annotate:ion_prior_min_psms PSMs in each half, and with one less the log says so))
{
  const auto priors = [&](const int least)
  {
    Said said;
    std::ostringstream log;
    getGlobalLogWarn().insert(log);
    const Run found = search(spectra, db, with({{"annotate:ion_prior_min_psms", least}}));
    getGlobalLogWarn().remove(log);
    Size not_zero = 0;
    for (const PeptideIdentification& psm : found.psms) { not_zero += double(psm.getHits()[0].getMetaValue("ion_prior_llr")) != 0.0; }
    const size_t at = log.str().find("[VerSE] Ion priors: ");
    return std::pair<Size, std::string>(not_zero, at == std::string::npos ? "" : log.str().substr(at, log.str().find('\n', at) - at));
  };
  const std::string counted = priors(1000000).second; // "[VerSE] Ion priors: 12 and 13 confident ..."
  std::istringstream words(counted);
  std::string word;
  Size first = 0, second = 0;
  words >> word >> word >> word >> first >> word >> second;
  const int least = int(std::min(first, second));
  ABORT_IF(least < 10)
  const auto trained = priors(least), refused = priors(least + 1);
  TEST_TRUE(trained.first > 100)
  TEST_STRING_EQUAL(trained.second, "")
  TEST_EQUAL(refused.first, 0)
  TEST_STRING_EQUAL(refused.second.substr(0, refused.second.find(" file.") + 6), "[VerSE] Ion priors: " + std::to_string(first) + " and " + std::to_string(second)
                    + " confident training PSMs in the two halves of the spectra, fewer than " + std::to_string(least + 1) + "; the ion_prior_* features are 0 for this file.")
}
END_SECTION

#ifdef WITH_ONNX
START_SECTION(([EXTRA] PeptDeep annotates the PSMs after they are mapped to proteins: it leaves decoys out of its calibration))
{
  // (by the label that the mapping writes)
  const Run found = search(spectra, db, with({{"peptdeep:enable", "true"}, {"peptdeep:nce", 30.0}, {"FDR:protein", 0.01}}));
  ABORT_IF(found.psms.size() < 500)
  VerSEAlgorithm algo;
  PeptDeepRescoring deep;
  Param p = deep.getParameters();
  const StringList dirs{std::string(OPENMS_BINARY_PATH) + "/share/OpenMS"};
  p.setValue("ms2_model", File::find(algo.getDefaults().getValue("peptdeep:ms2_model").toString(), dirs));
  p.setValue("rt_model", File::find(algo.getDefaults().getValue("peptdeep:rt_model").toString(), dirs));
  p.setValue("nce", 30.0);
  p.setValue("batch_size", int(algo.getDefaults().getValue("peptdeep:batch_size")));
  deep.setParameters(p);
  const auto differences = [&](const bool with_labels)
  {
    Run again = found;
    for (PeptideIdentification& psm : again.psms)
    {
      for (PeptideHit& hit : psm.getHits())
      {
        for (const std::string& name : PeptDeepRescoring::featureNames()) { hit.removeMetaValue(name); }
        if (!with_labels) { hit.removeMetaValue("target_decoy"); }
      }
    }
    deep.annotate(spectra, again.proteins, again.psms);
    Size n = 0;
    for (Size i = 0; i < found.psms.size(); ++i)
    {
      n += std::fabs(double(again.psms[i].getHits()[0].getMetaValue("rt_abs_error")) - double(found.psms[i].getHits()[0].getMetaValue("rt_abs_error"))) > 1e-3;
    }
    return n;
  };
  TEST_EQUAL(differences(true), 0)
  TEST_TRUE(differences(false) > 100) // (without labels the decoys take part)
}
END_SECTION
#endif

END_TEST
