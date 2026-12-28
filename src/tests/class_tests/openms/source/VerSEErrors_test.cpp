// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer: Oliver Kohlbacher $
// $Authors: Oliver Kohlbacher $
// --------------------------------------------------------------------------

#include <OpenMS/CONCEPT/ClassTest.h>
#include <OpenMS/test_config.h>
#include <OpenMS/AllocationFaults.h>
#include <OpenMS/VerSESearches.h>

///////////////////////////////
#include <OpenMS/ANALYSIS/ID/VERSE/VerSEAlgorithm.h>
///////////////////////////////

#include <OpenMS/ANALYSIS/ID/CoIsolationDetector.h>
#include <OpenMS/ANALYSIS/ID/FragmentIndex.h>
#include <OpenMS/CONCEPT/Constants.h>
#include <OpenMS/CONCEPT/LogStream.h>
#include <OpenMS/DATASTRUCTURES/ListUtils.h>
#include <OpenMS/FORMAT/FASTAFile.h>

#include "../../../../openms/source/ANALYSIS/ID/VERSE/SpectrumGenerators.h" // (the generators of scoreSpectraAgainstIndex_())

#include <functional>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

using namespace OpenMS;
using namespace OpenMS::VerSETest;
using namespace std;

// What VerSE says when something is wrong: exceptions and warnings by their text, and an exception in a parallel loop

using Entries = vector<FASTAFile::FASTAEntry>;
using Names = vector<std::string>;

struct Algorithm : VerSEAlgorithm
{
  using VerSEAlgorithm::AnnotatedHit_;
  using VerSEAlgorithm::CandidatePoolStats_;
  using VerSEAlgorithm::postProcessHits_;
  using VerSEAlgorithm::resolveDecoyStrategy_;
  using VerSEAlgorithm::ReuseRun_;
  using VerSEAlgorithm::ScanRoute_;
  using VerSEAlgorithm::scoreSpectraAgainstIndex_;
  using VerSEAlgorithm::spectrumGenerators_;
  using VerSEAlgorithm::trainReuseModel_;
  explicit Algorithm(const Values& values = {}) { configure(*this, values); }

  /// postProcessHits_() of @p spectra with the statistics of @p pools candidate pools
  void process(const PeakMap& spectra, Size pools) const
  {
    vector<vector<AnnotatedHit_>> hits(spectra.size());
    vector<ProteinIdentification> proteins;
    PeptideIdentificationList psms;
    postProcessHits_(spectra, hits, vector<CandidatePoolStats_>(pools), proteins, psms, 1, {}, {}, 1, 10.0, 20.0, "ppm", "ppm", 2, 5, "Trypsin", "");
  }

  /// scoreSpectraAgainstIndex_() of @p spectra with part @p db of @p full_db and the statistics of @p pools
  void score(const PeakMap& spectra, const Entries& db, vector<CandidatePoolStats_> pools, const PeakMap* query = nullptr, const Entries* full_db = nullptr,
             Size offset = 0, const ScanRoute_* route = nullptr) const
  {
    FragmentIndex index;
    vector<vector<AnnotatedHit_>> hits(spectra.size());
    scoreSpectraAgainstIndex_(spectra, index, db, spectrumGenerators_(), 20.0, true, false, hits, pools, "", query, full_db, offset, route);
  }
};

// The best peptides with their proteins that @p algo finds for @p spectra; @p in: a database or a prepared context
template<typename Database>
static std::string search(const Algorithm& algo, PeakMap spectra, Database& in)
{
  vector<ProteinIdentification> proteins;
  PeptideIdentificationList psms;
  algo.search(spectra, in, proteins, psms);
  std::string found;
  for (const PeptideIdentification& psm : psms)
  {
    if (psm.getHits().empty()) { continue; } // (FDR:PSM removes the hits of a spectrum, not the spectrum)
    const PeptideHit& hit = psm.getHits()[0];
    found += hit.getSequence().toString() + " " + ListUtils::concatenate(hit.extractProteinAccessionsSet(), " ") + "; ";
  }
  return found;
}

static std::string search(const PeakMap& spectra, const Entries& db, const Values& values = {}) { return search(Algorithm(values), spectra, db); }

static VerSEAlgorithm::MultiFileSearchResult search(const Names& files, const Entries& db, const Values& values = {}, const Names& outputs = {})
{
  return Algorithm(values).searchWithModificationAnalysis(files, db, outputs, "", false);
}

// "Type: message" of what @p call throws, or "nothing"
static std::string thrown(const std::function<void()>& call)
{
  try { call(); }
  catch (const Exception::BaseException& e) { return std::string(e.getName()) + ": " + e.what(); }
  catch (const std::exception& e) { return e.what(); }
  return "nothing";
}

// The warnings and errors that @p call logs
static std::string warned(const std::function<void()>& call)
{
  std::ostringstream log;
  getGlobalLogWarn().insert(log);
  getGlobalLogError().insert(log);
  const std::string error = thrown(call);
  OPENMS_LOG_WARN << std::flush; // (a warning that ends without a flush is still in the stream of this thread)
  getGlobalLogError().remove(log);
  getGlobalLogWarn().remove(log);
  return error == "nothing" ? log.str() : error;
}

static Size count(const std::string& text, const std::string& part)
{
  Size n = 0;
  for (size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + 1)) { ++n; }
  return n;
}

START_TEST(VerSEErrors, "$Id$")

const Entries db = proteins(20, 120, 21);
const Peptides peptides(db);
const PeakMap spectra = run(peptides, 30, 6, 1);
Names files(2);
NEW_TMP_FILE_EXT(files[0], "_0.mzML")
NEW_TMP_FILE_EXT(files[1], "_1.mzML")
for (const std::string& file : files) { FileHandler().storeExperiment(file, spectra, {FileTypes::MZML}); }

// @p db with the decoys "DECOY_...", the reversed proteins
const auto with_decoys = [](Entries entries)
{
  const Size n = entries.size();
  for (Size i = 0; i < n; ++i) { entries.push_back({"DECOY_" + entries[i].identifier, "", std::string(entries[i].sequence.rbegin(), entries[i].sequence.rend())}); }
  return entries;
};
const Values low_resolution{{"fragment:mass_tolerance", 0.5}, {"fragment:mass_tolerance_unit", "Da"}};
const Values unspecific{{"peptide:enzyme_specificity", "none"}, {"peptide:max_size", 10}};
const Values open{{"precursor:mass_tolerance_lower", 100.0}, {"precursor:mass_tolerance_upper", 100.0}, {"precursor:mass_tolerance_unit", "Da"}};
const auto with = [](Values values, const Values& more)
{
  for (const auto& [name, value] : more) { values[name] = value; }
  return values;
};

START_SECTION(([EXTRA] parameters and calls that are refused, with the reason))
{
  using Stats = Algorithm::CandidatePoolStats_;
  const auto set = [](const Values& values) { return [values]() { Algorithm algo(values); }; };
  const Algorithm plain, no_evidence({{"annotate:local_fragment_evidence", "false"}});
  const Size n = spectra.size();
  const Entries half(db.begin(), db.begin() + 10);
  Entries two_sequences = db, long_protein = db;
  two_sequences.push_back({db[0].identifier, "", "PEPTIDEK"});
  long_protein.push_back({"LONG", "", std::string(65536, 'A')});
  std::string fasta;
  NEW_TMP_FILE_EXT(fasta, ".fasta")
  FASTAFile().store(fasta, two_sequences);
  vector<Stats> not_empty(n);
  not_empty[0].shortlist.resize(1);
  const Algorithm::ScanRoute_ route{{0, 1}, {1}};
  FragmentIndex by_mass;
  {
    Param p = by_mass.getParameters();
    p.setValue("low_memory", "true");
    p.setValue("peptide:enzyme_specificity", "none"); // (needed for low_memory)
    p.setValue("peptide:max_size", 10);
    by_mass.setParameters(p);
    by_mass.build(db);
  }

  struct Case { std::string name; std::function<void()> call; std::string type, text; };
  const vector<Case> table = {
    {"infinite tolerance", set({{"fragment:mass_tolerance", std::numeric_limits<double>::infinity()}}), "InvalidParameter", "fragment:mass_tolerance must be finite and positive"},
    {"deisotoping", set(with(low_resolution, {{"fragment:deisotope", "true"}})), "InvalidParameter", "fragment:deisotope=true requires a high-resolution fragment tolerance"},
    {"mass error", set({{"scoring:method", "mass_accuracy"}, {"scoring:mass_error_sd", std::numeric_limits<double>::infinity()}}),
     "InvalidParameter", "scoring:mass_error_sd must be finite and positive"},
    {"PeptDeep", set({{"peptdeep:enable", "true"}, {"annotate:PSM", Names{}}}), "InvalidParameter", "peptdeep:enable needs the fragment annotation of the PSMs"},
    {"pooled FDR", set({{"FDR:PSM_scope", "pooled"}}), "IllegalArgument", "FDR:PSM_scope pooled requires a closed search"},
    {"fixed at the protein", set({{"modifications:fixed", Names{"Acetyl (Protein N-term)"}}}),
     "InvalidParameter", "Fixed modification 'Acetyl (Protein N-term)' applies to the protein N-terminus only"},
    {"fixed at Q", set({{"modifications:fixed", Names{"Gln->pyro-Glu (N-term Q)"}}}),
     "InvalidParameter", "Fixed modification 'Gln->pyro-Glu (N-term Q)' applies only to peptides with Q at the N-terminus"},
    {"two fixed", set({{"modifications:fixed", Names{"Acetyl (N-term)", "TMT6plex (N-term)"}}}),
     "InvalidParameter", "both modify the peptide N-terminus, which carries one modification. Keep one of them as a fixed modification."},
    {"mass routing of spectra", [&]() { search(spectra, db, {{"database:partition_strategy", "mass"}, {"database:chunk_size", 5}}); },
     "InvalidParameter", "Mass routing requires the multi-file search interface"},
    {"output names", [&]() { search(files, db, {}, {"one"}); },
     "InvalidParameter", "output_base_names must be empty or have exactly one entry per spectrum file (got 1 entries for 2 spectrum files)"},
    {"no decoy prefix", [&]() { search(spectra, db, {{"decoy_prefix", ""}}); }, "InvalidParameter", "decoy_prefix must be non-empty to generate decoys"},
    {"few decoys", [&]() { Entries few = with_decoys(db); few.resize(29); search(spectra, few, {{"decoys", "auto"}}); },
     "InvalidParameter", "decoys=auto: the protein database has 9 decoy protein(s) (marker 'DECOY_', prefix) for 20 target protein(s)."},
    {"long protein", [&]() { search(spectra, long_protein, {{"decoys", "ignore"}}); }, "InvalidParameter", "FragmentIndex: FASTA entry 'LONG' has 65536 residues, exceeding the supported maximum of 65535"},
    {"two sequences", [&]() { Algorithm().searchWithModificationAnalysis(files, fasta, Names{}, "", false); }, "Parse Error", "The protein database '" + fasta + "' has two entries of the accession 'G0' with different sequences (entries 1 and 21)"},
    // calls that no search makes
    {"pools of the hits", [&]() { no_evidence.process(spectra, n - 1); }, "InvalidSize", "Candidate-pool statistics must hold one entry per spectrum."},
    {"no peak lists", [&]() { plain.process(spectra, n); }, "InvalidParameter", "Local fragment evidence requires the aligned peak lists"},
    {"route without the database", [&]() { plain.score(spectra, db, vector<Stats>(n), nullptr, nullptr, 0, &route); }, "IllegalArgument", "Invalid mass partition coordinates or scan route"},
    {"another part", [&]() { plain.score(spectra, half, vector<Stats>(n), nullptr, &db, 1); }, "IllegalArgument", "Protein partition does not match the full database"},
    {"first part, not the first", [&]() { plain.score(spectra, half, not_empty, nullptr, &db); }, "IllegalArgument", "First protein partition requires empty candidate shortlists"},
    {"pools of the spectra", [&]() { plain.score(spectra, db, vector<Stats>(n + 1)); }, "InvalidSize", "Candidate-pool statistics must hold one entry per spectrum."},
    {"query spectra", [&]() { const PeakMap one = run(peptides, 1, 0, 1); plain.score(spectra, db, vector<Stats>(n), &one); },
     "InvalidSize", "Candidate-retrieval spectra must hold one entry per scoring spectrum."},
    {"merged with low_memory", [&]() { FragmentIndex::ChunkMerger merger(by_mass, db, 0); }, "IllegalArgument", "Invalid database for fragment-index merging"},
    {"about one PSM per model", [&]()
     {
       PeakMap many = run(peptides, 200, 100, 5);
       vector<ProteinIdentification> run_of_file;
       PeptideIdentificationList psms;
       plain.search(many, db, run_of_file, psms);
       for (Size file = 0; file < 20; ++file) // (the place of the file is part of the draw)
       {
         Algorithm({{"rescore_reuse:max_train", 1}}).trainReuseModel_({{file, &run_of_file, &psms}}, 1);
       }
     }, "MissingInformation", "No training PSMs in a half of the spectra."},
#ifndef WITH_ONNX
    {"build without ONNX", [&]() { search(spectra, db, {{"peptdeep:enable", "true"}}); }, "InvalidParameter", "[VerSE] 'peptdeep:enable' is set, but this OpenMS was built without ONNX support"},
#endif
  };
  Cases cases;
  for (const Case& test : table)
  {
    const std::string error = thrown(test.call);
    if (!error.starts_with(test.type + ": ") || error.find(test.text) == std::string::npos) { cases.check(test.name, error, test.type + ": " + test.text); }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] 'gpu' 'always' is refused where no GPU searches, with the reason))
{
  const auto reason = [](const std::string& with_backend)
  {
    return "InvalidParameter: 'gpu' is 'always', but " + (FragmentIndex::hasGPUBackend() ? with_backend : "OpenMS was built without a GPU backend") + ".";
  };
  const Values always{{"gpu", "always"}};
  const auto refused = [&](const Values& values) { return thrown([&]() { search(files, db, with(always, values)); }); };
  TEST_STRING_EQUAL(refused(with(unspecific, {{"low_memory", "true"}})), reason("'low_memory' searches on the CPU"))
  TEST_STRING_EQUAL(refused({{"database:partition_strategy", "mass"}, {"database:chunk_size", 5}}), reason("a database partitioned by mass is searched on the CPU"))
  if (!FragmentIndex::hasGPUBackend()) { TEST_STRING_EQUAL(refused({}), reason("")) }
}
END_SECTION

START_SECTION(([EXTRA] warnings, once each))
{
  const auto set = [](const Values& values) { return [values]() { Algorithm algo(values); }; };
  const auto in_memory = [&](const Values& values) { return [&, values]() { search(spectra, db, values); }; };
  const auto of_files = [&](const Values& values) { return [&, values]() { search(files, db, values); }; };
  Entries own_decoys = with_decoys(db), sparse = db, clipped = db;
  sparse[0].identifier = "rev_G0";
  for (auto& entry : clipped) { entry.sequence = "M" + entry.sequence; }
  clipped = with_decoys(clipped);
  std::string repeated;
  NEW_TMP_FILE_EXT(repeated, ".fasta")
  {
    Entries twice = db;
    twice.push_back(db[3]);
    FASTAFile().store(repeated, twice);
  }
  PeakMap profile = spectra, charge_9 = spectra, etd = spectra;
  profile[0].setType(SpectrumSettings::SpectrumType::PROFILE);
  charge_9[1].getPrecursors()[0].setCharge(9);
  etd[2].getPrecursors()[0].setActivationMethods({Precursor::ActivationMethod::ETD});
  FragmentIndex not_built, built;
  built.build(db);
  MSSpectrum two_precursors = spectra[0];
  two_precursors.getPrecursors().resize(2);
  FragmentIndex::SpectrumMatchesTopN found;

  struct Case { std::string name; std::function<void()> call; std::string text; };
  const vector<Case> table = {
    // of the parameters
    {"fixed twice", set({{"modifications:fixed", Names{"Carbamidomethyl (C)", "Carbamidomethyl (C)"}}}), "Duplicate fixed modification provided. Making them unique."},
    {"variable twice", set({{"modifications:variable", Names{"Oxidation (M)", "Oxidation (M)"}}}), "Duplicate variable modification provided. Making them unique."},
    {"fixed and variable", set({{"modifications:fixed", Names{"Oxidation (M)"}}}), "Variable modification 'Oxidation (M)' is not searched: it is also a fixed modification, which applies to every such residue."},
    {"fixed and variable at the terminus", set({{"modifications:fixed", Names{"Acetyl (N-term)"}}, {"modifications:variable", Names{"Acetyl (N-term)"}}}),
     "Variable modification 'Acetyl (N-term)' is not searched: it is also a fixed modification, which applies to every such terminus."},
    {"another fixed one", set({{"modifications:fixed", Names{"Carbamidomethyl (C)"}}, {"modifications:variable", Names{"Propionamide (C)"}}}),
     "Variable modification 'Propionamide (C)' is not searched: a fixed modification already sits on that residue"},
    {"another fixed one at the terminus", set({{"modifications:fixed", Names{"TMT6plex (N-term)"}}, {"modifications:variable", Names{"Acetyl (N-term)"}}}),
     "Variable modification 'Acetyl (N-term)' is not searched: a fixed modification already sits on that terminus"},
    {"no deisotoping", set(low_resolution), "Fragment tolerance 0.5 Da exceeds the deisotoping limit (100 ppm / 0.1 Da); skipping MS2 deisotoping"},
    {"mass accuracy", set(with(low_resolution, {{"scoring:method", "mass_accuracy"}})), "scoring:method=mass_accuracy weights fragment matches by a 7 ppm kernel, but the fragment tolerance is 0.5 Da"},
    {"ion priors without features", set({{"annotate:self_trained_ion_priors", "true"}, {"annotate:ion_prior_features", Names{}}}), "annotate:ion_prior_features is empty: no ion priors are learned."},
    {"PSM FDR of RESET", set({{"rescore_method", "reset"}, {"FDR:PSM", 0.01}}), "the PSM q-values that FDR:PSM filters on are heuristic under RESET"},
    {"reuse of RESET", set({{"rescore_method", "reset"}, {"rescore_reuse:mode", "static"}}), "rescore_reuse:mode 'static' does not apply with rescore_method 'reset'"},
    // of the database
    {"a protein twice", [&]() { Algorithm().searchWithModificationAnalysis(files, repeated, Names{}, "", false); }, "repeats 1 entry (same accession and sequence as an entry before"},
    {"decoys replaced", [&]() { search(spectra, own_decoys); }, "decoys=generate: removing pre-existing decoys (marker 'DECOY_') and regenerating from the target proteins."},
    {"decoys ignored", [&]() { search(spectra, own_decoys, {{"decoys", "ignore"}}); }, "decoys=ignore: removing pre-existing decoys (marker 'DECOY_'); searching the target proteins only."},
    {"few decoys left", [&]() { search(spectra, sparse); }, "decoys=generate: 1 accession(s) carry a decoy-like marker but too few to auto-detect"},
    {"M of the targets", [&]() { search(spectra, clipped, {{"decoys", "auto"}}); }, "peptide:clip_nterm_methionine: 20 of 20 target proteins but only 1 of 20 decoy proteins in the database start with M."},
    {"termini of other decoys", [&]() { search(spectra, own_decoys, {{"decoys", "auto"}, {"decoy_method", "keep_termini"}}); }, "decoy_method keep_termini has no effect: the decoys of the database are used"},
    {"termini, unspecific", in_memory(with(unspecific, {{"decoy_method", "keep_termini"}})), "decoy_method keep_termini needs a fully specific digestion with a cleaving enzyme"},
    // of the spectra
    {"profile", [&]() { search(profile, db); }, "1 of 36 MS2 spectra are recorded as profile spectra."},
    {"charge 9", [&]() { search(charge_9, db); }, "1 of 36 MS2 spectra have a precursor charge outside of precursor:min_charge..max_charge (2..5) and are not searched."},
    {"no spectra", [&]() { search(PeakMap(), db); }, "holds no MS2 spectra (e.g. an MS1-only file): nothing is searched"},
    {"no survey scans", in_memory({{"chimeric:enabled", "true"}}), "chimeric:enabled needs the survey (MS1) scans, which the spectra do not include; no co-isolated precursors are searched."},
    {"ETD, index without its ions", [&]()
    {
      Algorithm algo;
      auto context = algo.prepareContext(db, false);
      PeakMap searched = etd;
      vector<ProteinIdentification> run;
      PeptideIdentificationList psms;
      algo.search(searched, context, run, psms);
    }, "The prepared fragment index holds no c and z+1 ions; building one for this search."},
    // of the database in parts, of an open search, and without decoys
    {"chimeric, parts", in_memory({{"chimeric:enabled", "true"}, {"database:chunk_size", 5}}), "chimeric:enabled is not supported with database:chunk_size > 0 and is ignored."},
    {"parity report, parts", of_files({{"decoy_parity_report", "true"}, {"database:chunk_size", 5}}), "decoy_parity_report omits per-label candidate counts for chunked searches."},
    {"reuse, parts", of_files({{"rescore", "true"}, {"rescore_reuse:mode", "joint"}, {"database:chunk_size", 5}}), "rescore_reuse:mode joint needs an unchunked search: every file is rescored by Percolator trained on it ('per_file')."},
    {"reuse, open", of_files(with(open, {{"rescore", "true"}, {"rescore_reuse:mode", "static"}})), "rescore_reuse:mode static needs a closed search: every file is rescored by Percolator trained on it ('per_file')."},
    {"calibration, open, parts", in_memory(with(open, {{"calibration:enabled", "true"}, {"database:chunk_size", 5}})), "calibration not applicable in open-search mode."},
    {"PSM FDR without decoys", in_memory({{"decoys", "ignore"}, {"FDR:PSM", 0.01}}), "FDR:PSM is set but the search has no decoys (decoys=ignore)."},
    {"few PSMs for ion priors", in_memory({{"annotate:self_trained_ion_priors", "true"}}), "fewer than 100; the ion_prior_* features are 0 for this file."},
    // of the index
    {"index not built", [&]() { not_built.querySpectrum(spectra[0], found); }, "FragmentIndex not yet build"},
    {"two precursors", [&]() { built.querySpectrum(two_precursors, found); }, "Number of precursors is not equal 1"},
  };
  Cases cases;
  for (const Case& test : table)
  {
    const std::string log = warned(test.call);
    if (count(log, test.text) != 1) { cases.check(test.name, log, test.text); }
  }
  TEST_STRING_EQUAL(cases.failed, "")
  TEST_EQUAL(found.hits_.size(), 0)
  // and none where nothing is wrong
  TEST_STRING_EQUAL(warned(of_files({{"annotate:self_trained_ion_priors", "false"}})), "")
}
END_SECTION

START_SECTION(([EXTRA] the run summary says that the indexed fragments are those of the GPU only after a search on the GPU))
{
  auto result = search(files, db);
  const std::string of_cpu = VerSEAlgorithm::renderRunSummaryYaml(result, {}, 0, 2);
  TEST_EQUAL(count(of_cpu, "  indexed_fragments: " + std::to_string(result.shared.indexed_fragments) + "\n"), 1)
  TEST_TRUE(result.shared.indexed_fragments > 0)
  TEST_EQUAL(count(of_cpu, "indexed_fragments_on_gpu"), 0)
  result.shared.indexed_fragments_gpu = true; // (as a search on the GPU sets it)
  result.shared.precursor_tol_lower = 5.0e-5;
  TEST_EQUAL(count(VerSEAlgorithm::renderRunSummaryYaml(result, {}, 0, 2), "  indexed_fragments_on_gpu: true\n"), 1)
  TEST_EQUAL(count(VerSEAlgorithm::renderRunSummaryYaml(result, {}, 0, 2), "  precursor_tol_lower: 5.0e-05\n"), 1) // (YAML 1.1 reads 5e-05 as a text)
}
END_SECTION

START_SECTION(([EXTRA] a failed allocation in a parallel loop of a search reaches the caller))
{
#if defined(_OPENMP) && !defined(_WIN32)
  // An exception that leaves an OpenMP region ends the program. Every allocation inside the regions of a small search
  // with a prepared index fails once
  const ScopedThreads two(2);
  getGlobalLogInfo().remove(std::cout); // (of 1,000 searches)
  const Entries small = proteins(4, 60, 3);
  PeakMap few = run(Peptides(small), 6, 2, 4);
  for (MSSpectrum& spectrum : few) // (co-isolated precursors for the chimeric search: here, the peptide itself again)
  {
    spectrum.setMetaValue(CoIsolationDetector::META_MZ, DoubleList{spectrum.getPrecursors()[0].getMZ()});
    spectrum.setMetaValue(CoIsolationDetector::META_CHARGE, IntList{spectrum.getPrecursors()[0].getCharge()});
  }
  Size failed = 0;
  for (const Values& values : vector<Values>{
         {{"annotate:ion_prior_min_psms", 1}, {"annotate:ion_prior_train_fdr", 1.0}},
         with(unspecific, {{"low_memory", "true"}, {"peptide:max_size", 25}}), // (no hits with 10)
         {{"chimeric:enabled", "true"}},
         {{"calibration:enabled", "true"}, {"calibration:min_psms", 3}, {"calibration:recalibrate", "offset"}}})
  {
    const Algorithm algo(values);
    VerSEAlgorithm::SearchContext context = algo.prepareContext(small, false);
    std::string found;
    const auto call = [&]() { found = search(algo, few, context); };
    call();
    const std::string expected = found;
    TEST_FALSE(expected.empty())
    const Size n = AllocFault::failEach([&]() { found.clear(); }, call, [&]() { return found == expected; });
    STATUS(n << " failed allocations")
    failed += n;
  }
  // of the calls below, not every allocation, but fewer and fewer of them: these take longer
  const auto fail = [](const std::function<void()>& call)
  {
    Size thrown = 0;
    bool fired = true;
    for (long n = 1; fired; n += 2 + n / 5)
    {
      AllocFault::region_countdown = n;
      try { call(); }
      catch (const std::exception&) { ++thrown; } // (Percolator names the failed allocation in an error of its own)
      fired = AllocFault::region_countdown.exchange(0) <= 0;
    }
    STATUS(thrown << " failed allocations")
    return thrown;
  };
  if (failed > 0) // (else the replacement of operator new does not receive the allocations of libOpenMS)
  {
    // the accessions of 8,192 proteins and more are searched for the marker of the decoys in parallel
    Entries many;
    for (Size i = 0; i < 8200; ++i) { many.push_back({(i % 2 ? "DECOY_" : "") + std::string("P") + std::to_string(i / 2), "", "PEPTIDEK"}); }
    const Algorithm any({{"decoys", "auto"}});
    TEST_EQUAL(fail([&]() { any.resolveDecoyStrategy_(many); }) > 3, true)
    // the PSMs that the reused models of Percolator are trained on
    PeakMap searched = run(peptides, 200, 100, 5);
    vector<ProteinIdentification> run_of_file;
    PeptideIdentificationList psms;
    any.search(searched, db, run_of_file, psms);
    TEST_EQUAL(fail([&]() { any.trainReuseModel_({{0, &run_of_file, &psms}}, 2); }) > 3, true)
    // a search in parts, which builds an index for each
    const auto in_parts = [&]() { return search(few, small, {{"database:chunk_size", 3}, {"FDR:PSM", 0.5}}); };
    const std::string expected = in_parts();
    TEST_FALSE(expected.empty())
    Size other = 0; // (results without an exception that are not those of the undisturbed search)
    TEST_EQUAL(fail([&]() { other += in_parts() != expected; }) > 3, true)
    TEST_EQUAL(other, 0)
  }
  getGlobalLogInfo().insert(std::cout);
  if (failed == 0) { STATUS("SKIPPED: the replacement of operator new does not receive the allocations of libOpenMS") }
#else
  STATUS("SKIPPED: needs OpenMP and a replacement of operator new that receives the allocations of libOpenMS")
#endif
}
END_SECTION

/////////////////////////////////////////////////////////////
END_TEST
