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
#include <OpenMS/ANALYSIS/ID/VERSE/VerSEResources.h>
#include "../../../../openms/source/ANALYSIS/ID/VERSE/VerSEParts.h"
///////////////////////////////

#include <OpenMS/FORMAT/FileHandler.h>
#include <OpenMS/KERNEL/MSExperiment.h>
#include <OpenMS/METADATA/PeptideIdentificationList.h>
#include <OpenMS/METADATA/ProteinIdentification.h>

#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace OpenMS;
using namespace std;

using Values = std::map<std::string, ParamValue>;

// Searches with the database in parts: the results of the search of the whole database, however it is split. On the CPU, and in a
// build with ENABLE_VERSE_GPU_TESTS on the device.

// What a search of several files gives, and how it was done
struct Searched
{
  std::vector<PeptideIdentificationList> psms;
  std::vector<std::vector<ProteinIdentification>> proteins;
  Size parts = 1, part_size = 0; // by the line of the plan
  Size indexed_peptides = 0;
  std::string on_device; // DeviceLog::onDevice()
  bool sameAs(const Searched& other) const { return !psms.empty() && !psms[0].empty() && psms == other.psms && proteins == other.proteins; }
};

static void configure(VerSEAlgorithm& algo, const Values& values)
{
  Param p = algo.getParameters();
  p.setValue("precursor:mass_tolerance_lower", 10.0);
  p.setValue("precursor:mass_tolerance_upper", 10.0);
  p.setValue("precursor:mass_tolerance_unit", "ppm");
  p.setValue("modifications:fixed", vector<std::string>{});
  p.setValue("modifications:variable", vector<std::string>{"Oxidation (M)"});
  p.setValue("calibration:enabled", "false");
  p.setValue("rescore", "false");
  p.setValue("FDR:PSM", 0.0);
  p.setValue("decoys", "ignore");
  p.setValue("gpu", "off");
  // as many candidates for a spectrum as the searches below have in one part, and fewer than in the whole database
  p.setValue("scoring:max_candidates_per_spectrum", 4);
  p.setValue("report:top_hits", 3);
  for (const auto& [name, value] : values) { p.setValue(name, value); }
  algo.setParameters(p);
}

static Searched search(const vector<std::string>& files, const vector<FASTAFile::FASTAEntry>& db, const Values& values)
{
  VerSEAlgorithm algo;
  configure(algo, values);
  std::ostringstream log;
  getGlobalLogInfo().insert(log);
  const VerSETest::DeviceLog device;
  VerSEAlgorithm::MultiFileSearchResult result;
  try { result = algo.searchWithModificationAnalysis(files, db, vector<std::string>{}, "", false); }
  catch (...)
  {
    getGlobalLogInfo().remove(log);
    throw;
  }
  getGlobalLogInfo().remove(log);
  Searched searched;
  for (auto& file : result.per_file) // (the run identifier and date are those of the moment of the search)
  {
    for (PeptideIdentification& psm : file.peptide_ids) { psm.setIdentifier(""); }
    for (ProteinIdentification& run : file.protein_ids)
    {
      run.setIdentifier("");
      run.setDateTime(DateTime());
    }
    searched.psms.push_back(file.peptide_ids);
    searched.proteins.push_back(file.protein_ids);
  }
  const std::string text = log.str(), message = " proteins (incl. decoys) in ";
  const size_t at = text.rfind(message); // (the last plan is the one of the search)
  if (at != std::string::npos)
  {
    std::string word;
    std::istringstream(text.substr(at + message.size(), 100)) >> searched.parts >> word >> word >> word >> word >> searched.part_size; // "3 parts of up to 8"
  }
  searched.indexed_peptides = result.shared.indexed_peptides;
  searched.on_device = device.onDevice();
  return searched;
}

// Proteins of which
// - the first and the last one have no peptide: parts of nothing, if they are alone in one
// - 12 have the peptide SHAREDPEPTIDEK, and one of 12 peptides that differ in I and L only: of equal scores, in different parts. Which
//   of these are kept is a matter of their order: that of the proteins, not that of the positions in them
// - the others are random
static vector<FASTAFile::FASTAEntry> database(const Size n_random)
{
  vector<FASTAFile::FASTAEntry> db{{"EMPTY_FIRST", "", "MK"}};
  const vector<FASTAFile::FASTAEntry> random = VerSETest::proteins(12 + n_random, 60, 11);
  const Size step = random.size() / 12; // (over the whole database)
  for (Size i = 0; i < random.size(); ++i)
  {
    std::string sequence = random[i].sequence;
    if (const Size n = i / step; i % step == 0 && n < 12)
    {
      std::string twin = "LLEQLLTNAGK";
      for (const auto& [bit, position] : {pair<int, int>{0, 0}, {1, 1}, {2, 4}, {3, 5}}) { if (n >> bit & 1) { twin[position] = 'I'; } }
      std::string before;
      for (Size k = n; k < 12; ++k) { before += "GK"; } // (the later the protein, the earlier the peptide is in it)
      sequence = before + twin + "SHAREDPEPTIDEK" + sequence;
    }
    db.push_back({random[i].identifier, "", sequence});
  }
  db.push_back({"EMPTY_LAST", "", "GG"});
  return db;
}

// Two files: the peptides of the 12 proteins, and peptides of all of them (each 3rd one of the index, without some of their ions)
static vector<std::string> spectraFiles(const vector<FASTAFile::FASTAEntry>& db, const vector<std::string>& names, const Size every)
{
  VerSETest::Random random(5);
  vector<AASequence> peptides{AASequence::fromString("LLEQLLTNAGK"), AASequence::fromString("SHAREDPEPTIDEK")};
  VerSEAlgorithm algo;
  configure(algo, {});
  const VerSEAlgorithm::SearchContext context = algo.prepareContext(db, false);
  const auto& entries = context.fragment_index.getPeptides();
  for (Size i = 0; i < entries.size(); i += every) { peptides.push_back(context.fragment_index.reconstructModifiedSequence(entries[i], context.db)); }
  for (Size f = 0; f < names.size(); ++f)
  {
    PeakMap run;
    for (Size i = 0; i < (f == 0 ? peptides.size() : 2 + peptides.size() / 2); ++i)
    {
      MSSpectrum spectrum = VerSETest::probe(peptides[i], 2, random, i < 2 ? 0 : 3, 20);
      spectrum.setNativeID("spectrum=" + std::to_string(i));
      spectrum.setRT(double(i));
      run.addSpectrum(std::move(spectrum));
    }
    FileHandler().storeExperiment(names[f], run, {FileTypes::MZML});
  }
  return names;
}

START_TEST(VerSEParts, "$Id$")

START_SECTION(([EXTRA] generator, probe spectra and digest are the same on every platform))
{
  VerSETest::Random random(1); // splitmix64, computed apart
  TEST_TRUE(random.next() == 0x910A2DEC89025CC1ull)
  TEST_TRUE(random.next() == 0xBEEB8DA1658EEC67ull)
  TEST_TRUE(random.next() == 0xF893A2EEFB32555Eull)
  const auto db = VerSETest::proteins(2, 12, 7);
  TEST_STRING_EQUAL(db[0].sequence, "IFHERGWDGGET")
  TEST_STRING_EQUAL(db[1].sequence, "MFMAINVAELQS")
  TEST_STRING_EQUAL(VerSETest::digest({}), "cbf29ce484222325")
  TEST_STRING_EQUAL(VerSETest::digest({"b 2", "a 1"}), "a2a350a61397b58d")
  TEST_STRING_EQUAL(VerSETest::digest({"a 1", "b 2"}), "a2a350a61397b58d")
}
END_SECTION

START_SECTION(([EXTRA] the candidates of a small search on the CPU are the stored ones))
{
  // (their peptides, charges, isotope errors and matched peaks: no score)
  const auto db = VerSETest::proteins(60, 150, 3);
  FragmentIndex index;
  Param p = index.getParameters();
  p.setValue("gpu", "off");
  p.setValue("modifications:fixed", vector<std::string>{});
  p.setValue("modifications:variable", vector<std::string>{"Oxidation (M)", "Phospho (S)"});
  p.setValue("precursor:isotope_error_min", -1);
  p.setValue("precursor:isotope_error_max", 1);
  index.setParameters(p);
  index.build(db);
  VerSETest::Random random(9);
  vector<std::string> lines;
  for (Size i = 0; i < index.getPeptides().size(); i += 5)
  {
    const AASequence peptide = index.reconstructModifiedSequence(index.getPeptides()[i], db);
    FragmentIndex::SpectrumMatchesTopN candidates;
    index.querySpectrum(VerSETest::probe(peptide, 2 + int(i % 2), random, 4, 40), db, candidates);
    VerSETest::addHits(lines, "S" + std::to_string(i), candidates, index, db);
  }
  TEST_EQUAL(index.getPeptides().size(), 5526)
  TEST_EQUAL(lines.size(), 2942)
  TEST_STRING_EQUAL(VerSETest::digest(lines), "802d0cc210bd6048")
}
END_SECTION

START_SECTION(([EXTRA] the results do not depend on the parts of the database))
{
  const auto db = database(9);
  vector<std::string> files(2);
  NEW_TMP_FILE_EXT(files[0], "_0.mzML")
  NEW_TMP_FILE_EXT(files[1], "_1.mzML")
  spectraFiles(db, files, 3);
  const Searched whole = search(files, db, {{"database:chunk_size", 0}});
  TEST_EQUAL(whole.parts, 1)
  ABORT_IF(whole.psms.size() != 2 || whole.psms[0].size() < 20)
  // the case is there: more equal candidates than are kept, and a peptide of 12 proteins
  const vector<PeptideHit>& twins = whole.psms[0][0].getHits();
  ABORT_IF(twins.size() != 3)
  TEST_TRUE(twins[0].getScore() == twins[2].getScore())
  TEST_EQUAL(whole.psms[0][1].getHits()[0].getSequence().toString(), "SHAREDPEPTIDEK")
  TEST_EQUAL(whole.psms[0][1].getHits()[0].getPeptideEvidences().size(), 12)

  VerSETest::Cases cases;
  for (const auto& [part_size, parts] : {pair<int, Size>{1, 23}, {2, 12}, {3, 8}, {5, 5}, {8, 3}, {22, 2}}) // (22: the last part has no peptide)
  {
    const Searched in_parts = search(files, db, {{"database:chunk_size", part_size}});
    const std::string name = "parts of " + std::to_string(part_size) + " protein(s)";
    cases.check(name + ", their number", in_parts.parts, parts);
    cases.check(name + ", same results", in_parts.sameAs(whole), true);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] mass partitions are refused where they would change the results))
{
  const vector<FASTAFile::FASTAEntry> db{{"P", "", "MPEPTIDESK"}};
  const auto of_length = [](const Size n) { return vector<FASTAFile::FASTAEntry>{{"P", "", std::string(n, 'K')}}; };
  struct Index : FragmentIndex { using FragmentIndex::validatePartition; };
  const auto refused = [&](const Values& values, const vector<FASTAFile::FASTAEntry>& proteins, const Size part_size = 1, const float width = 64) -> std::string
  {
    Index index;
    Param p = index.getParameters();
    p.setValue("precursor:mass_tolerance_lower", 20.0);
    p.setValue("precursor:mass_tolerance_upper", 20.0);
    p.setValue("precursor:mass_tolerance_unit", "ppm");
    p.setValue("peptide:deduplicate", "true");
    for (const auto& [name, value] : values) { p.setValue(name, value); }
    index.setParameters(p);
    try { index.validatePartition(proteins, part_size, width); }
    catch (const Exception::InvalidParameter& e) { return e.what(); }
    return "";
  };
  const Values open{{"precursor:mass_tolerance_lower", 100.0}, {"precursor:mass_tolerance_upper", 100.0}, {"precursor:mass_tolerance_unit", "Da"}};
  VerSETest::Cases cases;
  cases.check("a closed search", refused({}, db), "");
  cases.check("a protein of 65,535 residues", refused({}, of_length(65535)), "");
  cases.check("a protein of 65,536 residues", refused({}, of_length(65536)), "Protein exceeds peptide offset range");
  cases.check("parts of 0 proteins", refused({}, db, 0), "Mass routing requires a positive database:chunk_size");
  cases.check("a width below 1", refused({}, db, 1, 0.5f), "Mass routing requires a positive mass bin width");
  cases.check("duplicate peptides", refused({{"peptide:deduplicate", "false"}}, db), "Mass routing requires peptide:deduplicate=true");
  cases.check("an open search", refused(open, db), "Mass routing requires a closed search");
  cases.check("semi-specific peptides", refused({{"peptide:enzyme_specificity", "semi"}}, db), "Mass routing requires full enzyme specificity");
  cases.check("peptides above 10,000 Da", refused({{"peptide:max_mass", 10001}}, db), "Mass routing requires peptide:max_mass <= 10000");
  cases.check("Acetyl (Protein N-term)", refused({{"modifications:variable", vector<std::string>{"Acetyl (Protein N-term)"}}}, db),
              "Protein-terminal variable modifications require conventional partitioning");
  TEST_STRING_EQUAL(cases.failed, "")

  // the search
  vector<std::string> files(1);
  NEW_TMP_FILE_EXT(files[0], ".mzML")
  const auto proteins = database(0);
  spectraFiles(proteins, files, 3);
  const auto search_refused = [&](Values values) -> std::string
  {
    values.insert({{"database:partition_strategy", "mass"}, {"database:chunk_size", 2}});
    try { search(files, proteins, values); }
    catch (const Exception::InvalidParameter& e) { return e.what(); }
    return "";
  };
  cases.check("search", search_refused({}), "");
  cases.check("search with a calibration", search_refused({{"calibration:enabled", "true"}}), "Mass routing requires calibration to be disabled");
  cases.check("open search", search_refused(open), "Mass routing requires a closed search");
  cases.check("search without parts", search_refused({{"database:chunk_size", 0}}), "Mass routing requires positive database:chunk_size");
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] mass ranges reserve every part and decline when a skewed range exceeds its budget))
{
  using Internal::VerSEAlgorithmHelpers::peptideMassRangeEnds;
  std::vector<FragmentIndex::Peptide> peptides;
  for (Size i = 0; i < 6; ++i) { peptides.emplace_back(0, 0, std::pair<uint16_t, uint16_t>{0, 1}, 100.0f); }
  TEST_TRUE(peptideMassRangeEnds(peptides, 3, 2) == std::vector<Size>({2, 4, 6}))
  TEST_TRUE(peptideMassRangeEnds(peptides, 3, 1).empty())
  TEST_TRUE(peptideMassRangeEnds(peptides, 7, 6).empty())
  TEST_TRUE(peptideMassRangeEnds({}, 3, 6).empty())

  peptides.back().precursor_mz_ = 10000.0f;
  TEST_TRUE(peptideMassRangeEnds(peptides, 3, 4) == std::vector<Size>({4, 5, 6}))
  TEST_TRUE(peptideMassRangeEnds(peptides, 3, 3).empty())
  TEST_TRUE(peptideMassRangeEnds(peptides, 6, 1) == std::vector<Size>({1, 2, 3, 4, 5, 6}))
}
END_SECTION

#ifndef _WIN32 // DatabaseParts_ is private implementation code, not an exported Windows DLL class.
START_SECTION(([EXTRA] CPU searches reuse mass ranges across file groups and fall back when a range is too large))
{
  const auto db = database(9);
  vector<std::string> files(2);
  NEW_TMP_FILE_EXT(files[0], "_0.mzML")
  NEW_TMP_FILE_EXT(files[1], "_1.mzML")
  spectraFiles(db, files, 3);

  struct GroupedSearch : VerSEAlgorithm
  {
    struct Result
    {
      std::vector<PeptideIdentificationList> psms;
      std::vector<Size> last_part_proteins;
      std::vector<ExitCodes> exit_codes;
    };

    Result run(const std::vector<FASTAFile::FASTAEntry>& db, const vector<std::string>& files, std::optional<Size> mass_limit)
    {
      SearchContext ctx;
      ctx.db = db;
      SharedSearchStats stats;
      DatabaseParts_ parts(*this, ctx, stats, files, 1);
      // Make the protein path release its cached peptides at the end of each pass.
      parts.keepPeptides(std::numeric_limits<size_t>::max() / 2, 0);
      if (mass_limit) { parts.divideByMass(1000000, *mass_limit); }
      Result result;
      for (Size i = 0; i < files.size(); ++i)
      {
        const Size end = parts.search(i, [&](Size file)
        {
          PeakMap spectra;
          FileHandler().loadExperiment(files[file], spectra, {FileTypes::MZML});
          return spectra;
        }, [](Size) { return false; }, 1);
        if (end != i + 1) throw std::logic_error("Expected one input per group");
        in_parts_ = parts.take(i);
        result.last_part_proteins.push_back(in_parts_->last_part.size());
        PeakMap spectra = std::move(in_parts_->spectra);
        std::vector<ProteinIdentification> proteins;
        auto& psms = result.psms.emplace_back();
        result.exit_codes.push_back(search(spectra, ctx, proteins, psms));
        for (auto& psm : psms) { psm.setIdentifier(""); }
      }
      return result;
    }
  };

  const bool memory_known = VerSEResources::availableMemory() > (size_t(1) << 20);
  for (const std::string mode : {"off", "none", "curve"})
  {
    GroupedSearch engine;
    configure(engine, {{"database:chunk_size", 8}, {"calibration:enabled", mode == "off" ? "false" : "true"},
                       {"calibration:recalibrate", mode == "off" ? "none" : mode}});
    const auto protein = engine.run(db, files, std::nullopt);
    const auto fallback = engine.run(db, files, 1);
    TEST_TRUE(protein.exit_codes == std::vector<VerSEAlgorithm::ExitCodes>(2, VerSEAlgorithm::ExitCodes::EXECUTION_OK))
    ABORT_IF(protein.psms.size() != 2 || protein.psms[0].empty())
    TEST_TRUE(fallback.exit_codes == protein.exit_codes)
    TEST_TRUE(fallback.last_part_proteins == protein.last_part_proteins)
    TEST_TRUE(fallback.psms == protein.psms)
    if (memory_known)
    {
      const auto ranges = engine.run(db, files, 1000000);
      TEST_TRUE(ranges.exit_codes == protein.exit_codes)
      TEST_TRUE(ranges.last_part_proteins == std::vector<Size>(2, db.size()))
      TEST_TRUE(ranges.psms == protein.psms)
    }
  }
}
END_SECTION
#endif

START_SECTION(([EXTRA] independent part builders preserve coordinates and propagate a failed part))
{
  struct IndependentParts : VerSEAlgorithm
  {
    using VerSEAlgorithm::gpusOfParts_;
    using VerSEAlgorithm::indexPartsBeside_;
    Param fragmentParameters() const { return fragmentIndexParameters_(false); }
  } engine;

  configure(engine, {{"database:chunk_size", 8}, {"calibration:enabled", "true"}, {"calibration:min_psms", 3}});
  VerSEAlgorithm::SearchContext ctx;
  ctx.db = database(9);
  const Size parts = 3;
  const std::vector<std::vector<int>> no_devices(parts);
  const Param parameters = engine.fragmentParameters();
  engine.indexPartsBeside_(ctx, parameters, no_devices, 0, 2, "independent CPU part builders");
  for (Size i = 0; i < parts; ++i)
  {
    FragmentIndex& built = ctx.indexOfPart(i);
    const auto proteins = ctx.proteinsOfPart(i);
    TEST_TRUE(built.isBuiltFrom(proteins))
    TEST_TRUE(!built.getPeptides().empty())
    for (const auto& peptide : built.getPeptides()) { TEST_TRUE(peptide.protein_idx < proteins.size()) }
  }

  const size_t available = VerSEResources::availableMemory();
  if (available > 0)
  {
    const auto devices = engine.gpusOfParts_(ctx.fragment_index, {}, 2, std::numeric_limits<size_t>::max() / 4, {});
    TEST_TRUE(devices.empty())
  }

  // The same CPU-built indexes can be searched side by side, including the calibration pass.
  std::string file;
  NEW_TMP_FILE_EXT(file, ".mzML")
  spectraFiles(ctx.db, {file}, 3);
  PeakMap spectra;
  FileHandler().loadExperiment(file, spectra, {FileTypes::MZML});
  PeakMap reference_spectra = spectra;
  VerSEAlgorithm reference;
  configure(reference, {{"calibration:enabled", "true"}, {"calibration:min_psms", 3}});
  std::vector<ProteinIdentification> expected_proteins, observed_proteins;
  PeptideIdentificationList expected, observed;
  TEST_TRUE(reference.search(reference_spectra, ctx.db, expected_proteins, expected) == VerSEAlgorithm::ExitCodes::EXECUTION_OK)
  ctx.release_fragment_index_after_scoring = true;
  TEST_TRUE(engine.search(spectra, ctx, observed_proteins, observed) == VerSEAlgorithm::ExitCodes::EXECUTION_OK)
  ABORT_IF(expected.empty() || observed.size() != expected.size())
  for (auto& id : expected) { id.setIdentifier(""); }
  for (auto& id : observed) { id.setIdentifier(""); }
  TEST_TRUE(observed == expected)
  for (Size i = 0; i < parts; ++i) { TEST_FALSE(ctx.indexOfPart(i).isBuild()) }

  ctx.db[8].sequence = std::string(65536, 'A'); // too long for the peptide coordinates of part 2
  TEST_EXCEPTION(Exception::InvalidParameter, engine.indexPartsBeside_(ctx, parameters, no_devices, 0, 2, "invalid second part"))
}
END_SECTION

START_SECTION(([EXTRA] bounded peptide lists decline before building a whole index))
{
  const auto db = database(4);
  struct BoundedIndex : FragmentIndex
  {
    using FragmentIndex::partPeptides;
  } index;
  Param p = index.getParameters();
  p.setValue("gpu", "off");
  index.setParameters(p);
  const auto all = index.partPeptides(db);
  ABORT_IF(all.peptides.size() < 2)
  const auto declined = index.partPeptides(db, all.peptides.size() - 1);
  TEST_TRUE(declined.peptides.empty())
  TEST_FALSE(index.isBuild())
  const auto within_limit = index.partPeptides(db, all.peptides.size());
  TEST_EQUAL(within_limit.peptides.size(), all.peptides.size())
}
END_SECTION

#ifdef VERSE_GPU_TESTS
START_SECTION(([EXTRA] a GPU setup failure keeps the peptide mass range on the CPU))
{
  struct RangeIndex : FragmentIndex
  {
    using FragmentIndex::partPeptides;
    using FragmentIndex::buildAgain;
    static void enableFault()
    {
      gpuTestHooks_().small_auto = true;
      gpuTestHooks_().setup_fault = true;
    }
    ~RangeIndex() { gpuTestHooks_() = {}; }
  } index;
  const auto db = database(4);
  Param p = index.getParameters();
  p.setValue("gpu", "auto");
  index.setParameters(p);
  auto range = index.partPeptides(db);
  ABORT_IF(range.peptides.size() < 2)
  const auto retained = range.peptides.back();
  range.peptides.assign(1, retained);
  range.fragment_bound = 0; // the fragment bound is computed from the kept range
  RangeIndex::enableFault();
  index.buildAgain(db, std::move(range));
  TEST_TRUE(index.plan().find("the GPU failed") != std::string::npos)
  TEST_FALSE(index.isWithoutFragments())
  TEST_TRUE(index.getNumFragments() > 0)
  TEST_EQUAL(index.getPeptides().size(), 1)
  ABORT_IF(index.getPeptides().empty())
  TEST_EQUAL(index.getPeptides().front().precursor_mz_, retained.precursor_mz_)
  TEST_EQUAL(index.getPeptides().front().protein_idx, retained.protein_idx)
}
END_SECTION

START_SECTION(([EXTRA] parts planned for the memory of a device give the results of the same parts set by hand))
{
  // A device of 12 or 24 GiB is told to the plan. A quarter of it holds this small database: but as the free memory holds a share of
  // the peptides only, the parts are planned again (on Metal with 12 GiB at once, which leaves nothing by the total memory). With
  // 'always': 'auto' plans no device for so few fragments.
  struct Hooks : FragmentIndex
  {
    static void set(const size_t total_memory, const size_t free_peptides)
    {
      gpuTestHooks_() = {};
      gpuTestHooks_().small_auto = true;
      gpuTestHooks_().total_memory = total_memory;
      gpuTestHooks_().free_peptides = free_peptides;
    }
    ~Hooks() { gpuTestHooks_() = {}; }
  } reset;
  const auto db = database(100);
  vector<std::string> files(2);
  NEW_TMP_FILE_EXT(files[0], "_0.mzML")
  NEW_TMP_FILE_EXT(files[1], "_1.mzML")
  spectraFiles(db, files, 7);
  const Searched on_cpu = search(files, db, {});
  TEST_STRING_EQUAL(on_cpu.on_device, "none")
  VerSETest::Cases cases;
  std::set<Size> planned_parts;
  for (const size_t gib : {12, 24})
  {
    for (const int percent : {80, 50, 40})
    {
      const std::string name = std::to_string(gib) + " GiB, free for " + std::to_string(percent) + " %";
      Hooks::set(gib << 30, on_cpu.indexed_peptides * percent / 100);
      const Searched planned = search(files, db, {{"gpu", "always"}});
      Hooks::set(std::numeric_limits<size_t>::max(), std::numeric_limits<size_t>::max());
      planned_parts.insert(planned.parts);
      cases.check(name + ", planned: spectra on the device", planned.on_device, "all");
      cases.check(name + ", planned: results of the CPU", planned.sameAs(on_cpu), true);
      for (const std::string gpu : {"always", "auto", "off"})
      {
        const Searched by_hand = search(files, db, {{"gpu", gpu}, {"database:chunk_size", Int(planned.part_size)}});
        cases.check(name + ", by hand, " + gpu + ": parts", by_hand.parts, planned.parts);
        cases.check(name + ", by hand, " + gpu + ": spectra on the device", by_hand.on_device, gpu == "off" ? "none" : "all");
        cases.check(name + ", by hand, " + gpu + ": results of the CPU", by_hand.sameAs(on_cpu), true);
      }
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
  TEST_TRUE(planned_parts == std::set<Size>({2, 3, 4}))
}
END_SECTION
#endif

END_TEST
