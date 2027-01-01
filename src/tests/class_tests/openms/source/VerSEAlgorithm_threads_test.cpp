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
#include <OpenMS/ANALYSIS/ID/VERSE/VerSEResources.h>
///////////////////////////////

#include <OpenMS/SYSTEM/SysInfo.h>

#include "../../../../openms/source/ANALYSIS/ID/VERSE/OmpRootThread.h"

#include <algorithm>
#include <atomic>
#include <exception>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace OpenMS;
using namespace OpenMS::VerSETest;
using namespace std;
using Internal::VerSEAlgorithmHelpers::OmpRootThread; // (a std::thread that ran OpenMP tasks must not end: libomp)

// Searches of several files, several searches at once, and the errors of their threads

using Result = VerSEAlgorithm::MultiFileSearchResult;
using Files = vector<std::string>;

static Result search(const Files& files, const vector<FASTAFile::FASTAEntry>& db, const Values& values = {}, const VerSEAlgorithm::FileResultConsumer& consumer = {},
                     bool concurrent = false)
{
  VerSEAlgorithm algo;
  configure(algo, values);
  if (consumer) { algo.setFileResultConsumer(consumer, concurrent); }
  return algo.searchWithModificationAnalysis(files, db, vector<std::string>{}, "", false);
}

// The results of the files of a search as text
static vector<std::string> texts(const Result& result)
{
  vector<std::string> all;
  for (const auto& file : result.per_file) { all.push_back(text(file)); }
  return all;
}

// The file names of @p files that @p places lists
static Files pick(const Files& files, const vector<Size>& places)
{
  Files picked;
  for (const Size place : places) { picked.push_back(files[place]); }
  return picked;
}

START_TEST(VerSEAlgorithm_threads, "$Id$")

// 9 files, the first one ten times as large as the others: it is searched while the others are read
const vector<FASTAFile::FASTAEntry> db = proteins(20, 120, 21);
const Peptides peptides(db);
Files files(9);
NEW_TMP_FILE_EXT(files[0], "_0.mzML")
NEW_TMP_FILE_EXT(files[1], "_1.mzML")
NEW_TMP_FILE_EXT(files[2], "_2.mzML")
NEW_TMP_FILE_EXT(files[3], "_3.mzML")
NEW_TMP_FILE_EXT(files[4], "_4.mzML")
NEW_TMP_FILE_EXT(files[5], "_5.mzML")
NEW_TMP_FILE_EXT(files[6], "_6.mzML")
NEW_TMP_FILE_EXT(files[7], "_7.mzML")
NEW_TMP_FILE_EXT(files[8], "_8.mzML")
for (Size i = 0; i < files.size(); ++i) { FileHandler().storeExperiment(files[i], run(peptides, i == 0 ? 300 : 30, i == 0 ? 60 : 6, 100 + i), {FileTypes::MZML}); }
std::string broken; // starts as a mzML file
NEW_TMP_FILE_EXT(broken, "_broken.mzML")
std::ofstream(broken) << "<?xml version=\"1.0\" encoding=\"ISO-8859-1\"?>\n<mzML xmlns=\"http://psi.hupo.org/ms/mzml\" version=\"1.1.0\">\n<run id=\"r\"><spectrumList count=\"1\"><spec";

// each file on its own, with one thread
vector<std::string> alone;
{
  const ScopedThreads one(1);
  for (const std::string& file : files) { alone.push_back(texts(search({file}, db))[0]); }
}

START_SECTION(([EXTRA] a file has the results of its own search with any number of files beside it and of threads, and is taken in file order))
{
  Cases cases;
  const auto check = [&](const Size n_files, const int threads)
  {
    const ScopedThreads scope(threads);
    std::string taken;
    const Files some(files.begin(), files.begin() + n_files);
    const Result result = search(some, db, {}, [&taken](Size i, const VerSEAlgorithm::SearchResult&) { taken += std::to_string(i) + " "; });
    const std::string name = std::to_string(n_files) + " files, " + std::to_string(threads) + " threads";
    cases.check(name + ", their number", result.per_file.size(), n_files);
    std::string expected;
    for (Size i = 0; i + 1 < n_files; ++i) { expected += std::to_string(i) + " "; } // (the last one is left to the caller)
    cases.check(name + ", order", taken, expected);
    const vector<std::string> found = texts(result);
    for (Size i = 0; i < found.size(); ++i) { cases.check(name + ", file " + std::to_string(i), found[i] == alone[i], true); }
  };
  TEST_TRUE(alone[0].find("<PeptideHit ") != std::string::npos && alone[8].find("<PeptideHit ") != std::string::npos)
  TEST_FALSE(alone[1] == alone[2])
  for (const int threads : {1, 2, 11, 12, 13}) { check(3, threads); } // (from 12 threads on, several files are searched at a time)
  for (const Size n_files : {1, 2, 8, 9}) { check(n_files, 12); }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] a file that cannot be read: the search says so, and the files before it have been taken with their results))
{
  Cases cases;
  for (const int threads : {2, 12})
  {
    const ScopedThreads scope(threads);
    for (Size bad = 0; bad <= 4; ++bad) // the place of the file, 4: all of them
    {
      Files some = pick(files, {1, 2, 3, 4});
      for (Size i = 0; i < 4; ++i) { if (bad == i || bad == 4) { some[i] = broken; } }
      const std::string name = std::to_string(threads) + " threads, bad file " + std::to_string(bad);
      std::string taken, error = "none";
      bool same = true;
      try
      {
        search(some, db, {}, [&](Size i, const VerSEAlgorithm::SearchResult& result)
        {
          taken += std::to_string(i) + " ";
          same = same && text(result) == alone[1 + i];
        });
      }
      catch (const Exception::ParseError&) { error = "ParseError"; }
      catch (const std::exception& e) { error = e.what(); }
      std::string expected;
      for (Size i = 0; i < bad % 4; ++i) { expected += std::to_string(i) + " "; }
      cases.check(name, error, "ParseError");
      cases.check(name + ", taken", taken, expected);
      cases.check(name + ", their results", same, true);
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] every file has the exit code of its search, and the whole search the first one that is not OK))
{
  // (a database without a peptide is none for the protein mapping)
  const ScopedThreads threads(12);
  const Result result = search(pick(files, {1, 2, 3}), {}, {{"decoys", "ignore"}});
  TEST_EQUAL(result.per_file.size(), 3)
  for (const auto& file : result.per_file) { TEST_TRUE(file.exit_code == VerSEAlgorithm::ExitCodes::INPUT_FILE_EMPTY) }
  TEST_TRUE(result.aggregate.exit_code == VerSEAlgorithm::ExitCodes::INPUT_FILE_EMPTY)
  TEST_TRUE(search({}, db).aggregate.exit_code == VerSEAlgorithm::ExitCodes::INPUT_FILE_EMPTY)
  TEST_TRUE(search(pick(files, {1, 2}), db).aggregate.exit_code == VerSEAlgorithm::ExitCodes::EXECUTION_OK)
}
END_SECTION

START_SECTION(([EXTRA] no more files are in flight than planned))
{
  Cases cases;
  for (const int threads : {1, 4, 12, 16})
  {
    const ScopedThreads scope(threads);
    std::atomic<int> now{0}, most{0};
    VerSEAlgorithm algo;
    configure(algo);
    algo.setFileResultConsumer(CountedConsumer(now, most));
    const int before = now;
    most = before;
    Files many = files;
    many.insert(many.end(), files.begin() + 1, files.begin() + 4);
    TEST_EQUAL(algo.searchWithModificationAnalysis(many, db, vector<std::string>{}, "", false).per_file.size(), 12)
    // (up to 11 threads, a file after the other, without a copy; at most 3 without a GPU)
    const int planned = threads < 12 ? 0 : int(std::min<Size>(3, VerSEResources::filesInFlight(12, threads).most));
    const std::string name = std::to_string(threads) + " threads";
    cases.check(name + ", at most", most - before <= planned, true);
    cases.check(name + ", several", most - before > 1, planned > 1);
    cases.check(name + ", all released", now, before);
    STATUS(name << ": " << most - before << " files in flight, " << planned << " planned")
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] searches that start, fail and end in quick succession neither hang nor change a result))
{
  // (a hang is found by the time limit of ctest; an exception of the consumer is its own affair)
  // Who calls the consumer depends on the threads: the main thread, a helper that comes on top (as many threads as CPUs) or one that
  // has two threads of the main thread for that time (from as many threads as cores on, if there are more CPUs)
  vector<int> numbers{12};
#ifdef _OPENMP
  numbers = {12, std::max(12, omp_get_num_procs()), std::max(12, int(SysInfo::getAvailablePhysicalCores()))};
#endif
  Cases cases;
  Random random(77);
  for (int round = 0; round < 60; ++round)
  {
    const ScopedThreads threads(numbers[round / 4 % numbers.size()]);
    Files some;
    vector<Size> places;
    for (Size n = 2 + random.below(4); places.size() < n;)
    {
      places.push_back(1 + random.below(8));
      some.push_back(files[places.back()]);
    }
    const Size kind = round % 4, at = random.below(some.size());
    if (kind == 1) { some[at] = broken; }
    const std::string name = "round " + std::to_string(round);
    std::string outcome = "done";
    try
    {
      std::atomic<Size> taken{0};
      const Result result = search(some, db, {}, [&](Size i, const VerSEAlgorithm::SearchResult&)
      {
        ++taken;
        if (kind == 2 && i == at) { throw Exception::InvalidValue(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION, "the consumer", "gives up"); }
      }, round % 8 < 4);
      cases.check(name + ", taken", taken, some.size() - 1);
      const vector<std::string> found = texts(result);
      for (Size i = 0; i < found.size(); ++i) { cases.check(name + ", file " + std::to_string(i), found[i] == alone[places[i]], true); }
    }
    catch (const Exception::ParseError&) { outcome = "ParseError"; }
    cases.check(name, outcome, kind == 1 ? "ParseError" : "done");
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] of the errors of a parallel loop the one of the first spectrum reaches the caller))
{
  // PSMs of which some have a label that is none. The best hits before the first of them without a score have their q-value: they tell
  // which error was kept
  const ScopedThreads threads(8);
  Random random(3);
  Cases cases;
  for (int round = 0; round < 20; ++round)
  {
    PeptideIdentificationList psms;
    psms.resize(20000);
    for (Size i = 0; i < psms.size(); ++i)
    {
      PeptideHit hit(1.0, 1, 2, AASequence::fromString("PEPTIDE"));
      hit.setMetaValue("target_decoy", "target");
      if (i % 2 == 0) { hit.setMetaValue("percolator_score", 1.0); }
      psms[i].setHits({hit});
    }
    Size first = psms.size();
    for (int n = 0; n < 12; ++n)
    {
      const Size i = 2 * random.below(psms.size() / 2);
      psms[i].getHits()[0].setMetaValue("target_decoy", "neither");
      first = std::min(first, i);
    }
    const std::string name = "round " + std::to_string(round);
    bool thrown = false;
    try { VerSEAlgorithm::stratumQValues(psms); }
    catch (const Exception::BaseException&) { thrown = true; }
    cases.check(name + ", thrown", thrown, true);
    Size with_q_value = 0, last = 0;
    for (Size i = 1; i < psms.size(); i += 2)
    {
      if (psms[i].getHits()[0].metaValueExists("stratum_q_value")) { ++with_q_value; last = i; }
    }
    cases.check(name + ", number of PSMs before the error", with_q_value, first / 2);
    cases.check(name + ", the last of them", last, first == 0 ? 0 : first - 1);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] copies of an algorithm search and plan at the same time as on their own))
{
  using Internal::VerSEAlgorithmHelpers::Processor;
  TEST_TRUE(Processor::count(1) >= 1)
  TEST_EQUAL(Processor::count(std::numeric_limits<int>::max()), 1)
  // (one object does not: two of its searches write the parts it plans)
  const ScopedThreads threads(4);
  VerSEAlgorithm algo;
  configure(algo);
  VerSEAlgorithm in_parts(algo); // of the same parameters but one
  Param p = in_parts.getParameters();
  p.setValue("database:chunk_size", 7);
  in_parts.setParameters(p);
  const auto one = [&](const VerSEAlgorithm& original, const Size file, std::string& found)
  {
    const ScopedThreads two(2);
    const VerSEAlgorithm copy(original);
    for (int round = 0; round < 5; ++round) { found = text(copy.searchWithModificationAnalysis(Files{files[file]}, db, vector<std::string>{}, "", false).per_file[0]); }
  };
  std::string first, second, third;
  const auto launch = [&](const VerSEAlgorithm& original, const Size file, std::string& found, std::thread::id& id)
  {
    return OmpRootThread([&, file]() { id = std::this_thread::get_id(); one(original, file, found); }, 2);
  };
  std::thread::id a_id, b_id;
  OmpRootThread a = launch(algo, 1, first, a_id), b = launch(in_parts, 2, second, b_id);
  one(algo, 3, third);
  a.join();
  b.join();
  TEST_FALSE(a.joinable())
  TEST_FALSE(b.joinable())
#if defined(_OPENMP) && (defined(KMP_VERSION_MAJOR) || !defined(OPENMS_WINDOWSPLATFORM))
  // Both workers have run the same OpenMP team size. An idle one can serve another search.
  std::thread::id reused_id;
  auto reused = launch(in_parts, 2, second, reused_id);
  reused.join();
  TEST_TRUE(reused_id == a_id || reused_id == b_id)
#endif
  TEST_TRUE(first == alone[1])
  TEST_TRUE(second == alone[2])
  TEST_TRUE(third == alone[3])
}
END_SECTION

START_SECTION(([EXTRA] files with the same peptides share one protein mapping cache and get the same proteins))
{
  const ScopedThreads threads(12);
  Cases cases;
  for (int round = 0; round < 5; ++round)
  {
    const bool in_parts = round == 4; // (then the proteins are looked up in the table of the places where a peptide may start)
    std::ostringstream log;
    getGlobalLogDebug().insert(log);
    const Result result = search(Files(8, files[1]), db, in_parts ? Values{{"database:chunk_size", 14}} : Values{});
    getGlobalLogDebug().remove(log);
    const std::string name = "round " + std::to_string(round);
    const vector<std::string> found = texts(result);
    for (Size i = 0; i < found.size(); ++i) { cases.check(name + ", copy " + std::to_string(i), found[i] == alone[1], true); }
    cases.check(name + ", computed once", log.str().find(" computed once and reused by 7 of 8 searches") != std::string::npos, true);
    cases.check(name + ", table", log.str().find(" and the site-start table (") != std::string::npos, in_parts);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

END_TEST
