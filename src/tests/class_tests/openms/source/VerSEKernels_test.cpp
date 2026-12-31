// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer: Oliver Kohlbacher $
// $Authors: Oliver Kohlbacher $
// --------------------------------------------------------------------------

#include <OpenMS/CONCEPT/ClassTest.h>
#include <OpenMS/test_config.h>
#include <OpenMS/VerSEKernelCases.h>

///////////////////////////////
#include <OpenMS/ANALYSIS/ID/FragmentIndex.h>
#include <OpenMS/ANALYSIS/ID/VERSE/VerSEAlgorithm.h>
///////////////////////////////

#include <OpenMS/METADATA/PeptideIdentificationList.h>
#include <OpenMS/METADATA/ProteinIdentification.h>

#include <algorithm>
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

using namespace OpenMS;
using namespace OpenMS::VerSETest;
using namespace std;

// The cases of VerSEKernelCases.h: on the CPU against their digests, and in a build with ENABLE_VERSE_GPU_TESTS on the device against the CPU.

// The hits of the spectra of a case, as lines, for each of its fragment tolerances one after the other
using Hits = std::vector<std::vector<std::string>>;

static std::vector<FragmentIndex::Tolerances> tolerances(const KernelInput& in, const KernelIndex& index)
{
  std::vector<FragmentIndex::Tolerances> all{index.getTolerances()};
  for (const float tolerance : in.then)
  {
    all.push_back(all[0]);
    all.back().fragment = tolerance;
  }
  return all;
}

static bool electron(const KernelInput& in, Size i) { return !in.electron.empty() && in.electron[i] != 0; }

static Hits onCpu(const KernelInput& in, const std::string& name)
{
  const Size n = in.spectra.size();
  KernelIndex index(in, "off");
  Hits hits;
  for (const FragmentIndex::Tolerances& t : tolerances(in, index))
  {
    const Size first = hits.size();
    hits.resize(first + n);
#pragma omp parallel for schedule(dynamic, 16)
    for (SignedSize i = 0; i < SignedSize(n); ++i)
    {
      FragmentIndex::SpectrumMatchesTopN sms;
      index.querySpectrum(in.spectra[i], in.db, sms, electron(in, i), &t);
      addHits(hits[first + i], name + ' ' + std::to_string(first + i), sms, index, in.db);
    }
  }
  return hits;
}

#ifdef VERSE_GPU_TESTS
// How the device searches: without a fragment index, with one that the GPU or the CPU (Metal) builds, or with one but no peptide records
struct Way
{
  std::string name;
  int device_index;
  bool streamed;
};
static const std::vector<Way> ways{{"counting kernel", 0, false}, {"index", 1, false},
#ifdef __APPLE__
                                   {"index by the CPU", 2, false}
#else
                                   {"index without records", 1, true}
#endif
};

// The case @p in on the device: what is not as on the CPU (@p expected) or as the case says
static void onDevice(const KernelInput& in, const std::string& name, const Hits& expected, Cases& cases)
{
  const bool open = in.params.getValue("precursor:mass_tolerance_unit") == "Da" && double(in.params.getValue("precursor:mass_tolerance_upper")) > 1.0;
  std::string entries; // of the index, however it was built
  for (const Way& way : ways)
  {
    if (open && way.device_index != 0) { continue; }
    const std::string which = name + ", " + way.name;
    KernelIndex::hooks() = {};
    KernelIndex::hooks().device_index = way.device_index;
    KernelIndex::hooks().index_streamed = way.streamed;
    KernelIndex::hooks().batch_fault_every = in.batch_fault_every;
    if (in.batch_fault_every > 0) { KernelIndex::hooks().open_batch = 2048; } // (as the spectra of the cases are counted)
    KernelIndex::hooks().open_buffer_fault = in.open_buffer_fault;
    const LogText log({&getGlobalLogWarn(), &getGlobalLogDebug()});
    std::string plan;
    {
      KernelIndex index(in, "always");
      cases.check(which + ": on the device", open || index.isWithoutFragments(), true);
      const std::string with = "with a fragment index of ";
      plan = index.plan();
      const Size at = plan.find(with);
      if (way.device_index != 0 && in.indexed >= 0) { cases.check(which + ": index", at != std::string::npos, in.indexed == 1); }
      if (at != std::string::npos)
      {
        const std::string n = plan.substr(at + with.size(), plan.find(' ', at + with.size()) - at - with.size());
        if (entries.empty()) { entries = n; }
        cases.check(which + ": fragments of the index", n, entries);
      }
      index.use(in, "auto"); // ('always': a batch that fails twice is an error)
      const Size n = in.spectra.size();
      const Size empty = std::count_if(in.spectra.begin(), in.spectra.end(), [](const MSSpectrum& spectrum) { return spectrum.empty(); }); // (no query)
      std::vector<char> electron_ions(n);
      for (Size i = 0; i < n; ++i) { electron_ions[i] = electron(in, i); }
      Size first = 0;
      for (const FragmentIndex::Tolerances& t : tolerances(in, index))
      {
        for (Size time = 0; time < in.times; ++time)
        {
          std::vector<FragmentIndex::SpectrumMatchesTopN> sms;
          std::vector<char> done;
          const Size handled = index.querySpectraOnGPU(in.spectra, in.db, electron_ions, sms, done, [](Size, Size) {}, nullptr, &t);
          cases.check(which + ": spectra done", handled, n - empty - in.left);
          Size differ = 0;
          std::string example;
          for (Size i = 0; i < n; ++i)
          {
            if (done[i] == 0) { continue; }
            std::vector<std::string> lines;
            addHits(lines, name + ' ' + std::to_string(first + i), sms[i], index, in.db);
            if (lines == expected[first + i]) { continue; }
            ++differ;
            Size k = 0;
            for (; k < lines.size() && k < expected[first + i].size() && lines[k] == expected[first + i][k];) { ++k; }
            if (example.empty())
            {
              example = "spectrum " + std::to_string(i) + " hit " + std::to_string(k) + ": '" + (k < lines.size() ? lines[k] : "none") + "' instead of '"
                        + (k < expected[first + i].size() ? expected[first + i][k] : "none") + "'";
            }
          }
          cases.check(which + ": spectra with other hits", std::to_string(differ) + (differ > 0 ? " (" + example + ")" : ""), "0");
        }
        first += n;
      }
    } // (the device logs what it did when its index goes)
    KernelIndex::hooks() = {};
    const std::string text = plan + log.str();
    if (in.log.empty()) { cases.check(which + ": a failure in the log", text.find(" failed") != std::string::npos, false); }
    else { cases.check(which + ": '" + in.log + "' in the log", text.find(in.log) != std::string::npos, true); }
    if (way.device_index != 0 && !in.index_log.empty()) { cases.check(which + ": '" + in.index_log + "' in the log", text.find(in.index_log) != std::string::npos, true); }
    if (way.device_index != 0 && !way.streamed && in.index_again) { cases.check(which + ": index used again", text.find("GPU fragment index used again") != std::string::npos, true); }
    if (way.device_index == 0 && in.undecoded >= 0)
    {
      const std::string decoded = "modifications decoded for all but ";
      const Size at = text.find(decoded);
      cases.check(which + ": peptides whose modifications are not decoded", at == std::string::npos ? -1 : std::stol(text.substr(at + decoded.size())), long(in.undecoded));
    }
#ifndef __APPLE__
    if (way.device_index == 0 && in.jobs >= 0)
    {
      unsigned long blocks[4] = {}, dense = 0;
      const Size at = text.find("counting kernel: ");
      const int read = at == std::string::npos ? 0 : std::sscanf(text.c_str() + at, "counting kernel: %lu, %lu, %lu and %lu blocks launched with 1, 2, 3 and 4 of them per SM "
                                                                 "(queries of up to %*d, %*d, %*d and %*d windows), %lu for queries of more", &blocks[0], &blocks[1], &blocks[2], &blocks[3], &dense);
      cases.check(which + ": numbers in the line of the counting kernel", read, 5);
      cases.check(which + ": blocks", SignedSize(blocks[0] + blocks[1] + blocks[2] + blocks[3] + dense), in.jobs);
      cases.check(which + ": blocks for many windows", SignedSize(dense), in.dense);
    }
#endif
  }
}

// The PSMs of a whole search of the spectra of @p in; @p scored: the spectra whose candidates the device scored, by the log (-1: nothing there)
static PeptideIdentificationList searchPSMs(const KernelInput& in, const std::string& gpu, long& scored)
{
  VerSEAlgorithm algo;
  Param p = algo.getParameters();
  for (auto it = in.params.begin(); it != in.params.end(); ++it)
  {
    if (p.exists(it.getName())) { p.setValue(it.getName(), it->value); }
  }
  const std::vector<std::pair<std::string, ParamValue>> values{{"gpu", gpu}, {"decoys", "ignore"}, {"rescore", "false"}, {"calibration:enabled", "false"},
                                                                {"FDR:PSM", 0.0}, {"report:top_hits", 3}, {"fragment:deisotope", "false"},
                                                                {"peptide:deduplicate", "true"}, {"scoring:method", "mass_accuracy"}}; // (that the device scores)
  for (const auto& [name, value] : values) { p.setValue(name, value); }
  algo.setParameters(p);
  PeakMap spectra = in.spectra;
  for (Size i = 0; i < spectra.size(); ++i)
  {
    spectra[i].setRT(double(i));
    spectra[i].setNativeID("scan=" + std::to_string(i + 1));
  }
  const LogText log({&getGlobalLogInfo()});
  std::vector<ProteinIdentification> proteins;
  PeptideIdentificationList psms;
  {
    VerSEAlgorithm::SearchContext context = algo.prepareContext(in.db, false);
    if (algo.search(spectra, context, proteins, psms) != VerSEAlgorithm::ExitCodes::EXECUTION_OK) { psms.clear(); }
  }
  for (PeptideIdentification& psm : psms) { psm.setIdentifier(""); } // (that of the moment of the search)
  const std::string text = log.str(), those = " s, those of ";
  const Size at = text.find(those);
  scored = at == std::string::npos ? -1 : std::stol(text.substr(at + those.size()));
  return psms;
}
#endif

// All cases of a part of the table: those that failed
static std::string search(const std::string& part)
{
  Cases cases;
  for (const KernelCase& c : kernelTable())
  {
    if (c.name.compare(0, part.size(), part) != 0) { continue; }
    KernelInput in;
    c.make(in);
    const Hits hits = onCpu(in, c.name);
    std::vector<std::string> lines;
    for (const std::vector<std::string>& of : hits) { lines.insert(lines.end(), of.begin(), of.end()); }
    cases.check(c.name + ": digest of " + std::to_string(lines.size()) + " hits on the CPU", digest(lines), c.digest);
#ifdef VERSE_GPU_TESTS
    onDevice(in, c.name, hits, cases);
#endif
  }
  return cases.failed;
}

START_TEST(VerSEKernels, "$Id$")
#if defined(VERSE_GPU_TESTS) && !defined(OPENMS_WINDOWSPLATFORM)
const VerSETest::FirstDevice one_device; // (K-OPEN-09: without another device the CPU goes on)
#endif

START_SECTION(([EXTRA] K-WIN: the windows of a query))
{
  TEST_STRING_EQUAL(search("K-WIN"), "")
}
END_SECTION

START_SECTION(([EXTRA] K-COUNT: the matches of the fragments))
{
  TEST_STRING_EQUAL(search("K-COUNT"), "")
}
END_SECTION

START_SECTION(([EXTRA] K-FRAG: the fragments of a peptide))
{
  TEST_STRING_EQUAL(search("K-FRAG"), "")
}
END_SECTION

#ifdef VERSE_GPU_TESTS
START_SECTION(([EXTRA] K-FRAG-07: more variable modifications than the device takes))
{
  KernelInput in;
  manyModifications(in, 129);
  std::string message;
  try { KernelIndex(in, "always"); }
  catch (const Exception::InvalidParameter& e) { message = e.what(); }
  TEST_TRUE(message.find("too many variable modifications") != std::string::npos)
}
END_SECTION
#endif

START_SECTION(([EXTRA] K-SEL: the best candidates of a query))
{
  TEST_STRING_EQUAL(search("K-SEL"), "")
}
END_SECTION

START_SECTION(([EXTRA] K-INDEX: the fragment index on the device))
{
  TEST_STRING_EQUAL(search("K-INDEX"), "")
}
END_SECTION

START_SECTION(([EXTRA] K-OPEN: the open search))
{
  TEST_STRING_EQUAL(search("K-OPEN"), "")
}
END_SECTION

#ifdef VERSE_GPU_TESTS
START_SECTION(([EXTRA] K-SCORE: candidates scored on the device give the PSMs of the CPU, and those it cannot score are left to the CPU))
{
  Cases cases;
  for (const ScoreCase& c : scoreTable())
  {
    KernelInput in;
    c.make(in);
    KernelInput ordinary = in;
    ordinary.spectra.clear(true);
    probes(ordinary, {}, 9);
    ordinary.spectra.getSpectra().resize(20);
    std::vector<MSSpectrum>& spectra = in.spectra.getSpectra();
    spectra.insert(spectra.begin(), ordinary.spectra.begin(), ordinary.spectra.end());
    long scored = 0, scored_ordinary = 0, on_cpu = 0;
    KernelIndex::hooks() = {};
    KernelIndex::hooks().index_fault = c.fault;
    searchPSMs(ordinary, "always", scored_ordinary);
    const PeptideIdentificationList psms = searchPSMs(in, "always", scored);
    KernelIndex::hooks() = {};
    cases.check(c.name + ": the PSMs of the CPU", !psms.empty() && psms == searchPSMs(in, "off", on_cpu), true);
#ifdef __APPLE__
    cases.check(c.name + ": spectra scored on the device", scored, 0L); // (it has no kernel for that)
#else
    if (c.scored >= 0) { cases.check(c.name + ": ordinary spectra scored on the device", scored_ordinary > 10, true); }
    cases.check(c.name + ": spectra scored on the device", scored, c.scored >= 0 ? scored_ordinary + c.scored : 0L);
#endif
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION
#endif

END_TEST
