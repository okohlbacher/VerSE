// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer: Oliver Kohlbacher $
// $Authors: Oliver Kohlbacher $
// --------------------------------------------------------------------------

#include <OpenMS/CONCEPT/ClassTest.h>
#include <OpenMS/test_config.h>
#include <OpenMS/VerSESearchCases.h>

///////////////////////////////
#include <OpenMS/ANALYSIS/ID/VERSE/VerSEAlgorithm.h>
///////////////////////////////

#include <OpenMS/FORMAT/FASTAFile.h>
#include <OpenMS/FORMAT/MzMLFile.h>
#include <OpenMS/KERNEL/MSExperiment.h>
#include <OpenMS/METADATA/PeptideIdentificationList.h>
#include <OpenMS/METADATA/ProteinIdentification.h>

using namespace OpenMS;
using namespace OpenMS::VerSETest;
using namespace std;

// The search for candidates on the CPU: over the fragment index, and without fragments, which is the reference of the search on the GPU
// and searches what a device could not. Both ways have to give the same hits, those of a comparison of everything with everything,
// and the stored ones on every platform.

// Searches @p c in all ways; the comparison of everything with every @p every -th spectrum. The digest, or what differs
static std::string searchBothWays(const SearchCase& c, const size_t every)
{
  SearchIndex index(c.settings, c.db), without(c.settings, c.db, false);
  if (index.isWithoutFragments() || !without.isWithoutFragments() || without.getNumFragments() != 0) { return "not two ways"; }
  vector<FragmentIndex::SpectrumMatchesTopN> sms;
  size_t hits = 0;
  for (size_t i = 0; i < c.spectra.size(); ++i)
  {
    sms.push_back(index.query(c.spectra[i], c.db, c.electronSpectrum(i)));
    const SearchIndex::Hits expected = SearchIndex::plain(sms.back());
    if (SearchIndex::plain(without.query(c.spectra[i], c.db, c.electronSpectrum(i))) != expected) { return "spectrum " + to_string(i) + " without fragments"; }
    if (i % every == 0 && !c.spectra[i].empty() && index.allPairs(c.spectra[i], c.electronSpectrum(i)) != expected) { return "spectrum " + to_string(i) + " against all pairs"; }
    hits += expected.size();
  }
  return hits == 0 ? "no hits" : hitDigest(c, sms, without);
}

// The PSMs of a whole search of @p c, with the fragments in the index or without
static PeptideIdentificationList searchPSMs(const SearchCase& c, const bool with_fragments)
{
  VerSEAlgorithm algo;
  Param p = algo.getParameters();
  for (const auto& [name, value] : c.settings) { if (p.exists(name)) { p.setValue(name, value); } } // (all but ions:electron_ions)
  for (const auto& [name, value] : Settings{{"gpu", "off"}, {"decoys", "ignore"}, {"rescore", "false"}, {"report:top_hits", 5}}) { p.setValue(name, value); }
  algo.setParameters(p);
  PeakMap spectra;
  for (size_t i = 0; i < c.spectra.size(); ++i)
  {
    spectra.addSpectrum(c.spectra[i]);
    spectra[i].setRT(double(i));
    spectra[i].setNativeID("scan=" + to_string(i + 1));
    if (c.electronSpectrum(i)) { spectra[i].getPrecursors()[0].setActivationMethods({Precursor::ActivationMethod::ETD}); }
  }
  SearchIndex::gpuTestHooks_().host_without_fragments = !with_fragments;
  VerSEAlgorithm::SearchContext context = algo.prepareContext(c.db, true);
  SearchIndex::gpuTestHooks_().host_without_fragments = false;
  vector<ProteinIdentification> proteins;
  PeptideIdentificationList psms;
  if (context.fragment_index.isWithoutFragments() == with_fragments || algo.search(spectra, context, proteins, psms) != VerSEAlgorithm::ExitCodes::EXECUTION_OK) { return {}; }
  for (PeptideIdentification& psm : psms) { psm.setIdentifier(""); } // (that of the moment of the search)
  return psms;
}

START_TEST(VerSESearchMatrix, "$Id$")

START_SECTION((every pair of settings: the hits with and without fragments are those of all pairs of peaks and fragments, on every platform))
{
  Cases cases;
  for (size_t n = 0; n < 27; ++n)
  {
    const SearchCase c = matrixCase(n);
    cases.check(c.name, searchBothWays(c, 20), c.digest);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((the cases at the borders of the kernels: the hits with and without fragments are those of all pairs of peaks and fragments, on every platform))
{
  Cases cases;
  for (const SearchCase& c : kernelCases()) { cases.check(c.name, searchBothWays(c, 1), c.digest); }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((the PSMs of a whole search and their scores are the same with and without fragments))
{
  Cases cases;
  for (size_t n = 1; n < 27; n += 4)
  {
    const SearchCase c = matrixCase(n);
    const PeptideIdentificationList psms = searchPSMs(c, true);
    cases.check(c.name + ", PSMs", psms.size() > 100, true);
    cases.check(c.name, psms == searchPSMs(c, false), true);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((gpu 'auto' searches little data on the CPU and does not take a device for it))
{
  ostringstream log;
  getGlobalLogInfo().insert(log);
  getGlobalLogWarn().insert(log);
  VerSEAlgorithm algo;
  Param p = algo.getParameters();
  p.setValue("gpu", "auto");
  algo.setParameters(p);
  const std::string file = OPENMS_GET_TEST_DATA_PATH("../../../topp/SimpleSearchEngine_1.mzML");
  const auto result = algo.searchWithModificationAnalysis(StringList{file},
                                                          OPENMS_GET_TEST_DATA_PATH("../../../topp/SimpleSearchEngine_1.fasta"));
  getGlobalLogInfo().remove(log);
  getGlobalLogWarn().remove(log);
  TEST_EQUAL(result.per_file.size(), 1)
  Size plans = 0;
  std::string messages; // about a device, other than the plan
  istringstream lines(log.str());
  for (std::string line; std::getline(lines, line);)
  {
    if (const size_t at = line.find(file); at != string::npos) { line.erase(at, file.size()); } // (its folder may be named after a device)
    if (line.find("is searched on the CPU") != string::npos) { ++plans; }
    else if (line.find("GPU") != string::npos || line.find("device") != string::npos) { messages += line; }
  }
  TEST_EQUAL(plans, 1)
  TEST_STRING_EQUAL(messages, "")
}
END_SECTION

END_TEST
