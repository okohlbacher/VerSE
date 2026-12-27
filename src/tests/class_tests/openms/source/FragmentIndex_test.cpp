// Copyright (c) 2002-present, The OpenMS Team -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer: Timo Sachsenberg $
// $Authors: Raphael Förster $
// --------------------------------------------------------------------------

#include <OpenMS/CONCEPT/ClassTest.h>
#include <OpenMS/test_config.h>

///////////////////////////////
#include <OpenMS/ANALYSIS/ID/FragmentIndex.h>
#include <OpenMS/ANALYSIS/ID/HyperScore.h>
#include <OpenMS/SYSTEM/File.h>
#include <OpenMS/CHEMISTRY/AASequence.h>
#include <OpenMS/CHEMISTRY/EmpiricalFormula.h>
#include <OpenMS/CHEMISTRY/ModificationsDB.h>
#include <OpenMS/CHEMISTRY/ModifiedPeptideGenerator.h>
#include <OpenMS/CHEMISTRY/TheoreticalSpectrumGenerator.h>
#include <OpenMS/CONCEPT/Constants.h>
#include <OpenMS/CONCEPT/LogStream.h>
#include <OpenMS/DATASTRUCTURES/ListUtils.h>
#include <OpenMS/FORMAT/FASTAFile.h>
#include <OpenMS/SYSTEM/TempFiles.h>
#include <OpenMS/KERNEL/MSExperiment.h>
#include <OpenMS/KERNEL/MSSpectrum.h>
#include <OpenMS/KERNEL/Peak1D.h>
#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <future>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <tuple>
#ifdef _OPENMP
  #include <omp.h>
#endif

/*
  FragmentIndex tests

  This suite verifies:
  - build(): digestion and peptide generation across enzyme, length/mass limits, missed cleavages, and modifications; asserts ordering invariants for
  peptides/fragments.
  - clear(): resets index state.
  - querySpectrum(): candidate generation across precursor charges with and without known precursor charge.
  - isotope_error: precursor m/z isotope offsets map to expected peptide subsequences.
  - tolerance: fragment and precursor tolerance handling using small deterministic m/z jitter.

  Invariants validated by helper methods:
  - Peptides are sorted by precursor_mz_ (non-decreasing).
  - Fragments are bucketed and within each bucket sorted by peptide_idx_.
*/
#include "../../../../openms/source/ANALYSIS/ID/GPU/CandidateScorer.h"

using namespace OpenMS;
using namespace std;

// Said by a section, or a part of one, that checks nothing without a GPU
#define SKIPPED_WITHOUT_GPU STATUS("skipped: " << (FragmentIndex::hasGPUBackend() ? "no GPU device" : "OpenMS was built without a GPU backend"))

// Helper test subclass exposing internal invariants (fi_peptides_, fi_fragments_, bucketsize_).
// Only used in tests to assert ordering and to craft white-box expectations.
class FragmentIndex_test : public FragmentIndex
{
public:
  /// The failures and checks the GPU sections inject (resetHooks() after each)
  using Hooks = GPUTestHooks_;
  static Hooks& hooks() { return gpuTestHooks_(); }
  static void resetHooks()
  {
    hooks() = Hooks();
    hooks().device_index = 0; // (the GPU search without fragments without the fragment index, unless a section asks for it)
  }

  /// Whether sortAndBucketFragments_() (@p stop as there) gives the fragments of this built index again, from their m/z order
  bool sortsAgain(const std::atomic<bool>* stop)
  {
    std::vector<Fragment> fragments = fi_fragments_;
    std::sort(fragments.begin(), fragments.end(), [](const Fragment& a, const Fragment& b) { return std::tie(a.fragment_mz_, a.peptide_idx_) < std::tie(b.fragment_mz_, b.peptide_idx_); });
    std::vector<float> bucket_min_mz;
    sortAndBucketFragments_(fragments, bucket_min_mz, 1, stop);
    return bucket_min_mz == bucket_min_mz_ && std::equal(fragments.begin(), fragments.end(), fi_fragments_.begin(), fi_fragments_.end(),
             [](const Fragment& a, const Fragment& b) { return a.peptide_idx_ == b.peptide_idx_ && a.fragment_mz_ == b.fragment_mz_; });
  }

  /// The spans that generatePeptides() gave no entries since an earlier span has the same residues and context
  Size spanRepeatCount() const { return span_repeats_.size(); }
  /// generatePeptides() collapses the repeated spans with at least this many subsets of modification slots (0: all)
  void setSpanCollapseMinSubsets(Size subsets) { span_collapse_min_subsets_ = subsets; }
  Size spanCollapseMinSubsets() const { return span_collapse_min_subsets_; }
  /// The bins of masses that getPeptidesInMassWindow() searches one of (0: it searches all entries)
  Size massBinCount() const { return mass_bins_.size(); }
  void dropMassBins() { mass_bins_.clear(); }
  using FragmentIndex::MassBins;
  using FragmentIndex::generatePeptides;
  using FragmentIndex::partition;
  using FragmentIndex::routes;
  using FragmentIndex::buildBin;

  Size modificationSlotCount(const std::string& sequence, bool protein_nterm, bool protein_cterm) const
  {
    ModSlot slots[MAX_MOD_SLOTS];
    return buildModSlots_(sequence.data(), sequence.size(), slots, protein_nterm, protein_cterm);
  }

  /// The full ids of the modifications of the variable modification slots of @p sequence in slot (bit) order, joined by ", "
  std::string modificationSlotIds(const std::string& sequence) const
  {
    ModSlot slots[MAX_MOD_SLOTS];
    const Size n = buildModSlots_(sequence.data(), sequence.size(), slots, false, false);
    std::string ids;
    for (Size i = 0; i < n; ++i) ids += (i == 0 ? "" : ", ") + slots[i].mod_ptr->getFullId();
    return ids;
  }

  // Independent mass oracle: the indexed fragments of a peptide are its singly charged b and y ions.
  bool fragmentsMatchSequence(Size peptide_idx, const AASequence& sequence) const
  {
    std::vector<double> expected, observed;
    for (Size length = 1; length < sequence.size(); ++length)
    {
      expected.push_back(sequence.getPrefix(length).getMZ(1, Residue::BIon));
      expected.push_back(sequence.getSuffix(length).getMZ(1, Residue::YIon));
    }
    for (const Fragment& fragment : fi_fragments_)
    {
      if (fragment.peptide_idx_ == peptide_idx) { observed.push_back(fragment.fragment_mz_); }
    }
    if (observed.size() != expected.size()) { return false; }
    std::sort(expected.begin(), expected.end());
    std::sort(observed.begin(), observed.end());
    for (Size i = 0; i < expected.size(); ++i)
    {
      if (!(std::abs(expected[i] - observed[i]) <= 0.002)) { return false; } // float m/z in the index; false for NaN
    }
    return true;
  }

  // Verifies that the generated peptide set matches the expected set exactly
  // (by subsequence window and mod bitmask).
  bool testDigestion(const std::vector<FragmentIndex::Peptide>& expected)
  {
    if (expected.size() != fi_peptides_.size()) return false;
    for (const auto& exp : expected)
    {
      bool found = false;
      for (const auto& act : fi_peptides_)
      {
        if ((exp.sequence_ == act.sequence_) && (exp.mod_bitmask_ == act.mod_bitmask_))
        {
          found = true;
          break;
        }
      }
      if (! found) return false;
    }
    return true;
  }
  // Checks non-decreasing order of precursor_mz_ across all peptides (invariant of build()).
  bool peptidesSorted()
  {
    float last_mz = std::numeric_limits<float>::lowest();
    for (const auto& pep : fi_peptides_)
    {
      if (pep.precursor_mz_ >= last_mz) { last_mz = pep.precursor_mz_; }
      else { return false; }
    }
    return true;
  }

  // Validates that within each fragment bucket, peptide_idx_ is non-decreasing.
  // This captures the two-dimensional ordering constraint of the index.
  bool fragmentsSorted()
  {
    for (size_t fi_idx = 0; fi_idx < fi_fragments_.size(); fi_idx += bucketsize_)
    {
      UInt32 last_idx = 0;
      const size_t end = (fi_idx + bucketsize_ > fi_fragments_.size()) ? fi_fragments_.size() : (fi_idx + bucketsize_);
      for (size_t bucket_idx = fi_idx; bucket_idx < end; ++bucket_idx)
      {
        if (fi_fragments_[bucket_idx].peptide_idx_ < last_idx) return false;
        last_idx = fi_fragments_[bucket_idx].peptide_idx_;
      }
    }
    return true;
  }

  // Returns the total number of fragments generated for a given peptide index.
  size_t fragmentCountForPeptide(UInt32 peptide_idx) const
  {
    size_t count = 0;
    for (const auto& f : fi_fragments_)
    {
      if (f.peptide_idx_ == peptide_idx) ++count;
    }
    return count;
  }

  const std::vector<Fragment>& getFragments() const { return fi_fragments_; }
  const std::vector<float>& getBucketMinMz() const { return bucket_min_mz_; }
  size_t getBucketSize() const { return bucketsize_; }

  // Replaces the fragments by @p fragments ({peptide index, m/z}) in the layout build() gives them:
  // ordered by (m/z, peptide index), cut into buckets of @p bucketsize, each bucket ordered by
  // (peptide index, m/z), bucket_min_mz_ the m/z of the first fragment by rank of each bucket.
  // Only query() may be called afterwards: the directories of queryPeaks() are not rebuilt.
  void installFragments(const std::vector<std::pair<UInt32, float>>& fragments, size_t bucketsize)
  {
    std::vector<Fragment> layout;
    for (const auto& [peptide_idx, mz] : fragments) layout.emplace_back(peptide_idx, mz);
    std::sort(layout.begin(), layout.end(), [](const Fragment& a, const Fragment& b)
              { return std::tie(a.fragment_mz_, a.peptide_idx_) < std::tie(b.fragment_mz_, b.peptide_idx_); });
    bucket_min_mz_.clear();
    for (size_t i = 0; i < layout.size(); i += bucketsize)
    {
      bucket_min_mz_.push_back(layout[i].fragment_mz_);
      std::sort(layout.begin() + i, layout.begin() + std::min(i + bucketsize, layout.size()), [](const Fragment& a, const Fragment& b)
                { return std::tie(a.peptide_idx_, a.fragment_mz_) < std::tie(b.peptide_idx_, b.fragment_mz_); });
    }
    fi_fragments_ = std::move(layout);
    bucketsize_ = bucketsize;
  }

  static void sortPeptides(std::vector<Peptide>& peptides) { sortPeptides_(peptides); }
  static void sortPeptides(std::vector<Peptide>& peptides, size_t min_task_size) { sortPeptides_(peptides, min_task_size); }
  static void sortPeptides(std::vector<Peptide>& peptides, size_t min_task_size, size_t min_parallel_partition)
  {
    sortPeptides_(peptides, min_task_size, min_parallel_partition);
  }

  std::vector<double> exposeComputeSigmaDeltaSet(bool include_prot_nterm_mods,
                                                bool include_prot_cterm_mods) const
  {
    return computeSigmaDeltaSet_(include_prot_nterm_mods, include_prot_cterm_mods);
  }

  const std::vector<double>& getSigmaDeltaSet() const { return sigma_delta_set_; }
  const std::vector<double>& getSigmaDeltaSetProtNterm() const { return sigma_delta_set_with_prot_nterm_; }
  const std::vector<double>& getSigmaDeltaSetProtCterm() const { return sigma_delta_set_with_prot_cterm_; }

  bool testQuery(const UInt32 charge, const bool precursor_mz_known, const std::vector<FASTAFile::FASTAEntry>& entries)
  {
    // Create theoretical spectra for different charges
    TheoreticalSpectrumGenerator tsg;
    PeakSpectrum b_y_ions;
    MSSpectrum spec_theo;
    Precursor prec_theo;

    const std::vector<FragmentIndex::Peptide>& peptides = getPeptides();
    bool test = true;

    // Create different ms/ms spectra with different charges

    size_t peptide_idx = 0; // use size_t to match SpectrumMatch::peptide_idx_ type
    // For each peptide that was created, we now generate a theoretical spectra for the given charge
    // Each peptide should hit its own entry in the db. In this case the test returns true
    for (const auto& pep : peptides)
    {
      FragmentIndex::SpectrumMatchesTopN sms;
      b_y_ions.clear(true);
      spec_theo.clear(true);

      prec_theo.clearMetaInfo();
      AASequence mod_peptide = reconstructModifiedSequence(pep, entries);
      tsg.getSpectrum(b_y_ions, mod_peptide, charge, charge);
      prec_theo.setMZ(mod_peptide.getMZ(charge));
      if (precursor_mz_known) { prec_theo.setCharge(charge); }
      spec_theo.setMSLevel(2);
      spec_theo.setPrecursors({prec_theo});
      for (const auto& ion : b_y_ions)
      {
        spec_theo.push_back(ion);
      }

      querySpectrum(spec_theo, sms);
      bool found = false;

      // iterate candidates and check matching count for the exact peptide/charge
      for (const auto& s : sms.hits_)
      {
        if ((s.peptide_idx_ == peptide_idx) && (s.precursor_charge_ == charge))
        {
          // All generated peaks must be matched and the correct precursor charge identified
          found = (s.num_matched_ >= spec_theo.size());
        }
      }
      test = test && found;
      peptide_idx++;
    }
    return test;
  }
};

/// A search of @p db with @p params ('gpu' 'auto': too few fragments for the device, it stays on the CPU) after
/// startGPUContext(): whether its context thread gave up the GPU context it had made. 1: yes; 0: the context stayed, or
/// the backend has none to give up (Metal); -1: the thread asked no device. No GPU context of this process is left
/// before (FragmentIndex::releaseGPUs(): no index may be on a device); @p before runs then, ahead of the search.
static int contextGivenUp(const Param& params, const std::vector<FASTAFile::FASTAEntry>& db, const std::function<void()>& before = {})
{
  FragmentIndex::releaseGPUs();
  std::ostringstream log; // of all threads
  getGlobalLogDebug().insert(log);
  if (before) before();
  {
    FragmentIndex small;
    small.setParameters(params);
    small.startGPUContext(params);
    std::this_thread::sleep_for(std::chrono::milliseconds(300)); // (the thread asks the device after 50 ms)
    small.build(db);
  } // (waits for the thread)
  getGlobalLogDebug().remove(log);
  const std::string text = log.str();
  if (text.find("GPU context thread done") == std::string::npos || text.find(": device ") == std::string::npos) return -1;
  return text.find("GPU context of device") != std::string::npos ? 1 : 0;
}

//////////////////////////////
START_TEST(FragmentIndex, "$Id")
FragmentIndex_test::resetHooks();

//////////////////////////////

/// Test the build for peptides
START_SECTION(build())
{
  // Test proteins used to generate expected peptides for multiple parameterizations
  /*
    Format of expected peptide descriptors below and their mapping to FragmentIndex::Peptide fields:
      { protein_idx, mod_bitmask_, { start, length }, precursor_mz_ }

    Where:
    - protein_idx: 0-based index into the FASTA entries vector passed to build(); selects the source protein.
    - mod_bitmask_: bitmask of active variable modification slots. Each bit corresponds to a (position, mod_type) pair
                   found by scanning the sequence left-to-right (0 = unmodified/fixed-only).
    - start: 0-based start offset within the selected protein sequence.
    - length: number of residues for the peptide (used as std::string::substr(start, length)).
    - precursor_mz_: mono-isotopic m/z at charge 1 (M+H)+. In these tests we often use a dummy value, as only ordering
                    invariants on peptides/fragment buckets are asserted.

    Note: testDigestion() compares expected vs. built peptides only by {sequence_, mod_bitmask_}.
  */
  const std::vector<FASTAFile::FASTAEntry> entries0 {{"t", "t", "ARGEPADSSRKDFDMDMDM"}, {"t2", "t2", "HALLORTSCHSM"}};
  // Expected peptides when enabling fixed Carbamidomethyl (C) and variable Oxidation (M)
  std::vector<FragmentIndex::Peptide> peptides_we_should_hit_mod {{0, 0, {2, 8}, 5},  {0, 0, {11, 8}, 5}, {0, 1, {11, 8}, 5}, {0, 2, {11, 8}, 5},
                                                                  {0, 3, {11, 8}, 5}, {0, 4, {11, 8}, 5}, {0, 5, {11, 8}, 5}, {0, 6, {11, 8}, 5},
                                                                  {1, 0, {0, 6}, 5},  {1, 0, {6, 6}, 5},  {1, 1, {6, 6}, 5}

  };
  // Expected peptides without min/max size constraints (no missed cleavages, no modifications)
  std::vector<FragmentIndex::Peptide> peptides_unmod_no_minmax {{0, 0, {0, 2}, 5},  {0, 0, {2, 8}, 5}, {0, 0, {10, 1}, 5},
                                                                {0, 0, {11, 8}, 5}, {1, 0, {0, 6}, 5}, {1, 0, {6, 6}, 5}};

  // Expected peptides with size in [min_size, max_size] only
  std::vector<FragmentIndex::Peptide> peptides_unmod_minmax {{0, 0, {0, 2}, 5}, {1, 0, {0, 6}, 5}, {1, 0, {6, 6}, 5}};
  // Expected peptides with one missed cleavage allowed
  std::vector<FragmentIndex::Peptide> peptides_unmod_minmax_missed_cleavage {{0, 0, {0, 2}, 5},  {0, 0, {2, 8}, 5}, {0, 0, {11, 8}, 5},
                                                                            {0, 0, {0, 10}, 5}, {0, 0, {2, 9}, 5}, {0, 0, {10, 9}, 5},
                                                                            {1, 0, {0, 6}, 5},  {1, 0, {6, 6}, 5}, {1, 0, {0, 12}, 5}};


  FragmentIndex_test buildTest;
  auto params = buildTest.getParameters();
  params.setValue("enzyme", "Trypsin");
  params.setValue("peptide:missed_cleavages", 0);
  params.setValue("peptide:min_mass", 0);
  params.setValue("peptide:min_size", 0);
  params.setValue("peptide:max_mass", 5000);
  params.setValue("modifications:variable", std::vector<std::string> {});
  params.setValue("modifications:fixed", std::vector<std::string> {});
  buildTest.setParameters(params);

  buildTest.build(entries0);
  TEST_TRUE(buildTest.testDigestion(peptides_unmod_no_minmax))
  TEST_TRUE(buildTest.peptidesSorted())
  TEST_TRUE(buildTest.fragmentsSorted())

  buildTest.clear();
  params.setValue("peptide:min_size", 2);
  params.setValue("peptide:max_size", 6);
  buildTest.setParameters(params);
  buildTest.build(entries0);
  TEST_TRUE(buildTest.testDigestion(peptides_unmod_minmax))
  TEST_TRUE(buildTest.peptidesSorted())
  TEST_TRUE(buildTest.fragmentsSorted())

  buildTest.clear();
  params.setValue("peptide:max_size", 100);
  params.setValue("peptide:missed_cleavages", 1);
  buildTest.setParameters(params);
  buildTest.build(entries0);
  TEST_TRUE(buildTest.testDigestion(peptides_unmod_minmax_missed_cleavage))
  TEST_TRUE(buildTest.peptidesSorted())
  TEST_TRUE(buildTest.fragmentsSorted())

  buildTest.clear();
  params.setValue("enzyme", "Trypsin");
  params.setValue("peptide:missed_cleavages", 0);
  params.setValue("peptide:min_mass", 0);
  params.setValue("peptide:min_size", 6);
  params.setValue("modifications:variable", std::vector<std::string> {"Oxidation (M)"});
  params.setValue("modifications:fixed", std::vector<std::string> {"Carbamidomethyl (C)"});
  buildTest.setParameters(params);
  buildTest.build(entries0);
  TEST_TRUE(buildTest.testDigestion(peptides_we_should_hit_mod))
  TEST_TRUE(buildTest.peptidesSorted())
  TEST_TRUE(buildTest.fragmentsSorted())
}
END_SECTION

// Verify that the new 'peptide:enzyme_specificity' parameter changes digestion behavior.
// Three modes are tested:
//   - "full" (default): both termini must be enzyme-specific (canonical, e.g. tryptic)
//   - "semi": one terminus may be non-enzyme-specific (semi-tryptic)
//   - "none": every substring of length [min,max] is enumerated, regardless of enzyme
//             (the canonical immunopeptidomics path, e.g. HLA-I 8..12mers)
START_SECTION([EXTRA] peptide:enzyme_specificity (full / semi / none))
{
  // 18-aa "protein" with two internal trypsin cuts (after K at pos 1, after R at pos 7).
  // Sequence has no B/X/Z (which FragmentIndex filters out as ambiguous AAs).
  // Tryptic products: "AK" (0..1), "ACDEFGR" (2..8), "HILMNPQSTV" (9..18).
  const std::vector<FASTAFile::FASTAEntry> entries{
    {"t", "t", "AKACDEFGRHILMNPQSTV"}};
  // sanity: 19 aa total, no B/X/Z

  // ---------- full (default): only fully-tryptic products ----------
  {
    FragmentIndex_test fi_full;
    auto p = fi_full.getParameters();
    p.setValue("enzyme", "Trypsin");
    p.setValue("peptide:missed_cleavages", 0);
    p.setValue("peptide:enzyme_specificity", "full");
    p.setValue("peptide:min_size", 2);
    p.setValue("peptide:max_size", 100);
    p.setValue("peptide:min_mass", 0);
    p.setValue("peptide:max_mass", 50000);
    p.setValue("modifications:variable", std::vector<std::string>{});
    p.setValue("modifications:fixed", std::vector<std::string>{});
    fi_full.setParameters(p);
    fi_full.build(entries);
    // 3 fully-tryptic products of length >= 2
    TEST_EQUAL(fi_full.getPeptides().size(), 3)
  }

  // ---------- semi: fully-tryptic + semi-tryptic variants ----------
  {
    FragmentIndex_test fi_semi;
    auto p = fi_semi.getParameters();
    p.setValue("enzyme", "Trypsin");
    p.setValue("peptide:missed_cleavages", 0);
    p.setValue("peptide:enzyme_specificity", "semi");
    p.setValue("peptide:min_size", 2);
    p.setValue("peptide:max_size", 100);
    p.setValue("peptide:min_mass", 0);
    p.setValue("peptide:max_mass", 50000);
    p.setValue("modifications:variable", std::vector<std::string>{});
    p.setValue("modifications:fixed", std::vector<std::string>{});
    fi_semi.setParameters(p);
    fi_semi.build(entries);
    // semi must yield strictly more peptides than full (semi = full + semi-specific extras)
    TEST_EQUAL(fi_semi.getPeptides().size() > 3, true)
  }

  // ---------- none (immunopeptidomics): all substrings of [min,max] ----------
  // For 8..12mers from a 19-aa sequence: 8mers=12, 9mers=11, 10mers=10, 11mers=9, 12mers=8 → 50.
  {
    FragmentIndex_test fi_none;
    auto p = fi_none.getParameters();
    p.setValue("enzyme", "Trypsin"); // enzyme is irrelevant under specificity=none
    p.setValue("peptide:missed_cleavages", 0);
    p.setValue("peptide:enzyme_specificity", "none");
    p.setValue("peptide:min_size", 8);
    p.setValue("peptide:max_size", 12);
    p.setValue("peptide:min_mass", 0);
    p.setValue("peptide:max_mass", 50000);
    p.setValue("modifications:variable", std::vector<std::string>{});
    p.setValue("modifications:fixed", std::vector<std::string>{});
    fi_none.setParameters(p);
    fi_none.build(entries);
    TEST_EQUAL(fi_none.getPeptides().size(), 50)
  }

  // ---------- none > semi when using same length window ----------
  {
    // Use same 8..12 window for both modes so the comparison is fair.
    FragmentIndex_test fi_semi_8_12;
    auto p = fi_semi_8_12.getParameters();
    p.setValue("enzyme", "Trypsin");
    p.setValue("peptide:missed_cleavages", 0);
    p.setValue("peptide:enzyme_specificity", "semi");
    p.setValue("peptide:min_size", 8);
    p.setValue("peptide:max_size", 12);
    p.setValue("peptide:min_mass", 0);
    p.setValue("peptide:max_mass", 50000);
    p.setValue("modifications:variable", std::vector<std::string>{});
    p.setValue("modifications:fixed", std::vector<std::string>{});
    fi_semi_8_12.setParameters(p);
    fi_semi_8_12.build(entries);
    // none (50 substrings) must exceed semi with the same length window
    TEST_EQUAL(50 > fi_semi_8_12.getPeptides().size(), true)
  }

  // ---------- none with very short protein: must not crash ----------
  // FASTA databases often contain very short entries; pre-fix this would underflow.
  {
    const std::vector<FASTAFile::FASTAEntry> tiny{{"t", "t", "ABC"}}; // shorter than min_size
    FragmentIndex_test fi_tiny;
    auto p = fi_tiny.getParameters();
    p.setValue("enzyme", "Trypsin");
    p.setValue("peptide:enzyme_specificity", "none");
    p.setValue("peptide:min_size", 8);
    p.setValue("peptide:max_size", 12);
    p.setValue("peptide:min_mass", 0);
    p.setValue("peptide:max_mass", 50000);
    p.setValue("modifications:variable", std::vector<std::string>{});
    p.setValue("modifications:fixed", std::vector<std::string>{});
    fi_tiny.setParameters(p);
    fi_tiny.build(tiny); // must not crash
    TEST_EQUAL(fi_tiny.getPeptides().size(), 0)
  }
}
END_SECTION

// Stop codons ('*') and other symbols have no residue mass. A peptide containing one used to be
// indexed, and scoring it aborted VerSE, because AASequence parses '*' as a weightless X.
START_SECTION([EXTRA] build() skips peptides containing stop codons or other symbols)
{
  // Tryptic products: "ACDEFGR", "HIL*MNPQK" (stop codon), "STVWYGHIK", "LMNP#QR" (other symbol)
  // and "DEFGHIL*" (C-terminal peptide followed by the stop codon).
  const std::vector<FASTAFile::FASTAEntry> entries{
    {"t", "t", "ACDEFGRHIL*MNPQKSTVWYGHIKLMNP#QRDEFGHIL*"}};
  FragmentIndex_test fi;
  auto p = fi.getParameters();
  p.setValue("enzyme", "Trypsin");
  p.setValue("peptide:missed_cleavages", 0);
  p.setValue("peptide:min_size", 2);
  p.setValue("peptide:max_size", 100);
  p.setValue("peptide:min_mass", 0);
  p.setValue("peptide:max_mass", 50000);
  p.setValue("modifications:variable", std::vector<std::string>{});
  p.setValue("modifications:fixed", std::vector<std::string>{});
  fi.setParameters(p);
  fi.build(entries);

  std::vector<std::string> indexed;
  for (const auto& peptide : fi.getPeptides())
  {
    indexed.push_back(entries[0].sequence.substr(peptide.sequence_.first, peptide.sequence_.second));
  }
  std::sort(indexed.begin(), indexed.end());
  TEST_STRING_EQUAL(ListUtils::concatenate(indexed, ","), "ACDEFGR,STVWYGHIK")
}
END_SECTION

// A FASTA entry longer than 65535 residues would overflow the 16-bit peptide start offset in
// Peptide::sequence_ and silently index fragments from the wrong subsequence. build() must reject it.
START_SECTION([EXTRA] build() rejects FASTA entries longer than 65535 residues)
{
  // 70000-residue contig (> uint16 max): the guard fires on length before digestion.
  const std::vector<FASTAFile::FASTAEntry> too_long{{"contig1", "long metaproteomic contig", std::string(70000, 'A')}};
  FragmentIndex fi_long;
  TEST_EXCEPTION(Exception::InvalidParameter, fi_long.build(too_long))

  // Boundary: exactly 65535 residues is the largest allowed and must NOT throw.
  const std::vector<FASTAFile::FASTAEntry> ok{{"contig_ok", "ok", std::string(65535, 'A')}};
  FragmentIndex fi_ok;
  fi_ok.build(ok); // must not throw
  TEST_EQUAL(fi_ok.isBuild(), true)
}
END_SECTION

// Verify that clear() resets the internal peptide container.
START_SECTION(clear())
{
  const std::vector<FASTAFile::FASTAEntry> entries0 {{"t", "t", "ARGEPADSSRKDFDMDMDM"}, {"t2", "t2", "HALLORTSCHS"}};
  FragmentIndex clearTest;
  clearTest.build(entries0);
  clearTest.clear();

  TEST_TRUE(clearTest.getPeptides().empty())
}
END_SECTION


////TEST Different Charges of the query Spectrum ////
// For each charge (1..4), a peptide's own theoretical spectrum should self-hit,
// with and without explicitly setting the precursor charge.
START_SECTION(void querySpectrum(const MSSpectrum& spectrum, SpectrumMatchesTopN& sms))
{
  const std::vector<FASTAFile::FASTAEntry> entries {
    {"test1", "test1",
    "MSDEREVAEAATGEDASSPPPKTEAASDPQHPAASEGAAAAAASPPLLRCLVLTGFGGYDKVKLQSRPAAPPAPGPGQLTLRLRACGLNFADLMARQGLYDRLPPLPVTPGMEGAGVVIAVGEGVSDRKAGDRVMVLNRSGMWQE"
    "EVTVPSVQTFLIPEAMTFEEAAALLVNYITAYMVLFDFGNLQPGHSVLVHMAAGGVGMAAVQLCRTVENVTVFGTASASKHEALKENGVTHPIDYHTTDYVDEIKKISPKGVDIVMDPLGGSDTAKGYNLLKPMGKVVTYGMANL"
    "LTGPKRNLMALARTWWNQFSVTALQLLQANRAVCGFHLGYLDGEVELVSGVVARLLALYNQGHIKPHIDSVWPFEKVADAMKQMQEKKNVGKVLLVPGPEKEN"}};

  FragmentIndex_test queryTest;

  auto params = queryTest.getParameters();
  params.setValue("fragment:max_charge", 4);
  params.setValue("precursor:min_charge", 1);
  params.setValue("precursor:max_charge", 4);
  params.setValue("fragment:min_mz", 0);
  // ensure all peptides/fragments are generated for exhaustive self-hit checks
  params.setValue("fragment:max_mz", 5000000);
  params.setValue("fragment:min_ion_index", 0);
  queryTest.setParameters(params);

  queryTest.build(entries);

  // Create different ms/ms spectra with different charges

  for (uint16_t charge = 1; charge <= 4; ++charge)
  {
    TEST_TRUE(queryTest.testQuery(charge, false, entries))
    TEST_TRUE(queryTest.testQuery(charge, true, entries))
  }
}
END_SECTION

// Shift the precursor by integer isotope errors [-3..3] and expect stable peptide window mapping.
START_SECTION(isotope_error)
{
  const std::vector<FASTAFile::FASTAEntry> entries {
    {"test1", "test1",
    "MSDEREVAEAATGEDASSPPPKTEAASDPQHPAASEGAAAAAASPPLLRCLVLTGFGGYDKVKLQSRPAAPPAPGPGQLTLRLRACGLNFADLMARQGLYDRLPPLPVTPGMEGAGVVIAVGEGVSDRKAGDRVMVLNRSGMWQE"
    "EVTVPSVQTFLIPEAMTFEEAAALLVNYITAYMVLFDFGNLQPGHSVLVHMAAGGVGMAAVQLCRTVENVTVFGTASASKHEALKENGVTHPIDYHTTDYVDEIKKISPKGVDIVMDPLGGSDTAKGYNLLKPMGKVVTYGMANL"
    "LTGPKRNLMALARTWWNQFSVTALQLLQANRAVCGFHLGYLDGEVELVSGVVARLLALYNQGHIKPHIDSVWPFEKVADAMKQMQEKKNVGKVLLVPGPEKEN"}};

  FragmentIndex_test isoTest;

  // Configure parameters before building the index (isotope error and fragment m/z bounds)
  auto params = isoTest.getParameters();
  params.setValue("precursor:min_charge", 1); // a recorded charge outside of the range is not searched
  params.setValue("precursor:isotope_error_min", -3);
  params.setValue("precursor:isotope_error_max", 3);
  params.setValue("fragment:min_mz", 0);
  params.setValue("fragment:max_mz", 90000);
  params.setValue("modifications:variable", std::vector<std::string> {});
  params.setValue("modifications:fixed", std::vector<std::string> {});
  isoTest.setParameters(params);

  // build after parameterization
  isoTest.build(entries);

  TheoreticalSpectrumGenerator tsg;
  PeakSpectrum b_y_ions;
  AASequence peptide = AASequence::fromString("EVAEAATGEDASSPPPK");
  tsg.getSpectrum(b_y_ions, peptide, 1, 1);
  MSSpectrum theo_spec;
  Precursor theo_prec;
  theo_prec.setCharge(1);
  theo_spec.setMSLevel(2);

  for (const auto& peak : b_y_ions)
  {
    theo_spec.push_back(peak);
  }

  for (int iso = -3; iso <= 3; ++iso)
  {
    theo_prec.setMZ(peptide.getMZ(1) + iso * Constants::C13C12_MASSDIFF_U);
    theo_spec.setPrecursors({theo_prec});
    FragmentIndex::SpectrumMatchesTopN sms;
    isoTest.querySpectrum(theo_spec, sms);
    bool found = false;

    for (const auto& hit : sms.hits_)
    {
      auto result = isoTest.getPeptides()[hit.peptide_idx_];
      auto psize = peptide.size();
      TEST_EQUAL(result.sequence_.first, 5)
      TEST_EQUAL(result.sequence_.second, psize)
      found = true;
    }
    TEST_TRUE(found);
  }
}
END_SECTION

// Apply small deterministic fragment m/z jitter and a precursor offset within tolerances;
// expect the correct peptide hit and zero isotope error.
START_SECTION(tolerance)
{
  const std::vector<FASTAFile::FASTAEntry> entries {
    {"test1", "test1",
     "MSDEREVAEAATGEDASSPPPKTEAASDPQHPAASEGAAAAAASPPLLRCLVLTGFGGYDKVKLQSRPAAPPAPGPGQLTLRLRACGLNFADLMARQGLYDRLPPLPVTPGMEGAGVVIAVGEGVSDRKAGDRVMVLNRSGMWQE"
     "EVTVPSVQTFLIPEAMTFEEAAALLVNYITAYMVLFDFGNLQPGHSVLVHMAAGGVGMAAVQLCRTVENVTVFGTASASKHEALKENGVTHPIDYHTTDYVDEIKKISPKGVDIVMDPLGGSDTAKGYNLLKPMGKVVTYGMANL"
     "LTGPKRNLMALARTWWNQFSVTALQLLQANRAVCGFHLGYLDGEVELVSGVVARLLALYNQGHIKPHIDSVWPFEKVADAMKQMQEKKNVGKVLLVPGPEKEN"}};

  FragmentIndex_test tolTest;

  auto params = tolTest.getParameters();
  params.setValue("precursor:min_charge", 1); // a recorded charge outside of the range is not searched
  params.setValue("fragment:min_mz", 0);
  params.setValue("fragment:max_mz", 90000);
  params.setValue("fragment:min_ion_index", 0); // index all ions to verify all theoretical peaks match
  params.setValue("fragment:mass_tolerance", 0.05);
  params.setValue("fragment:mass_tolerance_unit", "Da");
  params.setValue("precursor:mass_tolerance_lower", 2.0);
  params.setValue("precursor:mass_tolerance_upper", 2.0);
  params.setValue("precursor:mass_tolerance_unit", "Da");
  params.setValue("modifications:variable", std::vector<std::string> {});
  params.setValue("modifications:fixed", std::vector<std::string> {});
  tolTest.setParameters(params);

  tolTest.build(entries);

  TheoreticalSpectrumGenerator tsg;
  PeakSpectrum b_y_ions;

  AASequence peptide = AASequence::fromString("EVAEAATGEDASSPPPK");

  tsg.getSpectrum(b_y_ions, peptide, 1, 1);

  MSSpectrum theo_spec;
  Precursor theo_prec;
  theo_prec.setCharge(1);
  theo_prec.setMZ(peptide.getMZ(1) + 1.9);
  theo_spec.setMSLevel(2);
  theo_spec.setPrecursors({theo_prec});
  // Deterministic, small m/z jitter within ±0.045 Da to exercise tolerance handling
  constexpr float kJitterStep = 0.001f;
  constexpr int kJitterHalfWidth = 45;
  size_t i = 0;

  for (auto& peak : b_y_ions)
  {
    const float factor = (static_cast<int>(i % (2 * kJitterHalfWidth + 1)) - kJitterHalfWidth) * kJitterStep;
    peak.setMZ(peak.getMZ() + factor);
    theo_spec.push_back(peak);
    ++i;
  }

  FragmentIndex::SpectrumMatchesTopN sms;
  tolTest.querySpectrum(theo_spec, sms);
  bool found = false;
  for (const auto& hit : sms.hits_)
  {
    auto sequence = tolTest.getPeptides()[hit.peptide_idx_].sequence_;
    if ((sequence.first == 5) && (sequence.second == peptide.size()) && (hit.isotope_error_ == 0))
    {
      found = true;
      TEST_TRUE(hit.num_matched_ >= theo_spec.size());
    }
  }
  TEST_TRUE(found);
}
END_SECTION

// Verify that the lightweight fragment generator produces the expected number of
// b/y ions: 2*(n-1) for an n-residue peptide with default b+y ion types,
// consistent with standard fragment indexing (b1..b(n-1), y1..y(n-1)).
START_SECTION(lightweight_fragment_count)
{
  const std::string seq = "PEPTIDER";  // 8 residues
  const std::vector<FASTAFile::FASTAEntry> entries {{"p", "p", seq}};

  FragmentIndex_test fcTest;
  auto params = fcTest.getParameters();
  params.setValue("enzyme", "no cleavage");
  params.setValue("peptide:min_size", 0);
  params.setValue("peptide:max_size", 100);
  params.setValue("peptide:min_mass", 0);
  params.setValue("peptide:max_mass", 50000);
  params.setValue("fragment:min_mz", 0);
  params.setValue("fragment:max_mz", 50000);
  params.setValue("fragment:min_ion_index", 0); // include all ions for this test
  params.setValue("modifications:variable", std::vector<std::string> {});
  params.setValue("modifications:fixed", std::vector<std::string> {});
  fcTest.setParameters(params);

  fcTest.build(entries);

  // Should produce exactly one peptide
  TEST_EQUAL(fcTest.getPeptides().size(), 1)

  // For b+y ions (default): 2 * (n-1) = 2 * 7 = 14 fragments
  size_t expected_fragments = 2 * (seq.size() - 1);
  size_t actual_fragments = fcTest.fragmentCountForPeptide(0);
  TEST_EQUAL(actual_fragments, expected_fragments)

  // With min_ion_index=2, skip b1/b2/y1/y2 → 2*(n-1-2) = 2*5 = 10 fragments
  fcTest.clear();
  params.setValue("fragment:min_ion_index", 2);
  fcTest.setParameters(params);
  fcTest.build(entries);
  TEST_EQUAL(fcTest.getPeptides().size(), 1)
  size_t expected_with_skip = 2 * (seq.size() - 1 - 2); // skip 2 from each series
  TEST_EQUAL(fcTest.fragmentCountForPeptide(0), expected_with_skip)
}
END_SECTION

// z+1 ions (z-dot), the main C-terminal fragments of ETD-type spectra, are one hydrogen atom
// heavier than the z ions of ions:add_z_ions. The index must hold the m/z values that
// TheoreticalSpectrumGenerator produces for them, as scoring uses the latter.
START_SECTION([EXTRA] z+1 ions match TheoreticalSpectrumGenerator)
{
  const std::string seq = "PEPTIDER";
  const std::vector<FASTAFile::FASTAEntry> entries {{"p", "p", seq}};

  auto indexed_mzs = [&entries](const std::string& ion_series)
  {
    FragmentIndex_test fi;
    auto params = fi.getParameters();
    params.setValue("enzyme", "no cleavage");
    params.setValue("peptide:min_size", 0);
    params.setValue("peptide:max_size", 100);
    params.setValue("peptide:min_mass", 0);
    params.setValue("peptide:max_mass", 50000);
    params.setValue("fragment:min_mz", 0);
    params.setValue("fragment:max_mz", 50000);
    params.setValue("fragment:min_ion_index", 0);
    params.setValue("modifications:variable", std::vector<std::string> {});
    params.setValue("modifications:fixed", std::vector<std::string> {});
    params.setValue("ions:add_b_ions", "false");
    params.setValue("ions:add_y_ions", "false");
    params.setValue(ion_series, "true");
    fi.setParameters(params);
    fi.build(entries);
    std::vector<double> mzs;
    for (const auto& f : fi.getFragments()) mzs.push_back(f.fragment_mz_);
    std::sort(mzs.begin(), mzs.end());
    return mzs;
  };
  const std::vector<double> zp1_mzs = indexed_mzs("ions:add_zp1_ions");
  const std::vector<double> z_mzs = indexed_mzs("ions:add_z_ions");

  TheoreticalSpectrumGenerator tsg;
  Param tsg_param = tsg.getParameters();
  tsg_param.setValue("add_b_ions", "false");
  tsg_param.setValue("add_y_ions", "false");
  tsg_param.setValue("add_zp1_ions", "true");
  tsg.setParameters(tsg_param);
  PeakSpectrum theo;
  tsg.getSpectrum(theo, AASequence::fromString(seq), 1, 1);
  theo.sortByPosition();

  TEST_EQUAL(zp1_mzs.size(), seq.size() - 1)
  ABORT_IF(zp1_mzs.size() != theo.size() || z_mzs.size() != zp1_mzs.size())
  const double hydrogen = EmpiricalFormula("H").getMonoWeight();
  for (Size i = 0; i < zp1_mzs.size(); ++i)
  {
    TEST_REAL_SIMILAR(zp1_mzs[i], theo[i].getMZ())
    TEST_REAL_SIMILAR(zp1_mzs[i], z_mzs[i] + hydrogen)
  }
}
END_SECTION

// ions:electron_ions indexes c and z+1 ions apart from the main ion series. Queried without them, the
// index must give the candidates of an index that lacks them; queried with them, those of an index
// that holds them in the main series. The spectrum holds the y ions of THQPSANLDIK and the c and z+1
// ions of NDSIQLHTAPK, which has the same composition and hence the same precursor mass.
START_SECTION([EXTRA] ions:electron_ions are matched only on request)
{
  const std::vector<FASTAFile::FASTAEntry> entries {{"p1", "p1", "THQPSANLDIK"}, {"p2", "p2", "NDSIQLHTAPK"}};
  auto build_index = [&entries](FragmentIndex& fi, bool electron_ions, bool c_zp1_in_main_series)
  {
    auto params = fi.getParameters();
    params.setValue("enzyme", "no cleavage");
    params.setValue("peptide:min_size", 0);
    params.setValue("peptide:max_size", 100);
    params.setValue("peptide:min_mass", 0);
    params.setValue("peptide:max_mass", 50000);
    params.setValue("fragment:min_mz", 0);
    params.setValue("fragment:max_mz", 50000);
    params.setValue("fragment:mass_tolerance", 20.0);
    params.setValue("fragment:mass_tolerance_unit", "ppm");
    params.setValue("modifications:variable", std::vector<std::string> {});
    params.setValue("modifications:fixed", std::vector<std::string> {});
    params.setValue("ions:add_c_ions", c_zp1_in_main_series ? "true" : "false");
    params.setValue("ions:add_zp1_ions", c_zp1_in_main_series ? "true" : "false");
    params.setValue("ions:electron_ions", electron_ions ? "true" : "false");
    fi.setParameters(params);
    fi.build(entries);
  };
  FragmentIndex by_index, electron_index, union_index;
  build_index(by_index, false, false);
  build_index(electron_index, true, false);
  build_index(union_index, false, true);
  TEST_EQUAL(electron_index.getNumFragments() > by_index.getNumFragments(), true)
  TEST_EQUAL(electron_index.getNumFragments(), union_index.getNumFragments())

  auto ions = [](const std::string& seq_str, bool y, bool c_zp1)
  {
    TheoreticalSpectrumGenerator tsg;
    Param tsg_param = tsg.getParameters();
    tsg_param.setValue("add_b_ions", "false");
    tsg_param.setValue("add_y_ions", y ? "true" : "false");
    tsg_param.setValue("add_c_ions", c_zp1 ? "true" : "false");
    tsg_param.setValue("add_zp1_ions", c_zp1 ? "true" : "false");
    tsg.setParameters(tsg_param);
    PeakSpectrum ion_spectrum;
    tsg.getSpectrum(ion_spectrum, AASequence::fromString(seq_str), 1, 1);
    return ion_spectrum;
  };
  MSSpectrum spec = ions("THQPSANLDIK", true, false);
  for (const Peak1D& peak : ions("NDSIQLHTAPK", false, true)) spec.push_back(peak);
  spec.sortByPosition();
  spec.setMSLevel(2);
  Precursor prec;
  prec.setMZ(AASequence::fromString("THQPSANLDIK").getMZ(2));
  prec.setCharge(2);
  spec.setPrecursors({prec});

  // candidates as (peptide sequence, number of matched fragments), best first
  auto candidates = [&entries, &spec](FragmentIndex& fi, bool with_electron_ions)
  {
    FragmentIndex::SpectrumMatchesTopN sms;
    fi.querySpectrum(spec, entries, sms, with_electron_ions);
    std::vector<std::pair<std::string, uint32_t>> result;
    for (const auto& hit : sms.hits_)
    {
      const FragmentIndex::Peptide& pep = fi.getPeptides()[hit.peptide_idx_];
      result.emplace_back(entries[pep.protein_idx].sequence.substr(pep.sequence_.first, pep.sequence_.second), hit.num_matched_);
    }
    return result;
  };
  const auto by_candidates = candidates(by_index, false);
  const auto without = candidates(electron_index, false);
  const auto with = candidates(electron_index, true);
  const auto union_candidates = candidates(union_index, false);
  ABORT_IF(by_candidates.empty() || with.empty())
  TEST_EQUAL(without == by_candidates, true)
  TEST_EQUAL(with == union_candidates, true)
  TEST_STRING_EQUAL(by_candidates[0].first, "THQPSANLDIK")
  TEST_STRING_EQUAL(with[0].first, "NDSIQLHTAPK")
  // the default overload does not match the c and z+1 ions
  FragmentIndex::SpectrumMatchesTopN sms_default;
  electron_index.querySpectrum(spec, entries, sms_default);
  TEST_EQUAL(sms_default.hits_.size(), without.size())
}
END_SECTION

// Test multi-mod-per-site: two different variable mods targeting the same AA (C)
// and fragment count correctness with modifications
START_SECTION(multi_mod_per_site)
{
  // Peptide with 2 C sites — both Glutathione(C) and Carbamidomethyl(C) are variable
  const std::vector<FASTAFile::FASTAEntry> entries {{"p", "p", "ACACK"}};

  FragmentIndex_test mmTest;
  auto params = mmTest.getParameters();
  params.setValue("enzyme", "no cleavage");
  params.setValue("peptide:min_size", 0);
  params.setValue("peptide:max_size", 100);
  params.setValue("peptide:min_mass", 0);
  params.setValue("peptide:max_mass", 50000);
  params.setValue("fragment:min_mz", 0);
  params.setValue("fragment:max_mz", 50000);
  params.setValue("fragment:min_ion_index", 0); // include all ions for fragment count check
  params.setValue("modifications:variable_max_per_peptide", 2);
  params.setValue("modifications:variable", std::vector<std::string> {"Oxidation (M)"});
  params.setValue("modifications:fixed", std::vector<std::string> {"Carbamidomethyl (C)"});
  mmTest.setParameters(params);

  mmTest.build(entries);

  // "ACACK" has no M, so no variable mod sites → only 1 peptide (fixed C mods only)
  TEST_EQUAL(mmTest.getPeptides().size(), 1)
  // All peptides should have bitmask 0 (no variable mods)
  TEST_EQUAL(mmTest.getPeptides()[0].mod_bitmask_, 0u)
  TEST_TRUE(mmTest.peptidesSorted())
  TEST_TRUE(mmTest.fragmentsSorted())
  // Fragment count: 2*(5-1) = 8 for b+y ions
  TEST_EQUAL(mmTest.fragmentCountForPeptide(0), 8)
}
END_SECTION

// Test variable mods on M with fixed mods on C — verifies bitmask enumeration
START_SECTION(fixed_plus_variable_mods)
{
  const std::vector<FASTAFile::FASTAEntry> entries {{"p", "p", "ACMK"}};

  FragmentIndex_test fvTest;
  auto params = fvTest.getParameters();
  params.setValue("enzyme", "no cleavage");
  params.setValue("peptide:min_size", 0);
  params.setValue("peptide:max_size", 100);
  params.setValue("peptide:min_mass", 0);
  params.setValue("peptide:max_mass", 50000);
  params.setValue("fragment:min_mz", 0);
  params.setValue("fragment:max_mz", 50000);
  params.setValue("fragment:min_ion_index", 0); // include all ions for fragment count check
  params.setValue("modifications:variable_max_per_peptide", 2);
  params.setValue("modifications:variable", std::vector<std::string> {"Oxidation (M)"});
  params.setValue("modifications:fixed", std::vector<std::string> {"Carbamidomethyl (C)"});
  fvTest.setParameters(params);

  fvTest.build(entries);

  // "ACMK": 1 M site → 2 peptides (bitmask 0 = no Ox, bitmask 1 = Ox on M)
  TEST_EQUAL(fvTest.getPeptides().size(), 2)
  TEST_TRUE(fvTest.peptidesSorted())
  TEST_TRUE(fvTest.fragmentsSorted())

  // Both variants should produce 2*(4-1) = 6 fragments each
  for (size_t i = 0; i < fvTest.getPeptides().size(); ++i)
  {
    TEST_EQUAL(fvTest.fragmentCountForPeptide(static_cast<UInt32>(i)), 6)
  }

  // Verify reconstructModifiedSequence produces valid sequences
  for (const auto& pep : fvTest.getPeptides())
  {
    AASequence reconstructed = fvTest.reconstructModifiedSequence(pep, entries);
    TEST_EQUAL(reconstructed.size(), 4)
    // C at position 1 should always have Carbamidomethyl (fixed mod)
    TEST_TRUE(reconstructed[1].isModified())
    // M at position 2: modified only when bitmask bit 0 is set
    TEST_EQUAL(reconstructed[2].isModified(), (pep.mod_bitmask_ & 1u) != 0)
  }
}
END_SECTION

// The variable modifications of a residue take their slots (bits) in the order of their full ids: neither in the order
// of the parameter nor in that of their heap addresses (getModifications() returns a hash map keyed by pointer), which
// changes from run to run and decides the slots past the 31st and the order of equal-mass peptidoforms.
START_SECTION([EXTRA] variable modifications take their slots in the order of their full ids)
{
  const std::vector<std::string> by_id{"Label:13C(6)15N(2)+TMT6plex (K)", "Phospho (S)", "TMT6plex (K)", "TMT6plex (S)"};
  for (const std::vector<std::string>& variable : {by_id, std::vector<std::string>(by_id.rbegin(), by_id.rend())})
  {
    FragmentIndex_test fi;
    auto params = fi.getParameters();
    params.setValue("modifications:variable", variable);
    params.setValue("modifications:fixed", std::vector<std::string>{});
    fi.setParameters(params);
    TEST_EQUAL(fi.modificationSlotIds("SK"), "Phospho (S), TMT6plex (S), Label:13C(6)15N(2)+TMT6plex (K), TMT6plex (K)")
  }
}
END_SECTION

// Cross-validate bitmask enumeration against ModifiedPeptideGenerator.
// For each test case: build FragmentIndex with bitmask path, also run
// ModifiedPeptideGenerator independently, then compare:
//   1. Same number of modification variants
//   2. Same set of precursor masses (within float tolerance)
//   3. Reconstructed AASequences match the ModifiedPeptideGenerator output
START_SECTION(cross_validate_vs_ModifiedPeptideGenerator)
{
  // Helper lambda: run ModifiedPeptideGenerator on a peptide string and return
  // sorted vector of (precursor_mz_charge1, AASequence_string) pairs
  auto run_modpepgen = [](const std::string& pep_str,
                          const std::vector<std::string>& fixed_mod_names,
                          const std::vector<std::string>& var_mod_names,
                          size_t max_var_mods) -> std::vector<std::pair<float, std::string>>
  {
    AASequence unmod = AASequence::fromString(pep_str);
    AASequence mod = AASequence(unmod);

    ModifiedPeptideGenerator::MapToResidueType fixed_mods;
    ModifiedPeptideGenerator::MapToResidueType var_mods;
    if (!fixed_mod_names.empty())
    {
      StringList sl(fixed_mod_names.begin(), fixed_mod_names.end());
      fixed_mods = ModifiedPeptideGenerator::getModifications(sl);
      ModifiedPeptideGenerator::applyFixedModifications(fixed_mods, mod);
    }
    std::vector<AASequence> variants;
    if (!var_mod_names.empty())
    {
      StringList sl(var_mod_names.begin(), var_mod_names.end());
      var_mods = ModifiedPeptideGenerator::getModifications(sl);
      ModifiedPeptideGenerator::applyVariableModifications(var_mods, mod, max_var_mods, variants);
    }
    else
    {
      variants.push_back(mod);
    }

    std::vector<std::pair<float, std::string>> result;
    for (const auto& v : variants)
    {
      result.emplace_back(static_cast<float>(v.getMZ(1)), v.toString());
    }
    std::sort(result.begin(), result.end());
    return result;
  };

  // Helper: build FragmentIndex, collect sorted (precursor_mz, reconstructed_string) pairs
  auto run_fragment_index = [](const std::string& seq,
                               const std::vector<std::string>& fixed_mod_names,
                               const std::vector<std::string>& var_mod_names,
                               size_t max_var_mods) -> std::vector<std::pair<float, std::string>>
  {
    std::vector<FASTAFile::FASTAEntry> entries {{"p", "p", seq}};
    FragmentIndex fi;
    auto params = fi.getParameters();
    params.setValue("enzyme", "no cleavage");
    params.setValue("peptide:min_size", 0);
    params.setValue("peptide:max_size", 100);
    params.setValue("peptide:min_mass", 0);
    params.setValue("peptide:max_mass", 50000);
    params.setValue("fragment:min_mz", 0);
    params.setValue("fragment:max_mz", 50000);
    params.setValue("modifications:variable_max_per_peptide", static_cast<int>(max_var_mods));
    params.setValue("modifications:variable", std::vector<std::string>(var_mod_names.begin(), var_mod_names.end()));
    params.setValue("modifications:fixed", std::vector<std::string>(fixed_mod_names.begin(), fixed_mod_names.end()));
    fi.setParameters(params);
    fi.build(entries);

    std::vector<std::pair<float, std::string>> result;
    for (const auto& pep : fi.getPeptides())
    {
      AASequence reconstructed = fi.reconstructModifiedSequence(pep, entries);
      result.emplace_back(pep.precursor_mz_, reconstructed.toString());
    }
    std::sort(result.begin(), result.end());
    return result;
  };

  // --- Test case 1: Simple Oxidation(M) + Carbamidomethyl(C) ---
  {
    auto mpg = run_modpepgen("ACMACK", {"Carbamidomethyl (C)"}, {"Oxidation (M)"}, 2);
    auto fi  = run_fragment_index("ACMACK", {"Carbamidomethyl (C)"}, {"Oxidation (M)"}, 2);
    TEST_EQUAL(fi.size(), mpg.size())
    for (size_t i = 0; i < std::min(fi.size(), mpg.size()); ++i)
    {
      TEST_REAL_SIMILAR(fi[i].first, mpg[i].first)
      TEST_EQUAL(fi[i].second, mpg[i].second)
    }
  }

  // --- Test case 2: Multiple M sites ---
  {
    auto mpg = run_modpepgen("DFDMDMDM", {}, {"Oxidation (M)"}, 2);
    auto fi  = run_fragment_index("DFDMDMDM", {}, {"Oxidation (M)"}, 2);
    TEST_EQUAL(fi.size(), mpg.size())
    for (size_t i = 0; i < std::min(fi.size(), mpg.size()); ++i)
    {
      TEST_REAL_SIMILAR(fi[i].first, mpg[i].first)
      TEST_EQUAL(fi[i].second, mpg[i].second)
    }
  }

  // --- Test case 3: N-terminal variable mod (Carbamyl) + residue mod (Oxidation) ---
  {
    auto mpg = run_modpepgen("KAAAAAAAMA", {}, {"Carbamyl (N-term)", "Oxidation (M)"}, 2);
    auto fi  = run_fragment_index("KAAAAAAAMA", {}, {"Carbamyl (N-term)", "Oxidation (M)"}, 2);
    TEST_EQUAL(fi.size(), mpg.size())
    for (size_t i = 0; i < std::min(fi.size(), mpg.size()); ++i)
    {
      TEST_REAL_SIMILAR(fi[i].first, mpg[i].first)
      TEST_EQUAL(fi[i].second, mpg[i].second)
    }
  }

  // --- Test case 4: Two different variable mods on same AA (C) ---
  {
    auto mpg = run_modpepgen("ACAACAACA", {}, {"Glutathione (C)", "Carbamidomethyl (C)"}, 1);
    auto fi  = run_fragment_index("ACAACAACA", {}, {"Glutathione (C)", "Carbamidomethyl (C)"}, 1);
    TEST_EQUAL(fi.size(), mpg.size())
    for (size_t i = 0; i < std::min(fi.size(), mpg.size()); ++i)
    {
      TEST_REAL_SIMILAR(fi[i].first, mpg[i].first)
      TEST_EQUAL(fi[i].second, mpg[i].second)
    }
  }

  // --- Test case 5: No modifiable sites ---
  {
    auto mpg = run_modpepgen("AAAAAAAAA", {"Carbamidomethyl (C)"}, {"Oxidation (M)"}, 2);
    auto fi  = run_fragment_index("AAAAAAAAA", {"Carbamidomethyl (C)"}, {"Oxidation (M)"}, 2);
    TEST_EQUAL(fi.size(), mpg.size())
    for (size_t i = 0; i < std::min(fi.size(), mpg.size()); ++i)
    {
      TEST_REAL_SIMILAR(fi[i].first, mpg[i].first)
      TEST_EQUAL(fi[i].second, mpg[i].second)
    }
  }

  // --- Test case 6: Fixed + variable mods, max_var_mods=3, multiple site types ---
  {
    auto mpg = run_modpepgen("ACMACMACA", {"Carbamidomethyl (C)"}, {"Oxidation (M)"}, 3);
    auto fi  = run_fragment_index("ACMACMACA", {"Carbamidomethyl (C)"}, {"Oxidation (M)"}, 3);
    TEST_EQUAL(fi.size(), mpg.size())
    for (size_t i = 0; i < std::min(fi.size(), mpg.size()); ++i)
    {
      TEST_REAL_SIMILAR(fi[i].first, mpg[i].first)
      TEST_EQUAL(fi[i].second, mpg[i].second)
    }
  }
}
END_SECTION

// --- Asymmetric precursor window: Task 8 tests 1-3 ---

START_SECTION((pair<size_t, size_t> getPeptidesInMassWindow(float, const pair<float, float>&) const))
{
  // Symmetric default [20, 20] ppm — each peptide retrieves itself within its own mass window.
  // Uses the high-level self-hit helper `testQuery`, which is the behavioural equivalent of
  // a getPeptidesInMassWindow round-trip (peptide -> theoretical spectrum -> back to peptide_idx).
  FragmentIndex_test fi;
  Param p = fi.getParameters();
  p.setValue("precursor:mass_tolerance_lower", 20.0);
  p.setValue("precursor:mass_tolerance_upper", 20.0);
  p.setValue("precursor:mass_tolerance_unit", "ppm");
  // include all fragment ions so testQuery's `num_matched >= spec.size()` can be satisfied
  p.setValue("fragment:min_ion_index", 0);
  // restrict to iso=0 so the test isolates the symmetric-window self-hit semantics
  p.setValue("precursor:isotope_error_min", 0);
  p.setValue("precursor:isotope_error_max", 0);
  fi.setParameters(p);

  // Build a small fixture
  vector<FASTAFile::FASTAEntry> entries;
  FASTAFile::FASTAEntry e;
  e.identifier = "TEST1";
  e.sequence = "PEPTIDER";
  entries.push_back(e);
  fi.build(entries);

  TEST_EQUAL(fi.testQuery(2, true, entries), true);
}
END_SECTION

START_SECTION((asymmetric window compensates precursor calibration offset))
{
  // Instrument reads precursor m/z +8 ppm high. A symmetric [5, 5] ppm window misses the peptide
  // at iso=0, because the observed mass sits 8 ppm ABOVE the peptide — outside [-5, +5] ppm.
  // Compensating asymmetrically by widening the LOWER side ([15, 5] ppm) shifts the window
  // down to cover the peptide: [-15, +5] ppm around the observed mass includes the true mass.
  //
  // Isotope iteration is collapsed to [0, 0] so the test observes *only* the window behaviour
  // under investigation (iso=±1 would otherwise reshape the effective window by ±1.003 Da).
  FragmentIndex_test fi;
  Param p = fi.getParameters();
  p.setValue("precursor:mass_tolerance_unit", "ppm");
  p.setValue("fragment:min_ion_index", 0);
  p.setValue("precursor:isotope_error_min", 0);
  p.setValue("precursor:isotope_error_max", 0);

  vector<FASTAFile::FASTAEntry> entries;
  FASTAFile::FASTAEntry e;
  e.identifier = "TEST";
  e.sequence = "PEPTIDER";
  entries.push_back(e);

  // First run: symmetric tight — should NOT find
  p.setValue("precursor:mass_tolerance_lower", 5.0);
  p.setValue("precursor:mass_tolerance_upper", 5.0);
  fi.setParameters(p);
  fi.build(entries);

  // Construct a query spectrum whose precursor is shifted +8 ppm
  AASequence seq = AASequence::fromString("PEPTIDER");
  MSSpectrum spec;
  Precursor prec;
  const double true_mz = seq.getMZ(2);
  prec.setMZ(true_mz * (1.0 + 8e-6));   // +8 ppm
  prec.setCharge(2);
  spec.getPrecursors().push_back(prec);
  spec.setMSLevel(2);

  // Build a minimal theoretical spectrum for the query (all b/y ions, charge 1)
  TheoreticalSpectrumGenerator tsg;
  PeakSpectrum theo;
  tsg.getSpectrum(theo, seq, 1, 1);
  for (const auto& peak : theo) spec.push_back(peak);
  spec.sortByPosition();

  FragmentIndex::SpectrumMatchesTopN sms_tight;
  fi.querySpectrum(spec, sms_tight);
  TEST_EQUAL(sms_tight.hits_.empty(), true);

  // Second run: asymmetric [15, 5] ppm — widen the LOWER side to compensate the +8 ppm bias
  p.setValue("precursor:mass_tolerance_lower", 15.0);
  p.setValue("precursor:mass_tolerance_upper", 5.0);
  fi.setParameters(p);

  FragmentIndex::SpectrumMatchesTopN sms_asym;
  fi.querySpectrum(spec, sms_asym);
  TEST_NOT_EQUAL(sms_asym.hits_.size(), 0);
}
END_SECTION

START_SECTION((static bool isOpenSearchMode(double, double, bool)))
{
  // Strict > threshold. 1000 ppm stays closed.
  TEST_EQUAL(FragmentIndex::isOpenSearchMode(500.0,  1500.0, true), true);
  TEST_EQUAL(FragmentIndex::isOpenSearchMode(999.0,   999.0, true), false);
  TEST_EQUAL(FragmentIndex::isOpenSearchMode(1000.0, 1000.0, true), false);
  TEST_EQUAL(FragmentIndex::isOpenSearchMode(1000.0001, 1000.0, true), true);

  // Da unit — threshold 1.0
  TEST_EQUAL(FragmentIndex::isOpenSearchMode(0.9, 0.9, false), false);
  TEST_EQUAL(FragmentIndex::isOpenSearchMode(1.0, 1.0, false), false);
  TEST_EQUAL(FragmentIndex::isOpenSearchMode(1.1, 0.5, false), true);
}
END_SECTION

// --- Asymmetric precursor window: Task 9 observable-proxy isotope tests ---

START_SECTION((open-mode forces isotope_error iteration to [0,0]))
{
  // Observable-proxy: under open mode, a fixture with isotope_error_range [-2, +2]
  // produces the same PSM set as [0, 0] — proving iteration collapsed.
  vector<FASTAFile::FASTAEntry> entries;
  FASTAFile::FASTAEntry e;
  e.identifier = "TEST";
  e.sequence = "PEPTIDER";
  entries.push_back(e);

  // Run 1: open mode with user iso range [-2, +2]
  FragmentIndex_test fi_a;
  Param p_a = fi_a.getParameters();
  p_a.setValue("precursor:mass_tolerance_lower", 0.5);
  p_a.setValue("precursor:mass_tolerance_upper", 1.5);  // 1.5 Da > 1.0 → open mode
  p_a.setValue("precursor:mass_tolerance_unit", "Da");
  p_a.setValue("precursor:isotope_error_min", -2);
  p_a.setValue("precursor:isotope_error_max", +2);
  fi_a.setParameters(p_a);
  fi_a.build(entries);

  // Run 2: open mode with iso range [0, 0]
  FragmentIndex_test fi_b;
  Param p_b = fi_b.getParameters();
  p_b.setValue("precursor:mass_tolerance_lower", 0.5);
  p_b.setValue("precursor:mass_tolerance_upper", 1.5);
  p_b.setValue("precursor:mass_tolerance_unit", "Da");
  p_b.setValue("precursor:isotope_error_min", 0);
  p_b.setValue("precursor:isotope_error_max", 0);
  fi_b.setParameters(p_b);
  fi_b.build(entries);

  // Construct identical query spectrum for both
  AASequence seq = AASequence::fromString("PEPTIDER");
  MSSpectrum spec;
  Precursor prec;
  prec.setMZ(seq.getMZ(2));
  prec.setCharge(2);
  spec.getPrecursors().push_back(prec);
  spec.setMSLevel(2);
  TheoreticalSpectrumGenerator tsg;
  PeakSpectrum theo;
  tsg.getSpectrum(theo, seq, 1, 1);
  for (const auto& peak : theo) spec.push_back(peak);
  spec.sortByPosition();

  FragmentIndex::SpectrumMatchesTopN sms_a, sms_b;
  fi_a.querySpectrum(spec, sms_a);
  fi_b.querySpectrum(spec, sms_b);

  // Equal PSM set sizes → iteration collapsed (the [-2,+2] config did NOT produce more hits)
  TEST_EQUAL(sms_a.hits_.size(), sms_b.hits_.size());
}
END_SECTION

START_SECTION((asymmetric closed window interacts with isotope_error iteration))
{
  // [5, 15] ppm + isotope_error [-1, +2]. A multi-peptide fixture covered by a closed-mode
  // asymmetric window; each peptide self-hits under testQuery (observable proxy for the
  // combined window + iso_error iteration path).
  // Use 'no cleavage' so the full fasta sequences become distinct peptides with distinct masses.
  vector<FASTAFile::FASTAEntry> entries;
  FASTAFile::FASTAEntry e1, e2, e3;
  e1.identifier = "P1"; e1.sequence = "PEPTIDER";      // mass m0
  e2.identifier = "P2"; e2.sequence = "PEPTIDERG";     // mass ~m0+57 Da (G = 57.02)
  e3.identifier = "P3"; e3.sequence = "PEPTIDERA";     // mass ~m0+71 Da (A = 71.04)
  entries = {e1, e2, e3};

  FragmentIndex_test fi;
  Param p = fi.getParameters();
  p.setValue("enzyme", "no cleavage");
  p.setValue("precursor:mass_tolerance_lower", 5.0);
  p.setValue("precursor:mass_tolerance_upper", 15.0);
  p.setValue("precursor:mass_tolerance_unit", "ppm");
  p.setValue("precursor:isotope_error_min", -1);
  p.setValue("precursor:isotope_error_max", +2);
  // Include all fragment peaks (low-mz + low-index) so testQuery can satisfy num_matched >= spec.size()
  p.setValue("fragment:min_ion_index", 0);
  p.setValue("fragment:min_mz", 0);
  p.setValue("fragment:max_mz", 50000);
  fi.setParameters(p);
  fi.build(entries);

  // Query each peptide's own theoretical spectrum and verify self-hit via testQuery
  TEST_EQUAL(fi.testQuery(2, true, entries), true);
}
END_SECTION

// --- Task 10: parameter validation throws ---

START_SECTION((validation: negative magnitude rejected))
{
  FragmentIndex fi;
  Param p = fi.getParameters();
  p.setValue("precursor:mass_tolerance_lower", -5.0);  // invalid: below setMinFloat(0.0)
  p.setValue("precursor:mass_tolerance_upper", 10.0);
  p.setValue("precursor:mass_tolerance_unit", "ppm");
  // checkDefaults_ fires from setParameters via the min-float check
  TEST_EXCEPTION(Exception::InvalidParameter, fi.setParameters(p));
}
END_SECTION

START_SECTION((validation: zero-width window rejected))
{
  FragmentIndex fi;
  Param p = fi.getParameters();
  p.setValue("precursor:mass_tolerance_lower", 0.0);
  p.setValue("precursor:mass_tolerance_upper", 0.0);   // sum == 0 → rejected
  p.setValue("precursor:mass_tolerance_unit", "ppm");
  TEST_EXCEPTION(Exception::InvalidParameter, fi.setParameters(p));
}
END_SECTION

START_SECTION((validation: NaN rejected))
{
  FragmentIndex fi;
  Param p = fi.getParameters();
  p.setValue("precursor:mass_tolerance_lower", 10.0);
  p.setValue("precursor:mass_tolerance_upper", std::numeric_limits<double>::quiet_NaN());
  p.setValue("precursor:mass_tolerance_unit", "ppm");
  TEST_EXCEPTION(Exception::InvalidParameter, fi.setParameters(p));
}
END_SECTION

// ---------------------------------------------------------------------------
// Half-open vs closed-closed peptide_idx_range contract
// ---------------------------------------------------------------------------
// getPeptidesInMassWindow returns a HALF-OPEN [first, second) index range.
// Previously the callers (searchDifferentPrecursorRanges and
// FragmentIndex::query()) treated the range as closed-closed, spuriously
// including the peptide at index `second` — a peptide whose precursor_mz is
// strictly greater than the window's upper bound. The tests below pin the
// half-open contract and guard against a regression of the callers.

START_SECTION((getPeptidesInMassWindow half-open contract))
{
  // Build an index with 5 well-separated peptide masses. peptide:enzyme=no cleavage
  // makes each FASTA entry one peptide with a predictable mass.
  FragmentIndex_test fi;
  Param p = fi.getParameters();
  p.setValue("precursor:mass_tolerance_unit", "Da");
  p.setValue("precursor:mass_tolerance_lower", 1000.0);   // wide at build time — the
  p.setValue("precursor:mass_tolerance_upper", 1000.0);   // window we test with is passed
                                                           // directly to getPeptidesInMassWindow,
                                                           // not derived from these params.
  p.setValue("enzyme", "no cleavage");
  p.setValue("peptide:min_size", 1);
  fi.setParameters(p);

  std::vector<FASTAFile::FASTAEntry> entries;
  FASTAFile::FASTAEntry e1, e2, e3, e4, e5;
  e1.identifier = "P1"; e1.sequence = "AAAK";        // ~ 388 Da
  e2.identifier = "P2"; e2.sequence = "AAAAK";       // ~ 459 Da
  e3.identifier = "P3"; e3.sequence = "AAAAAK";      // ~ 530 Da
  e4.identifier = "P4"; e4.sequence = "AAAAAAK";     // ~ 601 Da
  e5.identifier = "P5"; e5.sequence = "AAAAAAAK";    // ~ 672 Da
  entries = {e1, e2, e3, e4, e5};
  fi.build(entries);

  const auto& peptides = fi.getPeptides();
  TEST_EQUAL(peptides.size(), 5u);
  // Peptides are sorted ascending by precursor_mz_ after build().
  TEST_EQUAL(peptides[0].precursor_mz_ < peptides[1].precursor_mz_, true);
  TEST_EQUAL(peptides[3].precursor_mz_ < peptides[4].precursor_mz_, true);

  // Case 1: narrow window at a middle peptide excludes both neighbours.
  const float p2_mass = peptides[2].precursor_mz_;
  auto r1 = fi.getPeptidesInMassWindow(p2_mass, {-10.0f, 10.0f});
  TEST_EQUAL(r1.first, 2u);
  TEST_EQUAL(r1.second, 3u);   // HALF-OPEN: [2, 3) — only peptide 2
  // peptide at index r1.second (== 3) must have mass STRICTLY GREATER than the
  // window's upper bound. This is the half-open invariant the callers must respect.
  TEST_EQUAL(peptides[r1.second].precursor_mz_ > p2_mass + 10.0f, true);

  // Case 2: window at the last peptide — second == size() is the half-open sentinel.
  const float p5_mass = peptides[4].precursor_mz_;
  auto r2 = fi.getPeptidesInMassWindow(p5_mass, {-10.0f, 10.0f});
  TEST_EQUAL(r2.first, 4u);
  TEST_EQUAL(r2.second, 5u);   // [4, 5) == [4, size())

  // Case 3: window at the first peptide.
  const float p1_mass = peptides[0].precursor_mz_;
  auto r3 = fi.getPeptidesInMassWindow(p1_mass, {-10.0f, 10.0f});
  TEST_EQUAL(r3.first, 0u);
  TEST_EQUAL(r3.second, 1u);

  // Case 4: empty window in the gap between two peptides.
  const float gap_mass = (peptides[1].precursor_mz_ + peptides[2].precursor_mz_) * 0.5f;
  const float gap_tol = (peptides[2].precursor_mz_ - peptides[1].precursor_mz_) * 0.25f;
  auto r4 = fi.getPeptidesInMassWindow(gap_mass, {-gap_tol, gap_tol});
  TEST_EQUAL(r4.first, r4.second);   // empty range (first == second)

  // Case 5: window entirely below all peptides.
  auto r5 = fi.getPeptidesInMassWindow(100.0f, {-10.0f, 10.0f});
  TEST_EQUAL(r5.first, 0u);
  TEST_EQUAL(r5.second, 0u);   // empty at the beginning

  // Case 6: window entirely above all peptides.
  auto r6 = fi.getPeptidesInMassWindow(10000.0f, {-10.0f, 10.0f});
  TEST_EQUAL(r6.first, 5u);
  TEST_EQUAL(r6.second, 5u);   // empty at the end (first == size == second)

  // Case 7: wide window covering all peptides — second == size() signals "no peptide past end".
  auto r7 = fi.getPeptidesInMassWindow(peptides[2].precursor_mz_, {-10000.0f, 10000.0f});
  TEST_EQUAL(r7.first, 0u);
  TEST_EQUAL(r7.second, 5u);

  // Case 8: upper bound EXACTLY at a peptide's mass. upper_bound returns the first
  // iterator strictly greater than the bound, so a peptide whose mass equals the bound
  // IS included in the half-open range.
  const float lo_mass = peptides[1].precursor_mz_;
  const float hi_mass = peptides[2].precursor_mz_;
  const float upper_offset = hi_mass - lo_mass;   // so lo_mass + upper_offset == hi_mass
  auto r8 = fi.getPeptidesInMassWindow(lo_mass, {0.0f, upper_offset});
  TEST_EQUAL(r8.first, 1u);
  // peptide 2 (mass == upper bound) IS included; peptide 3 is not.
  TEST_EQUAL(r8.second, 3u);   // [1, 3) contains peptides 1 and 2
}
END_SECTION

START_SECTION(([EXTRA] getPeptidesInMassWindow(): the mass bins give the range of a search among all entries))
{
  using Range = std::pair<size_t, size_t>;
  // the search among all entries
  const auto plain = [](const FragmentIndex& fi, float mass, const std::pair<float, float>& window) -> Range
  {
    const auto& peptides = fi.getPeptides();
    if (window.first > window.second) return {0, 0};
    const auto lower = std::lower_bound(peptides.begin(), peptides.end(), mass + window.first,
                                        [](const FragmentIndex::Peptide& a, float b) { return a.precursor_mz_ < b; });
    const auto upper = std::upper_bound(peptides.begin(), peptides.end(), mass + window.second,
                                        [](float b, const FragmentIndex::Peptide& a) { return b < a.precursor_mz_; });
    return {static_cast<size_t>(lower - peptides.begin()), static_cast<size_t>(upper - peptides.begin())};
  };
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const std::vector<std::pair<float, float>> windows = {{0.0f, 0.0f}, {-0.0005f, 0.0005f}, {-0.02f, 0.01f}, {-1.5f, 3.0f}, {-150.0f, 500.0f},
                                                        {0.0f, 1.0f / 1024.0f}, {-1.0f / 1024.0f, 0.0f}, {0.01f, -0.01f}, {-inf, 0.0f}, {0.0f, inf},
                                                        {-1.0e9f, 1.0e9f}, {nan, 0.0f}, {0.0f, nan}};
  // Compares getPeptidesInMassWindow() with the search among all entries: around every entry, on the borders of its
  // bin and of the next one, below the lightest and above the heaviest entry, for a negative, infinite or NaN mass
  Size checked = 0, differences = 0;
  const auto compare = [&](const FragmentIndex& fi)
  {
    std::vector<float> masses = {-5.0f, -0.0f, 0.0f, 1.0f / 2048.0f, 1.0f, 15999.9995f, 16000.0f, 20000.0f, 1.0e9f, 3.0e38f, inf, -inf, nan};
    for (const auto& peptide : fi.getPeptides())
    {
      const float mass = peptide.precursor_mz_;
      const float border = std::floor(mass * 1024.0f) / 1024.0f;
      for (const float m : {mass, std::nextafter(mass, 0.0f), std::nextafter(mass, inf), border, std::nextafter(border, 0.0f),
                            border + 1.0f / 1024.0f, std::nextafter(border + 1.0f / 1024.0f, 0.0f), mass - 300.0f, mass + 300.0f})
      {
        masses.push_back(m);
      }
    }
    for (const float mass : masses)
    {
      for (const auto& window : windows)
      {
        differences += (fi.getPeptidesInMassWindow(mass, window) == plain(fi, mass, window)) ? 0 : 1;
        ++checked;
      }
    }
  };

  FragmentIndex_test fi;
  // not built: no entries, no bins
  TEST_EQUAL(fi.massBinCount(), 0)
  compare(fi);
  TEST_TRUE(fi.getPeptidesInMassWindow(500.0f, {-10.0f, 10.0f}) == Range(0, 0))

  Param p = fi.getParameters();
  p.setValue("decoys", "false");
  p.setValue("enzyme", "no cleavage");
  p.setValue("peptide:min_size", 1);
  fi.setParameters(p);
  // one entry
  fi.build({{"P1", "", "AAAAAK"}});
  TEST_EQUAL(fi.getPeptides().size(), 1)
  TEST_EQUAL(fi.massBinCount(), 3) // (the bin of the entry, and two more)
  compare(fi);
  TEST_TRUE(fi.getPeptidesInMassWindow(fi.getPeptides()[0].precursor_mz_, {0.0f, 0.0f}) == Range(0, 1))
  // no entries (the only peptide is too short)
  p.setValue("peptide:min_size", 7);
  fi.setParameters(p);
  fi.build({{"P1", "", "AAAAAK"}});
  TEST_EQUAL(fi.getPeptides().size(), 0)
  TEST_EQUAL(fi.massBinCount(), 0)
  compare(fi);

  // many entries, some of equal mass and some in one bin (G + G and N differ by 0.00000 Da, K and Q by 0.036 Da)
  p.setValue("enzyme", "Trypsin");
  p.setValue("peptide:min_size", 5);
  p.setValue("peptide:missed_cleavages", 2);
  p.setValue("modifications:variable", std::vector<std::string>{"Oxidation (M)"});
  fi.setParameters(p);
  const std::vector<FASTAFile::FASTAEntry> db = {{"P1", "", "MPEPGGTIDEKPEPNTIDEKAMDEQKMSTQMPEPKGGQMSTMK"},
                                                 {"P2", "", "PEPTIDEQRPEPTIDEKRAMDEKKMSTKMPEPRGGKMSTMRCMQEDKQQMMCR"},
                                                 {"P3", "", "TIDEPEPKEDITPEPKAAGGSSKAANSSKGGAASSKWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWK"}};
  fi.build(db);
  TEST_TRUE(fi.getPeptides().size() > 50)
  TEST_TRUE(fi.massBinCount() > 0)
  compare(fi);
  // the search among all entries (no bins) gives the same ranges
  FragmentIndex_test all;
  all.setParameters(p);
  all.build(db);
  all.dropMassBins();
  TEST_EQUAL(all.massBinCount(), 0)
  Size differences_all = 0;
  for (const auto& peptide : fi.getPeptides())
  {
    for (const auto& window : windows)
    {
      differences_all += (fi.getPeptidesInMassWindow(peptide.precursor_mz_, window) == all.getPeptidesInMassWindow(peptide.precursor_mz_, window)) ? 0 : 1;
    }
  }
  TEST_EQUAL(differences_all, 0)
  // another build, generatePeptides() and clear() leave no bins of the entries before
  const Size bins_before = fi.massBinCount();
  fi.build({{"P1", "", "AAAAAK"}});
  TEST_EQUAL(fi.getPeptides().size(), 1)
  TEST_TRUE(fi.massBinCount() > 0 && fi.massBinCount() < bins_before)
  compare(fi);
  fi.generatePeptides(db); // (adds the peptides of db to the one of the build)
  TEST_TRUE(fi.getPeptides().size() > 50)
  TEST_EQUAL(fi.massBinCount(), 0)
  compare(fi);
  fi.build(db);
  TEST_EQUAL(fi.massBinCount(), bins_before)
  fi.clear();
  TEST_EQUAL(fi.massBinCount(), 0)
  compare(fi);

  // a database in parts by mass: the index of a part has the bins of its mass range only
  {
    Param routed = p;
    routed.setValue("peptide:deduplicate", "true");
    routed.setValue("precursor:mass_tolerance_lower", 20.0);
    routed.setValue("precursor:mass_tolerance_upper", 20.0);
    routed.setValue("precursor:mass_tolerance_unit", "ppm");
    TempDir temp;
    FragmentIndex_test::MassBins parts;
    parts.directory = temp.getPath();
    parts.width = 256;
    FragmentIndex_test planner;
    planner.setParameters(routed);
    planner.partition(db, 1, parts);
    Size built = 0;
    for (Size b = 0; b < parts.counts.size(); ++b)
    {
      if (parts.counts[b] == 0) continue;
      FragmentIndex_test part;
      part.setParameters(routed);
      part.buildBin(db, parts, b);
      ++built;
      const float lightest = part.getPeptides().front().precursor_mz_, heaviest = part.getPeptides().back().precursor_mz_;
      TEST_EQUAL(part.massBinCount(), static_cast<Size>(heaviest * 1024.0f) - static_cast<Size>(lightest * 1024.0f) + 3)
      TEST_TRUE(part.massBinCount() <= 256 * 1024 + 3)
      compare(part);
    }
    TEST_TRUE(built > 1)
  }

  // an entry of 16000 Da or more: no bins (a bin number would not be exact), all entries are searched
  p.setValue("enzyme", "no cleavage");
  p.setValue("peptide:min_size", 1);
  p.setValue("peptide:max_size", 200);
  p.setValue("peptide:max_mass", 40000);
  p.setValue("modifications:variable", std::vector<std::string>{});
  fi.setParameters(p);
  fi.build({{"P1", "", "AAAAAK"}, {"P2", "", std::string(90, 'W')}});
  TEST_EQUAL(fi.getPeptides().size(), 2)
  TEST_TRUE(fi.getPeptides().back().precursor_mz_ > 16000.0f)
  TEST_EQUAL(fi.massBinCount(), 0)
  compare(fi);
  // and just below: bins
  fi.build({{"P1", "", "AAAAAK"}, {"P2", "", std::string(85, 'W')}});
  TEST_EQUAL(fi.getPeptides().size(), 2)
  TEST_TRUE(fi.getPeptides().back().precursor_mz_ > 15800.0f && fi.getPeptides().back().precursor_mz_ < 16000.0f)
  TEST_EQUAL(fi.massBinCount(), static_cast<Size>(fi.getPeptides().back().precursor_mz_ * 1024.0f)
                                - static_cast<Size>(fi.getPeptides().front().precursor_mz_ * 1024.0f) + 3)
  compare(fi);

  TEST_TRUE(checked > 10000)
  TEST_EQUAL(differences, 0)
}
END_SECTION

START_SECTION((FragmentIndex does not score the peptide at range.second (closed-closed regression guard)))
{
  // Regression guard: before fixing the callers, FragmentIndex::query() used strict `>`
  // to decide loop termination (treating range.second as inclusive) and
  // searchDifferentPrecursorRanges sized candidates_iso_error.hits_ with `second - first + 1`,
  // creating a spurious slot for the out-of-window neighbour peptide. queryPeaks would then
  // write that neighbour's fragment matches into the spurious slot, making it appear in the
  // PSM output even though its precursor mass was strictly outside the user's window.
  //
  // Fixture: two peptides A (light) and B (heavy, +71 Da outside). Query uses A's precursor
  // mass but B's theoretical fragment peaks — so if the old closed-closed iteration is still
  // active, B scores perfectly as a spurious hit. With the half-open fix, B is excluded from
  // the candidate range and never written into hits.

  FragmentIndex_test fi;
  Param p = fi.getParameters();
  p.setValue("precursor:min_charge", 1); // a recorded charge outside of the range is not searched
  p.setValue("precursor:mass_tolerance_unit", "Da");
  p.setValue("precursor:mass_tolerance_lower", 5.0);
  p.setValue("precursor:mass_tolerance_upper", 5.0);
  p.setValue("precursor:isotope_error_min", 0);
  p.setValue("precursor:isotope_error_max", 0);
  p.setValue("enzyme", "no cleavage");
  p.setValue("peptide:min_size", 1);
  p.setValue("fragment:min_ion_index", 0);
  p.setValue("fragment:min_mz", 0);
  p.setValue("fragment:max_mz", 50000);
  fi.setParameters(p);

  std::vector<FASTAFile::FASTAEntry> entries;
  FASTAFile::FASTAEntry eA, eB;
  eA.identifier = "A"; eA.sequence = "PEPTIDER";      // ~ 957 Da
  eB.identifier = "B"; eB.sequence = "PEPTIDERA";     // ~ 957 + 71 = 1028 Da (well outside 10 Da window)
  entries = {eA, eB};
  fi.build(entries);

  const auto& peptides = fi.getPeptides();
  TEST_EQUAL(peptides.size(), 2u);
  // Lighter (A) sorts to index 0, heavier (B) to index 1.
  TEST_EQUAL(peptides[0].precursor_mz_ < peptides[1].precursor_mz_, true);
  const size_t idx_A = 0u;
  const size_t idx_B = 1u;
  // Confirm B is genuinely outside A's window.
  TEST_EQUAL(peptides[idx_B].precursor_mz_ > peptides[idx_A].precursor_mz_ + 5.0f, true);

  // Confirm getPeptidesInMassWindow returns the half-open single-peptide range [0, 1).
  auto range = fi.getPeptidesInMassWindow(peptides[idx_A].precursor_mz_, {-5.0f, 5.0f});
  TEST_EQUAL(range.first, idx_A);
  TEST_EQUAL(range.second, idx_A + 1);  // points past A but BEFORE B

  // Construct a query spectrum: precursor m/z is A's, fragment peaks are B's theoretical fragments.
  // If the pre-fix closed-closed iteration were still active, B would be processed and its
  // fragment matches would be written via (peptide_idx - first) into a spurious slot.
  AASequence seqB = AASequence::fromString(eB.sequence);
  TheoreticalSpectrumGenerator tsg;
  Param tsg_params = tsg.getParameters();
  tsg_params.setValue("add_first_prefix_ion", "true");
  tsg.setParameters(tsg_params);
  PeakSpectrum theoB;
  tsg.getSpectrum(theoB, seqB, 1, 1);

  MSSpectrum spec;
  for (const auto& peak : theoB) spec.push_back(peak);
  spec.sortByPosition();
  Precursor prec;
  prec.setMZ(peptides[idx_A].precursor_mz_);
  prec.setCharge(1);
  spec.getPrecursors().push_back(prec);
  spec.setMSLevel(2);

  FragmentIndex::SpectrumMatchesTopN sms;
  fi.querySpectrum(spec, sms);

  // Post-fix expectation: peptide B is never scored, because its index (1) is the `second`
  // bound of the half-open range and the query loop stops strictly before it. No hit in
  // sms.hits_ should reference idx_B.
  bool found_B_hit = false;
  for (const auto& hit : sms.hits_)
  {
    if (hit.peptide_idx_ == idx_B && hit.num_matched_ > 0)
    {
      found_B_hit = true;
      break;
    }
  }
  TEST_EQUAL(found_B_hit, false);
}
END_SECTION

// ============================================================================
// Peptide-mass mode (low_memory) — mother-peptide indexing
// ============================================================================

START_SECTION((mother enumeration on a small protein))
{
  // 19-aa protein, length window [8, 12]. Naive SPEC_NONE enumeration produces 50
  // sub-peptides (see "peptide:enzyme_specificity" section above). The peptide-mass mode replaces
  // that with one mother per start position i in [0, L - min_length] = [0, 11]:
  // 12 mothers of length min(12, L - i). Every sub-peptide is a prefix of the mother
  // at its start; the index holds one entry (prefix mass) per sub-peptide.
  const std::vector<FASTAFile::FASTAEntry> entries{{"p", "p", "AKACDEFGRHILMNPQSTV"}};

  FragmentIndex_test fi;
  auto p = fi.getParameters();
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 8);
  p.setValue("peptide:max_size", 12);
  p.setValue("peptide:min_mass", 0);
  p.setValue("peptide:max_mass", 50000);
  p.setValue("modifications:variable", std::vector<std::string>{});
  p.setValue("modifications:fixed", std::vector<std::string>{});
  p.setValue("low_memory", "true");
  fi.setParameters(p);
  fi.build(entries);

  TEST_EQUAL(fi.isPeptideMassMode(), true)
  TEST_EQUAL(fi.getPeptides().size(), 12u)

  std::set<size_t> starts;
  for (const auto& pep : fi.getPeptides())
  {
    TEST_EQUAL(pep.mod_bitmask_, 0u)
    TEST_EQUAL(pep.sequence_.second, std::min<size_t>(12, 19 - pep.sequence_.first))
    starts.insert(pep.sequence_.first);
  }
  TEST_EQUAL(starts.size(), 12u)
  TEST_EQUAL(*starts.rbegin(), 11u)
  // one entry per sub-peptide of length 8..12
  TEST_EQUAL(fi.getNumFragments(), 50u)
}
END_SECTION

START_SECTION((Peptide-mass mode: is skipped when enzyme_specificity != none))
{
  // low_memory only takes effect under SPEC_NONE. For SPEC_FULL the flag is
  // ignored and the standard tryptic digestion path runs.
  const std::vector<FASTAFile::FASTAEntry> entries{{"p", "p", "AKACDEFGRHILMNPQSTV"}};
  FragmentIndex_test fi;
  auto p = fi.getParameters();
  p.setValue("enzyme", "Trypsin");
  p.setValue("peptide:enzyme_specificity", "full");
  p.setValue("peptide:missed_cleavages", 0);
  p.setValue("peptide:min_size", 2);
  p.setValue("peptide:max_size", 100);
  p.setValue("peptide:min_mass", 0);
  p.setValue("peptide:max_mass", 50000);
  p.setValue("modifications:variable", std::vector<std::string>{});
  p.setValue("modifications:fixed", std::vector<std::string>{});
  p.setValue("low_memory", "true");
  fi.setParameters(p);
  fi.build(entries);

  TEST_EQUAL(fi.isPeptideMassMode(), false)
  // 3 fully-tryptic products (same result as the specificity=full test above).
  TEST_EQUAL(fi.getPeptides().size(), 3u)
}
END_SECTION

START_SECTION((realizePrefixLength locates the correct sub-peptide length))
{
  // Build a peptide-mass index on a 19-aa protein, compute the exact mass of a known
  // sub-peptide (first 10 residues, N-anchored), and verify the realization step
  // picks up that length when given the exact target mass.
  const std::vector<FASTAFile::FASTAEntry> entries{{"p", "p", "AKACDEFGRHILMNPQSTV"}};
  FragmentIndex_test fi;
  auto p = fi.getParameters();
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 8);
  p.setValue("peptide:max_size", 12);
  p.setValue("peptide:min_mass", 0);
  p.setValue("peptide:max_mass", 50000);
  p.setValue("modifications:variable", std::vector<std::string>{});
  p.setValue("modifications:fixed", std::vector<std::string>{});
  p.setValue("low_memory", "true");
  fi.setParameters(p);
  fi.build(entries);

  // Target: the 10-residue prefix "AKACDEFGRH" of the mother at position 0, (M+H)+.
  AASequence known = AASequence::fromString("AKACDEFGRH");
  const double target_mh_plus = known.getMonoWeight() + Constants::PROTON_MASS_U;

  // Find the mother starting at position 0 of protein 0.
  const auto& peptides = fi.getPeptides();
  size_t mother_idx = peptides.size();
  for (size_t i = 0; i < peptides.size(); ++i)
  {
    if (peptides[i].protein_idx == 0
        && peptides[i].sequence_.first == 0)
    {
      mother_idx = i;
      break;
    }
  }
  TEST_NOT_EQUAL(mother_idx, peptides.size())

  // 10 ppm symmetric tolerance is ample for an exact-mass lookup.
  const int realized = fi.realizePrefixLength(peptides[mother_idx], entries,
                                            target_mh_plus, 10.0, 10.0, /*ppm=*/true);
  TEST_EQUAL(realized, 10)

  AASequence realized_seq = fi.reconstructRealizedSubSequence(
      peptides[mother_idx], entries, static_cast<size_t>(realized));
  TEST_EQUAL(realized_seq.toUnmodifiedString(), "AKACDEFGRH")
}
END_SECTION

START_SECTION((realizePrefixLength realizes the whole mother and honors an asymmetric tolerance))
{
  const std::vector<FASTAFile::FASTAEntry> entries{{"p", "p", "AKACDEFGRHILMNPQSTV"}};
  FragmentIndex_test fi;
  auto p = fi.getParameters();
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 8);
  p.setValue("peptide:max_size", 12);
  p.setValue("peptide:min_mass", 0);
  p.setValue("peptide:max_mass", 50000);
  p.setValue("modifications:variable", std::vector<std::string>{});
  p.setValue("modifications:fixed", std::vector<std::string>{});
  p.setValue("low_memory", "true");
  fi.setParameters(p);
  fi.build(entries);

  // Target: the last 9 residues of the protein, protein[10..19) = "ILMNPQSTV": the whole mother at position 10
  // (its length is capped by the protein end).
  AASequence known = AASequence::fromString("ILMNPQSTV");
  const double target_mh_plus = known.getMonoWeight() + Constants::PROTON_MASS_U;

  const auto& peptides = fi.getPeptides();
  size_t mother_idx = peptides.size();
  for (size_t i = 0; i < peptides.size(); ++i)
  {
    if (peptides[i].protein_idx == 0 && peptides[i].sequence_.first == 10)
    {
      mother_idx = i;
      break;
    }
  }
  TEST_NOT_EQUAL(mother_idx, peptides.size())
  TEST_EQUAL(peptides[mother_idx].sequence_.second, 9u)

  const int realized = fi.realizePrefixLength(peptides[mother_idx], entries,
                                            target_mh_plus, 10.0, 10.0, /*ppm=*/true);
  TEST_EQUAL(realized, 9)

  // Asymmetric-tolerance regression (review L3): shift the target ABOVE
  // the true mass so realized_mass - shifted_target ≈ -50 mDa (negative).
  // That delta is inside [-tol_lower, +tol_upper] only if tol_lower ≥ 50 mDa.
  // A symmetric max(lower, upper) collapse would silently admit both cases
  // below; the asymmetric implementation rejects the tight-lower config.
  const double shifted_high = target_mh_plus + 0.05; // ~50 mDa ≈ 50 ppm at mass 1000
  // Loose lower (500 ppm ≈ 500 mDa), tight upper (10 ppm ≈ 10 mDa): accept.
  TEST_EQUAL(fi.realizePrefixLength(peptides[mother_idx], entries,
                                   shifted_high,
                                   /*lower=*/500.0, /*upper=*/10.0, /*ppm=*/true), 9)
  // Tight lower (10 ppm), loose upper (500 ppm): reject (negative delta
  // exceeds the tight lower bound; upper bound irrelevant here).
  TEST_EQUAL(fi.realizePrefixLength(peptides[mother_idx], entries,
                                   shifted_high,
                                   /*lower=*/10.0, /*upper=*/500.0, /*ppm=*/true), -1)

  AASequence realized_seq = fi.reconstructRealizedSubSequence(
      peptides[mother_idx], entries, static_cast<size_t>(realized));
  TEST_EQUAL(realized_seq.toUnmodifiedString(), "ILMNPQSTV")
}
END_SECTION

START_SECTION((Peptide-mass mode: fragment-index size is smaller than naive SPEC_NONE))
{
  // The whole point of the peptide-mass mode is the memory win: one mother per protein position and one
  // index entry (its mass) per sub-peptide, while the naive SPEC_NONE path holds an entry
  // per sub-peptide and all of its fragments.
  const std::vector<FASTAFile::FASTAEntry> entries{{"p", "p", "AKACDEFGRHILMNPQSTV"}};
  auto base_params = [](){
    Param p;
    p.setValue("peptide:enzyme_specificity", "none");
    p.setValue("peptide:min_size", 8);
    p.setValue("peptide:max_size", 12);
    p.setValue("peptide:min_mass", 0);
    p.setValue("peptide:max_mass", 50000);
    p.setValue("modifications:variable", std::vector<std::string>{});
    p.setValue("modifications:fixed", std::vector<std::string>{});
    return p;
  };

  FragmentIndex_test fi_naive;
  Param p_naive = fi_naive.getParameters();
  p_naive.update(base_params());
  p_naive.setValue("low_memory", "false");
  fi_naive.setParameters(p_naive);
  fi_naive.build(entries);

  FragmentIndex_test fi_masses;
  Param p_masses = fi_masses.getParameters();
  p_masses.update(base_params());
  p_masses.setValue("low_memory", "true");
  fi_masses.setParameters(p_masses);
  fi_masses.build(entries);

  TEST_EQUAL(fi_naive.isPeptideMassMode(), false)
  TEST_EQUAL(fi_masses.isPeptideMassMode(), true)

  // The peptide-mass index has fewer peptides (12 mothers vs 50 subpeptides).
  TEST_EQUAL(fi_masses.getPeptides().size(), 12u)
  TEST_EQUAL(fi_naive.getPeptides().size(), 50u)
  // and an entry per sub-peptide instead of its fragments
  TEST_EQUAL(fi_masses.getNumFragments(), 50u)
  TEST_EQUAL(fi_naive.getNumFragments() > 5 * fi_masses.getNumFragments(), true)
}
END_SECTION

START_SECTION((reconstructRealizedSubSequence applies fixed modifications))
{
  // Configure Carbamidomethyl on cysteine. Build peptide-mass index. For a mother whose
  // realized sub-peptide contains a C, reconstructRealizedSubSequence must apply
  // the fixed mod (not just return the raw substring). This exercises the
  // fixed-mod pathway in the realization reconstruction, which was not covered
  // by the basic realization tests above.
  const std::vector<FASTAFile::FASTAEntry> entries{{"p", "p", "AKACDEFGRHILMNPQSTV"}};

  FragmentIndex_test fi;
  auto p = fi.getParameters();
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 8);
  p.setValue("peptide:max_size", 12);
  p.setValue("peptide:min_mass", 0);
  p.setValue("peptide:max_mass", 50000);
  p.setValue("modifications:variable", std::vector<std::string>{});
  p.setValue("modifications:fixed", std::vector<std::string>{"Carbamidomethyl (C)"});
  p.setValue("low_memory", "true");
  fi.setParameters(p);
  fi.build(entries);

  // Find the mother starting at position 0. Its realized 8-mer = "AKACDEFG"
  // — the third residue is C, which must carry Carbamidomethyl after reconstruction.
  const auto& peptides = fi.getPeptides();
  size_t mother_idx = peptides.size();
  for (size_t i = 0; i < peptides.size(); ++i)
  {
    if (peptides[i].protein_idx == 0
        && peptides[i].sequence_.first == 0)
    {
      mother_idx = i;
      break;
    }
  }
  TEST_NOT_EQUAL(mother_idx, peptides.size())

  AASequence realized_seq = fi.reconstructRealizedSubSequence(peptides[mother_idx], entries, 8u);
  TEST_EQUAL(realized_seq.toUnmodifiedString(), "AKACDEFG")
  TEST_EQUAL(realized_seq.size(), 8u)
  // toString() renders the modification inline — the exact format is
  // "AKAC(Carbamidomethyl)DEFG" when the fixed mod has been applied.
  TEST_EQUAL(realized_seq.toString(), "AKAC(Carbamidomethyl)DEFG")
}
END_SECTION

START_SECTION((peptide-mass index admits a candidate whose sub-peptide matches an observed precursor))
{
  // End-to-end sanity: build a peptide-mass index, synthesize a spectrum from a known
  // sub-peptide's b/y ions, query it, and verify at least one candidate hits the
  // mother containing that sub-peptide.
  const std::vector<FASTAFile::FASTAEntry> entries{{"p", "p", "AKACDEFGRHILMNPQSTV"}};

  FragmentIndex_test fi;
  auto p = fi.getParameters();
  p.setValue("precursor:min_charge", 1); // a recorded charge outside of the range is not searched
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 8);
  p.setValue("peptide:max_size", 12);
  p.setValue("peptide:min_mass", 0);
  p.setValue("peptide:max_mass", 50000);
  p.setValue("precursor:mass_tolerance_lower", 20.0);
  p.setValue("precursor:mass_tolerance_upper", 20.0);
  p.setValue("precursor:mass_tolerance_unit", "ppm");
  p.setValue("fragment:mass_tolerance", 20.0);
  p.setValue("fragment:mass_tolerance_unit", "ppm");
  p.setValue("precursor:isotope_error_min", 0);
  p.setValue("precursor:isotope_error_max", 0);
  p.setValue("modifications:variable", std::vector<std::string>{});
  p.setValue("modifications:fixed", std::vector<std::string>{});
  p.setValue("low_memory", "true");
  p.setValue("fragment:min_matched_ions", 3);
  fi.setParameters(p);
  fi.build(entries);

  // Synthesize b/y ions of "ACDEFGRHIL" (starts at protein pos 2, length 10 — a prefix of
  // the mother at pos 2).
  TheoreticalSpectrumGenerator tsg;
  Param tsg_p = tsg.getParameters();
  tsg_p.setValue("add_metainfo", "true");
  tsg.setParameters(tsg_p);

  AASequence target = AASequence::fromString("ACDEFGRHIL");
  PeakSpectrum theo;
  tsg.getSpectrum(theo, target, 1, 1);
  theo.sortByPosition();

  MSSpectrum spec;
  for (const auto& peak : theo) spec.push_back(peak);
  Precursor prec;
  prec.setMZ(target.getMonoWeight() + Constants::PROTON_MASS_U); // (M+H)+ as charge-1 m/z
  prec.setCharge(1);
  spec.getPrecursors().push_back(prec);
  spec.setMSLevel(2);

  FragmentIndex::SpectrumMatchesTopN sms;
  fi.querySpectrum(spec, entries, sms);

  // The candidate is the prefix of length 10 of the mother at pos 2, with all its b and y ions
  // (b3..b9, y3..y9: fragment:min_ion_index 2) matched.
  bool found = false;
  for (const auto& hit : sms.hits_)
  {
    const auto& mother = fi.getPeptides()[hit.peptide_idx_];
    if (mother.sequence_.first == 2 && hit.realized_length_ == 10u)
    {
      found = true;
      TEST_EQUAL(hit.num_matched_, 14u)
      TEST_EQUAL(fi.reconstructRealizedSubSequence(mother, entries, hit.realized_length_, hit.subset_bitmask_).toString(), "ACDEFGRHIL")
    }
  }
  TEST_EQUAL(found, true)
}
END_SECTION

START_SECTION((peptide-mass query is safe and correct when a smaller index is queried after a larger one on the same thread))
{
  // querySpectrumPeptideMasses_'s scratch buffers are thread_local and persist across queries AND
  // across different / rebuilt FragmentIndex instances on the same thread (e.g. the smaller
  // final chunk of a chunked search). Nothing may carry over from the larger index: run
  // under _GLIBCXX_ASSERTIONS / ASan for full teeth; the assertions below cover the result
  // staying correct after the shrink.
  auto make_masses = [](FragmentIndex_test& fi) {
    Param p = fi.getParameters();
    p.setValue("precursor:min_charge", 1); // a recorded charge outside of the range is not searched
    p.setValue("peptide:enzyme_specificity", "none");
    p.setValue("peptide:min_size", 8);
    p.setValue("peptide:max_size", 12);
    p.setValue("peptide:min_mass", 0);
    p.setValue("peptide:max_mass", 50000);
    p.setValue("precursor:mass_tolerance_lower", 20.0);
    p.setValue("precursor:mass_tolerance_upper", 20.0);
    p.setValue("precursor:mass_tolerance_unit", "ppm");
    p.setValue("fragment:mass_tolerance", 20.0);
    p.setValue("fragment:mass_tolerance_unit", "ppm");
    p.setValue("precursor:isotope_error_min", 0);
    p.setValue("precursor:isotope_error_max", 0);
    p.setValue("modifications:variable", std::vector<std::string>{});
    p.setValue("modifications:fixed", std::vector<std::string>{});
    p.setValue("low_memory", "true");
    p.setValue("fragment:min_matched_ions", 3);
    fi.setParameters(p);
  };
  auto make_spectrum = [](const std::string& seq) {
    TheoreticalSpectrumGenerator tsg;
    Param tsg_p = tsg.getParameters();
    tsg_p.setValue("add_metainfo", "true");
    tsg.setParameters(tsg_p);
    AASequence target = AASequence::fromString(seq);
    PeakSpectrum theo;
    tsg.getSpectrum(theo, target, 1, 1);
    theo.sortByPosition();
    MSSpectrum spec;
    for (const auto& peak : theo) spec.push_back(peak);
    Precursor prec;
    prec.setMZ(target.getMonoWeight() + Constants::PROTON_MASS_U); // (M+H)+ as charge-1 m/z
    prec.setCharge(1);
    spec.getPrecursors().push_back(prec);
    spec.setMSLevel(2);
    return spec;
  };

  // (1) Large index: several distinct 20-aa proteins -> a large mother set. Querying it
  //     populates the thread_local scratch buffers.
  std::vector<FASTAFile::FASTAEntry> large_entries{
    {"L0", "L0", "ACDEFGHIKLMNPQRSTVWY"}, {"L1", "L1", "WYVTSRPNMLKIHGFEDCAQ"},
    {"L2", "L2", "GASTCVLIMPFWYHKRDENQ"}, {"L3", "L3", "MKVLAGDESTPNQRIHFYWC"},
    {"L4", "L4", "PQRSTVWYACDEFGHIKLMN"}, {"L5", "L5", "HRKDENQSTGAVLIMPFWYC"}};
  FragmentIndex_test fi_large;
  make_masses(fi_large);
  fi_large.build(large_entries);
  TEST_EQUAL(fi_large.isPeptideMassMode(), true)
  const size_t large_mothers = fi_large.getPeptides().size();
  {
    MSSpectrum spec = make_spectrum("ACDEFGHIKL"); // 10-mer present in L0
    FragmentIndex::SpectrumMatchesTopN sms;
    fi_large.querySpectrum(spec, large_entries, sms);
  }

  // (2) Small index: one short protein -> far fewer mothers.
  std::vector<FASTAFile::FASTAEntry> small_entries{{"S", "S", "ACDEFGHIKLM"}}; // 11 aa
  FragmentIndex_test fi_small;
  make_masses(fi_small);
  fi_small.build(small_entries);
  const size_t small_mothers = fi_small.getPeptides().size();
  TEST_EQUAL(small_mothers < large_mothers, true) // the index genuinely shrank

  MSSpectrum spec_small = make_spectrum("ACDEFGHIK"); // 9-mer sub-peptide of the small protein
  FragmentIndex::SpectrumMatchesTopN sms_small;
  fi_small.querySpectrum(spec_small, small_entries, sms_small); // <-- shrink path: must not OOB

  // Correctness after the shrink: the sub-peptide is still found.
  bool any_matched = false;
  for (const auto& hit : sms_small.hits_) { if (hit.num_matched_ >= 3u) { any_matched = true; break; } }
  TEST_EQUAL(any_matched, true)
}
END_SECTION

START_SECTION((fragment-index query is deterministic across repeated queries and safe when a smaller index is queried after a larger one on the same thread))
{
  // Regression guard for queryPeaks' thread_local window-relative counting buffers
  // (match_counts / touched_ids). They persist across queries AND across different /
  // rebuilt FragmentIndex instances on the same thread, and are restored to all-zero
  // by a touched-only reset at every block start. Two invariants have teeth here:
  //  (1) repeat determinism — a stale (unreset) count would inflate num_matched_ on
  //      the second query of the same spectrum;
  //  (2) large->small index reuse on one thread (a chunked search's smaller final
  //      chunk) must neither read out of bounds (run under ASan / _GLIBCXX_ASSERTIONS
  //      for full teeth) nor change the result.
  auto make_closed = [](FragmentIndex_test& fi) {
    Param p = fi.getParameters();
    p.setValue("precursor:min_charge", 1); // a recorded charge outside of the range is not searched
    p.setValue("precursor:mass_tolerance_lower", 20.0);
    p.setValue("precursor:mass_tolerance_upper", 20.0);
    p.setValue("precursor:mass_tolerance_unit", "ppm");
    p.setValue("fragment:mass_tolerance", 20.0);
    p.setValue("fragment:mass_tolerance_unit", "ppm");
    p.setValue("precursor:isotope_error_min", 0);
    p.setValue("precursor:isotope_error_max", 0);
    p.setValue("modifications:variable", std::vector<std::string>{});
    p.setValue("modifications:fixed", std::vector<std::string>{});
    p.setValue("peptide:min_size", 6);
    p.setValue("fragment:min_matched_ions", 3);
    fi.setParameters(p);
  };
  auto make_spectrum = [](const std::string& seq) {
    TheoreticalSpectrumGenerator tsg;
    Param tsg_p = tsg.getParameters();
    tsg_p.setValue("add_metainfo", "true");
    tsg.setParameters(tsg_p);
    AASequence target = AASequence::fromString(seq);
    PeakSpectrum theo;
    tsg.getSpectrum(theo, target, 1, 1);
    theo.sortByPosition();
    MSSpectrum spec;
    for (const auto& peak : theo) spec.push_back(peak);
    Precursor prec;
    prec.setMZ(target.getMonoWeight() + Constants::PROTON_MASS_U); // (M+H)+ as charge-1 m/z
    prec.setCharge(1);
    spec.getPrecursors().push_back(prec);
    spec.setMSLevel(2);
    return spec;
  };

  // (1) Larger index: tryptic peptides from several proteins.
  std::vector<FASTAFile::FASTAEntry> large_entries{
    {"L0", "L0", "MAGDEFHILNPKSAMPLEPEPTIDERWYVTSNMLIHGFEDCAK"},
    {"L1", "L1", "GASTCVLIMPFWKANOTHERLONGERSEQRHKDENQSTGAVLK"},
    {"L2", "L2", "PQSTVWYACDEFGHILMNKMKVLAGDESTPNQRIHFYWCAETK"}};
  FragmentIndex_test fi_large;
  make_closed(fi_large);
  fi_large.build(large_entries);
  const size_t large_peptides = fi_large.getPeptides().size();

  MSSpectrum spec = make_spectrum("SAMPLEPEPTIDER"); // tryptic peptide of L0
  FragmentIndex::SpectrumMatchesTopN sms_first, sms_second;
  fi_large.querySpectrum(spec, sms_first);
  fi_large.querySpectrum(spec, sms_second); // same thread, same buffers: must be identical

  TEST_EQUAL(sms_first.hits_.empty(), false)
  TEST_EQUAL(sms_first.hits_.size(), sms_second.hits_.size())
  for (Size i = 0; i < sms_first.hits_.size() && i < sms_second.hits_.size(); ++i)
  {
    TEST_EQUAL(sms_first.hits_[i].peptide_idx_, sms_second.hits_[i].peptide_idx_)
    TEST_EQUAL(sms_first.hits_[i].num_matched_, sms_second.hits_[i].num_matched_)
    TEST_EQUAL(sms_first.hits_[i].precursor_charge_, sms_second.hits_[i].precursor_charge_)
    TEST_EQUAL(sms_first.hits_[i].isotope_error_, sms_second.hits_[i].isotope_error_)
  }

  // (2) Smaller index queried on the same thread afterwards.
  std::vector<FASTAFile::FASTAEntry> small_entries{{"S", "S", "MKSAMPLEPEPTIDERAK"}};
  FragmentIndex_test fi_small;
  make_closed(fi_small);
  fi_small.build(small_entries);
  TEST_EQUAL(fi_small.getPeptides().size() < large_peptides, true) // genuinely smaller

  FragmentIndex::SpectrumMatchesTopN sms_small;
  fi_small.querySpectrum(spec, sms_small); // reuse path: must not OOB, must still match

  bool small_found = false;
  for (const auto& hit : sms_small.hits_) { if (hit.num_matched_ >= 3u) { small_found = true; break; } }
  TEST_EQUAL(small_found, true)
}
END_SECTION

START_SECTION((Peptide-mass mode: matches candidates when a fixed N-terminal modification is configured))
{
  // Build a peptide-mass index with Acetyl (N-term) as a fixed modification and verify
  // that a spectrum synthesized from a sub-peptide with the N-term acetyl applied
  // is correctly matched. Exercises fixed_nterm_delta_ != 0 paths in both
  // build-time fragment generation and query-time precursor-target derivation.
  //
  // Regression guard: the default Carbamidomethyl (C) fixture has
  // fixed_nterm_delta_ == fixed_cterm_delta_ == 0, masking an earlier bug where
  // the query target omitted the terminal delta. A non-default Carbamidomethyl
  // on a non-C residue would be rejected at parameter parse time — Acetyl
  // (N-term) is the minimal non-ANYWHERE fixed-mod that isolates the terminal
  // delta.
  const std::vector<FASTAFile::FASTAEntry> entries{{"p", "p", "AKAGDEFGRHILMNPQSTV"}};

  FragmentIndex_test fi;
  auto p = fi.getParameters();
  p.setValue("precursor:min_charge", 1); // a recorded charge outside of the range is not searched
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 8);
  p.setValue("peptide:max_size", 12);
  p.setValue("peptide:min_mass", 0);
  p.setValue("peptide:max_mass", 50000);
  p.setValue("precursor:mass_tolerance_lower", 20.0);
  p.setValue("precursor:mass_tolerance_upper", 20.0);
  p.setValue("precursor:mass_tolerance_unit", "ppm");
  p.setValue("fragment:mass_tolerance", 20.0);
  p.setValue("fragment:mass_tolerance_unit", "ppm");
  p.setValue("precursor:isotope_error_min", 0);
  p.setValue("precursor:isotope_error_max", 0);
  p.setValue("modifications:variable", std::vector<std::string>{});
  p.setValue("modifications:fixed", std::vector<std::string>{"Acetyl (N-term)"});
  p.setValue("low_memory", "true");
  p.setValue("fragment:min_matched_ions", 3);
  fi.setParameters(p);
  fi.build(entries);

  // Target: "AGDEFGRHIL" (sub-peptide at protein pos 2..11) with fixed N-term acetyl.
  AASequence target = AASequence::fromString("AGDEFGRHIL");
  target.setNTerminalModification("Acetyl");
  // Sanity: the modified target's mono weight must include the Acetyl delta.
  TEST_REAL_SIMILAR(
      target.getMonoWeight() - AASequence::fromString("AGDEFGRHIL").getMonoWeight(),
      42.010565);

  TheoreticalSpectrumGenerator tsg;
  Param tsg_p = tsg.getParameters();
  tsg_p.setValue("add_metainfo", "true");
  tsg.setParameters(tsg_p);
  PeakSpectrum theo;
  tsg.getSpectrum(theo, target, 1, 1);
  theo.sortByPosition();

  MSSpectrum spec;
  for (const auto& peak : theo) spec.push_back(peak);
  Precursor prec;
  prec.setMZ(target.getMonoWeight() + Constants::PROTON_MASS_U);
  prec.setCharge(1);
  spec.getPrecursors().push_back(prec);
  spec.setMSLevel(2);

  FragmentIndex::SpectrumMatchesTopN sms;
  fi.querySpectrum(spec, entries, sms);

  bool any_matched = false;
  for (const auto& hit : sms.hits_)
  {
    if (hit.num_matched_ >= 3u) { any_matched = true; break; }
  }
  TEST_EQUAL(any_matched, true)
}
END_SECTION

START_SECTION((Peptide-mass mode: counts the ion series of the configuration, as the fragment index))
{
  // The peptide-mass mode generates the fragments of its candidates as the fragment index does, so any ion
  // series configuration is supported: with ions:add_b_ions=false only the y-ions count.
  const std::vector<FASTAFile::FASTAEntry> entries{{"p", "p", "AKACDEFGRHILMNPQSTV"}};
  AASequence target = AASequence::fromString("ACDEFGRHIL");
  TheoreticalSpectrumGenerator tsg;
  PeakSpectrum theo;
  tsg.getSpectrum(theo, target, 1, 1);
  MSSpectrum spec;
  for (const auto& peak : theo) spec.push_back(peak);
  Precursor prec;
  prec.setMZ(target.getMonoWeight() + Constants::PROTON_MASS_U);
  prec.setCharge(1);
  spec.getPrecursors().push_back(prec);
  spec.setMSLevel(2);

  std::map<std::string, std::set<std::pair<std::string, uint32_t>>> candidates; // by low_memory
  for (const std::string low_memory : {"false", "true"})
  {
    FragmentIndex_test fi;
    auto p = fi.getParameters();
    p.setValue("precursor:min_charge", 1); // a recorded charge outside of the range is not searched
    p.setValue("peptide:enzyme_specificity", "none");
    p.setValue("peptide:min_size", 8);
    p.setValue("peptide:max_size", 12);
    p.setValue("peptide:min_mass", 0);
    p.setValue("peptide:max_mass", 50000);
    p.setValue("precursor:isotope_error_min", 0);
    p.setValue("precursor:isotope_error_max", 0);
    p.setValue("modifications:variable", std::vector<std::string>{});
    p.setValue("modifications:fixed", std::vector<std::string>{});
    p.setValue("fragment:min_matched_ions", 3);
    p.setValue("ions:add_b_ions", "false");
    p.setValue("low_memory", low_memory);
    fi.setParameters(p); // accepted in peptide-mass mode too
    fi.build(entries);
    TEST_EQUAL(fi.isPeptideMassMode(), low_memory == "true")
    FragmentIndex::SpectrumMatchesTopN sms;
    fi.querySpectrum(spec, entries, sms);
    for (const auto& hit : sms.hits_)
    {
      const auto& peptide = fi.getPeptides()[hit.peptide_idx_];
      const AASequence seq = fi.isPeptideMassMode()
        ? fi.reconstructRealizedSubSequence(peptide, entries, hit.realized_length_, hit.subset_bitmask_)
        : fi.reconstructModifiedSequence(peptide, entries);
      candidates[low_memory].insert({seq.toString(), hit.num_matched_});
    }
  }
  // y3..y9 of the target
  TEST_EQUAL(candidates["true"].count({"ACDEFGRHIL", 7u}), 1u)
  TEST_EQUAL(candidates["true"] == candidates["false"], true)
}
END_SECTION

START_SECTION((SpectrumMatch default-initializes subset_bitmask_ and sigma_delta_ to zero))
{
  FragmentIndex::SpectrumMatch sm;
  TEST_EQUAL(sm.num_matched_, 0u)
  TEST_EQUAL(sm.subset_bitmask_, 0u)
  TEST_REAL_SIMILAR(sm.sigma_delta_, 0.0f)
  TEST_EQUAL(sm.precursor_charge_, 0u)
  TEST_EQUAL(sm.isotope_error_, 0)
  TEST_EQUAL(sm.realized_length_, 0u)
  TEST_EQUAL(sm.peptide_idx_, 0u)
}
END_SECTION

START_SECTION((reconstructModifiedSequence of a mother returns its residues))
{
  // A mother carries no variable modification slots (mod_bitmask_ 0).
  const std::vector<FASTAFile::FASTAEntry> entries{{"p", "p", "ACDEFGHIK"}};

  FragmentIndex_test fi;
  auto p = fi.getParameters();
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 8);
  p.setValue("peptide:max_size", 9);
  p.setValue("peptide:min_mass", 0);
  p.setValue("peptide:max_mass", 50000);
  p.setValue("modifications:variable", std::vector<std::string>{"Oxidation (M)"});
  p.setValue("modifications:fixed", std::vector<std::string>{});
  p.setValue("low_memory", "true");
  fi.setParameters(p);
  fi.build(entries);

  const auto& peptides = fi.getPeptides();
  TEST_EQUAL(peptides.size(), 2u) // positions 0 and 1
  for (const auto& mother : peptides)
  {
    TEST_EQUAL(mother.mod_bitmask_, 0u)
    AASequence seq = fi.reconstructModifiedSequence(mother, entries);
    TEST_EQUAL(seq.toString(), entries[0].sequence.substr(mother.sequence_.first, mother.sequence_.second))
  }
}
END_SECTION

START_SECTION((computeSigmaDeltaSet_ returns sorted distinct values for typical config))
{
  // Config: Oxidation (M) + Deamidated (N) + Deamidated (Q), max_per_peptide = 2.
  // Both deamidation variants share the same delta (+0.984016 Da); deduplication
  // collapses them into a single eligible delta for the enumeration.
  // Expected Σ values (Unimod deltas):
  //   0                        (no mods)
  //   0.984016  (1 deamid)
  //   1.968032  (2 deamid)
  //   15.994915 (1 ox)
  //   16.978931 (1 ox + 1 deamid)
  //   31.989830 (2 ox)
  FragmentIndex_test fi;
  auto p = fi.getParameters();
  p.setValue("modifications:variable",
             std::vector<std::string>{"Oxidation (M)", "Deamidated (N)", "Deamidated (Q)"});
  p.setValue("modifications:variable_max_per_peptide", 2);
  p.setValue("modifications:fixed", std::vector<std::string>{});
  fi.setParameters(p);

  auto deltas = fi.exposeComputeSigmaDeltaSet(false, false);

  TEST_EQUAL(deltas.size(), 6u)
  TEST_REAL_SIMILAR(deltas[0], 0.0)
  TEST_REAL_SIMILAR(deltas[1], 0.984016)
  TEST_REAL_SIMILAR(deltas[2], 1.968032)
  TEST_REAL_SIMILAR(deltas[3], 15.994915)
  TEST_REAL_SIMILAR(deltas[4], 16.978931)
  TEST_REAL_SIMILAR(deltas[5], 31.989830)
}
END_SECTION

START_SECTION((computeSigmaDeltaSet_ honors include_prot_nterm_mods flag))
{
  // Config: Acetyl (Protein N-term) only. Without the flag, Σ_set should
  // contain just {0}; with the flag, should contain {0, +42.010565}.
  FragmentIndex_test fi;
  auto p = fi.getParameters();
  p.setValue("modifications:variable",
             std::vector<std::string>{"Acetyl (Protein N-term)"});
  p.setValue("modifications:variable_max_per_peptide", 1);
  p.setValue("modifications:fixed", std::vector<std::string>{});
  fi.setParameters(p);

  auto deltas_without = fi.exposeComputeSigmaDeltaSet(false, false);
  TEST_EQUAL(deltas_without.size(), 1u)
  TEST_REAL_SIMILAR(deltas_without[0], 0.0)

  auto deltas_with = fi.exposeComputeSigmaDeltaSet(true, false);
  TEST_EQUAL(deltas_with.size(), 2u)
  TEST_REAL_SIMILAR(deltas_with[0], 0.0)
  TEST_REAL_SIMILAR(deltas_with[1], 42.010565)
}
END_SECTION

START_SECTION((updateMembers_ populates the three sigma_delta sets))
{
  FragmentIndex_test fi;
  auto p = fi.getParameters();
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("modifications:variable",
             std::vector<std::string>{"Oxidation (M)", "Acetyl (Protein N-term)"});
  p.setValue("modifications:variable_max_per_peptide", 1);
  p.setValue("modifications:fixed", std::vector<std::string>{});
  p.setValue("low_memory", "true");
  fi.setParameters(p);

  const auto& baseline = fi.getSigmaDeltaSet();
  const auto& with_nterm = fi.getSigmaDeltaSetProtNterm();
  const auto& with_cterm = fi.getSigmaDeltaSetProtCterm();

  // Baseline has {0, +15.995} — excludes Acetyl (Protein N-term).
  TEST_EQUAL(baseline.size(), 2u)
  TEST_REAL_SIMILAR(baseline[0], 0.0)
  TEST_REAL_SIMILAR(baseline[1], 15.994915)

  // With N-term extension: {0, +15.995, +42.011}.
  TEST_EQUAL(with_nterm.size(), 3u)
  TEST_REAL_SIMILAR(with_nterm[0], 0.0)
  TEST_REAL_SIMILAR(with_nterm[1], 15.994915)
  TEST_REAL_SIMILAR(with_nterm[2], 42.010565)

  // With C-term extension: same as baseline (no protein C-term mod here).
  TEST_EQUAL(with_cterm.size(), 2u)
}
END_SECTION

START_SECTION((reconstructRealizedSubSequence applies mods from subset_bitmask))
{
  // Build peptide-mass index with Oxidation (M) variable mod. For a mother whose
  // realized 5-mer contains M at position 2, subset_bitmask = 1 (slot 0
  // active → the M slot) must produce AASequence with Oxidation applied.
  const std::vector<FASTAFile::FASTAEntry> entries{{"p", "p", "AKAMCDEFGR"}};

  FragmentIndex_test fi;
  auto p = fi.getParameters();
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 5);
  p.setValue("peptide:max_size", 10);
  p.setValue("peptide:min_mass", 0);
  p.setValue("peptide:max_mass", 50000);
  p.setValue("modifications:variable", std::vector<std::string>{"Oxidation (M)"});
  p.setValue("modifications:variable_max_per_peptide", 1);
  p.setValue("modifications:fixed", std::vector<std::string>{});
  p.setValue("low_memory", "true");
  fi.setParameters(p);
  fi.build(entries);

  // Find the mother starting at position 1 of the protein (so
  // realized 5-mer = "KAMCD", M at sub-peptide position 2).
  const auto& peptides = fi.getPeptides();
  size_t mother_idx = peptides.size();
  for (size_t i = 0; i < peptides.size(); ++i)
  {
    if (peptides[i].protein_idx == 0
        && peptides[i].sequence_.first == 1)
    {
      mother_idx = i;
      break;
    }
  }
  TEST_NOT_EQUAL(mother_idx, peptides.size())

  // subset_bitmask = 0 → plain sub-sequence, no Oxidation.
  AASequence unmod = fi.reconstructRealizedSubSequence(peptides[mother_idx], entries, 5u, 0u);
  TEST_EQUAL(unmod.toString(), "KAMCD")

  // Slot numbering: buildModSlots_ enumerates pure N-term mods first, then
  // per-residue mods left-to-right, then pure C-term mods. With only
  // `Oxidation (M)` configured (ANYWHERE specificity, residue-bound), there
  // are no pure N-term mods, so the M at sub-peptide position 2 is slot 0.
  // subset_bitmask = 1u = 1 << 0 → activate that single slot.
  AASequence ox = fi.reconstructRealizedSubSequence(peptides[mother_idx], entries, 5u, 1u);
  TEST_EQUAL(ox.toString(), "KAM(Oxidation)CD")
}
END_SECTION

START_SECTION((peptide-mass query returns candidate with subset_bitmask for variable-mod spectrum))
{
  // Build peptide-mass index with Oxidation (M) variable mod. Synthesize a spectrum
  // from "ACDEFMGR" with Oxidation applied at the M residue (sub-peptide
  // position 5, 0-based). Query → expect at least one hit with
  // subset_bitmask_ != 0 and sigma_delta_ ≈ 15.995.
  const std::vector<FASTAFile::FASTAEntry> entries{{"p", "p", "AKACDEFMGRHILNPQSTV"}};

  FragmentIndex_test fi;
  auto p = fi.getParameters();
  p.setValue("precursor:min_charge", 1); // a recorded charge outside of the range is not searched
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 8);
  p.setValue("peptide:max_size", 12);
  p.setValue("peptide:min_mass", 0);
  p.setValue("peptide:max_mass", 50000);
  p.setValue("precursor:mass_tolerance_lower", 20.0);
  p.setValue("precursor:mass_tolerance_upper", 20.0);
  p.setValue("precursor:mass_tolerance_unit", "ppm");
  p.setValue("fragment:mass_tolerance", 20.0);
  p.setValue("fragment:mass_tolerance_unit", "ppm");
  p.setValue("precursor:isotope_error_min", 0);
  p.setValue("precursor:isotope_error_max", 0);
  p.setValue("modifications:variable", std::vector<std::string>{"Oxidation (M)"});
  p.setValue("modifications:variable_max_per_peptide", 1);
  p.setValue("modifications:fixed", std::vector<std::string>{});
  p.setValue("low_memory", "true");
  p.setValue("fragment:min_matched_ions", 3);
  fi.setParameters(p);
  fi.build(entries);

  AASequence target = AASequence::fromString("ACDEFMGR");
  target.setModification(5, "Oxidation"); // M residue, 0-based position 5

  TheoreticalSpectrumGenerator tsg;
  Param tsg_p = tsg.getParameters();
  tsg_p.setValue("add_metainfo", "true");
  tsg.setParameters(tsg_p);
  PeakSpectrum theo;
  tsg.getSpectrum(theo, target, 1, 1);
  theo.sortByPosition();

  MSSpectrum spec;
  for (const auto& peak : theo) spec.push_back(peak);
  Precursor prec;
  prec.setMZ(target.getMonoWeight() + Constants::PROTON_MASS_U);
  prec.setCharge(1);
  spec.getPrecursors().push_back(prec);
  spec.setMSLevel(2);

  FragmentIndex::SpectrumMatchesTopN sms;
  fi.querySpectrum(spec, entries, sms);

  bool found_modified = false;
  for (const auto& hit : sms.hits_)
  {
    if (hit.subset_bitmask_ != 0 && std::abs(hit.sigma_delta_ - 15.994915f) < 0.01f)
    {
      found_modified = true;
      break;
    }
  }
  TEST_EQUAL(found_modified, true)
}
END_SECTION

START_SECTION((Peptide-mass mode: emits one SpectrumMatch per valid subset at the same Σ (emit-both)))
{
  // Peptide "ACDEFMGMR" has two M residues at positions 5 and 7 (0-indexed).
  // With Oxidation (M) and max=1, Σ=15.995 is reachable by activating either
  // M individually (two distinct subsets). Each must produce a distinct
  // SpectrumMatch with a different subset_bitmask_.
  //
  // Both peptidoforms share b3(ACD), b4(ACDE), b5(ACDEF) and the y-ions after the
  // second M, enough to meet min_matched_ions=3.
  const std::vector<FASTAFile::FASTAEntry> entries{{"p", "p", "AKACDEFMGMRHILNPQSTV"}};

  FragmentIndex_test fi;
  auto p = fi.getParameters();
  p.setValue("precursor:min_charge", 1); // a recorded charge outside of the range is not searched
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 8);
  p.setValue("peptide:max_size", 12);
  p.setValue("peptide:min_mass", 0);
  p.setValue("peptide:max_mass", 50000);
  p.setValue("precursor:mass_tolerance_lower", 20.0);
  p.setValue("precursor:mass_tolerance_upper", 20.0);
  p.setValue("precursor:mass_tolerance_unit", "ppm");
  p.setValue("fragment:mass_tolerance", 20.0);
  p.setValue("fragment:mass_tolerance_unit", "ppm");
  p.setValue("precursor:isotope_error_min", 0);
  p.setValue("precursor:isotope_error_max", 0);
  p.setValue("modifications:variable", std::vector<std::string>{"Oxidation (M)"});
  p.setValue("modifications:variable_max_per_peptide", 1);
  p.setValue("modifications:fixed", std::vector<std::string>{});
  p.setValue("low_memory", "true");
  p.setValue("fragment:min_matched_ions", 3);
  fi.setParameters(p);
  fi.build(entries);

  // Target "ACDEFMGMR" contains two M residues (positions 5 and 7 in 0-indexed
  // sub-peptide). Apply Oxidation at position 5 (first M).
  AASequence target = AASequence::fromString("ACDEFMGMR");
  target.setModification(5, "Oxidation");

  TheoreticalSpectrumGenerator tsg;
  Param tsg_p = tsg.getParameters();
  tsg_p.setValue("add_metainfo", "true");
  tsg.setParameters(tsg_p);
  PeakSpectrum theo;
  tsg.getSpectrum(theo, target, 1, 1);
  theo.sortByPosition();

  MSSpectrum spec;
  for (const auto& peak : theo) spec.push_back(peak);
  Precursor prec;
  prec.setMZ(target.getMonoWeight() + Constants::PROTON_MASS_U);
  prec.setCharge(1);
  spec.getPrecursors().push_back(prec);
  spec.setMSLevel(2);

  FragmentIndex::SpectrumMatchesTopN sms;
  fi.querySpectrum(spec, entries, sms);

  // Collect the subset_bitmask_ values of modified hits for any mother that
  // could realize "ACDEFMGMR".
  std::set<uint32_t> modified_bitmasks;
  for (const auto& hit : sms.hits_)
  {
    if (hit.subset_bitmask_ != 0
        && std::abs(hit.sigma_delta_ - 15.994915f) < 0.01f)
    {
      modified_bitmasks.insert(hit.subset_bitmask_);
    }
  }
  // Expect at least 2 distinct subsets at Σ=15.995 (Oxidation on first M
  // vs Oxidation on second M).
  TEST_EQUAL(modified_bitmasks.size() >= 2u, true)
}
END_SECTION

START_SECTION((Peptide-mass mode: subset enumeration rejects position conflicts))
{
  // Configure two variable mods that both claim the N-terminal residue
  // (e.g., Acetyl (N-term) + Carbamyl (N-term) — both N-term ANYWHERE).
  // Activating both would conflict on position 0; a subset that tries is
  // rejected. Σ=Σ_acetyl+Σ_carbamyl should have NO valid subset on a
  // peptide where both would apply to the same residue.
  FragmentIndex_test fi;
  auto p = fi.getParameters();
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 5);
  p.setValue("peptide:max_size", 8);
  p.setValue("modifications:variable",
             std::vector<std::string>{"Acetyl (N-term)", "Carbamyl (N-term)"});
  p.setValue("modifications:variable_max_per_peptide", 2);
  p.setValue("modifications:fixed", std::vector<std::string>{});
  p.setValue("low_memory", "true");
  fi.setParameters(p);

  // Σ_delta set should contain 0, +42.011 (Acetyl), +43.006 (Carbamyl),
  // and the SUM +85.017 (activating both — but at query time this subset
  // is rejected by position conflict).
  const auto& deltas = fi.getSigmaDeltaSet();
  TEST_EQUAL(deltas.size() >= 3u, true)

  // The conflict is evaluated at query-time subset enumeration. A direct
  // query-path test for this would require synthesizing a spectrum whose
  // precursor matches Σ=85.017, building the index, and asserting NO
  // SpectrumMatch is emitted for subset_bitmask with both bits active.
  // Simpler invariant: the Σ-set enumeration itself does NOT discriminate,
  // so the set CAN contain 85.017 — it's the subset-time check that rejects.
  // This test asserts only the enumeration invariant; positional rejection
  // is covered by the next test.
}
END_SECTION

START_SECTION((Peptide-mass mode: respects max_variable_mods_per_peptide cap in subset enumeration))
{
  // Three eligible Oxidation (M) sites; max_per_peptide = 1 means no subset
  // with popcount > 1 can be emitted. Σ_delta set should include values up
  // to 1*15.995 only (+ {0, 15.995}).
  FragmentIndex_test fi;
  auto p = fi.getParameters();
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("modifications:variable", std::vector<std::string>{"Oxidation (M)"});
  p.setValue("modifications:variable_max_per_peptide", 1);
  p.setValue("modifications:fixed", std::vector<std::string>{});
  p.setValue("low_memory", "true");
  fi.setParameters(p);

  const auto& deltas = fi.getSigmaDeltaSet();
  TEST_EQUAL(deltas.size(), 2u)
  TEST_REAL_SIMILAR(deltas[0], 0.0)
  TEST_REAL_SIMILAR(deltas[1], 15.994915)

  // Now max=2 → set grows.
  p.setValue("modifications:variable_max_per_peptide", 2);
  fi.setParameters(p);
  const auto& deltas2 = fi.getSigmaDeltaSet();
  TEST_EQUAL(deltas2.size(), 3u)
  TEST_REAL_SIMILAR(deltas2[2], 31.989830)
}
END_SECTION

START_SECTION((Peptide-mass mode: handles identical-delta variable mods without collapsing subsets))
{
  // Two variable mods with identical Δ (Oxidation on M and Oxidation on W,
  // both +15.995) on a peptide containing one M and one W → subsets
  // {bit_for_M_slot} and {bit_for_W_slot} both have Σ=15.995 but are
  // distinct subsets. Must emit both (verified via subset_bitmask_ distinct
  // values on a synthesized spectrum).
  //
  // Note: OpenMS Unimod modifications on different origins share the same
  // ResidueModification delta. Use Oxidation (M) + Oxidation (W) to get
  // two entries with the same delta but different origins.
  const std::vector<FASTAFile::FASTAEntry> entries{{"p", "p", "AKMCDWEFGRHILNPQSTV"}};

  FragmentIndex_test fi;
  auto p = fi.getParameters();
  p.setValue("precursor:min_charge", 1); // a recorded charge outside of the range is not searched
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 8);
  p.setValue("peptide:max_size", 12);
  p.setValue("peptide:min_mass", 0);
  p.setValue("peptide:max_mass", 50000);
  p.setValue("precursor:mass_tolerance_lower", 20.0);
  p.setValue("precursor:mass_tolerance_upper", 20.0);
  p.setValue("precursor:mass_tolerance_unit", "ppm");
  p.setValue("fragment:mass_tolerance", 20.0);
  p.setValue("fragment:mass_tolerance_unit", "ppm");
  p.setValue("precursor:isotope_error_min", 0);
  p.setValue("precursor:isotope_error_max", 0);
  p.setValue("modifications:variable",
             std::vector<std::string>{"Oxidation (M)", "Oxidation (W)"});
  p.setValue("modifications:variable_max_per_peptide", 1);
  p.setValue("modifications:fixed", std::vector<std::string>{});
  p.setValue("low_memory", "true");
  p.setValue("fragment:min_matched_ions", 3);
  fi.setParameters(p);
  fi.build(entries);

  // Target "KMCDWEFG" — M at 0-based position 1, W at position 4. Either
  // Ox on M or Ox on W produces Σ=15.995. Apply Ox on M for the synthesized
  // spectrum; query should return matches with BOTH subset variants (since
  // both have Σ=15.995 and both are valid on the realized sub-peptide).
  AASequence target = AASequence::fromString("KMCDWEFG");
  target.setModification(1, "Oxidation");

  TheoreticalSpectrumGenerator tsg;
  Param tsg_p = tsg.getParameters();
  tsg_p.setValue("add_metainfo", "true");
  tsg.setParameters(tsg_p);
  PeakSpectrum theo;
  tsg.getSpectrum(theo, target, 1, 1);
  theo.sortByPosition();

  MSSpectrum spec;
  for (const auto& peak : theo) spec.push_back(peak);
  Precursor prec;
  prec.setMZ(target.getMonoWeight() + Constants::PROTON_MASS_U);
  prec.setCharge(1);
  spec.getPrecursors().push_back(prec);
  spec.setMSLevel(2);

  FragmentIndex::SpectrumMatchesTopN sms;
  fi.querySpectrum(spec, entries, sms);

  std::set<uint32_t> modified_bitmasks;
  for (const auto& hit : sms.hits_)
  {
    if (hit.subset_bitmask_ != 0
        && std::abs(hit.sigma_delta_ - 15.994915f) < 0.01f)
    {
      modified_bitmasks.insert(hit.subset_bitmask_);
    }
  }
  TEST_EQUAL(modified_bitmasks.size() >= 2u, true)
}
END_SECTION

START_SECTION((peptide-mass query admits PROTEIN_N_TERM variable mod only for anchor-0 mothers))
{
  // Build peptide-mass index with Acetyl (Protein N-term). Two proteins: one where
  // the sub-peptide ACDEFGHI starts the protein; another where ACDEFGHI sits
  // mid-protein.
  //
  // The query spectrum is generated from the UNMODIFIED peptide (b/y ions
  // are unmodified), but the precursor m/z is shifted by the Acetyl delta
  // (+42.010565 Da). The acetylated candidate keeps its y-ions; only the
  // prefix at protein position 0 has a protein N-terminal modification site.
  const std::vector<FASTAFile::FASTAEntry> entries{
      {"anchored", "anchored", "ACDEFGHIJKLMNPQR"},     // ACDEFGHI at pos 0
      {"mid", "mid", "XXXACDEFGHIJKLMNPQR"}              // ACDEFGHI at pos 3
  };

  FragmentIndex_test fi;
  auto p = fi.getParameters();
  p.setValue("precursor:min_charge", 1); // a recorded charge outside of the range is not searched
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 8);
  p.setValue("peptide:max_size", 12);
  p.setValue("peptide:min_mass", 0);
  p.setValue("peptide:max_mass", 50000);
  p.setValue("precursor:mass_tolerance_lower", 20.0);
  p.setValue("precursor:mass_tolerance_upper", 20.0);
  p.setValue("precursor:mass_tolerance_unit", "ppm");
  p.setValue("fragment:mass_tolerance", 20.0);
  p.setValue("fragment:mass_tolerance_unit", "ppm");
  p.setValue("precursor:isotope_error_min", 0);
  p.setValue("precursor:isotope_error_max", 0);
  p.setValue("modifications:variable",
             std::vector<std::string>{"Acetyl (Protein N-term)"});
  p.setValue("modifications:variable_max_per_peptide", 1);
  p.setValue("modifications:fixed", std::vector<std::string>{});
  p.setValue("low_memory", "true");
  p.setValue("fragment:min_matched_ions", 3);
  fi.setParameters(p);
  fi.build(entries);

  // Unmodified target for fragment generation; manually shift precursor by
  // the Acetyl delta, a shift that only the protein N-terminal modification reaches.
  AASequence unmod = AASequence::fromString("ACDEFGHI");
  const double acetyl_delta = 42.010565;

  TheoreticalSpectrumGenerator tsg;
  Param tsg_p = tsg.getParameters();
  tsg_p.setValue("add_metainfo", "true");
  tsg.setParameters(tsg_p);
  PeakSpectrum theo;
  tsg.getSpectrum(theo, unmod, 1, 1);
  theo.sortByPosition();

  MSSpectrum spec;
  for (const auto& peak : theo) spec.push_back(peak);
  Precursor prec;
  prec.setMZ(unmod.getMonoWeight() + acetyl_delta + Constants::PROTON_MASS_U);
  prec.setCharge(1);
  spec.getPrecursors().push_back(prec);
  spec.setMSLevel(2);

  FragmentIndex::SpectrumMatchesTopN sms;
  fi.querySpectrum(spec, entries, sms);

  // The match must come from the anchored protein (idx 0), not the
  // mid-protein one (idx 1). Verify via the mother's protein_idx.
  bool found_anchored = false;
  bool found_mid = false;
  for (const auto& hit : sms.hits_)
  {
    if (hit.subset_bitmask_ == 0) continue;
    if (std::abs(hit.sigma_delta_ - static_cast<float>(acetyl_delta)) > 0.1f) continue;
    const auto& mother = fi.getPeptides()[hit.peptide_idx_];
    if (mother.protein_idx == 0 && mother.sequence_.first == 0) found_anchored = true;
    if (mother.protein_idx == 1 && mother.sequence_.first != 0) found_mid = true;
  }
  TEST_EQUAL(found_anchored, true)
  TEST_EQUAL(found_mid, false)
}
END_SECTION

START_SECTION((peptide-mass query admits PROTEIN_C_TERM variable mod only for anchor-end mothers))
{
  // Symmetric to the N-term test: Amidated (Protein C-term) variable mod.
  // Sub-peptides that end the protein admit; mid-protein sub-peptides
  // with the same residues do not.
  //
  // The query spectrum is generated from the UNMODIFIED peptide (b-ions
  // are unmodified), but the precursor m/z is shifted by the Amidated
  // delta (-0.984016 Da). Only a prefix that ends the protein has the
  // protein C-terminal modification site.
  const std::vector<FASTAFile::FASTAEntry> entries{
      {"anchored", "anchored", "ACDEFGHIJKLMNPQR"},      // R at protein pos 15 (end)
      {"mid", "mid", "ACDEFGHIJKLMNPQRXXX"}               // R is mid-protein (pos 15 of 19)
  };

  FragmentIndex_test fi;
  auto p = fi.getParameters();
  p.setValue("precursor:min_charge", 1); // a recorded charge outside of the range is not searched
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 8);
  p.setValue("peptide:max_size", 12);
  p.setValue("peptide:min_mass", 0);
  p.setValue("peptide:max_mass", 50000);
  p.setValue("precursor:mass_tolerance_lower", 20.0);
  p.setValue("precursor:mass_tolerance_upper", 20.0);
  p.setValue("precursor:mass_tolerance_unit", "ppm");
  p.setValue("fragment:mass_tolerance", 20.0);
  p.setValue("fragment:mass_tolerance_unit", "ppm");
  p.setValue("precursor:isotope_error_min", 0);
  p.setValue("precursor:isotope_error_max", 0);
  p.setValue("modifications:variable",
             std::vector<std::string>{"Amidated (Protein C-term)"});
  p.setValue("modifications:variable_max_per_peptide", 1);
  p.setValue("modifications:fixed", std::vector<std::string>{});
  p.setValue("low_memory", "true");
  p.setValue("fragment:min_matched_ions", 3);
  fi.setParameters(p);
  fi.build(entries);

  // Unmodified target; precursor m/z shifted by Amidated delta.
  AASequence unmod = AASequence::fromString("GHIJKLMNPQR");
  const double amidated_delta = -0.984016;

  TheoreticalSpectrumGenerator tsg;
  Param tsg_p = tsg.getParameters();
  tsg_p.setValue("add_metainfo", "true");
  tsg.setParameters(tsg_p);
  PeakSpectrum theo;
  tsg.getSpectrum(theo, unmod, 1, 1);
  theo.sortByPosition();

  MSSpectrum spec;
  for (const auto& peak : theo) spec.push_back(peak);
  Precursor prec;
  prec.setMZ(unmod.getMonoWeight() + amidated_delta + Constants::PROTON_MASS_U);
  prec.setCharge(1);
  spec.getPrecursors().push_back(prec);
  spec.setMSLevel(2);

  FragmentIndex::SpectrumMatchesTopN sms;
  fi.querySpectrum(spec, entries, sms);

  // Amidated delta ≈ -0.984016. sigma_delta_ stores the raw Σ, which is
  // negative for mass-loss mods; the tolerance check handles this correctly.
  bool found_anchored = false;
  bool found_mid = false;
  const float amidated_delta_f = static_cast<float>(amidated_delta);
  for (const auto& hit : sms.hits_)
  {
    if (hit.subset_bitmask_ == 0) continue;
    if (std::abs(hit.sigma_delta_ - amidated_delta_f) > 0.1f) continue;
    const auto& mother = fi.getPeptides()[hit.peptide_idx_];
    const size_t prot_len = entries[mother.protein_idx].sequence.size();
    if (mother.protein_idx == 0 && mother.sequence_.first + mother.sequence_.second == prot_len) found_anchored = true;
    if (mother.protein_idx == 1 && mother.sequence_.first + mother.sequence_.second != prot_len) found_mid = true;
  }
  TEST_EQUAL(found_anchored, true)
  TEST_EQUAL(found_mid, false)
}
END_SECTION

START_SECTION((peptide-mass query-path rejects position-conflicting subsets))
{
  // Two N-term variable mods (Acetyl + Carbamyl, both N_TERM ANYWHERE) claim
  // the peptide N-terminus. A subset that activates both has Σ=85.017 Da but
  // is rejected at subset-enumeration due to position conflict. Synthesize a
  // spectrum with (M+H)+ shifted by +85.017 and verify zero modified hits at
  // that Σ (the only non-conflict way to reach Σ=85.017 is an invalid two-
  // mod subset at position 0).
  const std::vector<FASTAFile::FASTAEntry> entries{{"p", "p", "ACDEFGHIJKLMNPQR"}};

  FragmentIndex_test fi;
  auto p = fi.getParameters();
  p.setValue("precursor:min_charge", 1); // a recorded charge outside of the range is not searched
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 8);
  p.setValue("peptide:max_size", 12);
  p.setValue("peptide:min_mass", 0);
  p.setValue("peptide:max_mass", 50000);
  p.setValue("precursor:mass_tolerance_lower", 20.0);
  p.setValue("precursor:mass_tolerance_upper", 20.0);
  p.setValue("precursor:mass_tolerance_unit", "ppm");
  p.setValue("fragment:mass_tolerance", 20.0);
  p.setValue("fragment:mass_tolerance_unit", "ppm");
  p.setValue("precursor:isotope_error_min", 0);
  p.setValue("precursor:isotope_error_max", 0);
  p.setValue("modifications:variable",
             std::vector<std::string>{"Acetyl (N-term)", "Carbamyl (N-term)"});
  p.setValue("modifications:variable_max_per_peptide", 2);
  p.setValue("modifications:fixed", std::vector<std::string>{});
  p.setValue("low_memory", "true");
  p.setValue("fragment:min_matched_ions", 3);
  fi.setParameters(p);
  fi.build(entries);

  // Synthesize an unmodified-fragment spectrum for "ACDEFGHI" with precursor
  // shifted by +85.017 (Σ_acetyl + Σ_carbamyl).
  AASequence target = AASequence::fromString("ACDEFGHI");

  TheoreticalSpectrumGenerator tsg;
  Param tsg_p = tsg.getParameters();
  tsg_p.setValue("add_metainfo", "true");
  tsg.setParameters(tsg_p);
  PeakSpectrum theo;
  tsg.getSpectrum(theo, target, 1, 1);
  theo.sortByPosition();

  MSSpectrum spec;
  for (const auto& peak : theo) spec.push_back(peak);
  Precursor prec;
  // (M+H)+ shifted by conflict-sum Σ (42.010565 + 43.005814 = 85.016379).
  prec.setMZ(target.getMonoWeight() + Constants::PROTON_MASS_U + 85.016379);
  prec.setCharge(1);
  spec.getPrecursors().push_back(prec);
  spec.setMSLevel(2);

  FragmentIndex::SpectrumMatchesTopN sms;
  fi.querySpectrum(spec, entries, sms);

  // No hit should have sigma_delta_ ≈ 85.017 with subset_bitmask_ != 0,
  // because the only subset summing to that Σ requires two N-term mods
  // at the same position — rejected.
  bool found_conflict_subset = false;
  for (const auto& hit : sms.hits_)
  {
    if (hit.subset_bitmask_ != 0
        && std::abs(hit.sigma_delta_ - 85.016379f) < 0.1f)
    {
      found_conflict_subset = true;
      break;
    }
  }
  TEST_EQUAL(found_conflict_subset, false)
}
END_SECTION

START_SECTION((mother generation rejects ambiguous residue spans (X/B/Z)))
{
  // Protein contains an X in the middle. Mothers whose span covers the X must
  // be skipped (AASequence::fromString would fail at realization). Mothers in
  // the unambiguous prefix (before X) or suffix (after X) must still be kept.
  const std::vector<FASTAFile::FASTAEntry> entries{
      {"p", "p", "ACDEFGHIXKLMNPQSTVWY"}}; // X at 0-based position 8

  FragmentIndex_test fi;
  auto p = fi.getParameters();
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 8);
  p.setValue("peptide:max_size", 8);
  p.setValue("peptide:min_mass", 0);
  p.setValue("peptide:max_mass", 50000);
  p.setValue("modifications:variable", std::vector<std::string>{});
  p.setValue("modifications:fixed", std::vector<std::string>{});
  p.setValue("low_memory", "true");
  fi.setParameters(p);
  fi.build(entries);

  // No mother's span [start, start+8) may include the X at position 8:
  // valid start positions are 0 (span [0,8) — just before X) and 9..12
  // (spans in the post-X region). Starts 1..8 would span the X.
  for (const auto& mother : fi.getPeptides())
  {
    const size_t start = mother.sequence_.first;
    const size_t end = start + mother.sequence_.second;
    // None of the kept mothers can span the X at position 8.
    TEST_EQUAL(start > 8u || end <= 8u, true)
  }

  // Positive-existence assertion: at least one mother from the unambiguous
  // prefix (start == 0, length 8) must have been kept.
  bool found_prefix = false;
  for (const auto& mother : fi.getPeptides())
  {
    if (mother.sequence_.first == 0 && mother.sequence_.second == 8) { found_prefix = true; break; }
  }
  TEST_EQUAL(found_prefix, true)
}
END_SECTION

START_SECTION((mother generation rejects spans with a stop codon))
{
  // As above, with a stop codon ('*') instead of the X: it has no residue mass either.
  const std::vector<FASTAFile::FASTAEntry> entries{
      {"p", "p", "ACDEFGHI*KLMNPQSTVWY"}}; // '*' at 0-based position 8

  FragmentIndex_test fi;
  auto p = fi.getParameters();
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 8);
  p.setValue("peptide:max_size", 8);
  p.setValue("peptide:min_mass", 0);
  p.setValue("peptide:max_mass", 50000);
  p.setValue("modifications:variable", std::vector<std::string>{});
  p.setValue("modifications:fixed", std::vector<std::string>{});
  p.setValue("low_memory", "true");
  fi.setParameters(p);
  fi.build(entries);

  bool found_prefix = false;
  for (const auto& mother : fi.getPeptides())
  {
    const size_t start = mother.sequence_.first;
    const size_t end = start + mother.sequence_.second;
    TEST_EQUAL(start > 8u || end <= 8u, true)
    if (start == 0 && mother.sequence_.second == 8) { found_prefix = true; }
  }
  TEST_EQUAL(found_prefix, true)
}
END_SECTION

START_SECTION((mother generation truncates Single-N mother to unambiguous prefix on X/B/Z))
{
  // Issue #9192 item 2: a mother at position 0 with proposed length 12 spans the
  // X at position 8. The whole mother used to be dropped; now the unambiguous
  // prefix [0, 8) length 8 must still be emitted.
  const std::vector<FASTAFile::FASTAEntry> entries{
      {"p", "p", "ACDEFGHIXKLMNPQSTVWY"}}; // X at 0-based position 8

  FragmentIndex_test fi;
  auto p = fi.getParameters();
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 8);
  p.setValue("peptide:max_size", 12);
  p.setValue("peptide:min_mass", 0);
  p.setValue("peptide:max_mass", 50000);
  p.setValue("modifications:variable", std::vector<std::string>{});
  p.setValue("modifications:fixed", std::vector<std::string>{});
  p.setValue("low_memory", "true");
  fi.setParameters(p);
  fi.build(entries);

  // Truncated mother [0, 8) of length 8 must exist.
  bool found_truncated_prefix = false;
  for (const auto& mother : fi.getPeptides())
  {
    if (mother.sequence_.first == 0
        && mother.sequence_.second == 8)
    {
      found_truncated_prefix = true;
      break;
    }
  }
  TEST_EQUAL(found_truncated_prefix, true)

  // Invariant: no kept mother spans the X at position 8.
  for (const auto& mother : fi.getPeptides())
  {
    const size_t start = mother.sequence_.first;
    const size_t end = start + mother.sequence_.second;
    TEST_EQUAL(start > 8u || end <= 8u, true)
  }
}
END_SECTION

START_SECTION((mother generation starts the mothers after an X/B/Z at the following position))
{
  // Issue #9192 item 2: the sub-peptides after the X at position 8 are the prefixes of the mothers
  // at positions 9..12; the one at 9 spans the unambiguous suffix [9, 20) of length 11 (length capped
  // at the span end).
  const std::vector<FASTAFile::FASTAEntry> entries{
      {"p", "p", "ACDEFGHIXKLMNPQSTVWY"}}; // X at 0-based position 8

  FragmentIndex_test fi;
  auto p = fi.getParameters();
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 8);
  p.setValue("peptide:max_size", 12);
  p.setValue("peptide:min_mass", 0);
  p.setValue("peptide:max_mass", 50000);
  p.setValue("modifications:variable", std::vector<std::string>{});
  p.setValue("modifications:fixed", std::vector<std::string>{});
  p.setValue("low_memory", "true");
  fi.setParameters(p);
  fi.build(entries);

  // Mother [9, 20) of length 11 must exist.
  bool found_truncated_suffix = false;
  for (const auto& mother : fi.getPeptides())
  {
    if (mother.sequence_.first == 9
        && mother.sequence_.second == 11)
    {
      found_truncated_suffix = true;
      break;
    }
  }
  TEST_EQUAL(found_truncated_suffix, true)

  // Invariant: no kept mother spans the X at position 8.
  for (const auto& mother : fi.getPeptides())
  {
    const size_t start = mother.sequence_.first;
    const size_t end = start + mother.sequence_.second;
    TEST_EQUAL(start > 8u || end <= 8u, true)
  }
}
END_SECTION

START_SECTION((Peptide-mass mode: realizes a whole mother))
{
  // When the observed precursor equals the full mother mass, the realized
  // length == mother length. Construct a protein of length equal to min=max,
  // so every mother is also the full peptide, then query with the peptide's (M+H)+.
  const std::vector<FASTAFile::FASTAEntry> entries{{"p", "p", "ACDEFGHIK"}}; // 9 AA

  FragmentIndex_test fi;
  auto p = fi.getParameters();
  p.setValue("precursor:min_charge", 1); // a recorded charge outside of the range is not searched
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 9);
  p.setValue("peptide:max_size", 9);
  p.setValue("peptide:min_mass", 0);
  p.setValue("peptide:max_mass", 50000);
  p.setValue("precursor:mass_tolerance_lower", 20.0);
  p.setValue("precursor:mass_tolerance_upper", 20.0);
  p.setValue("precursor:mass_tolerance_unit", "ppm");
  p.setValue("fragment:mass_tolerance", 20.0);
  p.setValue("fragment:mass_tolerance_unit", "ppm");
  p.setValue("precursor:isotope_error_min", 0);
  p.setValue("precursor:isotope_error_max", 0);
  p.setValue("modifications:variable", std::vector<std::string>{});
  p.setValue("modifications:fixed", std::vector<std::string>{});
  p.setValue("low_memory", "true");
  p.setValue("fragment:min_matched_ions", 1);
  fi.setParameters(p);
  fi.build(entries);

  AASequence target = AASequence::fromString("ACDEFGHIK");
  TheoreticalSpectrumGenerator tsg;
  Param tsg_p = tsg.getParameters();
  tsg_p.setValue("add_metainfo", "true");
  tsg.setParameters(tsg_p);
  PeakSpectrum theo;
  tsg.getSpectrum(theo, target, 1, 1);
  theo.sortByPosition();

  MSSpectrum spec;
  for (const auto& peak : theo) spec.push_back(peak);
  Precursor prec;
  prec.setMZ(target.getMonoWeight() + Constants::PROTON_MASS_U);
  prec.setCharge(1);
  spec.getPrecursors().push_back(prec);
  spec.setMSLevel(2);

  FragmentIndex::SpectrumMatchesTopN sms;
  fi.querySpectrum(spec, entries, sms);

  TEST_EQUAL(sms.hits_.size(), 1u)
  TEST_EQUAL(sms.hits_[0].realized_length_, 9u)

  // The peptide-mass query reads the residues of the mothers: without the FASTA entries of build() it returns nothing
  // (instead of reading out of bounds)
  FragmentIndex::SpectrumMatchesTopN without_fasta;
  fi.querySpectrum(spec, without_fasta);
  TEST_EQUAL(without_fasta.hits_.empty(), true)
  const std::vector<FASTAFile::FASTAEntry> other_entries{{"p", "p", "ACDEFGHIK"}, {"q", "q", "ACDEFGHIK"}};
  FragmentIndex::SpectrumMatchesTopN with_other_fasta;
  fi.querySpectrum(spec, other_entries, with_other_fasta);
  TEST_EQUAL(with_other_fasta.hits_.empty(), true)
}
END_SECTION

START_SECTION(([EXTRA] Peptide-mass mode: finds the candidates of the fragment index, with the same numbers of matched fragments))
{
  // The peptide-mass index holds the masses of the prefixes of its mothers and generates the fragments of the
  // peptidoforms in the precursor window at query time; the candidates (peptidoform, charge, isotope error) and
  // their numbers of matched fragments must be those of the fragment index. This covers what the former SNES query
  // missed: modified peptidoforms (their shifted fragments), short peptides with few ions of each series, and
  // peptides heavier than fragment:max_mz. The open search (a precursor window of -100/+500 Da) has to give the same
  // candidates too.
  const std::vector<FASTAFile::FASTAEntry> db{
    {"P1", "", "MKACDEFMGNRHILNPQSTVWYAKMLDENQRT"},
    {"P2", "", "GSAMTNPEDLRKVEACDEFMGNRHYSQLKDWM"},
    {"P3", "", "MSTTQNDLKEEAMRLAGVHCDFNPRSTWYQME"}};
  std::vector<std::pair<AASequence, int>> targets; // peptidoform, precursor charge (0: unknown)
  targets.emplace_back(AASequence::fromString("AC(Carbamidomethyl)DEFMGNRH"), 2);           // in P1 and P2
  targets.emplace_back(AASequence::fromString("AC(Carbamidomethyl)DEFM(Oxidation)GNRH"), 2);
  targets.emplace_back(AASequence::fromString("HILN(Deamidated)PQSTV"), 0);
  targets.emplace_back(AASequence::fromString(".(Acetyl)STTQNDLKEE"), 2);            // mature protein N-term of P3
  targets.emplace_back(AASequence::fromString("HYSQLKDWM.(Amidated)"), 2);           // protein C-term of P2
  targets.emplace_back(AASequence::fromString("GSAMTNPEDLRKVEAC(Carbamidomethyl)DEFM(Oxidation)"), 3); // M+H above fragment:max_mz
  targets.emplace_back(AASequence::fromString("NPQSTVWY"), 1);                       // 8-mer, 5 ions per series

  auto make_index = [&db](FragmentIndex& fi, bool low_memory, bool deduplicate, bool open)
  {
    Param p = fi.getParameters();
    p.setValue("precursor:min_charge", 1); // a recorded charge outside of the range is not searched
    p.setValue("peptide:enzyme_specificity", "none");
    p.setValue("peptide:min_size", 8);
    p.setValue("peptide:max_size", 30);
    p.setValue("peptide:min_mass", 500);
    p.setValue("peptide:max_mass", 5000);
    p.setValue("peptide:clip_nterm_methionine", "true");
    p.setValue("peptide:deduplicate", deduplicate ? "true" : "false");
    p.setValue("precursor:mass_tolerance_lower", open ? 100.0 : 20.0);
    p.setValue("precursor:mass_tolerance_upper", open ? 500.0 : 20.0);
    p.setValue("precursor:mass_tolerance_unit", open ? "Da" : "ppm");
    p.setValue("precursor:isotope_error_min", -1);
    p.setValue("precursor:isotope_error_max", 1);
    p.setValue("precursor:min_charge", 1);
    p.setValue("precursor:max_charge", 4);
    p.setValue("fragment:mass_tolerance", 20.0);
    p.setValue("fragment:max_mz", 1500);
    p.setValue("fragment:min_matched_ions", 2);
    p.setValue("scoring:max_candidates_per_spectrum", 100000);
    p.setValue("modifications:fixed", std::vector<std::string>{"Carbamidomethyl (C)"});
    p.setValue("modifications:variable", std::vector<std::string>{"Oxidation (M)", "Deamidated (N)", "Acetyl (Protein N-term)",
                                                                  "Amidated (Protein C-term)"});
    p.setValue("modifications:variable_max_per_peptide", 2);
    p.setValue("low_memory", low_memory ? "true" : "false");
    fi.setParameters(p);
    fi.build(db);
  };

  std::vector<size_t> num_closed_candidates(targets.size());
  for (const bool open : {false, true})
  for (const bool deduplicate : {false, true})
  {
    FragmentIndex conventional, masses;
    make_index(conventional, false, deduplicate, open);
    make_index(masses, true, deduplicate, open);
    TEST_EQUAL(conventional.isPeptideMassMode(), false)
    TEST_EQUAL(masses.isPeptideMassMode(), true)
    TEST_EQUAL(masses.getNumFragments() < conventional.getNumFragments(), true)

    for (size_t t = 0; t < targets.size(); ++t)
    {
      const auto& [target, charge] = targets[t];
      TheoreticalSpectrumGenerator tsg;
      PeakSpectrum theo;
      tsg.getSpectrum(theo, target, 1, 2);
      MSSpectrum spectrum;
      for (const auto& peak : theo) spectrum.push_back(peak);
      Precursor precursor;
      precursor.setMZ(target.getMZ(charge == 0 ? 2 : charge));
      precursor.setCharge(charge);
      spectrum.setPrecursors({precursor});
      spectrum.setMSLevel(2);

      // (peptidoform, charge, isotope error, matched fragments) of every candidate
      using Candidate = std::tuple<std::string, uint16_t, int16_t, uint32_t>;
      std::multiset<Candidate> from_conventional, from_masses;
      FragmentIndex::SpectrumMatchesTopN sms;
      conventional.querySpectrum(spectrum, db, sms);
      for (const auto& hit : sms.hits_)
      {
        const AASequence seq = conventional.reconstructModifiedSequence(conventional.getPeptides()[hit.peptide_idx_], db);
        from_conventional.emplace(seq.toString(), hit.precursor_charge_, hit.isotope_error_, hit.num_matched_);
      }
      sms.clear();
      masses.querySpectrum(spectrum, db, sms);
      for (const auto& hit : sms.hits_)
      {
        const AASequence seq = masses.reconstructRealizedSubSequence(masses.getPeptides()[hit.peptide_idx_], db,
                                                                   hit.realized_length_, hit.subset_bitmask_);
        from_masses.emplace(seq.toString(), hit.precursor_charge_, hit.isotope_error_, hit.num_matched_);
      }
      TEST_EQUAL(from_conventional.empty(), false)
      TEST_EQUAL(from_masses.size(), from_conventional.size())
      TEST_EQUAL(from_masses == from_conventional, true)
      // the target itself is a candidate
      bool found = false;
      for (const auto& candidate : from_masses) found |= (std::get<0>(candidate) == target.toString() && std::get<2>(candidate) == 0);
      TEST_EQUAL(found, true)
      // the open window reaches candidates outside the closed one
      if (!deduplicate && !open) num_closed_candidates[t] = from_masses.size();
      if (!deduplicate && open) TEST_EQUAL(from_masses.size() > num_closed_candidates[t], true)
    }
  }
}
END_SECTION

START_SECTION(([EXTRA] Peptide-mass mode: keeps the candidates of the fragment index at the scoring:max_candidates_per_spectrum cut))
{
  // Peptides of one protein with the same precursor m/z (site isomers of a variable modification, windows of equal
  // composition) match the same peaks of a spectrum that holds only the fragments they share. The cut at
  // scoring:max_candidates_per_spectrum goes through such ties by the tie order: the peptide index in the fragment
  // index (trimHits()), (precursor m/z, protein, start, length, modification subset) in the peptide-mass query. Both
  // modes must keep the same candidates, in the same order, at every cut. The groups are tied candidates of PXD019643
  // (class I) that the two modes cut differently before generatePeptides() ordered the peptides of such a tie.
  // With peptide:deduplicate, both modes must also keep the same occurrence of a repeated peptidoform: the one with
  // the smallest (protein, start).
  const std::vector<FASTAFile::FASTAEntry> db{
    {"P1", "", "GWELRQMTMALTDPIAKEMKMKIFKDPLVNENGMSIMVPDGHLLLGRSMEEQLLVDHKSSVAQIKPSSDGWMLILITTFYLVDP"},
    {"P2", "", "WDRLQVEKERLQIHGPWDNHGRLQLEKDRLQFHWP"}};
  // The same with repeats: P1 holds LRQMTMAL and SSVAQIKPSS a second time, and P0 is a copy of P2
  const std::vector<FASTAFile::FASTAEntry> db_repeats{
    {"P0", "", "WDRLQVEKERLQIHGPWDNHGRLQLEKDRLQFHWP"},
    {"P1", "", "GWELRQMTMALTDPIAKEMKMKIFKDPLVNENGMSIMVPDGHLLLGRSMEEQLLVDHKSSVAQIKPSSDGWMLILITTFYLVDPGWELRQMTMALTDPKSSVAQIKPSSD"},
    {"P2", "", "WDRLQVEKERLQIHGPWDNHGRLQLEKDRLQFHWP"}};
  const std::vector<std::vector<std::string>> groups{
    {"LRQM(Oxidation)TMAL", "LRQMTM(Oxidation)AL"}, // site isomers
    {"AKEM(Oxidation)KMKIF", "AKEMKM(Oxidation)KIF"},
    {"VNENGM(Oxidation)SIMV", "VNENGMSIM(Oxidation)V"},
    {"LLLGRSM(Oxidation)EEQ", "LLGRSM(Oxidation)EEQL", "LGRSM(Oxidation)EEQLL"}, // windows of equal composition
    {"SSVAQIKP", "SVAQIKPS", "VAQIKPSS"},
    {"LILITTFY", "ILITTFYL"},
    {"LQVEKERLQ", "LQLEKDRLQ"}}; // of equal formula (V + E = L + D), far apart

  auto make_index = [](FragmentIndex& fi, const std::vector<FASTAFile::FASTAEntry>& database, bool low_memory,
                       size_t max_candidates, bool deduplicate)
  {
    Param p = fi.getParameters();
    p.setValue("peptide:enzyme_specificity", "none");
    p.setValue("peptide:min_size", 8);
    p.setValue("peptide:max_size", 12);
    p.setValue("peptide:min_mass", 500);
    p.setValue("peptide:max_mass", 5000);
    p.setValue("precursor:mass_tolerance_lower", 10.0);
    p.setValue("precursor:mass_tolerance_upper", 10.0);
    p.setValue("precursor:mass_tolerance_unit", "ppm");
    p.setValue("precursor:isotope_error_min", 0);
    p.setValue("precursor:isotope_error_max", 0);
    p.setValue("precursor:min_charge", 2);
    p.setValue("precursor:max_charge", 3);
    p.setValue("fragment:mass_tolerance", 20.0);
    p.setValue("fragment:max_charge", 1); // no peak matches as a doubly charged fragment of another peptidoform
    p.setValue("fragment:min_matched_ions", 3);
    p.setValue("scoring:max_candidates_per_spectrum", static_cast<int>(max_candidates));
    p.setValue("modifications:fixed", std::vector<std::string>{});
    p.setValue("modifications:variable", std::vector<std::string>{"Oxidation (M)"});
    p.setValue("modifications:variable_max_per_peptide", 1);
    p.setValue("peptide:deduplicate", deduplicate ? "true" : "false");
    p.setValue("low_memory", low_memory ? "true" : "false");
    fi.setParameters(p);
    fi.build(database);
  };
  // (protein, start, length, peptidoform, charge, isotope error, matched fragments) of every candidate, in rank order
  using Candidate = std::tuple<UInt32, uint16_t, uint16_t, std::string, uint16_t, int16_t, uint32_t>;
  auto candidates = [](FragmentIndex& fi, const std::vector<FASTAFile::FASTAEntry>& database,
                       const MSSpectrum& spectrum)
  {
    FragmentIndex::SpectrumMatchesTopN sms;
    fi.querySpectrum(spectrum, database, sms);
    std::vector<Candidate> result;
    for (const auto& hit : sms.hits_)
    {
      const FragmentIndex::Peptide& peptide = fi.getPeptides()[hit.peptide_idx_];
      const bool masses = fi.isPeptideMassMode();
      const uint16_t length = masses ? hit.realized_length_ : peptide.sequence_.second;
      const AASequence seq = masses ? fi.reconstructRealizedSubSequence(peptide, database, hit.realized_length_, hit.subset_bitmask_)
                                    : fi.reconstructModifiedSequence(peptide, database);
      result.emplace_back(peptide.protein_idx, peptide.sequence_.first, length, seq.toString(), hit.precursor_charge_,
                          hit.isotope_error_, hit.num_matched_);
    }
    return result;
  };

  FragmentIndex conventional;
  make_index(conventional, db, false, 100000, false);
  // The peptides of one protein with equal precursor m/z are ordered by start, length and modification subset
  const std::vector<FragmentIndex::Peptide>& peptides = conventional.getPeptides();
  size_t ties = 0, misordered = 0;
  for (size_t i = 1; i < peptides.size(); ++i)
  {
    const FragmentIndex::Peptide& a = peptides[i - 1];
    const FragmentIndex::Peptide& b = peptides[i];
    if (a.precursor_mz_ != b.precursor_mz_ || a.protein_idx != b.protein_idx) continue;
    ++ties;
    misordered += !(std::tie(a.sequence_.first, a.sequence_.second, a.mod_bitmask_) < std::tie(b.sequence_.first, b.sequence_.second, b.mod_bitmask_));
  }
  TEST_EQUAL(ties > 0, true)
  TEST_EQUAL(misordered, 0)

  // One spectrum per group: the singly charged b and y ions of all of its peptidoforms, so that each of them matches
  // all of its fragments in the index (the same number: they have the same length)
  std::vector<MSSpectrum> spectra;
  for (const std::vector<std::string>& group : groups)
  {
    // the peptidoforms of the group are one tie of the fragment index: one protein, one precursor m/z
    std::set<std::pair<UInt32, float>> keys;
    std::vector<size_t> members;
    for (size_t i = 0; i < peptides.size(); ++i)
    {
      const std::string seq = conventional.reconstructModifiedSequence(peptides[i], db).toString();
      if (std::find(group.begin(), group.end(), seq) == group.end()) continue;
      members.push_back(i);
      keys.emplace(peptides[i].protein_idx, peptides[i].precursor_mz_);
    }
    TEST_EQUAL(members.size(), group.size())
    TEST_EQUAL(keys.size(), 1)

    TheoreticalSpectrumGenerator tsg;
    std::map<long long, double> peaks; // m/z in 1e-4 -> m/z
    for (const std::string& member : group)
    {
      PeakSpectrum theo;
      tsg.getSpectrum(theo, AASequence::fromString(member), 1, 1);
      for (const auto& peak : theo) peaks.emplace(std::llround(peak.getMZ() * 1e4), peak.getMZ());
    }
    MSSpectrum spectrum;
    for (const auto& [key, mz] : peaks) spectrum.push_back(Peak1D(mz, 100.0f));
    Precursor precursor;
    precursor.setMZ(AASequence::fromString(group.front()).getMZ(2));
    precursor.setCharge(2);
    spectrum.setPrecursors({precursor});
    spectrum.setMSLevel(2);
    spectrum.sortByPosition();
    spectra.push_back(spectrum);
  }

  // Every group ties at some cut: two of its peptidoforms next to each other in the ranking, with the same keys of trimHits()
  for (size_t g = 0; g < groups.size(); ++g)
  {
    const std::vector<Candidate> all = candidates(conventional, db, spectra[g]);
    const auto in_group = [&](const Candidate& c) { return std::find(groups[g].begin(), groups[g].end(), std::get<3>(c)) != groups[g].end(); };
    bool tied_cut = false;
    for (size_t k = 1; k < all.size(); ++k)
    {
      tied_cut |= in_group(all[k - 1]) && in_group(all[k]) && std::get<4>(all[k - 1]) == std::get<4>(all[k])
                  && std::get<5>(all[k - 1]) == std::get<5>(all[k]) && std::get<6>(all[k - 1]) == std::get<6>(all[k]);
    }
    TEST_EQUAL(tied_cut, true)
  }

  for (const auto& [database, deduplicate] :
       {std::pair{&db, false}, std::pair{&db, true}, std::pair{&db_repeats, false}, std::pair{&db_repeats, true}})
  {
    FragmentIndex uncut;
    make_index(uncut, *database, false, 100000, deduplicate);
    if (deduplicate)
    {
      // The fragment index holds every peptidoform once, at its occurrence with the smallest (protein, start)
      FragmentIndex all_occurrences;
      make_index(all_occurrences, *database, false, 100000, false);
      std::map<std::string, std::pair<UInt32, uint16_t>> first_occurrence; // peptidoform -> smallest (protein, start)
      for (const FragmentIndex::Peptide& peptide : all_occurrences.getPeptides())
      {
        const std::pair<UInt32, uint16_t> occurrence{peptide.protein_idx, peptide.sequence_.first};
        const std::string peptidoform = all_occurrences.reconstructModifiedSequence(peptide, *database).toString();
        const auto it = first_occurrence.emplace(peptidoform, occurrence).first;
        it->second = std::min(it->second, occurrence);
      }
      size_t not_first = 0;
      for (const FragmentIndex::Peptide& peptide : uncut.getPeptides())
      {
        const std::pair<UInt32, uint16_t> occurrence{peptide.protein_idx, peptide.sequence_.first};
        const std::string peptidoform = uncut.reconstructModifiedSequence(peptide, *database).toString();
        not_first += first_occurrence.at(peptidoform) != occurrence;
      }
      TEST_EQUAL(uncut.getPeptides().size(), first_occurrence.size())
      TEST_EQUAL(not_first, 0)
    }

    // At every cut up to the longest uncut list, both modes keep the same candidates (the same occurrences) in the
    // same order
    size_t max_candidates = 0;
    for (const MSSpectrum& spectrum : spectra)
    {
      max_candidates = std::max(max_candidates, candidates(uncut, *database, spectrum).size());
    }
    for (size_t cap = 1; cap <= max_candidates; ++cap)
    {
      FragmentIndex cut_conventional, cut_masses;
      make_index(cut_conventional, *database, false, cap, deduplicate);
      make_index(cut_masses, *database, true, cap, deduplicate);
      TEST_EQUAL(cut_masses.isPeptideMassMode(), true)
      for (const MSSpectrum& spectrum : spectra)
      {
        const std::vector<Candidate> from_conventional = candidates(cut_conventional, *database, spectrum);
        const std::vector<Candidate> from_masses = candidates(cut_masses, *database, spectrum);
        TEST_EQUAL(from_conventional.empty(), false)
        TEST_EQUAL(from_masses.size(), from_conventional.size())
        TEST_EQUAL(from_masses == from_conventional, true)
      }
    }
  }
}
END_SECTION

START_SECTION(([EXTRA] Peptide-mass mode: grouping the hits count by count up to the cut keeps the candidates of grouping them all))
{
  // The peptide-mass query groups the occurrences of a peptidoform count by count (matched fragments), from the
  // highest, until the groups fill the cut. Isobaric peptides with different and with equal numbers of matches, most
  // of them in several proteins, at a protein terminus and inside of a protein (where the slot of the oxidation has
  // another number, as the protein N-terminus has a slot of its own): at every cut the candidates must be the first of
  // the uncut query, which groups all hits, and those of the fragment index.
  const std::vector<std::pair<std::string, size_t>> peptides{ // peptide, occurrences
    {"AMDEFGHIKL", 9}, {"AMDEFGHILK", 1}, {"MADEFGHIKL", 3}, {"MADEFGHILK", 2},
    {"AMDEFHGIKL", 4}, {"AMDFEGHIKL", 1}, {"AMEDFGHIKL", 2}, {"MAEDFGHILK", 5}};
  std::vector<FASTAFile::FASTAEntry> db;
  for (size_t round = 0; round < 9; ++round)
  {
    for (const auto& [peptide, occurrences] : peptides)
    {
      if (round >= occurrences) continue;
      db.push_back({"P" + std::to_string(db.size()), "", round % 2 == 0 ? peptide : "GGGG" + peptide + "GGGG"});
    }
  }
  std::vector<MSSpectrum> spectra;
  for (const std::string best : {"AMDEFGHIKL", "AM(Oxidation)DEFGHIKL"})
  {
    PeakSpectrum theo;
    TheoreticalSpectrumGenerator().getSpectrum(theo, AASequence::fromString(best), 1, 1);
    MSSpectrum spectrum;
    for (const auto& peak : theo) spectrum.push_back(Peak1D(peak.getMZ(), 100.0f));
    Precursor precursor;
    precursor.setMZ(AASequence::fromString(best).getMZ(2));
    precursor.setCharge(2);
    spectrum.setPrecursors({precursor});
    spectrum.setMSLevel(2);
    spectrum.sortByPosition();
    spectra.push_back(spectrum);
  }
  // (protein, start, peptidoform, matched fragments, subset, charge, isotope error) of every candidate, in rank order
  using Candidate = std::tuple<UInt32, uint16_t, std::string, uint32_t, uint32_t, uint16_t, int16_t>;
  const auto candidates = [&db](bool low_memory, size_t cap, const MSSpectrum& spectrum)
  {
    FragmentIndex fi;
    Param p = fi.getParameters();
    p.setValue("peptide:enzyme_specificity", "none");
    p.setValue("peptide:min_size", 10);
    p.setValue("peptide:max_size", 10);
    p.setValue("peptide:min_mass", 500);
    p.setValue("peptide:max_mass", 5000);
    p.setValue("precursor:isotope_error_min", 0);
    p.setValue("precursor:isotope_error_max", 0);
    p.setValue("precursor:min_charge", 2);
    p.setValue("precursor:max_charge", 3);
    p.setValue("fragment:max_charge", 1);
    p.setValue("fragment:min_matched_ions", 1);
    p.setValue("scoring:max_candidates_per_spectrum", static_cast<int>(cap));
    p.setValue("modifications:fixed", std::vector<std::string>{});
    p.setValue("modifications:variable", std::vector<std::string>{"Oxidation (M)", "Acetyl (Protein N-term)"});
    p.setValue("peptide:deduplicate", "true");
    p.setValue("low_memory", low_memory ? "true" : "false");
    fi.setParameters(p);
    fi.build(db);
    FragmentIndex::SpectrumMatchesTopN sms;
    fi.querySpectrum(spectrum, db, sms);
    std::vector<Candidate> result;
    for (const auto& hit : sms.hits_)
    {
      const FragmentIndex::Peptide& peptide = fi.getPeptides()[hit.peptide_idx_];
      const AASequence seq = low_memory ? fi.reconstructRealizedSubSequence(peptide, db, hit.realized_length_, hit.subset_bitmask_)
                                        : fi.reconstructModifiedSequence(peptide, db);
      result.emplace_back(peptide.protein_idx, peptide.sequence_.first, seq.toString(), hit.num_matched_,
                          low_memory ? hit.subset_bitmask_ : 0, hit.precursor_charge_, hit.isotope_error_);
    }
    return result;
  };
  for (const MSSpectrum& spectrum : spectra)
  {
    const std::vector<Candidate> uncut = candidates(true, 100000, spectrum);
    TEST_EQUAL(uncut.size(), peptides.size()) // one candidate per peptide
    std::set<uint32_t> counts;
    for (const Candidate& candidate : uncut) counts.insert(std::get<3>(candidate));
    TEST_EQUAL(counts.size() > 2 && counts.size() < uncut.size(), true) // several counts, and ties within a count
    for (size_t cap = 1; cap <= uncut.size() + 1; ++cap)
    {
      const std::vector<Candidate> from_masses = candidates(true, cap, spectrum);
      std::vector<Candidate> from_conventional = candidates(false, cap, spectrum);
      TEST_EQUAL(from_masses.size(), std::min(cap, uncut.size()))
      TEST_EQUAL(from_masses == std::vector<Candidate>(uncut.begin(), uncut.begin() + std::min(cap, uncut.size())), true)
      // the fragment index numbers the modification subsets in its own way: all but the subset
      TEST_EQUAL(from_conventional.size(), from_masses.size())
      for (size_t i = 0; i < std::min(from_conventional.size(), from_masses.size()); ++i)
      {
        std::get<4>(from_conventional[i]) = std::get<4>(from_masses[i]);
      }
      TEST_EQUAL(from_conventional == from_masses, true)
    }
  }
}
END_SECTION

START_SECTION((peptide-mass query honors multi-charge precursor when charge is unset))
{
  // A spectrum whose precursor has charge == 0 should trigger iteration
  // across [min_precursor_charge_, max_precursor_charge_]. Synthesize a
  // 2+ precursor spectrum, clear the stored charge, and assert the
  // candidate is still found via the 2+ arm of the charge loop.
  const std::vector<FASTAFile::FASTAEntry> entries{{"p", "p", "AKACDEFGRHILMNPQSTV"}};

  FragmentIndex_test fi;
  auto p = fi.getParameters();
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 8);
  p.setValue("peptide:max_size", 12);
  p.setValue("peptide:min_mass", 0);
  p.setValue("peptide:max_mass", 50000);
  p.setValue("precursor:mass_tolerance_lower", 20.0);
  p.setValue("precursor:mass_tolerance_upper", 20.0);
  p.setValue("precursor:mass_tolerance_unit", "ppm");
  p.setValue("fragment:mass_tolerance", 20.0);
  p.setValue("fragment:mass_tolerance_unit", "ppm");
  p.setValue("precursor:isotope_error_min", 0);
  p.setValue("precursor:isotope_error_max", 0);
  p.setValue("precursor:min_charge", 2);
  p.setValue("precursor:max_charge", 3);
  p.setValue("modifications:variable", std::vector<std::string>{});
  p.setValue("modifications:fixed", std::vector<std::string>{});
  p.setValue("low_memory", "true");
  p.setValue("fragment:min_matched_ions", 3);
  fi.setParameters(p);
  fi.build(entries);

  // Target = 10-AA sub-peptide at protein positions 2..11.
  AASequence target = AASequence::fromString("ACDEFGRHIL");
  const double target_mh_plus = target.getMonoWeight() + Constants::PROTON_MASS_U;
  const double target_mz_2plus = (target_mh_plus + Constants::PROTON_MASS_U) / 2.0;

  TheoreticalSpectrumGenerator tsg;
  Param tsg_p = tsg.getParameters();
  tsg_p.setValue("add_metainfo", "true");
  tsg.setParameters(tsg_p);
  PeakSpectrum theo;
  tsg.getSpectrum(theo, target, 1, 1);
  theo.sortByPosition();

  MSSpectrum spec;
  for (const auto& peak : theo) spec.push_back(peak);
  Precursor prec;
  prec.setMZ(target_mz_2plus);
  prec.setCharge(0); // unset — exercises the multi-charge iteration path
  spec.getPrecursors().push_back(prec);
  spec.setMSLevel(2);

  FragmentIndex::SpectrumMatchesTopN sms;
  fi.querySpectrum(spec, entries, sms);

  // Expect at least one hit at charge 2 or 3 — the multi-charge query
  // iterates [min_precursor_charge_, max_precursor_charge_] when the
  // spectrum's declared charge is 0. Main invariant: the query does NOT
  // abort on the unset charge.
  bool found_multi_charge = false;
  for (const auto& hit : sms.hits_)
  {
    if (hit.precursor_charge_ == 2u || hit.precursor_charge_ == 3u)
    {
      found_multi_charge = true;
      break;
    }
  }
  TEST_EQUAL(found_multi_charge, true)
}
END_SECTION

START_SECTION(([EXTRA] rebuilding replaces the previous peptide and fragment buffers))
{
  const vector<FASTAFile::FASTAEntry> first = {{"P1", "", "THQPSANLDIK"}};
  const vector<FASTAFile::FASTAEntry> second = {{"P2", "", "VLVLDTDYK"}};
  FragmentIndex fi;
  Param p = fi.getParameters();
  p.setValue("decoys", "false");
  p.setValue("modifications:fixed", vector<string> {});
  p.setValue("modifications:variable", vector<string> {});
  fi.setParameters(p);
  fi.build(first);
  const Size fragments = fi.getNumFragments();
  fi.build(first);
  TEST_EQUAL(fi.getPeptides().size(), 1)
  TEST_EQUAL(fi.getNumFragments(), fragments)
  fi.build(second);
  ABORT_IF(fi.getPeptides().size() != 1)
  TEST_EQUAL(fi.reconstructModifiedSequence(fi.getPeptides()[0], second).toString(), "VLVLDTDYK")
  FragmentIndex fresh;
  fresh.setParameters(p);
  fresh.build(second);
  TEST_EQUAL(fi.getNumFragments(), fresh.getNumFragments())
  TEST_TRUE(fi.isBuild())

  // A failed rebuild must not leave the previous index marked as built.
  const vector<FASTAFile::FASTAEntry> invalid = {{"too_long", "", string(65536, 'A')}};
  TEST_EXCEPTION(Exception::InvalidParameter, fi.build(invalid))
  TEST_FALSE(fi.isBuild())
  TEST_TRUE(fi.getPeptides().empty())
  TEST_EQUAL(fi.getNumFragments(), 0)
}
END_SECTION

START_SECTION(([EXTRA] initial methionine clipping preserves coordinates and digestion limits))
{
  FragmentIndex_test fi;
  auto p = fi.getParameters();
  TEST_FALSE(p.getValue("peptide:clip_nterm_methionine").toBool())
  p.setValue("peptide:clip_nterm_methionine", "true");
  p.setValue("peptide:min_size", 1);
  p.setValue("peptide:max_size", 40);
  p.setValue("peptide:min_mass", 0);
  p.setValue("modifications:fixed", StringList {});
  p.setValue("modifications:variable", StringList {});
  p.setValue("peptide:missed_cleavages", 0);
  const vector<FASTAFile::FASTAEntry> entries {{"target", "", "MPEPTIDER"},      {"DECOY_test", "", "MPEPTIDEK"}, {"non_m", "", "APEPTIDER"},
                                               {"internal_m", "", "KMPEPTIDER"}, {"two_m", "", "MMPEPTIDER"},     {"single_m", "", "M"}};
  auto sequences = [&](UInt32 protein) {
    set<string> result;
    for (const auto& pep : fi.getPeptides())
    {
      if (pep.protein_idx != protein) { continue; }
      const auto sequence = fi.reconstructModifiedSequence(pep, entries);
      result.insert(sequence.toUnmodifiedString());
      TEST_REAL_SIMILAR(pep.precursor_mz_, sequence.getMZ(1))
      if (sequence.toUnmodifiedString() == "PEPTIDER")
      {
        TEST_EQUAL(pep.sequence_.first, 1)
        TEST_EQUAL(pep.sequence_.second, 8)
      }
    }
    return result;
  };
  fi.setParameters(p);
  fi.build(entries);
  TEST_TRUE(sequences(0) == set<string>({"MPEPTIDER", "PEPTIDER"}))
  TEST_TRUE(sequences(1) == set<string>({"MPEPTIDEK", "PEPTIDEK"}))
  TEST_TRUE(sequences(2) == set<string>({"APEPTIDER"}))
  TEST_TRUE(sequences(3) == set<string>({"K", "MPEPTIDER"}))
  TEST_TRUE(sequences(4) == set<string>({"MMPEPTIDER", "MPEPTIDER"}))
  TEST_TRUE(sequences(5) == set<string>({"M"}))

  // The mature peptide qualifies even when the retained-M form is too long.
  p.setValue("peptide:min_size", 8);
  p.setValue("peptide:max_size", 8);
  fi.setParameters(p);
  fi.build(entries);
  TEST_TRUE(sequences(0) == set<string>({"PEPTIDER"}))
  p.setValue("peptide:clip_nterm_methionine", "false");
  fi.setParameters(p);
  fi.build(entries);
  TEST_TRUE(sequences(0).empty())
  p.setValue("peptide:clip_nterm_methionine", "true");
  p.setValue("peptide:min_size", 9);
  p.setValue("peptide:max_size", 9);
  fi.setParameters(p);
  fi.build(entries);
  TEST_TRUE(sequences(0) == set<string>({"MPEPTIDER"}))

  const vector<FASTAFile::FASTAEntry> missed {{"missed", "", "MACDEKAGHILR"}};
  p.setValue("peptide:min_size", 1);
  p.setValue("peptide:max_size", 40);
  for (int mc : {0, 1})
  {
    p.setValue("peptide:missed_cleavages", mc);
    fi.setParameters(p);
    fi.build(missed);
    set<string> mature;
    for (const auto& pep : fi.getPeptides())
    {
      if (pep.sequence_.first == 1) { mature.insert(fi.reconstructModifiedSequence(pep, missed).toUnmodifiedString()); }
    }
    TEST_EQUAL(mature.count("ACDEK"), 1)
    TEST_EQUAL(mature.count("ACDEKAGHILR"), mc)
  }

  // No-cleavage still includes both complete proteoforms. Semi/non-specific
  // digestion must not emit an unmodified coordinate twice.
  const vector<FASTAFile::FASTAEntry> simple {{"p", "", "MPEPTIDE"}};
  p.setValue("enzyme", "no cleavage");
  p.setValue("peptide:missed_cleavages", 0);
  fi.setParameters(p);
  fi.build(simple);
  TEST_EQUAL(fi.getPeptides().size(), 2)
  for (const string specificity : {"semi", "none"})
  {
    p.setValue("peptide:enzyme_specificity", specificity);
    fi.setParameters(p);
    fi.build(simple);
    set<pair<uint16_t, uint16_t>> coordinates;
    for (const auto& pep : fi.getPeptides())
    {
      TEST_TRUE(coordinates.insert(pep.sequence_).second)
    }
  }
}
END_SECTION

START_SECTION(([EXTRA] clipped methionine peptides retain protein N - terminal variable modifications))
{
  const vector<FASTAFile::FASTAEntry> entries {{"nterm", "", "MPEPTIDER"}, {"internal", "", "KPEPTIDER"}};
  FragmentIndex_test fi;
  auto p = fi.getParameters();
  p.setValue("enzyme", "Trypsin/P"); // also cleave K-P in the internal-peptide control
  p.setValue("peptide:clip_nterm_methionine", "true");
  p.setValue("peptide:min_size", 7);
  p.setValue("peptide:missed_cleavages", 0);
  p.setValue("modifications:fixed", StringList {});
  p.setValue("modifications:variable", StringList {"Acetyl (Protein N-term)", "Oxidation (M)"});
  p.setValue("modifications:variable_max_per_peptide", 2);
  p.setValue("fragment:min_mz", 0);
  p.setValue("fragment:min_ion_index", 0);
  p.setValue("precursor:isotope_error_min", 0);
  p.setValue("precursor:isotope_error_max", 0);
  fi.setParameters(p);
  fi.build(entries);
  Size acetylated_mature = 0;
  for (const auto& pep : fi.getPeptides())
  {
    const auto seq = fi.reconstructModifiedSequence(pep, entries);
    TEST_REAL_SIMILAR(pep.precursor_mz_, seq.getMZ(1))
    if (pep.protein_idx == 1) { TEST_FALSE(seq.hasNTerminalModification()) }
    if (pep.protein_idx == 0 && pep.sequence_.first == 1)
    {
      TEST_EQUAL(seq.toUnmodifiedString(), "PEPTIDER")
      for (Size i = 0; i < seq.size(); ++i)
      {
        TEST_FALSE(seq[i].isModified())
      }
      if (seq.hasNTerminalModification())
      {
        ++acetylated_mature;
        TEST_EQUAL(seq.getNTerminalModification()->getFullId(), "Acetyl (Protein N-term)")
        // Verify fragment emission and reconstruction agree for the new variant.
        MSSpectrum spectrum;
        TheoreticalSpectrumGenerator().getSpectrum(spectrum, seq, 1, 1);
        Precursor precursor;
        precursor.setMZ(seq.getMZ(2));
        precursor.setCharge(2);
        spectrum.setPrecursors({precursor});
        spectrum.setMSLevel(2);
        spectrum.sortByPosition();
        FragmentIndex::SpectrumMatchesTopN matches;
        fi.querySpectrum(spectrum, entries, matches);
        bool found = false;
        for (const auto& match : matches.hits_)
        {
          found |= fi.reconstructModifiedSequence(fi.getPeptides()[match.peptide_idx_], entries) == seq;
        }
        TEST_TRUE(found)
      }
    }
  }
  TEST_EQUAL(acetylated_mature, 1)
}
END_SECTION

START_SECTION(([EXTRA] Peptide-mass mode: recognizes the mature protein N - terminus after initial methionine loss))
{
  const vector<FASTAFile::FASTAEntry> entries {{"mature", "", "MACDEFGHILNPQR"}, {"internal", "", "KMACDEFGHILNPQR"}};
  FragmentIndex_test fi;
  auto p = fi.getParameters();
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 8);
  p.setValue("peptide:max_size", 12);
  p.setValue("modifications:fixed", StringList {});
  p.setValue("modifications:variable", StringList {"Acetyl (Protein N-term)"});
  p.setValue("modifications:variable_max_per_peptide", 1);
  p.setValue("low_memory", "true");
  p.setValue("fragment:min_matched_ions", 3);
  p.setValue("precursor:isotope_error_min", 0);
  p.setValue("precursor:isotope_error_max", 0);
  AASequence peptide = AASequence::fromString("ACDEFGHI");
  MSSpectrum spectrum;
  TheoreticalSpectrumGenerator().getSpectrum(spectrum, peptide, 1, 1);
  peptide.setNTerminalModification("Acetyl (Protein N-term)");
  Precursor precursor;
  precursor.setCharge(2);
  precursor.setMZ(peptide.getMZ(2));
  spectrum.setPrecursors({precursor});
  spectrum.setMSLevel(2);
  spectrum.sortByPosition();
  for (bool enabled : {false, true})
  {
    p.setValue("peptide:clip_nterm_methionine", enabled ? "true" : "false");
    fi.setParameters(p);
    fi.build(entries);
    FragmentIndex::SpectrumMatchesTopN matches;
    fi.querySpectrum(spectrum, entries, matches);
    bool found = false;
    for (const auto& match : matches.hits_)
    {
      if (match.subset_bitmask_ == 0) { continue; }
      const auto& mother = fi.getPeptides()[match.peptide_idx_];
      TEST_EQUAL(mother.protein_idx, 0)
      TEST_EQUAL(mother.sequence_.first, 1)
      const auto reconstructed = fi.reconstructRealizedSubSequence(mother, entries, 8, match.subset_bitmask_);
      found |= reconstructed == peptide;
    }
    TEST_EQUAL(found, enabled)
  }
}
END_SECTION

START_SECTION([EXTRA] sortPeptides_() leaves exactly the order of std::sort)
{
  // Peptides with equal (precursor_mz_, protein_idx) differ in mod_bitmask_ / sequence_, and the order std::sort
  // happens to give them defines the peptide indices and, through tie-breaking, the search results. sortPeptides_()
  // must therefore return the very permutation std::sort returns - for every number of threads and every task size.
  using Peptide = FragmentIndex::Peptide;
  const auto by_mz_then_protein = [](const Peptide& a, const Peptide& b)
  {
    return std::tie(a.precursor_mz_, a.protein_idx) < std::tie(b.precursor_mz_, b.protein_idx);
  };

  // M. D. McIlroy, "A Killer Adversary for Quicksort" (1999): answers the comparisons of std::sort such that its
  // quicksort degenerates. Sorting the returned keys makes the same comparisons, so an introsort runs into its depth
  // limit and has to fall back to heap sort.
  const auto quicksortKiller = [](size_t n)
  {
    const int gas = static_cast<int>(n) - 1;
    std::vector<int> key(n, gas);
    std::vector<int> items(n);
    std::iota(items.begin(), items.end(), 0);
    int n_solid = 0;
    int candidate = 0;
    std::sort(items.begin(), items.end(), [&](int x, int y)
    {
      if (key[x] == gas && key[y] == gas) { key[x == candidate ? x : y] = n_solid++; }
      if (key[x] == gas) { candidate = x; }
      else if (key[y] == gas) { candidate = y; }
      return key[x] < key[y];
    });
    return key;
  };

  const int n_patterns = 11;
  const auto makePeptides = [&](int pattern, size_t n)
  {
    std::mt19937 rng(static_cast<uint32_t>(pattern * 1000003 + n));
    std::vector<int> killer;
    if (pattern >= 8) { killer = quicksortKiller(n); }
    std::vector<Peptide> peptides;
    peptides.reserve(n);
    for (size_t i = 0; i < n; ++i)
    {
      const size_t r = n - 1 - i;
      float mz = 0;
      UInt32 protein = 0;
      switch (pattern)
      {
        case 0: mz = static_cast<float>(rng() % (n / 8 + 1)); protein = rng() % 4; break; // random, many ties
        case 1: mz = static_cast<float>(rng() % 3); protein = rng() % 2; break;           // six different keys
        case 2: mz = static_cast<float>(i / 3); protein = (i % 3) / 2; break;             // sorted
        case 3: mz = static_cast<float>(r / 3); protein = (r % 3) / 2; break;             // reverse sorted
        case 4: mz = 1.0f; protein = 7; break;                                            // all equal
        case 5: mz = static_cast<float>(std::min(i, r) / 2); break;                       // organ pipe
        case 6: mz = static_cast<float>(i % 17); protein = i % 2; break;                  // sawtooth
        case 7: mz = 500.0f + 0.01f * static_cast<float>(rng() % 200000); protein = static_cast<UInt32>(i / 10); break; // as build() has them
        case 8: mz = static_cast<float>(killer[i]); break;                                // heap sort fallback
        case 9: mz = static_cast<float>(killer[i] / 4); protein = rng() % 2; break;       // heap sort fallback, ties
        default: mz = (rng() % 2 ? 1.0f : -1.0f) * static_cast<float>(rng() % 3); protein = rng() % 2; break; // signs, -0.0 == 0.0
      }
      // mod_bitmask_ and sequence_ are not part of the sort key: they tell equal peptides apart
      peptides.emplace_back(protein, static_cast<uint32_t>(i),
                            std::make_pair(static_cast<uint16_t>(i & 0xFFFF), static_cast<uint16_t>(i >> 16)), mz);
    }
    return peptides;
  };

  const auto countDifferences = [](const std::vector<Peptide>& a, const std::vector<Peptide>& b)
  {
    if (a.size() != b.size()) { return std::max<size_t>(a.size(), b.size()); }
    size_t differences = 0;
    for (size_t i = 0; i < a.size(); ++i)
    {
      differences += !(a[i].protein_idx == b[i].protein_idx && a[i].mod_bitmask_ == b[i].mod_bitmask_
                       && a[i].sequence_ == b[i].sequence_ && a[i].precursor_mz_ == b[i].precursor_mz_);
    }
    return differences;
  };

#ifdef _OPENMP
  const int max_threads = omp_get_max_threads();
#endif
  std::vector<size_t> sizes(41);
  std::iota(sizes.begin(), sizes.end(), 0); // 0..40: around the 16 elements below which std::sort only insertion-sorts
  sizes.insert(sizes.end(), {1000, 20000, 1000000});
  for (const size_t n : sizes)
  {
    size_t differences = 0;
    for (int pattern = 0; pattern < n_patterns; ++pattern)
    {
      const std::vector<Peptide> input = makePeptides(pattern, n);
      std::vector<Peptide> expected = input;
      std::sort(expected.begin(), expected.end(), by_mz_then_protein);
      for (const int threads : {1, 2, 4, 16})
      {
#ifdef _OPENMP
        omp_set_num_threads(threads);
#endif
        if (n < 1000000)
        {
          // every partitioning step hands its right part to another task / only the larger parts; every partitioning
          // step / those of more than 1000 peptides / none is done by all threads
          for (const size_t min_task_size : {size_t(0), size_t(100)})
          {
            for (const size_t min_parallel_partition : {size_t(0), size_t(1000), std::numeric_limits<size_t>::max()})
            {
              std::vector<Peptide> sorted = input;
              FragmentIndex_test::sortPeptides(sorted, min_task_size, min_parallel_partition);
              differences += countDifferences(sorted, expected);
            }
          }
        }
        else
        {
          std::vector<Peptide> sorted = input;
          FragmentIndex_test::sortPeptides(sorted); // as build() calls it
          differences += countDifferences(sorted, expected);
          sorted = input;
          FragmentIndex_test::sortPeptides(sorted, 8192, 20000); // partitioning by all threads down to 20000 peptides
          differences += countDifferences(sorted, expected);
        }
        (void)threads;
      }
    }
    TEST_EQUAL(differences, 0)
  }
#ifdef _OPENMP
  omp_set_num_threads(max_threads);
#endif
}
END_SECTION

START_SECTION(([EXTRA] optional peptidoform deduplication preserves modification sites and terminal contexts))
{
  const vector<FASTAFile::FASTAEntry> db
    = {{"P1", "", "MPEPCIDEMK"}, {"P2", "", "MPEPCIDEMK"}, {"P3", "", "AKMPEPCIDEMK"}, {"DECOY_shared", "", "MPEPCIDEMK"}};
  FragmentIndex fi;
  Param p = fi.getParameters();
  p.setValue("decoys", "false");
  p.setValue("peptide:missed_cleavages", 0);
  p.setValue("modifications:fixed", vector<string> {"Carbamidomethyl (C)"});
  p.setValue("modifications:variable", vector<string> {"Oxidation (M)", "Acetyl (Protein N-term)"});
  p.setValue("modifications:variable_max_per_peptide", 1);
  p.setValue("peptide:deduplicate", "false");
  fi.setParameters(p);
  fi.build(db);
  set<string> expected;
  for (const auto& peptide : fi.getPeptides())
  {
    expected.insert(fi.reconstructModifiedSequence(peptide, db).toString());
  }
  TEST_EQUAL(expected.size(), 4) // Fixed-only, oxidation at either M, protein-N acetyl.
  const Size original_count = fi.getPeptides().size();
  TEST_TRUE(original_count > expected.size())
  p.setValue("peptide:deduplicate", "true");
  fi.setParameters(p);
  fi.build(db);
  set<string> observed;
  for (const auto& peptide : fi.getPeptides())
  {
    observed.insert(fi.reconstructModifiedSequence(peptide, db).toString());
  }
  TEST_TRUE(observed == expected)
  TEST_EQUAL(fi.getPeptides().size(), expected.size())

  // Destroy each fragment index before building the next. The shortlist must survive
  // and collapse protein copies without merging sites, charge or isotope hypotheses.
  vector<FragmentIndex::RankedPeptide> retained;
  for (Size offset = 0; offset < db.size(); ++offset)
  {
    FragmentIndex part;
    part.setParameters(p);
    vector<FASTAFile::FASTAEntry> chunk{db[offset]};
    part.build(chunk);
    FragmentIndex::SpectrumMatchesTopN local;
    for (const auto& [charge, isotope] : vector<pair<int, int>>{{2, 0}, {3, 0}, {2, -1}, {2, 1}})
    {
      for (Size i = 0; i < part.getPeptides().size(); ++i)
      {
        auto& hit = local.hits_.emplace_back();
        hit.num_matched_ = 7;
        hit.peptide_idx_ = i;
        hit.precursor_charge_ = charge;
        hit.isotope_error_ = isotope;
      }
    }
    FragmentIndex::ChunkMerger(part, db, offset).merge(local, retained);
  }
  ABORT_IF(retained.size() != 4 * expected.size())
  for (Size i = 0; i < retained.size(); ++i)
  {
    const auto& candidate = retained[i];
    const auto& ref = fi.getPeptides()[i % expected.size()];
    TEST_EQUAL(candidate.charge, i / expected.size() == 1 ? 3 : 2)
    TEST_EQUAL(candidate.isotope, i / expected.size() < 2 ? 0 : (i / expected.size() == 2 ? -1 : 1))
    TEST_EQUAL(fi.reconstructModifiedSequence(candidate.peptide, db), fi.reconstructModifiedSequence(ref, db))
    TEST_EQUAL(candidate.peptide.protein_idx, ref.protein_idx)
  }

  // Fill the cap, then insert a better hit and skip a worse suffix from a later partition.
  {
    FragmentIndex part;
    Param limited = p;
    limited.setValue("scoring:max_candidates_per_spectrum", 2);
    part.setParameters(limited);
    part.build(vector<FASTAFile::FASTAEntry>{db.front()});
    ABORT_IF(part.getPeptides().empty())
    FragmentIndex::SpectrumMatchesTopN local;
    vector<FragmentIndex::RankedPeptide> best;
    const auto append_hit = [&](int charge, int matches)
    {
      auto& hit = local.hits_.emplace_back();
      hit.peptide_idx_ = 0;
      hit.precursor_charge_ = charge;
      hit.isotope_error_ = 0;
      hit.num_matched_ = matches;
    };
    append_hit(2, 8);
    append_hit(3, 7);
    FragmentIndex::ChunkMerger(part, db, 0).merge(local, best, {{1.5, 9}, {2.5, 10}}); // (with the scores of the GPU)
    ABORT_IF(best.size() != 2)
    local.clear();
    append_hit(4, 9);
    append_hit(5, 6);
    FragmentIndex::ChunkMerger(part, db, 1).merge(local, best);
    ABORT_IF(best.size() != 2)
    TEST_EQUAL(best.front().charge, 4)
    TEST_EQUAL(best.front().peptide.protein_idx, 1)
    TEST_EQUAL(best.back().charge, 2)
    TEST_EQUAL(best.back().peptide.protein_idx, 0)
    TEST_TRUE(std::isnan(best.front().score)) // (of a part without them)
    TEST_EQUAL(best.back().score, 1.5)
    TEST_EQUAL(best.back().ions, 9)
  }

  // Rebuilding with the default restores every occurrence; clear() carries no identity state.
  fi.clear();
  p.setValue("peptide:deduplicate", "false");
  fi.setParameters(p);
  fi.build(db);
  TEST_EQUAL(fi.getPeptides().size(), original_count)
}
END_SECTION

START_SECTION(([EXTRA] peptidoform deduplication keeps the first entry of every rendered peptidoform))
{
  // peptide:deduplicate compares entries within runs of equal precursor m/z, residue by residue and modification by
  // modification (or, for the last configuration, as strings). By definition it keeps, of all entries with the same
  // reconstructModifiedSequence(...).toString(), the first one. Build both ways on proteins that repeat peptides in
  // every protein-terminal context.
  const vector<string> blocks = {"MPEPCIDEMK", "QPEPTIDEMR", "AMDEQK", "MSTQMPEPK", "GGQMSTMK", "CMQEDK", "QQMMCR", "PEPTIDEK"};
  std::mt19937 rng(17);
  vector<FASTAFile::FASTAEntry> db;
  for (int i = 0; i < 40; ++i)
  {
    string sequence = (i % 3 == 0) ? "M" : "";
    const int n_blocks = 1 + static_cast<int>(rng() % 4);
    for (int b = 0; b < n_blocks; ++b) sequence += blocks[rng() % blocks.size()];
    db.push_back({"P" + std::to_string(i), "", sequence});
  }
  struct Config { vector<string> fixed, variable; };
  const vector<Config> configs = {
    {{}, {}},
    {{"Carbamidomethyl (C)"}, {"Oxidation (M)"}},
    {{"Carbamidomethyl (C)"}, {"Oxidation (M)", "Acetyl (Protein N-term)"}},
    {{"Carbamidomethyl (C)"}, {"Oxidation (M)", "Acetyl (N-term)", "Acetyl (Protein N-term)"}}, // two modifications rendered alike
    {{"Carbamidomethyl (C)", "TMT6plex (N-term)", "TMT6plex (K)"}, {"Oxidation (M)", "Gln->pyro-Glu (N-term Q)"}}, // terminal residue modification
    {{}, {"Oxidation (M)", "Amidated (Protein C-term)", "Deamidated (Q)"}},
    {{"Carbamidomethyl (C)"}, {"Carbamidomethyl (C)", "Oxidation (M)"}}}; // fixed and variable: compared as strings
  // the repeated spans that are collapsed: all, those with at least so many subsets of modification slots, none
  const vector<Size> min_subsets = {0, 2, 3, 5, 16, std::numeric_limits<Size>::max()};
  vector<Size> span_repeats(min_subsets.size(), 0);
  Size checked = 0, mismatches = 0, removed = 0;
  for (const Config& config : configs)
  {
    for (const string clip : {"false", "true"})
    {
      for (const int max_mods : {1, 2})
      {
        for (const string specificity : {"full", "semi"})
        {
          FragmentIndex_test fi;
          Param p = fi.getParameters();
          p.setValue("decoys", "false");
          p.setValue("peptide:min_size", 5);
          p.setValue("peptide:missed_cleavages", 2);
          p.setValue("peptide:clip_nterm_methionine", clip);
          p.setValue("peptide:enzyme_specificity", specificity);
          p.setValue("modifications:fixed", config.fixed);
          p.setValue("modifications:variable", config.variable);
          p.setValue("modifications:variable_max_per_peptide", max_mods);
          p.setValue("peptide:deduplicate", "false");
          fi.setParameters(p);
          fi.build(db);
          vector<FragmentIndex::Peptide> expected;
          // the removed occurrences: (kept entry, protein, start), by kept entry and then in index order
          map<string, Size> kept_index;
          vector<tuple<Size, UInt32, uint16_t>> expected_removed;
          for (const auto& peptide : fi.getPeptides())
          {
            const auto [it, inserted] = kept_index.emplace(fi.reconstructModifiedSequence(peptide, db).toString(), expected.size());
            if (inserted) { expected.push_back(peptide); }
            else { expected_removed.emplace_back(it->second, peptide.protein_idx, peptide.sequence_.first); }
          }
          std::stable_sort(expected_removed.begin(), expected_removed.end(),
                           [](const auto& a, const auto& b) { return std::get<0>(a) < std::get<0>(b); });
          TEST_TRUE(fi.getRemovedOccurrences().empty())
          removed += fi.getPeptides().size() - expected.size();
          p.setValue("peptide:deduplicate", "true");
          fi.setParameters(p);
          for (Size m = 0; m < min_subsets.size(); ++m)
          {
            fi.setSpanCollapseMinSubsets(min_subsets[m]);
            fi.build(db);
            span_repeats[m] += fi.spanRepeatCount(); // (the repeated blocks give repeated spans)
            const auto& observed = fi.getPeptides();
            bool same = observed.size() == expected.size();
            for (Size i = 0; same && i < observed.size(); ++i)
            {
              same = observed[i].protein_idx == expected[i].protein_idx && observed[i].mod_bitmask_ == expected[i].mod_bitmask_
                     && observed[i].sequence_ == expected[i].sequence_ && observed[i].precursor_mz_ == expected[i].precursor_mz_;
            }
            const auto& occurrences = fi.getRemovedOccurrences();
            same = same && occurrences.size() == expected_removed.size();
            for (Size i = 0; same && i < occurrences.size(); ++i)
            {
              same = occurrences[i].peptide_idx == std::get<0>(expected_removed[i]) && occurrences[i].protein_idx == std::get<1>(expected_removed[i])
                     && occurrences[i].start == std::get<2>(expected_removed[i]);
            }
            mismatches += same ? 0 : 1;
            ++checked;
          }
        }
      }
    }
  }
  TEST_EQUAL(checked, configs.size() * 8 * min_subsets.size())
  TEST_EQUAL(mismatches, 0)
  TEST_TRUE(removed > 0)
  // the spans were deduplicated before their peptidoforms were generated: all, fewer and fewer, none
  for (Size m = 1; m < min_subsets.size(); ++m) TEST_TRUE(span_repeats[m] <= span_repeats[m - 1])
  TEST_TRUE(span_repeats[0] > span_repeats[1])
  TEST_TRUE(span_repeats[1] > span_repeats[3])
  TEST_TRUE(span_repeats[3] > 0)
  TEST_EQUAL(span_repeats.back(), 0)
}
END_SECTION

START_SECTION(([EXTRA] peptidoform deduplication keeps the first entry of every peptidoform also in long runs of site isomers))
{
  // The site isomers of a phosphopeptide have one mass: 4 of 9 sites make a run of 126 entries per occurrence, more than
  // the 64 from which the keys of a run are hashed. With a protein-terminal variable modification, an occurrence at a
  // protein's start has other modification slots than one inside a protein, so the key comes from the rendered peptidoform.
  const string block = "SSTSYSTSSK";
  const vector<FASTAFile::FASTAEntry> db = {
    {"P0", "", block + "AMDEQK"}, {"P1", "", "AMDEQK" + block}, {"P2", "", "M" + block}, {"P3", "", "AMDEQK" + block + "AMDEQK" + block}};
  FragmentIndex_test fi;
  Param p = fi.getParameters();
  p.setValue("decoys", "false");
  p.setValue("peptide:min_size", 5);
  p.setValue("peptide:missed_cleavages", 1);
  p.setValue("modifications:fixed", vector<string>{});
  p.setValue("modifications:variable", vector<string>{"Phospho (S)", "Phospho (T)", "Phospho (Y)", "Acetyl (Protein N-term)"});
  p.setValue("modifications:variable_max_per_peptide", 4);
  p.setValue("peptide:deduplicate", "false");
  fi.setParameters(p);
  fi.build(db);
  vector<string> expected;
  std::set<string> seen;
  map<double, Size> run_lengths;
  for (const auto& peptide : fi.getPeptides())
  {
    const string rendered = fi.reconstructModifiedSequence(peptide, db).toString();
    if (seen.insert(rendered).second) { expected.push_back(rendered + "@" + std::to_string(peptide.protein_idx)); }
    ++run_lengths[peptide.precursor_mz_];
  }
  Size longest = 0;
  for (const auto& run : run_lengths) { longest = std::max(longest, run.second); }
  TEST_TRUE(longest > 64)
  TEST_TRUE(expected.size() < fi.getPeptides().size())
  p.setValue("peptide:deduplicate", "true");
  fi.setParameters(p);
  for (const Size min_subsets : {Size(0), std::numeric_limits<Size>::max()}) // all repeated spans collapsed before, or none
  {
    fi.setSpanCollapseMinSubsets(min_subsets);
    fi.build(db);
    vector<string> observed;
    for (const auto& peptide : fi.getPeptides())
    {
      observed.push_back(fi.reconstructModifiedSequence(peptide, db).toString() + "@" + std::to_string(peptide.protein_idx));
    }
    TEST_EQUAL(observed.size(), expected.size())
    TEST_TRUE(observed == expected)
  }
}
END_SECTION

START_SECTION(([EXTRA] peptide:deduplicate collapses the repeated spans with many subsets of modification slots only))
{
  // Repeated spans get no entries if they have at least (here) 16 subsets of modification slots: with the site isomers
  // of phosphopeptides, not with one oxidation per peptide (16 subsets take 15 methionines). The index, the removed
  // occurrences, the protein occurrences and the number of peptides reported to searched_spectra do not depend on
  // which repeated spans are collapsed.
  std::mt19937 rng(31);
  const string residues = "ACDEFGHIKLMNPQRSTVWYSSTT";
  vector<FASTAFile::FASTAEntry> db;
  for (int i = 0; i < 100; ++i)
  {
    string sequence;
    for (int k = 0; k < 200; ++k) sequence += residues[rng() % residues.size()];
    db.push_back({"P" + std::to_string(i), "", sequence});
    if (i % 10 == 0) db.push_back({"R" + std::to_string(i), "", sequence});
  }
  for (const bool phospho : {false, true})
  {
    FragmentIndex_test fi[3]; // collapsed: the repeated spans with 16 subsets, all, none
    Size reported[3] = {}, calls[3] = {};
    FragmentIndex all_entries; // without deduplication: the entries reported to searched_spectra
    for (const Size i : {0, 1, 2, 3})
    {
      FragmentIndex& index = i < 3 ? static_cast<FragmentIndex&>(fi[i]) : all_entries;
      Param p = index.getParameters();
      p.setValue("decoys", "false");
      p.setValue("modifications:variable", phospho ? vector<string>{"Oxidation (M)", "Phospho (S)", "Phospho (T)", "Phospho (Y)"}
                                                   : vector<string>{"Oxidation (M)"});
      p.setValue("modifications:variable_max_per_peptide", phospho ? 3 : 1);
      p.setValue("peptide:deduplicate", i < 3 ? "true" : "false");
      index.setParameters(p);
      if (i == 3) { index.build(db); continue; }
      fi[i].setSpanCollapseMinSubsets(i == 0 ? 16 : i == 1 ? 0 : std::numeric_limits<Size>::max());
      fi[i].build(db, [&reported, &calls, i](Size peptides) -> const MSExperiment* { reported[i] = peptides; ++calls[i]; return nullptr; });
    }
    TEST_EQUAL(calls[0], 1)
    TEST_EQUAL(reported[0], all_entries.getPeptides().size())
    TEST_TRUE(fi[0].getPeptides().size() < all_entries.getPeptides().size())
    TEST_TRUE(fi[1].spanRepeatCount() > 0)
    TEST_EQUAL(fi[2].spanRepeatCount(), 0)
    if (phospho)
    {
      TEST_TRUE(fi[0].spanRepeatCount() > 0)
      TEST_TRUE(fi[0].spanRepeatCount() < fi[1].spanRepeatCount())
    }
    else
    {
      TEST_EQUAL(fi[0].spanRepeatCount(), 0)
    }
    TEST_TRUE(fi[0].hasProteinOccurrences(db))
    for (const Size other : {1, 2})
    {
      TEST_EQUAL(calls[other], 1)
      TEST_EQUAL(reported[other], reported[0])
      const auto& expected = fi[0].getPeptides();
      const auto& observed = fi[other].getPeptides();
      bool same = observed.size() == expected.size();
      for (Size i = 0; same && i < observed.size(); ++i)
      {
        same = observed[i].protein_idx == expected[i].protein_idx && observed[i].mod_bitmask_ == expected[i].mod_bitmask_
               && observed[i].sequence_ == expected[i].sequence_ && observed[i].precursor_mz_ == expected[i].precursor_mz_;
        vector<pair<UInt32, UInt32>> left, right;
        fi[0].getProteinOccurrences(i, db, left);
        fi[other].getProteinOccurrences(i, db, right);
        std::sort(left.begin(), left.end());
        std::sort(right.begin(), right.end());
        same = same && left == right;
      }
      const auto left = fi[0].getRemovedOccurrences();
      const auto right = fi[other].getRemovedOccurrences();
      same = same && left.size() == right.size() && !left.empty();
      for (Size i = 0; same && i < left.size(); ++i)
      {
        same = left[i].peptide_idx == right[i].peptide_idx && left[i].protein_idx == right[i].protein_idx && left[i].start == right[i].start;
      }
      TEST_TRUE(same)
    }
  }
}
END_SECTION

START_SECTION(([EXTRA] peptide:deduplicate collapses a repeated span with at least as many subsets of modification slots as set))
{
  // Two copies of a protein with n phosphorylation sites, at most m modifications per peptide: its span has
  // sum_{k <= m} C(n, k) subsets (entries). It is collapsed for that many subsets, not for one more, and by default
  // as the default says.
  struct Case { string sequence; int max_mods; Size subsets; };
  const vector<Case> cases = {{"SSAAAAAK", 1, 3}, {"SSAAAAAK", 2, 4}, {"SSSSAAAK", 3, 15}, {"SSSSAAAK", 4, 16}};
  TEST_EQUAL(FragmentIndex_test().spanCollapseMinSubsets(), 4) // (the spans that are not collapsed have at most 3 entries)
  for (const Case& c : cases)
  {
    const vector<FASTAFile::FASTAEntry> db = {{"P1", "", c.sequence}, {"P2", "", c.sequence}};
    for (const int threshold : {-1, 0, 1}) // the default, the subsets, one more
    {
      FragmentIndex_test fi;
      Param p = fi.getParameters();
      p.setValue("decoys", "false");
      p.setValue("modifications:fixed", vector<string>{});
      p.setValue("modifications:variable", vector<string>{"Phospho (S)"});
      p.setValue("modifications:variable_max_per_peptide", c.max_mods);
      p.setValue("peptide:deduplicate", "true");
      fi.setParameters(p);
      const Size min_subsets = threshold < 0 ? fi.spanCollapseMinSubsets() : c.subsets + threshold;
      fi.setSpanCollapseMinSubsets(min_subsets);
      fi.build(db);
      TEST_EQUAL(fi.spanRepeatCount(), Size(c.subsets >= min_subsets ? 1 : 0))
      TEST_EQUAL(fi.getPeptides().size(), c.subsets) // (the entries of the copy removed either way)
      TEST_EQUAL(fi.getRemovedOccurrences().size(), c.subsets)
    }
  }
}
END_SECTION

START_SECTION(([EXTRA] peptide:deduplicate reports the entries of the collapsed spans to searched_spectra, also where slots exclude each other))
{
  // Two copies of a span with two serines and two modifications of serine, at most two per peptide: 11 subsets of
  // its 4 slots, of which the 2 with both modifications on one serine are no entry. The second copy is collapsed
  // (threshold 0 and the default) or not (none): the index holds 9 entries, and 18 are reported either way.
  const vector<FASTAFile::FASTAEntry> db = {{"P1", "", "SSAAAAAK"}, {"P2", "", "SSAAAAAK"}};
  for (const int threshold : {-1, 0, 1}) // the default, 0, none
  {
    FragmentIndex_test fi;
    Param p = fi.getParameters();
    p.setValue("decoys", "false");
    p.setValue("modifications:fixed", vector<string>{});
    p.setValue("modifications:variable", vector<string>{"Phospho (S)", "TMT6plex (S)"});
    p.setValue("modifications:variable_max_per_peptide", 2);
    p.setValue("peptide:deduplicate", "true");
    fi.setParameters(p);
    if (threshold >= 0) fi.setSpanCollapseMinSubsets(threshold == 0 ? 0 : std::numeric_limits<Size>::max());
    Size reported = 0;
    fi.build(db, [&reported](Size peptides) -> const MSExperiment* { reported = peptides; return nullptr; });
    TEST_EQUAL(fi.spanRepeatCount(), Size(threshold <= 0 ? 1 : 0))
    TEST_EQUAL(reported, 18)
    TEST_EQUAL(fi.getPeptides().size(), 9)
    TEST_EQUAL(fi.getRemovedOccurrences().size(), 9)
  }
}
END_SECTION

START_SECTION(([EXTRA] a span with a modified form in the peptide mass range is indexed))
{
  // Spans outside of the peptide mass range are left out before their modification slots are enumerated, unless
  // a variable modification can shift them into it: SSAAAAAK (676.36 Da) with two phosphorylations (836.30) above
  // peptide:min_mass 800, QAAAAAAK (701.39) with pyro-Glu (684.37) below peptide:max_mass 690.
  struct Case { string sequence, modification; int min_mass, max_mass; Size slots; };
  const vector<Case> cases = {{"SSAAAAAK", "Phospho (S)", 800, 9000, 2}, {"QAAAAAAK", "Gln->pyro-Glu (N-term Q)", 100, 690, 1}};
  for (const Case& c : cases)
  {
    const vector<FASTAFile::FASTAEntry> db = {{"P1", "", c.sequence}, {"P2", "", c.sequence}};
    for (const int threshold : {-1, 0, 1}) // without deduplication, collapsed, not collapsed
    {
      FragmentIndex_test fi;
      Param p = fi.getParameters();
      p.setValue("decoys", "false");
      p.setValue("modifications:fixed", vector<string>{});
      p.setValue("modifications:variable", vector<string>{c.modification});
      p.setValue("modifications:variable_max_per_peptide", 2);
      p.setValue("peptide:min_mass", c.min_mass);
      p.setValue("peptide:max_mass", c.max_mass);
      p.setValue("peptide:deduplicate", threshold < 0 ? "false" : "true");
      fi.setParameters(p);
      if (threshold >= 0) fi.setSpanCollapseMinSubsets(threshold == 0 ? 0 : std::numeric_limits<Size>::max());
      fi.build(db);
      ABORT_IF(fi.getPeptides().size() != (threshold < 0 ? 2 : 1))
      for (const auto& peptide : fi.getPeptides())
      {
        TEST_EQUAL(Size(std::popcount(peptide.mod_bitmask_)), c.slots) // the modified form only
      }
    }
  }
}
END_SECTION

START_SECTION(([EXTRA] peptide:deduplicate gives the storage of many removed entries back))
{
  // Proteins that are all there four times, with one oxidation per peptide: the entries of the repeated spans that
  // are not collapsed are generated and removed, three of four. Their storage is not kept with the index.
  std::mt19937 rng(37);
  const string residues = "ACDEFGHIKLMNPQRSTVWY";
  vector<FASTAFile::FASTAEntry> db;
  for (int i = 0; i < 50; ++i)
  {
    string sequence;
    for (int k = 0; k < 200; ++k) sequence += residues[rng() % residues.size()];
    for (int copy = 0; copy < 4; ++copy) db.push_back({"P" + std::to_string(i) + "_" + std::to_string(copy), "", sequence});
  }
  for (const Size min_subsets : {Size(0), std::numeric_limits<Size>::max()}) // all spans collapsed, none
  {
    FragmentIndex_test fi;
    Param p = fi.getParameters();
    p.setValue("decoys", "false");
    p.setValue("modifications:variable", vector<string>{"Oxidation (M)"});
    p.setValue("modifications:variable_max_per_peptide", 1);
    p.setValue("peptide:deduplicate", "true");
    fi.setParameters(p);
    fi.setSpanCollapseMinSubsets(min_subsets);
    fi.build(db);
    TEST_TRUE(fi.getRemovedOccurrences().size() > 2 * fi.getPeptides().size())
    TEST_TRUE(fi.getPeptides().capacity() < 2 * fi.getPeptides().size())
  }
}
END_SECTION

START_SECTION(([EXTRA] a peptide whose mass rounds to peptide:max_mass is indexed, also with peptide:deduplicate))
{
  // The masses of the entries are compared with the peptide mass range as float. Above 262144 Da a float is up to
  // 0.016 below the mass: a span that is rejected before its entries are generated must not be judged by the double.
  Size length = 3691; // of a peptide of alanines with a mass 0.0105 to 0.015 above an integer, to which it is rounded as float
  double mass = 0.0;
  for (; length < 4500; ++length)
  {
    mass = AASequence::fromString(string(length, 'A')).getMonoWeight(Residue::Full, 1);
    const double above = mass - std::floor(mass);
    if (above > 0.0105 && above < 0.015) break;
  }
  TEST_TRUE(length < 4500)
  TEST_EQUAL(static_cast<double>(static_cast<float>(mass)), std::floor(mass))
  const vector<FASTAFile::FASTAEntry> db = {{"P1", "", string(length, 'A')}, {"P2", "", string(length, 'A')}};
  for (const string deduplicate : {"false", "true"})
  {
    FragmentIndex_test fi;
    Param p = fi.getParameters();
    p.setValue("decoys", "false");
    p.setValue("modifications:fixed", vector<string>{});
    p.setValue("modifications:variable", vector<string>{});
    p.setValue("peptide:max_size", 0);
    p.setValue("peptide:max_mass", static_cast<int>(mass));
    p.setValue("peptide:deduplicate", deduplicate);
    fi.setParameters(p);
    fi.setSpanCollapseMinSubsets(0); // (the spans are collapsed)
    fi.build(db);
    TEST_EQUAL(fi.getPeptides().size(), deduplicate == "true" ? 1 : 2)
  }
}
END_SECTION

START_SECTION(([EXTRA] several threads sort the peptides as one does, also inside a parallel region))
{
  // More than 65536 entries: several threads sort them in one pass (ips4o, where built with it), one thread as
  // sortPeptides_() and orderRunsByPosition() do. With peptide:deduplicate, repeated proteins (span repeats) and the site
  // isomers of phosphopeptides (runs of more than 64 entries of equal precursor m/z). Inside a parallel region, whose
  // nested regions get one thread, the build still asks for the threads of the thread that calls it.
  std::mt19937 rng(29);
  const string residues = "ACDEFGHIKLMNPQRSTVWYSSTT";
  vector<FASTAFile::FASTAEntry> db;
  for (int i = 0; i < 100; ++i)
  {
    string sequence;
    for (int k = 0; k < 200; ++k) sequence += residues[rng() % residues.size()];
    db.push_back({"P" + std::to_string(i), "", sequence});
    if (i % 10 == 0) db.push_back({"R" + std::to_string(i), "", sequence});
  }
  const auto build = [&db](FragmentIndex& fi)
  {
    Param p = fi.getParameters();
    p.setValue("decoys", "false");
    p.setValue("modifications:variable", vector<string>{"Oxidation (M)", "Phospho (S)", "Phospho (T)", "Phospho (Y)"});
    p.setValue("modifications:variable_max_per_peptide", 3);
    p.setValue("peptide:deduplicate", "true");
    fi.setParameters(p);
    fi.build(db);
  };
  const auto same = [](const FragmentIndex& a, const FragmentIndex& b)
  {
    const auto left = a.getRemovedOccurrences();
    const auto right = b.getRemovedOccurrences();
    bool equal = a.getPeptides().size() == b.getPeptides().size() && left.size() == right.size();
    for (Size i = 0; equal && i < left.size(); ++i)
    {
      equal = left[i].peptide_idx == right[i].peptide_idx && left[i].protein_idx == right[i].protein_idx &&
              left[i].start == right[i].start;
    }
    for (Size i = 0; equal && i < a.getPeptides().size(); ++i)
    {
      const FragmentIndex::Peptide& x = a.getPeptides()[i];
      const FragmentIndex::Peptide& y = b.getPeptides()[i];
      equal = x.protein_idx == y.protein_idx && x.mod_bitmask_ == y.mod_bitmask_ && x.sequence_ == y.sequence_ && x.precursor_mz_ == y.precursor_mz_;
    }
    return equal;
  };
#ifdef _OPENMP
  const int max_threads = omp_get_max_threads();
#if _OPENMP >= 200805
  const int max_levels = omp_get_max_active_levels();
#else
  const int was_nested = omp_get_nested();
#endif
  omp_set_num_threads(1);
#endif
  FragmentIndex_test one;
  build(one);
  const auto& peptides = one.getPeptides();
  Size longest_run = 0;
  for (Size i = 0, first = 0; i < peptides.size(); ++i)
  {
    if (peptides[i].precursor_mz_ != peptides[first].precursor_mz_) first = i;
    longest_run = std::max(longest_run, i - first + 1);
  }
  TEST_TRUE(peptides.size() > 65536)
  TEST_TRUE(longest_run > 64)
  TEST_TRUE(one.spanRepeatCount() > 0)
#ifdef _OPENMP
  omp_set_num_threads(4);
  FragmentIndex several, nested;
  build(several);
#if _OPENMP >= 200805
  omp_set_max_active_levels(1);
#else
  omp_set_nested(0);
#endif
  #pragma omp parallel num_threads(2)
  {
    #pragma omp single
    build(nested);
  }
#if _OPENMP >= 200805
  omp_set_max_active_levels(max_levels);
#else
  omp_set_nested(was_nested);
#endif
  omp_set_num_threads(max_threads);
  TEST_TRUE(same(one, several))
  TEST_TRUE(same(one, nested))
#endif
}
END_SECTION

START_SECTION((static void checkFixedModifications(const StringList& fixed_modifications)))
{
  // A fixed terminal modification is one N- or C-terminal mass for every peptide. Those that apply to some peptides
  // only are rejected (they are searched as variable modifications), as is a second one on the same terminus.
  const vector<StringList> rejected = {
    {"Acetyl (Protein N-term)"},
    {"Amidated (Protein C-term)"},
    {"Gln->pyro-Glu (N-term Q)"},
    {"Carbamidomethyl (C)", "TMT6plex (N-term)", "Acetyl (N-term)"}};
  for (const StringList& fixed : rejected)
  {
    TEST_EXCEPTION(Exception::InvalidParameter, FragmentIndex::checkFixedModifications(fixed))
    FragmentIndex fi;
    Param p = fi.getParameters();
    p.setValue("modifications:fixed", fixed);
    TEST_EXCEPTION(Exception::InvalidParameter, fi.setParameters(p))
  }
  // peptide-terminal fixed modifications of any residue, one per terminus, plus residue modifications
  const StringList accepted = {"Carbamidomethyl (C)", "TMT6plex (K)", "TMT6plex (N-term)", "Amidated (C-term)"};
  FragmentIndex::checkFixedModifications(accepted);
  FragmentIndex::checkFixedModifications({});

  // ... and they are applied to every peptide, internal ones included
  const vector<FASTAFile::FASTAEntry> db {{"p", "p", "MCAPEPTIDEKQLGSVTAKQMNPEPTIDER"}};
  FragmentIndex fi;
  Param p = fi.getParameters();
  p.setValue("peptide:min_size", 5);
  p.setValue("peptide:missed_cleavages", 1);
  p.setValue("modifications:fixed", accepted);
  p.setValue("modifications:variable", StringList {});
  fi.setParameters(p);
  fi.build(db);
  TEST_TRUE(fi.getPeptides().size() >= 4)
  for (const auto& peptide : fi.getPeptides())
  {
    const AASequence seq = fi.reconstructModifiedSequence(peptide, db);
    TEST_TRUE(seq.hasNTerminalModification())
    TEST_TRUE(seq.hasCTerminalModification())
    TEST_REAL_SIMILAR(peptide.precursor_mz_, seq.getMZ(1))
  }
}
END_SECTION

START_SECTION(([EXTRA] variable modification enumeration: subsets up to variable_max_per_peptide, at most 31 sites))
{
  // A peptide with n Met has n Oxidation (M) sites, so with at most k variable modifications per peptide the index
  // holds sum_{j <= k} C(n, j) forms of it. The enumeration visits only those subsets (it used to visit all 2^n, which
  // does not finish for 25 sites and is undefined for 32), and at most the first 31 sites take part.
  auto forms = [](Size n, Size k) {
    Size total = 0, c = 1; // c = C(n, j)
    for (Size j = 0; j <= k && j <= n; ++j) { total += c; c = c * (n - j) / (j + 1); }
    return total;
  };
  for (const Size n : {Size(3), Size(25), Size(31), Size(32), Size(35)})
  {
    for (const Size k : {Size(0), Size(1), Size(2)})
    {
      const vector<FASTAFile::FASTAEntry> db {{"p", "p", "G" + string(n, 'M') + "K"}};
      FragmentIndex_test fi;
      Param p = fi.getParameters();
      p.setValue("enzyme", "no cleavage");
      p.setValue("peptide:min_size", 0);
      p.setValue("peptide:max_size", 100);
      p.setValue("peptide:min_mass", 0);
      p.setValue("peptide:max_mass", 50000);
      p.setValue("fragment:min_mz", 0);
      p.setValue("fragment:max_mz", 50000);
      p.setValue("modifications:fixed", StringList {});
      p.setValue("modifications:variable", StringList {"Oxidation (M)"});
      p.setValue("modifications:variable_max_per_peptide", static_cast<int>(k));
      p.setValue("peptide:deduplicate", "false");
      fi.setParameters(p);
      fi.build(db);
      const Size sites = std::min<Size>(n, 31);
      TEST_EQUAL(fi.getPeptides().size(), forms(sites, k))
      set<uint32_t> masks;
      for (const auto& peptide : fi.getPeptides())
      {
        masks.insert(peptide.mod_bitmask_);
        TEST_TRUE(static_cast<Size>(std::popcount(peptide.mod_bitmask_)) <= k)
        TEST_EQUAL(peptide.mod_bitmask_ >> sites, 0u) // the slots beyond the 31st stay unmodified
        const AASequence seq = fi.reconstructModifiedSequence(peptide, db);
        Size oxidized = 0;
        for (Size i = 0; i < seq.size(); ++i) { oxidized += seq[i].isModified() ? 1 : 0; }
        TEST_EQUAL(oxidized, static_cast<Size>(std::popcount(peptide.mod_bitmask_)))
        TEST_REAL_SIMILAR(peptide.precursor_mz_, seq.getMZ(1))
      }
      TEST_EQUAL(masks.size(), fi.getPeptides().size())
    }
  }
}
END_SECTION

START_SECTION(([EXTRA] the default isotope error range covers precursors selected at the first and second 13C peak))
{
  // The query matches observed mass + isotope_error * C13C12: the default [-2, 0] finds a peptide whose precursor was
  // selected one or two 13C spacings above the monoisotopic peak, not one below it.
  FragmentIndex fi;
  TEST_EQUAL(static_cast<int>(fi.getParameters().getValue("precursor:isotope_error_min")), -2)
  TEST_EQUAL(static_cast<int>(fi.getParameters().getValue("precursor:isotope_error_max")), 0)
  const vector<FASTAFile::FASTAEntry> db {{"p", "p", "EVAEAATGEDASSPPPK"}};
  Param p = fi.getParameters();
  p.setValue("enzyme", "no cleavage");
  p.setValue("modifications:fixed", StringList {});
  p.setValue("modifications:variable", StringList {});
  p.setValue("fragment:min_mz", 0);
  fi.setParameters(p);
  fi.build(db);
  const AASequence peptide = AASequence::fromString("EVAEAATGEDASSPPPK");
  PeakSpectrum ions;
  TheoreticalSpectrumGenerator().getSpectrum(ions, peptide, 1, 1);
  for (int observed_minus_theoretical = -1; observed_minus_theoretical <= 2; ++observed_minus_theoretical)
  {
    MSSpectrum spectrum;
    for (const auto& ion : ions) { spectrum.push_back(ion); }
    spectrum.setMSLevel(2);
    Precursor precursor;
    precursor.setCharge(2);
    precursor.setMZ(peptide.getMZ(2) + observed_minus_theoretical * Constants::C13C12_MASSDIFF_U / 2);
    spectrum.setPrecursors({precursor});
    FragmentIndex::SpectrumMatchesTopN sms;
    fi.querySpectrum(spectrum, sms);
    bool found = false;
    for (const auto& hit : sms.hits_)
    {
      found |= hit.precursor_charge_ == 2 && hit.isotope_error_ == -observed_minus_theoretical;
    }
    TEST_EQUAL(found, observed_minus_theoretical >= 0)
  }
}
END_SECTION

START_SECTION((static StringList shadowedVariableTerminalModifications(const StringList& fixed_modifications, const StringList& variable_modifications)))
{
  // A terminus carries one modification: a variable terminal modification is not applied where a fixed one sits,
  // also one with a residue preference (Gln->pyro-Glu (N-term Q)), which AASequence stores on the terminus too.
  const StringList variable = {"Acetyl (Protein N-term)", "Oxidation (M)", "Gln->pyro-Glu (N-term Q)", "Amidated (C-term)"};
  TEST_EQUAL(ListUtils::concatenate(FragmentIndex::shadowedVariableTerminalModifications({"TMT6plex (N-term)"}, variable), ","),
             "Acetyl (Protein N-term),Gln->pyro-Glu (N-term Q)")
  TEST_EQUAL(ListUtils::concatenate(FragmentIndex::shadowedVariableTerminalModifications(
               {"Carbamidomethyl (C)", "TMT6plex (N-term)", "Amidated (C-term)"}, variable), ","),
             "Acetyl (Protein N-term),Gln->pyro-Glu (N-term Q),Amidated (C-term)")
  {
    // the index agrees: no pyro-Glu form next to the fixed TMT6plex (N-term)
    const vector<FASTAFile::FASTAEntry> q_db {{"q", "q", "QPEPTIDERQAPEPTIDEK"}};
    FragmentIndex fi;
    Param p = fi.getParameters();
    p.setValue("peptide:min_size", 5);
    p.setValue("peptide:missed_cleavages", 0);
    p.setValue("modifications:fixed", StringList {"TMT6plex (N-term)"});
    p.setValue("modifications:variable", StringList {"Gln->pyro-Glu (N-term Q)"});
    fi.setParameters(p);
    fi.build(q_db);
    TEST_EQUAL(fi.getPeptides().size(), 2)
    for (const auto& peptide : fi.getPeptides())
    {
      TEST_EQUAL(fi.reconstructModifiedSequence(peptide, q_db).getNTerminalModificationName(), "TMT6plex")
    }
  }
  TEST_EQUAL(FragmentIndex::shadowedVariableTerminalModifications({"Carbamidomethyl (C)", "TMT6plex (K)"}, variable).size(), 0)
  TEST_EQUAL(FragmentIndex::shadowedVariableTerminalModifications({"TMT6plex (N-term)"}, {}).size(), 0)

  // The index applies the excluded modification nowhere, so every peptide's precursor m/z is that of its reconstructed
  // sequence. (It used to add both terminal masses while the reconstructed sequence kept the variable one only.)
  const vector<FASTAFile::FASTAEntry> db {{"p", "p", "ACAPEPTIDEKQLGSVTAKQMNPEPTIDER"}};
  auto build = [&db](const StringList& fixed)
  {
    FragmentIndex fi;
    Param p = fi.getParameters();
    p.setValue("peptide:min_size", 5);
    p.setValue("peptide:missed_cleavages", 1);
    p.setValue("modifications:fixed", fixed);
    p.setValue("modifications:variable", StringList {"Acetyl (Protein N-term)", "Oxidation (M)"});
    fi.setParameters(p);
    fi.build(db);
    Size acetylated = 0;
    for (const auto& peptide : fi.getPeptides())
    {
      const AASequence seq = fi.reconstructModifiedSequence(peptide, db);
      TEST_REAL_SIMILAR(peptide.precursor_mz_, seq.getMZ(1))
      if (seq.getNTerminalModificationName() == "Acetyl") ++acetylated;
      if (fixed.size() > 1)
      {
        TEST_EQUAL(seq.getNTerminalModificationName(), "TMT6plex")
      }
    }
    return std::make_pair(fi.getPeptides().size(), acetylated);
  };
  const auto [n_without_fixed_nterm, acetylated_without] = build({"Carbamidomethyl (C)"});
  const auto [n_with_fixed_nterm, acetylated_with] = build({"Carbamidomethyl (C)", "TMT6plex (N-term)"});
  TEST_EQUAL(acetylated_without, 2) // ACAPEPTIDEK and ACAPEPTIDEKQLGSVTAK
  TEST_EQUAL(acetylated_with, 0)
  TEST_EQUAL(n_with_fixed_nterm, n_without_fixed_nterm - acetylated_without)
}
END_SECTION

START_SECTION((static StringList shadowedVariableResidueModifications(const StringList& fixed_modifications, const StringList& variable_modifications)))
{
  // A residue carries one modification: a variable residue modification is not applied where a fixed one sits.
  // Terminal modifications with a residue preference sit on the terminus and are applied next to it.
  const StringList variable = {"Glutathione (C)", "Oxidation (M)", "Carbamidomethyl (C)", "Ammonia-loss (N-term C)",
                               "Acetyl (Protein N-term)"};
  TEST_EQUAL(ListUtils::concatenate(FragmentIndex::shadowedVariableResidueModifications({"Carbamidomethyl (C)"}, variable), ","),
             "Glutathione (C),Carbamidomethyl (C)")
  TEST_EQUAL(ListUtils::concatenate(FragmentIndex::shadowedVariableResidueModifications(
               {"Carbamidomethyl (C)", "TMT6plex (N-term)", "Oxidation (M)"}, variable), ","),
             "Glutathione (C),Oxidation (M),Carbamidomethyl (C)")
  TEST_EQUAL(FragmentIndex::shadowedVariableResidueModifications({"TMT6plex (N-term)"}, variable).size(), 0)
  TEST_EQUAL(FragmentIndex::shadowedVariableResidueModifications({"Carbamidomethyl (C)"}, {"Ammonia-loss (N-term C)"}).size(), 0)
  TEST_EQUAL(FragmentIndex::shadowedVariableResidueModifications({"Carbamidomethyl (C)"}, {}).size(), 0)
  TEST_EQUAL(FragmentIndex::shadowedVariableResidueModifications({}, variable).size(), 0)

  // the index agrees: with Carbamidomethyl (C) fixed, only Oxidation (M) is applied as a residue modification
  const vector<FASTAFile::FASTAEntry> db {{"p", "p", "ACMCKGGMCPEPTIDER"}};
  FragmentIndex fi;
  Param p = fi.getParameters();
  p.setValue("peptide:min_size", 5);
  p.setValue("modifications:fixed", StringList {"Carbamidomethyl (C)"});
  p.setValue("modifications:variable", StringList {"Glutathione (C)", "Carbamidomethyl (C)", "Oxidation (M)"});
  fi.setParameters(p);
  fi.build(db);
  Size oxidized = 0;
  for (const auto& peptide : fi.getPeptides())
  {
    const AASequence seq = fi.reconstructModifiedSequence(peptide, db);
    for (Size i = 0; i < seq.size(); ++i)
    {
      if (seq[i].getOneLetterCode() == "C") { TEST_EQUAL(seq[i].getModificationName(), "Carbamidomethyl") }
      if (seq[i].getOneLetterCode() == "M" && seq[i].isModified()) ++oxidized;
    }
  }
  TEST_TRUE(oxidized > 0)
}
END_SECTION

START_SECTION((void getProteinOccurrences(Size peptide_idx, const std::vector<FASTAFile::FASTAEntry>& fasta_entries, std::vector<std::pair<UInt32, UInt32>>& occurrences) const))
{
  // Every entry lists the spans of the digest with its residues (each once), with and without deduplication, which
  // records the removed occurrences for this. Proteins repeat peptides in every protein-terminal context.
  const vector<string> blocks = {"MPEPCIDEMK", "QPEPTIDEMR", "AMDEQK", "MSTQMPEPK", "GGQMSTMK", "CMQEDK", "QQMMCR", "PEPTIDEK"};
  std::mt19937 rng(23);
  vector<FASTAFile::FASTAEntry> db;
  for (int i = 0; i < 40; ++i)
  {
    string sequence = (i % 3 == 0) ? "M" : "";
    const int n_blocks = 1 + static_cast<int>(rng() % 4);
    for (int b = 0; b < n_blocks; ++b) sequence += blocks[rng() % blocks.size()];
    db.push_back({(i % 2 == 0 ? "P" : "DECOY_P") + std::to_string(i), "", sequence});
  }
  struct Config { vector<string> fixed, variable; };
  const vector<Config> configs = {
    {{}, {}},
    {{"Carbamidomethyl (C)"}, {"Oxidation (M)"}},
    {{"Carbamidomethyl (C)"}, {"Oxidation (M)", "Acetyl (N-term)"}},
    {{"Carbamidomethyl (C)", "TMT6plex (N-term)", "TMT6plex (K)"}, {"Oxidation (M)", "Gln->pyro-Glu (N-term Q)"}},
    {{"Carbamidomethyl (C)"}, {"Carbamidomethyl (C)", "Oxidation (M)"}}}; // fixed and variable: deduplicated as strings
  using Occurrences = vector<pair<UInt32, UInt32>>;
  Size checked = 0, mismatches = 0, repeated = 0, removed = 0;
  // Entries with the mass, residues and modification slots of the entry before them (the entries of one mass are
  // neighbours): with peptide:deduplicate there are none, which is why getProteinOccurrences() then looks at no other entry
  Size twins = 0, twins_deduplicated = 0;
  for (const Config& config : configs)
  {
    for (const string clip : {"false", "true"})
    {
      for (const int max_mods : {1, 2})
      {
        FragmentIndex_test fi;
        Param p = fi.getParameters();
        p.setValue("decoys", "false");
        p.setValue("peptide:min_size", 5);
        p.setValue("peptide:missed_cleavages", 2);
        p.setValue("peptide:clip_nterm_methionine", clip);
        p.setValue("modifications:fixed", config.fixed);
        p.setValue("modifications:variable", config.variable);
        p.setValue("modifications:variable_max_per_peptide", max_mods);
        p.setValue("peptide:deduplicate", "false");
        fi.setParameters(p);
        fi.build(db);
        TEST_TRUE(fi.hasProteinOccurrences(db))
        // the spans of every residue sequence, from all entries
        map<string, set<pair<UInt32, UInt32>>> expected;
        const auto residues = [&db](const FragmentIndex::Peptide& peptide)
        {
          return db[peptide.protein_idx].sequence.substr(peptide.sequence_.first, peptide.sequence_.second);
        };
        for (const auto& peptide : fi.getPeptides())
        {
          expected[residues(peptide)].insert({peptide.protein_idx, peptide.sequence_.first});
        }
        const Size all_entries = fi.getPeptides().size();
        // without deduplication, and with all, some and no repeated spans collapsed before their entries are generated
        for (const auto& [deduplicate, min_subsets] : vector<pair<string, Size>>{{"false", 16}, {"true", 0}, {"true", 3}, {"true", 1000}})
        {
          p.setValue("peptide:deduplicate", deduplicate);
          fi.setParameters(p);
          fi.setSpanCollapseMinSubsets(min_subsets);
          fi.build(db);
          TEST_TRUE(fi.hasProteinOccurrences(db))
          removed += all_entries - fi.getPeptides().size();
          {
            const auto& entries = fi.getPeptides();
            for (Size i = 0; i < entries.size(); ++i)
            {
              for (Size j = i; j-- > 0 && entries[j].precursor_mz_ == entries[i].precursor_mz_;)
              {
                if (entries[j].mod_bitmask_ == entries[i].mod_bitmask_ && residues(entries[j]) == residues(entries[i]))
                {
                  ++(deduplicate == "true" ? twins_deduplicated : twins);
                  break;
                }
              }
            }
          }
          for (Size i = 0; i < fi.getPeptides().size(); ++i)
          {
            Occurrences occurrences;
            fi.getProteinOccurrences(i, db, occurrences);
            const set<pair<UInt32, UInt32>> observed(occurrences.begin(), occurrences.end());
            repeated += occurrences.size() - observed.size();
            mismatches += (observed == expected[residues(fi.getPeptides()[i])]) ? 0 : 1;
            ++checked;
          }
        }
      }
    }
  }
  TEST_TRUE(checked > 1000)
  TEST_EQUAL(mismatches, 0)
  TEST_EQUAL(repeated, 0)
  TEST_TRUE(removed > 0)
  TEST_TRUE(twins > 0)
  TEST_EQUAL(twins_deduplicated, 0)
}
END_SECTION

START_SECTION((bool hasProteinOccurrences(const std::vector<FASTAFile::FASTAEntry>& fasta_entries) const))
{
  const vector<FASTAFile::FASTAEntry> db = {{"P1", "", "MPEPCIDEMKAMDEQK"}, {"P2", "", "GGQMSTMKPEPTIDEK"}};
  FragmentIndex fi;
  TEST_FALSE(fi.hasProteinOccurrences(db)) // not built
  Param p = fi.getParameters();
  p.setValue("decoys", "false");
  p.setValue("peptide:min_size", 5);
  p.setValue("modifications:fixed", vector<string> {"Carbamidomethyl (C)"});
  p.setValue("modifications:variable", vector<string> {"Oxidation (M)"});
  p.setValue("peptide:deduplicate", "true");
  fi.setParameters(p);
  fi.build(db);
  TEST_TRUE(fi.hasProteinOccurrences(db))
  TEST_TRUE(fi.isBuiltFrom(db))
  vector<FASTAFile::FASTAEntry> other = db;
  other[1].sequence += "R";
  TEST_FALSE(fi.hasProteinOccurrences(other)) // not built from these entries
  TEST_FALSE(fi.isBuiltFrom(other))
  other = db;
  other.pop_back();
  TEST_FALSE(fi.hasProteinOccurrences(other))
  fi.clear();
  TEST_FALSE(fi.hasProteinOccurrences(db))
  // protein-terminal modifications: the entries of a span depend on where it lies in its protein (variable ones; a
  // fixed one is rejected, checkFixedModifications())
  for (const string variable : {"Acetyl (Protein N-term)", "Amidated (Protein C-term)"})
  {
    p.setValue("modifications:fixed", vector<string> {});
    p.setValue("modifications:variable", vector<string> {variable});
    fi.setParameters(p);
    fi.build(db);
    TEST_FALSE(fi.hasProteinOccurrences(db))
    TEST_TRUE(fi.isBuiltFrom(db)) // (its entries are spans of the database)
  }
  p.setValue("modifications:fixed", vector<string> {"Acetyl (Protein N-term)"});
  p.setValue("modifications:variable", vector<string> {});
  TEST_EXCEPTION(Exception::InvalidParameter, fi.setParameters(p))
  // Peptide-mass mode: the entries are mother peptides
  p.setValue("modifications:fixed", vector<string> {});
  p.setValue("modifications:variable", vector<string> {});
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("low_memory", "true");
  fi.setParameters(p);
  fi.build(db);
  TEST_TRUE(fi.isPeptideMassMode())
  TEST_FALSE(fi.hasProteinOccurrences(db))
  TEST_FALSE(fi.isBuiltFrom(db))
}
END_SECTION

START_SECTION((void build(const std::vector<FASTAFile::FASTAEntry>& fasta_entries, const std::function<const MSExperiment*(Size)>& searched_spectra, const Tolerances* reach = nullptr)))
{
  // The index built for some spectra keeps only the peptides in their precursor windows, in their order: these
  // spectra get the same candidates (peptides, matched peaks, charges, isotope errors) as from the full index.
  const std::vector<FASTAFile::FASTAEntry> entries{
    {"L0", "L0", "MAGDEFHILNPKSAMPLEPEPTIDERWYVTSNMLIHGFEDCAKLLIGHTDFEK"},
    {"L1", "L1", "GASTCVLIMPFWKANOTHERLONGERSEQRHKDENQSTGAVLKMEDITATESK"},
    {"L2", "L2", "PQSTVWYACDEFGHILMNKMKVLAGDESTPNQRIHFYWCAETKAAGVHELPR"}};
  auto configure = [](FragmentIndex& fi, double precursor_tolerance_ppm)
  {
    Param p = fi.getParameters();
    p.setValue("precursor:mass_tolerance_lower", precursor_tolerance_ppm);
    p.setValue("precursor:mass_tolerance_upper", precursor_tolerance_ppm);
    p.setValue("precursor:mass_tolerance_unit", "ppm");
    p.setValue("fragment:mass_tolerance", 20.0);
    p.setValue("fragment:mass_tolerance_unit", "ppm");
    p.setValue("precursor:isotope_error_min", -1);
    p.setValue("precursor:isotope_error_max", 1);
    p.setValue("precursor:min_charge", 1);
    p.setValue("precursor:max_charge", 3);
    p.setValue("peptide:min_size", 6);
    p.setValue("peptide:missed_cleavages", 2);
    p.setValue("fragment:min_matched_ions", 1);
    fi.setParameters(p);
  };
  auto make_spectrum = [](const std::string& seq, Int charge, Int ms_level)
  {
    TheoreticalSpectrumGenerator tsg;
    const AASequence target = AASequence::fromString(seq);
    MSSpectrum spec;
    tsg.getSpectrum(spec, target, 1, 1);
    spec.sortByPosition();
    Precursor prec;
    prec.setMZ(target.getMZ(2)); // doubly charged precursor; the charge itself may be unknown (0)
    prec.setCharge(charge);
    spec.setPrecursors({prec}); // replaces the one TheoreticalSpectrumGenerator sets
    spec.setMSLevel(ms_level);
    return spec;
  };
  MSExperiment spectra;
  spectra.addSpectrum(make_spectrum("SAMPLEPEPTIDER", 2, 2));
  spectra.addSpectrum(make_spectrum("VLAGDESTPNQR", 0, 2));    // all charges are tried
  spectra.addSpectrum(make_spectrum("ANOTHERLONGERSEQR", 2, 1)); // MS1: not searched

  FragmentIndex full;
  configure(full, 20.0);
  full.build(entries);

  FragmentIndex restricted;
  configure(restricted, 20.0);
  Size calls = 0;
  Size peptides_reported = 0;
  restricted.build(entries, [&](Size peptides) { ++calls; peptides_reported = peptides; return &spectra; });
  TEST_EQUAL(peptides_reported, full.getPeptides().size())
  TEST_EQUAL(calls, 1)
  TEST_EQUAL(restricted.isBuild(), true)
  TEST_EQUAL(restricted.getPeptides().size() < full.getPeptides().size(), true)
  TEST_EQUAL(restricted.getPeptides().empty(), false)
  TEST_EQUAL(restricted.getNumFragments() < full.getNumFragments(), true)

  auto same_peptide = [](const FragmentIndex::Peptide& a, const FragmentIndex::Peptide& b)
  {
    return a.protein_idx == b.protein_idx && a.mod_bitmask_ == b.mod_bitmask_ && a.sequence_ == b.sequence_
           && a.precursor_mz_ == b.precursor_mz_;
  };
  // the kept peptides are a subsequence of the full index' peptides
  Size next = 0;
  for (const auto& peptide : restricted.getPeptides())
  {
    while (next < full.getPeptides().size() && !same_peptide(full.getPeptides()[next], peptide)) { ++next; }
    TEST_EQUAL(next < full.getPeptides().size(), true)
    ++next;
  }
  for (Size i = 0; i < 2; ++i)
  {
    FragmentIndex::SpectrumMatchesTopN from_full, from_restricted;
    full.querySpectrum(spectra[i], from_full);
    restricted.querySpectrum(spectra[i], from_restricted);
    TEST_EQUAL(from_full.hits_.empty(), false)
    ABORT_IF(from_full.hits_.size() != from_restricted.hits_.size())
    for (Size k = 0; k < from_full.hits_.size(); ++k)
    {
      const auto& a = from_full.hits_[k];
      const auto& b = from_restricted.hits_[k];
      TEST_TRUE(same_peptide(full.getPeptides()[a.peptide_idx_], restricted.getPeptides()[b.peptide_idx_]))
      TEST_EQUAL(a.num_matched_, b.num_matched_)
      TEST_EQUAL(a.precursor_charge_, b.precursor_charge_)
      TEST_EQUAL(a.isotope_error_, b.isotope_error_)
    }
  }

  // reach: the windows of the restriction, for queries with wider tolerances than those of the parameters. Twice a window
  // of 600 ppm passes the limit of a closed search (1000 ppm), but the parameters alone decide whether the search is open:
  // the index is restricted, to the peptides in the wider windows. Of SAMPLEPEPTIDER's precursor (1584.8 Da, +/- 0.95 Da
  // and +/- 1.90 Da): N for D is 0.98 Da lighter, N for D and Q for E 1.97 Da.
  {
    const std::vector<FASTAFile::FASTAEntry> close{
      {"C0", "C0", "MAGDEFHILNPKSAMPLEPEPTIDERWYVTSNMLIHGFEDCAKLLIGHTDFEK"},
      {"C1", "C1", "GASTCVLIMPFWKSAMPLEPEPTINERHKDENQSTGAVLKMEDITATESK"},
      {"C2", "C2", "PQSTVWYACDEFGHILMNKSAMPLEPQPTINERAAGVHELPR"}};
    MSExperiment one;
    one.addSpectrum(make_spectrum("SAMPLEPEPTIDER", 2, 2));
    const auto configure_closed = [&configure](FragmentIndex& fi)
    {
      configure(fi, 600.0);
      Param p = fi.getParameters();
      p.setValue("precursor:isotope_error_min", 0);
      p.setValue("precursor:isotope_error_max", 0);
      p.setValue("peptide:missed_cleavages", 0);
      fi.setParameters(p);
    };
    const auto holds = [&close](FragmentIndex& fi, const std::string& sequence)
    {
      for (const FragmentIndex::Peptide& peptide : fi.getPeptides())
      {
        if (fi.reconstructModifiedSequence(peptide, close).toUnmodifiedString() == sequence) return true;
      }
      return false;
    };
    FragmentIndex all, narrow, wide;
    configure_closed(all);
    configure_closed(narrow);
    configure_closed(wide);
    all.build(close);
    calls = 0;
    const FragmentIndex::Tolerances reach{1200.0, 1200.0, 20.0f};
    narrow.build(close, [&](Size) { ++calls; return &one; });
    wide.build(close, [&](Size) { ++calls; return &one; }, &reach);
    TEST_EQUAL(calls, 2) // (both restricted)
    for (const std::string sequence : {"SAMPLEPEPTIDER", "SAMPLEPEPTINER", "SAMPLEPQPTINER"}) { TEST_EQUAL(holds(all, sequence), true) }
    TEST_EQUAL(holds(narrow, "SAMPLEPEPTIDER"), true)
    TEST_EQUAL(holds(narrow, "SAMPLEPEPTINER"), false)
    TEST_EQUAL(holds(wide, "SAMPLEPEPTIDER"), true)
    TEST_EQUAL(holds(wide, "SAMPLEPEPTINER"), true)
    TEST_EQUAL(holds(wide, "SAMPLEPQPTINER"), false)
    TEST_EQUAL(wide.getPeptides().size() < all.getPeptides().size(), true)
    // a query with the tolerances of the reach gets the candidates of the full index
    FragmentIndex::SpectrumMatchesTopN from_all, from_wide;
    all.querySpectrum(one[0], close, from_all, false, &reach);
    wide.querySpectrum(one[0], close, from_wide, false, &reach);
    TEST_EQUAL(from_all.hits_.size() >= 2, true) // (the peptide and the one 0.98 Da lighter)
    ABORT_IF(from_all.hits_.size() != from_wide.hits_.size())
    for (Size k = 0; k < from_all.hits_.size(); ++k)
    {
      TEST_TRUE(same_peptide(all.getPeptides()[from_all.hits_[k].peptide_idx_], wide.getPeptides()[from_wide.hits_[k].peptide_idx_]))
      TEST_EQUAL(from_all.hits_[k].num_matched_, from_wide.hits_[k].num_matched_)
    }
  }

  // no spectra (nullptr), no callback, and open search: the full index
  FragmentIndex unrestricted;
  configure(unrestricted, 20.0);
  unrestricted.build(entries, [](Size) -> const MSExperiment* { return nullptr; });
  TEST_EQUAL(unrestricted.getPeptides().size(), full.getPeptides().size())
  unrestricted.build(entries, {});
  TEST_EQUAL(unrestricted.getPeptides().size(), full.getPeptides().size())
  FragmentIndex open_full, open_restricted;
  configure(open_full, 5000.0);
  configure(open_restricted, 5000.0);
  open_full.build(entries);
  calls = 0;
  open_restricted.build(entries, [&spectra, &calls](Size) { ++calls; return &spectra; });
  TEST_EQUAL(calls, 0)
  TEST_EQUAL(open_restricted.getPeptides().size(), open_full.getPeptides().size())

  // peptide:deduplicate by strings (a modification configured fixed and variable: equal renderings, different precursor
  // m/z) keeps the first entry of a peptidoform among all of its entries, before the index is restricted: a spectrum at
  // the mass of a removed entry gets no candidate from it. The occurrences removed from a kept entry follow it.
  const std::vector<FASTAFile::FASTAEntry> repeats{
    {"R0", "R0", "MAGDEFHILNPKSAMPLECPEPTIDERWYVTSNMLIHGFEDCAKLLIGHTDFEK"},
    {"R1", "R1", "GASTCVLIMPFWKSAMPLECPEPTIDERHKDENQSTGAVLKMEDITATESK"},
    {"R2", "R2", "PQSTVWYACDEFGHILMNKSAMPLECPEPTIDERVLAGDESTPNQRAAGVHELPR"}};
  auto configure_by_string = [&configure](FragmentIndex& fi)
  {
    configure(fi, 20.0);
    Param p = fi.getParameters();
    p.setValue("modifications:fixed", std::vector<std::string>{"Carbamidomethyl (C)"});
    p.setValue("modifications:variable", std::vector<std::string>{"Carbamidomethyl (C)", "Oxidation (M)"});
    p.setValue("peptide:deduplicate", "true");
    fi.setParameters(p);
  };
  FragmentIndex by_string_full;
  configure_by_string(by_string_full);
  by_string_full.build(repeats);
  TEST_EQUAL(by_string_full.getRemovedOccurrences().empty(), false)
  auto with_precursor = [](const std::string& seq, double extra_mass)
  {
    TheoreticalSpectrumGenerator tsg;
    const AASequence target = AASequence::fromString(seq);
    MSSpectrum spec;
    tsg.getSpectrum(spec, target, 1, 1);
    spec.sortByPosition();
    Precursor prec;
    prec.setMZ((target.getMonoWeight() + extra_mass + 2 * Constants::PROTON_MASS_U) / 2.0);
    prec.setCharge(2);
    spec.setPrecursors({prec});
    spec.setMSLevel(2);
    return spec;
  };
  const double carbamidomethyl = ModificationsDB::getInstance()->getModification("Carbamidomethyl (C)")->getDiffMonoMass();
  MSExperiment at_fixed, at_both;
  at_fixed.addSpectrum(with_precursor("SAMPLEC(Carbamidomethyl)PEPTIDER", 0.0));
  at_fixed.addSpectrum(with_precursor("VLAGDESTPNQR", 0.0));
  at_both.addSpectrum(with_precursor("SAMPLEC(Carbamidomethyl)PEPTIDER", carbamidomethyl)); // fixed and variable
  for (const MSExperiment* searched : {&at_fixed, &at_both})
  {
    FragmentIndex by_string_restricted;
    configure_by_string(by_string_restricted);
    by_string_restricted.build(repeats, [searched](Size) { return searched; });
    const auto& full_peptides = by_string_full.getPeptides();
    const auto& kept_peptides = by_string_restricted.getPeptides();
    TEST_EQUAL(kept_peptides.size() < full_peptides.size(), true)
    // index in the restricted index of every peptide of the full one (or -1)
    std::vector<SignedSize> new_index(full_peptides.size(), -1);
    Size at = 0;
    for (Size k = 0; k < kept_peptides.size(); ++k)
    {
      while (at < full_peptides.size() && !same_peptide(full_peptides[at], kept_peptides[k])) { ++at; }
      ABORT_IF(at == full_peptides.size())
      new_index[at++] = static_cast<SignedSize>(k);
    }
    std::vector<std::tuple<SignedSize, UInt32, uint16_t>> expected_occurrences, kept_occurrences;
    for (const auto& occurrence : by_string_full.getRemovedOccurrences())
    {
      if (new_index[occurrence.peptide_idx] >= 0)
      {
        expected_occurrences.emplace_back(new_index[occurrence.peptide_idx], occurrence.protein_idx, occurrence.start);
      }
    }
    for (const auto& occurrence : by_string_restricted.getRemovedOccurrences())
    {
      kept_occurrences.emplace_back(static_cast<SignedSize>(occurrence.peptide_idx), occurrence.protein_idx, occurrence.start);
    }
    TEST_TRUE(kept_occurrences == expected_occurrences)
    for (const MSSpectrum& spectrum : *searched)
    {
      FragmentIndex::SpectrumMatchesTopN from_full, from_restricted;
      by_string_full.querySpectrum(spectrum, from_full);
      by_string_restricted.querySpectrum(spectrum, from_restricted);
      ABORT_IF(from_full.hits_.size() != from_restricted.hits_.size())
      for (Size k = 0; k < from_full.hits_.size(); ++k)
      {
        TEST_TRUE(same_peptide(full_peptides[from_full.hits_[k].peptide_idx_], kept_peptides[from_restricted.hits_[k].peptide_idx_]))
        TEST_EQUAL(from_full.hits_[k].num_matched_, from_restricted.hits_[k].num_matched_)
      }
    }
  }
}
END_SECTION

START_SECTION(([EXTRA] the indexed precursor mass of every entry is the mass of its reconstructed sequence))
{
  // The index adds the mass of every active slot; reconstructModifiedSequence() sets the modifications. Both must
  // agree, also where a variable modification meets a fixed one on the same residue (it is not applied there, as in
  // ModifiedPeptideGenerator) and for residue-specific terminal modifications (terminal slots, set as terminal
  // modifications: a residue slot made AASequence::setModification() fail on a modification with N-term specificity).
  const vector<FASTAFile::FASTAEntry> db{
    {"P1", "", "MQPEPTIDERACPEPTIDERKQCMSTQMPEPK"},
    {"P2", "", "ACPEPTIDERQQMMCRPEPTIDEKMACDEFGHIK"},
    {"P3", "", "QPEPTIDERGGQMSTMKCMQEDK"}};
  struct Config { vector<string> fixed, variable; };
  const vector<Config> configs = {
    {{"Carbamidomethyl (C)"}, {"Carbamidomethyl (C)", "Oxidation (M)"}},                    // fixed and variable on one residue
    {{"Carbamidomethyl (C)"}, {"Oxidation (M)", "Gln->pyro-Glu (N-term Q)"}},               // residue-specific N-terminal
    {{"Carbamidomethyl (C)"}, {"Pyro-carbamidomethyl (N-term C)", "Oxidation (M)"}},        // terminal on a residue with a fixed one
    {{"Carbamidomethyl (C)", "Acetyl (N-term)"}, {"Gln->pyro-Glu (N-term Q)", "Oxidation (M)"}}, // fixed terminal shadows it
    {{}, {"Gln->pyro-Glu (N-term Q)", "Acetyl (N-term)", "Amidated (C-term)", "Oxidation (M)"}}}; // two N-terminal candidates
  Size checked = 0, terminal = 0;
  for (const Config& config : configs)
  {
    for (const string specificity : {"full", "none"})
    {
      FragmentIndex fi;
      Param p = fi.getParameters();
      p.setValue("decoys", "false");
      p.setValue("peptide:min_size", 5);
      p.setValue("peptide:max_size", 12);
      p.setValue("peptide:missed_cleavages", 1);
      p.setValue("peptide:enzyme_specificity", specificity);
      p.setValue("modifications:fixed", config.fixed);
      p.setValue("modifications:variable", config.variable);
      p.setValue("modifications:variable_max_per_peptide", 2);
      fi.setParameters(p);
      fi.build(db);
      set<string> rendered;
      for (const auto& peptide : fi.getPeptides())
      {
        const AASequence seq = fi.reconstructModifiedSequence(peptide, db);
        const double expected_mh = seq.getMonoWeight() + Constants::PROTON_MASS_U;
        TOLERANCE_ABSOLUTE(2e-3)
        TEST_REAL_SIMILAR(static_cast<double>(peptide.precursor_mz_), expected_mh)
        // a variable modification never sits on a residue next to the fixed one it would replace
        for (Size i = 0; i < seq.size(); ++i)
        {
          if (seq[i].isModified())
          {
            TEST_EQUAL(seq[i].getModification()->getTermSpecificity() == ResidueModification::ANYWHERE, true)
          }
        }
        if (seq.hasNTerminalModification() && seq.getNTerminalModification()->getOrigin() != 'X') ++terminal;
        // and the same peptidoform is indexed once per occurrence (no twin of a fixed modification)
        rendered.insert(seq.toString() + "@" + std::to_string(peptide.protein_idx) + ":" + std::to_string(peptide.sequence_.first));
        ++checked;
      }
      TEST_EQUAL(rendered.size(), fi.getPeptides().size())
    }
  }
  TEST_TRUE(checked > 100)
  TEST_TRUE(terminal > 0) // Gln->pyro-Glu / Pyro-carbamidomethyl were applied as N-terminal modifications
}
END_SECTION

START_SECTION(([EXTRA] a residue-specific terminal variable modification is found and reconstructed as a terminal modification))
{
  // The spectrum of .(Gln->pyro-Glu)QPEPTIDER against QPEPTIDER with the variable modification: the candidate is
  // reconstructed with the N-terminal modification (a residue modification with N-term specificity aborted
  // ResidueDB::getModifiedResidue's precondition).
  const vector<FASTAFile::FASTAEntry> db{{"P1", "", "QPEPTIDER"}, {"P2", "", "KPEPTIDEK"}};
  const AASequence target = AASequence::fromString(".(Gln->pyro-Glu)QPEPTIDER");
  TheoreticalSpectrumGenerator tsg;
  PeakSpectrum spectrum;
  tsg.getSpectrum(spectrum, target, 1, 1);
  Precursor precursor;
  precursor.setMZ(target.getMZ(2));
  precursor.setCharge(2);
  spectrum.setPrecursors({precursor});
  spectrum.setMSLevel(2);

  FragmentIndex fi;
  Param p = fi.getParameters();
  p.setValue("decoys", "false");
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 5);
  p.setValue("peptide:max_size", 12);
  p.setValue("precursor:mass_tolerance_lower", 10.0);
  p.setValue("precursor:mass_tolerance_upper", 10.0);
  p.setValue("precursor:mass_tolerance_unit", "ppm");
  p.setValue("precursor:isotope_error_min", 0);
  p.setValue("precursor:isotope_error_max", 0);
  p.setValue("fragment:mass_tolerance", 20.0);
  p.setValue("fragment:mass_tolerance_unit", "ppm");
  p.setValue("fragment:min_matched_ions", 3);
  p.setValue("modifications:fixed", vector<string>{});
  p.setValue("modifications:variable", vector<string>{"Gln->pyro-Glu (N-term Q)"});
  fi.setParameters(p);
  fi.build(db);
  FragmentIndex::SpectrumMatchesTopN sms;
  fi.querySpectrum(spectrum, db, sms);
  bool found = false;
  for (const auto& hit : sms.hits_)
  {
    const AASequence seq = fi.reconstructModifiedSequence(fi.getPeptides()[hit.peptide_idx_], db);
    if (seq == target)
    {
      found = true;
      TEST_EQUAL(seq.hasNTerminalModification(), true)
      TEST_EQUAL(seq[0].isModified(), false)
    }
  }
  TEST_EQUAL(found, true)
}
END_SECTION

START_SECTION(([EXTRA] Peptide-mass mode: enumerates nonempty modification subsets whose mass shifts cancel))
{
  // AN(Deamidated)PEPTIDER.(Amidated): +0.984016 and -0.984016 Da sum to zero. A Σ = 0 hit used to pass through
  // as the unmodified realization only, so the modified candidate was never produced (conventional indexing
  // finds it).
  const vector<FASTAFile::FASTAEntry> db{{"P1", "", "AKANPEPTIDERHILNPQSTV"}};
  const AASequence target = AASequence::fromString("AN(Deamidated)PEPTIDER.(Amidated)");
  TheoreticalSpectrumGenerator tsg;
  PeakSpectrum spectrum;
  tsg.getSpectrum(spectrum, target, 1, 1);
  Precursor precursor;
  precursor.setMZ(target.getMZ(2));
  precursor.setCharge(2);
  spectrum.setPrecursors({precursor});
  spectrum.setMSLevel(2);
  const double target_mh_plus = target.getMonoWeight() + Constants::PROTON_MASS_U;

  for (const string low_memory : {"false", "true"})
  {
    FragmentIndex fi;
    Param p = fi.getParameters();
    p.setValue("decoys", "false");
    p.setValue("peptide:enzyme_specificity", "none");
    p.setValue("peptide:min_size", 8);
    p.setValue("peptide:max_size", 12);
    p.setValue("peptide:min_mass", 0);
    p.setValue("peptide:max_mass", 50000);
    p.setValue("precursor:mass_tolerance_lower", 10.0);
    p.setValue("precursor:mass_tolerance_upper", 10.0);
    p.setValue("precursor:mass_tolerance_unit", "ppm");
    p.setValue("precursor:isotope_error_min", 0);
    p.setValue("precursor:isotope_error_max", 0);
    p.setValue("fragment:mass_tolerance", 20.0);
    p.setValue("fragment:mass_tolerance_unit", "ppm");
    // the test is about the subset enumeration, not the matched-ion gate
    p.setValue("fragment:min_matched_ions", 1);
    p.setValue("modifications:fixed", vector<string>{});
    p.setValue("modifications:variable", vector<string>{"Deamidated (N)", "Amidated (C-term)"});
    p.setValue("modifications:variable_max_per_peptide", 2);
    p.setValue("low_memory", low_memory);
    fi.setParameters(p);
    fi.build(db);
    TEST_EQUAL(fi.isPeptideMassMode(), low_memory == "true")
    FragmentIndex::SpectrumMatchesTopN sms;
    fi.querySpectrum(spectrum, db, sms);
    bool found = false;
    for (const auto& hit : sms.hits_)
    {
      const FragmentIndex::Peptide& entry = fi.getPeptides()[hit.peptide_idx_];
      AASequence seq;
      if (fi.isPeptideMassMode())
      {
        const int realized = fi.realizePrefixLength(entry, db, target_mh_plus - hit.sigma_delta_, 10.0, 10.0, true);
        if (realized < 0) continue;
        seq = fi.reconstructRealizedSubSequence(entry, db, static_cast<size_t>(realized), hit.subset_bitmask_);
      }
      else
      {
        seq = fi.reconstructModifiedSequence(entry, db);
      }
      found |= (seq == target);
    }
    TEST_EQUAL(found, true)
  }
}
END_SECTION

// RT-03: a fragment matches a peak iff lo <= fragment m/z <= hi, where lo = mz - tol and hi = mz + tol are
// computed in float: the same bounds that select the buckets. The two peaks are those named in the commit
// message of the fix (velos_5000_R2 scan 25808, lumos_tmt_5066 scan 56001), with a tolerance of 0.5 Da. All
// float values below were derived by hand (IEEE-754 single precision, round to nearest), independently of the
// code under test, and are given as bit patterns:
//   peak A 511.830292 = 0x43FFEA47:  lo = 511.330292 = 0x43FFAA47,  hi = 512.330322 = 0x44001524
//   peak B 1024.05737 = 0x448001D6:  lo = 1023.55737 = 0x447FE3AC,  hi = 1024.55737 = 0x448011D6
// The former test (mz >= f - tol && mz <= f + tol) missed f = hi(A), as 512.330322 - 0.5 = 511.830322 > mz, and
// accepted f = lo(B) - 1 ulp = 1023.55731, as 1023.55731 + 0.5 rounds to 1024.05737, whenever the bucket holding
// it was visited. The expectations must hold for every bucket layout of the same fragments.
START_SECTION(([EXTRA] query() matches the fragments on the bounds of a tolerance window, for every bucket layout))
{
  const auto f32 = [](uint32_t bits) { return std::bit_cast<float>(bits); };
  const float peak_a = f32(0x43FFEA47u);
  const float peak_b = f32(0x448001D6u);
  const float tol = 0.5f;
  TEST_EQUAL(std::bit_cast<uint32_t>(peak_a - tol), 0x43FFAA47u)
  TEST_EQUAL(std::bit_cast<uint32_t>(peak_a + tol), 0x44001524u)
  TEST_EQUAL(std::bit_cast<uint32_t>(peak_b - tol), 0x447FE3ACu)
  TEST_EQUAL(std::bit_cast<uint32_t>(peak_b + tol), 0x448011D6u)

  // {peptide index, fragment m/z}. Peptide 11 repeats hi(A), so that some layouts cut a bucket between equal m/z.
  const std::vector<std::pair<UInt32, float>> fragments {
    {0, f32(0x43FFAA46u)},  // lo(A) - 1 ulp   511.330261  no match
    {1, f32(0x43FFAA47u)},  // lo(A)           511.330292  A
    {2, peak_a},            // peak A itself   511.830292  A
    {3, f32(0x44001523u)},  // hi(A) - 1 ulp   512.330261  A
    {4, f32(0x44001524u)},  // hi(A)           512.330322  A (missed by the former test)
    {5, f32(0x44001525u)},  // hi(A) + 1 ulp   512.330383  no match
    {6, f32(0x447FE3ABu)},  // lo(B) - 1 ulp   1023.55731  no match (accepted by the former test)
    {7, f32(0x447FE3ACu)},  // lo(B)           1023.55737  B
    {8, peak_b},            // peak B itself   1024.05737  B
    {9, f32(0x448011D6u)},  // hi(B)           1024.55737  B
    {10, f32(0x448011D7u)}, // hi(B) + 1 ulp   1024.55750  no match
    {11, f32(0x44001524u)}  // hi(A) again     512.330322  A (missed by the former test)
  };
  const std::pair<size_t, size_t> all_peptides {0, fragments.size()};

  FragmentIndex_test fi;
  Param p = fi.getParameters();
  p.setValue("fragment:mass_tolerance", 0.5);
  p.setValue("fragment:mass_tolerance_unit", "Da");
  fi.setParameters(p);

  // the peptide indices of the matched fragments, ascending
  const auto matched = [&fi, &all_peptides](float mz)
  {
    std::vector<UInt32> peptides;
    for (const auto& hit : fi.query(Peak1D(mz, 1.0f), all_peptides, 1)) peptides.push_back(hit.peptide_idx);
    std::sort(peptides.begin(), peptides.end());
    std::string result;
    for (const UInt32 peptide : peptides) result += (result.empty() ? "" : ",") + std::to_string(peptide);
    return result;
  };

  // bucket sizes 1 (every fragment a bucket of its own, each one on a bucket boundary) to 12 (a single bucket)
  for (size_t bucketsize = 1; bucketsize <= fragments.size(); ++bucketsize)
  {
    fi.installFragments(fragments, bucketsize);
    TEST_EQUAL(matched(peak_a), "1,2,3,4,11")
    TEST_EQUAL(matched(peak_b), "7,8,9")
  }
}
END_SECTION

// queryPeaks() counts in one byte and counts again with 32 bits if a counter wraps
START_SECTION(([EXTRA] querySpectrum() counts more than 255 matches of a candidate))
{
  const std::vector<FASTAFile::FASTAEntry> entries {{"test1", "test1", "PEPTIDEAAGK"}};
  FragmentIndex_test fi;
  Param p = fi.getParameters();
  p.setValue("precursor:min_charge", 1);
  p.setValue("peptide:min_size", 7);
  p.setValue("fragment:min_mz", 0);
  p.setValue("fragment:mass_tolerance", 0.5);
  p.setValue("fragment:mass_tolerance_unit", "Da");
  p.setValue("modifications:variable", std::vector<std::string> {});
  p.setValue("modifications:fixed", std::vector<std::string> {});
  fi.setParameters(p);
  fi.build(entries);
  ABORT_IF(fi.getPeptides().size() != 1 || fi.getFragments().empty())
  const float fragment = fi.getFragments().back().fragment_mz_;
  for (const size_t num_peaks : {255, 256, 257, 600})
  {
    MSSpectrum spectrum;
    spectrum.setMSLevel(2);
    Precursor precursor;
    precursor.setMZ(fi.getPeptides()[0].precursor_mz_);
    precursor.setCharge(1);
    spectrum.setPrecursors({precursor});
    for (size_t k = 0; k < num_peaks; ++k) spectrum.emplace_back(fragment + 0.0001 * static_cast<double>(k), 1.0f);
    uint32_t expected = 0; // of all fragments: another one may lie within the tolerance
    for (const Peak1D& peak : spectrum)
    {
      const float mz = static_cast<float>(peak.getMZ());
      for (const auto& f : fi.getFragments()) expected += f.fragment_mz_ >= mz - 0.5f && f.fragment_mz_ <= mz + 0.5f;
    }
    FragmentIndex::SpectrumMatchesTopN sms;
    fi.querySpectrum(spectrum, entries, sms);
    ABORT_IF(sms.hits_.size() != 1)
    TEST_EQUAL(expected >= num_peaks, true)
    TEST_EQUAL(sms.hits_[0].num_matched_, expected)
  }
}
END_SECTION

// RT-03 on a built index (buckets of 4096 fragments), through query() and through querySpectrum() (queryPeaks()):
// peaks whose tolerance window starts or ends exactly on the smallest m/z of a bucket, and peaks a few ulps off
// them. query() must return, and querySpectrum() must count per candidate, exactly the fragments f with
// lo <= f <= hi (lo = mz - tol, hi = mz + tol in float). The expectation is computed by brute force over all
// fragments, without buckets.
START_SECTION(([EXTRA] fragments on bucket boundaries are matched by query() and querySpectrum() exactly within the tolerance window))
{
  const std::vector<FASTAFile::FASTAEntry> entries {
    {"test1", "test1",
     "MSDEREVAEAATGEDASSPPPKTEAASDPQHPAASEGAAAAAASPPLLRCLVLTGFGGYDKVKLQSRPAAPPAPGPGQLTLRLRACGLNFADLMARQGLYDRLPPLPVTPGMEGAGVVIAVGEGVSDRKAGDRVMVLNRSGMWQE"
     "EVTVPSVQTFLIPEAMTFEEAAALLVNYITAYMVLFDFGNLQPGHSVLVHMAAGGVGMAAVQLCRTVENVTVFGTASASKHEALKENGVTHPIDYHTTDYVDEIKKISPKGVDIVMDPLGGSDTAKGYNLLKPMGKVVTYGMANL"
     "LTGPKRNLMALARTWWNQFSVTALQLLQANRAVCGFHLGYLDGEVELVSGVVARLLALYNQGHIKPHIDSVWPFEKVADAMKQMQEKKNVGKVLLVPGPEKEN"}};

  FragmentIndex_test fi;
  Param p = fi.getParameters();
  p.setValue("precursor:min_charge", 1); // a recorded charge outside of the range is not searched
  p.setValue("peptide:enzyme_specificity", "none"); // many peptides, so that the index has many buckets
  p.setValue("peptide:min_size", 7);
  p.setValue("peptide:max_size", 20);
  p.setValue("peptide:min_mass", 0);
  p.setValue("peptide:max_mass", 50000);
  p.setValue("fragment:min_mz", 0);
  p.setValue("fragment:max_mz", 90000);
  p.setValue("fragment:min_ion_index", 0);
  p.setValue("fragment:mass_tolerance", 0.5);
  p.setValue("fragment:mass_tolerance_unit", "Da");
  p.setValue("fragment:min_matched_ions", 1);
  p.setValue("precursor:mass_tolerance_lower", 0.01);
  p.setValue("precursor:mass_tolerance_upper", 0.01);
  p.setValue("precursor:mass_tolerance_unit", "Da");
  p.setValue("precursor:isotope_error_min", 0);
  p.setValue("precursor:isotope_error_max", 0);
  p.setValue("scoring:max_candidates_per_spectrum", 1000000); // no candidate cap
  p.setValue("modifications:variable", std::vector<std::string> {});
  p.setValue("modifications:fixed", std::vector<std::string> {});
  fi.setParameters(p);
  fi.build(entries);

  using MatchList = std::vector<std::pair<UInt32, float>>; // {peptide index, fragment m/z}
  const auto& fragments = fi.getFragments();
  const auto& bucket_min_mz = fi.getBucketMinMz();
  const size_t bucketsize = fi.getBucketSize();
  const size_t num_buckets = bucket_min_mz.size();
  const std::pair<size_t, size_t> all_peptides {0, fi.getPeptides().size()};
  const float tol = 0.5f;
  TEST_EQUAL(num_buckets >= 9, true) // 8 boundaries below need 9 buckets (with stride 1 up to 17 buckets)

  const auto expectedMatches = [&fragments](float lo, float hi)
  {
    MatchList expected;
    for (const auto& f : fragments)
    {
      if (f.fragment_mz_ >= lo && f.fragment_mz_ <= hi) expected.emplace_back(f.peptide_idx_, f.fragment_mz_);
    }
    std::sort(expected.begin(), expected.end());
    return expected;
  };

  bool layout_ok = true;   // bucket k starts at bucket_min_mz[k]; nothing in bucket k - 1 lies above it
  bool query_ok = true;    // query() returns exactly the expected fragments
  bool spectrum_ok = true; // querySpectrum() counts exactly the expected fragments of every candidate it returns
  bool owner_ok = true;    // ... and returns the peptide of the boundary fragment iff that one has a match
  bool bound_ok = true;    // a fragment exactly on a window bound is matched
  size_t boundaries = 0, on_upper_bound = 0, on_lower_bound = 0;
  const size_t stride = std::max<size_t>(1, (num_buckets - 1) / 16);
  for (size_t k = 1; k < num_buckets; k += stride)
  {
    ++boundaries;
    const float boundary = bucket_min_mz[k];
    UInt32 owner = std::numeric_limits<UInt32>::max(); // a peptide with a fragment at the boundary
    for (size_t i = k * bucketsize; i < std::min((k + 1) * bucketsize, fragments.size()); ++i)
    {
      layout_ok &= fragments[i].fragment_mz_ >= boundary;
      if (fragments[i].fragment_mz_ == boundary) owner = std::min(owner, fragments[i].peptide_idx_);
    }
    for (size_t i = (k - 1) * bucketsize; i < k * bucketsize; ++i) layout_ok &= fragments[i].fragment_mz_ <= boundary;
    layout_ok &= owner != std::numeric_limits<UInt32>::max();
    if (owner == std::numeric_limits<UInt32>::max()) continue;

    // boundary - tol is exact (boundary < 2^22, so 0.5 is a multiple of its ulp): the window of that peak ends on it
    const float upper_center = boundary - tol;
    const float lower_center = boundary + tol;
    TEST_EQUAL(upper_center + tol == boundary, true)
    for (const float center : {upper_center, lower_center})
    {
      float mz = center;
      for (int i = 0; i < 3; ++i) mz = std::nextafter(mz, 0.0f);
      for (int i = -3; i <= 3; ++i, mz = std::nextafter(mz, std::numeric_limits<float>::max()))
      {
        const float lo = mz - tol;
        const float hi = mz + tol;
        const MatchList expected = expectedMatches(lo, hi);
        const Peak1D peak(mz, 1.0f);

        MatchList got;
        for (const auto& hit : fi.query(peak, all_peptides, 1)) got.emplace_back(hit.peptide_idx, hit.fragment_mz);
        std::sort(got.begin(), got.end());
        query_ok &= (got == expected);

        if (hi == boundary || lo == boundary)
        {
          (hi == boundary ? on_upper_bound : on_lower_bound) += 1;
          bound_ok &= std::find(got.begin(), got.end(), std::make_pair(owner, boundary)) != got.end();
        }

        // querySpectrum(): one peak, the precursor of the boundary fragment's peptide at charge 1
        std::map<size_t, uint32_t> expected_count;
        for (const auto& match : expected) ++expected_count[match.first];
        MSSpectrum spectrum;
        spectrum.setMSLevel(2);
        Precursor precursor;
        precursor.setCharge(1);
        precursor.setMZ(fi.getPeptides()[owner].precursor_mz_);
        spectrum.setPrecursors({precursor});
        spectrum.push_back(peak);
        FragmentIndex::SpectrumMatchesTopN sms;
        fi.querySpectrum(spectrum, sms);
        bool owner_found = false;
        for (const auto& sm : sms.hits_)
        {
          const auto it = expected_count.find(sm.peptide_idx_);
          spectrum_ok &= (it != expected_count.end() && sm.num_matched_ == it->second);
          owner_found |= (sm.peptide_idx_ == owner);
        }
        owner_ok &= (owner_found == (expected_count.count(owner) > 0));
      }
    }
  }
  TEST_EQUAL(layout_ok, true)
  TEST_EQUAL(query_ok, true)
  TEST_EQUAL(spectrum_ok, true)
  TEST_EQUAL(owner_ok, true)
  TEST_EQUAL(bound_ok, true)
  TEST_EQUAL(boundaries >= 8, true)
  TEST_EQUAL(on_upper_bound >= boundaries, true) // the peak upper_center ends its window on every boundary
  TEST_EQUAL(on_lower_bound > 0, true)
}
END_SECTION

START_SECTION(([EXTRA] a residue-specific terminal variable modification applies to a residue with a fixed modification))
{
  // Carbamidomethyl (C) fixed with Ammonia-loss (N-term C) variable searches N-terminal pyro-carbamidomethyl cysteine.
  // The fixed modification sits on the residue and the variable one on the N-terminus, so ModifiedPeptideGenerator
  // gives both forms. The index skipped the whole residue, so .(Ammonia-loss)C(Carbamidomethyl)PEPTIDEK was missing.
  const StringList fixed{"Carbamidomethyl (C)"};
  const StringList variable{"Ammonia-loss (N-term C)"};
  const vector<FASTAFile::FASTAEntry> db{{"P1", "", "CPEPTIDEKCCTESLVNR"}};
  set<string> expected;
  for (const string residues : {"CPEPTIDEK", "CCTESLVNR"})
  {
    AASequence peptide = AASequence::fromString(residues);
    ModifiedPeptideGenerator::applyFixedModifications(ModifiedPeptideGenerator::getModifications(fixed), peptide);
    vector<AASequence> forms;
    ModifiedPeptideGenerator::applyVariableModifications(ModifiedPeptideGenerator::getModifications(variable), peptide, 2, forms, true);
    for (const AASequence& form : forms) expected.insert(form.toString());
  }
  TEST_EQUAL(expected.size(), 4)
  TEST_EQUAL(expected.count(".(Ammonia-loss)C(Carbamidomethyl)PEPTIDEK"), 1)
  {
    FragmentIndex fi;
    Param p = fi.getParameters();
    p.setValue("decoys", "false");
    p.setValue("peptide:min_size", 5);
    p.setValue("peptide:missed_cleavages", 0);
    p.setValue("modifications:fixed", fixed);
    p.setValue("modifications:variable", variable);
    fi.setParameters(p);
    fi.build(db);
    set<string> indexed;
    for (const auto& peptide : fi.getPeptides())
    {
      const AASequence seq = fi.reconstructModifiedSequence(peptide, db);
      indexed.insert(seq.toString());
      TOLERANCE_ABSOLUTE(2e-3)
      TEST_REAL_SIMILAR(static_cast<double>(peptide.precursor_mz_), seq.getMonoWeight() + Constants::PROTON_MASS_U)
    }
    TEST_EQUAL(ListUtils::concatenate(vector<string>(indexed.begin(), indexed.end()), " "),
               ListUtils::concatenate(vector<string>(expected.begin(), expected.end()), " "))
  }

  // its spectrum is found, with and without low_memory
  const vector<FASTAFile::FASTAEntry> search_db{{"P1", "", "CPEPTIDEK"}, {"P2", "", "KPEPTIDEK"}};
  const AASequence target = AASequence::fromString(".(Ammonia-loss)C(Carbamidomethyl)PEPTIDEK");
  TheoreticalSpectrumGenerator tsg;
  PeakSpectrum spectrum;
  tsg.getSpectrum(spectrum, target, 1, 1);
  Precursor precursor;
  precursor.setMZ(target.getMZ(2));
  precursor.setCharge(2);
  spectrum.setPrecursors({precursor});
  spectrum.setMSLevel(2);
  const double target_mh_plus = target.getMonoWeight() + Constants::PROTON_MASS_U;
  for (const string low_memory : {"false", "true"})
  {
    FragmentIndex fi;
    Param p = fi.getParameters();
    p.setValue("decoys", "false");
    p.setValue("peptide:enzyme_specificity", "none");
    p.setValue("peptide:min_size", 5);
    p.setValue("peptide:max_size", 12);
    p.setValue("peptide:min_mass", 0);
    p.setValue("peptide:max_mass", 50000);
    p.setValue("precursor:mass_tolerance_lower", 10.0);
    p.setValue("precursor:mass_tolerance_upper", 10.0);
    p.setValue("precursor:mass_tolerance_unit", "ppm");
    p.setValue("precursor:isotope_error_min", 0);
    p.setValue("precursor:isotope_error_max", 0);
    p.setValue("fragment:mass_tolerance", 20.0);
    p.setValue("fragment:mass_tolerance_unit", "ppm");
    p.setValue("fragment:min_matched_ions", 3);
    p.setValue("modifications:fixed", fixed);
    p.setValue("modifications:variable", variable);
    p.setValue("low_memory", low_memory);
    fi.setParameters(p);
    fi.build(search_db);
    TEST_EQUAL(fi.isPeptideMassMode(), low_memory == "true")
    FragmentIndex::SpectrumMatchesTopN sms;
    fi.querySpectrum(spectrum, search_db, sms);
    bool found = false;
    for (const auto& hit : sms.hits_)
    {
      const FragmentIndex::Peptide& entry = fi.getPeptides()[hit.peptide_idx_];
      AASequence seq;
      if (fi.isPeptideMassMode())
      {
        const int realized = fi.realizePrefixLength(entry, search_db, target_mh_plus - hit.sigma_delta_, 10.0, 10.0, true);
        if (realized < 0) continue;
        seq = fi.reconstructRealizedSubSequence(entry, search_db, static_cast<size_t>(realized), hit.subset_bitmask_);
      }
      else
      {
        seq = fi.reconstructModifiedSequence(entry, search_db);
      }
      found |= (seq == target);
    }
    TEST_EQUAL(found, true)
  }
}
END_SECTION

START_SECTION(([EXTRA] Peptide-mass mode: expands a hit into the modification subsets within variable_max_per_peptide only))
{
  // A Σ hit is expanded into the variable-modification subsets of the realized peptide whose shifts sum to Σ; with a
  // cancelling pair (Deamidated (N) and Amidated (C-term)) every Σ = 0 hit is expanded as well. The expansion visited
  // all 2^n_slots bitmasks and skipped those with more than variable_max_per_peptide slots afterwards: 2^31 for this
  // peptide (29 oxidation sites, the deamidation and the amidation) per hit, against 496 subsets of at most two slots.
  const std::string residues = std::string(29, 'M') + "NPEPTIDEK";
  const vector<FASTAFile::FASTAEntry> db{{"P1", "", residues}};
  const AASequence target = AASequence::fromString(residues);
  const AASequence cancelling = AASequence::fromString(std::string(29, 'M') + "N(Deamidated)PEPTIDEK.(Amidated)");
  TheoreticalSpectrumGenerator tsg;
  PeakSpectrum spectrum;
  tsg.getSpectrum(spectrum, target, 1, 1);
  Precursor precursor;
  precursor.setMZ(target.getMZ(2));
  precursor.setCharge(2);
  spectrum.setPrecursors({precursor});
  spectrum.setMSLevel(2);
  const double target_mh_plus = target.getMonoWeight() + Constants::PROTON_MASS_U;

  FragmentIndex fi;
  Param p = fi.getParameters();
  p.setValue("decoys", "false");
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 30);
  p.setValue("peptide:max_size", 40);
  p.setValue("peptide:min_mass", 0);
  p.setValue("peptide:max_mass", 50000);
  p.setValue("precursor:mass_tolerance_lower", 10.0);
  p.setValue("precursor:mass_tolerance_upper", 10.0);
  p.setValue("precursor:mass_tolerance_unit", "ppm");
  p.setValue("precursor:isotope_error_min", 0);
  p.setValue("precursor:isotope_error_max", 0);
  p.setValue("fragment:mass_tolerance", 20.0);
  p.setValue("fragment:mass_tolerance_unit", "ppm");
  p.setValue("fragment:min_matched_ions", 3);
  p.setValue("modifications:fixed", vector<string>{});
  p.setValue("modifications:variable", vector<string>{"Oxidation (M)", "Deamidated (N)", "Amidated (C-term)"});
  p.setValue("modifications:variable_max_per_peptide", 2);
  p.setValue("low_memory", "true");
  fi.setParameters(p);
  fi.build(db);
  TEST_EQUAL(fi.isPeptideMassMode(), true)
  FragmentIndex::SpectrumMatchesTopN sms;
  const auto start = std::chrono::steady_clock::now();
  fi.querySpectrum(spectrum, db, sms);
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  bool found_unmodified = false, found_cancelling = false;
  for (const auto& hit : sms.hits_)
  {
    const FragmentIndex::Peptide& entry = fi.getPeptides()[hit.peptide_idx_];
    const int realized = fi.realizePrefixLength(entry, db, target_mh_plus - hit.sigma_delta_, 10.0, 10.0, true);
    if (realized < 0) continue;
    const AASequence seq = fi.reconstructRealizedSubSequence(entry, db, static_cast<size_t>(realized), hit.subset_bitmask_);
    found_unmodified |= (seq == target);
    found_cancelling |= (seq == cancelling);
  }
  TEST_EQUAL(found_unmodified, true)
  TEST_EQUAL(found_cancelling, true)
  STATUS("peptide-mass query with 31 modification slots: " << seconds << " s")
  TEST_EQUAL(seconds < 5.0, true) // milliseconds with the bounded enumeration, seconds per hit without
}
END_SECTION

START_SECTION(([EXTRA] Peptide-mass mode: realizes modification subsets whose total shift is large))
{
  // The Σ of a hit is stored as float: above 2048 Da its rounding (up to 1.2e-4 Da) exceeded the 1e-4 Da tolerance of
  // the subset match, so e.g. two Hex(5)HexNAc(4) (N) glycans (Σ = 3245.163 Da, stored 1.1e-4 Da off) were never
  // realized in peptide-mass mode, while the conventional index finds the peptidoform.
  const vector<FASTAFile::FASTAEntry> db{{"P1", "", "GGGANGTPEPNESIDERGGG"}};
  const ResidueModification* glycan = ModificationsDB::getInstance()->getModification("Hex(5)HexNAc(4) (N)");
  AASequence target = AASequence::fromString("ANGTPEPNESIDER");
  target.setModification(1, glycan);
  target.setModification(7, glycan);
  TheoreticalSpectrumGenerator tsg;
  PeakSpectrum spectrum;
  tsg.getSpectrum(spectrum, target, 1, 1);
  Precursor precursor;
  precursor.setMZ(target.getMZ(3));
  precursor.setCharge(3);
  spectrum.setPrecursors({precursor});
  spectrum.setMSLevel(2);
  const double target_mh_plus = target.getMonoWeight() + Constants::PROTON_MASS_U;
  for (const string low_memory : {"false", "true"})
  {
    FragmentIndex fi;
    Param p = fi.getParameters();
    p.setValue("decoys", "false");
    p.setValue("peptide:enzyme_specificity", "none");
    p.setValue("peptide:min_size", 10);
    p.setValue("peptide:max_size", 20);
    p.setValue("peptide:min_mass", 0);
    p.setValue("peptide:max_mass", 50000);
    p.setValue("precursor:mass_tolerance_lower", 10.0);
    p.setValue("precursor:mass_tolerance_upper", 10.0);
    p.setValue("precursor:mass_tolerance_unit", "ppm");
    p.setValue("precursor:isotope_error_min", 0);
    p.setValue("precursor:isotope_error_max", 0);
    p.setValue("precursor:min_charge", 2);
    p.setValue("precursor:max_charge", 4);
    p.setValue("fragment:mass_tolerance", 20.0);
    p.setValue("fragment:mass_tolerance_unit", "ppm");
    p.setValue("fragment:max_mz", 6000);
    p.setValue("fragment:min_matched_ions", 3);
    p.setValue("modifications:fixed", vector<string>{});
    p.setValue("modifications:variable", vector<string>{"Hex(5)HexNAc(4) (N)"});
    p.setValue("modifications:variable_max_per_peptide", 2);
    p.setValue("low_memory", low_memory);
    fi.setParameters(p);
    fi.build(db);
    TEST_EQUAL(fi.isPeptideMassMode(), low_memory == "true")
    FragmentIndex::SpectrumMatchesTopN sms;
    fi.querySpectrum(spectrum, db, sms);
    bool found = false;
    for (const auto& hit : sms.hits_)
    {
      const FragmentIndex::Peptide& entry = fi.getPeptides()[hit.peptide_idx_];
      AASequence seq;
      if (fi.isPeptideMassMode())
      {
        const int realized = fi.realizePrefixLength(entry, db, target_mh_plus - hit.sigma_delta_, 10.0, 10.0, true);
        if (realized < 0) continue;
        seq = fi.reconstructRealizedSubSequence(entry, db, static_cast<size_t>(realized), hit.subset_bitmask_);
      }
      else
      {
        seq = fi.reconstructModifiedSequence(entry, db);
      }
      found |= (seq == target);
    }
    TEST_EQUAL(std::string(found ? "found" : "not found") + " with low_memory=" + low_memory, "found with low_memory=" + low_memory)
  }
}
END_SECTION

START_SECTION(([EXTRA] residue-specific terminal modifications occupy the terminus, on peptide and protein termini))
{
  // Each fixture is compared with an AASequence oracle: a terminal modification (also one with a residue preference)
  // occupies the terminus, so terminal variable modifications compete for it, a fixed terminal modification excludes
  // them, and a fixed residue modification does not.
  struct TerminalCase
  {
    std::string sequence;
    StringList fixed;
    StringList variable;
    Size expected_count;
  };
  const std::vector<TerminalCase> cases{
    {"QPEPTIDER", {}, {"Gln->pyro-Glu (N-term Q)"}, 2},
    {"APEPTIDER", {}, {"Gln->pyro-Glu (N-term Q)"}, 1},
    {"AQPEPTIDER", {}, {"Gln->pyro-Glu (N-term Q)"}, 1},
    {"QPEPTIDER", {"TMT6plex (N-term)"}, {"Gln->pyro-Glu (N-term Q)", "Acetyl (N-term)"}, 1},
    {"QPEPTIDER", {}, {"Gln->pyro-Glu (N-term Q)", "Acetyl (N-term)"}, 3},
    {"QPEPTIDER", {}, {"Gln->pyro-Glu (N-term Q)", "Deamidated (Q)"}, 4},
    {"CCTESLVNR", {"Carbamidomethyl (C)"}, {"Ammonia-loss (N-term C)"}, 2},
    {"APEPTIDEQ", {}, {"Dehydrated (Protein C-term Q)"}, 2},
    {"APEPTIDEQ", {"Amidated (C-term)"}, {"Dehydrated (Protein C-term Q)"}, 1}
  };
  for (const auto& fixture : cases)
  {
    FragmentIndex_test fi;
    Param p = fi.getParameters();
    p.setValue("enzyme", "no cleavage");
    p.setValue("peptide:min_size", 1);
    p.setValue("peptide:max_size", 100);
    p.setValue("peptide:min_mass", 0);
    p.setValue("peptide:max_mass", 50000);
    p.setValue("fragment:min_mz", 0);
    p.setValue("fragment:max_mz", 50000);
    p.setValue("fragment:min_ion_index", 0);
    p.setValue("modifications:fixed", fixture.fixed);
    p.setValue("modifications:variable", fixture.variable);
    p.setValue("modifications:variable_max_per_peptide", 2);
    fi.setParameters(p);
    const std::vector<FASTAFile::FASTAEntry> db{{"P", "terminal fixture", fixture.sequence}};
    fi.build(db);

    AASequence fixed = AASequence::fromString(fixture.sequence);
    ModifiedPeptideGenerator::applyFixedModifications(ModifiedPeptideGenerator::getModifications(fixture.fixed), fixed);
    std::vector<AASequence> expected{fixed};
    for (const std::string& name : fixture.variable)
    {
      const auto* mod = ModificationsDB::getInstance()->getModification(name);
      const auto term = mod->getTermSpecificity();
      const bool nterm = term == ResidueModification::N_TERM || term == ResidueModification::PROTEIN_N_TERM;
      const bool cterm = term == ResidueModification::C_TERM || term == ResidueModification::PROTEIN_C_TERM;
      const Size previous_size = expected.size();
      for (Size form = 0; form < previous_size; ++form)
      {
        AASequence modified = expected[form];
        if (nterm && !modified.hasNTerminalModification()
            && (mod->getOrigin() == 'X' || mod->getOrigin() == '.' || mod->getOrigin() == fixture.sequence.front()))
        {
          modified.setNTerminalModification(mod);
          expected.push_back(modified);
        }
        else if (cterm && !modified.hasCTerminalModification()
                 && (mod->getOrigin() == 'X' || mod->getOrigin() == '.' || mod->getOrigin() == fixture.sequence.back()))
        {
          modified.setCTerminalModification(mod);
          expected.push_back(modified);
        }
        else if (term == ResidueModification::ANYWHERE && !modified[0].isModified() && mod->getOrigin() == fixture.sequence.front())
        {
          modified.setModification(0, mod);
          expected.push_back(modified);
        }
      }
    }
    TEST_EQUAL(expected.size(), fixture.expected_count)
    TEST_EQUAL(fi.getPeptides().size(), fixture.expected_count)
    std::set<std::string> expected_sequences, actual_sequences;
    for (const auto& sequence : expected) { expected_sequences.insert(sequence.toString()); }
    for (Size index = 0; index < fi.getPeptides().size(); ++index)
    {
      const auto& peptide = fi.getPeptides()[index];
      const AASequence sequence = fi.reconstructModifiedSequence(peptide, db);
      actual_sequences.insert(sequence.toString());
      TEST_REAL_SIMILAR(peptide.precursor_mz_, sequence.getMZ(1))
      TEST_TRUE(fi.fragmentsMatchSequence(index, sequence))
      TEST_EQUAL(AASequence::fromString(sequence.toString()), sequence) // a terminal modification on residue 0 would not parse back
    }
    TEST_TRUE(actual_sequences == expected_sequences)
  }

  // Protein-terminal residue preferences do not become peptide-terminal rules.
  FragmentIndex_test fi;
  Param p = fi.getParameters();
  p.setValue("modifications:fixed", StringList{});
  p.setValue("modifications:variable", StringList{"Deamidated (Protein N-term F)", "Dehydrated (Protein C-term Q)"});
  fi.setParameters(p);
  TEST_EQUAL(fi.modificationSlotCount("FPEPTIDEQ", true, true), 2)
  TEST_EQUAL(fi.modificationSlotCount("FPEPTIDEQ", false, false), 0)
  TEST_EQUAL(fi.modificationSlotCount("FPEPTIDEQ", true, false), 1)
  TEST_EQUAL(fi.modificationSlotCount("FPEPTIDEQ", false, true), 1)
  TEST_EQUAL(fi.modificationSlotCount("AFPEPTIDEQA", true, true), 0)

  // The peptide-mass mode realizes a residue-specific terminal modification on the terminus too.
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("low_memory", "true");
  p.setValue("peptide:min_size", 9);
  p.setValue("peptide:max_size", 9);
  p.setValue("modifications:variable", StringList{"Gln->pyro-Glu (N-term Q)"});
  fi.setParameters(p);
  const std::vector<FASTAFile::FASTAEntry> db{{"P", "peptide-mass terminal fixture", "QPEPTIDER"}};
  fi.build(db);
  TEST_FALSE(fi.getPeptides().empty())
  AASequence target = AASequence::fromString("QPEPTIDER");
  target.setNTerminalModification("Gln->pyro-Glu (N-term Q)");
  for (const auto& mother : fi.getPeptides())
  {
    const AASequence realized = fi.reconstructRealizedSubSequence(mother, db, 9, 1);
    TEST_EQUAL(realized, target)
    TEST_EQUAL(AASequence::fromString(realized.toString()), realized)
  }
}
END_SECTION

START_SECTION((static void checkSearchParameters(const Param& param, const std::string& name_prefix = "")))
{
  // the message of the InvalidParameter that f throws ("" if it throws none)
  const auto message_of = [](const std::function<void()>& f) -> std::string
  {
    try
    {
      f();
    }
    catch (const Exception::InvalidParameter& e)
    {
      return e.what();
    }
    return "";
  };
  // valid: the defaults, a single charge, an unlimited peptide length (max_size 0)
  FragmentIndex fi;
  const Param defaults = fi.getParameters();
  FragmentIndex::checkSearchParameters(defaults);
  Param p = defaults;
  p.setValue("precursor:min_charge", 3);
  p.setValue("precursor:max_charge", 3);
  p.setValue("peptide:max_size", 0);
  p.setValue("peptide:motif", "N[^P][ST]");
  FragmentIndex::checkSearchParameters(p);
  fi.setParameters(p);
  TEST_EQUAL(fi.getParameters().getValue("peptide:motif").toString(), "N[^P][ST]")

  // inverted ranges, an invalid motif and an empty or infinite precursor window: InvalidParameter naming the parameters,
  // also from setParameters(), and with a prefix as the user sets them (e.g. a tool's 'Search:')
  const std::vector<std::tuple<std::string, ParamValue, std::string, std::string>> invalid{
    {"precursor:min_charge", 6, "precursor:min_charge (6) is larger than precursor:max_charge (5)",
     "Search:precursor:min_charge (6) is larger than Search:precursor:max_charge (5)"},
    {"precursor:isotope_error_min", 1, "precursor:isotope_error_min (1) is larger than precursor:isotope_error_max (0)",
     "Search:precursor:isotope_error_min (1) is larger than Search:precursor:isotope_error_max (0)"},
    {"peptide:min_size", 41, "peptide:min_size (41) is larger than peptide:max_size (40)",
     "Search:peptide:min_size (41) is larger than Search:peptide:max_size (40)"},
    {"peptide:min_mass", 9001, "peptide:min_mass (9001) is larger than peptide:max_mass (9000)",
     "Search:peptide:min_mass (9001) is larger than Search:peptide:max_mass (9000)"},
    {"fragment:min_mz", 2001, "fragment:min_mz (2001) is larger than fragment:max_mz (2000)",
     "Search:fragment:min_mz (2001) is larger than Search:fragment:max_mz (2000)"},
    {"peptide:motif", "[A-", "peptide:motif '[A-' is not a valid regular expression",
     "Search:peptide:motif '[A-' is not a valid regular expression"},
    {"precursor:mass_tolerance_lower", 0.0,
     "The precursor window has zero width: precursor:mass_tolerance_lower + precursor:mass_tolerance_upper must be > 0.",
     "The precursor window has zero width: Search:precursor:mass_tolerance_lower + Search:precursor:mass_tolerance_upper must be > 0."},
    {"precursor:mass_tolerance_upper", std::numeric_limits<double>::infinity(),
     "precursor:mass_tolerance_lower and precursor:mass_tolerance_upper must be finite",
     "Search:precursor:mass_tolerance_lower and Search:precursor:mass_tolerance_upper must be finite"}};
  for (const auto& [name, value, message, prefixed] : invalid)
  {
    Param q = defaults;
    if (name == "precursor:mass_tolerance_lower") { q.setValue("precursor:mass_tolerance_upper", 0.0); }
    q.setValue(name, value);
    TEST_TRUE(message_of([&q]() { FragmentIndex::checkSearchParameters(q); }).find(message) != std::string::npos)
    TEST_TRUE(message_of([&q]() { FragmentIndex::checkSearchParameters(q, "Search:"); }).find(prefixed) != std::string::npos)
    FragmentIndex other;
    TEST_TRUE(message_of([&]() { other.setParameters(q); }).find(message) != std::string::npos)
  }

  // values outside of the restrictions (they used to wrap around in 16-bit members or never end a loop)
  const std::vector<std::pair<std::string, int>> out_of_range{
    {"precursor:max_charge", 65535}, {"precursor:max_charge", 65536}, {"precursor:min_charge", 0},
    {"precursor:isotope_error_max", 32767}, {"precursor:isotope_error_min", -32768}, {"fragment:max_charge", 0},
    {"fragment:max_charge", 65536}, {"fragment:min_matched_ions", 65536}, {"modifications:variable_max_per_peptide", 6},
    {"modifications:variable_max_per_peptide", -1}, {"peptide:missed_cleavages", -1}, {"peptide:min_size", -1},
    {"peptide:max_size", -1}, {"scoring:max_candidates_per_spectrum", 0}, {"report:top_hits", 0}, {"report:top_hits", 101}};
  for (const auto& [name, value] : out_of_range)
  {
    Param q = defaults;
    q.setValue(name, value);
    FragmentIndex other;
    // the message names the parameter by its full name (e.g. 'precursor:max_charge', not 'max_charge')
    TEST_TRUE(message_of([&]() { other.setParameters(q); }).find("parameter '" + name + "'") != std::string::npos)
  }
  // the bounds themselves are accepted
  Param bounds = defaults;
  bounds.setValue("precursor:min_charge", 1);
  bounds.setValue("precursor:max_charge", 20);
  bounds.setValue("precursor:isotope_error_min", -5);
  bounds.setValue("precursor:isotope_error_max", 5);
  bounds.setValue("fragment:max_charge", 10);
  bounds.setValue("modifications:variable_max_per_peptide", 5);
  bounds.setValue("fragment:min_matched_ions", 1000);
  FragmentIndex at_bounds;
  at_bounds.setParameters(bounds);
  TEST_EQUAL(static_cast<int>(at_bounds.getParameters().getValue("precursor:max_charge")), 20)
}
END_SECTION

START_SECTION((static void restrictSearchParameters(Param& param)))
{
  // only the entries that exist
  Param p;
  p.setValue("precursor:max_charge", 5);
  p.setValue("report:top_hits", 1);
  p.setValue("peptide:missed_cleavages", 1);
  p.setValue("peptide:motif", "", "");
  FragmentIndex::restrictSearchParameters(p);
  TEST_EQUAL(p.getEntry("precursor:max_charge").min_int, 1)
  TEST_EQUAL(p.getEntry("precursor:max_charge").max_int, 20)
  TEST_EQUAL(p.getEntry("report:top_hits").max_int, 100)
  TEST_EQUAL(p.getEntry("peptide:missed_cleavages").min_int, 0)
  TEST_EQUAL(p.getEntry("peptide:missed_cleavages").max_int, std::numeric_limits<int>::max())
  TEST_TRUE(p.getDescription("peptide:motif").find("regular expression") != std::string::npos)
  TEST_EQUAL(p.exists("fragment:max_charge"), false)
  // the defaults of FragmentIndex carry them
  const Param defaults = FragmentIndex().getDefaults();
  TEST_EQUAL(defaults.getEntry("fragment:max_charge").max_int, 10)
  TEST_EQUAL(defaults.getEntry("modifications:variable_max_per_peptide").max_int, 5)
  TEST_EQUAL(defaults.getEntry("precursor:isotope_error_min").min_int, -5)
  TEST_EQUAL(defaults.getDescription("peptide:motif"), p.getDescription("peptide:motif"))
  // the class indexes the fragments unless asked for the GPU: query() and querySpectrum() without FASTA entries need them
  TEST_EQUAL(defaults.getValue("gpu").toString(), "off")
}
END_SECTION

START_SECTION((static void checkSharedParameters(const Param& defaults, const std::vector<std::string>& not_shared)))
{
  const Param own = FragmentIndex().getDefaults();
  // the FragmentIndex defaults themselves match, also with other descriptions and default values
  FragmentIndex::checkSharedParameters(own, {});
  Param p = own;
  p.setValue("report:top_hits", 3, "another description");
  FragmentIndex::restrictSearchParameters(p); // setValue() dropped the bounds
  FragmentIndex::checkSharedParameters(p, {});

  // a missing parameter (e.g. renamed in one of the classes)
  p = own;
  p.remove("precursor:mass_tolerance_lower");
  TEST_EXCEPTION(Exception::IllegalArgument, FragmentIndex::checkSharedParameters(p, {}))
  // ... unless it is listed as not shared
  FragmentIndex::checkSharedParameters(p, {"precursor:mass_tolerance_lower"});

  // another value type
  p = own;
  p.remove("report:top_hits");
  p.setValue("report:top_hits", 1.0);
  TEST_EXCEPTION(Exception::IllegalArgument, FragmentIndex::checkSharedParameters(p, {}))

  // other valid strings; the same ones in another order match
  p = own;
  p.setValidStrings("precursor:mass_tolerance_unit", {"Da", "ppm"});
  FragmentIndex::checkSharedParameters(p, {});
  p.setValidStrings("precursor:mass_tolerance_unit", {"ppm"});
  TEST_EXCEPTION(Exception::IllegalArgument, FragmentIndex::checkSharedParameters(p, {}))

  // other bounds
  p = own;
  p.setMaxInt("report:top_hits", 50);
  TEST_EXCEPTION(Exception::IllegalArgument, FragmentIndex::checkSharedParameters(p, {}))

  // a name in not_shared that is no FragmentIndex parameter (e.g. one that was renamed)
  TEST_EXCEPTION(Exception::IllegalArgument, FragmentIndex::checkSharedParameters(own, {"no_such_parameter"}))
}
END_SECTION

START_SECTION((static void precursorCharges(const Precursor& precursor, int min_charge, int max_charge, std::vector<uint16_t>& charges)))
{
  Precursor precursor;
  std::vector<uint16_t> charges{9}; // cleared first
  precursor.setCharge(0); // unknown: every charge of the range
  FragmentIndex::precursorCharges(precursor, 2, 4, charges);
  TEST_EQUAL(charges.size(), 3)
  TEST_TRUE(charges == std::vector<uint16_t>({2, 3, 4}))
  precursor.setCharge(-2); // negative: unknown as well
  FragmentIndex::precursorCharges(precursor, 2, 3, charges);
  TEST_TRUE(charges == std::vector<uint16_t>({2, 3}))
  precursor.setCharge(3); // recorded and in the range
  FragmentIndex::precursorCharges(precursor, 2, 4, charges);
  TEST_TRUE(charges == std::vector<uint16_t>({3}))
  precursor.setCharge(6); // recorded outside of the range: not searched (iPRG reported a charge-6 PSM with max_charge 5)
  FragmentIndex::precursorCharges(precursor, 2, 5, charges);
  TEST_TRUE(charges.empty())
  precursor.setCharge(1);
  FragmentIndex::precursorCharges(precursor, 2, 5, charges);
  TEST_TRUE(charges.empty())
  // precursor:recorded_charge_outside_range 'search': a recorded charge outside of the range is searched
  precursor.setCharge(6);
  FragmentIndex::precursorCharges(precursor, 2, 5, charges, true);
  TEST_TRUE(charges == std::vector<uint16_t>({6}))
  precursor.setCharge(1);
  FragmentIndex::precursorCharges(precursor, 2, 5, charges, true);
  TEST_TRUE(charges == std::vector<uint16_t>({1}))
  precursor.setCharge(20); // ... up to the bound of precursor:max_charge, 20; a larger (corrupt) charge is not searched
  FragmentIndex::precursorCharges(precursor, 2, 5, charges, true);
  TEST_TRUE(charges == std::vector<uint16_t>({20}))
  precursor.setCharge(21);
  FragmentIndex::precursorCharges(precursor, 2, 5, charges, true);
  TEST_TRUE(charges.empty())
  precursor.setCharge(0); // unknown: the range, as without the flag
  FragmentIndex::precursorCharges(precursor, 2, 4, charges, true);
  TEST_TRUE(charges == std::vector<uint16_t>({2, 3, 4}))
  // the largest range ends (a uint16_t loop up to 65535 never did)
  precursor.setCharge(0);
  FragmentIndex::precursorCharges(precursor, 1, 65535, charges);
  TEST_EQUAL(charges.size(), 65535)
}
END_SECTION

START_SECTION(([EXTRA] querySpectrum() at tolerances of the query: the hits of an index with these parameters))
{
  const std::vector<FASTAFile::FASTAEntry> db{{"P1", "", "MKACDEFMGNRHILNPQSTVWYAKMLDENQRTGSAMTNPEDLRKVEACDEFMGNRHYSQLKDWM"}};
  Param p = FragmentIndex().getParameters();
  p.setValue("gpu", "off");
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 7);
  p.setValue("peptide:max_size", 25);
  p.setValue("fragment:min_matched_ions", 1);
  Param narrow_parameters = p;
  narrow_parameters.setValue("precursor:mass_tolerance_lower", 2.0);
  narrow_parameters.setValue("precursor:mass_tolerance_upper", 6.0);
  narrow_parameters.setValue("fragment:mass_tolerance", 4.0);
  FragmentIndex wide, narrow;
  wide.setParameters(p);
  wide.build(db);
  narrow.setParameters(narrow_parameters);
  narrow.build(db);
  const FragmentIndex::Tolerances tolerances = narrow.getTolerances();
  TheoreticalSpectrumGenerator tsg;
  Size differ = 0, differ_from_wide = 0;
  for (Size i = 0; i < wide.getPeptides().size(); ++i)
  {
    // precursor and fragment errors of -10 to 10 ppm
    const AASequence sequence = wide.reconstructModifiedSequence(wide.getPeptides()[i], db);
    PeakSpectrum spectrum;
    tsg.getSpectrum(spectrum, sequence, 1, 1);
    for (Size k = 0; k < spectrum.size(); ++k) { spectrum[k].setMZ(spectrum[k].getMZ() * (1.0 + (double(k % 21) - 10.0) * 1e-6)); }
    Precursor precursor;
    precursor.setMZ(sequence.getMZ(2) * (1.0 + (double(i % 21) - 10.0) * 1e-6));
    precursor.setCharge(2);
    spectrum.setPrecursors({precursor});
    spectrum.setMSLevel(2);
    std::vector<std::pair<Size, uint32_t>> hits[3];
    for (int k = 0; k < 3; ++k) // the wide index, that at the tolerances of the narrow one, the narrow one
    {
      FragmentIndex::SpectrumMatchesTopN sms;
      (k == 2 ? narrow : wide).querySpectrum(spectrum, db, sms, false, k == 1 ? &tolerances : nullptr);
      for (const auto& hit : sms.hits_) { hits[k].emplace_back(hit.peptide_idx_, hit.num_matched_); }
    }
    differ += hits[1] != hits[2];
    differ_from_wide += hits[1] != hits[0];
  }
  TEST_EQUAL(differ, 0)
  TEST_EQUAL(differ_from_wide > 0, true)
}
END_SECTION

START_SECTION(([EXTRA] querySpectrum(): the charge range applies to recorded charges, peptide:motif filters the candidates))
{
  // the multi-charge fixture above: ACDEFGRHIL of a protein, its 2+ spectrum
  const std::vector<FASTAFile::FASTAEntry> entries{{"p", "p", "AKACDEFGRHILMNPQSTV"}};
  AASequence target = AASequence::fromString("ACDEFGRHIL");
  const double target_mz_2plus = (target.getMonoWeight() + 2 * Constants::PROTON_MASS_U) / 2.0;
  TheoreticalSpectrumGenerator tsg;
  PeakSpectrum theo;
  tsg.getSpectrum(theo, target, 1, 1);
  theo.sortByPosition();
  MSSpectrum spec;
  for (const auto& peak : theo) spec.push_back(peak);
  Precursor prec;
  prec.setMZ(target_mz_2plus);
  spec.getPrecursors().push_back(prec);
  spec.setMSLevel(2);

  // the realized sequences of the hits of spec with the recorded @p charge (0: none)
  auto query = [&](bool low_memory, int min_charge, int max_charge, int charge, const std::string& motif)
  {
    FragmentIndex_test fi;
    Param p = fi.getParameters();
    p.setValue("peptide:enzyme_specificity", "none");
    p.setValue("peptide:min_size", 8);
    p.setValue("peptide:max_size", 12);
    p.setValue("peptide:min_mass", 0);
    p.setValue("peptide:max_mass", 50000);
    p.setValue("fragment:min_mz", 0);
    p.setValue("precursor:isotope_error_min", 0);
    p.setValue("precursor:isotope_error_max", 0);
    p.setValue("precursor:min_charge", min_charge);
    p.setValue("precursor:max_charge", max_charge);
    p.setValue("modifications:variable", std::vector<std::string>{});
    p.setValue("modifications:fixed", std::vector<std::string>{});
    p.setValue("low_memory", low_memory ? "true" : "false");
    p.setValue("fragment:min_matched_ions", 3);
    p.setValue("peptide:motif", motif);
    fi.setParameters(p);
    fi.build(entries);
    MSSpectrum s = spec;
    s.getPrecursors()[0].setCharge(charge);
    FragmentIndex::SpectrumMatchesTopN sms;
    fi.querySpectrum(s, entries, sms);
    std::set<std::string> sequences;
    for (const auto& hit : sms.hits_)
    {
      const auto& peptide = fi.getPeptides()[hit.peptide_idx_];
      sequences.insert((low_memory ? fi.reconstructRealizedSubSequence(peptide, entries, hit.realized_length_)
                                   : fi.reconstructModifiedSequence(peptide, entries)).toString());
    }
    return sequences;
  };
  for (const bool low_memory : {false, true})
  {
    TEST_TRUE(query(low_memory, 2, 3, 2, "").count("ACDEFGRHIL"))  // recorded charge in the range
    TEST_TRUE(query(low_memory, 2, 3, 0, "").count("ACDEFGRHIL"))  // no recorded charge: the range
    TEST_TRUE(query(low_memory, 3, 4, 2, "").empty())              // recorded charge outside of the range: not searched
    TEST_TRUE(query(low_memory, 3, 4, 0, "").count("ACDEFGRHIL") == 0) // no recorded charge: 3+ and 4+ only
    // peptide:motif: the candidates contain a match
    const std::set<std::string> with_motif = query(low_memory, 2, 2, 2, "GRH");
    TEST_TRUE(with_motif.count("ACDEFGRHIL"))
    for (const std::string& sequence : with_motif) { TEST_TRUE(sequence.find("GRH") != std::string::npos) }
    TEST_TRUE(query(low_memory, 2, 2, 2, "^ACD").count("ACDEFGRHIL"))
    TEST_TRUE(query(low_memory, 2, 2, 2, "W").empty())        // no peptide holds W
    TEST_TRUE(query(low_memory, 2, 2, 2, "HIL$").count("ACDEFGRHIL"))
    TEST_TRUE(query(low_memory, 2, 2, 2, "^CDE").count("ACDEFGRHIL") == 0)
  }
}
END_SECTION

START_SECTION(([EXTRA] mass routing preserves isotope windows at partition boundaries and modification order))
{
  const vector<FASTAFile::FASTAEntry> db{{"P1", "", "MPEPTIDESK"}, {"P2", "", "MPEPTIDESK"}};
  TempDir temp;
  FragmentIndex_test index;
  auto p = index.getParameters();
  p.setValue("peptide:deduplicate", "true");
  p.setValue("precursor:isotope_error_min", -3);
  p.setValue("precursor:isotope_error_max", 0);
  p.setValue("precursor:mass_tolerance_lower", 20.0);
  p.setValue("precursor:mass_tolerance_upper", 20.0);
  p.setValue("precursor:mass_tolerance_unit", "ppm");
  p.setValue("modifications:variable", vector<string>{"Phospho (S)", "TMT6plex (S)"});
  index.setParameters(p);
  FragmentIndex_test::MassBins bins;
  bins.directory = temp.getPath();
  const auto peptide = AASequence::fromString("MPEPTIDESK");
  bins.width = static_cast<float>(peptide.getMZ(1)) / 8;
  bins.compact = bins.scheduled = true;
  // Sparse mass ranges must not create one file per possible bin.
  {
    auto wide = p;
    wide.setValue("peptide:max_mass", 9000);
    index.setParameters(wide);
    bins.width = 16;
    index.partition(db, 1, bins);
    TEST_EQUAL(bins.counts.size(), 563)
    TEST_EQUAL(bins.counts[0], 0)
    TEST_EQUAL(File::exists(bins.path(0)), false)
    index.setParameters(p);
    bins.width = static_cast<float>(peptide.getMZ(1)) / 8;
  }
  index.partition(db, 1, bins);
  // Check that reversing the option order at read time preserves the chemistry
  // encoded by every stored bitmask, including both alternatives at the same site.
  const auto phospho = AASequence::fromString("MPEPTIDES(Phospho)K");
  const auto tmt = AASequence::fromString("MPEPTIDES(TMT6plex)K");
  Size phospho_hits = 0, tmt_hits = 0;
  p.setValue("modifications:variable", vector<string>{"TMT6plex (S)", "Phospho (S)"});
  for (Size b = 0; b < bins.counts.size(); ++b)
  {
    if (!bins.counts[b]) continue;
    FragmentIndex_test sub;
    sub.setParameters(p);
    sub.buildBin(db, bins, b);
    for (const auto& entry : sub.getPeptides())
    {
      const auto seq = sub.reconstructModifiedSequence(entry, db);
      TEST_TRUE(std::abs(seq.getMZ(1) - entry.precursor_mz_) < 0.001)
      if (seq == phospho) ++phospho_hits;
      if (seq == tmt) ++tmt_hits;
    }
  }
  TEST_EQUAL(phospho_hits, 1)
  TEST_EQUAL(tmt_hits, 1)
  MSSpectrum spectrum;
  TheoreticalSpectrumGenerator gen;
  gen.getSpectrum(spectrum, peptide, 1, 1);
  spectrum.setMSLevel(2);
  Precursor precursor;
  precursor.setCharge(2);
  precursor.setMZ(peptide.getMZ(2) + 1.5 * Constants::C13C12_MASSDIFF_U);
  spectrum.setPrecursors({precursor});
  const auto visits = index.routes(spectrum, bins);
  TEST_TRUE(!visits.empty())
  bool matched = false;
  for (Size b : visits)
  {
    FragmentIndex_test sub;
    sub.setParameters(p);
    sub.buildBin(db, bins, b);
    TEST_TRUE(!sub.hasProteinOccurrences(db))
    FragmentIndex::SpectrumMatchesTopN candidates;
    sub.querySpectrum(spectrum, db, candidates);
    for (const auto& hit : candidates.hits_)
    {
      const auto& pep = sub.getPeptides().at(hit.peptide_idx_);
      if (hit.isotope_error_ == -3 && sub.reconstructModifiedSequence(pep, db) == peptide) matched = true;
    }
    candidates.clear();
    candidates.match_floor = 100000;
    sub.querySpectrum(spectrum, db, candidates);
    TEST_TRUE(candidates.hits_.empty())
  }
  TEST_TRUE(matched)
}
END_SECTION

START_SECTION(([EXTRA] querySpectraOnGPU() without fragments: batches of more queries than the device counts at a time, and failed batches, keep the device))
{
  // Only with a GPU backend and a device: 'gpu' = 'always' leaves out the fragments then (and fails without a device).
  // A spectrum without a recorded charge is searched at every charge of the range and every isotope error: 8 * 11 = 88
  // queries, while the device counts at most 65,536 at a time. A batch of 2048 such spectra made the device fail, and
  // with it the device for the rest of the run.
  const std::vector<FASTAFile::FASTAEntry> db{
    {"P1", "", "MKACDEFMGNRHILNPQSTVWYAKMLDENQRT"},
    {"P2", "", "GSAMTNPEDLRKVEACDEFMGNRHYSQLKDWM"},
    {"P3", "", "MSTTQNDLKEEAMRLAGVHCDFNPRSTWYQME"}};
  FragmentIndex fi;
  Param p = fi.getParameters();
  p.setValue("gpu", "always");
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 7);
  p.setValue("peptide:max_size", 25);
  p.setValue("precursor:min_charge", 1);
  p.setValue("precursor:max_charge", 8);
  p.setValue("precursor:isotope_error_min", -5);
  p.setValue("precursor:isotope_error_max", 5);
  p.setValue("fragment:min_matched_ions", 2);
  p.setValue("modifications:fixed", std::vector<std::string>{"Carbamidomethyl (C)"});
  p.setValue("modifications:variable", std::vector<std::string>{"Oxidation (M)"});
  fi.setParameters(p);
  bool device = true;
  try { fi.build(db); }
  catch (const Exception::InvalidParameter&) { device = false; }
  if (device && fi.isWithoutFragments())
  {
    // Theoretical spectra of the peptides, three of four without a charge: 68.75 queries per spectrum on average
    MSExperiment spectra;
    TheoreticalSpectrumGenerator tsg;
    const Size num_spectra = 3000;
    for (Size i = 0; i < num_spectra; ++i)
    {
      const AASequence sequence = fi.reconstructModifiedSequence(fi.getPeptides()[(i * 7919) % fi.getPeptides().size()], db);
      PeakSpectrum theo;
      tsg.getSpectrum(theo, sequence, 1, 2);
      MSSpectrum spectrum;
      for (Size k = 0; k < theo.size(); ++k) { if ((k + i) % 3 != 0) spectrum.push_back(theo[k]); }
      if (i % 1000 == 500) // three spectra with more windows than fit the shared memory of a CUDA block
      {
        for (Size k = 0; k < 20000; ++k) spectrum.emplace_back(150.0 + 0.09 * double(k), 1.0f);
        spectrum.sortByPosition();
      }
      Precursor precursor;
      precursor.setMZ(sequence.getMZ(2 + i % 3));
      precursor.setCharge(i % 4 == 0 ? 2 + i % 3 : 0);
      spectrum.setPrecursors({precursor});
      spectrum.setMSLevel(2);
      spectra.addSpectrum(spectrum);
    }
    using Hits = std::vector<std::tuple<uint32_t, uint16_t, int16_t, Size>>;
    const auto hits = [](const FragmentIndex::SpectrumMatchesTopN& sms)
    {
      Hits result;
      for (const auto& hit : sms.hits_) result.emplace_back(hit.num_matched_, hit.precursor_charge_, hit.isotope_error_, hit.peptide_idx_);
      return result;
    };
    std::vector<Hits> expected(num_spectra);
    Size with_hits = 0;
    for (Size i = 0; i < num_spectra; ++i)
    {
      FragmentIndex::SpectrumMatchesTopN sms;
      fi.querySpectrum(spectra[i], db, sms, false);
      expected[i] = hits(sms);
      with_hits += !expected[i].empty();
    }
    TEST_EQUAL(with_hits > num_spectra / 2, true)

    const std::vector<char> electron_ions(num_spectra, 0);
    std::vector<FragmentIndex::SpectrumMatchesTopN> sms;
    std::vector<char> done;
    std::vector<std::pair<Size, Size>> ranges;
    const auto batch_done = [&ranges](Size begin, Size end) { ranges.emplace_back(begin, end); };
    // The spectra at which the batches end: by their number of queries (65,536; 11 isotope errors at one charge or eight), before 2,048 spectra
    std::vector<Size> ends;
    for (Size i = 0, queries = 0; i < num_spectra; ++i)
    {
      const Size more = spectra[i].getPrecursors()[0].getCharge() == 0 ? 88 : 11;
      if (queries + more > 65536)
      {
        ends.push_back(i);
        queries = 0;
      }
      queries += more;
    }
    ends.push_back(num_spectra);
    TEST_EQUAL(ends.size(), 4)
    TEST_EQUAL(ends[0] < 2048, true)
    const auto at_end = [&ends](Size i) { return std::binary_search(ends.begin(), ends.end(), i); };
    // Every spectrum done has the hits of querySpectrum(), every other none, by batches; the ranges follow each other from 0 (after
    // the empty range of the start), each of one or more batches. Returns the number of spectra done.
    const auto check = [&](Size handled)
    {
      Size num_done = 0, differ = 0;
      for (Size i = 0; i < num_spectra; ++i)
      {
        num_done += done[i];
        differ += hits(sms[i]) != (done[i] ? expected[i] : Hits());
        if (i > 0 && done[i] != done[i - 1]) { TEST_EQUAL(at_end(i), true) }
      }
      TEST_EQUAL(differ, 0)
      TEST_EQUAL(handled, num_done)
      TEST_EQUAL(ranges.empty(), false)
      TEST_EQUAL(ranges[0].first == 0 && ranges[0].second == 0, true)
      for (Size r = 1; r < ranges.size(); ++r)
      {
        TEST_EQUAL(ranges[r].first, ranges[r - 1].second)
        TEST_EQUAL(at_end(ranges[r].second), true)
      }
      return num_done;
    };
    Size handled = fi.querySpectraOnGPU(spectra, db, electron_ions, sms, done, batch_done);
    TEST_EQUAL(check(handled), num_spectra)
    TEST_EQUAL(ranges.back().second, num_spectra)
    // With 'always', a batch that fails twice is an error. With 'auto', the search goes on:
    FragmentIndex_test::hooks().batch_fault_every = 1;
    TEST_EXCEPTION(Exception::InvalidParameter, fi.querySpectraOnGPU(spectra, db, electron_ions, sms, done, batch_done))
    p.setValue("gpu", "auto");
    fi.setParameters(p);
    // Of every third batch, the first attempt fails; of every sixth, the second one too. Those spectra are left to the
    // caller, and the device stays.
    FragmentIndex_test::hooks().batch_fault_every = 3;
    Size left = 0;
    for (int query = 0; query < 4; ++query)
    {
      ranges.clear();
      handled = fi.querySpectraOnGPU(spectra, db, electron_ions, sms, done, batch_done);
      left += num_spectra - check(handled);
      TEST_EQUAL(ranges.back().second, num_spectra)
    }
    TEST_EQUAL(left > 0, true) // (of the 16 batches two or three)
    FragmentIndex_test::resetHooks();
    ranges.clear();
    handled = fi.querySpectraOnGPU(spectra, db, electron_ions, sms, done, batch_done);
    TEST_EQUAL(check(handled), num_spectra)
    // Every attempt fails. After three batches in a row, the device is given up.
    FragmentIndex_test::hooks().batch_fault_every = 1;
    ranges.clear();
    handled = fi.querySpectraOnGPU(spectra, db, electron_ions, sms, done, batch_done);
    TEST_EQUAL(check(handled), 0)
    TEST_EQUAL(ranges.back().second >= ends[2], true) // three batches and at most the one on its way then
    FragmentIndex_test::resetHooks();
    ranges.clear();
    TEST_EQUAL(fi.querySpectraOnGPU(spectra, db, electron_ions, sms, done, batch_done), 0)
    TEST_EQUAL(ranges.empty(), true)
  }
  else SKIPPED_WITHOUT_GPU
  FragmentIndex_test::resetHooks();
}
END_SECTION

START_SECTION(([EXTRA] querySpectraOnGPU() without fragments, once every device is given up: the fragments are indexed on the host in their place, once for all queries, or the caller decides the parts of the database again if the host cannot hold them))
{
  const std::vector<FASTAFile::FASTAEntry> db{
    {"P1", "", "MKACDEFMGNRHILNPQSTVWYAKMLDENQRT"},
    {"P2", "", "GSAMTNPEDLRKVEACDEFMGNRHYSQLKDWM"},
    {"P3", "", "MSTTQNDLKEEAMRLAGVHCDFNPRSTWYQME"}};
  Param p = FragmentIndex().getParameters();
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 7);
  p.setValue("peptide:max_size", 25);
  p.setValue("fragment:min_matched_ions", 2);
  p.setValue("ions:electron_ions", "true"); // (no fragment index on a device holds these)
  p.setValue("modifications:variable", std::vector<std::string>{"Oxidation (M)"});
  p.setValue("gpu", "off");
  FragmentIndex cpu;
  cpu.setParameters(p);
  cpu.build(db);
  TEST_EQUAL(cpu.searchesOnGPU(), false)
  MSExperiment spectra;
  TheoreticalSpectrumGenerator tsg;
  const Size num_spectra = 200;
  for (Size i = 0; i < num_spectra; ++i)
  {
    const AASequence sequence = cpu.reconstructModifiedSequence(cpu.getPeptides()[(i * 7919) % cpu.getPeptides().size()], db);
    PeakSpectrum theo;
    tsg.getSpectrum(theo, sequence, 1, 1);
    MSSpectrum spectrum(theo);
    Precursor precursor;
    precursor.setMZ(sequence.getMZ(2));
    precursor.setCharge(2);
    spectrum.setPrecursors({precursor});
    spectrum.setMSLevel(2);
    spectra.addSpectrum(spectrum);
  }
  std::vector<char> electron_ions(num_spectra);
  for (Size i = 0; i < num_spectra; ++i) { electron_ions[i] = i % 2; }
  // the spectra to which querySpectrum() gives other hits than the index of a search on the CPU
  const auto differ = [&](FragmentIndex& index)
  {
    Size n = 0;
    for (Size i = 0; i < num_spectra; ++i)
    {
      FragmentIndex::SpectrumMatchesTopN hits, expected;
      index.querySpectrum(spectra[i], db, hits, electron_ions[i]);
      cpu.querySpectrum(spectra[i], db, expected, electron_ions[i]);
      n += expected.hits_.empty() || !std::equal(expected.hits_.begin(), expected.hits_.end(), hits.hits_.begin(), hits.hits_.end(), [](const auto& a, const auto& b)
      {
        return std::tie(a.num_matched_, a.precursor_charge_, a.isotope_error_, a.peptide_idx_)
               == std::tie(b.num_matched_, b.precursor_charge_, b.isotope_error_, b.peptide_idx_);
      });
    }
    return n;
  };
  const auto query = [&](FragmentIndex& index) // the spectra in one batch
  {
    std::vector<FragmentIndex::SpectrumMatchesTopN> sms;
    std::vector<char> done;
    return index.querySpectraOnGPU(spectra, db, electron_ions, sms, done);
  };
  p.setValue("gpu", "auto");
  FragmentIndex fi;
  fi.setParameters(p);
  FragmentIndex_test::hooks().small_auto = true; // 'auto' leaves out the fragments of this small database
  fi.build(db);
  if (fi.isWithoutFragments())
  {
    TEST_EQUAL(fi.searchesOnGPU(), true)
    TEST_EQUAL(query(fi), num_spectra)
    TEST_EQUAL(fi.hostReady(), false)
    // Six queries at a time, whose batches all fail: the device is given up after three. Every query that finds it so
    // returns with the host index, which one of them builds.
    FragmentIndex_test::hooks().batch_fault_every = 1;
    std::ostringstream log; // of all threads
    getGlobalLogInfo().insert(log);
    std::atomic<Size> handled {0};
    {
      std::vector<std::thread> queries;
      for (int q = 0; q < 6; ++q) queries.emplace_back([&]() { handled += query(fi); });
      for (std::thread& q : queries) q.join();
    }
    getGlobalLogInfo().remove(log);
    FragmentIndex_test::hooks().batch_fault_every = 0;
    const std::string text = log.str(), built = "Host index in place of the GPU";
    const size_t at = text.find(built);
    TEST_EQUAL(at != std::string::npos && text.find(built, at + 1) == std::string::npos, true)
    TEST_EQUAL(handled, 0)
    TEST_EQUAL(fi.hostReady(), true)
    TEST_EQUAL(fi.isWithoutFragments(), true)
    TEST_EQUAL(fi.searchesOnGPU(), false)
    TEST_EQUAL(fi.getNumFragments(), cpu.getNumFragments())
    TEST_EQUAL(differ(fi), 0)
    TEST_EQUAL(query(fi), 0)

    // The device is lost while the fragments are being indexed beside it: the query waits for that index, or, if its build
    // is given up, indexes them itself
    for (const bool given_up : {false, true})
    {
      FragmentIndex lost;
      lost.setParameters(p);
      lost.build(db);
      FragmentIndex_test::hooks().host_hold = 1; // (that build waits up to so many seconds for abandonHost())
      std::thread host([&]() { lost.indexFragmentsOnHost(db, [](Size) { return true; }); });
      while (!lost.hostBegun()) { std::this_thread::yield(); }
      FragmentIndex_test::hooks().batch_fault_every = 1;
      if (given_up) { lost.abandonHost(); }
      for (int batch = 0; batch < 3; ++batch) { query(lost); }
      TEST_EQUAL(lost.hostReady(), true)
      TEST_EQUAL(differ(lost), 0)
      host.join();
      FragmentIndex_test::hooks().batch_fault_every = 0;
      FragmentIndex_test::hooks().host_hold = 0;
    }

    // The host cannot hold the fragments: the search goes on without an index (slowly), or the caller plans again
    for (const bool replan : {false, true})
    {
      FragmentIndex lost;
      lost.setParameters(p);
      if (replan) { lost.replanIfGPULost(); }
      lost.build(db);
      FragmentIndex_test::hooks().batch_fault_every = 1;
      FragmentIndex_test::hooks().no_host_index = true;
      bool thrown = false, lost_device = false;
      try { for (int batch = 0; batch < 3; ++batch) { query(lost); } }
      catch (const FragmentIndex::GPUMemoryTaken& taken)
      {
        thrown = true;
        lost_device = taken.lost;
      }
      TEST_EQUAL(thrown, replan)
      TEST_EQUAL(lost_device, replan)
      TEST_EQUAL(lost.hostBegun(), false)
      TEST_EQUAL(lost.hostReady(), false)
      TEST_EQUAL(differ(lost), 0)
      FragmentIndex_test::hooks().batch_fault_every = 0;

      // so do the setup of a device that fails, and a device with too little free memory, in the build
      FragmentIndex_test::hooks().setup_fault = true;
      thrown = lost_device = false;
      try { lost.build(db); }
      catch (const FragmentIndex::GPUMemoryTaken& taken)
      {
        thrown = true;
        lost_device = taken.lost;
      }
      TEST_EQUAL(thrown && lost_device, replan)
      FragmentIndex_test::hooks().setup_fault = false;
      FragmentIndex_test::hooks().free_peptides = 1;
      if (replan) { TEST_EXCEPTION(FragmentIndex::GPUMemoryTaken, lost.build(db)) }
      // (a host that holds the fragments indexes them: nothing to plan again)
      FragmentIndex_test::hooks().no_host_index = false;
      lost.build(db);
      TEST_EQUAL(lost.isWithoutFragments(), false)
      TEST_EQUAL(differ(lost), 0)
      FragmentIndex_test::hooks().free_peptides = std::numeric_limits<size_t>::max();

      // The setup of the device fails and the host holds the fragments: they are indexed there. A caller that split the
      // database for the device plans again, as the CPU searches it whole
      FragmentIndex_test::hooks().setup_fault = true;
      for (const bool split_for_gpu : {false, true})
      {
        if (replan) { lost.replanIfGPULost(split_for_gpu); }
        thrown = lost_device = false;
        try { lost.build(db); }
        catch (const FragmentIndex::GPUMemoryTaken& taken)
        {
          thrown = true;
          lost_device = taken.lost;
        }
        TEST_EQUAL(thrown, replan && split_for_gpu)
        TEST_EQUAL(lost_device, thrown)
        if (!thrown) { TEST_EQUAL(lost.isWithoutFragments(), false) }
      }
      FragmentIndex_test::hooks().setup_fault = false;
    }
  }
  else SKIPPED_WITHOUT_GPU
  FragmentIndex_test::resetHooks();
}
END_SECTION

START_SECTION(([EXTRA] querySpectraOnGPU() without fragments: a batch with a spectrum whose windows do not fit the shared memory, spectra over the edge to one more block per SM and small ones))
{
  // Only with a GPU backend and a device. A block of the CUDA counting kernel keeps the windows of its query in its shared
  // memory. A launch gets the shared memory of its query with the most windows, and the more that is, the fewer blocks
  // stay resident per SM. A batch is therefore counted in up to three launches: the queries whose windows do not fit the
  // shared memory of a block (by a kernel that reads them from the device memory), of the others those over the edge to
  // one more block per SM if they hold less than half of the peptides, and the rest. Here: 60 theoretical spectra (at most
  // 96 windows each), three with 1,500, 4,000 and 9,000 more peaks (2,200, 5,900 and 13,300 windows) and one with 20,000
  // more (29,500 windows; the 227 KiB of an H100 hold 23,000). The hits are those of querySpectrum(), in one batch and for
  // each spectrum alone, and the 63 other spectra are launched as in a batch without the dense one.
  const std::vector<FASTAFile::FASTAEntry> db{
    {"P1", "", "MKACDEFMGNRHILNPQSTVWYAKMLDENQRT"},
    {"P2", "", "GSAMTNPEDLRKVEACDEFMGNRHYSQLKDWM"},
    {"P3", "", "MSTTQNDLKEEAMRLAGVHCDFNPRSTWYQME"}};
  Param p = FragmentIndex().getParameters();
  p.setValue("gpu", "always");
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 7);
  p.setValue("peptide:max_size", 25);
  p.setValue("fragment:min_matched_ions", 2);
  FragmentIndex reference;
  reference.setParameters(p);
  bool device = true;
  try { reference.build(db); }
  catch (const Exception::InvalidParameter&) { device = false; }
  if (device && reference.isWithoutFragments())
  {
    MSExperiment spectra;
    TheoreticalSpectrumGenerator tsg;
    const std::vector<Size> more{1500, 4000, 9000, 20000}; // peaks between m/z 150 and 1950 of the last four spectra
    const Size num_spectra = 60 + more.size();
    for (Size i = 0; i < num_spectra; ++i)
    {
      const AASequence sequence = reference.reconstructModifiedSequence(reference.getPeptides()[(i * 7919) % reference.getPeptides().size()], db);
      PeakSpectrum theo;
      tsg.getSpectrum(theo, sequence, 1, 1);
      MSSpectrum spectrum;
      for (const Peak1D& peak : theo) spectrum.push_back(peak);
      if (i + more.size() >= num_spectra)
      {
        const Size n = more[i + more.size() - num_spectra];
        for (Size k = 0; k < n; ++k) spectrum.emplace_back(150.0 + 1800.0 * double(k) / double(n), 1.0f);
        spectrum.sortByPosition();
      }
      Precursor precursor;
      precursor.setMZ(sequence.getMZ(2));
      precursor.setCharge(2);
      spectrum.setPrecursors({precursor});
      spectrum.setMSLevel(2);
      spectra.addSpectrum(spectrum);
    }
    using Hits = std::vector<std::tuple<uint32_t, uint16_t, int16_t, Size>>;
    const auto hits = [](const FragmentIndex::SpectrumMatchesTopN& sms)
    {
      Hits result;
      for (const auto& hit : sms.hits_) result.emplace_back(hit.num_matched_, hit.precursor_charge_, hit.isotope_error_, hit.peptide_idx_);
      return result;
    };
    std::vector<Hits> expected(num_spectra);
    Size with_hits = 0;
    for (Size i = 0; i < num_spectra; ++i)
    {
      FragmentIndex::SpectrumMatchesTopN sms;
      reference.querySpectrum(spectra[i], db, sms, false);
      expected[i] = hits(sms);
      with_hits += !expected[i].empty();
    }
    TEST_EQUAL(with_hits, num_spectra)

    // What the CUDA counter launched, from the debug line of its device (found: false with another backend): the blocks
    // with 1 to 4 of them per SM, the most windows of a query in such a launch, and the blocks of the denser queries
    struct Launched
    {
      unsigned long blocks[4] = {}, dense = 0, limit = 0;
      long windows[4] = {};
      bool found = false;
    };
    // The spectra [0, n) in one batch of an index of their own: the spectra that differ from expected, and its launches
    const auto search = [&](const Size n, Size& differ)
    {
      MSExperiment batch;
      for (Size i = 0; i < n; ++i) batch.addSpectrum(spectra[i]);
      const std::vector<char> electron_ions(n, 0);
      std::ostringstream log;
      getGlobalLogDebug().insert(log);
      {
        FragmentIndex fi;
        fi.setParameters(p);
        fi.build(db);
        std::vector<FragmentIndex::SpectrumMatchesTopN> sms;
        std::vector<char> done;
        TEST_EQUAL(fi.querySpectraOnGPU(batch, db, electron_ions, sms, done, [](Size, Size) {}), n)
        differ = 0;
        for (Size i = 0; i < n; ++i) differ += i >= sms.size() || hits(sms[i]) != expected[i];
      } // (the device logs its launches when its index goes)
      getGlobalLogDebug().remove(log);
      const std::string text = log.str();
      Launched l; // (a line per device: the blocks of all of them, the edges of the first, which takes a single batch)
      for (Size at = text.find("counting kernel: "); at != std::string::npos; at = text.find("counting kernel: ", at + 1))
      {
        Launched d;
        if (std::sscanf(text.c_str() + at, "counting kernel: %lu, %lu, %lu and %lu blocks launched with 1, 2, 3 and 4 of them per SM "
                        "(queries of up to %ld, %ld, %ld and %ld windows), %lu for queries of more than %lu windows", &d.blocks[0],
                        &d.blocks[1], &d.blocks[2], &d.blocks[3], &d.windows[0], &d.windows[1], &d.windows[2], &d.windows[3], &d.dense,
                        &d.limit) != 10) continue;
        if (!l.found) l = d;
        else
        {
          for (int b = 0; b < 4; ++b) l.blocks[b] += d.blocks[b];
          l.dense += d.dense;
        }
        l.found = true;
      }
      return l;
    };
    Size differ = 0, differ_others = 0, differ_two = 0, differ_alone = 0;
    const Launched all = search(num_spectra, differ), others = search(num_spectra - 1, differ_others);
    FragmentIndex_test::hooks().devices = 2; // (two counters on the device: each logs its line, the first takes the batch)
    const Launched two = search(num_spectra, differ_two);
    FragmentIndex_test::hooks().devices = 0;
    TEST_EQUAL(differ, 0)
    TEST_EQUAL(differ_others, 0)
    TEST_EQUAL(differ_two, 0)
    for (Size i = 0; i < num_spectra; ++i)
    {
      MSExperiment one;
      one.addSpectrum(spectra[i]);
      std::vector<FragmentIndex::SpectrumMatchesTopN> sms;
      std::vector<char> done;
      differ_alone += reference.querySpectraOnGPU(one, db, std::vector<char>(1, 0), sms, done, [](Size, Size) {}) != 1 || hits(sms[0]) != expected[i];
    }
    TEST_EQUAL(differ_alone, 0)
    TEST_EQUAL(all.found, others.found)
    if (all.found && others.found)
    {
      TEST_EQUAL(all.dense > others.dense, true) // the dense spectrum is counted on the device, without its windows in the shared memory
      TEST_EQUAL(two.dense, all.dense) // the launches of a search with several devices are those of all its devices
      Size classes = 0; // of the launches of the others
      for (int b = 0; b < 4; ++b)
      {
        TEST_EQUAL(all.windows[b], others.windows[b])
        TEST_EQUAL(all.blocks[b], others.blocks[b]) // the others are launched as without it
        TEST_EQUAL(two.blocks[b], all.blocks[b])
        classes += others.blocks[b] > 0;
      }
      // (a device that keeps two blocks per SM for the small spectra, as all since Ampere: they are not launched with the
      // shared memory of the spectra with thousands of windows. On an H100 the one with 13,300 is launched by itself.)
      if (others.windows[1] >= 96) { TEST_EQUAL(classes >= 2, true) }
    }
  }
  else SKIPPED_WITHOUT_GPU
  FragmentIndex_test::resetHooks();
}
END_SECTION

START_SECTION(([EXTRA] startGPUContext(): the device is chosen on a thread of its own, as build() would choose it))
{
  const std::vector<FASTAFile::FASTAEntry> db{
    {"P1", "", "MKACDEFMGNRHILNPQSTVWYAKMLDENQRT"},
    {"P2", "", "GSAMTNPEDLRKVEACDEFMGNRHYSQLKDWM"}};
  FragmentIndex plain;
  Param p = plain.getParameters();
  p.setValue("gpu", "always"); // (leaves out the fragments with a GPU backend and a device, else build() fails)
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 7);
  p.setValue("peptide:max_size", 25);
  p.setValue("fragment:min_matched_ions", 2);
  p.setValue("modifications:variable", std::vector<std::string>{"Oxidation (M)"});
  plain.setParameters(p);
  bool device = true;
  try { plain.build(db); }
  catch (const Exception::InvalidParameter&) { device = false; }

  FragmentIndex early;
  early.setParameters(p);
  early.startGPUContext(p);
  bool early_device = true;
  try { early.build(db); }
  catch (const Exception::InvalidParameter&) { early_device = false; }
  TEST_EQUAL(early_device, device)
  TEST_EQUAL(early.isWithoutFragments(), plain.isWithoutFragments())
  if (device && early.isWithoutFragments())
  {
    TEST_EQUAL(early.getPeptides().size(), plain.getPeptides().size())
    MSExperiment spectra;
    TheoreticalSpectrumGenerator tsg;
    for (Size i = 0; i < 50; ++i)
    {
      const AASequence sequence = early.reconstructModifiedSequence(early.getPeptides()[(i * 7919) % early.getPeptides().size()], db);
      PeakSpectrum theo;
      tsg.getSpectrum(theo, sequence, 1, 1);
      MSSpectrum spectrum(theo);
      Precursor precursor;
      precursor.setMZ(sequence.getMZ(2));
      precursor.setCharge(2);
      spectrum.setPrecursors({precursor});
      spectrum.setMSLevel(2);
      spectra.addSpectrum(spectrum);
    }
    const std::vector<char> electron_ions(spectra.size(), 0);
    std::vector<FragmentIndex::SpectrumMatchesTopN> sms;
    std::vector<char> done;
    // the hits on the device are those of querySpectrum(); also after a rebuild, on the device chosen before
    for (int build = 0; build < 2; ++build)
    {
      if (build == 1) { early.clear(); early.build(db); }
      TEST_EQUAL(early.querySpectraOnGPU(spectra, db, electron_ions, sms, done), spectra.size())
      Size differ = 0;
      for (Size i = 0; i < spectra.size(); ++i)
      {
        FragmentIndex::SpectrumMatchesTopN expected;
        early.querySpectrum(spectra[i], db, expected, false);
        differ += expected.hits_.size() != sms[i].hits_.size();
        for (Size h = 0; h < expected.hits_.size() && h < sms[i].hits_.size(); ++h)
        {
          differ += expected.hits_[h].peptide_idx_ != sms[i].hits_[h].peptide_idx_ || expected.hits_[h].num_matched_ != sms[i].hits_[h].num_matched_;
        }
      }
      TEST_EQUAL(differ, 0)
    }
  }
  else SKIPPED_WITHOUT_GPU
  // 'gpu' = 'off': no thread, and the fragments are indexed
  p.setValue("gpu", "off");
  FragmentIndex off;
  off.startGPUContext(p);
  off.build(db);
  TEST_EQUAL(off.isWithoutFragments(), false)
  TEST_EQUAL(off.getNumFragments() > 0, true)
}
END_SECTION

START_SECTION((Size databaseParts(const std::function<VerSEResources::SearchSize(Size)>& largest_part, size_t memory_whole, size_t memory_parts, size_t& index_memory, size_t* by_total = nullptr, size_t reserve = 0, bool parts_for_index = true) const))
{
  using R = VerSEResources;
  const size_t GiB = size_t(1) << 30;
  // A closed search whose index takes 26.6 GB on the CPU (above the 8 GiB that are decided without asking the GPU) and
  // that needs 6.1 GiB on a device; its parts are alike
  const R::SearchSize whole{200000000, 2000000000, 100000000};
  const auto part = [&whole](const Size n) { return R::SearchSize{whole.peptides / n, whole.fragments / n, whole.residues / n}; };
  Param p = FragmentIndex().getParameters();
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 7);
  p.setValue("peptide:max_size", 25);
  size_t index_memory = 0;
  {
    // without the GPU: the parts that the memory of the CPU holds
    p.setValue("gpu", "off");
    FragmentIndex off;
    off.setParameters(p);
    TEST_EQUAL(off.databaseParts(part, 100 * GiB, 100 * GiB, index_memory), 1)
    TEST_EQUAL(index_memory, R::indexMemory(whole, false))
    TEST_EQUAL(off.databaseParts(part, 10 * GiB, 10 * GiB, index_memory), 3)
    TEST_EQUAL(index_memory, R::indexMemory(whole, false))
  }
  const std::vector<FASTAFile::FASTAEntry> db{
    {"P1", "", "MKACDEFMGNRHILNPQSTVWYAKMLDENQRT"},
    {"P2", "", "GSAMTNPEDLRKVEACDEFMGNRHYSQLKDWM"}};
  p.setValue("gpu", "always"); // (leaves out the fragments with a GPU backend and a device, else build() fails)
  bool device = true;
  {
    FragmentIndex plain;
    plain.setParameters(p);
    try { plain.build(db); }
    catch (const Exception::InvalidParameter&) { device = false; }
    device = device && plain.isWithoutFragments();
  }
  if (device)
  {
    FragmentIndex::releaseGPUs(); // no GPU context of this process is left, and none counts as chosen
    p.setValue("gpu", "auto");
    std::ostringstream log; // of all threads
    getGlobalLogDebug().insert(log);
    size_t by_total = 0;
    {
      FragmentIndex asked;
      asked.setParameters(p);
      const Size parts = asked.databaseParts(part, 100 * GiB, 100 * GiB, index_memory, &by_total);
      // a device with four times the 6.1 GiB holds the whole search by its total memory; a smaller one is asked for its
      // free memory, as before (and the CPU holds the search if the device does not)
      TEST_EQUAL(by_total > 0, log.str().find("without a GPU context") != std::string::npos)
      if (by_total > 0)
      {
        TEST_EQUAL(parts, 1)
        TEST_EQUAL(index_memory, R::indexMemory(whole, true))
      }
      else { TEST_EQUAL(parts >= 1, true) }
    }
    // A question answered by the total memory chose no device: the context thread of a search that then stays on the
    // CPU (too few fragments for 'auto') is the only one that did, and gives its context up.
    {
      FragmentIndex small;
      small.setParameters(p);
      small.startGPUContext(p);
      std::this_thread::sleep_for(std::chrono::milliseconds(300)); // (the thread asks the device after 50 ms)
      small.build(db);
      TEST_EQUAL(small.isWithoutFragments(), false)
    } // (waits for the thread)
    getGlobalLogDebug().remove(log);
    const std::string text = log.str();
    // (a thread that started after build() decided made no GPU call: nothing to give up then)
    if (by_total && text.find("GPU context thread done") != std::string::npos && text.find(": device ") != std::string::npos)
    {
      TEST_EQUAL(text.find("GPU context of device") != std::string::npos, true)
    }

    // The same with a device of 64 GiB of which other processes hold all but 4.2 GiB (the test hooks): the memory for
    // 80 million of the 200 million peptides, next to the reserve.
    FragmentIndex_test::hooks().total_memory = 64 * GiB;
    FragmentIndex_test::hooks().free_peptides = 80000000;
    FragmentIndex taken;
    taken.setParameters(p);
    size_t total = 0;
    // by the total memory, one part (the build then finds that it does not fit, below); the host holds the index of the
    // device, not that of the CPU (26.6 GB)
    if (!R::GPU_SHARES_MEMORY) FragmentIndex_test::hooks().device_index = -1; // (the fragment index that VerSEResources decides)
    TEST_EQUAL(taken.databaseParts(part, 20 * GiB, 20 * GiB, index_memory, &total), 1)
    FragmentIndex_test::hooks().device_index = 0;
    TEST_EQUAL(total > 0, true)
    TEST_EQUAL(total >= R::deviceIndexMemory(whole), !R::GPU_SHARES_MEMORY) // (with the fragment index of a device with memory of its own)
    TEST_EQUAL(index_memory, R::indexMemory(whole, true))
    // by the free memory (no by_total, as a search asks after GPUMemoryTaken): three parts on the device (more, or those
    // of the CPU, should the device of the test have less free memory than the hook leaves)
    TEST_EQUAL(taken.databaseParts(part, 20 * GiB, 20 * GiB, index_memory) > 1, true)
    // A database that the memory of the host splits is split by the free memory of the device at once: a quarter of
    // the 64 GiB would hold two parts, the free memory does not
    for (const size_t host : {6 * GiB, 3 * GiB})
    {
      total = 1;
      const Size parts = taken.databaseParts(part, host, host, index_memory, &total);
      TEST_EQUAL(total, 0)
      TEST_EQUAL(parts, taken.databaseParts(part, host, host, index_memory))
      TEST_EQUAL(parts > 2, true)
    }
    // an open search is never decided by the total memory
    {
      Param open = p;
      open.setValue("precursor:mass_tolerance_unit", "Da");
      open.setValue("precursor:mass_tolerance_lower", 150.0);
      open.setValue("precursor:mass_tolerance_upper", 500.0);
      FragmentIndex wide;
      wide.setParameters(open);
      total = 1;
      wide.databaseParts(part, 100 * GiB, 100 * GiB, index_memory, &total);
      TEST_EQUAL(total, 0)
    }

    // build() after such a decision (startGPUContext() with one_part_by_total), on a device whose free memory holds no
    // index (the reserve alone): GPUMemoryTaken, once, instead of the error of 'always' or the index on the CPU
    FragmentIndex_test::hooks().free_peptides = 0;
    p.setValue("gpu", "always");
    {
      FragmentIndex replan;
      replan.startGPUContext(p, true);
      TEST_EXCEPTION(FragmentIndex::GPUMemoryTaken, replan.build(db))
      TEST_EQUAL(replan.isWithoutFragments(), false)
      TEST_EXCEPTION(Exception::InvalidParameter, replan.build(db)) // (the decision counts for one build)
    }
    {
      FragmentIndex as_before; // without the decision by the total memory: with the context thread and without it
      as_before.startGPUContext(p);
      TEST_EXCEPTION(Exception::InvalidParameter, as_before.build(db))
      FragmentIndex no_thread;
      no_thread.setParameters(p);
      TEST_EXCEPTION(Exception::InvalidParameter, no_thread.build(db))
    }
    {
      // 'auto' with too few fragments for the device stays on the CPU before the device is asked
      p.setValue("gpu", "auto");
      FragmentIndex few;
      few.startGPUContext(p, true);
      few.build(db);
      TEST_EQUAL(few.isWithoutFragments(), false)
      TEST_EQUAL(few.getNumFragments() > 0, true)
    }
    // a device with the memory for the peptides, but not for the fragment index that the decision counted on
    FragmentIndex_test::hooks().free_peptides = std::numeric_limits<size_t>::max();
    p.setValue("gpu", "always");
    {
      FragmentIndex no_index;
      no_index.startGPUContext(p, size_t(1) << 50);
      TEST_EXCEPTION(FragmentIndex::GPUMemoryTaken, no_index.build(db))
    }
    // a device with the memory: the decision by the total memory changes nothing
    {
      FragmentIndex fits;
      fits.startGPUContext(p, true);
      fits.build(db);
      TEST_EQUAL(fits.isWithoutFragments(), true)
    }
    FragmentIndex_test::resetHooks();

    // A device that takes its memory from the host's (Metal) and builds a fragment index: the parts are planned so that the
    // main memory holds that index as well (VerSEResources::databaseParts(), gpu_index_in_memory). A device with memory of
    // its own (CUDA) has to hold it itself. Not where the device builds no index: the hook of this test, c and z ions, or
    // a tolerance that no index takes.
    {
      const bool shared = R::GPU_SHARES_MEMORY;
      FragmentIndex_test::hooks().total_memory = 64 * GiB; // (decided by a quarter of it, if it is one part)
      FragmentIndex planned;
      planned.setParameters(p);
      // 8.9 GiB of peptides on the host and 10.4 GiB of index on the device: not in 19 GiB, whole in 20 GiB. Two parts
      // leave 8 GiB free, and a reserve of 1 GiB makes them three
      TEST_EQUAL(planned.databaseParts(part, 19 * GiB, 19 * GiB, index_memory, &total), 1)
      // (parts are planned by the free memory of the device: one of a small Mac does not hold half of this search)
      const bool holds_half = planned.databaseParts(part, 19 * GiB, 19 * GiB, index_memory) <= 2;
      FragmentIndex_test::hooks().device_index = -1; // (the index that VerSEResources decides)
      if (!shared || holds_half)
      {
        TEST_EQUAL(planned.databaseParts(part, 19 * GiB, 19 * GiB, index_memory, &total), shared ? 2 : 1)
        TEST_EQUAL(total > 0, !shared)
        TEST_EQUAL(planned.databaseParts(part, 19 * GiB, 19 * GiB, index_memory, &total, GiB), shared ? 3 : 1)
      }
      TEST_EQUAL(planned.databaseParts(part, 20 * GiB, 20 * GiB, index_memory, &total, GiB), 1)
      p.setValue("ions:add_c_ions", "true");
      planned.setParameters(p);
      TEST_EQUAL(planned.databaseParts(part, 19 * GiB, 19 * GiB, index_memory, &total), 1)
      p.setValue("ions:add_c_ions", "false");
      Param wide = p;
      wide.setValue("fragment:mass_tolerance", 0.5);
      wide.setValue("fragment:mass_tolerance_unit", "Da");
      planned.setParameters(wide);
      TEST_EQUAL(planned.databaseParts(part, 19 * GiB, 19 * GiB, index_memory, &total), 1)
      planned.setParameters(p);
      FragmentIndex_test::resetHooks();

      // The Mac Studio on 26 Dec (the numbers: VerSEAlgorithm_test, VerSEResources::databaseParts()): 84.6 GiB next to
      // the spectra, 'gpu' 'always'. (a) a quarter of the ocean database, one part, killed at 222 GiB: two parts.
      // (b) the whole database, four parts, each searched without the index: ten that keep it.
      // On a device that holds the peptides of these parts (20.8 GiB free).
      p.setValue("gpu", "always");
      planned.setParameters(p);
      const size_t memory = 212 * GiB - 8 * size_t(17100312414);
      const R::SearchSize quarter{808912611, 20294394627, 3330000000}, ocean{2625000000, 66930000000, 13300000000};
      const auto quarter_part = [&quarter](const Size n) { return R::SearchSize{quarter.peptides / n, quarter.fragments / n, quarter.residues / n}; };
      const double sharing = std::log(4.0 * 878882106 / double(ocean.peptides)) / std::log(4.0); // (the largest of four parts)
      const auto ocean_part = [&](const Size n)
      {
        const double share = std::pow(double(n), sharing) / double(n);
        return R::SearchSize{size_t(double(ocean.peptides) * share), size_t(double(ocean.fragments) * share), ocean.residues / n};
      };
      const bool holds = planned.databaseParts(quarter_part, memory, memory, index_memory) == 1
                         && planned.databaseParts(ocean_part, memory, memory, index_memory) == 4; // (no index: as planned before)
      FragmentIndex_test::hooks().device_index = -1;
      if (holds)
      {
        const Size quarter_parts = planned.databaseParts(quarter_part, memory, memory, index_memory);
        const Size ocean_parts = planned.databaseParts(ocean_part, memory, memory, index_memory);
        if (shared)
        {
          // (a GPU that builds the index builds it for up to 344 million peptides)
          TEST_EQUAL(quarter_parts, R::indexOnGPU() ? 3 : 2)
          TEST_EQUAL(ocean_parts, R::indexOnGPU() ? 15 : 10)
          TEST_EQUAL(planned.databaseParts(ocean_part, memory, memory, index_memory, nullptr, 212 * GiB / 10), 15) // (the reserve of parts)
        }
        else // 88 and 317 GiB of index on a device with at least 20.8 GiB free (an A30 would need more parts for the second)
        {
          TEST_TRUE(quarter_parts >= 1 && quarter_parts <= R::GPU_MAX_INDEXED_PARTS)
          TEST_TRUE(ocean_parts >= 4 && ocean_parts <= R::GPU_MAX_INDEXED_PARTS)
        }
        // No more parts for the sake of the index of the device: as without it, but where it takes the main memory
        TEST_EQUAL(planned.databaseParts(quarter_part, memory, memory, index_memory, nullptr, 0, false), shared ? 2 : 1)
        TEST_EQUAL(planned.databaseParts(ocean_part, memory, memory, index_memory, nullptr, 0, false), shared ? 10 : 4)
      }
    }
    FragmentIndex_test::resetHooks();
    FragmentIndex::releaseGPUs();
  }
  else SKIPPED_WITHOUT_GPU
}
END_SECTION

START_SECTION(([EXTRA] build() without fragments sets the device up: with 'gpu' 'always', a setup that fails fails build()))
{
  const std::vector<FASTAFile::FASTAEntry> db{
    {"P1", "", "MKACDEFMGNRHILNPQSTVWYAKMLDENQRT"},
    {"P2", "", "GSAMTNPEDLRKVEACDEFMGNRHYSQLKDWM"}};
  Param p = FragmentIndex().getParameters();
  p.setValue("gpu", "always"); // (leaves out the fragments with a GPU backend and a device, else build() fails)
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 7);
  p.setValue("peptide:max_size", 25);
  FragmentIndex plain;
  plain.setParameters(p);
  bool device = true;
  try { plain.build(db); }
  catch (const Exception::InvalidParameter&) { device = false; }
  if (device && plain.isWithoutFragments())
  {
    FragmentIndex_test::hooks().setup_fault = true;
    FragmentIndex faulty;
    faulty.setParameters(p);
    TEST_EXCEPTION(Exception::InvalidParameter, faulty.build(db))
    TEST_EQUAL(faulty.isBuild(), false)
    FragmentIndex_test::resetHooks();
  }
  else SKIPPED_WITHOUT_GPU
}
END_SECTION

START_SECTION(([EXTRA] build() with 'gpu' 'auto', a device whose setup fails and a host that cannot hold the fragments: the GPU context is given up, and a rebuild tries a device again))
{
  const std::vector<FASTAFile::FASTAEntry> db{
    {"P1", "", "MKACDEFMGNRHILNPQSTVWYAKMLDENQRT"},
    {"P2", "", "GSAMTNPEDLRKVEACDEFMGNRHYSQLKDWM"}};
  Param p = FragmentIndex().getParameters();
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 7);
  p.setValue("peptide:max_size", 25);
  p.setValue("fragment:min_matched_ions", 2);
  p.setValue("gpu", "always"); // (leaves out the fragments with a GPU backend and a device, else build() fails)
  MSExperiment spectra;
  bool device = true;
  {
    FragmentIndex plain;
    plain.setParameters(p);
    try { plain.build(db); }
    catch (const Exception::InvalidParameter&) { device = false; }
    device = device && plain.isWithoutFragments();
    TheoreticalSpectrumGenerator tsg;
    for (Size i = 0; device && i < 20; ++i)
    {
      const AASequence sequence = plain.reconstructModifiedSequence(plain.getPeptides()[(i * 7919) % plain.getPeptides().size()], db);
      PeakSpectrum theo;
      tsg.getSpectrum(theo, sequence, 1, 1);
      MSSpectrum spectrum(theo);
      Precursor precursor;
      precursor.setMZ(sequence.getMZ(2));
      precursor.setCharge(2);
      spectrum.setPrecursors({precursor});
      spectrum.setMSLevel(2);
      spectra.addSpectrum(spectrum);
    }
  } // (no index is on a device from here on: the GPU contexts are released below)
  if (device)
  {
    p.setValue("gpu", "auto");
    // CUDA gives up the context of a device that a search does not use after all; Metal has none
    const bool gives_up = contextGivenUp(p, db) == 1;
    const std::vector<char> electron_ions(spectra.size(), 0);
    std::vector<FragmentIndex::SpectrumMatchesTopN> sms;
    std::vector<char> done;

    FragmentIndex::releaseGPUs();
    FragmentIndex_test::hooks().small_auto = true;    // 'auto' leaves out the fragments of this small database
    FragmentIndex_test::hooks().no_host_index = true; // the host cannot hold them
    FragmentIndex_test::hooks().setup_fault = true;
    std::ostringstream log; // of all threads
    getGlobalLogDebug().insert(log);
    FragmentIndex index;
    index.setParameters(p);
    index.startGPUContext(p);
    index.build(db);
    getGlobalLogDebug().remove(log);
    // searched on the CPU without a fragment index: no device, and the context that the thread made is gone
    TEST_EQUAL(index.isWithoutFragments(), true)
    TEST_EQUAL(index.getNumFragments(), 0)
    TEST_EQUAL(index.querySpectraOnGPU(spectra, db, electron_ions, sms, done), 0)
    if (gives_up) { TEST_EQUAL(log.str().find("GPU context of device") != std::string::npos, true) }
    // A rebuild (VerSE: for the ions of electron-activated spectra) asks for a device again, whose setup works now: the
    // fragments are not indexed on the CPU, which holds them no better than before
    FragmentIndex_test::hooks().setup_fault = false;
    index.clear();
    index.build(db);
    TEST_EQUAL(index.isWithoutFragments(), true)
    TEST_EQUAL(index.getNumFragments(), 0)
    TEST_EQUAL(index.querySpectraOnGPU(spectra, db, electron_ions, sms, done), spectra.size())
    FragmentIndex_test::resetHooks();
  }
  else SKIPPED_WITHOUT_GPU
}
END_SECTION

START_SECTION((void indexFragmentsOnHost(const std::vector<FASTAFile::FASTAEntry>& fasta_entries, const std::function<bool(Size)>& fits)))
{
  // Only with a GPU backend and a device that has no fragment index ('gpu' 'auto'): the fragments indexed on the host beside
  // it give querySpectrum() the hits of the index of a search on the CPU, the cores share a query with the device (Shared),
  // and an abandoned build leaves the search to the device. 16 proteins, of which the last 8 repeat half of the first 8:
  // more peptides than a portion of the build takes, and repeated peptidoforms for peptide:deduplicate.
  std::vector<FASTAFile::FASTAEntry> db;
  uint32_t random = 12345;
  for (Size protein = 0; protein < 16; ++protein)
  {
    std::string sequence;
    for (Size i = 0; i < 60; ++i)
    {
      random = random * 1664525u + 1013904223u;
      sequence += "ACDEFGHIKLMNPQRSTVWY"[(random >> 16) % 20];
    }
    if (protein >= 8) sequence.replace(0, 30, db[protein - 8].sequence, 15, 30);
    db.push_back({"P" + std::to_string(protein), "", sequence});
  }
  Param p = FragmentIndex().getParameters();
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 7);
  p.setValue("peptide:max_size", 25);
  p.setValue("precursor:min_charge", 1);
  p.setValue("precursor:max_charge", 4);
  p.setValue("precursor:isotope_error_min", -1);
  p.setValue("precursor:isotope_error_max", 2);
  p.setValue("fragment:min_matched_ions", 2);
  p.setValue("modifications:fixed", std::vector<std::string>{"Carbamidomethyl (C)"});
  p.setValue("modifications:variable", std::vector<std::string>{"Oxidation (M)"});
  using Hooks = FragmentIndex_test::Hooks;
  using Hits = std::vector<std::tuple<uint32_t, uint16_t, int16_t, Size>>;
  const auto hits = [](const FragmentIndex::SpectrumMatchesTopN& sms)
  {
    Hits result;
    for (const auto& hit : sms.hits_) result.emplace_back(hit.num_matched_, hit.precursor_charge_, hit.isotope_error_, hit.peptide_idx_);
    return result;
  };
  for (const bool deduplicate : {false, true})
  {
    p.setValue("peptide:deduplicate", deduplicate ? "true" : "false");
    Param off = p, automatic = p;
    off.setValue("gpu", "off");
    automatic.setValue("gpu", "auto");
    FragmentIndex cpu; // the index of a search on the CPU
    cpu.setParameters(off);
    cpu.build(db);
    // A new index of @p parameters, built with the hooks @p set: 'auto' leaves out the fragments of this small database,
    // the device builds no fragment index (resetHooks()), and the host indexes the fragments beside it if @p fits says so
    const std::function<bool(Size)> yes = [](Size) { return true; };
    const auto build = [&](const Param& parameters, const std::function<void(Hooks&)>& set = {}, const std::function<bool(Size)>& fits = {})
    {
      FragmentIndex_test::hooks().small_auto = true;
      if (set) set(FragmentIndex_test::hooks());
      auto index = std::make_unique<FragmentIndex>();
      index->setParameters(parameters);
      index->build(db);
      index->indexFragmentsOnHost(db, fits ? fits : yes);
      FragmentIndex_test::resetHooks();
      return index;
    };
    FragmentIndex_test::hooks().small_auto = true;
    const auto beside = std::make_unique<FragmentIndex>();
    beside->setParameters(automatic);
    beside->build(db);
    FragmentIndex_test::resetHooks();
    if (!beside->isWithoutFragments()) // (no GPU backend, or no device: the fragments are indexed for the CPU)
    {
      TEST_EQUAL(beside->hostFragmentsBeside(), 0)
      SKIPPED_WITHOUT_GPU
      break;
    }
    TEST_EQUAL(beside->hostBegun() || beside->hostReady(), false)
    TEST_EQUAL(beside->hostFragmentsBeside() >= cpu.getNumFragments(), true) // (an upper bound)
    // asked once whether the memory holds them, with their number, when the device can be searched and none is indexed yet
    std::vector<Size> counted;
    beside->indexFragmentsOnHost(db, [&](const Size fragments)
    {
      counted.push_back(fragments);
      return beside->isBuild() && beside->hostBegun() && !beside->hostReady() && beside->getNumFragments() == 0;
    });
    TEST_EQUAL(counted.size(), 1)
    TEST_EQUAL(counted.empty() ? 0 : counted[0], cpu.getNumFragments())
    TEST_EQUAL(beside->hostBegun(), true)
    TEST_EQUAL(beside->hostReady(), true)
    TEST_EQUAL(beside->getNumGPUFragments(), 0)
    TEST_EQUAL(beside->getNumFragments(), cpu.getNumFragments())
    TEST_EQUAL(beside->getPeptides().size(), cpu.getPeptides().size())
    TEST_EQUAL(cpu.getPeptides().size() > 10000, true) // (several portions of 7,748 peptides)

    MSExperiment spectra;
    TheoreticalSpectrumGenerator tsg;
    const Size num_spectra = 500;
    for (Size i = 0; i < num_spectra; ++i)
    {
      const AASequence sequence = cpu.reconstructModifiedSequence(cpu.getPeptides()[(i * 7919) % cpu.getPeptides().size()], db);
      PeakSpectrum theo;
      tsg.getSpectrum(theo, sequence, 1, 2);
      MSSpectrum spectrum;
      for (Size k = 0; k < theo.size(); ++k) { if ((k + i) % 3 != 0) spectrum.push_back(theo[k]); }
      Precursor precursor;
      precursor.setMZ(sequence.getMZ(2 + i % 3));
      precursor.setCharge(i % 4 == 0 ? 2 + i % 3 : 0);
      spectrum.setPrecursors({precursor});
      spectrum.setMSLevel(2);
      spectra.addSpectrum(spectrum);
    }
    Param narrow_parameters = p; // the tolerances of a query (as of a file with a mass calibration)
    narrow_parameters.setValue("precursor:mass_tolerance_lower", 2.0);
    narrow_parameters.setValue("precursor:mass_tolerance_upper", 3.0);
    narrow_parameters.setValue("fragment:mass_tolerance", 1.0);
    FragmentIndex narrow_index;
    narrow_index.setParameters(narrow_parameters);
    const FragmentIndex::Tolerances narrow = narrow_index.getTolerances();
    // the hits of every spectrum from the index of the search on the CPU
    std::vector<Hits> expected(num_spectra), expected_narrow(num_spectra);
    Size with_hits = 0;
    for (Size i = 0; i < num_spectra; ++i)
    {
      FragmentIndex::SpectrumMatchesTopN sms, sms_narrow;
      cpu.querySpectrum(spectra[i], db, sms, false);
      cpu.querySpectrum(spectra[i], db, sms_narrow, false, &narrow);
      expected[i] = hits(sms);
      expected_narrow[i] = hits(sms_narrow);
      with_hits += !expected[i].empty();
    }
    TEST_EQUAL(with_hits, num_spectra)
    TEST_EQUAL(expected_narrow != expected, true)
    // The spectra whose hits querySpectrum() of @p index has otherwise (the first @p n)
    const auto differ = [&](FragmentIndex& index, const Size n)
    {
      Size count = 0;
      for (Size i = 0; i < n; ++i)
      {
        FragmentIndex::SpectrumMatchesTopN sms, sms_narrow;
        index.querySpectrum(spectra[i], db, sms, false);
        index.querySpectrum(spectra[i], db, sms_narrow, false, &narrow);
        count += hits(sms) != expected[i] || hits(sms_narrow) != expected_narrow[i];
      }
      return count;
    };
    TEST_EQUAL(differ(*beside, num_spectra), 0)
    {
      // and they come from the host index, which needs no FASTA entries (the query without fragments reads the residues there)
      FragmentIndex::SpectrumMatchesTopN sms;
      beside->querySpectrum(spectra[0], {}, sms, false);
      TEST_EQUAL(hits(sms) == expected[0], true)
    }
    // the device searches them as before, and a copy of the index has the host index as well
    const std::vector<char> electron_ions(num_spectra, 0);
    std::vector<FragmentIndex::SpectrumMatchesTopN> device_sms;
    std::vector<char> done;
    TEST_EQUAL(beside->querySpectraOnGPU(spectra, db, electron_ions, device_sms, done), num_spectra)
    Size device_differ = 0;
    for (Size i = 0; i < num_spectra; ++i) device_differ += hits(device_sms[i]) != expected[i];
    TEST_EQUAL(device_differ, 0)
    {
      FragmentIndex copy(*beside);
      TEST_EQUAL(copy.hostReady(), true)
      TEST_EQUAL(differ(copy, 50), 0)
    }

    // Shared: the cores of the caller search spectra of a query as well, with the host index, in blocks from the end of
    // the order, while the device takes its batches from the front. Six batches of the device:
    MSExperiment many;
    for (Size i = 0; i < 24 * num_spectra; ++i) many.addSpectrum(spectra[i % num_spectra]);
    const std::vector<char> no_electron_ions(many.size(), 0);
    std::vector<SignedSize> order(many.size());
    std::iota(order.begin(), order.end(), 0);
    struct Sides { Size device = 0, cores = 0, left = 0, free = 0, wrong = 0, starts = 0, beside = 0, waits = 0; };
    // A query of @p index (@p with: shared; @p pause: the cores take so many ms more each time): the spectra each side
    // searched, those left to the caller (free: taken by neither side), those with other hits than the index of the CPU
    // gives or not searched once, whether the query got a device (starts), and how often the cores searched beside the
    // staging of a batch (beside) and instead of a wait for a batch on the device (waits)
    const auto share = [&](FragmentIndex& index, const bool with = true, const int pause = 0)
    {
      std::vector<FragmentIndex::SpectrumMatchesTopN> sms;
      std::vector<char> done;
      std::vector<Hits> by_cores(many.size());
      std::vector<std::atomic<int>> searched(many.size());
      Sides sides;
      Size rounds = 0; // without work, once the query has a device
      FragmentIndex::Shared* self = nullptr; // (the callback asks it)
      FragmentIndex::Shared shared(order, [&](const std::function<void()>& work)
      {
        std::this_thread::sleep_for(std::chrono::milliseconds(pause));
        sides.beside += static_cast<bool>(work);
        rounds += !work && sides.starts > 0;
        std::atomic<bool> staged {false};
#pragma omp parallel num_threads(8)
        {
          int thread = 0;
#ifdef _OPENMP
          thread = omp_get_thread_num();
#endif
          if (work && thread == 0)
          {
            work();
            staged = true;
          }
          else
          {
            do // whole blocks
            {
              SignedSize first = 0, last = 0;
              self->block(first, last);
              if (first == last) break;
              while (last > first)
              {
                if (!self->claim(--last)) continue;
                FragmentIndex::SpectrumMatchesTopN one;
                index.querySpectrum(many[order[last]], db, one, false);
                by_cores[order[last]] = hits(one);
                ++searched[order[last]];
              }
            } while (work && !staged);
          }
        }
      });
      self = &shared;
      const Size handled = index.querySpectraOnGPU(many, db, no_electron_ions, sms, done, [&](Size begin, Size end)
      {
        sides.starts += begin == end;
        if (begin != end) sides.waits = rounds; // (those after the last batch: nothing is left for the device)
      }, nullptr, nullptr, with ? &shared : nullptr);
      for (Size i = 0; i < many.size(); ++i)
      {
        const bool cores = shared.taken[i] == FragmentIndex::Shared::CORES;
        sides.device += done[i] != 0;
        sides.cores += cores;
        sides.left += !done[i] && !cores;
        sides.free += shared.taken[i] == FragmentIndex::Shared::FREE;
        const Hits found = done[i] ? hits(sms[i]) : cores ? by_cores[i] : Hits();
        sides.wrong += searched[i] != (cores ? 1 : 0) || (done[i] && cores) || (!done[i] && !sms[i].hits_.empty())
                       || found != (done[i] || cores ? expected[i % num_spectra] : Hits());
      }
      TEST_EQUAL(handled, sides.device)
      return sides;
    };
    // No timing (hook): the cores take none, all or every second of their blocks of 64 before the device takes the rest
    for (const int every : {0, 1, 2})
    {
      FragmentIndex_test::hooks().cpu_block_every = every;
      const Sides sides = share(*beside);
      FragmentIndex_test::resetHooks();
      TEST_EQUAL(sides.cores, every == 0 ? 0 : every == 1 ? many.size() : many.size() / 128 * 64 + 64) // (12,000 = 187 * 64 + 32)
      TEST_EQUAL(sides.device, many.size() - sides.cores)
      TEST_EQUAL(sides.wrong, 0)
    }
    if (deduplicate) // (the rest of them once)
    {
      // By timing, with 8 threads and a slow device (a batch takes 300 ms): the device has its first batches, and the
      // cores search what is left meanwhile. Every spectrum is searched once.
      Sides slow;
      for (int attempt = 0; attempt < 5 && slow.waits == 0; ++attempt) // (a loaded machine: the cores may take all beside the staging)
      {
        FragmentIndex_test::hooks().batch_delay = 300;
        slow = share(*beside);
        FragmentIndex_test::resetHooks();
        TEST_EQUAL(slow.device >= 2048 && slow.cores > 0, true)
        TEST_EQUAL(slow.beside > 0, true) // (while the thread of the query staged a batch)
        TEST_EQUAL(slow.device + slow.cores, many.size())
        TEST_EQUAL(slow.wrong, 0)
        TEST_EQUAL(slow.starts, 1)
      }
      TEST_EQUAL(slow.waits > 0, true) // (and where it would have waited for one)
      // A query that waits for its first slot while another one holds the device (one lane: a query at a time; that one
      // stays until this one has ended) ends on the cores, without a device; the next one enters behind the one that gave way
      {
        FragmentIndex_test::hooks().lanes = 1;
        std::promise<void> entered, returned;
        const std::shared_future<void> share_returned = returned.get_future().share();
        std::atomic<bool> ended {false};
        Size other_done = 0, other_wrong = 0;
        std::thread other([&]()
        {
          std::vector<FragmentIndex::SpectrumMatchesTopN> sms;
          std::vector<char> done;
          Size starts = 0;
          other_done = beside->querySpectraOnGPU(many, db, no_electron_ions, sms, done, [&](Size begin, Size end)
          {
            if (begin != end) share_returned.wait_for(std::chrono::seconds(60)); // (holds its slot)
            else if (starts++ == 0) entered.set_value();
          });
          ended = true;
          for (Size i = 0; i < many.size(); ++i) other_wrong += hits(sms[i]) != expected[i % num_spectra];
        });
        entered.get_future().wait();
        const Sides waiting = share(*beside);
        const bool before = !ended;
        returned.set_value();
        other.join();
        FragmentIndex_test::resetHooks();
        TEST_EQUAL(before, true)
        TEST_EQUAL(waiting.starts, 0)
        TEST_EQUAL(waiting.cores, many.size())
        TEST_EQUAL(waiting.wrong, 0)
        TEST_EQUAL(other_done, many.size())
        TEST_EQUAL(other_wrong, 0)
        TEST_EQUAL(share(*beside, false).device, many.size())
      }
      // Failed batches: of every third batch the first attempt fails, of every sixth the second one too. Its spectra are
      // left to the caller, as those of a query that is not shared; the others are searched once.
      Size left = 0;
      for (int query = 0; query < 4; ++query)
      {
        FragmentIndex_test::hooks().batch_fault_every = 3;
        FragmentIndex_test::hooks().cpu_block_every = 2; // (three batches or more for the device)
        const Sides faults = share(*beside);
        FragmentIndex_test::resetHooks();
        TEST_EQUAL(faults.cores, many.size() / 128 * 64 + 64)
        TEST_EQUAL(faults.device + faults.cores + faults.left, many.size())
        TEST_EQUAL(faults.wrong, 0)
        left += faults.left;
      }
      TEST_EQUAL(left > 0, true)
      // Every attempt fails, and the device is given up after three batches in a row: the cores, here slower than the
      // device, take all that no batch has taken
      FragmentIndex_test::hooks().batch_fault_every = 1;
      const Sides given_up = share(*beside, true, 20);
      FragmentIndex_test::resetHooks();
      TEST_EQUAL(given_up.device, 0)
      TEST_EQUAL(given_up.free, 0)
      TEST_EQUAL(given_up.left > 0 && given_up.left <= 4 * 2048, true) // (three batches, and at most the one on its way then)
      TEST_EQUAL(given_up.cores, many.size() - given_up.left)
      TEST_EQUAL(given_up.wrong, 0)
    }
    beside->clear();
    TEST_EQUAL(beside->hostReady(), false)
    TEST_EQUAL(beside->hostBegun(), false)
    if (!deduplicate) continue; // (the rest once)

    // If the memory does not hold the fragments, the host has none, and querySpectrum() generates those of the candidates: the same hits
    const std::unique_ptr<FragmentIndex> alone = build(automatic, {}, [](Size) { return false; });
    TEST_EQUAL(alone->isWithoutFragments(), true)
    TEST_EQUAL(alone->hostBegun() || alone->hostReady(), false)
    TEST_EQUAL(alone->getNumFragments(), 0)
    TEST_EQUAL(differ(*alone, num_spectra), 0)
    // Not beside a device that holds a fragment index, nor with 'gpu' 'always'
    const auto not_built = [](const FragmentIndex& index) { return index.isWithoutFragments() && !index.hostReady() && index.getNumFragments() == 0; };
    const std::unique_ptr<FragmentIndex> held = build(automatic, [](Hooks& h) { h.device_index = 1; });
    TEST_EQUAL(held->hostReady(), held->getNumGPUFragments() == 0)
    Param always = p;
    always.setValue("gpu", "always");
    TEST_EQUAL(not_built(*build(always)), true)
    // The host index does not depend on what a device can index: a search that no device index suits (a window that can span
    // 64 m/z bins; c and z ions; those of electron-activated spectra), also if the device was to have one, gets the hits of
    // the search on the CPU from both sides
    Param wide = p, c_and_z = p, electron = p;
    wide.setValue("fragment:mass_tolerance", 0.5);
    wide.setValue("fragment:mass_tolerance_unit", "Da");
    c_and_z.setValue("ions:add_c_ions", "true");
    c_and_z.setValue("ions:add_z_ions", "true");
    electron.setValue("ions:electron_ions", "true");
    for (Param unsuited : {wide, c_and_z, electron})
    {
      unsuited.setValue("gpu", "off");
      FragmentIndex on_cpu;
      on_cpu.setParameters(unsuited);
      on_cpu.build(db);
      TEST_EQUAL(on_cpu.plan(), "on the CPU ('gpu' is 'off').")
      unsuited.setValue("gpu", "auto");
      const std::unique_ptr<FragmentIndex> both = build(unsuited, [](Hooks& h) { h.device_index = 1; });
      TEST_EQUAL(both->isWithoutFragments() && both->hostReady(), true)
      TEST_EQUAL(both->getNumGPUFragments(), 0)
      TEST_EQUAL(both->getNumFragments(), on_cpu.getNumFragments())
      TEST_EQUAL(both->plan().find("on the GPU (") == 0 && both->plan().find("GPU fragment index not used: ") != std::string::npos, true)
      std::vector<char> with_electron_ions(num_spectra, 0), done_there;
      for (Size i = 0; i < num_spectra; i += 2) with_electron_ions[i] = unsuited.getValue("ions:electron_ions").toBool();
      std::vector<FragmentIndex::SpectrumMatchesTopN> there;
      TEST_EQUAL(both->querySpectraOnGPU(spectra, db, with_electron_ions, there, done_there), num_spectra)
      Size wrong_on_cores = 0, wrong_there = 0;
      for (Size i = 0; i < num_spectra; ++i)
      {
        FragmentIndex::SpectrumMatchesTopN reference, on_cores;
        on_cpu.querySpectrum(spectra[i], db, reference, with_electron_ions[i]);
        both->querySpectrum(spectra[i], {}, on_cores, with_electron_ions[i]); // (without the FASTA entries: from the host index)
        wrong_on_cores += hits(on_cores) != hits(reference) || reference.hits_.empty();
        wrong_there += hits(there[i]) != hits(reference);
      }
      TEST_EQUAL(wrong_on_cores, 0)
      TEST_EQUAL(wrong_there, 0)
    }
    // Abandoned while the fragments are counted, written or sorted or the bucket directories are built: the fragments are
    // freed and the device searches alone, with the same hits. Abandoned later, the index is ready.
    for (int step = 1; step <= 5; ++step)
    {
      const std::unique_ptr<FragmentIndex> abandoned = build(automatic, [step](Hooks& h) { h.host_abandon = step; });
      TEST_EQUAL(abandoned->isWithoutFragments(), true)
      TEST_EQUAL(abandoned->hostReady(), step == 5)
      TEST_EQUAL(abandoned->hostBegun(), step == 5)
      TEST_EQUAL(abandoned->getNumFragments(), step == 5 ? cpu.getNumFragments() : 0)
      TEST_EQUAL(differ(*abandoned, 50), 0)
      if (step == 1) // a shared query stays on the device, and the next build of the index starts anew
      {
        std::vector<SignedSize> order(num_spectra);
        std::iota(order.begin(), order.end(), 0);
        FragmentIndex::Shared shared(order, [](const std::function<void()>& work) { if (work) work(); });
        std::vector<FragmentIndex::SpectrumMatchesTopN> sms;
        std::vector<char> done;
        TEST_EQUAL(abandoned->querySpectraOnGPU(spectra, db, std::vector<char>(num_spectra, 0), sms, done, {}, nullptr, nullptr, &shared), num_spectra)
        FragmentIndex_test::hooks().small_auto = true;
        abandoned->build(db);
        abandoned->indexFragmentsOnHost(db, yes);
        FragmentIndex_test::resetHooks();
        TEST_EQUAL(abandoned->hostReady(), true)
        TEST_EQUAL(differ(*abandoned, 50), 0)
      }
    }
    // The sort of that build begins no further m/z bin once the search has ended: it does not wait for the whole sort
    {
      FragmentIndex_test sorted;
      sorted.setParameters(off);
      sorted.build(db);
      const std::atomic<bool> ended {true}, goes_on {false};
      TEST_EQUAL(sorted.sortsAgain(nullptr), true)
      TEST_EQUAL(sorted.sortsAgain(&goes_on), true)
      TEST_EQUAL(sorted.sortsAgain(&ended), false)
    }
    // A host index that fails leaves nothing begun on the host: the device searches alone
    {
      FragmentIndex failed;
      failed.setParameters(automatic);
      FragmentIndex_test::hooks().small_auto = true;
      failed.build(db);
      TEST_EXCEPTION(std::runtime_error, failed.indexFragmentsOnHost(db, [](Size) -> bool { throw std::runtime_error("no memory"); }))
      FragmentIndex_test::resetHooks();
      TEST_EQUAL(failed.isWithoutFragments(), true)
      TEST_EQUAL(failed.hostBegun(), false)
      TEST_EQUAL(differ(failed, 50), 0)
    }
  }
}
END_SECTION

START_SECTION(([EXTRA] databaseParts() asks the GPU for its memory without choosing a device: the GPU context of a search that then stays on the CPU is still given up))
{
  using R = VerSEResources;
  const std::vector<FASTAFile::FASTAEntry> db{
    {"P1", "", "MKACDEFMGNRHILNPQSTVWYAKMLDENQRT"},
    {"P2", "", "GSAMTNPEDLRKVEACDEFMGNRHYSQLKDWM"}};
  Param p = FragmentIndex().getParameters();
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 7);
  p.setValue("peptide:max_size", 25);
  p.setValue("gpu", "auto"); // (a database this small stays on the CPU)
  // Only where the context thread makes a context and gives it up (CUDA with a device: Metal has no context to release)
  if (contextGivenUp(p, db) == 1)
  {
    // contextGivenUp() after databaseParts() was asked for a search of @p size, as the first plan of a search asks (the
    // total memory may answer: @p by_total, no context then) or, with @p again, as the plan after GPUMemoryTaken does
    // (the free memory)
    const auto given_up_after = [&](const R::SearchSize& size, size_t& by_total, const bool again = false)
    {
      return contextGivenUp(p, db, [&]()
      {
        FragmentIndex index;
        index.setParameters(p);
        size_t index_memory = 0;
        index.databaseParts([&size](const Size n) { return R::SearchSize{size.peptides / n, size.fragments / n, size.residues / n}; },
                            size_t(1) << 42, size_t(1) << 42, index_memory, again ? nullptr : &by_total);
      });
    };
    size_t by_total = 0;
    // A closed search that needs 3.4 GiB on the device: one with four times as much answers from its total memory, and
    // makes no context; a smaller one is asked for its free memory, like every device for the search after this one
    const R::SearchSize fits{20000000, 2000000000, 100000000};
    TEST_EQUAL(given_up_after(fits, by_total), 1)
    STATUS("the search of 3.4 GiB was answered " << (by_total > 0 ? "from the total memory of the device" : "from its free memory"))
    // The same search planned again after GPUMemoryTaken is answered from the free memory, and a search that no device
    // holds is at once: the context made for the answer is not a chosen one (it was, and then stayed through the search
    // on the CPU)
    TEST_EQUAL(given_up_after(fits, by_total, true), 1)
    const R::SearchSize large{3000000000, 300000000000, 3000000000};
    TEST_EQUAL(given_up_after(large, by_total), 1)
    TEST_EQUAL(by_total, 0)
  }
}
END_SECTION

START_SECTION(([EXTRA] querySpectraOnGPU() without fragments, with the fragment index on the device: the hits of querySpectrum(), also after failed batches and at a tolerance the index does not suit))
{
  // The counter (and with it the index) is made by build(), so each case builds its own. The
  // index holds every peptide; whatever fails falls back to the counting kernel or the CPU, so only the hits can be
  // compared here (the gates check from the log that the index counted).
  const std::vector<FASTAFile::FASTAEntry> db{
    {"P1", "", "MKACDEFMGNRHILNPQSTVWYAKMLDENQRT"},
    {"P2", "", "GSAMTNPEDLRKVEACDEFMGNRHYSQLKDWM"},
    {"P3", "", "MSTTQNDLKEEAMRLAGVHCDFNPRSTWYQME"}};
  Param p = FragmentIndex().getParameters();
  p.setValue("gpu", "always");
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 7);
  p.setValue("peptide:max_size", 25);
  p.setValue("precursor:min_charge", 1);
  p.setValue("precursor:max_charge", 8);
  p.setValue("precursor:isotope_error_min", -5);
  p.setValue("precursor:isotope_error_max", 5);
  p.setValue("fragment:min_matched_ions", 2);
  p.setValue("modifications:fixed", std::vector<std::string>{"Carbamidomethyl (C)"});
  p.setValue("modifications:variable", std::vector<std::string>{"Oxidation (M)"});
  Param wide = p; // 0.5 Da: a window can span 64 m/z bins, which the index does not take
  wide.setValue("fragment:mass_tolerance", 0.5);
  wide.setValue("fragment:mass_tolerance_unit", "Da");
  FragmentIndex reference;
  reference.setParameters(p);
  bool device = true;
  try { reference.build(db); }
  catch (const Exception::InvalidParameter&) { device = false; }
  if (device && reference.isWithoutFragments())
  {
    MSExperiment spectra; // as above: several batches, each ended by its queries
    TheoreticalSpectrumGenerator tsg;
    const Size num_spectra = 3000;
    for (Size i = 0; i < num_spectra; ++i)
    {
      const AASequence sequence = reference.reconstructModifiedSequence(reference.getPeptides()[(i * 7919) % reference.getPeptides().size()], db);
      PeakSpectrum theo;
      tsg.getSpectrum(theo, sequence, 1, 2);
      MSSpectrum spectrum;
      const double inf = std::numeric_limits<double>::infinity();
      if (i % 5 == 0) for (int k = 0; k < 2; ++k) spectrum.push_back(Peak1D(-inf, 1.0f)); // (malformed: they match nothing)
      for (Size k = 0; k < theo.size(); ++k) { if ((k + i) % 3 != 0) spectrum.push_back(theo[k]); }
      if (i % 1000 == 500) // three spectra with more windows than fit the shared memory of a CUDA block: the index counts them, and
      {                    // the counting kernel where it stands in (a failed batch, the index dropped, a tolerance it does not suit)
        for (Size k = 0; k < 20000; ++k) spectrum.emplace_back(150.0 + 0.09 * double(k), 1.0f);
        spectrum.sortByPosition();
      }
      if (i % 10 == 0) spectrum.push_back(Peak1D(inf, 1.0f));
      Precursor precursor;
      precursor.setMZ(sequence.getMZ(2 + i % 3));
      precursor.setCharge(i % 4 == 0 ? 2 + i % 3 : 0);
      spectrum.setPrecursors({precursor});
      spectrum.setMSLevel(2);
      spectra.addSpectrum(spectrum);
    }
    using Hits = std::vector<std::tuple<uint32_t, uint16_t, int16_t, Size>>;
    const auto hits = [](const FragmentIndex::SpectrumMatchesTopN& sms)
    {
      Hits result;
      for (const auto& hit : sms.hits_) result.emplace_back(hit.num_matched_, hit.precursor_charge_, hit.isotope_error_, hit.peptide_idx_);
      return result;
    };
    // the hits of querySpectrum() at the narrow and at the wide tolerance (the peptides are the same in every build)
    std::vector<Hits> expected(num_spectra), expected_wide(num_spectra), expected_narrow(num_spectra);
    for (Size i = 0; i < num_spectra; ++i)
    {
      FragmentIndex::SpectrumMatchesTopN sms;
      reference.querySpectrum(spectra[i], db, sms, false);
      expected[i] = hits(sms);
    }
    reference.setParameters(wide);
    for (Size i = 0; i < num_spectra; ++i)
    {
      FragmentIndex::SpectrumMatchesTopN sms;
      reference.querySpectrum(spectra[i], db, sms, false);
      expected_wide[i] = hits(sms);
    }
    // and at the tolerances of a query (Tolerances), those of the parameters being others
    Param narrow_parameters = p;
    narrow_parameters.setValue("precursor:mass_tolerance_lower", 2.0);
    narrow_parameters.setValue("precursor:mass_tolerance_upper", 3.0);
    narrow_parameters.setValue("fragment:mass_tolerance", 1.0);
    reference.setParameters(narrow_parameters);
    const FragmentIndex::Tolerances narrow = reference.getTolerances();
    for (Size i = 0; i < num_spectra; ++i)
    {
      FragmentIndex::SpectrumMatchesTopN sms;
      reference.querySpectrum(spectra[i], db, sms, false);
      expected_narrow[i] = hits(sms);
    }
    TEST_EQUAL(expected_narrow != expected, true)
    reference.setParameters(p);
    Size differ_narrow = 0;
    for (Size i = 0; i < num_spectra; ++i)
    {
      FragmentIndex::SpectrumMatchesTopN sms;
      reference.querySpectrum(spectra[i], db, sms, false, &narrow);
      differ_narrow += hits(sms) != expected_narrow[i];
    }
    TEST_EQUAL(differ_narrow, 0)
    const std::vector<char> electron_ions(num_spectra, 0);
    // A new FragmentIndex with the fragment index on the device and the hooks @p set while it searches (and @p then_wide: a
    // second query at the wide tolerance): the number of spectra the device did, each with the hits of querySpectrum(),
    // the others with none
    using Hooks = FragmentIndex_test::Hooks;
    const auto run = [&](const std::function<void(Hooks&)>& set, bool then_wide)
    {
      FragmentIndex_test::hooks().device_index = 1;
      if (set) set(FragmentIndex_test::hooks());
      FragmentIndex fi;
      fi.setParameters(p);
      fi.build(db);
      Param lenient = p; // ('always': a batch that fails twice is an error)
      lenient.setValue("gpu", "auto");
      fi.setParameters(lenient);
      Size num_done = 0;
      for (int query = 0; query < (then_wide ? 2 : 1); ++query)
      {
        if (query == 1) fi.setParameters(wide);
        std::vector<FragmentIndex::SpectrumMatchesTopN> sms;
        std::vector<char> done;
#ifdef _OPENMP
        const int threads = omp_get_max_threads(); // (a query may get more threads once it has the device)
        omp_set_num_threads(1);
        const auto batch_done = [threads](Size, Size) { omp_set_num_threads(threads); };
#else
        const auto batch_done = [](Size, Size) {};
#endif
        const Size handled = fi.querySpectraOnGPU(spectra, db, electron_ions, sms, done, batch_done);
        Size differ = 0;
        for (Size i = 0; i < num_spectra; ++i)
        {
          num_done += done[i];
          differ += hits(sms[i]) != (done[i] ? (query == 0 ? expected : expected_wide)[i] : Hits());
        }
        TEST_EQUAL(differ, 0)
        TEST_EQUAL(handled, Size(std::count(done.begin(), done.end(), 1)))
      }
      FragmentIndex_test::resetHooks();
      return num_done;
    };
    const auto streamed = [](Hooks& h) { h.index_streamed = true; };
    TEST_EQUAL(run({}, false), num_spectra)
    // without the peptide records on the device (streamed records)
    TEST_EQUAL(run(streamed, false), num_spectra)
    // the batches of a query spread over two devices (here: two counters on one)
    const auto two = [](Hooks& h) { h.devices = 2; };
    TEST_EQUAL(run(two, true), 2 * num_spectra)
    // failed batches: of every second batch the first attempt fails, of every fourth the second one too (left to the
    // caller); the retries run on the counting kernel (resident records) or the index (streamed records)
    TEST_EQUAL(run([](Hooks& h) { h.batch_fault_every = 2; }, false) < num_spectra, true)
    TEST_EQUAL(run([](Hooks& h) { h.batch_fault_every = 2; h.index_streamed = true; }, false) < num_spectra, true)
    // index failures: retried on the counting kernel, the index given up after three in a row (resident records); dropped at the
    // first, the records uploaded (streamed records); the index freed if a batch gets no memory (CUDA) or after a failed smoke test; not built if its kernels fail to load
    TEST_EQUAL(run([](Hooks& h) { h.index_fault = "1"; }, false), num_spectra)
    TEST_EQUAL(run([](Hooks& h) { h.index_fault = "1"; h.index_streamed = true; }, false), num_spectra)
    TEST_EQUAL(run([](Hooks& h) { h.index_fault = "memory"; }, false), num_spectra)
    TEST_EQUAL(run([](Hooks& h) { h.index_fault = "memory"; h.index_streamed = true; }, false), num_spectra)
    TEST_EQUAL(run([](Hooks& h) { h.index_fault = "smoke"; }, false), num_spectra)
    TEST_EQUAL(run([](Hooks& h) { h.index_fault = "load"; }, false), num_spectra)
    // a later query at a tolerance the index does not suit: counted without it (resident records), or the index dropped (streamed records)
    TEST_EQUAL(run({}, true), 2 * num_spectra)
    TEST_EQUAL(run(streamed, true), 2 * num_spectra)
    // Queries of several threads at once, two of them at a tolerance the index does not suit and two at tolerances of their own
    // (as files with a mass calibration): each has the hits of its spectra, also if batches fail
    const auto together = [&](const std::function<void(Hooks&)>& set)
    {
      FragmentIndex_test::hooks().device_index = 1;
      if (set) set(FragmentIndex_test::hooks());
      FragmentIndex fi;
      fi.setParameters(p);
      fi.build(db);
      Param lenient = p, lenient_wide = wide;
      lenient.setValue("gpu", "auto");
      lenient_wide.setValue("gpu", "auto");
      fi.setParameters(lenient);
      std::vector<FragmentIndex::SpectrumMatchesTopN> first;
      std::vector<char> first_done;
      fi.querySpectraOnGPU(spectra, db, electron_ions, first, first_done, [](Size, Size) {}); // (the counter, which the copy shares)
      FragmentIndex fi_wide(fi);
      fi_wide.setParameters(lenient_wide);
      std::atomic<Size> num_done {0}, differ {0};
      std::vector<std::thread> threads;
      for (int t = 0; t < 8; ++t)
      {
        threads.emplace_back([&, t]()
        {
#ifdef _OPENMP
          omp_set_num_threads(2);
#endif
          const bool other = t % 4 == 1, own = t % 4 == 2;
          for (int repeat = 0; repeat < 3; ++repeat)
          {
            std::vector<FragmentIndex::SpectrumMatchesTopN> sms;
            std::vector<char> done;
            (other ? fi_wide : fi).querySpectraOnGPU(spectra, db, electron_ions, sms, done, [](Size, Size) {}, nullptr, own ? &narrow : nullptr);
            for (Size i = 0; i < num_spectra; ++i)
            {
              num_done += done[i];
              differ += hits(sms[i]) != (done[i] ? (other ? expected_wide : own ? expected_narrow : expected)[i] : Hits());
            }
          }
        });
      }
      for (std::thread& thread : threads) thread.join();
      FragmentIndex_test::resetHooks();
      TEST_EQUAL(differ, 0)
      return Size(num_done);
    };
    TEST_EQUAL(together({}), 24 * num_spectra)
    TEST_EQUAL(together(streamed), 24 * num_spectra)
    TEST_EQUAL(together(two), 24 * num_spectra)
    TEST_EQUAL(together([](Hooks& h) { h.devices = 2; h.index_streamed = true; }), 24 * num_spectra)
    TEST_EQUAL(together([](Hooks& h) { h.devices = 2; h.batch_fault_every = 3; }) < 24 * num_spectra, true)
    TEST_EQUAL(together([](Hooks& h) { h.batch_fault_every = 3; }) < 24 * num_spectra, true)
    TEST_EQUAL(together([](Hooks& h) { h.index_fault = "1"; }), 24 * num_spectra)
    TEST_EQUAL(together([](Hooks& h) { h.index_fault = "memory"; h.index_streamed = true; }), 24 * num_spectra)
    // A copy shares the counter of the index it was copied from and outlives it: its query at the wide tolerance drops the
    // index (streamed records) and uploads the peptide records, its own and not the freed ones of the original
    {
      FragmentIndex_test::hooks().device_index = 1;
      FragmentIndex_test::hooks().index_streamed = true;
      auto original = std::make_unique<FragmentIndex>();
      original->setParameters(p);
      original->build(db);
      std::vector<FragmentIndex::SpectrumMatchesTopN> sms;
      std::vector<char> done;
      TEST_EQUAL(original->querySpectraOnGPU(spectra, db, electron_ions, sms, done, [](Size, Size) {}), num_spectra) // (the counter)
      FragmentIndex copy(*original);
      original.reset();
      copy.setParameters(wide);
      TEST_EQUAL(copy.querySpectraOnGPU(spectra, db, electron_ions, sms, done, [](Size, Size) {}), num_spectra)
      Size differ = 0;
      for (Size i = 0; i < num_spectra; ++i) differ += hits(sms[i]) != expected_wide[i];
      TEST_EQUAL(differ, 0)
      FragmentIndex_test::resetHooks();
    }
    // The slots of the device are shared by the batches of all queries. What a query gives: the hits, the spectra done
    // and its batches (the ranges of batch_done)
    struct Queried
    {
      std::vector<Hits> hits;
      std::vector<char> done;
      std::vector<std::pair<Size, Size>> ranges;
      bool operator==(const Queried&) const = default;
    };
    // @p batch: called with every range of batch_done, also with the empty one of the first batch on the device
    const auto queried = [&](FragmentIndex& fi, const FragmentIndex::Tolerances* tolerances, const std::function<void(Size, Size)>& batch)
    {
      Queried q;
      std::vector<FragmentIndex::SpectrumMatchesTopN> sms;
      fi.querySpectraOnGPU(spectra, db, electron_ions, sms, q.done, [&](Size begin, Size end)
      {
        if (begin < end) q.ranges.emplace_back(begin, end);
        if (batch) batch(begin, end);
      }, nullptr, tolerances);
      for (const FragmentIndex::SpectrumMatchesTopN& of_spectrum : sms) q.hits.push_back(hits(of_spectrum));
      return q;
    };
    FragmentIndex_test::hooks().device_index = 1;
    FragmentIndex fi;
    fi.setParameters(p);
    fi.build(db);
    const Queried alone = queried(fi, nullptr, {});
    TEST_EQUAL(alone.hits == expected, true)
    TEST_EQUAL(Size(std::count(alone.done.begin(), alone.done.end(), 1)), num_spectra)
    TEST_EQUAL(alone.ranges.size(), 4)
    TEST_EQUAL(queried(fi, nullptr, {}) == alone, true)
    // Two queries at a time are two queries one after the other. Each goes on from its first batch when the other has
    // its first batch on the device as well.
    {
      std::mutex m;
      std::condition_variable changed;
      int on_device = 0;
      bool both = true;
      Queried of_thread[2];
      std::vector<std::thread> threads;
      for (int t = 0; t < 2; ++t)
      {
        threads.emplace_back([&, t]()
        {
          of_thread[t] = queried(fi, nullptr, [&](Size begin, Size end)
          {
            if (begin < end) return;
            std::unique_lock<std::mutex> lock(m);
            ++on_device;
            changed.notify_all();
            if (!changed.wait_for(lock, std::chrono::seconds(10), [&]() { return on_device == 2; })) both = false;
          });
        });
      }
      for (std::thread& thread : threads) thread.join();
      TEST_EQUAL(both, true)
      TEST_EQUAL(of_thread[0] == alone, true)
      TEST_EQUAL(of_thread[1] == alone, true)
    }
    // At most one query per two slots is on the devices at a time, and the queries enter in the order they ask. Here
    // with two slots (one lane): a query is held at its first batch while five more ask, one after the other. None of
    // them has a slot before it goes on; they get theirs in the order they asked, the first of them when the last batch
    // of the query before is unpacked (which is held there until then), not when that query returns.
    {
      FragmentIndex_test::hooks().lanes = 1;
      std::mutex m;
      std::condition_variable changed;
      std::vector<int> on_device; // the queries, in the order of their first batches
      bool go = false, left_at_last_batch = false;
      std::vector<std::thread> threads;
      for (int t = 0; t < 6; ++t)
      {
        threads.emplace_back([&, t]()
        {
          queried(fi, nullptr, [&, t](Size begin, Size end)
          {
            std::unique_lock<std::mutex> lock(m);
            if (begin == end)
            {
              on_device.push_back(t);
              changed.notify_all();
              if (t == 0) changed.wait(lock, [&]() { return go; });
            }
            else if (t == 0 && end == num_spectra)
            {
              left_at_last_batch = changed.wait_for(lock, std::chrono::seconds(10), [&]() { return on_device.size() > 1; });
            }
          });
        });
        if (t > 0) std::this_thread::sleep_for(std::chrono::milliseconds(200)); // (so that it has asked before the next one)
        std::unique_lock<std::mutex> lock(m);
        changed.wait(lock, [&]() { return !on_device.empty(); });
      }
      {
        const std::lock_guard<std::mutex> lock(m);
        TEST_EQUAL(on_device.size(), 1)
        go = true;
      }
      changed.notify_all();
      for (std::thread& thread : threads) thread.join();
      TEST_EQUAL(left_at_last_batch, true)
      TEST_TRUE(on_device == std::vector<int>({0, 1, 2, 3, 4, 5}))
      FragmentIndex_test::hooks().lanes = FragmentIndex_test::Hooks().lanes;
    }
    // Two queries whose tolerances differ in whether the fragment index suits them do not share the devices. The second
    // one asks for its first slot while the first one has batches there: when it gets it, the first one has been given
    // all its batches but the last (whose slot is free by then).
    {
      FragmentIndex::Tolerances unsuited = fi.getTolerances();
      unsuited.fragment = 900.0f; // ppm: a window can span 64 m/z bins
      std::atomic<Size> given {0}, given_before {0};
      Queried suited_query, unsuited_query;
      std::thread other;
      suited_query = queried(fi, nullptr, [&](Size begin, Size end)
      {
        if (begin < end)
        {
          ++given;
          return;
        }
        other = std::thread([&]()
        {
          unsuited_query = queried(fi, &unsuited, [&](Size first, Size last) { if (first == last) given_before = given.load(); });
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(200)); // (so that it asks meanwhile)
      });
      other.join();
      TEST_EQUAL(suited_query == alone, true)
      TEST_EQUAL(given_before + 1 >= alone.ranges.size(), true)
      Size differ = 0;
      for (Size i = 0; i < num_spectra; ++i)
      {
        FragmentIndex::SpectrumMatchesTopN sms;
        if (unsuited_query.done[i]) reference.querySpectrum(spectra[i], db, sms, false, &unsuited);
        differ += unsuited_query.hits[i] != hits(sms);
      }
      TEST_EQUAL(differ, 0)
      TEST_EQUAL(Size(std::count(unsuited_query.done.begin(), unsuited_query.done.end(), 1)) > num_spectra / 2, true)
    }
    FragmentIndex_test::resetHooks();
  }
  else SKIPPED_WITHOUT_GPU
}
END_SECTION

START_SECTION(([EXTRA] querySpectraOnGPU() without fragments: a job with more candidates at the cut than it has room for is counted again, an index whose entries do not fit beside the records is built again, and a search for more candidates than the device selects is refused))
{
  // Only with a GPU backend and a device. The CUDA counter gives a job room for the keys of 2 n candidates (n:
  // scoring:max_candidates_per_spectrum). That is enough unless the n-th best count of the job is 255 or more: the last bin of
  // its count histogram holds all such counts, so all of them are candidates. The batch is counted again then, with room for
  // every peptide. Here: 34 peptides of one mass, of which a spectrum with a peak every 0.08 Da matches every fragment five or six
  // times at 0.21 Da, and n is 2.
  struct Captured // what the search logs: the backend, the batches counted again and a repeated build of the index
  {
    std::ostringstream text;
    Captured() { for (Logger::LogStream* s : {&getGlobalLogInfo(), &getGlobalLogDebug(), &getGlobalLogWarn()}) s->insert(text); }
    ~Captured() { for (Logger::LogStream* s : {&getGlobalLogInfo(), &getGlobalLogDebug(), &getGlobalLogWarn()}) s->remove(text); }
    Size count(const std::string& what) const
    {
      const std::string all = text.str();
      Size n = 0;
      for (Size at = all.find(what); at != std::string::npos; at = all.find(what, at + 1)) ++n;
      return n;
    }
  };
  const std::string residues = "GAGGSGAGGGAGGGPGGAGGGTGAGGGLGGAGGK";
  std::vector<FASTAFile::FASTAEntry> db;
  for (Size i = 0; i < residues.size(); ++i) db.push_back({"P" + std::to_string(i), "", residues.substr(i) + residues.substr(0, i)});
  Param p = FragmentIndex().getParameters();
  p.setValue("gpu", "always");
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 34);
  p.setValue("peptide:max_size", 34);
  p.setValue("precursor:min_charge", 1);
  p.setValue("fragment:mass_tolerance", 0.21);
  p.setValue("fragment:mass_tolerance_unit", "Da");
  p.setValue("scoring:max_candidates_per_spectrum", 2);
  Param p_all = p, p_many = p;
  p_all.setValue("scoring:max_candidates_per_spectrum", 50);
  p_many.setValue("scoring:max_candidates_per_spectrum", 100000);
  FragmentIndex reference;
  reference.setParameters(p);
  bool device = true;
  Captured log;
  try { reference.build(db); }
  catch (const Exception::InvalidParameter&) { device = false; }
  if (device && reference.isWithoutFragments())
  {
    const bool cuda = log.count(" on CUDA device ") > 0;
    TEST_EQUAL(reference.getPeptides().size(), residues.size())
    MSExperiment spectra; // every second one dense, the others the fragments of a peptide
    TheoreticalSpectrumGenerator tsg;
    const Size num_spectra = 8;
    for (Size i = 0; i < num_spectra; ++i)
    {
      const AASequence sequence = reference.reconstructModifiedSequence(reference.getPeptides()[i], db);
      MSSpectrum spectrum;
      if (i % 2 == 0)
      {
        for (Size k = 0; k < 22500; ++k) spectrum.emplace_back(150.0 + 0.08 * double(k), 1.0f);
      }
      else
      {
        PeakSpectrum theo;
        tsg.getSpectrum(theo, sequence, 1, 1);
        for (const Peak1D& peak : theo) spectrum.push_back(peak);
      }
      Precursor precursor;
      precursor.setMZ(sequence.getMZ(1));
      precursor.setCharge(1);
      spectrum.setPrecursors({precursor});
      spectrum.setMSLevel(2);
      spectra.addSpectrum(spectrum);
    }
    using Hits = std::vector<std::tuple<uint32_t, uint16_t, int16_t, Size>>;
    const auto hits = [](const FragmentIndex::SpectrumMatchesTopN& sms)
    {
      Hits result;
      for (const auto& hit : sms.hits_) result.emplace_back(hit.num_matched_, hit.precursor_charge_, hit.isotope_error_, hit.peptide_idx_);
      return result;
    };
    const auto query = [&](FragmentIndex& fi)
    {
      std::vector<Hits> result(num_spectra);
      for (Size i = 0; i < num_spectra; ++i)
      {
        FragmentIndex::SpectrumMatchesTopN sms;
        fi.querySpectrum(spectra[i], db, sms, false);
        result[i] = hits(sms);
      }
      return result;
    };
    // the dense spectra have more than 2 n peptides with 255 matches or more, the others none
    reference.setParameters(p_all);
    const std::vector<Hits> all = query(reference);
    for (Size i = 0; i < num_spectra; ++i)
    {
      const Size last_bin = std::count_if(all[i].begin(), all[i].end(), [](const auto& hit) { return std::get<0>(hit) >= 255; });
      TEST_EQUAL(last_bin, i % 2 == 0 ? residues.size() : 0)
    }
    reference.setParameters(p);
    const std::vector<Hits> expected = query(reference);
    const std::vector<char> electron_ions(num_spectra, 0);
    // The spectra the device did, each with the hits of querySpectrum(): without the fragment index (the counting kernel), with it,
    // and with it without the peptide records on the device (the index counts the second attempt too)
    using Hooks = FragmentIndex_test::Hooks;
    const auto run = [&](const std::function<void(Hooks&)>& set, const Param& parameters, const std::vector<Hits>& expected_hits)
    {
      set(FragmentIndex_test::hooks());
      FragmentIndex fi;
      fi.setParameters(parameters);
      fi.build(db);
      std::vector<FragmentIndex::SpectrumMatchesTopN> sms;
      std::vector<char> done;
      const Size handled = fi.querySpectraOnGPU(spectra, db, electron_ions, sms, done, [](Size, Size) {});
      getThreadLocalLogWarn().rdbuf()->clearCache(); // (the query warns on this thread: the same line again would only be counted as a repeat)
      Size differ = 0;
      for (Size i = 0; i < num_spectra; ++i) differ += hits(sms[i]) != (done[i] ? expected_hits[i] : Hits());
      TEST_EQUAL(differ, 0)
      FragmentIndex_test::resetHooks();
      return handled;
    };
    const char* const again = "GPU candidate buffer overflow";
    Size counted_again = log.count(again);
    TEST_EQUAL(counted_again, 0)
    for (int kind = 0; kind < 3; ++kind)
    {
      TEST_EQUAL(run([kind](Hooks& h) { h.device_index = kind > 0; h.index_streamed = kind == 2; }, p, expected), num_spectra)
      // (one batch; Metal selects on the CPU and has no such limit)
      if (cuda) { TEST_EQUAL(log.count(again), counted_again + 1) }
      counted_again = log.count(again);
    }
    // The build of the index put the peptide records in their place and then has no room for the entries beside them: it builds
    // once more, with the records through buffers (CUDA)
    TEST_EQUAL(run([](Hooks& h) { h.device_index = 1; h.index_fault = "room"; }, p, expected), num_spectra)
    if (cuda) { TEST_EQUAL(log.count("Built a second time"), 1) }
    // The index built in ranges of m/z bins, as on a device with less shared memory per block (CUDA)
    const Size in_ranges = log.count(" ranges of m/z bins");
    TEST_EQUAL(run([](Hooks& h) { h.device_index = 1; h.index_fault = "shared"; }, p, expected), num_spectra)
    if (cuda) { TEST_EQUAL(log.count(" ranges of m/z bins"), in_ranges + 1) }
    // More candidates than the selection of the device holds in the shared memory of a block: no counter is made (with 'gpu' =
    // 'always' an error; 'auto' searches on the CPU), rather than one that fails with every batch
    reference.setParameters(p_many);
    const std::vector<Hits> expected_many = query(reference);
    bool refused = false;
    try { TEST_EQUAL(run([](Hooks& h) { h.device_index = 1; }, p_many, expected_many), num_spectra) }
    catch (const Exception::InvalidParameter&) { refused = true; }
    FragmentIndex_test::resetHooks();
    TEST_EQUAL(refused, cuda)
  }
  else SKIPPED_WITHOUT_GPU
  FragmentIndex_test::resetHooks();
}
END_SECTION

START_SECTION(([EXTRA] querySpectraOnGPU() without fragments: the best candidates of a query whose peptides are counted by several jobs))
{
  // Only with a GPU backend and a device. A job of the CUDA counter counts 16384 peptides and leaves the keys of its best
  // candidates (fewer than n above its cut and at most n at it, n: scoring:max_candidates_per_spectrum); a warp per
  // query then selects the n best of all jobs (selectKernel): it holds at most 2 n keys, and once it has ranked them it
  // takes no key that is not better than the n-th best so far. That cut-off works only for a query with more than 2 n
  // keys, i.e. one with several jobs. Here: 70,000 peptides of one mass (permutations of 20 residues, a protein each),
  // so that every query has five jobs, and spectra with the fragments of one of them. The other peptides match as many
  // peaks as they share masses of prefixes and suffixes with it: many equal counts, and candidates in every job.
  const Size num_peptides = 70000, job = 16384;
  std::vector<FASTAFile::FASTAEntry> db;
  db.reserve(num_peptides);
  {
    std::mt19937 rng(20261225);
    std::string residues = "GGGAAASSSPPVVVTTLLKK";
    for (Size i = 0; i < num_peptides; ++i)
    {
      for (Size k = residues.size() - 1; k > 0; --k) std::swap(residues[k], residues[rng() % (k + 1)]); // (the same on every platform)
      db.push_back({"P" + std::to_string(i), "", residues});
    }
  }
  Param p = FragmentIndex().getParameters();
  p.setValue("gpu", "always");
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 20);
  p.setValue("peptide:max_size", 20);
  p.setValue("fragment:min_matched_ions", 3);
  FragmentIndex reference;
  reference.setParameters(p);
  bool device = true;
  try { reference.build(db); }
  catch (const Exception::InvalidParameter&) { device = false; }
  if (device && reference.isWithoutFragments())
  {
    TEST_EQUAL(reference.getPeptides().size(), num_peptides)
    MSExperiment spectra;
    TheoreticalSpectrumGenerator tsg;
    // (the peptide of a spectrum, which matches all its peaks, in the first job, in the last one and in between)
    const std::vector<Size> sources{3, job - 1, job + 11, 2 * job + 7, 3 * job + 1, 4 * job + 13, num_peptides - 2};
    for (const Size source : sources)
    {
      const AASequence sequence = reference.reconstructModifiedSequence(reference.getPeptides()[source], db);
      PeakSpectrum theo;
      tsg.getSpectrum(theo, sequence, 1, 1);
      MSSpectrum spectrum;
      for (const Peak1D& peak : theo) spectrum.push_back(peak);
      Precursor precursor;
      precursor.setMZ(sequence.getMZ(2));
      precursor.setCharge(2);
      spectrum.setPrecursors({precursor});
      spectrum.setMSLevel(2);
      spectra.addSpectrum(spectrum);
    }
    const Size num_spectra = spectra.size();
    using Hits = std::vector<std::tuple<uint32_t, uint16_t, int16_t, Size>>;
    const auto hits = [](const FragmentIndex::SpectrumMatchesTopN& sms)
    {
      Hits result;
      for (const auto& hit : sms.hits_) result.emplace_back(hit.num_matched_, hit.precursor_charge_, hit.isotope_error_, hit.peptide_idx_);
      return result;
    };
    const std::vector<char> electron_ions(num_spectra, 0);
    for (const int top_n : {2, 5, 50})
    {
      p.setValue("scoring:max_candidates_per_spectrum", top_n);
      reference.setParameters(p);
      std::vector<Hits> expected(num_spectra);
      Size late = 0; // spectra with a candidate that is not their best in the fourth or fifth job
      for (Size i = 0; i < num_spectra; ++i)
      {
        FragmentIndex::SpectrumMatchesTopN sms;
        reference.querySpectrum(spectra[i], db, sms, false);
        expected[i] = hits(sms);
        TEST_EQUAL(expected[i].size(), Size(top_n))
        late += std::any_of(expected[i].begin() + (expected[i].empty() ? 0 : 1), expected[i].end(),
                            [job](const auto& hit) { return std::get<3>(hit) >= 3 * job; });
      }
      if (top_n == 50) { TEST_EQUAL(late, num_spectra) } // (what a cut-off at the best key instead of the n-th would lose)
      // without the fragment index (the counting kernel), with it, and with it without the peptide records on the device
      for (int kind = 0; kind < 3; ++kind)
      {
        FragmentIndex_test::hooks().device_index = kind > 0;
        FragmentIndex_test::hooks().index_streamed = kind == 2;
        FragmentIndex fi;
        fi.setParameters(p);
        fi.build(db);
        std::vector<FragmentIndex::SpectrumMatchesTopN> sms;
        std::vector<char> done;
        TEST_EQUAL(fi.querySpectraOnGPU(spectra, db, electron_ions, sms, done, [](Size, Size) {}), num_spectra)
        Size differ = 0;
        for (Size i = 0; i < num_spectra; ++i) differ += !done[i] || hits(sms[i]) != expected[i];
        TEST_EQUAL(differ, 0)
        FragmentIndex_test::resetHooks();
      }
    }
  }
  else SKIPPED_WITHOUT_GPU
  FragmentIndex_test::resetHooks();
}
END_SECTION

START_SECTION(([EXTRA] querySpectraOnGPU() that scores the candidates: the best ones and the pool of HyperScore::computeMassAccuracy()))
{
  // Only with CUDA and a device (else the candidates come unscored, as compared above)
  const std::vector<FASTAFile::FASTAEntry> db{
    {"P1", "", "MKACDEFMGNRHILNPQSTVWYAKMLDENQRT"},
    {"P2", "", "GSAMTNPEDLRKVEACDEFMGNRHYSQLKDWM"},
    {"P3", "", "MSTTQNDLKEEAMRLAGVHCDFNPRSTWYQME"}};
  Param p = FragmentIndex().getParameters();
  p.setValue("gpu", "always");
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 7);
  p.setValue("peptide:max_size", 25);
  p.setValue("precursor:min_charge", 1);
  p.setValue("precursor:max_charge", 8);
  p.setValue("precursor:isotope_error_min", -5);
  p.setValue("precursor:isotope_error_max", 5);
  p.setValue("fragment:min_matched_ions", 2);
  p.setValue("modifications:fixed", std::vector<std::string>{"Carbamidomethyl (C)"});
  p.setValue("modifications:variable", std::vector<std::string>{"Oxidation (M)", "Phospho (S)", "Acetyl (Protein N-term)", "Gln->pyro-Glu (N-term Q)"});
  p.setValue("ions:electron_ions", "true");
  FragmentIndex fi;
  fi.setParameters(p);
  bool device = true;
  try { fi.build(db); }
  catch (const Exception::InvalidParameter&) { device = false; }
  if (device && fi.isWithoutFragments())
  {
    using Internal::GPU::ScoreModel;
    auto model = std::make_shared<ScoreModel>();
    model->series[0][0] = {Residue::getInternalToBIon().getMonoWeight(), 1.0f, 1};
    model->series[0][1] = {Residue::getInternalToYIon().getMonoWeight(), 1.0f, 0};
    model->num_series[0] = 2;
    std::copy_n(model->series[0], 2, model->series[1]); // every other spectrum: electron-activated
    model->series[1][2] = {Residue::getInternalToCIon().getMonoWeight(), 1.0f, 1};
    model->series[1][3] = {Residue::getInternalToZp1Ion().getMonoWeight(), 1.0f, 0};
    model->num_series[1] = 4;
    for (int charge = 0; charge <= 8; ++charge) model->protons[charge] = Constants::PROTON_MASS_U * charge;
    model->mass_error_sd = 7.0;
    model->tolerance = 20.0f / 1e6f;
    model->ppm = 1;
    model->min_matched_ions = 4;
    model->keep = 2;
    for (int charge = 0; charge < 256; ++charge) model->max_ion_charge[charge] = uint8_t(std::clamp(charge - 1, 1, 3));

    MSExperiment spectra;
    TheoreticalSpectrumGenerator generators[2];
    Param ions = generators[1].getParameters();
    ions.setValue("add_c_ions", "true");
    ions.setValue("add_zp1_ions", "true");
    generators[1].setParameters(ions);
    const Size num_spectra = 3000;
    std::vector<char> electron(num_spectra);
    for (Size i = 0; i < num_spectra; ++i) electron[i] = i % 2;
    for (Size i = 0; i < num_spectra; ++i)
    {
      const AASequence sequence = fi.reconstructModifiedSequence(fi.getPeptides()[(i * 7919) % fi.getPeptides().size()], db);
      PeakSpectrum theo;
      generators[i % 2].getSpectrum(theo, sequence, 1, 2);
      MSSpectrum spectrum;
      for (Size k = 0; k < theo.size(); ++k)
      {
        if ((k + i) % 3 != 0) spectrum.emplace_back(theo[k].getMZ() * (1.0 + double((k * i) % 17) * 1e-6), 1.0f + float((k * 31 + i) % 97));
      }
      spectrum.sortByPosition();
      if (i % 500 == 1) std::swap(spectrum[0], spectrum[1]); // (not in order: left to the CPU)
      Precursor precursor;
      precursor.setMZ(sequence.getMZ(2 + i % 3));
      precursor.setCharge(i % 4 == 0 ? 2 + i % 3 : 0);
      spectrum.setPrecursors({precursor});
      spectrum.setMSLevel(2);
      spectra.addSpectrum(spectrum);
    }
    FragmentIndex::CandidateScoring scoring;
    scoring.spectra = &spectra;
    scoring.model = model;
    // The spectra scored there: SCORED, or with @p every (as for a part of the database) those whose candidates all have a score
    const auto run = [&](Size least, bool every = false)
    {
      scoring.every = every;
      std::vector<FragmentIndex::SpectrumMatchesTopN> sms;
      std::vector<char> done;
      const Size handled = fi.querySpectraOnGPU(spectra, db, electron, sms, done, {}, &scoring);
      TEST_EQUAL(handled >= least, true)
      Size scored = 0, differ = 0, unsorted = 0;
      for (Size i = 0; i < num_spectra; ++i)
      {
        if (!done[i]) continue;
        FragmentIndex::SpectrumMatchesTopN expected;
        fi.querySpectrum(spectra[i], db, expected, electron[i]);
        const auto same = [](const FragmentIndex::SpectrumMatch& a, const FragmentIndex::SpectrumMatch& b)
        {
          return a.num_matched_ == b.num_matched_ && a.precursor_charge_ == b.precursor_charge_ && a.isotope_error_ == b.isotope_error_ && a.peptide_idx_ == b.peptide_idx_;
        };
        HyperScore::PSMDetail detail;
        const auto score = [&](const FragmentIndex::SpectrumMatch& hit)
        {
          PeakSpectrum theo;
          std::vector<uint8_t> series;
          const AASequence sequence = fi.reconstructModifiedSequence(fi.getPeptides()[hit.peptide_idx_], db);
          generators[i % 2].getIonSeriesSpectrum(theo, series, sequence, 1, model->max_ion_charge[hit.precursor_charge_]);
          return HyperScore::computeMassAccuracy(20.0, true, spectra[i], theo, series, 7.0, detail);
        };
        if (done[i] != FragmentIndex::CandidateScoring::SCORED)
        {
          differ += !std::equal(expected.hits_.begin(), expected.hits_.end(), sms[i].hits_.begin(), sms[i].hits_.end(), same);
          if (!every || scoring.scores[i].empty()) continue;
          differ += scoring.scores[i].size() != expected.hits_.size();
          bool all = true;
          for (Size k = 0; k < std::min(scoring.scores[i].size(), expected.hits_.size()); ++k)
          {
            const auto& given = scoring.scores[i][k];
            all = all && !std::isnan(given.score);
            if (std::isnan(given.score)) continue;
            const double own = score(expected.hits_[k]);
            differ += given.ions != UInt32(detail.matched_prefix_ions + detail.matched_suffix_ions)
                      || !(std::fabs(given.score - own) <= Internal::GPU::IonScorer::error(own, given.ions));
          }
          scored += all;
          unsorted += all && i % 500 == 1;
          continue;
        }
        differ += every;
        ++scored;
        unsorted += i % 500 == 1;
        double sum = 0.0, sumsq = 0.0;
        std::vector<double> reported, scores;
        std::vector<char> can_report;
        for (const auto& hit : expected.hits_)
        {
          scores.push_back(score(hit));
          can_report.push_back(detail.matched_prefix_ions + detail.matched_suffix_ions >= int(model->min_matched_ions));
          if (can_report.back()) reported.push_back(scores.back());
          sum += scores.back();
          sumsq += scores.back() * scores.back();
        }
        const auto& pool = scoring.pools[i];
        differ += pool.count != expected.hits_.size() || std::fabs(pool.sum - sum) > 1e-10 * sum || std::fabs(pool.sumsq - sumsq) > 1e-10 * sumsq;
        std::sort(reported.rbegin(), reported.rend());
        const double last = reported.empty() ? 0.0 : reported[std::min<Size>(reported.size(), 2) - 1];
        Size taken = 0;
        for (Size k = 0; k < scores.size(); ++k)
        {
          if (!can_report[k] || scores[k] < last) continue;
          while (taken < sms[i].hits_.size() && !same(sms[i].hits_[taken], expected.hits_[k])) ++taken; // (in their order)
          differ += taken == sms[i].hits_.size();
        }
      }
      TEST_EQUAL(differ, 0)
      TEST_EQUAL(unsorted, 0)
      return scored;
    };
    FragmentIndex::CandidateScoring without_model = scoring;
    without_model.model.reset();
    std::vector<FragmentIndex::SpectrumMatchesTopN> none;
    std::vector<char> none_done;
    TEST_EXCEPTION(Exception::InvalidParameter, fi.querySpectraOnGPU(spectra, db, electron, none, none_done, {}, &without_model))
    Size scored = run(num_spectra);
    STATUS("scored on the device: " << scored << " of " << num_spectra)
#ifndef __APPLE__
    TEST_EQUAL(scored > num_spectra / 2, true)
    TEST_EQUAL(run(num_spectra, true) > num_spectra / 2, true)
#endif
    // Batches that fail, once or twice: scored with the second attempt, or left to the caller
    p.setValue("gpu", "auto");
    fi.setParameters(p);
    FragmentIndex_test::hooks().batch_fault_every = 2;
    run(1);
    run(1, true);
    FragmentIndex_test::resetHooks();
    // Without the peptide records on the device: not scored
    FragmentIndex_test::hooks().device_index = 1;
    FragmentIndex_test::hooks().index_streamed = true;
    fi.build(db);
    if (fi.isWithoutFragments()) { TEST_EQUAL(run(num_spectra), 0) }
  }
  else SKIPPED_WITHOUT_GPU
  FragmentIndex_test::resetHooks();
}
END_SECTION

START_SECTION(([EXTRA] querySpectraOnGPU() in an open search: the hits of querySpectrum()))
{
  const std::vector<FASTAFile::FASTAEntry> db{
    {"P1", "", "MKACDEFMGNRHILNPQSTVWYAKMLDENQRT"},
    {"P2", "", "GSAMTNPEDLRKVEACDEFMGNRHYSQLKDWM"},
    {"P3", "", "MSTTQNDLKEEAMRLAGVHCDFNPRSTWYQME"}};
  Param p = FragmentIndex().getParameters();
  p.setValue("gpu", "always");
  p.setValue("peptide:enzyme_specificity", "none");
  p.setValue("peptide:min_size", 7);
  p.setValue("peptide:max_size", 25);
  p.setValue("precursor:min_charge", 1);
  p.setValue("precursor:max_charge", 4);
  p.setValue("precursor:mass_tolerance_lower", 150.0);
  p.setValue("precursor:mass_tolerance_upper", 500.0);
  p.setValue("precursor:mass_tolerance_unit", "Da");
  p.setValue("fragment:min_matched_ions", 2);
  p.setValue("modifications:fixed", std::vector<std::string>{"Carbamidomethyl (C)"});
  p.setValue("modifications:variable", std::vector<std::string>{"Oxidation (M)"});
  FragmentIndex fi;
  fi.setParameters(p);
  bool device = true;
  try { fi.build(db); }
  catch (const Exception::InvalidParameter&) { device = false; } // no GPU backend
  MSExperiment spectra; // more than one batch (2048 spectra); the precursor is shifted as by an unknown modification
  TheoreticalSpectrumGenerator tsg;
  const Size num_spectra = device ? 2500 : 0;
  for (Size i = 0; i < num_spectra; ++i)
  {
    const AASequence sequence = fi.reconstructModifiedSequence(fi.getPeptides()[(i * 7919) % fi.getPeptides().size()], db);
    PeakSpectrum theo;
    tsg.getSpectrum(theo, sequence, 1, 2);
    MSSpectrum spectrum;
    for (Size k = 0; k < theo.size(); ++k) { if ((k + i) % 3 != 0) spectrum.push_back(theo[k]); }
    const int charge = 2 + i % 3;
    Precursor precursor;
    precursor.setMZ(sequence.getMZ(charge) + (double(i % 5) * 40.0 - 40.0) / charge);
    precursor.setCharge(i % 4 == 0 ? charge : 0);
    spectrum.setPrecursors({precursor});
    spectrum.setMSLevel(2);
    spectra.addSpectrum(spectrum);
  }
  std::vector<FragmentIndex::SpectrumMatchesTopN> sms;
  std::vector<char> done;
  Size handled = 0;
  try { handled = fi.querySpectraOnGPU(spectra, db, std::vector<char>(num_spectra, 0), sms, done); }
  catch (const Exception::InvalidParameter&) { device = false; } // no device
  if (device)
  {
    TEST_EQUAL(fi.searchesOnGPU(), true)
    TEST_EQUAL(handled, num_spectra)
    Size differ = 0, num_hits = 0;
    for (Size i = 0; i < num_spectra; ++i)
    {
      FragmentIndex::SpectrumMatchesTopN expected;
      fi.querySpectrum(spectra[i], db, expected, false);
      num_hits += expected.hits_.size();
      differ += !std::equal(expected.hits_.begin(), expected.hits_.end(), sms[i].hits_.begin(), sms[i].hits_.end(), [](const auto& a, const auto& b)
      {
        return std::tie(a.num_matched_, a.precursor_charge_, a.isotope_error_, a.peptide_idx_)
               == std::tie(b.num_matched_, b.precursor_charge_, b.isotope_error_, b.peptide_idx_);
      });
    }
    TEST_EQUAL(differ, 0)
    TEST_EQUAL(num_hits > num_spectra, true)
  }
  else
  {
    // no device for it: with 'auto', the search is one on the CPU from the start
    p.setValue("gpu", "auto");
    FragmentIndex on_cpu;
    on_cpu.setParameters(p);
    on_cpu.build(db);
    TEST_EQUAL(on_cpu.searchesOnGPU(), false)
    TEST_EQUAL(on_cpu.querySpectraOnGPU(spectra, db, std::vector<char>(num_spectra, 0), sms, done), 0)
    SKIPPED_WITHOUT_GPU
  }
}
END_SECTION

START_SECTION((VerSEResources::SearchSize estimateSize(const std::vector<FASTAFile::FASTAEntry>& db)))
{
  // 30,000 different proteins of 200 residues, each twice: estimated from about every 48th sequence
  std::vector<FASTAFile::FASTAEntry> db;
  const std::string residues = "ACDEFGHIKLMNPQRSTVWY";
  uint32_t random = 1;
  for (int p = 0; p < 30000; ++p)
  {
    std::string sequence;
    for (int i = 0; i < 200; ++i) { random = random * 1664525u + 1013904223u; sequence += residues[(random >> 16) % 20]; }
    db.emplace_back("P" + StringUtils::toStr(p), "", sequence);
    db.emplace_back("Q" + StringUtils::toStr(p), "", sequence);
  }
  FragmentIndex index;
  Param param = index.getParameters();
  param.setValue("modifications:variable", std::vector<std::string>{"Oxidation (M)", "Phospho (S)"});
  param.setValue("gpu", "off");
  index.setParameters(param);
  const auto size = index.estimateSize(db);
  TEST_EQUAL(size.residues, 12000000)
  TEST_EQUAL(index.isBuild(), false)
  index.build(db);
  const double peptides = double(index.getPeptides().size());
  TOLERANCE_RELATIVE(1.1)
  TEST_REAL_SIMILAR(double(size.peptides), peptides)
  TEST_REAL_SIMILAR(double(size.fragments), double(index.getNumFragments()))
  // the estimate leaves nothing behind: a database without peptides
  TEST_EQUAL(index.estimateSize({}).peptides, 0)
}
END_SECTION

END_TEST
