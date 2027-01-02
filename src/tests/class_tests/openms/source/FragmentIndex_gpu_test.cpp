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
#include <OpenMS/VerSEFakeCards.h>
#include <OpenMS/VerSETestHelpers.h>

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
#include <ios>
#include <limits>
#include <map>
#include <mutex>
#include <new>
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
#include "../../../../openms/source/ANALYSIS/ID/GPU/CandidateScorer.h"

using namespace OpenMS;
using namespace std;

// The sections of FragmentIndex that need a device. Only a build with ENABLE_VERSE_GPU_TESTS has this test: nothing is skipped, and
// a section fails where the search takes no device. Each section
// - checks the number of spectra that querySpectraOnGPU() says the device did: hits as on the CPU alone prove nothing, as all that a
//   device does not do is left to the CPU
// - counts itself once it has searched on the device: the last one compares their number with that of the sections
static Size sections_on_device = 0;
#define NO_DEVICE { STATUS("the search took no device") TEST_TRUE(false) }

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

START_TEST(FragmentIndex, "$Id$")
#ifndef OPENMS_WINDOWSPLATFORM
const VerSETest::FirstDevice one_device;
#endif
FragmentIndex_test::resetHooks();

START_SECTION(([EXTRA] there is a device))
{
  TEST_EQUAL(FragmentIndex::hasGPUBackend(), true)
  TEST_EQUAL(FragmentIndex::numGPUs() > 0, true)
}
END_SECTION

#if defined(_OPENMP) && !defined(_WIN32) // (where allocations can fail: AllocationFaults.h)
START_SECTION(([EXTRA] an allocation failure in an OpenMP region reaches the caller: of an index on the host beside a device, and of a query on it))
{
  // (as in FragmentIndex_test, build())
  const vector<FASTAFile::FASTAEntry> db = {{"P0", "", "MSDEREKTHQPSANLDIKCMYKWTERNDSIQLHTAPKWEAGR"}, {"P1", "", "MSDEREKVLGFHQRMPNASTICYWDLKEGFVR"}};
  const int threads = omp_get_max_threads();
  omp_set_num_threads(2);
  Size failed = 0; // (0: the replacement of operator new does not receive the allocations of libOpenMS)
  {
    FragmentIndex cpu;
    Param p = cpu.getParameters();
    p.setValue("gpu", "off");
    cpu.setParameters(p);
    failed = AllocFault::failEach([]() {}, [&]() { cpu.build(db); }, [&]() { return cpu.isBuild(); });
  }
  // The fragments indexed on the host beside a device that searches without them, and the queries of an open search on a device
  bool device = false;
  {
    FragmentIndex_test fi;
    Param p = fi.getParameters();
    p.setValue("peptide:min_size", 5);
    p.setValue("gpu", "auto");
    fi.setParameters(p);
    const auto build = [&]()
    {
      FragmentIndex_test::hooks().small_auto = true;
      fi.build(db);
      FragmentIndex_test::resetHooks();
    };
    build();
    device = fi.isWithoutFragments();
    if (device)
    {
      const Size faults = AllocFault::failEach(build, [&]() { fi.indexFragmentsOnHost(db, [](Size) { return true; }); }, [&]() { return fi.hostReady(); });
      TEST_EQUAL(faults > 0, failed > 0)
    }
  }
  if (device)
  {
    FragmentIndex_test fi;
    Param p = fi.getParameters();
    p.setValue("peptide:min_size", 5);
    p.setValue("precursor:mass_tolerance_lower", 100.0);
    p.setValue("precursor:mass_tolerance_upper", 500.0);
    p.setValue("precursor:mass_tolerance_unit", "Da");
    p.setValue("gpu", "always");
    fi.setParameters(p);
    fi.build(db);
    MSExperiment spectra;
    for (Size i = 0; i < 40; ++i)
    {
      MSSpectrum spectrum;
      const AASequence sequence = fi.reconstructModifiedSequence(fi.getPeptides()[i % fi.getPeptides().size()], db);
      TheoreticalSpectrumGenerator().getSpectrum(spectrum, sequence, 1, 1);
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
    Size handled = 0;
    const auto clear = [&]()
    {
      sms.assign(spectra.size(), {});
      done.assign(spectra.size(), 0);
    };
    const auto query = [&]() { handled = fi.querySpectraOnGPU(spectra, db, electron_ions, sms, done); };
    clear();
    query();
    TEST_EQUAL(handled, spectra.size())
    const Size faults = AllocFault::failEach(clear, query, [&]() { return handled == spectra.size(); });
    TEST_EQUAL(faults > 0, failed > 0)
    ++sections_on_device;
  }
  else NO_DEVICE
  omp_set_num_threads(threads);
}
END_SECTION
#endif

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
    size_t prepared = 0, prepared_twice = 0;
    FragmentIndex_test::hooks().prepared = &prepared;
    Size handled = fi.querySpectraOnGPU(spectra, db, electron_ions, sms, done, batch_done);
    TEST_EQUAL(check(handled), num_spectra)
    TEST_EQUAL(ranges.back().second, num_spectra)
    // The queries and windows are made batch by batch: those of twice as many spectra take no more memory at a time (two of the
    // three large spectra are in the first batch, at most three in one)
    {
      MSExperiment twice = spectra;
      for (const MSSpectrum& spectrum : spectra) twice.addSpectrum(spectrum);
      std::vector<FragmentIndex::SpectrumMatchesTopN> hits_twice;
      std::vector<char> done_twice;
      FragmentIndex_test::hooks().prepared = &prepared_twice;
      TEST_EQUAL(fi.querySpectraOnGPU(twice, db, std::vector<char>(2 * num_spectra, 0), hits_twice, done_twice, {}), 2 * num_spectra)
      FragmentIndex_test::resetHooks();
      TEST_EQUAL(prepared > 0, true)
      TEST_EQUAL(prepared_twice < prepared * 7 / 4, true)
    }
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
    ++sections_on_device;
  }
  else NO_DEVICE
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
    ++sections_on_device;
  }
  else NO_DEVICE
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
    ++sections_on_device;
  }
  else NO_DEVICE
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
    ++sections_on_device;
  }
  else NO_DEVICE
}
END_SECTION

START_SECTION(([EXTRA] with a device: Size databaseParts(const std::function<VerSEResources::SearchSize(Size)>& largest_part, size_t memory_whole, size_t memory_parts, size_t& index_memory, size_t* by_total = nullptr, size_t reserve = 0, bool parts_for_index = true) const))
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
    TEST_EQUAL(total >= R::deviceIndexBuildMemory(whole) + R::GPU_INDEX_KEEP_FREE, !R::GPU_SHARES_MEMORY) // (with the build of the fragment index on a device with memory of its own)
    TEST_EQUAL(index_memory, R::indexMemory(whole, true))
    if (!R::GPU_SHARES_MEMORY)
    {
      // by a free memory with room for the finished index of the whole, but not for the residues next to it: parts
      FragmentIndex_test::hooks().free_peptides = R::deviceIndexMemory(whole) / 16;
      FragmentIndex_test::hooks().device_index = -1;
      TEST_EQUAL(taken.databaseParts(part, 20 * GiB, 20 * GiB, index_memory) > 1, true)
      FragmentIndex_test::hooks().device_index = 0;
      FragmentIndex_test::hooks().free_peptides = 80000000;
    }
    // by the free memory (no by_total, as a search asks after GPUMemoryTaken): three parts on the device (more, or those
    // of the CPU, should the device of the test have less free memory than the hook leaves)
    TEST_EQUAL(taken.databaseParts(part, 20 * GiB, 20 * GiB, index_memory) > 1, true)
    // room for the peptides of the whole and no more: parts if the build generates some of them again
    FragmentIndex_test::hooks().free_peptides = whole.peptides + whole.residues / 16 + 1;
    const auto repeated = [&](const Size n) { R::SearchSize size = part(n); size.repeats = whole.peptides / 100 / n; return size; };
    TEST_EQUAL(taken.databaseParts(repeated, 20 * GiB, 20 * GiB, index_memory) > 1, true)
    // The device holds each part that is planned for it: proteins of which some are there up to 20 times
    {
      std::mt19937 random(3);
      std::vector<FASTAFile::FASTAEntry> families;
      for (Size protein = 0; protein < 60; ++protein)
      {
        std::string sequence;
        for (int i = 0; i < 300; ++i) { sequence += "ACDEFGHIKLMNPQRSTVWY"[random() % 20]; }
        for (Size copy = 0; copy < 1 + protein % 20; ++copy) { families.push_back({"P" + std::to_string(protein) + "_" + std::to_string(copy), "", sequence}); }
      }
      for (Size i = families.size(); i > 1; --i) { std::swap(families[i - 1], families[random() % i]); }
      p.setValue("gpu", "always");
      p.setValue("peptide:deduplicate", "true");
      FragmentIndex planned;
      planned.setParameters(p);
      R::ProteinShares shares;
      const R::SearchSize size = planned.estimateSize(families, 0, families.size(), nullptr, &shares);
      Size planned_parts = 0, refused = 0;
      for (const Size percent : {300, 150, 80, 50})
      {
        FragmentIndex_test::hooks().free_peptides = size.peptides * percent / 100;
        const Size parts = planned.databaseParts([&](const Size n) { return R::largestPart(size, shares, n); }, 20 * GiB, 20 * GiB, index_memory);
        TEST_TRUE(parts > 1)
        const Size length = (families.size() + parts - 1) / parts;
        for (Size first = 0; first < families.size(); first += length, ++planned_parts)
        {
          FragmentIndex index;
          index.setParameters(p);
          try { index.build(std::span(families).subspan(first, std::min(length, families.size() - first))); }
          catch (const Exception::InvalidParameter&) { ++refused; }
        }
      }
      TEST_TRUE(planned_parts > 10)
      TEST_EQUAL(refused, 0)
      p.setValue("peptide:deduplicate", "false");
      p.setValue("gpu", "auto");
    }
    FragmentIndex_test::hooks().free_peptides = 80000000;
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
    // A quarter of the total memory: up to the peptide (16 bytes each) that it holds beside the reserve of the batches, 3 GiB on
    // Metal and 2 GiB with CUDA. Of 12 GiB, Metal has nothing left. (More fragments than 'auto' leaves to the host.)
    {
      const size_t reserve_of_batches = (R::GPU_SHARES_MEMORY ? 3 : 2) * GiB;
      FragmentIndex_test::hooks().free_peptides = std::numeric_limits<size_t>::max();
      VerSETest::Cases cases;
      for (const size_t gib : {12, 24, 80, 141})
      {
        FragmentIndex_test::hooks().total_memory = gib * GiB;
        const size_t most = (gib * GiB / 4 - reserve_of_batches) / 16;
        for (const size_t more : {0, 1})
        {
          if (most + more == 0) { continue; }
          const auto peptides = [&](const Size) { return R::SearchSize{most + more, 2000000000, 0}; };
          total = 1;
          taken.databaseParts(peptides, 400 * GiB, 400 * GiB, index_memory, &total);
          cases.check(std::to_string(gib) + " GiB, " + std::to_string(most + more) + " peptides", total, more ? 0 : gib * GiB / 4);
        }
      }
      TEST_STRING_EQUAL(cases.failed, "")
      FragmentIndex_test::hooks().total_memory = 64 * GiB;
      FragmentIndex_test::hooks().free_peptides = 80000000;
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
      // (b) the whole database, four parts, each searched without the index: nine that keep it.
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
          TEST_EQUAL(ocean_parts, R::indexOnGPU() ? 14 : 9)
          TEST_EQUAL(planned.databaseParts(ocean_part, memory, memory, index_memory, nullptr, 212 * GiB / 10), 14) // (the reserve of parts)
        }
        else // 88 and 317 GiB of index on a device with at least 20.8 GiB free (an A30 needs more than 16 parts for the second)
        {
          TEST_TRUE(quarter_parts >= 1 && quarter_parts <= R::gpuMaxIndexedParts(quarter.residues))
          TEST_TRUE(ocean_parts >= 4 && ocean_parts <= R::gpuMaxIndexedParts(ocean.residues))
        }
        // No more parts for the sake of the index of the device: as without it, but where it takes the main memory
        TEST_EQUAL(planned.databaseParts(quarter_part, memory, memory, index_memory, nullptr, 0, false), shared ? 2 : 1)
        TEST_EQUAL(planned.databaseParts(ocean_part, memory, memory, index_memory, nullptr, 0, false), shared ? 9 : 4)
      }
    }
    FragmentIndex_test::resetHooks();
    FragmentIndex::releaseGPUs();
    ++sections_on_device;
  }
  else NO_DEVICE
}
END_SECTION

START_SECTION(([EXTRA] const std::string& plan() const: where a search stays on the CPU although there is a device, and why, and 'always' makes each reason an error))
{
  const std::vector<FASTAFile::FASTAEntry> db{
    {"P1", "", "MKACDEFMGNRHILNPQSTVWYAKMLDENQRT"},
    {"P2", "", "GSAMTNPEDLRKVEACDEFMGNRHYSQLKDWM"}};
  const std::map<std::string, ParamValue> plain, low_memory{{"low_memory", "true"}}, no_peptide{{"peptide:min_mass", 8000}},
    open{{"precursor:mass_tolerance_unit", "Da"}, {"precursor:mass_tolerance_lower", 150.0}, {"precursor:mass_tolerance_upper", 500.0}};
  // the plan, or the error, of an index with these values; without_memory: the free memory holds nothing but the reserve
  const auto plan = [&](const std::string& gpu, const std::map<std::string, ParamValue>& values, const bool small_auto = false, const bool without_memory = false) -> std::string
  {
    Param p = FragmentIndex().getParameters();
    p.setValue("peptide:enzyme_specificity", "none");
    p.setValue("peptide:min_size", 7);
    p.setValue("peptide:max_size", 25);
    p.setValue("gpu", gpu);
    for (const auto& [name, value] : values) { p.setValue(name, value); }
    FragmentIndex index;
    index.setParameters(p);
    FragmentIndex_test::hooks().small_auto = small_auto;
    if (without_memory) { FragmentIndex_test::hooks().free_peptides = 0; }
    std::string text;
    try
    {
      index.build(db);
      text = (index.isWithoutFragments() ? "" : "with fragments, ") + std::string(index.plan());
    }
    catch (const Exception::InvalidParameter& e) { text = std::string("error: ") + e.what(); }
    FragmentIndex_test::resetHooks();
    return text;
  };
  struct { std::string name, planned, expected; } const rows[] = {
    {"always", plan("always", plain), "on the GPU ("},
    {"auto, however small", plan("auto", plain, true), "on the GPU ("},
    {"auto", plan("auto", plain), "with fragments, on the CPU (at most "},
    {"off", plan("off", plain, true), "with fragments, on the CPU ('gpu' is 'off')."},
    {"auto, low_memory", plan("auto", low_memory, true), "with fragments, on the CPU ('low_memory')."},
    {"always, low_memory", plan("always", low_memory), "error: 'gpu' is 'always', but 'low_memory' searches on the CPU."},
    {"auto, open", plan("auto", open, true), "with fragments, on the GPU, if its free memory holds the index (an open search)."},
    {"auto, no fragments", plan("auto", no_peptide, true), "with fragments, on the CPU (no fragments)."},
    {"auto, no memory", plan("auto", plain, true, true), "with fragments, on the CPU (no GPU has the "},
    {"always, no memory", plan("always", plain, false, true), "error: No "},
  };
  VerSETest::Cases cases;
  for (const auto& row : rows) { cases.check(row.name, row.planned.substr(0, row.expected.size()), row.expected); }
  // (the message names the device, what it has and what the search needs)
  const std::string& message = std::end(rows)[-1].planned;
  for (const std::string part : {" of free memory the GPU search needs (device 0: ", " MiB free at most)", ", but 'gpu' is 'always'. Set it to 'auto' to search on the CPU then."})
  {
    cases.check("always, no memory: '" + part + "' in '" + message + "'", message.find(part) != std::string::npos, true);
  }
  TEST_STRING_EQUAL(cases.failed, "")
  sections_on_device += rows[0].planned.find(rows[0].expected) == 0;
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
    ++sections_on_device;
  }
  else NO_DEVICE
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
    ++sections_on_device;
  }
  else NO_DEVICE
}
END_SECTION

START_SECTION(([EXTRA] void indexFragmentsOnHost(const std::vector<FASTAFile::FASTAEntry>& fasta_entries, const std::function<bool(Size)>& fits)))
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
    if (!beside->isWithoutFragments())
    {
      NO_DEVICE
      break;
    }
    TEST_EQUAL(beside->hostBegun() || beside->hostReady(), false)
    TEST_EQUAL(beside->hostFragmentsBeside() >= cpu.getNumFragments(), true) // (an upper bound)
    // query() reads the fragments: an error as long as the index has none, not a result without hits
    const AASequence prefix = cpu.reconstructModifiedSequence(cpu.getPeptides()[0], db).getPrefix(5);
    const Peak1D peak(prefix.getMonoWeight(Residue::BIon, 1), 1.0f);
    const std::pair<size_t, size_t> all_peptides(0, cpu.getPeptides().size());
    TEST_EXCEPTION(Exception::MissingInformation, beside->query(peak, all_peptides, 1))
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
    TEST_EQUAL(cpu.query(peak, all_peptides, 1).empty(), false)
    TEST_EQUAL(beside->query(peak, all_peptides, 1).size(), cpu.query(peak, all_peptides, 1).size())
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
    ++sections_on_device;
  }
}
END_SECTION

#ifdef WITH_CUDA // (Metal has no context to release)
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
  int given_up = -1; // (-1: the search had ended before the thread asked, as on a loaded machine)
  for (int attempt = 0; attempt < 10 && given_up < 0; ++attempt) { given_up = contextGivenUp(p, db); }
  TEST_EQUAL(given_up, 1)
  if (given_up == 1)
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
    ++sections_on_device;
  }
}
END_SECTION
#endif

START_SECTION(([EXTRA] a search that stays on the CPU gives back the devices that its plan or its context thread claimed))
{
  const std::vector<FASTAFile::FASTAEntry> db{{"P1", "", "MKACDEFMGNRHILNPQSTVWYAKMLDENQRT"}, {"P2", "", "GSAMTNPEDLRKVEACDEFMGNRHYSQLKDWM"}};
  const auto cards = std::make_shared<VerSETest::FakeCards>(std::vector<VerSETest::FakeCards::Card>(2, {140, 1.5}));
  const auto contexts = [&cards]()
  {
    int left = 0;
    for (const auto& card : cards->cards) { left += card.made - card.destroyed; }
    return left;
  };
  Internal::GPU::Devices devices(cards);
  FragmentIndex_test::hooks().gpus = &devices;
  FragmentIndex_test::hooks().total_memory = 0; // (the plan asks for the free memory)
  Param p = FragmentIndex().getParameters();
  p.setValue("gpu", "auto");
  for (const bool small_auto : {false, true}) // (too few fragments for a device, or devices without the memory)
  {
    FragmentIndex_test::hooks().small_auto = small_auto;
    FragmentIndex index, with_thread;
    index.setParameters(p);
    size_t index_memory = 0;
    index.databaseParts([](const Size n) { return VerSEResources::SearchSize{20000000 / n, 2000000000 / n, 100000000 / n}; }, size_t(1) << 42, size_t(1) << 42, index_memory);
    TEST_EQUAL(contexts() > 0, true)
    index.build(db);
    TEST_EQUAL(index.isWithoutFragments(), false)
    TEST_EQUAL(contexts(), 0)
    const int asked = cards->cards[0].asked;
    with_thread.startGPUContext(p);
    for (int ms = 0; ms < 60000 && contexts() == 0; ++ms) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
    with_thread.build(db);
    for (int ms = 0; ms < 60000 && contexts() > 0; ++ms) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); } // (nothing waits for the thread)
    TEST_EQUAL(cards->cards[0].asked > asked, true)
    TEST_EQUAL(contexts(), 0)
    if (!small_auto) { continue; }
    // The next build finds the memory
    cards->cards[0].free = 139;
    index.build(db);
    TEST_EQUAL(index.isWithoutFragments(), true)
  }
  devices.releaseAll();
  // A device with the memory for the search, but not with that which the plan counted on
  FragmentIndex planned;
  planned.startGPUContext(p, size_t(1) << 50);
  TEST_EXCEPTION(FragmentIndex::GPUMemoryTaken, planned.build(db))
  TEST_EQUAL(contexts(), 0)
  FragmentIndex_test::resetHooks();
  ++sections_on_device;
}
END_SECTION

START_SECTION(([EXTRA] querySpectraOnGPU() without fragments, with the fragment index on the device: the hits of querySpectrum(), also after failed batches and at a tolerance the index does not suit))
{
  // The counter (and with it the index) is made by build(), so each case builds its own. The index holds every peptide;
  // whatever fails falls back to the counting kernel or the CPU: the hits are compared, and the spectra of the device counted.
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
      const Size handled = fi.querySpectraOnGPU(spectra, db, electron_ions, first, first_done, [](Size, Size) {}); // (the counter, which the copy shares)
      TEST_EQUAL(handled, Size(std::count(first_done.begin(), first_done.end(), 1)))
      TEST_EQUAL(handled > 0, true)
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
            const Size on_device = (other ? fi_wide : fi).querySpectraOnGPU(spectra, db, electron_ions, sms, done, [](Size, Size) {}, nullptr, own ? &narrow : nullptr);
            differ += on_device != Size(std::count(done.begin(), done.end(), 1));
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
    // The first of two devices is given up (it gets the batch of each of these queries, which all fail): the fragments are
    // those of the index of the other one, which goes on searching
    {
      FragmentIndex_test::hooks().device_index = 1;
      FragmentIndex_test::hooks().devices = 2;
      FragmentIndex fi;
      fi.setParameters(p);
      fi.build(db);
      Param lenient = p;
      lenient.setValue("gpu", "auto");
      fi.setParameters(lenient);
      const Size fragments = fi.getNumGPUFragments();
      TEST_EQUAL(fragments > 0, true)
      MSExperiment one;
      one.addSpectrum(spectra[0]);
      std::vector<FragmentIndex::SpectrumMatchesTopN> sms;
      std::vector<char> done;
      FragmentIndex_test::hooks().batch_fault_every = 1;
      for (int query = 0; query < 3; ++query) { TEST_EQUAL(fi.querySpectraOnGPU(one, db, {0}, sms, done, [](Size, Size) {}), 0) }
      FragmentIndex_test::hooks().batch_fault_every = 0;
      TEST_EQUAL(fi.getNumGPUFragments(), fragments)
      TEST_EQUAL(fi.querySpectraOnGPU(one, db, {0}, sms, done, [](Size, Size) {}), 1)
      TEST_TRUE(hits(sms[0]) == expected[0])
      FragmentIndex_test::resetHooks();
    }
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
      Size handled = 0;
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
      q.handled = fi.querySpectraOnGPU(spectra, db, electron_ions, sms, q.done, [&](Size begin, Size end)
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
    TEST_EQUAL(alone.handled, num_spectra)
    TEST_EQUAL(fi.getNumGPUFragments() > 0, true)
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
      std::atomic<Size> handled {0};
      std::vector<std::thread> threads;
      for (int t = 0; t < 6; ++t)
      {
        threads.emplace_back([&, t]()
        {
          handled += queried(fi, nullptr, [&, t](Size begin, Size end)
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
          }).handled;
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
      TEST_EQUAL(handled, 6 * num_spectra)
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
      TEST_EQUAL(unsuited_query.handled, Size(std::count(unsuited_query.done.begin(), unsuited_query.done.end(), 1)))
      TEST_EQUAL(unsuited_query.handled > num_spectra / 2, true)
    }
    FragmentIndex_test::resetHooks();
    ++sections_on_device;
  }
  else NO_DEVICE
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
    if (cuda)
    {
      Param open = p;
      open.setValue("precursor:mass_tolerance_unit", "Da");
      open.setValue("precursor:mass_tolerance_lower", 50.0);
      open.setValue("precursor:mass_tolerance_upper", 50.0);
      FragmentIndex open_cpu;
      open.setValue("gpu", "off");
      open_cpu.setParameters(open);
      open_cpu.build(db);
      const auto expected_open = query(open_cpu);
      open.setValue("gpu", "always");
      // The first attempt packs all eight spectra. After a real overflow only one spectrum's
      // full reservation fits per retry-sized batch, and all its hits must still be returned.
      const Size splits = log.count("Splitting an open-search batch after");
      TEST_EQUAL(run([&](Hooks& h) { h.device_index = 1; h.open_key_limit = residues.size(); }, open, expected_open), num_spectra)
      TEST_EQUAL(log.count("Splitting an open-search batch after"), splits + 1)
      TEST_EQUAL(log.count(again), counted_again + 1 + num_spectra / 2)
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
    ++sections_on_device;
  }
  else NO_DEVICE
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
    ++sections_on_device;
  }
  else NO_DEVICE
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
      precursor.setMZ(i + 1 == num_spectra ? 100000.0 : sequence.getMZ(2 + i % 3)); // the last spectrum has no candidates
      precursor.setCharge(i % 4 == 0 ? 2 + i % 3 : 0);
      spectrum.setPrecursors({precursor});
      spectrum.setMSLevel(2);
      spectra.addSpectrum(spectrum);
    }
    FragmentIndex::CandidateScoring scoring;
    scoring.spectra = &spectra;
    scoring.model = model;
    {
      MSExperiment only_empty;
      only_empty.addSpectrum(spectra[num_spectra - 1]);
      std::vector<FragmentIndex::SpectrumMatchesTopN> sms;
      std::vector<char> done;
      Size empty_on_host = 0;
      TEST_EQUAL(fi.querySpectraOnGPU(only_empty, db, {electron.back()}, sms, done, {}, nullptr, nullptr, nullptr, &empty_on_host), 1)
      TEST_EQUAL(empty_on_host, 1)
      TEST_EQUAL(done.back(), 1)
      TEST_TRUE(sms.back().hits_.empty())
    }
    // The spectra scored there: SCORED, or with @p every (as for a part of the database) those whose candidates all have a score
    const auto run = [&](Size least, bool every = false)
    {
      scoring.every = every;
      std::vector<FragmentIndex::SpectrumMatchesTopN> sms;
      std::vector<char> done;
      Size empty_on_host = 0;
      const Size handled = fi.querySpectraOnGPU(spectra, db, electron, sms, done, {}, &scoring, nullptr, nullptr, &empty_on_host);
      TEST_EQUAL(handled >= least, true)
      TEST_EQUAL(empty_on_host, 1)
      TEST_EQUAL(done.back(), 1)
      TEST_TRUE(sms.back().hits_.empty())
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
          generators[int(electron[i])].getIonSeriesSpectrum(theo, series, sequence, 1, model->max_ion_charge[hit.precursor_charge_]);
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
          can_report.push_back(detail.matched_prefix_ions + detail.matched_suffix_ions >= Size(model->min_matched_ions));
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
    // With a fragment index but without the peptide records on the device: not scored. (There is no such index for electron activation)
    std::fill(electron.begin(), electron.end(), 0);
    p.setValue("ions:electron_ions", "false");
    p.setValue("gpu", "always"); // ('auto' leaves so small an index to the CPU)
    fi.setParameters(p);
    FragmentIndex_test::hooks().device_index = 1;
    FragmentIndex_test::hooks().index_streamed = true;
    fi.build(db);
    TEST_EQUAL(fi.isWithoutFragments(), true)
    TEST_EQUAL(run(num_spectra), 0)
    ++sections_on_device;
  }
  else NO_DEVICE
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
  fi.build(db); // (without a device an error of the first query)
  MSExperiment spectra; // the precursor is shifted as by an unknown modification
  TheoreticalSpectrumGenerator tsg;
  const Size num_spectra = 2500;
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
  TEST_EQUAL(fi.querySpectraOnGPU(spectra, db, std::vector<char>(num_spectra, 0), sms, done), num_spectra)
  TEST_EQUAL(fi.searchesOnGPU(), true)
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
  // With the scoring of the candidates: the pool of HyperScore::computeMassAccuracy(), and every hit that can be the best one or the runner-up
  auto model = std::make_shared<Internal::GPU::ScoreModel>();
  model->series[0][0] = {Residue::getInternalToBIon().getMonoWeight(), 1.0f, 1};
  model->series[0][1] = {Residue::getInternalToYIon().getMonoWeight(), 1.0f, 0};
  model->num_series[0] = 2;
  for (int charge = 0; charge <= 8; ++charge) model->protons[charge] = Constants::PROTON_MASS_U * charge;
  model->mass_error_sd = 7.0;
  model->tolerance = 20.0f / 1e6f;
  model->ppm = 1;
  model->min_matched_ions = 4;
  model->keep = 2;
  for (int charge = 0; charge < 256; ++charge) model->max_ion_charge[charge] = uint8_t(std::clamp(charge - 1, 1, 3));
  FragmentIndex::CandidateScoring scoring;
  scoring.spectra = &spectra;
  scoring.model = model;
  for (const bool every : {false, true})
  {
    FragmentIndex scores; // (the device takes the peptides with the first query that asks for scores)
    scores.setParameters(p);
    scores.build(db);
    scoring.every = every;
    FragmentIndex_test::hooks().open_key_limit = every ? 16'384 : 0;
    TEST_EQUAL(scores.querySpectraOnGPU(spectra, db, std::vector<char>(num_spectra, 0), sms, done, {}, &scoring), num_spectra)
    FragmentIndex_test::hooks().open_key_limit = 0;
    Size scored = 0;
    differ = 0;
    for (Size i = 0; i < num_spectra; ++i)
    {
      FragmentIndex::SpectrumMatchesTopN expected;
      scores.querySpectrum(spectra[i], db, expected, false);
      double sum = 0.0, sumsq = 0.0;
      std::vector<double> own, reported;
      std::vector<char> can_report;
      for (const auto& hit : expected.hits_)
      {
        PeakSpectrum theo;
        std::vector<uint8_t> series;
        HyperScore::PSMDetail detail;
        tsg.getIonSeriesSpectrum(theo, series, scores.reconstructModifiedSequence(scores.getPeptides()[hit.peptide_idx_], db), 1, model->max_ion_charge[hit.precursor_charge_]);
        own.push_back(HyperScore::computeMassAccuracy(20.0, true, spectra[i], theo, series, 7.0, detail));
        can_report.push_back(detail.matched_prefix_ions + detail.matched_suffix_ions >= Size(model->min_matched_ions));
        if (can_report.back()) reported.push_back(own.back());
        sum += own.back();
        sumsq += own.back() * own.back();
      }
      if (every)
      {
        scored += !scoring.scores[i].empty();
#ifdef __APPLE__
        differ += sms[i].hits_.size() != expected.hits_.size() || !scoring.scores[i].empty(); // (no kernel: the CPU scores)
#else
        differ += sms[i].hits_.size() != expected.hits_.size() || scoring.scores[i].size() != own.size();
#endif
        for (Size k = 0; k < std::min(scoring.scores[i].size(), own.size()); ++k)
        {
          differ += !std::isnan(scoring.scores[i][k].score) && !(std::fabs(scoring.scores[i][k].score - own[k]) <= Internal::GPU::IonScorer::error(own[k], scoring.scores[i][k].ions));
        }
        continue;
      }
      if (done[i] != FragmentIndex::CandidateScoring::SCORED) continue;
      ++scored;
      differ += scoring.pools[i].count != own.size() || std::fabs(scoring.pools[i].sum - sum) > 1e-10 * sum || std::fabs(scoring.pools[i].sumsq - sumsq) > 1e-10 * sumsq;
      std::sort(reported.rbegin(), reported.rend());
      const double last = reported.empty() ? 0.0 : reported[std::min<Size>(reported.size(), 2) - 1];
      for (Size k = 0; k < own.size(); ++k)
      {
        if (!can_report[k] || own[k] < last) continue;
        differ += std::none_of(sms[i].hits_.begin(), sms[i].hits_.end(), [&](const auto& hit)
        {
          return hit.peptide_idx_ == expected.hits_[k].peptide_idx_ && hit.precursor_charge_ == expected.hits_[k].precursor_charge_ && hit.num_matched_ == expected.hits_[k].num_matched_;
        });
      }
    }
    TEST_EQUAL(differ, 0)
#ifndef __APPLE__
    TEST_EQUAL(scored > num_spectra / 2, true)
#endif
  }
  ++sections_on_device;
}
END_SECTION

START_SECTION(([EXTRA] a GPU driver that does not answer: build() does not wait for it for ever, and the search goes on on the CPU, or fails with 'gpu' 'always'))
{
  const std::vector<FASTAFile::FASTAEntry> db{{"P1", "", "MKACDEFMGNRHILNPQSTVWYAKMLDENQRT"}, {"P2", "", "GSAMTNPEDLRKVEACDEFMGNRHYSQLKDWM"}};
  if (FragmentIndex::hasGPUBackend())
  {
    const auto cards = std::make_shared<VerSETest::FakeCards>(std::vector<VerSETest::FakeCards::Card>{{140, 139, false, true}});
    Internal::GPU::Devices devices(cards, 1); // (the build waits for 1 s)
    FragmentIndex_test::hooks().small_auto = true;
    FragmentIndex_test::hooks().gpus = &devices;
    for (const std::string gpu : {"auto", "always"})
    {
      for (const size_t one_part_by_total : {0, 1}) // (1: the caller, who decided the parts for the device, plans again)
      {
        FragmentIndex index;
        Param p = index.getParameters();
        p.setValue("gpu", gpu);
        index.setParameters(p);
        index.startGPUContext(p, one_part_by_total);
        if (gpu == "always") { TEST_EXCEPTION(Exception::InvalidParameter, index.build(db)) }
        else if (one_part_by_total == 0)
        {
          index.build(db);
          TEST_EQUAL(index.isWithoutFragments(), false)
          TEST_EQUAL(index.getNumFragments() > 0, true)
          TEST_TRUE(index.plan().find("the GPU driver does not answer") != std::string::npos)
        }
        else
        {
          bool lost = false;
          try { index.build(db); }
          catch (const FragmentIndex::GPUMemoryTaken& taken) { lost = taken.lost; }
          TEST_EQUAL(lost, true) // (for the CPU: no call that waits for the driver)
        }
      }
    }
    // Until the driver answers, no other index of the process asks it: neither one without a context thread, nor one that the host cannot hold,
    // for which the caller plans again
    FragmentIndex waits, other;
    Param p = other.getParameters();
    p.setValue("gpu", "auto");
    waits.startGPUContext(p);
    waits.build(db);
    other.setParameters(p);
    other.build(db);
    TEST_EQUAL(other.isWithoutFragments(), false)
    TEST_TRUE(other.plan().find("the GPU driver does not answer") != std::string::npos)
    FragmentIndex_test::hooks().no_host_index = true;
    other.replanIfGPULost();
    bool lost = false;
    try { other.build(db); }
    catch (const FragmentIndex::GPUMemoryTaken& taken) { lost = taken.lost; }
    TEST_EQUAL(lost, true)
    FragmentIndex_test::hooks().no_host_index = false;
    TEST_EQUAL(cards->cards[0].asked, 1)
    // It has answered: the device is taken as before
    cards->answer();
    std::this_thread::sleep_for(std::chrono::seconds(1));
    FragmentIndex later;
    later.setParameters(p);
    later.build(db);
    TEST_TRUE(later.plan().find("the GPU driver does not answer") == std::string::npos)
    TEST_EQUAL(later.isWithoutFragments(), true)
    ++sections_on_device;
  }
  else NO_DEVICE
  FragmentIndex_test::resetHooks();
}
END_SECTION

START_SECTION(([EXTRA] a GPU that does not end its work: after a time limit the CPU searches, nothing waits for the device again, and no later search takes it))
{
  // The last section with a device: this process has none from here on. The device goes on for some seconds, which no call waits for.
  const auto begin = std::chrono::steady_clock::now();
  const std::vector<FASTAFile::FASTAEntry> db{{"P1", "", "MKACDEFMGNRHILNPQSTVWYAKMLDENQRT"}, {"P2", "", "GSAMTNPEDLRKVEACDEFMGNRHYSQLKDWM"}};
  Param p = FragmentIndex().getParameters();
  p.setValue("fragment:min_matched_ions", 2);
  p.setValue("peptide:missed_cleavages", 2);
  p.setValue("gpu", "off");
  FragmentIndex cpu;
  cpu.setParameters(p);
  cpu.build(db);
  p.setValue("gpu", "auto");
  FragmentIndex_test::hooks().small_auto = true;
  FragmentIndex_test::hooks().index_fault = "hang";
  std::ostringstream log; // of all threads
  for (Logger::LogStream* s : {&getGlobalLogDebug(), &getGlobalLogWarn()}) s->insert(log);
  FragmentIndex fi;
  fi.setParameters(p);
  fi.build(db);
  if (fi.isWithoutFragments())
  {
    MSExperiment spectra;
    TheoreticalSpectrumGenerator tsg;
    for (const FragmentIndex::Peptide& peptide : cpu.getPeptides())
    {
      const AASequence sequence = cpu.reconstructModifiedSequence(peptide, db);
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
    std::atomic<Size> handled {0};
    for (int round = 0; round < 10 && !fi.hostReady(); ++round) // (each device is given up after three batches: one round for one device)
    {
      std::vector<std::thread> queries;
      for (int q = 0; q < 4; ++q) queries.emplace_back([&]()
      {
        std::vector<FragmentIndex::SpectrumMatchesTopN> sms;
        std::vector<char> done;
        handled += fi.querySpectraOnGPU(spectra, db, std::vector<char>(spectra.size(), 0), sms, done);
      });
      for (std::thread& q : queries) q.join();
    }
    TEST_EQUAL(handled, 0)
#ifdef _WIN32 // (the system may end the kernel after 2 s: an error of the driver)
    TEST_TRUE(log.str().find("CUDA: ") != std::string::npos)
#else
    TEST_TRUE(log.str().find("the GPU did not finish in time") != std::string::npos)
#endif
    TEST_EQUAL(fi.hostReady(), true)
    Size differ = 0;
    for (const MSSpectrum& spectrum : spectra)
    {
      FragmentIndex::SpectrumMatchesTopN hits, expected;
      fi.querySpectrum(spectrum, db, hits, false);
      cpu.querySpectrum(spectrum, db, expected, false);
      differ += expected.hits_.empty() || !std::equal(expected.hits_.begin(), expected.hits_.end(), hits.hits_.begin(), hits.hits_.end(), [](const auto& a, const auto& b)
      {
        return std::tie(a.num_matched_, a.precursor_charge_, a.isotope_error_, a.peptide_idx_)
               == std::tie(b.num_matched_, b.precursor_charge_, b.isotope_error_, b.peptide_idx_);
      });
    }
    TEST_EQUAL(differ, 0)
    fi.build(db);
    TEST_EQUAL(fi.isWithoutFragments(), false)
    p.setValue("gpu", "always");
    fi.setParameters(p);
    TEST_EXCEPTION(Exception::InvalidParameter, fi.build(db))
    FragmentIndex::releaseGPUs();
    TEST_TRUE(std::chrono::steady_clock::now() - begin < std::chrono::seconds(30))
#ifdef _WIN32 // (after a process that ends before the kernels do, the GPU stays busy until the next program uses it)
    std::this_thread::sleep_for(std::chrono::seconds(15));
#endif
    ++sections_on_device;
  }
  else NO_DEVICE
  for (Logger::LogStream* s : {&getGlobalLogDebug(), &getGlobalLogWarn()}) s->remove(log);
  FragmentIndex_test::resetHooks();
}
END_SECTION

START_SECTION(([EXTRA] every section above has searched on the device))
{
  Size sections = 17;
#if defined(_OPENMP) && !defined(_WIN32)
  ++sections; // (the allocations that fail)
#endif
#ifdef WITH_CUDA
  ++sections; // (the context given up)
#endif
  TEST_EQUAL(sections_on_device, sections)
}
END_SECTION

END_TEST
