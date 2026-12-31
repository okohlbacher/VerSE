// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer: Oliver Kohlbacher $
// $Authors: Oliver Kohlbacher $
// --------------------------------------------------------------------------

#include <OpenMS/CONCEPT/ClassTest.h>
#include <OpenMS/test_config.h>
#include <OpenMS/VerSEFakeCards.h>
#include <OpenMS/VerSETestHelpers.h>

///////////////////////////////
#include <OpenMS/ANALYSIS/ID/FragmentIndex.h>
#include <OpenMS/ANALYSIS/ID/VERSE/VerSEResources.h>
#include <OpenMS/CONCEPT/Constants.h>
#include <OpenMS/CONCEPT/LogStream.h>
#include <OpenMS/FORMAT/FASTAFile.h>
#include <OpenMS/KERNEL/MSExperiment.h>
#include <OpenMS/KERNEL/MSSpectrum.h>
#include "../../../../openms/source/ANALYSIS/ID/GPU/FragmentCounter.h"
#include "../../../../openms/source/ANALYSIS/ID/GPU/FragmentCounterCommon.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <new>
#include <sstream>
#include <thread>
#include <tuple>
#include <vector>
#ifdef _OPENMP
  #include <omp.h>
#endif
#ifndef _WIN32
  #include <dlfcn.h>
#endif

using namespace OpenMS;
using VerSETest::Cases;
using VerSETest::LogText;

// What the search on a GPU does where something fails or is at its limit: a batch, a device, the build of the index, a kernel that does
// not compile, an allocation. The hits of every spectrum that the device did are compared with those of the CPU ('gpu' 'off'), and each
// case says how many spectra the device did. Registered only with ENABLE_VERSE_GPU_TESTS: a missing device is a failure.
#ifdef WITH_CUDA
static constexpr bool CUDA = true;
#else
static constexpr bool CUDA = false;
#endif

#ifndef _WIN32
/// operator new of this program: while they are set, the n-th allocation from now on fails, or every one of so many bytes. Only
/// those that code of OpenMS or of this test asks for: a driver or a framework need not survive it.
namespace AllocationFault
{
  std::atomic<long> countdown {0};
  std::atomic<size_t> bytes {SIZE_MAX};

  bool now(size_t size, void* caller)
  {
    if (countdown.load(std::memory_order_relaxed) <= 0 && size != bytes.load(std::memory_order_relaxed)) { return false; }
    Dl_info info;
    if (dladdr(caller, &info) == 0 || std::strstr(info.dli_fname, "OpenMS") == nullptr) { return false; }
    return size == bytes || --countdown == 0;
  }
}
void* operator new(std::size_t size)
{
  if (AllocationFault::now(size, __builtin_return_address(0))) { throw std::bad_alloc(); }
  if (void* p = std::malloc(size == 0 ? 1 : size)) { return p; }
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
#endif

class FragmentIndex_test : public FragmentIndex
{
public:
  using Hooks = GPUTestHooks_;
  static Hooks& hooks() { return gpuTestHooks_(); }
};
using Hooks = FragmentIndex_test::Hooks;
using SetHooks = std::function<void(Hooks&)>;

/// The hooks for the time of a scope
struct Hooked
{
  explicit Hooked(const SetHooks& set)
  {
    FragmentIndex_test::hooks() = Hooks();
    if (set) { set(FragmentIndex_test::hooks()); }
  }
  ~Hooked() { FragmentIndex_test::hooks() = Hooks(); }
};

static Size count(const std::string& text, const std::string& what)
{
  Size n = 0;
  for (size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + 1)) { ++n; }
  return n;
}

using Hits = std::vector<std::tuple<uint32_t, uint16_t, int16_t, Size>>;
static Hits hitsOf(const FragmentIndex::SpectrumMatchesTopN& sms)
{
  Hits hits;
  for (const auto& hit : sms.hits_) { hits.emplace_back(hit.num_matched_, hit.precursor_charge_, hit.isotope_error_, hit.peptide_idx_); }
  return hits;
}

using Values = std::map<std::string, ParamValue>;
static Param parameters(const Values& values, const std::string& gpu)
{
  Param p = FragmentIndex().getParameters();
  for (const auto& [name, value] : Values {{"peptide:enzyme_specificity", "none"}, {"peptide:min_size", 7}, {"peptide:max_size", 25}, {"fragment:min_matched_ions", 2}})
  {
    p.setValue(name, value);
  }
  for (const auto& [name, value] : values) { p.setValue(name, value); }
  p.setValue("gpu", gpu);
  return p;
}

/// A database, parameters and spectra, with the hits of the CPU
struct Search
{
  std::vector<FASTAFile::FASTAEntry> db;
  Values values;
  MSExperiment spectra;
  std::vector<char> electron; ///< electron-activated: every second one, if the index has their ions
  std::vector<Hits> expected;
  Size peptides = 0;

  /// @p n spectra of peptides from all over the index (before them, those of the peptides @p at), without a charge if @p charge is 0
  Search(std::vector<FASTAFile::FASTAEntry> database, Values parameters_, Size n, int charge, const std::vector<Size>& at = {}) :
    db(std::move(database)), values(std::move(parameters_))
  {
    FragmentIndex cpu;
    cpu.setParameters(parameters(values, "off"));
    cpu.build(db);
    peptides = cpu.getPeptides().size();
    VerSETest::Random random(n);
    for (Size i = 0; i < at.size() + n; ++i)
    {
      const Size peptide = i < at.size() ? at[i] : (i - at.size()) * 7919 % peptides;
      MSSpectrum spectrum = VerSETest::probe(cpu.reconstructModifiedSequence(cpu.getPeptides()[peptide], db), charge == 0 ? 2 + int(i % 3) : charge, random, 3, 5);
      if (charge == 0) { spectrum.getPrecursors()[0].setCharge(0); }
      spectra.addSpectrum(spectrum);
    }
    searchOnCpu(cpu);
  }

  void searchOnCpu(FragmentIndex& cpu)
  {
    electron.assign(spectra.size(), 0);
    if (cpu.getParameters().getValue("ions:electron_ions").toBool()) { for (Size i = 0; i < electron.size(); i += 2) { electron[i] = 1; } }
    expected.clear();
    for (Size i = 0; i < spectra.size(); ++i)
    {
      FragmentIndex::SpectrumMatchesTopN sms;
      cpu.querySpectrum(spectra[i], db, sms, electron[i] != 0);
      expected.push_back(hitsOf(sms));
    }
  }

  /// The hits of the CPU anew, after a change of the values or of the spectra
  void searchOnCpu()
  {
    FragmentIndex cpu;
    cpu.setParameters(parameters(values, "off"));
    cpu.build(db);
    searchOnCpu(cpu);
  }

  /// With the first @p n spectra alone
  Search first(Size n) const
  {
    Search s = *this;
    s.spectra.getSpectra().resize(n);
    s.electron.resize(n);
    s.expected.resize(n);
    return s;
  }
};

/// What a query on the device gave
struct Queried
{
  Size done = 0;       ///< spectra of the device
  Size batches = 0;
  Size wrong = 0;      ///< spectra with other hits than on the CPU, or with some although the device did not do them
};
static Queried query(FragmentIndex& index, const Search& s)
{
  Queried q;
  std::vector<FragmentIndex::SpectrumMatchesTopN> sms;
  std::vector<char> done;
  const Size handled = index.querySpectraOnGPU(s.spectra, s.db, s.electron, sms, done, [&q](Size begin, Size end) { q.batches += begin < end; });
  for (Size i = 0; i < done.size(); ++i)
  {
    q.done += done[i];
    q.wrong += hitsOf(sms[i]) != (done[i] ? s.expected[i] : Hits());
  }
  q.wrong += handled != q.done;
  return q;
}

/// An index of @p s on the device: with 'always' it is there or an error, then 'auto', where a batch that fails twice is none. An open search
/// takes one device per 40 batches times its square, in all @p files
static void build(FragmentIndex& index, const Search& s, const Size files = 1)
{
  index.setNumFiles(files);
  index.setParameters(parameters(s.values, "always"));
  index.build(s.db);
  index.setParameters(parameters(s.values, "auto"));
}

struct Result : Queried
{
  Size fragments = 0;  ///< of the index on the device after the query
  std::string plan, log;
};
/// Index and query on the device with the hooks of @p set (without them: a fragment index built on the device)
static Result onDevice(const Search& s, const SetHooks& set)
{
  const Hooked hooked([&](Hooks& h) { h.device_index = 1; if (set) { set(h); } });
  const LogText log;
  Result r;
  {
    FragmentIndex index;
    build(index, s);
    r.plan = index.plan();
    static_cast<Queried&>(r) = query(index, s);
    r.fragments = index.getNumGPUFragments();
  }
  r.log = log.str(); // (with the summaries of the devices)
  return r;
}

/// The three small proteins of most cases: 7 batches of 744 spectra, each with 88 queries (8 charges, 11 isotope errors; 65,536 at most)
static constexpr Size BATCH = 744, SPECTRA = 7 * BATCH;
static const Search& small()
{
  static const Search s({{"P1", "", "MKACDEFMGNRHILNPQSTVWYAKMLDENQRT"}, {"P2", "", "GSAMTNPEDLRKVEACDEFMGNRHYSQLKDWM"}, {"P3", "", "MSTTQNDLKEEAMRLAGVHCDFNPRSTWYQME"}},
                        {{"precursor:min_charge", 1}, {"precursor:max_charge", 8}, {"precursor:isotope_error_min", -5}, {"precursor:isotope_error_max", 5}}, SPECTRA, 0);
  return s;
}

/// 700,000 peptides, with 65 MB of fragments on the device
static const Search& large()
{
  static const Search s(VerSETest::proteins(45, 400, 1), {}, 200, 2);
  return s;
}

/// Spectrum @p i gets @p peaks peaks from the m/z @p from on, @p step apart, and the precursor of the first spectrum (charge 2) at charge 1
static void setPeaks(Search& s, Size i, Size peaks, double from, double step)
{
  MSSpectrum& spectrum = s.spectra[i];
  spectrum.getPrecursors() = s.spectra[0].getPrecursors();
  spectrum.getPrecursors()[0].setCharge(1); // (one series of windows)
  spectrum.getPrecursors()[0].setMZ(s.spectra[0].getPrecursors()[0].getMZ() * 2 - Constants::PROTON_MASS_U);
  spectrum.resize(0);
  for (Size k = 0; k < peaks; ++k) { spectrum.emplace_back(from + step * double(k), 1.0f); }
}

/// The number in @p text after @p what (0: not there)
static Size number(const std::string& text, const std::string& what)
{
  const size_t at = text.find(what);
  return at == std::string::npos ? 0 : std::strtoul(text.c_str() + at + what.size(), nullptr, 10);
}

/// The m/z bin of the fragment index on the device
static uint32_t bin(float mz) { return std::bit_cast<uint32_t>(mz) >> Internal::GPU::MZ_SHIFT; }

static size_t freeMemory() { return Internal::GPU::FragmentCounter::freeMemory(0); }

START_TEST(FragmentIndex_gpu_faults, "$Id$")
#ifndef OPENMS_WINDOWSPLATFORM
const VerSETest::FirstDevice one_device;
#endif

START_SECTION(([EXTRA] a search without a fault: the device does every spectrum, in the batches planned, with the hits of the CPU))
{
  const Result r = onDevice(small(), {});
  TEST_EQUAL(r.done, SPECTRA)
  TEST_EQUAL(r.batches, 7)
  TEST_EQUAL(r.wrong, 0)
  TEST_EQUAL(r.fragments > 0, true)
  ABORT_IF(r.done != SPECTRA) // (no device: nothing below can be tested)
}
END_SECTION

START_SECTION(([EXTRA] a device without the memory: 'gpu' 'auto' warns once in a process and searches on the CPU, 'always' is an error with both figures))
{
  const Hooked hooked([](Hooks& h) { h.small_auto = true; h.free_peptides = 0; }); // (it has the reserve for the batches alone)
  const Search s = small().first(BATCH);
  for (const Size warnings : {1, 0})
  {
    const LogText log;
    FragmentIndex index;
    index.setParameters(parameters(s.values, "auto"));
    index.build(s.db);
    TEST_EQUAL(index.isWithoutFragments(), false)
    TEST_EQUAL(query(index, s).done, 0)
    TEST_EQUAL(count(log.str(), std::string("] No ") + (CUDA ? "CUDA" : "Metal") + " device has the "), warnings)
  }
  FragmentIndex index;
  index.setParameters(parameters(s.values, "always"));
  std::string error;
  try { index.build(s.db); }
  catch (const Exception::InvalidParameter& e) { error = e.what(); }
  const std::string needed = CUDA ? "2048 MiB" : "3072 MiB";
  TEST_EQUAL(error.find("device has the " + needed + " of free memory the GPU search needs (device 0: " + needed + " free at most") != std::string::npos, true)
}
END_SECTION

START_SECTION(([EXTRA] a batch, a device or the fragment index that fails: the other batches keep the device, which has the hits of the CPU, and the log says what happened))
{
  struct { std::string name; SetHooks set; Size lost; std::vector<std::pair<std::string, Size>> log; } const rows[] = {
    // Every batch fails twice: the device is given up after MAX_FAILED_BATCHES (3), when the fourth is on its way
    {"every batch", [](Hooks& h) { h.batch_fault_every = 1; }, 7, {{", searching its spectra on the CPU: ", 4}, {" failed on 3 batches in a row, searching on the CPU", 1}}},
    // The first attempt of batches 2, 4 and 6 fails, of batch 4 the second one as well. That is no failure of the index
    {"every second batch", [](Hooks& h) { h.batch_fault_every = 2; }, 1, {{", trying once more: ", 3}, {", searching its spectra on the CPU: ", 1}, {"in a row", 0}, {"(index failure: ", 0}}},
    {"every third batch", [](Hooks& h) { h.batch_fault_every = 3; }, 1, {{", trying once more: ", 2}, {", searching its spectra on the CPU: ", 1}}},
    {"every third batch, no index", [](Hooks& h) { h.batch_fault_every = 3; h.device_index = 0; }, 1, {{", trying once more: ", 2}}},
    // Every batch on the index fails there, and is counted without it: the index is given up after MAX_INDEX_FAILURES (3), when the fourth batch is on its way
    {"index, every batch", [](Hooks& h) { h.index_fault = "1"; }, 0, {{"GPU fragment index given up: 3 index failures in a row", 1}, {"state given up", 1}, {"failures: index 4, other 0", 1}}},
    // (three failures as well, but not in a row)
    {"index, every second batch", [](Hooks& h) { h.index_fault = "2"; }, 0, {{"given up", 0}, {"state built", 1}, {"failures: index 3, other 0", 1}}},
    {"index, every third batch", [](Hooks& h) { h.index_fault = "3"; }, 0, {{"given up", 0}, {"state built", 1}, {"failures: index 2, other 0", 1}}},
    // Two devices (here: two counters on one) take the batches in turn. One line for each: as many batches together as with one device
    {"two devices", [](Hooks& h) { h.devices = 2; }, 0, {{"GPU device 0: 4 batches. ", 1}, {"GPU device 0: 3 batches. ", 1}}},
    {"four devices", [](Hooks& h) { h.devices = 4; }, 0, {{"in a row", 0}}},
    {"two devices, the second one fails", [](Hooks& h) { h.devices = 2; h.device_fault = 1; }, 3, {{" failed on 3 batches in a row, searching on the others", 1}, {"3 batches. given up", 1}}},
    {"two devices, both fail", [](Hooks& h) { h.devices = 2; h.batch_fault_every = 1; }, 7, {{"searching on the others", 1}, {"searching on the CPU from", 1}}},
#ifdef WITH_CUDA
    // Pinned memory that is not to be had is no reason to drop the index. It is asked for when a batch is staged, which has no second attempt, and at its upload
    {"pinned memory of a batch", [](Hooks& h) { h.index_fault = "pinned1"; }, 1, {{"failed, searching its spectra on the CPU", 1}, {"trying once more", 0}, {"state built", 1}}},
    {"pinned memory of its jobs", [](Hooks& h) { h.index_fault = "pinned2"; }, 0, {{"trying once more", 1}, {"state built", 1}, {"failures: index 0, other 1", 1}}},
    // The index fails and is dropped, and the records cannot be uploaded in its place: nothing can be counted from there on
    {"index and records", [](Hooks& h) { h.index_fault = "upload"; h.index_streamed = true; }, 7, {{"state dropped", 0}, {" failed on 3 batches in a row, searching on the CPU", 1}}},
#endif
  };
  Cases cases;
  for (const auto& row : rows)
  {
    const Result r = onDevice(small(), row.set);
    cases.check(row.name + ": spectra", r.done, SPECTRA - row.lost * BATCH);
    cases.check(row.name + ": wrong", r.wrong, 0);
    for (const auto& [what, n] : row.log) { cases.check(row.name + ": '" + what + "'", count(r.log, what), n); }
    if (!cases.failed.empty()) { STATUS(row.name << "\n" << r.log) }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

#ifndef OPENMS_WINDOWSPLATFORM
START_SECTION(([EXTRA] an open search on several devices: the hits of the CPU for any size of the batches, and the devices left go on without one that fails, also one not used before))
{
  const VerSETest::AllDevices all;
  const auto parameters_of = [](Values values)
  {
    values["precursor:mass_tolerance_lower"] = values["precursor:mass_tolerance_upper"] = 150.0;
    values["precursor:mass_tolerance_unit"] = "Da";
    return values;
  };
  const Search s(small().db, parameters_of({{"precursor:min_charge", 1}, {"precursor:max_charge", 8}}), 300, 0);
  const std::vector<VerSETest::FakeCards::Card> idle(8, {140, 139});
  Cases cases;
  for (const int n : {1, 2, 4, 8})
  {
    for (const int batch : {1, 7, 60, 2048})
    {
      Internal::GPU::Devices devices(std::make_shared<VerSETest::FakeCards>(std::vector(idle.begin(), idle.begin() + n)));
      const Hooked hooked([&](Hooks& h) { h.gpus = &devices; h.open_batch = batch; });
      FragmentIndex index;
      build(index, s, batch < 60 ? 64 : 1); // (43 batches of 7 in each of 64 files: work for all devices)
      const std::string name = std::to_string(n) + " devices, batches of " + std::to_string(batch) + ": ";
      cases.check(name + "devices before a query", index.openSearchGPUs(), 0);
      const Queried q = query(index, s);
      cases.check(name + "done", q.done, 300);
      cases.check(name + "wrong", q.wrong, 0);
      cases.check(name + "devices", index.openSearchGPUs(), batch >= 60 ? 1 : n);
    }
  }

  // Three devices with 15 batches of 20 spectra in each of 24 files: after a query, some fail
  struct { std::string name; SetHooks set; Size lost, others_go_on, cpu_goes_on; int left; } const rows[] = {
    {"none", {}, 0, 0, 0, 3},
    {"one", [](Hooks& h) { h.device_fault = 1; }, 3 * 20, 1, 0, 2},
    {"all", [](Hooks& h) { h.batch_fault_every = 1; }, 4 * 300, 2, 1, 0},
    {"every third batch", [](Hooks& h) { h.batch_fault_every = 3; }, 4 * 2 * 20, 0, 0, 3}}; // (6 and 12, twice)
  for (const auto& row : rows)
  {
    Internal::GPU::Devices devices(std::make_shared<VerSETest::FakeCards>(std::vector(idle.begin(), idle.begin() + 3)));
    const Hooked hooked([&](Hooks& h) { h.gpus = &devices; h.open_batch = 20; });
    const LogText log;
    {
      FragmentIndex index;
      build(index, s, 24);
      cases.check(row.name + ": done before", query(index, s).done, 300);
      if (row.set) { row.set(FragmentIndex_test::hooks()); }
      Size done = 0, wrong = 0;
      for (int round = 0; round < 4; ++round)
      {
        const Queried q = query(index, s);
        done += q.done;
        wrong += q.wrong;
      }
      cases.check(row.name + ": done", done, 4 * 300 - row.lost);
      cases.check(row.name + ": wrong", wrong, 0);
      cases.check(row.name + ": devices left", index.openSearchGPUs(), row.left);
    }
    cases.check(row.name + ": the others go on", count(log.str(), "continuing on the devices other than "), row.others_go_on);
    cases.check(row.name + ": the CPU goes on", count(log.str(), "continuing on the CPU"), row.cpu_goes_on);
    for (int d = 0; d < 3; ++d) { cases.check(row.name + ": batches of a device", number(log.str(), "GPU device " + std::to_string(d) + ": ") >= 3, true); }
  }

  // 8 batches of 40 spectra are work for one device only: if it fails, or its set-up, the next one takes its place
  struct { std::string name; int devices; SetHooks set; Size done, others_go_on, cpu_goes_on; int left; } const short_rows[] = {
    {"no fault", 3, {}, 2 * 300, 0, 0, 1},
    {"the first fails", 3, [](Hooks& h) { h.device_fault = 0; }, 2 * 300 - 3 * 40, 1, 0, 1},
    {"all fail", 3, [](Hooks& h) { h.batch_fault_every = 1; }, 0, 2, 1, 0},
    {"the set-up of the first fails", 3, [](Hooks& h) { h.setup_fault = true; }, 2 * 300, 0, 0, 1},
    {"the set-up of the only one fails", 1, [](Hooks& h) { h.setup_fault = true; }, 0, 0, 0, 0}};
  for (const auto& row : short_rows)
  {
    Internal::GPU::Devices devices(std::make_shared<VerSETest::FakeCards>(std::vector(idle.begin(), idle.begin() + row.devices)));
    const Hooked hooked([&](Hooks& h) { h.gpus = &devices; h.open_batch = 40; });
    if (row.set) { row.set(FragmentIndex_test::hooks()); }
    const LogText log;
    FragmentIndex index;
    build(index, s);
    Size done = 0, wrong = 0;
    for (int round = 0; round < 2; ++round)
    {
      const Queried q = query(index, s);
      done += q.done;
      wrong += q.wrong;
    }
    cases.check(row.name + ": done", done, row.done);
    cases.check(row.name + ": wrong", wrong, 0);
    cases.check(row.name + ": devices left", index.openSearchGPUs(), row.left);
    cases.check(row.name + ": on the GPU", index.searchesOnGPU(), row.left > 0);
    cases.check(row.name + ": the others go on", count(log.str(), "continuing on the devices other than "), row.others_go_on);
    cases.check(row.name + ": the CPU goes on", count(log.str(), "continuing on the CPU"), row.cpu_goes_on);
  }

  // An error of one device ends the query on all, and leaves every one free for the next query; so do the queries of 8 threads at once
  Internal::GPU::Devices devices(std::make_shared<VerSETest::FakeCards>(std::vector(idle.begin(), idle.begin() + 4)));
  const Hooked hooked([&](Hooks& h) { h.gpus = &devices; h.open_batch = 7; });
  FragmentIndex index;
  build(index, s, 16);
  index.setParameters(parameters(s.values, "always"));
  for (int round = 0; round < 4; ++round)
  {
    FragmentIndex_test::hooks().batch_fault_every = 1;
    TEST_EXCEPTION_WITH_MESSAGE(Exception::InvalidParameter, query(index, s), "The GPU search failed, but 'gpu' is 'always'. Set it to 'auto' to go on on the CPU then: failure injected (test)")
    FragmentIndex_test::hooks().batch_fault_every = 0;
    std::atomic<Size> done {0}, wrong {0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t)
    {
      threads.emplace_back([&]()
      {
        const Queried q = query(index, s);
        done += q.done;
        wrong += q.wrong;
      });
    }
    for (std::thread& t : threads) { t.join(); }
    TEST_EQUAL(done, 8 * 300)
    TEST_EQUAL(wrong, 0)
    TEST_EQUAL(index.openSearchGPUs(), 4)
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] a device that is given up, or whose set-up fails, searches no later part of the database))
{
  const auto cards = std::make_shared<VerSETest::FakeCards>(std::vector<VerSETest::FakeCards::Card>(2, {140, 139}));
  Internal::GPU::Devices devices(cards);
  const VerSETest::AllDevices all;
  const Hooked hooked([&](Hooks& h) { h.device_index = 1; h.gpus = &devices; h.device_fault = 1; });
  const LogText log;
  FragmentIndex index;
  build(index, small());
  TEST_EQUAL(count(index.plan(), " Device 1 searches as well."), 1)
  TEST_EQUAL(query(index, small()).wrong, 0)
  TEST_EQUAL(count(log.str(), "GPU device 1 failed on 3 batches in a row, searching on the others"), 1)
  FragmentIndex_test::hooks().device_fault = -1;
  build(index, small());
  TEST_EQUAL(count(index.plan(), " searches as well."), 0)
  const Queried later = query(index, small());
  TEST_EQUAL(later.done, SPECTRA)
  TEST_EQUAL(later.wrong, 0)
  TEST_STRING_EQUAL(cards->contexts(), "1/0 1/1")

  FragmentIndex_test::hooks().setup_fault = true;
  FragmentIndex_test::hooks().small_auto = true;
  FragmentIndex other;
  other.setParameters(parameters(small().values, "auto"));
  other.build(small().db);
  TEST_EQUAL(other.isWithoutFragments(), false)
  FragmentIndex_test::hooks().setup_fault = false;
  other.build(small().db);
  TEST_EQUAL(count(other.plan(), " device 1)"), 1)
  TEST_EQUAL(query(other, small()).done, SPECTRA)
}
END_SECTION
#endif

START_SECTION(([EXTRA] with 'gpu' 'always' a batch that fails twice is an error, and the index searches again afterwards))
{
  const Hooked hooked([](Hooks& h) { h.device_index = 1; });
  FragmentIndex index;
  build(index, small());
  index.setParameters(parameters(small().values, "always"));
  for (int round = 0; round < 4; ++round) // (more than the slots of a device: none is lost)
  {
    FragmentIndex_test::hooks().batch_fault_every = 1;
    TEST_EXCEPTION_WITH_MESSAGE(Exception::InvalidParameter, query(index, small()), "The GPU search failed, but 'gpu' is 'always'. Set it to 'auto' to go on on the CPU then: failure injected (test)")
    FragmentIndex_test::hooks().batch_fault_every = 0;
    const Queried q = query(index, small());
    TEST_EQUAL(q.done, SPECTRA)
    TEST_EQUAL(q.wrong, 0)
  }
}
END_SECTION

START_SECTION(([EXTRA] a batch ends at 2,048 spectra or 65,536 queries, and one more begins the next batch))
{
  // one query of each spectrum, and 64 (8 charges, 8 isotope errors)
  Values one = small().values, many = small().values;
  one["precursor:isotope_error_min"] = one["precursor:isotope_error_max"] = 0;
  many["precursor:isotope_error_min"] = -3;
  many["precursor:isotope_error_max"] = 4;
  const Search spectra(small().db, one, 2049, 2), queries(small().db, many, 1025, 0);
  Cases cases;
  for (const Search* s : {&spectra, &queries})
  {
    const Size most = s->spectra.size() - 1;
    for (const Size n : {most - 1, most, most + 1})
    {
      const Result r = onDevice(s->first(n), {});
      cases.check(std::to_string(n) + " spectra: batches", r.batches, n > most ? 2 : 1);
      cases.check(std::to_string(n) + " spectra: done", r.done, n);
      cases.check(std::to_string(n) + " spectra: wrong", r.wrong, 0);
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] a spectrum past the 16 bits of a match count or of the windows is left to the CPU, one just within them and the rest of the batch are not))
{
  // The longest peptides have 25 residues, twice as many fragments: up to 1,310 peaks at one m/z give at most 65,500 matches
  Search s = small().first(BATCH);
  const double at = s.spectra[0][s.spectra[0].size() / 2].getMZ(); // (of a fragment)
  setPeaks(s, 10, 1310, at, 0.0);
  setPeaks(s, 11, 1311, at, 0.0);
  setPeaks(s, 12, 65535, 160.0, 0.025);
  setPeaks(s, 13, 65536, 160.0, 0.025);
  s.searchOnCpu();
  Cases cases;
  for (const int device_index : {0, 1})
  {
    const Hooked hooked([&](Hooks& h) { h.device_index = device_index; });
    FragmentIndex index;
    build(index, s);
    std::vector<FragmentIndex::SpectrumMatchesTopN> sms;
    std::vector<char> done;
    const Size handled = index.querySpectraOnGPU(s.spectra, s.db, s.electron, sms, done);
    const std::string name = device_index ? "index, " : "no index, ";
    cases.check(name + "done", handled, BATCH - 2);
    for (const Size i : {10, 11, 12, 13}) { cases.check(name + "spectrum " + std::to_string(i), Size(done[i]), i % 2 == 0); }
    Size wrong = 0;
    for (Size i = 0; i < BATCH; ++i) { wrong += hitsOf(sms[i]) != (done[i] ? s.expected[i] : Hits()); }
    cases.check(name + "wrong", wrong, 0);
  }
  uint32_t most = 0;
  for (const auto& hit : s.expected[10]) { most = std::max(most, std::get<0>(hit)); }
  cases.check("the dense spectrum has more matches than a histogram has bins", most >= 1310, true);
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] a minimum of 254 matches is searched on the device, one of 255 and more is left to the CPU, or an error with 'gpu' 'always'))
{
  Search s = small().first(BATCH);
  for (Size i = 0; i < BATCH; i += 7) // (300 peaks at one fragment: a few spectra have hits)
  {
    MSSpectrum& spectrum = s.spectra[i];
    spectrum.resize(spectrum.size() + 300, spectrum[spectrum.size() / 2]);
    spectrum.sortByPosition();
  }
  Cases cases;
  for (const int least : {254, 255, 1000})
  {
    s.values["fragment:min_matched_ions"] = least;
    s.searchOnCpu();
    const std::string name = std::to_string(least);
    if (least < 1000) { cases.check(name + ": hits", std::any_of(s.expected.begin(), s.expected.end(), [](const Hits& h) { return !h.empty(); }), true); }
    const Result r = onDevice(s, {});
    cases.check(name + ": done", r.done, least == 254 ? BATCH : 0);
    cases.check(name + ": wrong", r.wrong, 0);
    cases.check(name + ": reason", count(r.log, "searching its spectra on the CPU: fragment:min_matched_ions is too large for the GPU search."), least == 254 ? 0 : 1);
    const Hooked hooked([](Hooks& h) { h.device_index = 1; });
    FragmentIndex index;
    build(index, s);
    index.setParameters(parameters(s.values, "always"));
    std::string error;
    try { cases.check(name + ": 'always'", query(index, s).done, BATCH); }
    catch (const Exception::InvalidParameter& e) { error = e.what(); }
    cases.check(name + ": error", error.find("fragment:min_matched_ions is too large for the GPU search.") != std::string::npos, least > 254);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] reasons for no fragment index on the device: the plan names them, and the device counts without one, with the hits of the CPU))
{
  const size_t none = SIZE_MAX / 2;
  struct { std::string name; Values values; SetHooks set; bool index; std::string plan; } const rows[] = {
    {"no reason", {}, {}, true, "with a fragment index of "},
    {"c ions", {{"ions:add_c_ions", "true"}}, {}, false, "not used: c, z or z+1 ions; "},
    {"z+1 ions", {{"ions:add_zp1_ions", "true"}}, {}, false, "not used: c, z or z+1 ions; "},
    {"electron-activated spectra", {{"ions:electron_ions", "true"}}, {}, false, "not used: ions of electron-activated spectra; "},
    {"wide tolerance", {{"fragment:mass_tolerance", 0.5}, {"fragment:mass_tolerance_unit", "Da"}}, {}, false, "not used: fragment:mass_tolerance 0.5 Da: a window can span 64 m/z bins"},
    {"m/z below 1", {{"fragment:min_mz", 0}, {"fragment:max_mz", 800}}, {}, false, "not used: fragment m/z range 0 to 800 (the index needs 1 <= min_mz <= max_mz)"},
    {"no memory left", {}, [](Hooks& h) { h.index_keep_free = none; }, false, "freed: memory: "},
    // 2,484 groups of 64 m/z bins: the build with CUDA scans at most 2,048
    {"wide m/z range", {{"fragment:min_mz", 6}, {"fragment:max_mz", 5000}}, {}, !CUDA, CUDA ? "not used: the fragment m/z range 6 to 5000 has " : "with a fragment index of "},
  };
  Cases cases;
  for (const auto& row : rows)
  {
    Values values = small().values;
    for (const auto& [key, value] : row.values) { values[key] = value; }
    const Search s(small().db, values, BATCH, 0);
    const Result r = onDevice(s, row.set);
    cases.check(row.name + ": done", r.done, BATCH);
    cases.check(row.name + ": wrong", r.wrong, 0);
    cases.check(row.name + ": index", r.fragments > 0, row.index);
    cases.check(row.name + ": '" + row.plan + "' in '" + r.plan + "'", r.plan.find(row.plan) != std::string::npos, true);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] the hits do not depend on the threads that prepare the batches, the lanes and the devices))
{
  const Search s = small().first(2 * BATCH);
  Cases cases;
  for (const int devices : {1, 2})
  {
    const Hooked hooked([&](Hooks& h) { h.device_index = 1; h.devices = devices; });
    FragmentIndex index;
    build(index, s);
    for (const uint32_t lanes : {1u, Hooks().lanes})
    {
      FragmentIndex_test::hooks().lanes = lanes;
      for (const int threads : {1, 2, 8, 32})
      {
#ifdef _OPENMP
        const int before = omp_get_max_threads();
        omp_set_num_threads(threads);
#endif
        const Queried q = query(index, s);
#ifdef _OPENMP
        omp_set_num_threads(before);
#endif
        const std::string name = std::to_string(devices) + " devices, " + (lanes == 1 ? "1 lane, " : "all lanes, ") + std::to_string(threads) + " threads: ";
        cases.check(name + "done", q.done, 2 * BATCH);
        cases.check(name + "wrong", q.wrong, 0);
      }
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] queries of 8 threads whose batches fail in turn: each has the hits of its spectra, and every slot of the device is given back))
{
  constexpr Size n = 64, threads = 8, rounds = 5;
  const Search s = small().first(n);
  Cases cases;
  for (const uint32_t lanes : {1, 3})
  {
    for (const bool openmp : {true, false})
    {
      const Hooked hooked([&](Hooks& h) { h.device_index = 1; h.lanes = lanes; h.batch_fault_every = 2; });
      FragmentIndex index;
      build(index, s);
      std::atomic<Size> done {0}, wrong {0};
      const auto queries = [&]()
      {
        for (Size round = 0; round < rounds; ++round)
        {
          const Queried q = query(index, s);
          done += q.done;
          wrong += q.wrong;
        }
      };
      if (openmp)
      {
#pragma omp parallel for num_threads(int(threads)) schedule(static, 1)
        for (SignedSize t = 0; t < SignedSize(threads); ++t) { queries(); }
      }
      else
      {
        std::vector<std::thread> plain;
        for (Size t = 0; t < threads; ++t) { plain.emplace_back(queries); }
        for (std::thread& t : plain) { t.join(); }
      }
      const std::string name = std::to_string(lanes) + " lanes, " + (openmp ? "OpenMP threads: " : "plain threads: ");
      // (every second batch fails, every second of those again; a slot that a failed batch keeps leaves none for the others: a time-out)
      cases.check(name + "done", done, (threads * rounds - threads * rounds / 4) * n);
      cases.check(name + "wrong", wrong, 0);
      FragmentIndex_test::hooks().batch_fault_every = 0;
      cases.check(name + "afterwards", query(index, s).done, n);
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] the first queries of a counter come from 16 threads at once, on an index that fails: no peptide is counted before its record is decoded))
{
  const Search s = small().first(64);
  Size done = 0, wrong = 0;
  constexpr Size rounds = 20;
  for (Size round = 0; round < rounds; ++round)
  {
    const Hooked hooked([](Hooks& h) { h.device_index = 1; h.index_fault = "1"; });
    FragmentIndex index;
    build(index, s);
    std::atomic<Size> done_now {0}, wrong_now {0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 16; ++t)
    {
      threads.emplace_back([&]()
      {
        const Queried q = query(index, s);
        done_now += q.done;
        wrong_now += q.wrong;
      });
    }
    for (std::thread& t : threads) { t.join(); }
    done += done_now;
    wrong += wrong_now;
  }
  TEST_EQUAL(done, rounds * 16 * 64)
  TEST_EQUAL(wrong, 0)
}
END_SECTION

START_SECTION(([EXTRA] every third batch and the fragment index fail together, in searches with other ions, modifications, tolerances, lengths and candidates))
{
  using Names = std::vector<std::string>;
  const Values rows[] = {
    {},
    {{"fragment:mass_tolerance", 0.02}, {"fragment:mass_tolerance_unit", "Da"}},
    {{"fragment:mass_tolerance", 50.0}, {"fragment:mass_tolerance_unit", "ppm"}, {"ions:add_a_ions", "true"}},
    {{"modifications:variable", Names()}, {"modifications:fixed", Names()}},
    {{"modifications:variable", Names {"Oxidation (M)", "Phospho (S)", "Phospho (T)", "Acetyl (Protein N-term)"}}, {"modifications:variable_max_per_peptide", 3}},
    {{"scoring:max_candidates_per_spectrum", 3}},
    {{"fragment:min_matched_ions", 6}, {"ions:add_x_ions", "true"}},
    {{"precursor:mass_tolerance_lower", 0.8}, {"precursor:mass_tolerance_upper", 0.3}, {"precursor:mass_tolerance_unit", "Da"}},
    {{"peptide:min_size", 5}, {"peptide:max_size", 9}},
    {{"peptide:enzyme_specificity", "full"}, {"peptide:missed_cleavages", 2}},
  };
  const std::vector<std::string> faults = CUDA ? std::vector<std::string> {"1", "2", "memory", "smoke", "load"} : std::vector<std::string> {"1", "2", "build_stop"};
  Cases cases;
  for (Size i = 0; i < std::size(rows); ++i)
  {
    Values values = small().values;
    for (const auto& [name, value] : rows[i]) { values[name] = value; }
    const Search s(small().db, values, 6 * BATCH, 0);
    const Result r = onDevice(s, [&](Hooks& h) { h.batch_fault_every = 3; h.index_fault = faults[i % faults.size()]; h.index_streamed = i % 2 == 1; });
    const std::string name = "search " + std::to_string(i) + ": ";
    cases.check(name + "done", r.done, 5 * BATCH); // (both attempts of the last batch fail)
    cases.check(name + "wrong", r.wrong, 0);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] an open search: fragments and candidates of more than the device takes at once, and a batch that is too large for it))
{
  // CUDA counts a batch at once or not at all: two gigabytes of candidates are refused, twice, and the CPU searches. Metal counts it in halves
  const Values open {{"precursor:mass_tolerance_lower", 150.0}, {"precursor:mass_tolerance_upper", 500.0}, {"precursor:mass_tolerance_unit", "Da"},
                     {"fragment:min_matched_ions", 6}, {"scoring:max_candidates_per_spectrum", CUDA ? 100000 : 50000}};
  const Search few(VerSETest::proteins(8, 400, 2), open, 300, 2);
  const Search many(CUDA ? large().db : few.db, open, CUDA ? 2048 : 1000, 2);
  Cases cases;
  for (const Search* s : {&few, &many})
  {
    const std::string name = std::to_string(s->spectra.size()) + " spectra: ";
    const bool refused = CUDA && s == &many;
    const Result r = onDevice(*s, {});
    cases.check(name + "done", r.done, refused ? 0 : s->spectra.size());
    cases.check(name + "wrong", r.wrong, 0);
    cases.check(name + "refused", count(r.log, "The GPU batch is too large."), refused ? 2 : 0);
  }
  // A spectrum whose matches with a peptide could pass 65,535 is left to the CPU: here for seven ion series of 25 residues, and all peaks at one m/z
  Search dense = few.first(20);
  dense.values["precursor:min_charge"] = 1;
  const double at = few.spectra[0][few.spectra[0].size() / 2].getMZ();
  setPeaks(dense, 10, 374, at, 0.0);
  setPeaks(dense, 11, 375, at, 0.0);
  dense.searchOnCpu();
  const Result r = onDevice(dense, {});
  cases.check("dense: done", r.done, 19);
  cases.check("dense: wrong", r.wrong, 0);
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] uploads around the sizes at which they are cut into pieces: no peptide and no residue is lost at a border))
{
  constexpr Size MiB = size_t(1) << 20, piece = 4 * MiB;
  Cases cases;
  // The peptides, 16 bytes each: a protein has as many of 8 residues as it is long, but 7. Metal copies pieces of 4 MiB from 16 MiB on, CUDA of 1 MiB from
  // 4 MiB on, 64 MiB at a time
  std::vector<Size> tables {4 * MiB / 16 - 1, 4 * MiB / 16 + 1, 16 * MiB / 16 - 1, 16 * MiB / 16 + 1};
  if (CUDA) { tables.push_back(64 * MiB / 16 + 1); }
  for (const Size peptides : tables)
  {
    std::vector<Size> at {0, peptides - 1};
    for (Size border = piece / 16; border < peptides; border += piece / 16) { at.insert(at.end(), {border - 1, border}); }
    std::vector<FASTAFile::FASTAEntry> db = VerSETest::proteins(peptides / 50000, 50007, peptides); // (of less than 65,536 residues)
    db.push_back(VerSETest::proteins(1, peptides % 50000 + 7, peptides + 1)[0]);
    const Search s(db, {{"peptide:min_size", 8}, {"peptide:max_size", 8}, {"modifications:variable", std::vector<std::string>()}}, 20, 2, at);
    cases.check("peptides", s.peptides, peptides);
    for (const int device_index : {0, 1})
    {
      const Result r = onDevice(s, [&](Hooks& h) { h.device_index = device_index; });
      const std::string name = std::to_string(peptides) + (device_index ? " peptides, index: " : " peptides: ");
      cases.check(name + "done", r.done, s.spectra.size());
      cases.check(name + "wrong", r.wrong, 0);
    }
  }
  // The residues: small proteins across the borders, between others that trypsin does not cut
  {
    std::vector<FASTAFile::FASTAEntry> db;
    const std::vector<FASTAFile::FASTAEntry> cut = VerSETest::proteins(CUDA ? 18 : 6, 100, 24);
    Size residues = 0;
    const auto add = [&](const FASTAFile::FASTAEntry& protein) { db.push_back(protein); residues += protein.sequence.size(); };
    for (Size k = 0; k < cut.size(); ++k)
    {
      const Size start = k == 0 ? 0 : k * piece - 50; // (the last one past the last border: 17 pieces with CUDA, 5 with Metal)
      while (residues < start) { add({"A" + std::to_string(residues), "", std::string(std::min<Size>(50000, start - residues), 'A')}); }
      add(cut[k]);
    }
    const Search s(db, {{"peptide:enzyme_specificity", "full"}, {"peptide:missed_cleavages", 3}, {"peptide:max_size", 40}}, 300, 2);
    cases.check("peptides across the borders of the residues", s.peptides > 10 * cut.size(), true);
    const Result r = onDevice(s, {});
    cases.check("residues: done", r.done, 300);
    cases.check("residues: wrong", r.wrong, 0);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] the memory that a search takes on the device is within that of its plan, and is given back))
{
  const Search tiny({{"P", "", "MKACDEFMGNRH"}}, {}, 200, 2);
  Cases cases;
  for (const int device_index : {0, 1})
  {
    size_t used_by_tiny = 0, planned_for_tiny = 0;
    for (const Search* s : {&tiny, &large()})
    {
      const std::string name = std::to_string(s->peptides) + (device_index ? " peptides, index: " : " peptides: ");
      onDevice(*s, [&](Hooks& h) { h.device_index = device_index; }); // (what the driver keeps from the first search on)
      const Hooked hooked([&](Hooks& h) { h.device_index = device_index; });
      // Another process on the device (a desktop) can take or free memory meanwhile, what the search does it does every time: up to three times
      size_t used = 0, planned = 0;
      bool within = false, given_back = false;
      for (int round = 0; round < 3 && !(within && given_back); ++round)
      {
        const size_t before = freeMemory();
        {
          FragmentIndex index;
          build(index, *s);
          cases.check(name + "wrong", query(index, *s).wrong, 0);
          size_t residues = 0;
          for (const auto& protein : s->db) { residues += protein.sequence.size(); }
          used = before - freeMemory();
          planned = Internal::GPU::PeptideCounter::requiredMemory(s->peptides, residues)
                    + (device_index ? VerSEResources::deviceIndexMemory({s->peptides, index.getNumGPUFragments(), residues}) : 0);
          STATUS(name << used << " bytes used, " << planned << " planned; " << index.getNumGPUFragments() << " fragments")
        }
        within = used > 0 && used <= planned;
        // (the reserve for the batches in the plan would hide an index that takes more than planned; CUDA gives memory in blocks of 2 MiB)
        if (s != &tiny) { within = within && double(used - used_by_tiny) <= 1.1 * double(planned - planned_for_tiny) + 4e6; }
        given_back = freeMemory() >= before;
      }
      cases.check(name + "used within the plan", within, true);
      cases.check(name + "given back", given_back, true);
      if (s == &tiny)
      {
        used_by_tiny = used;
        planned_for_tiny = planned;
      }
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] two searches that start at the same moment on one device, with the memory for both fragment indexes or for one: the hits of the CPU))
{
  const Search& s = large();
  Cases cases;
  for (const bool for_both : {true, false})
  {
    const Hooked hooked([&](Hooks& h)
    {
      h.device_index = 1;
      if (!for_both) { h.index_keep_free = freeMemory() - 3 * s.peptides * sizeof(Internal::GPU::Peptide) - 100000000; } // (an index has 65 MB, and more while it is built)
    });
    for (int round = 0; round < 3; ++round)
    {
      std::atomic<int> ready {0};
      Queried of_thread[2];
      std::string errors[2];
      std::vector<std::thread> threads;
      for (int t = 0; t < 2; ++t)
      {
        threads.emplace_back([&, t]()
        {
          ++ready;
          while (ready < 2) { std::this_thread::yield(); }
          try
          {
            FragmentIndex index;
            build(index, s);
            of_thread[t] = query(index, s);
          }
          catch (const std::exception& e) { errors[t] = e.what(); }
        });
      }
      for (std::thread& thread : threads) { thread.join(); }
      for (int t = 0; t < 2; ++t)
      {
        const std::string name = std::string(for_both ? "both" : "one") + ", round " + std::to_string(round) + ", search " + std::to_string(t);
        cases.check(name + ": error", errors[t], "");
        cases.check(name + ": done", of_thread[t].done, s.spectra.size());
        cases.check(name + ": wrong", of_thread[t].wrong, 0);
      }
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

#ifdef WITH_CUDA
START_SECTION(([EXTRA] CUDA: each fault of the fragment index costs no hit and no spectrum, with the records on the device and without them, and the next index is built))
{
  Cases cases;
  for (const std::string fault : {"1", "2", "memory", "room", "shared", "smoke", "load"})
  {
    for (const bool streamed : {false, true})
    {
      const Result r = onDevice(small(), [&](Hooks& h) { h.index_fault = fault; h.index_streamed = streamed; });
      const std::string name = fault + (streamed ? ", streamed: " : ": ");
      cases.check(name + "done", r.done, SPECTRA);
      cases.check(name + "wrong", r.wrong, 0);
      // (the counting kernel that takes over knows how many blocks fit the device at a time: else it runs one per SM)
      cases.check(name + "blocks at a time not known", count(r.log, "state dropped") > 0 && count(r.log, "(queries of up to -1,") > 0, false);
      cases.check(name + "next", onDevice(small().first(10), {}).fragments > 0, true);
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

#ifndef _WIN32
START_SECTION(([EXTRA] CUDA: a context of the caller, its own or the primary one of the device, and the memory in it stay as they are))
{
  // The driver alone, which the process has loaded: this test needs no CUDA toolkit. Each call gives 0 if it succeeds
  void* const driver = dlopen("libcuda.so.1", RTLD_NOW);
  ABORT_IF(driver == nullptr)
  using Context = void*;
  using Address = unsigned long long;
  const auto get = reinterpret_cast<int (*)(int*, int)>(dlsym(driver, "cuDeviceGet"));
  const auto create = reinterpret_cast<int (*)(Context*, unsigned, int)>(dlsym(driver, "cuCtxCreate_v2"));
  const auto destroy = reinterpret_cast<int (*)(Context)>(dlsym(driver, "cuCtxDestroy_v2"));
  const auto retain = reinterpret_cast<int (*)(Context*, int)>(dlsym(driver, "cuDevicePrimaryCtxRetain"));
  const auto release = reinterpret_cast<int (*)(int)>(dlsym(driver, "cuDevicePrimaryCtxRelease_v2"));
  const auto push = reinterpret_cast<int (*)(Context)>(dlsym(driver, "cuCtxPushCurrent_v2"));
  const auto pop = reinterpret_cast<int (*)(Context*)>(dlsym(driver, "cuCtxPopCurrent_v2"));
  const auto allocate = reinterpret_cast<int (*)(Address*, size_t)>(dlsym(driver, "cuMemAlloc_v2"));
  const auto fill = reinterpret_cast<int (*)(Address, unsigned char, size_t)>(dlsym(driver, "cuMemsetD8_v2"));
  const auto read = reinterpret_cast<int (*)(void*, Address, size_t)>(dlsym(driver, "cuMemcpyDtoH_v2"));
  Cases cases;
  for (const bool primary : {false, true})
  {
    FragmentIndex::releaseGPUs(); // (no context of the library is left)
    const std::string name = primary ? "primary: " : "own: ";
    constexpr size_t bytes = 1 << 20;
    int device = 0, errors = get(&device, 0);
    Context context = nullptr, popped = nullptr;
    Address memory = 0;
    errors += primary ? retain(&context, device) : create(&context, 0, device); // (create() makes it the one of this thread as well)
    if (primary) { errors += push(context); }
    errors += allocate(&memory, bytes) + fill(memory, 0x5A, bytes);
    cases.check(name + "errors before", errors, 0);
    const Result r = onDevice(small(), {}); // (with the context of the caller on this thread)
    cases.check(name + "done", r.done, SPECTRA);
    cases.check(name + "wrong", r.wrong, 0);
    {
      const Hooked hooked([](Hooks& h) { h.small_auto = true; h.free_peptides = 0; });
      FragmentIndex index; // (does not take the device, for lack of memory)
      index.setParameters(parameters(small().values, "auto"));
      index.build(small().db);
      cases.check(name + "on the CPU", index.isWithoutFragments(), false);
    }
    FragmentIndex::releaseGPUs();
    std::vector<unsigned char> back(bytes, 0);
    errors = push(context) + read(back.data(), memory, bytes);
    cases.check(name + "errors afterwards", errors, 0);
    cases.check(name + "bytes", Size(std::count(back.begin(), back.end(), 0x5A)), bytes);
    pop(&popped);
    primary ? release(device) : destroy(context);
  }
  cases.check("a search afterwards", onDevice(small(), {}).done, SPECTRA);
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION
#endif
#endif

#ifndef WITH_CUDA
START_SECTION(([EXTRA] Metal: an index whose build on the GPU stops or takes too long is built on the CPU, with the same fragments))
{
  const Size fragments = onDevice(large(), {}).fragments;
  struct { std::string name; SetHooks set; std::string log; } const rows[] = {
    {"stopped", [](Hooks& h) { h.index_fault = "build_stop"; }, "the build on the GPU stopped (failure injected (test)); building it on the CPU"},
    {"too long", [](Hooks& h) { h.index_fault = "build_timeout"; }, "the build on the GPU stopped (it took more than 0 s; 0 command buffers committed, 0 in flight); building it on the CPU"},
    {"kernels", [](Hooks& h) { h.metal_limits = "binCountKernel=128"; }, "not built on the GPU: the GPU does not run its kernels at 256 threads in SIMD groups of 32"},
  };
  Cases cases;
  for (const auto& row : rows)
  {
    const Result r = onDevice(large(), row.set);
    cases.check(row.name + ": done", r.done, large().spectra.size());
    cases.check(row.name + ": wrong", r.wrong, 0);
    cases.check(row.name + ": fragments", r.fragments, fragments);
    cases.check(row.name + ": log", count(r.log, row.log), 1);
    cases.check(row.name + ": built on the CPU", count(r.log, "GPU fragment index (Metal, built on the CPU)"), 1);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] Metal: the smaller shapes of the kernels, for a GPU with less threadgroup memory or fewer threads, count the same))
{
  // Queries of up to some 3,000 peptides, more than the 2,048 of a job: peptides of ten times A, S or V
  std::string sequence;
  VerSETest::Random random(16);
  for (int i = 0; i < 40009; ++i) { sequence += "ASV"[random.below(3)]; }
  const Search crowded({{"P", "", sequence}}, {{"peptide:min_size", 10}, {"peptide:max_size", 10}, {"precursor:isotope_error_min", 0}}, 100, 2);
  // compilePeptideKernels(): the threadgroup memory for a job of so many peptides beside 512 windows
  const size_t words = (bin(2000.0f) - bin(150.0f)) / 64 + 1;
  const auto memory = [words](size_t job) { return "memory=" + std::to_string(128 * 8 + 2 * words * 4 + 2 * (words + 1) * 2 + Internal::GPU::BINS * 4 + 64 + 32 * 4 + 2 * job + 512 * 8); };
  struct { std::string limits; bool index; } const rows[] = {
    {"", true}, {memory(1024), true}, {memory(512), true}, {memory(256), true}, {"peptideKernel=64", true}, {"indexKernel=256", false}, {"countKernel=512", true}};
  Cases cases;
  Size jobs = 0;
  for (const auto& row : rows)
  {
    for (const Search* s : {&crowded, &small()})
    {
      const std::string name = "'" + row.limits + "', " + std::to_string(s->peptides) + " peptides: ";
      for (const int device_index : {0, 1})
      {
        const Result r = onDevice(*s, [&](Hooks& h) { h.device_index = device_index; h.metal_limits = row.limits; });
        cases.check(name + "done", r.done, s->spectra.size());
        cases.check(name + "wrong", r.wrong, 0);
        cases.check(name + "index", r.fragments > 0, device_index == 1 && row.index);
      }
    }
    if (row.limits.find("memory") == std::string::npos && !row.limits.empty()) { continue; }
    // (the jobs of the counting kernel, which counts the batch once the index has failed: more of them, the smaller they are)
    const Result r = onDevice(crowded, [&](Hooks& h) { h.device_index = 1; h.index_fault = "1"; h.metal_limits = row.limits; });
    const Size now = number(r.log, "(first attempts), ");
    cases.check("'" + row.limits + "': " + std::to_string(now) + " jobs after " + std::to_string(jobs), now > jobs, true);
    jobs = now;
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] Metal: kernels that do not compile are an error of that search alone, not of the later ones))
{
  {
    const Hooked hooked([](Hooks& h) { h.device_index = 1; h.metal_limits = "countKernel=256"; });
    FragmentIndex index;
    TEST_EXCEPTION_WITH_MESSAGE(Exception::InvalidParameter, build(index, small()), "The GPU search is not available, but 'gpu' is 'always'. Set it to 'auto' to search on the CPU then: "
                                                                                      "Metal: the counting kernel does not run 512 threads per threadgroup")
  }
  const Result r = onDevice(small(), {});
  TEST_EQUAL(r.done, SPECTRA)
  TEST_EQUAL(r.wrong, 0)
}
END_SECTION

START_SECTION(([EXTRA] Metal: the pages of an index built on the CPU are read ahead by the GPU, and its memory is given back with it))
{
  // an index of one page (16 KB: 4,096 entries), and one of more than 2,000
  const Search tiny({{"P", "", "MKACDEFMGNRH"}}, {}, 20, 2);
  Cases cases;
  for (const Search* s : {&tiny, &large()})
  {
    const std::string name = std::to_string(s->peptides) + " peptides: ";
    size_t kept = 0;
    for (int round = 0; round < 2; ++round)
    {
      const Hooked hooked([](Hooks& h) { h.device_index = 1; h.metal_limits = "binCountKernel=128"; h.index_fault = "1"; });
      const LogText log;
      const size_t before = freeMemory();
      {
        FragmentIndex index;
        build(index, *s);
        const Size pages = index.getNumGPUFragments() / 4096 + 1;
        cases.check(name + "pages", s == &tiny ? pages == 1 : pages > 2000, true);
        cases.check(name + "read ahead", count(log.str(), "GPU prefaults of its pages"), 1);
        const size_t with_index = freeMemory();
        for (int k = 0; k < 3; ++k) // (the index is given up after three failures)
        {
          const Queried q = query(index, *s);
          cases.check(name + "done", q.done, s->spectra.size());
          cases.check(name + "wrong", q.wrong, 0);
        }
        cases.check(name + "index given up", index.getNumGPUFragments(), 0);
        cases.check(name + "its memory given back", s == &tiny || freeMemory() > with_index, true); // (the peptides in place of 65 MB)
        STATUS(name << before << " bytes free before, " << with_index << " with the index, " << freeMemory() << " without it")
      }
      STATUS(name << freeMemory() << " bytes free afterwards")
      if (round == 0) { kept = freeMemory(); }
      else { cases.check(name + "memory", freeMemory(), kept); }
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION
#endif

#ifndef _WIN32
START_SECTION(([EXTRA] an allocation that fails in a query on the device or in the set-up of the device: an exception of the query, or a batch for the CPU, never the end of the process))
{
  // The first query of an index, with one allocation after the other failing: those of the batch, of its slot and of the hits; the last
  // search is an open one on two devices
  Values open = small().values;
  open["precursor:mass_tolerance_lower"] = open["precursor:mass_tolerance_upper"] = 150.0;
  open["precursor:mass_tolerance_unit"] = "Da";
  open["precursor:isotope_error_min"] = open["precursor:isotope_error_max"] = 0;
  Cases cases;
  const VerSETest::AllDevices all;
  Internal::GPU::Devices two(std::make_shared<VerSETest::FakeCards>(std::vector<VerSETest::FakeCards::Card>(2, {140, 139})));
  struct { Search s; Internal::GPU::Devices* gpus; } const rows[] = {{small().first(5), nullptr}, {Search(small().db, open, 5, 0), nullptr}, {Search(small().db, open, 10, 0), &two}};
  for (const auto& [s, gpus] : rows)
  {
    Size thrown = 0, left = 0, again = 0, wrong = 0, most = 0;
    for (long n = 1; n < 1000; ++n)
    {
      const Hooked hooked([gpus = gpus](Hooks& h) { h.device_index = 1; h.gpus = gpus; h.open_batch = gpus != nullptr ? 1 : 2048; });
      const LogText log;
      FragmentIndex index;
      build(index, s);
      std::vector<FragmentIndex::SpectrumMatchesTopN> sms;
      std::vector<char> done;
      AllocationFault::countdown = n;
      bool failed = false;
      try { left += index.querySpectraOnGPU(s.spectra, s.db, s.electron, sms, done) < s.spectra.size(); }
      catch (const std::bad_alloc&) { failed = true; }
      if (AllocationFault::countdown.exchange(0) > 0) { break; }
      most = Size(n);
      thrown += failed;
      again += count(log.str(), "trying once more: std::bad_alloc");
      for (Size i = 0; !failed && i < done.size(); ++i) { wrong += hitsOf(sms[i]) != (done[i] ? s.expected[i] : Hits()); }
      wrong += query(index, s).wrong; // (the next query finds the slots as if nothing had been)
    }
    STATUS(most << " allocations of a query: " << thrown << " exceptions, " << again << " batches counted once more, " << left << " left to the CPU")
    cases.check("allocations", most > 10 && most < 999, true);
    cases.check("exceptions", thrown > 0, true);
    cases.check("counted once more", again > 0, true);
    cases.check("wrong", wrong, 0);
  }
  TEST_STRING_EQUAL(cases.failed, "")
#ifndef WITH_CUDA
  {
    // The build of the index on the CPU counts the fragments of a slice in blocks of GCD, into a table for each thread: 4 bytes for each of its m/z bins,
    // for a range wider than that of any index above, so that the tables have to grow
    Values values = small().values;
    values["fragment:min_mz"] = 20;
    values["fragment:max_mz"] = 5000;
    const Search wide(small().db, values, 100, 0);
    const Hooked hooked([](Hooks& h) { h.device_index = 1; h.metal_limits = "binCountKernel=128"; });
    FragmentIndex index;
    AllocationFault::bytes = ((bin(5000.0f) - bin(20.0f) + 1) / 64 + 1) * 64 * 4;
    build(index, wide);
    AllocationFault::bytes = SIZE_MAX;
    TEST_TRUE(index.plan().find("GPU fragment index freed: std::bad_alloc; ") != std::string::npos)
    const Queried q = query(index, wide);
    TEST_EQUAL(q.done, 100)
    TEST_EQUAL(q.wrong, 0)
  }
#endif
}
END_SECTION
#endif

END_TEST
