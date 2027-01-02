// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer: Oliver Kohlbacher $
// $Authors: Oliver Kohlbacher $
// --------------------------------------------------------------------------

#include <OpenMS/CONCEPT/ClassTest.h>
#include <OpenMS/test_config.h>

///////////////////////////
#include <OpenMS/ANALYSIS/ID/FragmentIndex.h>
#include <OpenMS/ANALYSIS/ID/VERSE/VerSEResources.h>
#include "../../../../openms/source/ANALYSIS/ID/GPU/DeviceClaim.h"
#include "../../../../openms/source/ANALYSIS/ID/GPU/DevicePlan.h"
///////////////////////////

#include <OpenMS/VerSEFakeCards.h>
#include <OpenMS/VerSETestHelpers.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <numeric>
#include <set>

using namespace OpenMS;
using namespace std;

// The plans of a search for machines and devices that are not there: tables of numbers, the same on every machine. (The tables that the
// measurements of the first platforms gave are in VerSEAlgorithm_test, those of a device that is there in FragmentIndex_gpu_test.)

using R = VerSEResources;
using VerSETest::Cases;
using VerSETest::FakeCards;
using Internal::GPU::CudaPlan;
using Internal::GPU::DeviceClaim;
using Internal::GPU::Devices;
using Internal::GPU::IndexRequest;
using Internal::GPU::MetalPlan;
using Internal::GPU::PeptideCounter;

static size_t gib(const double n) { return size_t(n * double(size_t(1) << 30)); }

// Three searches: tryptic; HLA class II, unspecific; semi-tryptic with phosphorylation (human proteins)
static const R::SearchSize TRYPTIC{5000000, 150000000, 22800000}, HLA{533900000, 13130000000, 22800000}, PHOSPHO{1842068858, 52431258916, 22800000};

/// The parts of a closed search with @p memory of the host and @p free of a device of @p platform (0: none), whose largest of n is @p largest_part(n).
/// @p for_index: those that hold a fragment index on the device, if they are not too many
static Size partsOn(const R::Platform& platform, const function<R::SearchSize(Size)>& largest_part, const size_t memory, const size_t free, const bool always,
                    const bool for_index = true, const bool open = false)
{
  const bool mac = platform.gpu_shares_memory;
  const auto holds = [=](const R::SearchSize& s)
  {
    return s.residues < numeric_limits<uint32_t>::max() - 16 // (FragmentIndex::gpuHolds_())
           && Internal::GPU::closedSearchMemory(s.peptides, s.residues, mac ? MetalPlan::PEPTIDE_RESERVE : CudaPlan::PEPTIDE_RESERVE) <= free;
  };
  const auto holds_index = [=](const R::SearchSize& s)
  {
    return mac ? MetalPlan::gpuBuilds(s.peptides) : R::deviceIndexBuildMemory(s) + platform.gpu_index_keep_free <= free;
  };
  return R::databaseParts(largest_part, memory, memory, !open, holds, always, mac, 0, for_index ? holds_index : function<bool(const R::SearchSize&)>(), platform);
}

/// The same with parts that are all alike
static Size partsOn(const R::Platform& platform, const R::SearchSize& size, const size_t memory, const size_t free, const bool always, const bool for_index = true)
{
  return partsOn(platform, [&](const Size n) { return R::SearchSize{size.peptides / n, size.fragments / n, size.residues / n}; }, memory, free, always, for_index);
}

/// The devices that search each of @p parts parts of a database (each needs 30 GiB) with @p claim, the one with the most free memory first.
/// The calls of a search: the questions of the plan, then for each part the decision, and the set-up of the devices
static string searchParts(DeviceClaim& claim, const bool several, const int parts)
{
  string searched;
  vector<size_t> free;
  for (int question = 0; question < 3; ++question) { claim.choose(0, free, several); }
  for (int part = 0; part < parts; ++part)
  {
    searched += part > 0 ? "| " : "";
    if (claim.choose(gib(30), free, several) < 0)
    {
      claim.giveBack();
      searched += "CPU ";
      continue;
    }
    vector<int> devices{claim.choose(0, free, several)};
    if (several)
    {
      for (const int other : claim.others(devices[0], gib(30))) { devices.push_back(other); }
    }
    for (const int device : devices) { searched += to_string(device) + " "; }
  }
  return searched;
}

START_TEST(VerSEResources, "$Id$")

START_SECTION(([EXTRA] writer count changes at 48 threads and saturates at the configured maximum))
{
  for (const Size threads : {1, 47, 48, 63, 64, 127, 128, 256})
  {
    const int expected = std::clamp(static_cast<int>(threads / 16), 2, VerSEResources::MOST_WRITERS);
    TEST_EQUAL(VerSEResources::writers(threads), expected)
  }
}
END_SECTION

START_SECTION((static Size openFilesInFlight(Size limit, int gpus, Size threads)))
{
  TEST_EQUAL(VerSEResources::openFilesInFlight(16, 0, 96), 3)
  TEST_EQUAL(VerSEResources::openFilesInFlight(16, 3, 96), 5)
  TEST_EQUAL(VerSEResources::openFilesInFlight(16, 4, 95), 6)
  TEST_EQUAL(VerSEResources::openFilesInFlight(16, 4, 96), 10)
  TEST_EQUAL(VerSEResources::openFilesInFlight(5, 4, 96), 5)
  TEST_EQUAL(VerSEResources::openFilesInFlight(16, 8, 128), 14)
}
END_SECTION

START_SECTION(([EXTRA] the constants of the platform are those of its row))
{
#ifdef __APPLE__
  const R::Platform row{true, size_t(8) << 30, 48};
#else
  const R::Platform row{false, size_t(2) << 30, 40};
#endif
  TEST_EQUAL(R::HERE.gpu_shares_memory, row.gpu_shares_memory)
  TEST_EQUAL(R::HERE.gpu_index_keep_free, row.gpu_index_keep_free)
  TEST_EQUAL(R::HERE.gpu_peptide_bytes, row.gpu_peptide_bytes)
  TEST_EQUAL(R::GPU_SHARES_MEMORY, row.gpu_shares_memory)
  TEST_EQUAL(R::GPU_INDEX_KEEP_FREE, row.gpu_index_keep_free)
  TEST_EQUAL(R::indexMemory(HLA, true), row.gpu_peptide_bytes * HLA.peptides) // (without the argument)
  // CUDA leaves the batches what the index leaves free
  TEST_EQUAL(CudaPlan::PEPTIDE_RESERVE, R::ELSEWHERE.gpu_index_keep_free)
}
END_SECTION

START_SECTION(([EXTRA] databaseParts(): one byte less than n parts need makes them n + 1, up to 256))
{
  Cases cases;
  const auto on_host = [](const size_t memory)
  {
    return R::databaseParts([](const Size n) { return R::SearchSize{PHOSPHO.peptides / n, PHOSPHO.fragments / n, 0}; }, memory, memory, true, {});
  };
  for (const Size n : {1, 2, 8, 9, 30, 255, 256})
  {
    // (an even share is taken with a tenth more, of more than 10 parts with 1 % per part up to a half, of the most with a tenth)
    const size_t percent = n == 1 ? 0 : n == 256 ? 10 : min<Size>(50, max<Size>(10, n));
    const auto more = [n, percent](const size_t all) { return all / n + all / n * percent / 100; };
    const size_t needed = R::indexMemory({more(PHOSPHO.peptides), more(PHOSPHO.fragments), 0}, false);
    cases.check(to_string(n) + " parts", on_host(needed), n);
    cases.check(to_string(n) + " parts, a byte short", on_host(needed - 1), n < 256 ? n + 1 : 0);
  }
  cases.check("unknown memory", on_host(numeric_limits<size_t>::max()), 1);
  cases.check("no memory", on_host(0), 0);
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] databaseParts() on the devices of every platform))
{
  struct Row
  {
    string name;
    const R::Platform& platform;
    double memory, free; // GiB: of the host, of the device
    vector<Size> parts, always; // tryptic, HLA, phospho; with 'gpu' 'always' (empty: the same)
  };
  const vector<Row> rows{
    // 'auto' and 'always' differ where the device is no good: with 'auto' the host searches then
    {"RTX 5070 (12 GB), idle", R::ELSEWHERE, 57, 10.5, {1, 8, 4}, {}}, // (4: no more than 16 parts for the sake of the index)
    {"RTX 5070, busy", R::ELSEWHERE, 57, 4, {1, 5, 16}, {}},
    {"RTX 5070, full", R::ELSEWHERE, 57, 2, {1, 3, 10}, {0, 0, 0}},
    {"RTX 4050 (6 GB), idle", R::ELSEWHERE, 57, 5.2, {1, 3, 10}, {}}, // (3 and 10: the index would take 28 and more than 32)
    {"RTX 5080 (16 GB), idle", R::ELSEWHERE, 57, 15, {1, 5, 3}, {}}, // (3: the index would take 22)
    {"A30 (24 GB)", R::ELSEWHERE, 230, 23, {1, 3, 12}, {}},
    {"A100 (80 GB)", R::ELSEWHERE, 460, 79, {1, 1, 4}, {}},
    {"A100, half of it taken", R::ELSEWHERE, 460, 40, {1, 2, 7}, {}},
    {"H200 (141 GB)", R::ELSEWHERE, 1000, 140, {1, 1, 2}, {}},
    {"H200, 30 GiB left", R::ELSEWHERE, 1000, 30, {1, 3, 9}, {}},
    {"H200, 5 GiB left", R::ELSEWHERE, 1000, 5, {1, 3, 1}, {1, 3, 11}}, // (the host holds the whole, the device needs more than 8 parts)
    {"H200, nothing left", R::ELSEWHERE, 1000, 0, {1, 1, 1}, {0, 0, 0}},
    {"MacBook, 36 GB", R::ON_MAC, 23, 27, {1, 6, 26}, {}},
    {"Mac Studio, 256 GB", R::ON_MAC, 212, 222, {1, 2, 6}, {}}, // (the GPU builds an index of up to 344 million peptides)
    {"Mac, 8 GB", R::ON_MAC, 5, 5.3, {1, 48, 160}, {}}};
  Cases cases;
  for (const Row& row : rows)
  {
    const vector<pair<string, R::SearchSize>> searches{{"tryptic", TRYPTIC}, {"HLA", HLA}, {"phospho", PHOSPHO}};
    for (Size s = 0; s < searches.size(); ++s)
    {
      for (const bool always : {false, true})
      {
        cases.check(row.name + ", " + searches[s].first + (always ? ", always" : ", auto"), partsOn(row.platform, searches[s].second, gib(row.memory), gib(row.free), always),
                    always && !row.always.empty() ? row.always[s] : row.parts[s]);
      }
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] databaseParts() on a Mac with little free memory: the smallest index that the GPU still searches))
{
  // 7 GiB, less than the index leaves free: no number of parts fits with it. The device builds it nevertheless, so the parts are small; but
  // not smaller than the device searches (gpuMinFragments()). Fewer and larger ones took 14 of 8 GiB
  Cases cases;
  R::ProteinShares shares{vector<size_t>(33), 0, 0, 0}; // how many proteins hold a peptide
  shares.holders[1] = 100000;
  set<Size> estimated;
  const auto parts = [&](const R::Platform& platform, const size_t min_fragments)
  {
    estimated.clear();
    const auto largest_part = [&](const Size n) { estimated.insert(n); return R::largestPart(HLA, shares, n); };
    const auto holds = [=](const R::SearchSize& s) { return s.fragments >= min_fragments; };
    return R::databaseParts(largest_part, gib(7), gib(7), true, holds, false, platform.gpu_shares_memory, 0, {}, platform);
  };
  const Size without_index = 4; // (48 bytes for each of 533.9 million peptides, a tenth more for a part: 6.6 GiB)
  cases.check("any part", parts(R::ON_MAC, 0), R::GPU_INDEX_GAIN * without_index);
  cases.check("parts of 1e9 fragments", parts(R::ON_MAC, 1'000'000'000), 13); // (13.13e9 fragments: 1.01e9 in 13 parts, 0.94e9 in 14)
  cases.check("parts of 2.6e9 fragments", parts(R::ON_MAC, 2'600'000'000), 5); // (2.63e9 in 5 parts, 2.19e9 in 6)
  cases.check("parts of 3e9 fragments", parts(R::ON_MAC, 3'000'000'000), without_index);
  cases.check("a device with its own memory", parts(R::ELSEWHERE, 1'000'000'000), without_index);
  // Each peptide in four proteins, as with isoforms: the largest of n parts has 1 + q + q^2 + q^3 times an even share, q = 1 - 1/n. So 13 parts instead of 4
  // for the peptides, and 1.02e9 fragments in 50 parts, 0.99991e9 in 51. (By an even share and half as much again, it would be 19 parts with 2.5e9)
  shares.holders[1] = 0;
  shares.holders[4] = 100000;
  cases.check("shared peptides, parts of 1e9 fragments", parts(R::ON_MAC, 1'000'000'000), 50);
  cases.check("few estimates", estimated.size() <= 13, true); // (of the whole, of 4 to 13 parts, and of two more numbers)
  cases.check("shared peptides, a device with its own memory", parts(R::ELSEWHERE, 1'000'000'000), 11); // (40 bytes for each peptide)
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] up to 32 parts so that the device holds the index of each: an ocean metagenome on an A30))
{
  // 38.8 million proteins and as many decoys. How many proteins hold a peptide (in 1e-5): as the sums of 4 to 32 real parts tell
  const R::SearchSize whole{2649620321, 67184105012, 12846600000};
  R::ProteinShares shares{vector<size_t>(33), 0, 0, 0};
  for (const auto& [proteins, peptides] : vector<pair<Size, size_t>>{{1, 77227}, {2, 9116}, {4, 11705}, {8, 1303}, {32, 649}}) { shares.holders[proteins] = peptides; }
  vector<Size> estimated;
  const auto ocean = [&](const Size n) { estimated.push_back(n); return R::largestPart(whole, shares, n); };
  Cases cases;

  // {with an index of each part, as the memory asks} for the free memory in GiB
  struct Device { string name; double free; Size indexed, by_memory; };
  for (const Device& d : vector<Device>{{"A30", 23.4, 24, 4}, {"A30, 2 GiB taken", 21.4, 26, 4}, {"A30, 6 GiB taken", 17.4, 5, 5}, {"A100 (40 GB)", 39.5, 13, 4}, {"RTX PRO 6000", 94, 5, 4},
                                        {"A100 (80 GB)", 79, 6, 4}, {"H200", 140, 4, 4}, {"RTX 5070", 10.5, 9, 9}}) // (17.4 and 10.5 GiB: 32 parts are not enough)
  {
    cases.check(d.name + ", with an index", partsOn(R::ELSEWHERE, ocean, gib(400), gib(d.free), false), d.indexed);
    cases.check(d.name + ", as the memory asks", partsOn(R::ELSEWHERE, ocean, gib(400), gib(d.free), false, false), d.by_memory);
    // (an open search has no index on the device)
    cases.check(d.name + ", open", partsOn(R::ELSEWHERE, ocean, gib(400), gib(d.free), false, true, true), partsOn(R::ELSEWHERE, ocean, gib(400), gib(d.free), false, false, true));
  }
  estimated.clear();
  partsOn(R::ELSEWHERE, ocean, gib(400), gib(23.4), false);
  TEST_TRUE(estimated.size() < 8) // (few estimates: each may take a pass over the database)

  // The parts on an A30 as VerSEAlgorithm::chooseChunkSize_() plans them: with the index if these pay, and not where a calibration would be on a
  // sample of the proteins (in more than GPU_MAX_PARTS parts)
  struct Row { string name; Size files, spectra; bool calibrated; Size parts; };
  for (const Row& row : vector<Row>{{"an Astral run", 1, 740625, false, 24}, {"ten", 10, 5270000, false, 24}, {"eight small files", 8, 80000, false, 24}, {"seven", 7, 70000, false, 4},
                                    {"two small files", 2, 114000, false, 4}, {"a timsTOF run", 1, 226750, false, 4}, {"as large as eight files", 1, 400000, false, 24}, {"a spectrum less", 1, 399999, false, 4},
                                    {"an Astral run, calibrated", 1, 740625, true, 4}, {"ten, calibrated", 10, 5270000, true, 4}})
  {
    const Size indexed = partsOn(R::ELSEWHERE, ocean, gib(400), gib(23.4), false);
    const bool pays = R::indexedPartsPay(row.files, row.spectra, row.calibrated ? 2 * indexed - 1 : indexed) && !(row.calibrated && indexed > R::GPU_MAX_PARTS);
    cases.check(row.name, pays ? indexed : partsOn(R::ELSEWHERE, ocean, gib(400), gib(23.4), false, false), row.parts);
  }

  // A database of fewer residues gets at most 16, such as the human proteins with many modifications
  for (const size_t residues : {(size_t(1) << 30) - 1, size_t(1) << 30})
  {
    cases.check(to_string(residues) + " residues", partsOn(R::ELSEWHERE, {HLA.peptides, HLA.fragments, residues}, gib(57), gib(5.2), false), residues >> 30 ? 28 : 4);
  }

  // A GPU that shares the memory of the host, where that holds no index of it: no more than 16 parts so that it builds the index of each
  const auto shared = [&](const size_t peptides)
  {
    return R::databaseParts(ocean, gib(400), gib(400), true, [](const R::SearchSize& s) { return s.residues < numeric_limits<uint32_t>::max(); }, true, false, 0,
                            [peptides](const R::SearchSize& s) { return s.peptides < peptides; }, R::ON_MAC);
  };
  cases.check("Mac, 16 parts", shared(275'000'000), 16);
  cases.check("Mac, more than 16", shared(250'000'000), 4);
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((static bool VerSEResources::indexedPartsPay(Size files, Size spectra, Size builds)))
{
  // Up to how many builds of an index parts for the sake of the index pay (0: never), by the files and all their MS2 spectra
  struct Row { string name; Size files, spectra, builds; };
  Cases cases;
  for (const Row& row : vector<Row>{{"one small file", 1, 57000, 0}, {"two small files", 2, 114000, 0}, {"three", 3, 171000, 9}, {"ten", 10, 500000, 30}, {"90", 90, 4500000, 270},
                                    {"two files with an unknown number", 2, 0, 0}, {"three", 3, 0, 9}, {"three with few", 3, 9000, 9},
                                    {"a timsTOF run", 1, 226750, 12}, {"an Astral run", 1, 740000, 42}, {"two of them", 2, 1480000, 87},
                                    {"a spectrum less than three files", 1, 149999, 0}, {"as large as three files", 1, 150000, 9}})
  {
    const auto pays = [&](const Size builds) { return R::indexedPartsPay(row.files, row.spectra, builds); };
    cases.check(row.name + ", one part", pays(1), row.builds > 0);
    cases.check(row.name + ", the most", pays(row.builds), row.builds > 0);
    cases.check(row.name + ", one more", pays(row.builds + 1), false);
  }
  // The sizes only tell that a file cannot have as many: runs with 43 kB (mzPeak) and 180 kB (mzML with MS1 spectra) of the bound for each spectrum
  cases.check("the bound of 57,000 spectra", R::mostSpectra(Size(57000) * 43000) >= 57000 && !R::indexedPartsPay(1, R::mostSpectra(Size(57000) * 43000), 3), true);
  for (const Size bytes : {43000, 59000, 180000}) { cases.check("the bound of 226,750 spectra", R::indexedPartsPay(1, R::mostSpectra(Size(226750) * bytes), 12), true); }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((static bool VerSEResources::coresPay(const SearchSize& part, size_t free, size_t total, Size cores, Size files, const Platform& platform)))
{
  // How unspecific searches of the human proteins are planned, as VerSEAlgorithm::chooseChunkSize_() does, on a node with 460 GiB of main memory
  const R::SearchSize phospho1{594000000, 8690000000, 22800000}, large{1842068858, 45000000000, 22800000}; // (HLA class I with phosphorylations; 468 GB in main memory)
  struct Row { string name; R::SearchSize size; double free, total; Size files; bool calibrated; Size cores; string plan; };
  const auto plan = [](const Row& row, const R::Platform& platform)
  {
    // (the largest part has 1 % more for each further part)
    const auto part = [&row](const Size n) { const auto of = [n](const size_t all) { return size_t(double(all) * (0.99 + 0.01 * double(n)) / double(n)); };
                                             return R::SearchSize{of(row.size.peptides), of(row.size.fragments), row.size.residues / n}; };
    const auto pays = [&row](const Size n) { return !(row.calibrated && n > R::GPU_MAX_PARTS) && R::indexedPartsPay(row.files, 0, row.calibrated ? 2 * n - 1 : n); };
    const Size indexed = partsOn(platform, part, gib(460), gib(row.free), false), by_memory = partsOn(platform, part, gib(460), gib(row.free), false, false);
    const Size parts = pays(indexed) ? indexed : by_memory;
    if (parts > 1 && pays(parts) && R::coresPay(part(parts), gib(row.free), gib(row.total), row.cores, row.files, platform)) { return string("cores"); }
    return to_string(parts) + (R::deviceIndexBuildMemory(part(parts)) + platform.gpu_index_keep_free <= gib(row.free) ? " with an index" : " without");
  };
  Cases cases;
  for (const Row& row : vector<Row>{
    // Measured on an A30 with 64 cores, in seconds on the device and on the cores
    {"class II, 5 GiB free", HLA, 5, 24, 90, false, 64, "cores"},                       // 285, 118
    {"class II, 6 GiB", HLA, 6, 24, 90, false, 64, "cores"},                            // 277, 116
    {"class II, 8 GiB", HLA, 8, 24, 90, false, 64, "13 with an index"},                 // 102, 116
    {"class II, 11 GiB", HLA, 11, 24, 90, false, 64, "8 with an index"},                // 70, 116
    {"class II, idle", HLA, 23.4, 24, 90, false, 64, "3 with an index"},
    {"class I with phosphorylations, 5 GiB", phospho1, 5, 24, 90, false, 64, "cores"},  // 164, 110
    {"class II, calibrated", HLA, 5, 24, 90, true, 64, "cores"},                        // 326, 139
    {"class II, ten files", HLA, 5, 24, 10, false, 64, "cores"},                        // 38, 25
    {"class II, three files", HLA, 5, 24, 3, false, 64, "3 without"},                   // 8, 13
    {"class I with phosphorylations, ten files", phospho1, 5, 24, 10, false, 64, "cores"}, // 16, 16
    // The limits, and a case behind them that is not measured
    {"class II, 48 cores", HLA, 5, 24, 90, false, 48, "cores"},
    {"class II, 47 cores", HLA, 5, 24, 90, false, 47, "3 without"},
    {"class II, nine files", HLA, 5, 24, 9, false, 64, "3 without"},
    {"class II, calibrated, 8 GiB", HLA, 8, 24, 90, true, 64, "cores"},                 // (13 parts would be calibrated on a sample)
    // A faster device: 0.6 times the seconds of the A30 on an A100
    {"class II, A100 (40 GB), 5 GiB", HLA, 5, 40, 90, false, 64, "3 without"},
    {"class II, H200, 5 GiB", HLA, 5, 141, 90, false, 64, "3 without"},
    // Idle devices that get parts without an index: as before
    {"many peptides, A30, calibrated", large, 23.4, 24, 90, true, 64, "2 without"},
    {"class II, 8 GB, calibrated", HLA, 7.2, 8, 90, true, 64, "2 without"},
    {"class II, RTX 4050 (6 GB)", HLA, 5.2, 6, 90, false, 64, "3 without"},
    {"a driver that does not tell the total memory", HLA, 5, 0, 90, false, 64, "3 without"}})
  {
    cases.check(row.name, plan(row, R::ELSEWHERE), row.plan);
  }
  // A GPU that shares the memory of the host
  cases.check("Mac", R::coresPay(HLA, gib(5), gib(24), 64, 90, R::ON_MAC), false);
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((static Size VerSEResources::gpusForCores(size_t index, size_t total, double window, Size cores)))
{
  const size_t index = R::deviceIndexBuildMemory(HLA);
  TEST_EQUAL(R::gpusForCores(index, gib(140), 0.08, 64), 1)
  TEST_EQUAL(R::gpusForCores(index, gib(140), 0.08, 192), 3)
  TEST_EQUAL(R::gpusForCores(index / 4, gib(24), 0.08, 32), 1)
  TEST_EQUAL(R::gpusForCores(index / 4, gib(24), 0.08, 64), 2)
  TEST_EQUAL(R::gpusForCores(index, gib(140), 3.0, 64) > 8, true)
  TEST_EQUAL(R::gpusForCores(index, 0, 0.0, 1), 1) // (the driver does not tell its memory)
}
END_SECTION

START_SECTION(([EXTRA] a search that claims further devices next to its plan))
{
  const auto cards = make_shared<FakeCards>(vector<FakeCards::Card>{{140, 20}, {140, 139}, {140, 139}, {140, 30}, {140, 139}});
  Devices devices(cards);
  DeviceClaim claim(devices);
  vector<size_t> free;
  TEST_EQUAL(claim.chooseAhead(free, 8), 1)
  TEST_EQUAL(claim.chooseAhead(free, 8), 1)
  TEST_EQUAL(claim.others(1, gib(30)) == (vector<int>{2, 4}), true)
  TEST_STRING_EQUAL(cards->contexts(), "1/1 1/0 1/0 1/1 1/0")
  TEST_EQUAL(claim.giveBack().size(), 3)
  TEST_STRING_EQUAL(cards->contexts(), "1/1 1/1 1/1 1/1 1/1")
  DeviceClaim two(devices);
  TEST_EQUAL(two.chooseAhead(free, 2), 1)
  TEST_EQUAL(two.others(1, gib(30)) == (vector<int>{2}), true)
}
END_SECTION

START_SECTION(([EXTRA] devicesToStart(): one device to spare, and not those of another process))
{
  using Names = vector<string>;
  const auto start = [](const Names& unused, const size_t needed, const Names& of_others)
  {
    return Internal::GPU::devicesToStart(unused, needed, [&](const string& name) { return count(of_others.begin(), of_others.end(), name) == 0; });
  };
  const Names all{"a", "b", "c", "d"};
  TEST_EQUAL(start(all, 1, {}) == (Names{"a", "d"}), true)
  TEST_EQUAL(start(all, 1, {"a"}) == (Names{"b", "d"}), true)
  TEST_EQUAL(start(all, 2, {"b"}) == (Names{"a", "c", "d"}), true)
  TEST_EQUAL(start(all, 3, {}) == all, true)
  TEST_EQUAL(start(all, 1, all) == (Names{"d", "c"}), true)
}
END_SECTION

START_SECTION(([EXTRA] devicesNamed(): only a list with every number from 0 on names all devices of a machine))
{
  using Internal::GPU::devicesNamed;
  TEST_EQUAL(devicesNamed("0,1,2,3,4,5,6,7"), 8)
  TEST_EQUAL(devicesNamed("1,0"), 2)
  TEST_EQUAL(devicesNamed("0"), 1)
  for (const char* const names : {"", ",", "0,", "0,,1", "1", "0,0", "0,2", "0,1,9", "0,-1", "0, 1", "0,99999999999999999999",
                                  "GPU-5ebe9f43,GPU-0f1a", "MIG-GPU-5ebe9f43/1/0,1"})
  {
    TEST_EQUAL(devicesNamed(names), 0)
  }
}
END_SECTION

START_SECTION(([EXTRA] devicesListed(): the numbers of a list of different device numbers))
{
  using Internal::GPU::devicesListed;
  TEST_EQUAL(devicesListed("5,2") == (std::vector<size_t>{5, 2}), true)
  for (const char* const names : {"", "0,", "0,0", "0,-1", "GPU-5ebe9f43"})
  {
    TEST_EQUAL(devicesListed(names).size(), 0)
  }
}
END_SECTION

START_SECTION(([EXTRA] NVML must not replace a partial CUDA allocation with physical UUIDs))
{
  using Internal::GPU::canNarrowVisibility;
  using Internal::GPU::devicesListed;
  TEST_EQUAL(canNarrowVisibility(devicesListed("0,1"), 2, false), true)
  TEST_EQUAL(canNarrowVisibility(devicesListed("1,0"), 2, false), true)
  TEST_EQUAL(canNarrowVisibility(devicesListed("0,1"), 2, true), false)
  TEST_EQUAL(canNarrowVisibility(devicesListed("0,1"), 8, false), false)
  TEST_EQUAL(canNarrowVisibility(devicesListed("5,2"), 8, false), false)
  TEST_EQUAL(canNarrowVisibility(devicesListed(""), 0, false), false)
  for (const char* mask : {"0,2", "0,0", "0,-1", "GPU-5ebe9f43,GPU-0f1a", "MIG-GPU-5ebe9f43/1/0,1"})
  {
    TEST_EQUAL(canNarrowVisibility(devicesListed(mask), 2, false), false)
  }
}
END_SECTION

START_SECTION(([EXTRA] a search that needs few of the devices))
{
  const auto cards = make_shared<FakeCards>(vector<FakeCards::Card>{{140, 139}, {140, 20}, {140, 139}, {140, 139}, {140, 139}});
  Devices devices(cards);
  DeviceClaim claim(devices);
  claim.limit(2);
  TEST_STRING_EQUAL(searchParts(claim, true, 2), "0 2 | 0 2 ")
  TEST_STRING_EQUAL(cards->contexts(), "1/0 1/1 1/0 0/0 0/0")
  // Others in place of those that are lost
  claim.lose(0);
  claim.lose(2);
  TEST_STRING_EQUAL(searchParts(claim, true, 1), "3 4 ")
}
END_SECTION

START_SECTION(([EXTRA] databaseParts(): only a database in one index leaves out devices))
{
  struct Index : FragmentIndex
  {
    static Devices*& devices() { return gpuTestHooks_().gpus; }
    static bool backend() // (without one, the devices of the test are not asked)
    {
      Devices one(make_shared<FakeCards>(vector<FakeCards::Card>{{140, 139}}));
      devices() = &one;
      const bool found = numGPUs() > 0;
      devices() = nullptr;
      return found;
    }
  };
  // The parts, and whether the search needs fewer than all devices, with so many times the peptides of HLA and so much main memory
  const auto plan = [](const Size times, const size_t memory)
  {
    const auto cards = make_shared<FakeCards>(vector<FakeCards::Card>(8, {140, 139}));
    Devices devices(cards);
    Index::devices() = &devices;
    FragmentIndex index;
    Param parameters = index.getParameters();
    parameters.setValue("gpu", "always");
    index.setParameters(parameters);
    size_t index_memory = 0, by_total = 0;
    const Size parts = index.databaseParts([times](const Size n) { return R::SearchSize{HLA.peptides * times / n, HLA.fragments * times / n, HLA.residues * times / n}; },
                                           memory, memory, index_memory, &by_total);
    TEST_EQUAL(by_total > 0, parts == 1)
    Index::devices() = nullptr;
    return make_pair(parts > 1, cards->needs < numeric_limits<size_t>::max());
  };
  if (!R::GPU_SHARES_MEMORY && Index::backend())
  {
    TEST_EQUAL(plan(1, gib(1500)) == make_pair(false, true), true)
    TEST_EQUAL(plan(1, R::indexMemory(HLA, true) - 1) == make_pair(true, false), true)
    TEST_EQUAL(plan(6, gib(1500)) == make_pair(true, false), true)
  }
}
END_SECTION

START_SECTION(([EXTRA] the memory that a search needs on a device))
{
  Cases cases;
  struct Open { size_t fragments, buckets, peptides, cuda, metal; }; // (tiles of 2^15 and of 2^13 peptides)
  for (const Open& o : vector<Open>{{0, 0, 0, 3221225472, 3221225472},
                                    {1, 1, 1, 3221225488, 3221225488},
                                    {8192, 2, 32768, 3221291024, 3221291036},
                                    {8193, 3, 32769, 3221291046, 3221291064},
                                    {size_t(1) << 32, (size_t(1) << 20) + 1, 150000000, 47188026314, 75988242196},
                                    {3358710386, 819998, 136874628, 36947731836, 57498521712}})
  {
    const string name = "open, " + to_string(o.fragments) + " fragments, ";
    cases.check(name + "CUDA", Internal::GPU::openSearchMemory(o.fragments, o.buckets, o.peptides, CudaPlan::TILE_BITS), o.cuda);
    cases.check(name + "Metal", Internal::GPU::openSearchMemory(o.fragments, o.buckets, o.peptides, MetalPlan::TILE_BITS), o.metal);
  }
  struct Closed { size_t peptides, residues, cuda, metal; };
  for (const Closed& c : vector<Closed>{{0, 0, 2147483648, 3221225472},
                                        {TRYPTIC.peptides, TRYPTIC.residues, 2250283648, 3324025472},
                                        {HLA.peptides, HLA.residues, 10712683648, 11786425472},
                                        {PHOSPHO.peptides, PHOSPHO.residues, 31643385376, 32717127200},
                                        {4294967294, 4294967278, 75161927630, 76235669454}}) // (the most that 32 bits number)
  {
    const string name = "closed, " + to_string(c.peptides) + " peptides, ";
    cases.check(name + "CUDA", Internal::GPU::closedSearchMemory(c.peptides, c.residues, CudaPlan::PEPTIDE_RESERVE), c.cuda);
    cases.check(name + "Metal", Internal::GPU::closedSearchMemory(c.peptides, c.residues, MetalPlan::PEPTIDE_RESERVE), c.metal);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] the lanes of a device by the memory that its index leaves))
{
  Cases cases;
  for (const auto& [free, lanes] : vector<pair<double, uint32_t>>{{0, 1}, {2.9, 1}, {3, 1}, {4, 1}, {5.9, 1}, {6, 2}, {10.5, 3}, {11.9, 3}, {12, 4}, {100, 4}})
  {
    cases.check(to_string(free) + " GiB", CudaPlan::lanes(gib(free)), lanes);
  }
  TEST_STRING_EQUAL(cases.failed, "")
  TEST_EQUAL(MetalPlan::LANES, 2)
}
END_SECTION

START_SECTION(([EXTRA] CUDA: what the shared memory of a block holds))
{
  // The bytes a block may have: Volta and Turing 64 KiB, GeForce 99 KiB, A30 and A100 163 KiB, H100 and H200 227 KiB. (969 words of bins:
  // fragments up to m/z 2000)
  struct Row { string name; size_t optin; bool open; size_t windows, candidates; };
  Cases cases;
  for (const Row& row : vector<Row>{{"none", 1024, false, 0, 16},
                                    {"64 KiB", 65536, false, 2120, 2032},
                                    {"99 KiB", 101376, true, 6600, 3152},
                                    {"163 KiB", 166912, true, 14792, 5200},
                                    {"227 KiB", 232448, true, 22984, 7248}})
  {
    cases.check(row.name + ", open search", CudaPlan::openSearch(row.optin), row.open);
    cases.check(row.name + ", windows", CudaPlan::sharedWindows(row.optin, 969), row.windows);
    cases.check(row.name + ", candidates", CudaPlan::mostSelected(row.optin), row.candidates);
    // (as the search asks: so many candidates fit, one more does not)
    cases.check(row.name + ", candidates that fit", CudaPlan::selectSharedBytes(uint32_t(row.candidates)) <= row.optin, true);
    cases.check(row.name + ", one candidate more", CudaPlan::selectSharedBytes(uint32_t(row.candidates + 1)) <= row.optin, false);
  }
  // the edges: a byte short of a window, more than 16 bits count
  cases.check("a byte short", CudaPlan::sharedWindows(48583, 969), 0);
  cases.check("one window", CudaPlan::sharedWindows(48584, 969), 1);
  cases.check("16 bits", CudaPlan::sharedWindows(size_t(1) << 20, 969), 65535);
  cases.check("the least for an open search", CudaPlan::openSearch(70660), true);
  cases.check("a byte less", CudaPlan::openSearch(70659), false);
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] CUDA: the blocks per SM by the windows of a launch))
{
  using Edges = vector<long>;
  Cases cases;
  // blocks(windows) as a device answers, and the most windows for 1 to 4 blocks
  const auto check = [&](const string& name, const function<int(long)>& blocks, const Edges& expected)
  {
    long edges[5];
    CudaPlan::occupancyEdges(blocks, 14792, edges);
    TEST_EQUAL(edges[0], -1)
    for (int b = 1; b < 5; ++b)
    {
      cases.check(name + ", " + to_string(b) + " blocks", edges[b], expected[b - 1]);
      if (edges[b] < 0) { continue; }
      cases.check(name + ", at the edge of " + to_string(b), CudaPlan::residentBlocks(edges, uint32_t(edges[b])), min(blocks(edges[b]), 4)); // (more than four count as four)
      cases.check(name + ", over the edge of " + to_string(b), CudaPlan::residentBlocks(edges, uint32_t(edges[b] + 1)), edges[b] == 14792 ? 0 : min(blocks(edges[b] + 1), 4));
    }
  };
  check("A30", [](const long w) { return w <= 782 ? 3 : w <= 4302 ? 2 : 1; }, {14792, 4302, 782, -1});
  check("four steps", [](const long w) { return w <= 100 ? 4 : w <= 101 ? 3 : w <= 5000 ? 2 : 1; }, {14792, 5000, 101, 100});
  check("eight blocks", [](const long w) { return w <= 0 ? 8 : w <= 9000 ? 5 : 1; }, {14792, 9000, 9000, 9000});
  check("one block", [](long) { return 1; }, {14792, -1, -1, -1});
  check("not one", [](long) { return 0; }, {-1, -1, -1, -1});
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] CUDA: the launches of a batch))
{
  struct Job { long windows; size_t count; };
  const long a30[5] = {-1, 14792, 4302, 782, -1}, four[5] = {-1, 6600, 2000, 800, 100};
  struct Row
  {
    string name;
    const long (&edges)[5];
    uint32_t max_windows; // of all queries, also of those without a job here
    vector<Job> jobs;
    string launches; // dense | large (up to so many windows) | the others: the windows of the jobs in the order of the launch
  };
  const vector<Row> rows{
    {"few peptides over the edge", a30, 4000, {{100, 50}, {4000, 10}, {200, 60}, {900, 5}}, "| 4000 900 (4000) | 100 200 (200)"},
    {"half of them over the edge", a30, 4000, {{100, 60}, {4000, 60}}, "| | 100 4000 (4000)"},
    {"one less than half", a30, 4000, {{100, 61}, {4000, 60}}, "| 4000 (4000) | 100 (100)"},
    {"most blocks already", four, 100, {{100, 1}, {7, 1000}}, "| | 100 7 (100)"},
    {"no class with more blocks", a30, 700, {{700, 1}, {7, 1000}}, "| | 700 7 (700)"},
    {"those over the edge have jobs of the index only", a30, 4000, {{100, 50}, {200, 60}}, "| | 100 200 (200)"},
    {"a dense query", a30, 20000, {{100, 50}, {20000, 500}, {4000, 10}, {200, 60}}, "20000 | 4000 (4000) | 100 200 (200)"},
    {"a dense query, the others in one class", a30, 20000, {{100, 50}, {20000, 500}, {200, 60}}, "20000 | | 100 200 (200)"},
    {"dense queries only", a30, 20000, {{20000, 5}, {14793, 6}}, "20000 14793 | | (0)"},
    {"at the limit", a30, 14792, {{14792, 5}, {4302, 6}}, "| 14792 (14792) | 4302 (4302)"},
    {"GeForce", four, 7000, {{6601, 1}, {6600, 1}, {2001, 1}, {2000, 9}, {5, 9}}, "6601 | 6600 2001 (6600) | 2000 5 (2000)"}};
  Cases cases;
  for (const Row& row : rows)
  {
    vector<Job> jobs = row.jobs;
    const CudaPlan::Launches l = CudaPlan::splitJobs(jobs, [](const Job& job) { return job.windows; }, row.max_windows, size_t(row.edges[1]), row.edges);
    string launches;
    const auto list = [&](const size_t first, const size_t last) { for (size_t i = first; i < last; ++i) { launches += to_string(jobs[i].windows) + " "; } };
    list(0, l.num_dense);
    launches += "| ";
    list(l.num_dense, l.num_dense + l.num_large);
    if (l.num_large > 0) { launches += "(" + to_string(l.max_windows) + ") "; }
    launches += "| ";
    list(l.num_dense + l.num_large, jobs.size());
    launches += "(" + to_string(l.num_large > 0 ? l.small_windows : l.max_windows) + ")";
    cases.check(row.name, launches, row.launches);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] CUDA: the counting kernel by the peptides that are not decoded))
{
  using Path = CudaPlan::ModPath;
  TEST_EQUAL(CudaPlan::modPath(0, 1000) == Path::DECODED_ONLY, true)
  TEST_EQUAL(CudaPlan::modPath(1, 1000) == Path::DECODED, true)
  TEST_EQUAL(CudaPlan::modPath(500, 1000) == Path::DECODED, true)
  TEST_EQUAL(CudaPlan::modPath(501, 1000) == Path::SLOTS, true)
  TEST_EQUAL(CudaPlan::modPath(1, 1) == Path::SLOTS, true)
}
END_SECTION

START_SECTION(([EXTRA] an open search takes no more devices than it has work for))
{
  struct Row { size_t batches, devices, expected; };
  Cases cases;
  for (const Row& row : vector<Row>{{0, 8, 1}, {159, 8, 1}, {160, 8, 2}, {860, 8, 4}, {2559, 8, 7}, {2560, 8, 8}, {40000, 8, 8}, {40000, 1, 1}, {40000, 0, 1}})
  {
    cases.check(to_string(row.batches) + " batches, " + to_string(row.devices) + " devices", Internal::GPU::openSearchDevices(row.batches, row.devices), row.expected);
  }
  // A slower device takes more of them for the same batches: an A30 (56 SMs at 1440 MHz), unknown speed as an H200
  TEST_EQUAL(Internal::GPU::openSearchDevices(85, 8, 56 * 1440), 2)
  TEST_EQUAL(Internal::GPU::openSearchDevices(85, 8), 1)
  TEST_EQUAL(Internal::GPU::openSearchDevices(860, 8, 0), 4)
  TEST_EQUAL(Internal::GPU::openSearchDevices(860, 8, 56 * 1440), 8)
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] the devices that an open search claims before its spectra are known))
{
  using Internal::GPU::openSearchClaim;
  // Fast ones: one more than the files are worth, up to four
  TEST_EQUAL(openSearchClaim(1, 8, gib(80)), 2)
  TEST_EQUAL(openSearchClaim(2, 8, gib(80)), 3)
  TEST_EQUAL(openSearchClaim(10, 8, gib(80)), 4)
  TEST_EQUAL(openSearchClaim(36, 8, gib(80)), 8)
  // Slower ones, or not known: four at least
  TEST_EQUAL(openSearchClaim(1, 8, gib(24)), 4)
  TEST_EQUAL(openSearchClaim(1, 8, 0), 4)
  TEST_EQUAL(openSearchClaim(36, 8, gib(24)), 8)
}
END_SECTION

START_SECTION(([EXTRA] a driver that tells the total memory before its start: the plan does not wait for that))
{
  struct CardsWithNoEarlyMemory : FakeCards
  {
    using FakeCards::FakeCards;
    size_t hideUnneeded(const Needed& needed) override { return DeviceDriver::hideUnneeded(needed); }
  };
  {
    const auto cards = make_shared<CardsWithNoEarlyMemory>(vector<FakeCards::Card>{{40, 39}, {80, 79}});
    Devices devices(cards);
    TEST_EQUAL(devices.mostMemory([](size_t) { return size_t(1); }), gib(80))
    TEST_EQUAL(devices.toldMemory(), 0)
    devices.start();
    devices.releaseAll();
    TEST_EQUAL(devices.number(), 2)
    TEST_STRING_EQUAL(cards->contexts(), "0/0 0/0")
  }

  for (const bool started_before : {false, true})
  {
    const auto cards = make_shared<FakeCards>(vector<FakeCards::Card>{{80, 79}, {80, 79}});
    cards->tells_before_start = true;
    cards->hangs_at_start = true;
    Devices devices(cards);
    const auto one = [](size_t) { return size_t(1); };
    if (started_before)
    {
      devices.start(one);
      for (int i = 0; i < 1000 && devices.toldMemory() == 0; ++i) { this_thread::sleep_for(chrono::milliseconds(10)); }
    }
    TEST_EQUAL(devices.mostMemory(one), gib(80))
    TEST_EQUAL(devices.mostMemory(), gib(80))
    TEST_EQUAL(cards->needs, 1)
    DeviceClaim claim(devices);
    claim.limit(1);
    TEST_EQUAL(claim.limit(), 1)
    auto number = async(launch::async, [&]() { return devices.number(); });
    TEST_EQUAL(number.wait_for(chrono::milliseconds(50)) == future_status::timeout, true) // (who needs the devices waits)
    cards->answer();
    TEST_EQUAL(number.get(), 2)
    TEST_STRING_EQUAL(cards->contexts(), "0/0 0/0")
  }
}
END_SECTION

START_SECTION(([EXTRA] the devices that a search takes by their free memory))
{
  TEST_EQUAL(Internal::GPU::mostFree({}, 0), -1)
  TEST_EQUAL(Internal::GPU::mostFree({5, 9, 9, 7}, 9), 1) // (the first of two)
  TEST_EQUAL(Internal::GPU::mostFree({5, 9, 9, 7}, 10), -1)
  // Without CUDA_VISIBLE_DEVICES it takes one: the log names the variable if there are others
  TEST_STRING_EQUAL(Internal::GPU::devicesNotUsed(0, -1), "")
  TEST_STRING_EQUAL(Internal::GPU::devicesNotUsed(1, 0), "")
  TEST_STRING_EQUAL(Internal::GPU::devicesNotUsed(4, 2), "The search uses GPU device 2 only, one of 4. "
                    "To use several, name them in the environment variable CUDA_VISIBLE_DEVICES (e.g. 0,1).")
  // A further device joins the search if nobody else is on it: nine tenths are free
  struct Row { string name; double free, total, required; bool idle; };
  Cases cases;
  for (const Row& row : vector<Row>{{"idle", 139, 140, 30, true},
                                    {"nine tenths", 126, 140, 30, true},
                                    {"a little less", 125.9, 140, 30, false},
                                    {"busy, with room for the search", 100, 140, 30, false},
                                    {"idle, but small", 11.5, 12, 11.6, false}})
  {
    cases.check(row.name, Internal::GPU::idle(gib(row.free), gib(row.total), gib(row.required)), row.idle);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] the devices of a search are claimed once, for all questions of its plan and all parts of the database))
{
  using Cards = vector<FakeCards::Card>;
  struct Row { string name; Cards cards; bool several; string searched, contexts; };
  const FakeCards::Card idle{140, 139}, idlest{140, 139.5}, in_use{140, 100}, full{140, 2}, small{24, 23.5};
  Cases cases;
  for (const Row& row : vector<Row>{
         {"1 card", {idle}, true, "0 | 0 | 0 ", "1/0"},
         {"2 cards", Cards(2, idle), true, "0 1 | 0 1 | 0 1 ", "1/0 1/0"},
         {"4 cards", Cards(4, idle), true, "0 1 2 3 | 0 1 2 3 | 0 1 2 3 ", "1/0 1/0 1/0 1/0"},
         {"8 cards", Cards(8, idle), true, "0 1 2 3 4 5 6 7 | 0 1 2 3 4 5 6 7 | 0 1 2 3 4 5 6 7 ", "1/0 1/0 1/0 1/0 1/0 1/0 1/0 1/0"},
         // Those in use and the full ones are asked once, and left alone
         {"4 cards, 2 of them free", {in_use, idle, full, idlest}, true, "3 1 | 3 1 | 3 1 ", "1/1 1/0 1/1 1/0"},
         {"none is idle", {full, in_use}, true, "1 | 1 | 1 ", "1/1 1/0"},
         // Without another one, a full one is asked again at each part, a small one is not
         {"none has the memory", {full, small}, true, "CPU | CPU | CPU ", "4/4 1/1"},
         {"a card that fails", {{140, 139, false, false, true}, idle}, true, "1 | 1 | 1 ", "0/0 1/0"},
         // The context of another part of the program stays
         {"other contexts", {{140, 100, true}, {140, 139, true}, idlest}, true, "2 1 | 2 1 | 2 1 ", "0/0 0/0 1/0"},
         // One card, that with the most free memory. A small one cannot be it
         {"one of 4", {idle, idle, idlest, idle}, false, "2 | 2 | 2 ", "1/1 1/1 1/0 1/1"},
         {"one of 3, two of them small", {small, idle, small}, false, "1 | 1 | 1 ", "0/0 1/0 0/0"},
         {"no card", {}, true, "CPU | CPU | CPU ", ""}})
  {
    const auto cards = make_shared<FakeCards>(row.cards);
    Devices devices(cards);
    cases.check(row.name + ": number", devices.number(), int(row.cards.size()));
    cases.check(row.name + ": total memory", devices.mostMemory(), row.cards.empty() ? 0 : gib(140));
    for (const FakeCards::Card& card : cards->cards) { cases.check(row.name + ": asked for the total memory", card.asked, 0); }
    {
      DeviceClaim claim(devices);
      cases.check(row.name + ": searched", searchParts(claim, row.several, 3), row.searched);
      cases.check(row.name + ": contexts", cards->contexts(), row.contexts);
    }
    // They outlive the search, for the next one of the process, until its end
    cases.check(row.name + ": contexts after the search", cards->contexts(), row.contexts);
    devices.releaseAll();
    int left = 0;
    for (const FakeCards::Card& card : cards->cards) { left += card.made - card.destroyed; }
    cases.check(row.name + ": contexts left at the end", left, 0);
    DeviceClaim again(devices);
    cases.check(row.name + ": searched afterwards", searchParts(again, row.several, 3), row.searched);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] a device that fails, or that another program takes, leaves the search, and one that another search uses keeps its context))
{
  const auto cards = make_shared<FakeCards>(vector<FakeCards::Card>(4, {140, 139}));
  Devices devices(cards);
  DeviceClaim claim(devices);
  TEST_STRING_EQUAL(searchParts(claim, true, 1), "0 1 2 3 ")
  // The context goes with the next part, not while somebody uses it
  shared_ptr<void> counter = claim.use(1);
  claim.lose(1);
  claim.lose(2);
  TEST_EQUAL(claim.others(0, gib(30)) == vector<int>{3}, true)
  TEST_STRING_EQUAL(cards->contexts(), "1/0 1/0 1/0 1/0")
  TEST_STRING_EQUAL(searchParts(claim, true, 2), "0 3 | 0 3 ")
  TEST_STRING_EQUAL(cards->contexts(), "1/0 1/0 1/1 1/0")
  counter.reset();
  // Another program takes the first one: the other goes on, and then nobody does. A lost one has another chance then
  cards->cards[0].free = 1;
  TEST_STRING_EQUAL(searchParts(claim, true, 2), "3 | 3 ")
  cards->cards[3].free = 1;
  TEST_STRING_EQUAL(searchParts(claim, true, 1), "1 2 ")
  TEST_STRING_EQUAL(cards->contexts(), "1/1 1/0 2/1 1/1")
  // A search that ends on the CPU gives back what no other search uses
  {
    DeviceClaim other(devices);
    TEST_STRING_EQUAL(searchParts(other, true, 1), "1 2 ")
    counter = other.use(1);
  }
  TEST_STRING_EQUAL(cards->contexts(), "2/2 1/0 2/1 2/2")
  const vector<int> given_back = claim.giveBack();
  TEST_EQUAL(given_back.size(), 1)
  TEST_EQUAL(given_back.at(0), 2)
  TEST_STRING_EQUAL(cards->contexts(), "2/2 1/0 2/2 2/2")
  // A claim of some devices: only these, also if they fail (a part of a database that keeps its own)
  const auto four = make_shared<FakeCards>(vector<FakeCards::Card>(4, {140, 139}));
  Devices devices_of_four(four);
  DeviceClaim own(devices_of_four, {1, 3});
  TEST_STRING_EQUAL(searchParts(own, true, 1), "1 3 ")
  own.lose(1);
  TEST_STRING_EQUAL(searchParts(own, true, 1), "3 ")
  own.lose(3);
  TEST_STRING_EQUAL(searchParts(own, true, 1), "1 3 ")
  TEST_STRING_EQUAL(four->contexts(), "0/0 2/1 0/0 2/1")
  // A search with one device goes on with another one that has less memory, and with the lost one again only after that
  const auto two = make_shared<FakeCards>(vector<FakeCards::Card>{{140, 139}, {140, 139.5}});
  Devices devices_of_two(two);
  DeviceClaim one(devices_of_two);
  TEST_STRING_EQUAL(searchParts(one, false, 1), "1 ")
  one.lose(1);
  TEST_STRING_EQUAL(searchParts(one, false, 2), "0 | 0 ")
  one.lose(0);
  TEST_STRING_EQUAL(searchParts(one, false, 1), "1 ")
}
END_SECTION

START_SECTION(([EXTRA] a device without the memory for one part of the database searches the next one))
{
  Cases cases;
  for (const bool several : {false, true})
  {
    const string name = several ? "several: " : "one: ";
    const auto cards = make_shared<FakeCards>(vector<FakeCards::Card>{{140, 139}});
    Devices devices(cards);
    DeviceClaim claim(devices);
    cases.check(name + "free", searchParts(claim, several, 1), "0 ");
    cards->cards[0].free = 1;
    cases.check(name + "another program has it", searchParts(claim, several, 1), "CPU ");
    cards->cards[0].free = 139;
    cases.check(name + "free again", searchParts(claim, several, 1), "0 ");
    cards->cards[0].fails = true;
    cases.check(name + "it does not tell its memory", searchParts(claim, several, 1), "CPU ");
    cards->cards[0].fails = false;
    cases.check(name + "it tells it again", searchParts(claim, several, 1), "0 ");
    cases.check(name + "contexts", cards->contexts(), "3/2");
    // The other program goes from one device to the other
    const auto two = make_shared<FakeCards>(vector<FakeCards::Card>{{140, 139}, {140, 20}});
    Devices devices_of_two(two);
    DeviceClaim claim_of_two(devices_of_two);
    cases.check(name + "the first of two", searchParts(claim_of_two, several, 1), "0 ");
    two->cards[0].free = 20;
    two->cards[1].free = 139;
    cases.check(name + "then the second", searchParts(claim_of_two, several, 1), "1 ");
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] a driver that tells the total memory of a device only with its free memory: one in use is still left alone))
{
  const auto cards = make_shared<FakeCards>(vector<FakeCards::Card>{{140, 139}, {140, 40}, {140, 138}});
  cards->tells_total = false;
  Devices devices(cards);
  TEST_EQUAL(devices.mostMemory(), 0)
  TEST_EQUAL(devices.totalMemory(0), 0)
  DeviceClaim claim(devices);
  TEST_STRING_EQUAL(searchParts(claim, true, 2), "0 2 | 0 2 ")
  TEST_EQUAL(devices.totalMemory(0), gib(140))
  TEST_STRING_EQUAL(cards->contexts(), "1/0 1/1 1/0")
}
END_SECTION

START_SECTION(([EXTRA] a driver that hangs for one device: the search goes on with the others, and nothing waits for it again before it answers))
{
  const auto cards = make_shared<FakeCards>(vector<FakeCards::Card>{{140, 139}, {140, 139.5, false, true}, {140, 139}});
  Devices devices(cards, 2);
  {
    DeviceClaim claim(devices);
    vector<size_t> free;
    auto device = async(launch::async, [&]() { return claim.choose(0, free, true); });
    {
      unique_lock<mutex> lock(cards->mutex);
      cards->changed.wait(lock, [&]() { return cards->cards[1].asked == 1; });
    }
    devices.releaseAll(); // (the end of a program does not wait for the driver)
    TEST_EQUAL(device.wait_for(chrono::seconds(0)) == future_status::timeout, true)
    TEST_EQUAL(device.get(), 0)
    TEST_STRING_EQUAL(searchParts(claim, true, 2), "0 2 | 0 2 ")
    TEST_STRING_EQUAL(cards->contexts(), "1/0 0/0 1/0")
    TEST_EQUAL(devices.allHang(), false)
    DeviceClaim next(devices);
    TEST_STRING_EQUAL(searchParts(next, true, 2), "0 2 | 0 2 ")
    TEST_EQUAL(cards->cards[1].asked, 1)
  }
  // It answers: the next search takes the device
  cards->answer();
  for (int ms = 0; ms < 60000 && cards->contexts() != "1/0 1/0 1/0"; ++ms) { this_thread::sleep_for(chrono::milliseconds(1)); }
  this_thread::sleep_for(chrono::milliseconds(200)); // (the thread of the call ends)
  DeviceClaim claim(devices);
  TEST_STRING_EQUAL(searchParts(claim, true, 1), "1 0 2 ")
  devices.releaseAll();
  TEST_STRING_EQUAL(cards->contexts(), "1/1 1/1 1/1")

  // The only device
  const auto card = make_shared<FakeCards>(vector<FakeCards::Card>{{140, 139, false, true}});
  Devices device(card, 1);
  DeviceClaim nothing(device);
  TEST_STRING_EQUAL(searchParts(nothing, false, 2), "CPU | CPU ")
  TEST_EQUAL(device.allHang(), true)
  {
    const lock_guard<mutex> lock(card->mutex); // (the thread of the call goes on)
    TEST_EQUAL(card->cards[0].asked, 1)
  }
  card->answer();

  // A driver that does not even tell its devices: waited for once, and they are there when it answers
  const auto silent = make_shared<FakeCards>(vector<FakeCards::Card>(2, {140, 139}));
  silent->hangs_at_start = true;
  Devices silent_devices(silent, 1);
  DeviceClaim silent_claim(silent_devices);
  TEST_STRING_EQUAL(searchParts(silent_claim, true, 2), "CPU | CPU ")
  TEST_EQUAL(silent_devices.allHang(), true)
  silent->answer();
  for (int ms = 0; ms < 60000 && silent_devices.allHang(); ++ms) { this_thread::sleep_for(chrono::milliseconds(1)); }
  TEST_STRING_EQUAL(searchParts(silent_claim, true, 1), "0 1 ")

  // At the end of a program, for one of two contexts: waited for once, up to the time limit
  const auto last = make_shared<FakeCards>(vector<FakeCards::Card>(2, {140, 139}));
  Devices last_devices(last, 1);
  DeviceClaim last_claim(last_devices);
  TEST_STRING_EQUAL(searchParts(last_claim, true, 1), "0 1 ")
  {
    const lock_guard<mutex> lock(last->mutex);
    last->cards[0].hangs = true;
  }
  last_devices.releaseAll();
  last_devices.releaseAll();
  TEST_STRING_EQUAL(last->contexts(), "1/0 1/1")
  last->answer();
}
END_SECTION

START_SECTION(([EXTRA] the build of the index on a device: its chunks, and when it is given up))
{
  Cases cases;
  // The peptides of a chunk: CUDA 33.5 million; Metal 16.8 million (built by the CPU), 4.2 million (by the GPU)
  const size_t cuda = size_t(CudaPlan::CHUNK_SLICES) << CudaPlan::SLICE_BITS, host = size_t(MetalPlan::CHUNK_SLICES) << MetalPlan::SLICE_BITS,
               metal = size_t(MetalPlan::BUILD_SLICES) << MetalPlan::SLICE_BITS;
  TEST_EQUAL(cuda, 33554432)
  TEST_EQUAL(host, 16777216)
  TEST_EQUAL(metal, 4194304)
  for (const size_t chunk : {cuda, host, metal})
  {
    for (const auto& [peptides, chunks] : vector<pair<size_t, size_t>>{{0, 0}, {1, 1}, {chunk - 1, 1}, {chunk, 1}, {chunk + 1, 2}, {3 * chunk, 3}})
    {
      cases.check(to_string(peptides) + " peptides in chunks of " + to_string(chunk), Internal::GPU::chunksOf(peptides, chunk), chunks);
    }
  }
  // The entries (4 bytes) of a third of the peptides stand for the rest
  TEST_REAL_SIMILAR(Internal::GPU::projectedBytes(1000, 100, 300), 12000.0)
  // CUDA, bytes: a chunk of 100 entries beside 1,000 bytes kept free, then the rest as projected
  cases.check("chunk and rest fit", CudaPlan::chunkFits(3400, 100, 1000, 2000.0), true);
  cases.check("the rest is a byte short", CudaPlan::chunkFits(3399, 100, 1000, 2000.0), false);
  cases.check("the last chunk fits", CudaPlan::chunkFits(1400, 100, 1000, 0.0), true);
  cases.check("the last chunk does not", CudaPlan::chunkFits(1399, 100, 1000, 0.0), false);
  // The records of the peptides stay where the build puts them if the most entries fit beside them
  cases.check("records in place", CudaPlan::recordsInPlace(10000, 1000, 4000, 1000, 999), true);
  cases.check("one entry too many", CudaPlan::recordsInPlace(10000, 1000, 4000, 1000, 1000), false);
  cases.check("no room beside the records", CudaPlan::recordsInPlace(6000, 1000, 4000, 1000, 0), false);
  // Metal, built by the CPU: beside 4 bytes per peptide
  cases.check("entries fit", MetalPlan::entriesFit(5400, 4000.0, 100, 1000), true);
  cases.check("entries a byte short", MetalPlan::entriesFit(5399, 4000.0, 100, 1000), false);
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] Metal: who builds the index, by the memory of the machine))
{
  // up to 16 performance cores the GPU
  TEST_EQUAL(R::indexOnGPU(4), true)
  TEST_EQUAL(R::indexOnGPU(16), true)
  TEST_EQUAL(R::indexOnGPU(17), false)
  // GiB: the free working set of the GPU, the memory of the machine, what the process holds; what the index may take
  struct Row { string name; double free, physical, footprint, starts; size_t peptides; IndexRequest::Build asked; double memory; IndexRequest::Build builds; };
  const auto NONE = IndexRequest::NONE, DEVICE = IndexRequest::DEVICE, HOST = IndexRequest::HOST;
  Cases cases;
  for (const Row& row : vector<Row>{{"Studio", 222, 256, 40, 1, 300000000, DEVICE, 200, DEVICE},
                                    {"Studio, the CPU asked to", 222, 256, 40, 1, 300000000, HOST, 200, HOST},
                                    {"an index of 32 GiB while it is built", 222, 256, 40, 1, 343597383, DEVICE, 200, DEVICE},
                                    {"a peptide more", 222, 256, 40, 1, 343597384, DEVICE, 200, HOST},
                                    {"the working set is less than the memory", 27, 128, 10, 1, 1000, DEVICE, 27, DEVICE},
                                    {"the starts beside 8 GiB just fit", 27, 36, 24.75, 1, 1000, DEVICE, 9, DEVICE},
                                    {"no room for the starts", 27, 36, 25, 1, 1000, DEVICE, 8.75, NONE},
                                    {"the process holds all", 27, 36, 40, 0, 1000, DEVICE, 0, NONE},
                                    {"none asked for", 222, 256, 40, 0, 1000, NONE, 200, NONE}})
  {
    const size_t memory = MetalPlan::indexMemory(gib(row.free), gib(row.physical), gib(row.footprint));
    cases.check(row.name + ", memory", memory, gib(row.memory));
    cases.check(row.name + ", builder", int(MetalPlan::builder(row.asked, row.peptides, gib(row.starts), R::ON_MAC.gpu_index_keep_free, memory)), int(row.builds));
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] the end of a batch, and the spectra that are left to the CPU))
{
  // the spectra of each batch, of spectra with these numbers of queries
  const auto batches = [](const vector<size_t>& queries)
  {
    string sizes;
    size_t spectra = 0, sum = 0;
    for (const size_t more : queries)
    {
      if (Internal::GPU::batchEnds(spectra, sum, more))
      {
        sizes += to_string(spectra) + " ";
        spectra = sum = 0;
      }
      ++spectra;
      sum += more;
    }
    return sizes + to_string(spectra);
  };
  TEST_STRING_EQUAL(batches(vector<size_t>(2048, 32)), "2048") // (65,536 queries)
  TEST_STRING_EQUAL(batches(vector<size_t>(2048, 40)), "1638 410")
  vector<size_t> mixed(2048);
  for (size_t i = 0; i < mixed.size(); ++i) { mixed[i] = 1 + i % 40; }
  TEST_STRING_EQUAL(batches(mixed), "2048")
  mixed.push_back(65536 - accumulate(mixed.begin(), mixed.end(), size_t(0)));
  TEST_STRING_EQUAL(batches(mixed), "2049")
  mixed.push_back(1);
  TEST_STRING_EQUAL(batches(mixed), "2049 1")
  TEST_STRING_EQUAL(batches({1, 70000, 1}), "1 1 1") // (one spectrum alone in any case)
  // The key budget counts every precursor query and accounts for the complete retry of a batch.
  constexpr size_t slice = size_t(1) << CudaPlan::SLICE_BITS;
  CudaPlan::OpenSearchKeys normal, dense, batch;
  normal.addQuery(0, slice, 50);
  normal.addQuery(slice - 50, slice + 80, 50);
  normal.addQuery(18, 18, 50);
  TEST_EQUAL(normal.normal, 230)
  TEST_EQUAL(normal.all, slice + 130)
  TEST_EQUAL(batch.addSpectrum(normal, 460), true)
  TEST_EQUAL(batch.addSpectrum(normal, 460), true)
  TEST_EQUAL(batch.addSpectrum(normal, 460), false)
  dense.addQuery(0, 400, 50);
  TEST_EQUAL(batch.addSpectrum(dense, 2048), true) // the normal limit does not reserve a retry speculatively
  TEST_EQUAL(batch.normal, 560)
  TEST_EQUAL(batch.all, 2 * (slice + 130) + 400)
  // Rechecking a staged batch under a smaller limit must reject before subtracting used keys.
  const CudaPlan::OpenSearchKeys empty;
  TEST_FALSE(batch.addSpectrum(empty, 559))
  TEST_EQUAL(batch.normal, 560)
  TEST_EQUAL(batch.all, 2 * (slice + 130) + 400)
  batch = {};
  TEST_EQUAL(batch.addSpectrum(dense, 399, true), false)
  TEST_EQUAL(batch.addSpectrum(dense, 400, true), true)
  TEST_EQUAL(batch.addSpectrum(normal, 1024, true), false)
  TEST_FALSE(batch.addSpectrum(empty, 399, true))
  TEST_EQUAL(batch.normal, 100)
  TEST_EQUAL(batch.all, 400)
  TEST_EQUAL(Internal::GPU::preferOpenSlot(0.5, 0.0, 1, 99), false)
  TEST_EQUAL(Internal::GPU::preferOpenSlot(0.0, 0.5, 99, 1), true)
  TEST_EQUAL(Internal::GPU::preferOpenSlot(0.5, 0.5, 1, 99), true)
  TEST_EQUAL(Internal::GPU::preferOpenSlot(0.5, 0.5, 99, 1), false)
  TEST_EQUAL(Internal::GPU::preferOpenSlot(1.0, 1.0, 1, 99), false)
  // Counts of 16 bits: windows over one m/z times fragments of a peptide; and the windows the device takes
  struct Row { size_t overlap, fragments, windows, most; bool counts; };
  Cases cases;
  for (const Row& row : vector<Row>{{65535, 1, 10, 65535, true}, {1, 65535, 10, 65535, true}, {1, 65536, 10, 65535, false}, {257, 255, 10, 65535, true}, {256, 256, 10, 65535, false},
                                    {0, 98, 65535, 65535, true}, {0, 98, 65536, 65535, false}, {2, 98, 22985, 22984, false}})
  {
    cases.check(to_string(row.overlap) + " x " + to_string(row.fragments) + ", " + to_string(row.windows) + " windows",
                Internal::GPU::deviceCounts(row.overlap, row.fragments, row.windows, row.most), row.counts);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] the bounds of the spectra of a Bruker .d folder come from its peaks, not from its other files))
{
  string folder, mzml;
  NEW_TMP_FILE_EXT(folder, ".d")
  NEW_TMP_FILE_EXT(mzml, ".mzML")
  filesystem::create_directories(folder);
  ofstream(filesystem::path(folder) / "analysis.tdf_bin") << string(1000, ' ');
  ofstream(filesystem::path(folder) / "analysis.tdf") << string(5000, ' ');
  ofstream(mzml) << string(700, ' ');
  TEST_EQUAL(R::spectraBound({folder}, 1), 4000)
  TEST_EQUAL(R::spectraBound({mzml, folder}, 1), 4000)
  TEST_EQUAL(R::spectraBound({mzml, folder}, 2), 6800)
  filesystem::remove(filesystem::path(folder) / "analysis.tdf_bin");
  TEST_EQUAL(R::spectraBound({folder}, 1), 0) // (unknown)
  filesystem::remove_all(folder);
}
END_SECTION

END_TEST
