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
#include <OpenMS/ANALYSIS/ID/VERSE/VerSEResources.h>
#include "../../../../openms/source/ANALYSIS/ID/GPU/DevicePlan.h"
///////////////////////////

#include <OpenMS/VerSETestHelpers.h>

#include <filesystem>
#include <fstream>
#include <numeric>

using namespace OpenMS;
using namespace std;

// The plans of a search for machines and devices that are not there: tables of numbers, the same on every machine. (The tables that the
// measurements of the first platforms gave are in VerSEAlgorithm_test, those of a device that is there in FragmentIndex_gpu_test.)

using R = VerSEResources;
using VerSETest::Cases;
using Internal::GPU::CudaPlan;
using Internal::GPU::IndexRequest;
using Internal::GPU::MetalPlan;
using Internal::GPU::PeptideCounter;

static size_t gib(const double n) { return size_t(n * double(size_t(1) << 30)); }

// Three searches: tryptic; HLA class II, unspecific; semi-tryptic with phosphorylation (human proteins)
static const R::SearchSize TRYPTIC{5000000, 150000000, 22800000}, HLA{533900000, 13130000000, 22800000}, PHOSPHO{1842068858, 52431258916, 22800000};

/// The parts of a closed search, all alike, with @p memory of the host and @p free of a device of @p platform (0: none)
static Size partsOn(const R::Platform& platform, const R::SearchSize& size, const size_t memory, const size_t free, const bool always)
{
  const bool mac = platform.gpu_shares_memory;
  const auto holds = [=](const R::SearchSize& s)
  {
    return Internal::GPU::closedSearchMemory(s.peptides, s.residues, mac ? MetalPlan::PEPTIDE_RESERVE : CudaPlan::PEPTIDE_RESERVE) <= free;
  };
  const auto holds_index = [=](const R::SearchSize& s)
  {
    return mac ? MetalPlan::gpuBuilds(s.peptides) : R::deviceIndexMemory(s) + platform.gpu_index_keep_free <= free;
  };
  return R::databaseParts([&](const Size n) { return R::SearchSize{size.peptides / n, size.fragments / n, size.residues / n}; }, memory, memory, true,
                          holds, always, mac, 0, holds_index, platform);
}

START_TEST(VerSEResources, "$Id$")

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
    // (the estimate of a part is taken with a tenth more, of more than 10 parts with 1 % per part up to a half, of the most with a tenth)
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

START_SECTION(([EXTRA] the devices that a search takes by their free memory))
{
  TEST_EQUAL(Internal::GPU::mostFree({}, 0), -1)
  TEST_EQUAL(Internal::GPU::mostFree({5, 9, 9, 7}, 9), 1) // (the first of two)
  TEST_EQUAL(Internal::GPU::mostFree({5, 9, 9, 7}, 10), -1)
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
