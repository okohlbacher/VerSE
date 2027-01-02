// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer: Oliver Kohlbacher $
// $Authors: Oliver Kohlbacher $
// --------------------------------------------------------------------------

#include <OpenMS/CONCEPT/ClassTest.h>
#include <OpenMS/test_config.h>
#include <OpenMS/DeviceSources.h> // (generated: device_sources.cmake)
#include <OpenMS/VerSESearchCases.h>

///////////////////////////////
#include <OpenMS/ANALYSIS/ID/VERSE/VerSEResources.h>
#include "../../../../openms/source/ANALYSIS/ID/GPU/DeviceLayouts.h"
#include "../../../../openms/source/ANALYSIS/ID/GPU/DevicePlan.h"
#include "../../../../openms/source/ANALYSIS/ID/GPU/FragmentWindows.h"
///////////////////////////////

#include <cfloat>
#include <climits>

using namespace OpenMS;
using namespace OpenMS::VerSETest;
using namespace std;

// What the search on a device shares with the CPU - keys, windows, layouts, constants, its arithmetic - and the limits of the numbers in
// both, on any machine.

namespace GPU = OpenMS::Internal::GPU;

static string text(const vector<float>& values)
{
  ostringstream s;
  s << setprecision(9);
  for (const float value : values) { s << value << ' '; }
  return s.str();
}

START_TEST(FragmentIndexLimits, "$Id$")

START_SECTION((the constants that the sources of the devices repeat))
{
  Cases cases;
  // (the kernels of CUDA take the others from the headers)
  cases.check("BINS", Shader::BINS, GPU::BINS);
  cases.check("WARP, shader", Shader::WARP, GPU::CudaPlan::WARP);
  cases.check("WARP, host of Metal", MetalHost::WARP, GPU::CudaPlan::WARP);
  cases.check("MZ_SHIFT", Shader::MZ_SHIFT, GPU::MZ_SHIFT);
  cases.check("GROUP_BITS", Shader::GROUP_BITS, GPU::GROUP_BITS);
  cases.check("SLOT_PATH, shader", Shader::SLOT_PATH, Cuda::SLOT_PATH);
  cases.check("SLOT_PATH, host of Metal", MetalHost::SLOT_PATH, Cuda::SLOT_PATH);
  cases.check("MAX_DECODED_LENGTH, shader", Shader::MAX_DECODED_LENGTH, Cuda::MAX_DECODED_LENGTH);
  cases.check("MAX_DECODED_LENGTH, host of Metal", MetalHost::MAX_DECODED_LENGTH, Cuda::MAX_DECODED_LENGTH);
  cases.check("SITE_ANYWHERE", Shader::SITE_ANYWHERE, GPU::PeptideModel::ANYWHERE);
  cases.check("SITE_N_TERM", Shader::SITE_N_TERM, GPU::PeptideModel::N_TERM);
  cases.check("SITE_PROTEIN_N_TERM", Shader::SITE_PROTEIN_N_TERM, GPU::PeptideModel::PROTEIN_N_TERM);
  cases.check("SITE_C_TERM", Shader::SITE_C_TERM, GPU::PeptideModel::C_TERM);
  cases.check("BIN_OVERFLOW, shader", Shader::BUILD_BIN_OVERFLOW, MetalHost::BIN_OVERFLOW);
  cases.check("GROUP_OVERFLOW, shader", Shader::BUILD_GROUP_OVERFLOW, MetalHost::GROUP_OVERFLOW);
  cases.check("WIDE_WINDOW, shader", Shader::WIDE_WINDOW, MetalHost::WIDE_WINDOW);
  cases.check("OUTSIDE_INDEX, shader", Shader::OUTSIDE_INDEX, MetalHost::OUTSIDE_INDEX);
  cases.check("BUILD_MISMATCH", Shader::BUILD_MISMATCH, MetalHost::BUILD_MISMATCH);
  cases.check("BIN_OVERFLOW", int(MetalHost::BIN_OVERFLOW), int(Cuda::BIN_OVERFLOW));
  cases.check("GROUP_OVERFLOW", int(MetalHost::GROUP_OVERFLOW), int(Cuda::GROUP_OVERFLOW));
  cases.check("WIDE_WINDOW", int(MetalHost::WIDE_WINDOW), int(Cuda::WIDE_WINDOW));
  cases.check("OUTSIDE_INDEX", int(MetalHost::OUTSIDE_INDEX), int(Cuda::OUTSIDE_INDEX));
  cases.check("ModPath::SLOTS", int(MetalHost::SLOTS), int(GPU::CudaPlan::ModPath::SLOTS));
  cases.check("ModPath::DECODED", int(MetalHost::DECODED), int(GPU::CudaPlan::ModPath::DECODED));
  cases.check("ModPath::DECODED_ONLY", int(MetalHost::DECODED_ONLY), int(GPU::CudaPlan::ModPath::DECODED_ONLY));
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((the structs of the Metal shader lie in memory as those of the host))
{
  Cases cases;
#define SIZE(shader, host) cases.check(#host, sizeof(shader), sizeof(host))
#define FIELD(shader, host, field) cases.check(#host "::" #field, offsetof(shader, field), offsetof(host, field))
  SIZE(Shader::Fragment, GPU::Fragment); FIELD(Shader::Fragment, GPU::Fragment, mz);
  SIZE(Shader::MzWindow, GPU::MzWindow); FIELD(Shader::MzWindow, GPU::MzWindow, hi);
  SIZE(Shader::Query, GPU::Query); FIELD(Shader::Query, GPU::Query, first); FIELD(Shader::Query, GPU::Query, last);
  FIELD(Shader::Query, GPU::Query, window_begin); FIELD(Shader::Query, GPU::Query, window_end);
  SIZE(Shader::WindowTolerance, GPU::WindowTolerance); FIELD(Shader::WindowTolerance, GPU::WindowTolerance, absolute);
  SIZE(Shader::WindowList, GPU::WindowList); FIELD(Shader::WindowList, GPU::WindowList, begin); FIELD(Shader::WindowList, GPU::WindowList, count);
  FIELD(Shader::WindowList, GPU::WindowList, series); FIELD(Shader::WindowList, GPU::WindowList, sorted);
  SIZE(Shader::Peptide, GPU::Peptide); FIELD(Shader::Peptide, GPU::Peptide, protein); FIELD(Shader::Peptide, GPU::Peptide, mod_bits);
  FIELD(Shader::Peptide, GPU::Peptide, start); FIELD(Shader::Peptide, GPU::Peptide, length); FIELD(Shader::Peptide, GPU::Peptide, mods);
  SIZE(Shader::Modification, GPU::PeptideModel::Modification); FIELD(Shader::Modification, GPU::PeptideModel::Modification, site);
  SIZE(Shader::PeptideModel, GPU::PeptideModel);
#define MODEL(field) FIELD(Shader::PeptideModel, GPU::PeptideModel, field)
  MODEL(residue_mass); MODEL(fixed_delta); MODEL(fixed_nterm); MODEL(fixed_cterm); MODEL(proton); MODEL(prefix_offsets); MODEL(suffix_offsets);
  MODEL(num_prefix); MODEL(num_prefix_electron); MODEL(num_suffix); MODEL(num_suffix_electron); MODEL(min_ion_index); MODEL(min_mz); MODEL(max_mz);
  MODEL(clip_nterm_methionine); MODEL(residue_mods); MODEL(nterm_mods); MODEL(cterm_mods); MODEL(end_mods); MODEL(modifications);
  SIZE(Shader::ElectronQuery, GPU::PeptideCounter::ElectronQuery);
  {
    // (a derived struct: no offsetof)
    const Shader::ElectronQuery shader{1, 2, 3, 4, 5, 6, 7};
    GPU::PeptideCounter::ElectronQuery host;
    memcpy(static_cast<void*>(&host), &shader, sizeof(shader));
    cases.check("ElectronQuery::first", host.first, 1); cases.check("ElectronQuery::last", host.last, 2);
    cases.check("ElectronQuery::window_begin", host.window_begin, 3); cases.check("ElectronQuery::window_end", host.window_end, 4);
    cases.check("ElectronQuery::electron", host.electron, 5); cases.check("ElectronQuery::series", host.series, 6); cases.check("ElectronQuery::sorted", host.sorted, 7);
  }
#define METAL(name, field) FIELD(Shader::name, MetalHost::name, field)
  SIZE(Shader::Visit, MetalHost::Visit); METAL(Visit, bucket); METAL(Visit, lo); METAL(Visit, hi);
  SIZE(Shader::Job, MetalHost::Job); METAL(Job, query); METAL(Job, tile);
  SIZE(Shader::IndexParams, MetalHost::IndexParams); METAL(IndexParams, num_fragments); METAL(IndexParams, num_buckets); METAL(IndexParams, bucket_size);
  METAL(IndexParams, num_tiles); METAL(IndexParams, count);
  SIZE(Shader::CountParams, MetalHost::CountParams); METAL(CountParams, top_n); METAL(CountParams, min_count); METAL(CountParams, capacity); METAL(CountParams, job_offset);
  SIZE(Shader::IndexJob, MetalHost::IndexJob); METAL(IndexJob, query); METAL(IndexJob, slice); METAL(IndexJob, range);
  SIZE(Shader::PeptideJob, MetalHost::PeptideJob); METAL(PeptideJob, query); METAL(PeptideJob, first); METAL(PeptideJob, count);
  SIZE(Shader::PeptideView, MetalHost::PeptideView); METAL(PeptideView, first_bin); METAL(PeptideView, last_bin); METAL(PeptideView, tg_windows);
  SIZE(Shader::BuildView, MetalHost::BuildView); METAL(BuildView, first); METAL(BuildView, bin0); METAL(BuildView, num_bins); METAL(BuildView, bin_row);
  METAL(BuildView, num_groups); METAL(BuildView, min_mz); METAL(BuildView, max_mz); METAL(BuildView, num_peptides); METAL(BuildView, entry_base);
  SIZE(Shader::IndexView, MetalHost::IndexViewParams);
#define VIEW(field) FIELD(Shader::IndexView, MetalHost::IndexViewParams, field)
  VIEW(first_slice); VIEW(last_slice); VIEW(bin0); VIEW(num_bins); VIEW(bin_row); VIEW(num_groups); VIEW(min_mz); VIEW(max_mz);
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((an entry of the index is read as a peptide of the device))
{
  const FragmentIndex::Peptide entry(0x01020304, 0x05060708, {uint16_t(0x090A), uint16_t(0x0B0C)}, 1234.5f);
  GPU::Peptide peptide;
  memcpy(&peptide, &entry, sizeof(peptide));
  TEST_EQUAL(peptide.protein, 0x01020304)
  TEST_EQUAL(peptide.mod_bits, 0x05060708)
  TEST_EQUAL(peptide.start, 0x090A)
  TEST_EQUAL(peptide.length, 0x0B0C)
  TEST_EQUAL(bit_cast<float>(peptide.mods), 1234.5f)
}
END_SECTION

START_SECTION((the keys of the candidates hold their fields and sort as the hits do))
{
  using Fields = tuple<uint32_t, uint32_t, uint32_t>; // query, matches, peptide
  vector<Fields> fields;
  for (const uint32_t query : {0u, 1u, 255u, uint32_t(GPU::PeptideCounter::MAX_QUERIES - 1)})
  {
    for (const uint32_t matches : {GPU::PeptideCounter::MAX_COUNT, 256u, 255u, 254u, 1u, 0u})
    {
      for (const uint32_t peptide : {0u, 1u, 0x7FFFFFFFu, 0x80000000u, 0xFFFFFFFFu}) { fields.emplace_back(query, matches, peptide); }
    }
  }
  Cases cases;
  uint64_t last = 0;
  for (size_t i = 0; i < fields.size(); ++i)
  {
    const auto& [query, matches, peptide] = fields[i];
    const string name = to_string(query) + ", " + to_string(matches) + ", " + to_string(peptide);
    const uint64_t key = GPU::makeKey(query, matches, peptide);
    cases.check(name + ": query", GPU::keyQuery(key), query);
    cases.check(name + ": matches", GPU::keyCount(key), matches);
    cases.check(name + ": peptide", uint32_t(key), peptide);
    cases.check(name + ": key of the shader", Shader::makeKey(query, matches, peptide), key);
    cases.check(name + ": after the one before", i == 0 || key > last, true); // (they are listed in the order wanted)
    last = key;
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((the rank of a query orders hits of equal matches as the CPU does, in 16 bits))
{
  SearchIndex::Hits hits;
  for (const int charge : {255, 1, 2, 254})
  {
    for (const int isotope : {-127, -2, -1, 0, 1, 2, 127})
    {
      for (const size_t peptide : {7, 3}) { hits.emplace_back(peptide, 5, isotope, charge); }
    }
  }
  const auto rank = [](const auto& hit) { return pair(GPU::queryRank(get<2>(hit), get<3>(hit)), get<0>(hit)); };
  SearchIndex::Hits by_rank = hits;
  sort(by_rank.begin(), by_rank.end(), [&](const auto& a, const auto& b) { return rank(a) < rank(b); });
  sort(hits.begin(), hits.end(), SearchIndex::before);
  TEST_TRUE(by_rank == hits)
  TEST_EQUAL(GPU::queryRank(127, 255), 0xFFFF) // (the highest)

  // the limits of the device, and one beyond each
  struct Row { int isotope, charge; size_t queries; bool ranked; };
  Cases cases;
  for (const Row& row : vector<Row>{{0, 1, 1, true}, {127, 255, 128, true}, {-127, 255, 128, true}, {128, 2, 1, false}, {-128, 2, 1, false}, {0, 256, 1, false}, {0, 2, 129, false}})
  {
    cases.check("isotope error " + to_string(row.isotope) + ", charge " + to_string(row.charge) + ", " + to_string(row.queries) + " queries",
                GPU::deviceRanks(row.isotope, row.charge, row.queries), row.ranked);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((the width of a window in bins: the index takes 56, and no such window reaches over a group))
{
  struct Row { string name; float tolerance; bool ppm; float min_mz; bool taken; };
  Cases cases;
  for (const Row& row : vector<Row>{{"0 ppm", 0.0f, true, 150.0f, true},
                                    {"a float below 854.49 ppm", stepsFrom(854.4921875f, -1), true, 150.0f, true},
                                    {"a float above 854.49 ppm", stepsFrom(854.4921875f, 1), true, 150.0f, false},
                                    {"0.21875 Da", 0.21875f, false, 150.0f, true},
                                    {"a float above 0.21875 Da", stepsFrom(0.21875f, 1), false, 150.0f, false},
                                    {"0.21875 Da from 128", 0.21875f, false, 128.0f, true},
                                    {"0.21875 Da from below 128", 0.21875f, false, stepsFrom(128.0f, -1), false},
                                    {"0.4375 Da from 300", 0.4375f, false, 300.0f, true}})
  {
    cases.check(row.name + " is taken", GPU::indexTakesWindows(row.tolerance, row.ppm, row.min_mz), row.taken);
    const GPU::WindowTolerance tolerance = GPU::windowTolerance(row.tolerance, row.ppm);
    // The bins that the windows from min_mz on cover: the middles over an octave, near its ends every float
    uint32_t most = 0;
    size_t other = 0;
    const uint32_t from = bit_cast<uint32_t>(row.min_mz), octave = 1u << 23;
    for (uint32_t i = 0; i < octave; i += (i < 2000 || i > octave - 2000) ? 1 : 97)
    {
      const float middle = bit_cast<float>(from + i), half = tolerance.relative * middle + tolerance.absolute;
      other += half != (row.ppm ? Math::ppmToMass(row.tolerance, middle) : row.tolerance); // (as on the CPU)
      if (middle - half < row.min_mz) { continue; }
      most = max(most, (bit_cast<uint32_t>(middle + half) >> GPU::MZ_SHIFT) - (bit_cast<uint32_t>(middle - half) >> GPU::MZ_SHIFT));
    }
    cases.check(row.name + ": half widths unlike those of the CPU", other, 0);
    const double bins = GPU::windowBins(row.tolerance, row.ppm, row.min_mz);
    cases.check(row.name + ": at most the bins told and one", most <= bins + 1.0, true);
    if (row.ppm) { cases.check(row.name + ": no more bins told than there are", most >= bins - 1.0, true); }
    if (row.taken) { cases.check(row.name + ": within a group", most < GPU::GROUP - 1, true); }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((queries with the same peaks and charges share a list of windows, and only those of the jobs are looked at))
{
  struct Job { uint32_t query; };
  const auto lists = [](const vector<Job>& jobs, vector<GPU::PeptideCounter::ElectronQuery>& queries)
  {
    vector<GPU::WindowList> found;
    const size_t total = GPU::listWindows(queries.data(), jobs, found);
    ostringstream s;
    for (const GPU::WindowList& list : found) { s << list.begin << '+' << list.count << '/' << list.series << '@' << list.sorted << ' '; }
    s << total << ':';
    for (size_t i = 0; i < 8; ++i) { s << ' ' << queries[i].sorted; }
    return s.str();
  };
  const auto query = [](const uint32_t begin, const uint32_t count, const uint32_t series)
  {
    GPU::PeptideCounter::ElectronQuery q{};
    q.window_begin = begin; q.window_end = begin + count; q.series = series; q.sorted = 77;
    return q;
  };
  // three isotope errors at a charge, two at the next with an additional series, another spectrum, one without peaks, a last one
  vector<GPU::PeptideCounter::ElectronQuery> queries{query(0, 10, 1), query(0, 10, 1), query(0, 10, 1), query(0, 20, 2), query(0, 20, 2), query(20, 10, 1), query(30, 0, 1), query(30, 5, 1)};
  auto some = queries;
  TEST_STRING_EQUAL(lists({{0}, {0}, {1}, {2}, {3}, {4}, {5}, {6}, {7}}, queries), "0+10/1@0 0+20/2@10 20+10/1@30 30+0/1@40 30+5/1@40 45: 0 0 0 10 10 30 40 40")
  TEST_STRING_EQUAL(lists({{4}, {4}}, some), "0+20/2@0 20: 77 77 77 77 0 77 77 77")
  some[3] = query(0, 20, 3);
  TEST_STRING_EQUAL(lists({{3}, {4}}, some), "0+20/3@0 0+20/2@20 40: 77 77 77 0 20 77 77 77")
  // Of 10,000 queries only those named by the sparse jobs are read.
  static size_t reads = 0;
  struct Counted
  {
    uint32_t value;
    operator uint32_t() const { ++reads; return value; }
  };
  struct CountedQuery { Counted window_begin, window_end, series; uint32_t sorted; };
  vector<CountedQuery> many(10000, {{50}, {56}, {2}, 77});
  vector<GPU::WindowList> found;
  many[5100] = {{60}, {65}, {2}, 77};
  many[5200] = {{60}, {64}, {2}, 77};
  many[5300] = {{60}, {64}, {1}, 77};
  many[5400] = many[5300];
  const vector<Job> sparse{{5000}, {5100}, {5200}, {5300}, {5400}};
  TEST_EQUAL(GPU::listWindows(many.data(), sparse, found), 19)
  TEST_EQUAL(found.size(), 4)
  TEST_EQUAL(many[5000].sorted, 0)
  TEST_EQUAL(many[5100].sorted, 6)
  TEST_EQUAL(many[5200].sorted, 11)
  TEST_EQUAL(many[5300].sorted, 15)
  TEST_EQUAL(many[5400].sorted, 15)
  TEST_EQUAL(many[5399].sorted, 77)
  TEST_TRUE(reads <= 7 * sparse.size())
  TEST_REAL_SIMILAR(GPU::gib(size_t(3) << 29), 1.5)
}
END_SECTION

START_SECTION((the windows of a spectrum as the device takes them))
{
  const float inf = numeric_limits<float>::infinity(), nan = numeric_limits<float>::quiet_NaN();
  // the ends of the series (the last one first), their middles, the most windows over one m/z: by comparing all with all
  const auto expected = [](const MSSpectrum& spectrum, const int charges, const float tolerance, const bool ppm, const float min_mz, const float max_mz, size_t& overlap)
  {
    vector<float> all;
    vector<uint32_t> ends;
    overlap = 0;
    for (int z = 1; z <= charges; ++z)
    {
      struct Window { float middle, from, to; };
      vector<Window> windows;
      for (const Peak1D& peak : spectrum)
      {
        const float middle = float(peak.getMZ() * z - (z - 1) * Constants::PROTON_MASS_U), half = ppm ? tolerance / 1e6f * middle : tolerance;
        if (isfinite(middle) && tolerance >= 0 && middle + half >= min_mz && middle - half <= max_mz) { windows.push_back({middle, middle - half, middle + half}); }
      }
      sort(windows.begin(), windows.end(), [](const Window& a, const Window& b) { return a.middle < b.middle; });
      size_t most = 0;
      for (const Window& at : windows) { most = max<size_t>(most, count_if(windows.begin(), windows.end(), [&](const Window& w) { return w.from <= at.from && at.from <= w.to; })); }
      overlap += most;
      for (const Window& w : windows) { all.push_back(w.middle); }
      ends.push_back(uint32_t(all.size()));
    }
    vector<float> result;
    for (size_t z = ends.size(); z > 0; --z) { result.push_back(bit_cast<float>(ends[z - 1])); }
    result.insert(result.end(), all.begin(), all.end());
    return result;
  };
  Random random(3);
  const auto peaks = [&](const size_t n, const double from, const double to, const bool sorted)
  {
    vector<double> mz;
    for (size_t i = 0; i < n; ++i) { mz.push_back(from + (to - from) * double(random.below(1000000)) / 1e6); }
    if (sorted) { sort(mz.begin(), mz.end()); }
    return mz;
  };
  struct Row { string name; vector<double> mz; float tolerance; bool ppm; float min_mz = 150.0f, max_mz = 2000.0f; };
  Cases cases;
  for (const Row& row : vector<Row>{{"no peaks", {}, 20.0f, true},
                                    {"one peak", {500.0}, 20.0f, true},
                                    {"one peak, not a number", {nan}, 20.0f, true},
                                    {"nothing that is a number", {nan, inf, -inf}, 20.0f, true},
                                    {"sorted", peaks(200, 100.0, 2100.0, true), 20.0f, true},
                                    {"not sorted", peaks(200, 100.0, 2100.0, false), 20.0f, true},
                                    {"not sorted, Da", peaks(200, 100.0, 2100.0, false), 0.5f, false},
                                    {"NaN and infinite peaks between", {300.0, nan, 200.0, inf, 1000.0, -inf, 400.0}, 0.02f, false},
                                    {"an infinite peak at the end", {200.0, 300.0, inf}, 20.0f, true},
                                    {"a peak below 0", {-5.0, 0.0, 200.0, 300.0}, 0.02f, false},
                                    {"the borders of the range, Da", {149.0, 149.5, 150.0, 2000.0, 2000.5, 2001.0}, 0.5f, false},
                                    {"beside the borders, Da", {stepsFrom(149.5f, -1), stepsFrom(149.5f, 1), stepsFrom(2000.5f, -1), stepsFrom(2000.5f, 1)}, 0.5f, false},
                                    {"all below the range", {10.0, 20.0, 30.0}, 20.0f, true},
                                    {"all above the range", {2500.0, 2600.0, 9000.0}, 20.0f, true},
                                    {"no tolerance", {150.0, 200.0, 200.0, 300.0}, 0.0f, true},
                                    {"a tolerance below 0", {150.0, 200.0, 300.0}, -1.0f, false},
                                    {"a tolerance that is not a number", {150.0, 200.0, 300.0}, nan, false},
                                    {"windows from below 0", {100.0, 500.0, 900.0, 5000.0}, 1.5e6f, true},
                                    {"a range from 0", {0.0, 0.5, 150.0, 60000.0}, 20.0f, true, 0.0f, 50000.0f},
                                    {"many over one m/z", peaks(3000, 400.0, 500.0, true), 1.0f, false},
                                    {"many over one m/z, ppm", peaks(3000, 400.0, 500.0, false), 3000.0f, true},
                                    {"all at one m/z", vector<double>(100, 700.0), 20.0f, true}})
  {
    const MSSpectrum spectrum = peaksOf(row.mz, 1500.0f);
    for (const int charges : {1, 2, 4})
    {
      const string name = row.name + ", " + to_string(charges) + " charges";
      size_t overlap = 0;
      vector<float> want = expected(spectrum, charges, row.tolerance, row.ppm, row.min_mz, row.max_mz, overlap);
      want.insert(want.begin(), {1.0f, 2.0f});
      for (const bool few : {false, true})
      {
        vector<float> masses{1.0f, 2.0f}; // (of the spectra before)
        const size_t most = GPU::appendWindows(spectrum, uint16_t(charges), row.tolerance, row.ppm, row.min_mz, row.max_mz, few ? row.mz.size() * charges : 0, masses);
        cases.check(name + ": overlap", most, few ? 0 : overlap);
        const bool same = masses.size() == want.size() && equal(masses.begin(), masses.end(), want.begin(), [](float a, float b) { return bit_cast<uint32_t>(a) == bit_cast<uint32_t>(b) || a == b; });
        cases.check(name, same ? "" : text(masses), same ? "" : text(want));
      }
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((the arithmetic of the Metal shader with the bits of doubles is that of doubles))
{
  const auto bits = [](const double x) { return bit_cast<uint64_t>(x); };
  Cases cases;
  size_t failures = 0;
  const auto check_sum = [&](const double a, const double b)
  {
    if (!isfinite(a + b)) { return; } // (the masses of peptides do not get there)
    if (Shader::f64Add(bits(a), bits(b)) == bits(a + b)) { return; }
    if (++failures > 10) { return; }
    ostringstream name;
    name << hexfloat << a << " + " << b;
    cases.check(name.str(), Shader::f64Add(bits(a), bits(b)), bits(a + b));
  };
  const auto check_float = [&](const double a)
  {
    const uint32_t got = bit_cast<uint32_t>(Shader::f64ToF32(bits(a))), want = bit_cast<uint32_t>(float(a));
    if (got == want || ++failures > 10) { return; }
    ostringstream name;
    name << "float(" << hexfloat << a << ")";
    cases.check(name.str(), got, want);
  };
  // All pairs of numbers at the borders: zeros, subnormal and smallest normal ones, neighbours of powers of 2, halves of the last place
  const double least = numeric_limits<double>::denorm_min(), normal = DBL_MIN, eps = DBL_EPSILON;
  vector<double> edges{0.0, least, 2 * least, 3 * least, normal - least, normal, normal + least, 2 * normal, eps, eps / 2, eps / 2 * (1 + eps), eps / 4, 0.5, 1.0 - eps / 2, 1.0,
                       1.0 + eps, 1.0 + 2 * eps, 1.5, 2.0 - eps, 2.0, 2.0 + 2 * eps, 3.0, 1024.0, 1024.0 - 512 * eps, 4503599627370496.0, 9007199254740991.0, 9007199254740992.0,
                       9007199254740994.0, 18014398509481984.0, 9223372036854775808.0, 1e300, DBL_MAX, Constants::PROTON_MASS_U, 1.00335483, 57.02146373, 18.0105646863};
  for (size_t i = 0, n = edges.size(); i < n; ++i) { edges.push_back(-edges[i]); }
  for (const double a : edges)
  {
    for (const double b : edges) { check_sum(a, b); check_float(a + b); }
  }
  // Around every place where a float ends: the halves between two floats (to the even one), a bit less and more; to 0, to infinity
  for (const float f : {FLT_MIN, stepsFrom(FLT_MIN, -1), stepsFrom(FLT_MIN, 1), numeric_limits<float>::denorm_min(), 3 * numeric_limits<float>::denorm_min(), 0.0f, 1.0f, stepsFrom(1.0f, 1),
                        stepsFrom(2.0f, -1), 2.0f, 1500.25f, stepsFrom(1024.0f, -1), FLT_MAX, stepsFrom(FLT_MAX, -1)})
  {
    const double above = f == FLT_MAX ? 340282366920938463463374607431768211456.0 : double(stepsFrom(f, 1)); // (2^128)
    const double half = (double(f) + above) / 2;
    for (const double a : {double(f), nextafter(double(f), above), nextafter(half, 0.0), half, nextafter(half, above), nextafter(above, 0.0), above})
    {
      check_float(a);
      check_float(-a);
    }
  }
  for (const double a : {double(numeric_limits<float>::infinity()), 1e39, 1e300, 1e-46, 1e-300}) { check_float(a); check_float(-a); }
  // Numbers from a generator: exponents close to each other, some with zeros at the end (halves of the last place)
  Random random(34);
  for (size_t i = 0; i < 5000000; ++i)
  {
    const uint64_t a = random.next(), b = random.next(), choice = random.next();
    const uint64_t exponent = 64 + choice % 1900, distance = (choice >> 16) % 70;
    const uint64_t zeros = (choice >> 32) % 4 == 0 ? ~uint64_t(0) << ((choice >> 40) % 52) : ~uint64_t(0);
    const auto with_exponent = [&](const uint64_t x, const uint64_t e) { return bit_cast<double>((x & 0x800FFFFFFFFFFFFFull & zeros) | e << 52); };
    check_sum(with_exponent(a, exponent + distance), with_exponent(b, exponent));
    check_float(with_exponent(a, 1023 - 155 + choice % 290)); // (from below the smallest float to above the largest one)
  }
  TEST_STRING_EQUAL(cases.failed, "")
  TEST_EQUAL(failures, 0)
}
END_SECTION

START_SECTION((the entries of the peptide masses without the numbers of their modification sites))
{
  // A database of too many peptides for them, with the limit lowered from 2^28 to its own number, and to one less
  struct Index : SearchIndex
  {
    using SearchIndex::SearchIndex;
    bool sites() const { return entry_sites_; }
    void rebuild(const Database& db, size_t most)
    {
      entry_sites_most_ = most;
      build(db);
    }
  };
  const Database db = proteins(12, 60, 5);
  Index index({{"peptide:enzyme_specificity", "none"}, {"low_memory", "true"}, {"peptide:min_size", 7}, {"peptide:max_size", 20}, {"fragment:min_matched_ions", 3},
               {"modifications:variable", Names{"Oxidation (M)", "Phospho (S)", "Acetyl (Protein N-term)"}}, {"precursor:min_charge", 2}, {"precursor:max_charge", 3}}, db);
  TEST_EQUAL(index.sites(), true)
  // spectra of peptides with their modifications
  const SearchIndex forms({{"peptide:enzyme_specificity", "none"}, {"peptide:min_size", 7}, {"peptide:max_size", 20},
                           {"modifications:variable", Names{"Oxidation (M)", "Phospho (S)", "Acetyl (Protein N-term)"}}}, db);
  Random random(9);
  vector<MSSpectrum> spectra;
  for (size_t i = 0; i < 200; ++i) { spectra.push_back(probe(forms.reconstructModifiedSequence(forms.getPeptides().at(random.below(forms.getPeptides().size())), db), 2, random, 4, 5)); }
  const auto lines = [&]()
  {
    vector<string> found;
    for (size_t i = 0; i < spectra.size(); ++i) { addHits(found, to_string(i), index.query(spectra[i], db), index, db); }
    return found;
  };
  const vector<string> with_sites = lines();
  TEST_EQUAL(with_sites.size() > 200, true)
  const size_t mothers = index.getPeptides().size();
  for (const size_t most : {mothers, mothers - 1})
  {
    index.rebuild(db, most);
    TEST_EQUAL(index.sites(), most == mothers)
    TEST_TRUE(lines() == with_sites)
  }
}
END_SECTION

START_SECTION((fragments in the last bin of the index and beyond it))
{
  // From m/z 1 on, the bins end at 65536. Enough fragments beyond them for several buckets (of 4096)
  Database db{{"A", "", "PEPTIDEK"}};
  for (size_t i = 0; i < 100; ++i) { db.push_back({"P" + to_string(i), "", string(i, 'G') + string(480, 'W') + "K"}); }
  Cases cases;
  for (const int max_mz : {65535, 65536, 65540, 80000})
  {
    const Settings settings{{"modifications:fixed", Names{}}, {"modifications:variable", Names{}}, {"peptide:max_size", 0}, {"peptide:max_mass", 100000}, {"fragment:min_mz", 1},
                            {"fragment:max_mz", max_mz}, {"fragment:min_ion_index", 0}, {"fragment:min_matched_ions", 1}, {"fragment:max_charge", 1}, {"fragment:mass_tolerance", 20.0},
                            {"fragment:mass_tolerance_unit", "ppm"}, {"precursor:min_charge", 1}, {"precursor:mass_tolerance_lower", 20.0}, {"precursor:mass_tolerance_upper", 20.0},
                            {"precursor:mass_tolerance_unit", "ppm"}, {"precursor:isotope_error_min", 0}, {"precursor:isotope_error_max", 0}};
    SearchIndex index(settings, db), without(settings, db, false);
    size_t beyond = 0;
    for (size_t i = 0; i < index.getPeptides().size(); i += 10)
    {
      const vector<float> mz = index.fragmentsOf(i);
      beyond += count_if(mz.begin(), mz.end(), [](const float m) { return m >= 65536.0f; });
      const MSSpectrum spectrum = peaksOf({mz.begin(), mz.end()}, index.getPeptides()[i].precursor_mz_, 1);
      const SearchIndex::Hits want = index.allPairs(spectrum);
      const string name = "to " + to_string(max_mz) + ", peptide " + to_string(i);
      cases.check(name + ": found", !want.empty() && get<0>(want[0]) == i && get<1>(want[0]) >= mz.size(), true);
      cases.check(name + ", index", SearchIndex::plain(index.query(spectrum, db)) == want, true);
      cases.check(name + ", without fragments", SearchIndex::plain(without.query(spectrum, db)) == want, true);
    }
    cases.check("fragments beyond the last bin up to " + to_string(max_mz), beyond > 1000, max_mz > 70000);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((the largest number of candidates asked for takes no memory of its own))
{
  const Database db{{"A", "", "LNDTSVGEK"}, {"B", "", "NLDTSVGEK"}, {"C", "", "LNDTVSGEK"}};
  size_t before = 0, after = 0;
  SysInfo::getProcessPeakMemoryConsumption(before);
  Cases cases;
  for (const bool open : {false, true})
  {
    const Settings settings{{"modifications:variable", Names{}}, {"fragment:min_matched_ions", 1}, {"precursor:mass_tolerance_unit", "Da"},
                            {"precursor:mass_tolerance_lower", open ? 100.0 : 0.5}, {"precursor:mass_tolerance_upper", open ? 500.0 : 0.5}};
    for (const bool with_fragments : {true, false})
    {
      if (open && !with_fragments) { continue; } // (there is none)
      vector<SearchIndex::Hits> hits;
      for (const int most : {100, INT_MAX})
      {
        SearchIndex index(with(settings, {{"scoring:max_candidates_per_spectrum", most}}), db, with_fragments);
        Random random(1);
        hits.push_back(SearchIndex::plain(index.query(probe(AASequence::fromString("LNDTSVGEK"), 2, random), db)));
      }
      const string name = string(open ? "open" : "closed") + (with_fragments ? "" : ", without fragments");
      cases.check(name + ": hits", hits[0].size(), 3);
      cases.check(name + ": the same", hits[0] == hits[1], true);
    }
  }
  SysInfo::getProcessPeakMemoryConsumption(after);
  TEST_STRING_EQUAL(cases.failed, "")
  TEST_EQUAL(after - before < 1024 * 1024, true) // (kB)
}
END_SECTION

START_SECTION((the plans of a search count in 64 bits))
{
  using R = VerSEResources;
  const size_t G = size_t(1) << 30, most = 4294967294; // (peptides that 32 bits number)
  Cases cases;
  struct Row { string name; size_t got, want; };
  for (const Row& row : vector<Row>{
         {"open search, 2^31 fragments", GPU::openSearchMemory(2 * G, 524288, most, 15), 16 * G + 2097152 + 137440002048 + 3 * G},
         {"open search, 2^35 fragments", GPU::openSearchMemory(32 * G, 8388608, most, 15), 256 * G + 33554432 + 2199040032768 + 3 * G},
         {"closed search, the most peptides", GPU::closedSearchMemory(most, 32 * G, 2 * G), 68719476704 + 34 * G},
         {"chunks, 2^35 fragments", GPU::chunksOf(32 * G, 4096), 8388608},
         {"chunks, 2^35 fragments and one", GPU::chunksOf(32 * G + 1, 4096), 8388609},
         {"bytes of the entries, 2^35 of them", size_t(GPU::projectedBytes(32 * G, most, most)), 128 * G},
         {"bytes of the entries, half of them done", size_t(GPU::projectedBytes(16 * G, most / 2, most)), 128 * G},
         {"index on the device, 2^31 fragments", R::deviceIndexMemory({most, 2 * G, 0, 0}), 8 * G + 68719476704},
         {"index on the device, 2^35 fragments", R::deviceIndexMemory({most, 32 * G, 0, 0}), 128 * G + 68719476704},
         {"index of the host, 2^32 fragments", R::indexMemory({most, 4 * G, 0, 0}, false), 206158430112 + 34 * G},
         {"index of the host, 2^35 fragments", R::indexMemory({most, 32 * G, 0, 0}, false), 206158430112 + 272 * G},
         {"without fragments, Mac", R::indexMemory({most, 32 * G, 0, 0}, true, R::ON_MAC), 206158430112},
         {"without fragments, elsewhere", R::indexMemory({most, 32 * G, 0, 0}, true, R::ELSEWHERE), 171798691760}})
  {
    cases.check(row.name, row.got, row.want);
  }
  cases.check("the GPU does not build an index of the most peptides", GPU::MetalPlan::gpuBuilds(most), false);
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

END_TEST
