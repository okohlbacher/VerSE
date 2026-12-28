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
#include <OpenMS/VerSESearches.h>

///////////////////////////////
#include <OpenMS/ANALYSIS/ID/VERSE/VerSEAlgorithm.h>
///////////////////////////////

#include <OpenMS/FORMAT/FileHandler.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace OpenMS;
using namespace OpenMS::VerSETest;
using namespace std;

// Only in a build with ENABLE_VERSE_GPU_TESTS: the search on a GPU, which every section needs, gives the hits and the results of the CPU,
// - for the settings and the borders of the kernels in VerSESearchCases.h, in every way that the device searches,
// - for whole searches of files, down to the bytes of their idXML files.

// The hooks of the device for the time of a scope
struct Hooks : FragmentIndex
{
  using Values = GPUTestHooks_;
  static Values& set()
  {
    gpuTestHooks_() = {};
    return gpuTestHooks_();
  }
  ~Hooks() override { set(); }
};

// How the device searches: as it decides, with the counting kernel alone, with a fragment index that it or the CPU (Metal) builds, or
// with one but without the peptide records (CUDA)
struct Way
{
  std::string name;
  int device_index;
  bool streamed;
};
static const Way as_it_decides{"as it decides", -1, false}, with_index{"index", 1, false};
static const std::vector<Way> other_ways{{"counting kernel", 0, false},
#ifdef __APPLE__
                                         {"index by the CPU", 2, false}
#else
                                         {"index without records", 1, true}
#endif
};

static bool isOpen(const SearchCase& c)
{
  double upper = 0.0;
  bool da = false;
  for (const auto& [name, value] : c.settings)
  {
    if (name == "precursor:mass_tolerance_upper") { upper = value; }
    if (name == "precursor:mass_tolerance_unit") { da = value == "Da"; }
  }
  return da && upper > 1.0;
}

#ifdef __APPLE__
// The memory of a threadgroup holds a bitmap of 160,000 bins, 16,384 from an m/z to its double: not all fragments of @p c
static bool tooWide(const SearchCase& c)
{
  double low = 150.0, high = 2000.0;
  for (const auto& [name, value] : c.settings)
  {
    if (name == "fragment:min_mz") { low = std::max(1.0, double(value)); }
    if (name == "fragment:max_mz") { high = value; }
  }
  return high / low > 860.0;
}
#endif

// The digest of the hits of @p c on the device, or why there is none. Only @p left spectra that have hits may be left to the CPU, and
// the electron-activated ones of an open search, which the device does not search
static std::string onDevice(const SearchCase& c, const Way& way, const Size left = 0)
{
  Hooks reset;
  Hooks::Values& hooks = Hooks::set();
  hooks.device_index = way.device_index;
  hooks.index_streamed = way.streamed;
  FragmentIndex index;
  Param p = index.getParameters();
  for (const auto& [name, value] : c.settings) { p.setValue(name, value); }
  p.setValue("gpu", "always");
  index.setParameters(p);
  index.build(c.db);
  if (!isOpen(c) && !index.isWithoutFragments()) { return "the search is not on the device"; }
  MSExperiment spectra;
  for (const MSSpectrum& spectrum : c.spectra) { spectra.addSpectrum(spectrum); }
  vector<char> electron = c.electron, done;
  electron.resize(c.spectra.size());
  vector<FragmentIndex::SpectrumMatchesTopN> sms;
  const Size handled = index.querySpectraOnGPU(spectra, c.db, electron, sms, done, [](Size, Size) {});
  const bool open = isOpen(c);
  Size not_done = 0, with_hits = 0;
  for (Size i = 0; i < c.spectra.size(); ++i)
  {
    if (done[i]) { continue; }
    ++not_done;
    index.querySpectrum(c.spectra[i], c.db, sms[i], electron[i]);
    with_hits += !sms[i].hits_.empty() && !(open && electron[i]);
  }
  if (handled + not_done != c.spectra.size()) { return to_string(handled) + " spectra done, " + to_string(not_done) + " not"; }
  if (with_hits != left) { return to_string(with_hits) + " spectra with hits left to the CPU"; }
  return hitDigest(c, sms, index);
}

// ---- whole searches of files ----

// The number of spectra whose candidates the device scored, by the @p log of a search
static long scoredOnDevice(const std::string& log)
{
  long scored = 0;
  const std::string those = " s, those of ";
  for (size_t at = log.find(those); at != std::string::npos; at = log.find(those, at + 1)) { scored += std::stol(log.substr(at + those.size())); }
  return scored;
}

struct Searched
{
  std::vector<std::string> files; ///< text() of each
  std::set<std::string> psms;     ///< file, spectrum and peptide of the first hits
  std::string log;
  std::string on_device;          ///< DeviceLog::onDevice()
  long scored = 0;                ///< spectra whose candidates the device scored
};

static Searched search(const vector<std::string>& files, const Database& db, const VerSETest::Values& values, const std::string& database_file = "")
{
  VerSEAlgorithm algo;
  configure(algo, values);
  const LogText log({&getGlobalLogInfo()});
  const DeviceLog device;
  Searched searched;
  {
    const VerSEAlgorithm::MultiFileSearchResult result = algo.searchWithModificationAnalysis(files, db, vector<std::string>{}, database_file, false);
    for (const auto& file : result.per_file)
    {
      for (const PeptideIdentification& psm : file.peptide_ids)
      {
        if (!psm.getHits().empty()) { searched.psms.insert(to_string(searched.files.size()) + ' ' + to_string(psm.getRT()) + ' ' + psm.getHits()[0].getSequence().toString()); }
      }
      searched.files.push_back(text(file));
    }
  }
  searched.log = log.str();
  searched.on_device = device.onDevice();
  searched.scored = scoredOnDevice(searched.log);
  return searched;
}

// The number of times @p message is in the log
static Size count(const std::string& log, const std::string& message)
{
  Size n = 0;
  for (size_t at = log.find(message); at != std::string::npos; at = log.find(message, at + 1)) { ++n; }
  return n;
}

// Moves the precursors and the peaks of @p spectra by @p ppm, and some of the noise that a measurement has
static void moveBy(PeakMap& spectra, const double ppm, Random& random)
{
  const auto moved = [&](const double mz) { return mz * (1.0 + (ppm + (double(random.below(2001)) - 1000.0) / 1000.0) * 1e-6); };
  for (MSSpectrum& spectrum : spectra)
  {
    for (Peak1D& peak : spectrum) { peak.setMZ(moved(peak.getMZ())); }
    spectrum.sortByPosition();
    spectrum.getPrecursors()[0].setMZ(moved(spectrum.getPrecursors()[0].getMZ()));
  }
}

// Stores files with the spectra of generated proteins whose masses are 0, 5, -8 and 2 ppm off
static const double errors_ppm[] = {0.0, 5.0, -8.0, 2.0};
static void storeFiles(const Database& db, const vector<std::string>& names)
{
  Random random(7);
  const Peptides peptides(db);
  for (Size f = 0; f < names.size(); ++f)
  {
    PeakMap spectra = run(peptides, 300 + 60 * f, 60, 20 + f);
    moveBy(spectra, errors_ppm[f], random);
    FileHandler().storeExperiment(names[f], spectra, {FileTypes::MZML});
  }
}
static const VerSETest::Values calibrated{{"calibration:enabled", "true"}, {"calibration:subset_ratio", 1.0}, {"calibration:min_psms", 20},
                                          {"calibration:precursor_sigma_factor", 4.0}, {"calibration:recalibrate", "offset"},
                                          {"precursor:mass_tolerance_lower", 20.0}, {"precursor:mass_tolerance_upper", 20.0}};
static VerSETest::Values changed(VerSETest::Values values, const VerSETest::Values& changes)
{
  for (const auto& [name, value] : changes) { values[name] = value; }
  return values;
}

START_TEST(VerSESearch_gpu, "$Id$")

START_SECTION((every pair of settings: the hits on the device are those of the CPU))
{
  Cases cases;
  for (size_t n = 0; n < 27; ++n)
  {
    const SearchCase c = matrixCase(n);
    cases.check(c.name, onDevice(c, as_it_decides), c.digest);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((the cases at the borders of the kernels: the hits on the device are those of the CPU))
{
  Cases cases;
  // Left to the CPU: windows at one m/z x residues of the longest peptide x series could pass 65,535 matches (K-COUNT-07)
  const std::map<std::string, Size> left{{"254 to 1000 matches, at least 1", 4}, {"65535 matches", 1}, {"65536 matches", 1}};
  for (const SearchCase& c : kernelCases())
  {
    // The device has no search for a minimum of 255, and no room for 70,000 candidates in the last bin (K-OPEN-08 and -07 of VerSEKernelCases.h)
    if (c.name == "254 to 1000 matches, at least 255" || c.name == "ties, open") { continue; }
#ifdef __APPLE__
    if (tooWide(c)) { continue; }
#endif
    cases.check(c.name, onDevice(c, as_it_decides, left.count(c.name) ? left.at(c.name) : 0), c.digest);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((the hits do not depend on the way that the device searches, nor on the order in which its threads count and write))
{
  Cases cases;
  Size searched = 0;
  for (size_t n = 0; n < 27 && searched < 10; ++n)
  {
    const SearchCase c = matrixCase(n);
    if (isOpen(c)) { continue; }
    ++searched;
    for (const Way& way : other_ways) { cases.check(c.name + ", " + way.name, onDevice(c, way), c.digest); }
    for (int time = 1; time <= 5; ++time) { cases.check(c.name + ", " + with_index.name + ", time " + to_string(time), onDevice(c, with_index), c.digest); }
  }
  TEST_EQUAL(searched, 10)
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((the PSMs of a search whose candidates the device scores are those of the CPU, to the byte))
{
  Cases cases;
  long scored = 0;
  for (size_t n = 0; n < 27; n += 3)
  {
    const SearchCase c = matrixCase(n);
    std::string expected;
    for (const std::string gpu : {"off", "always"})
    {
      VerSEAlgorithm algo;
      Param p = algo.getParameters();
      for (const auto& [name, value] : c.settings) { if (p.exists(name)) { p.setValue(name, value); } } // (all but ions:electron_ions)
      for (const auto& [name, value] : Settings{{"gpu", gpu}, {"decoys", "ignore"}, {"rescore", "false"}, {"report:top_hits", 5}, {"FDR:PSM", 0.0},
             {"peptide:deduplicate", "true"}, {"scoring:method", "mass_accuracy"}, {"scoring:max_candidates_per_spectrum", 20}}) { p.setValue(name, value); } // (that the device scores)
      algo.setParameters(p);
      PeakMap spectra;
      for (size_t i = 0; i < c.spectra.size(); ++i)
      {
        spectra.addSpectrum(c.spectra[i]);
        spectra[i].setRT(double(i));
        spectra[i].setNativeID("scan=" + to_string(i + 1));
        if (c.electronSpectrum(i)) { spectra[i].getPrecursors()[0].setActivationMethods({Precursor::ActivationMethod::ETD}); }
      }
      const DeviceLog device;
      const LogText log({&getGlobalLogInfo()});
      vector<ProteinIdentification> proteins;
      PeptideIdentificationList psms;
      const bool ok = algo.search(spectra, c.db, proteins, psms) == VerSEAlgorithm::ExitCodes::EXECUTION_OK;
      cases.check(c.name + ", " + gpu + ": done", ok && psms.size() > 50, true);
      const bool only_electron = isOpen(c) && c.electronSpectrum(0) && c.electronSpectrum(1); // (else one in three)
      cases.check(c.name + ", " + gpu + ": no spectrum on the device", device.onDevice() == "none", gpu == "off" || only_electron);
      scored += scoredOnDevice(log.str());
      const std::string found = text(proteins, psms);
      if (gpu == "off") { expected = found; }
      else { cases.check(c.name + ": the PSMs of the CPU", found == expected, true); }
    }
  }
#ifdef __APPLE__
  TEST_EQUAL(scored, 0) // (it has no kernel for that)
#else
  TEST_TRUE(scored > 500)
#endif
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((open searches with windows of 5, 100 and 500 Da: the hits on the device are those of the CPU))
{
  Cases cases;
  for (const size_t n : {13, 18})
  {
    for (const double window : {5.0, 100.0, 500.0})
    {
      SearchCase c = matrixCase(n);
      c.electron.clear(); // (that the device does not search)
      c.settings = with(c.settings, {{"precursor:mass_tolerance_lower", window}, {"precursor:mass_tolerance_upper", window}});
      SearchIndex index(c.settings, c.db);
      vector<FragmentIndex::SpectrumMatchesTopN> sms;
      for (Size i = 0; i < c.spectra.size(); ++i) { sms.push_back(index.query(c.spectra[i], c.db, c.electronSpectrum(i))); }
      const std::string name = c.name + ", " + to_string(int(window)) + " Da";
      cases.check(name + ": an open search", isOpen(c), true);
      cases.check(name, onDevice(c, as_it_decides), hitDigest(c, sms, index));
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((the calibration on the device finds the errors of the masses of each file that it finds on the CPU, and the same PSMs))
{
  const Database db = proteins(150, 120, 31);
  vector<std::string> files(4);
  for (Size f = 0; f < files.size(); ++f) { NEW_TMP_FILE_EXT(files[f], "_" + to_string(f) + ".mzML") }
  storeFiles(db, files);
  const Searched on_cpu = search(files, db, calibrated), on_device = search(files, db, changed(calibrated, {{"gpu", "always"}}));
  TEST_STRING_EQUAL(on_cpu.on_device, "none")
  TEST_STRING_EQUAL(on_device.on_device, "all")
  TEST_EQUAL(on_cpu.files.size(), 4)
  TEST_TRUE(on_device.files == on_cpu.files) // (the idXML files hold the errors as well)
  TOLERANCE_ABSOLUTE(0.3)
  for (Size f = 0; f < on_cpu.files.size(); ++f)
  {
    const std::string name = "name=\"calibration:precursor_error_offset\" value=\"";
    const size_t at = on_cpu.files[f].find(name);
    TEST_TRUE(at != std::string::npos)
    if (at != std::string::npos) { TEST_REAL_SIMILAR(StringUtils::toDouble(on_cpu.files[f].substr(at + name.size(), on_cpu.files[f].find('"', at + name.size()) - at - name.size())), errors_ppm[f]) }
  }
}
END_SECTION

START_SECTION((a database in 1, 3 and 9 parts, with and without calibration: the results of the CPU, of the whole database up to 8 parts and with a few PSMs that differ from there on))
{
  const Database db = proteins(150, 120, 31);
  vector<std::string> files(4);
  for (Size f = 0; f < files.size(); ++f) { NEW_TMP_FILE_EXT(files[f], "_" + to_string(f) + ".mzML") }
  storeFiles(db, files);
  files.resize(2);
  Cases cases;
  for (const bool calibration : {false, true})
  {
    const VerSETest::Values values = calibration ? calibrated : VerSETest::Values{};
    const Searched whole = search(files, db, values);
    for (const int parts : {1, 3, 9})
    {
      const std::string name = to_string(parts) + " parts" + (calibration ? " with calibration" : "");
      const Int size = (300 + parts - 1) / parts; // (150 proteins and their decoys)
      const Searched on_cpu = search(files, db, changed(values, {{"database:chunk_size", size}})),
                     on_device = search(files, db, changed(values, {{"database:chunk_size", size}, {"gpu", "always"}}));
      cases.check(name + ": spectra on the device", on_device.on_device, "all");
      cases.check(name + ": parts", count(on_device.log, "] Part ") > 0, parts > 1);
      cases.check(name + ": the results of the CPU", on_device.files == on_cpu.files, true);
      if (parts <= 8 || !calibration) { cases.check(name + ": the results of the whole database", on_device.files == whole.files, true); }
      // More parts are calibrated on a sample of the database, which changes about 1 % of the PSMs (database:chunk_size)
      Size others = 0;
      for (const std::string& psm : on_device.psms) { others += !whole.psms.count(psm); }
      cases.check(name + ": at most 1 % of other PSMs", others * 100 <= whole.psms.size(), true);
      cases.check(name + ": number of PSMs", on_device.psms.size() + 7 > whole.psms.size() && on_device.psms.size() < whole.psms.size() + 7, true);
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((cores and device share the spectra: the results of the CPU, whichever blocks the cores take and with any number of threads))
{
  // 'auto' takes the device for an index of any size; its first batch waits for the index of the host, which the cores then search
  const Database db = proteins(60, 120, 32);
  vector<std::string> files(8);
  for (Size f = 0; f < files.size(); ++f) { NEW_TMP_FILE_EXT(files[f], "_" + to_string(f) + ".mzML") }
  const Peptides peptides(db);
  for (Size f = 0; f < files.size(); ++f) { FileHandler().storeExperiment(files[f], run(peptides, 200, 50, 40 + f), {FileTypes::MZML}); }
  const Searched on_cpu = search(files, db, {});
  Cases cases;
  for (const int threads : {1, 2, 6})
  {
    for (const int every : {0, 1, 3})
    {
      for (const int device_index : {0, 1})
      {
        const ScopedThreads scoped(threads);
        Hooks reset;
        Hooks::Values& hooks = Hooks::set();
        hooks.small_auto = true;
        hooks.host_pays = true;
        hooks.cpu_block_every = every;
        hooks.device_index = device_index;
        const Searched shared = search(files, db, {{"gpu", "auto"}});
        const std::string name = to_string(threads) + " threads, blocks for the cores: " + to_string(every) + (device_index ? ", index on the device" : "");
        cases.check(name + ": the results of the CPU", shared.files == on_cpu.files, true);
        cases.check(name + ": the device searches", shared.on_device == "none", false);
        const bool cores = count(shared.log, "Beside the GPU, the cores searched the candidates of ") > 0;
        cases.check(name + ": the cores search", cores, threads > 1 && every > 0 && !device_index);
      }
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((several files in flight on the device, of one to several batches: each gets the results of the CPU with one thread, in the order of the files))
{
  const Database db = proteins(150, 120, 31);
  const Peptides peptides(db);
  const vector<Size> sizes{2600, 1, 700, 40};
  vector<std::string> files(sizes.size());
  for (Size f = 0; f < files.size(); ++f)
  {
    NEW_TMP_FILE_EXT(files[f], "_" + to_string(f) + ".mzML")
    FileHandler().storeExperiment(files[f], run(peptides, sizes[f], sizes[f] / 6, 50 + f), {FileTypes::MZML});
  }
  for (const double window : {10.0, 600.0}) // (ppm: closed, open. The device of an open search is set up by the first queries, those of several files at once)
  {
    const VerSETest::Values values{{"precursor:mass_tolerance_lower", window}, {"precursor:mass_tolerance_upper", window}};
    Searched on_cpu;
    {
      const ScopedThreads one(1);
      on_cpu = search(files, db, values);
    }
    const ScopedThreads six(6);
    for (int time = 0; time < 3; ++time)
    {
      const Searched on_device = search(files, db, changed(values, {{"gpu", "always"}}));
      TEST_STRING_EQUAL(on_device.on_device, "all")
      TEST_TRUE(on_device.files == on_cpu.files)
      std::reverse(files.begin(), files.end());
      std::reverse(on_cpu.files.begin(), on_cpu.files.end());
    }
  }
}
END_SECTION

START_SECTION((a search routed by mass next to a device: it is done by the CPU, says so, and finds what it finds without the device))
{
  const Database db = proteins(60, 120, 32);
  vector<std::string> files(2);
  for (Size f = 0; f < files.size(); ++f) { NEW_TMP_FILE_EXT(files[f], "_" + to_string(f) + ".mzML") }
  storeFiles(db, files);
  Cases cases;
  for (const std::string strategy : {"mass", "compact", "scheduled"})
  {
    const VerSETest::Values values{{"database:partition_strategy", strategy}, {"database:chunk_size", 50}, {"precursor:mass_tolerance_lower", 20.0}, {"precursor:mass_tolerance_upper", 20.0}};
    const Searched off = search(files, db, values);
    Hooks reset;
    Hooks::set().small_auto = true; // ('auto' takes the device for a database of any size)
    const Searched automatic = search(files, db, changed(values, {{"gpu", "auto"}}));
    cases.check(strategy + ": PSMs", off.psms.size() > 500, true);
    cases.check(strategy + ": the results without the device", automatic.files == off.files, true);
    cases.check(strategy + ": spectra on the device", automatic.on_device, "none");
    cases.check(strategy + ": the plan", count(automatic.log, " is searched on the CPU (a database partitioned by mass).") > 0, true);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

END_TEST
