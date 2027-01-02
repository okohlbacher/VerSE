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
#include <OpenMS/VerSESearchCases.h>
#include <OpenMS/VerSESearches.h>

///////////////////////////////
#include <OpenMS/ANALYSIS/ID/VERSE/VerSEAlgorithm.h>
///////////////////////////////

#include <OpenMS/CHEMISTRY/ISOTOPEDISTRIBUTION/CoarseIsotopePatternGenerator.h>
#include <OpenMS/CHEMISTRY/ISOTOPEDISTRIBUTION/IsotopeDistribution.h>
#include <OpenMS/FORMAT/FileHandler.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <map>
#include <memory>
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

// Stores files with the spectra of generated proteins whose masses are 0, 5, -8 and 2 ppm off (and again)
static const double errors_ppm[] = {0.0, 5.0, -8.0, 2.0};
static void storeFiles(const Database& db, const vector<std::string>& names)
{
  Random random(7);
  const Peptides peptides(db);
  for (Size f = 0; f < names.size(); ++f)
  {
    PeakMap spectra = run(peptides, 300 + 60 * (f % 4), 60, 20 + f);
    moveBy(spectra, errors_ppm[f % 4], random);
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

#ifndef OPENMS_WINDOWSPLATFORM
static const VerSETest::Values open_search{{"precursor:mass_tolerance_unit", "Da"}, {"precursor:mass_tolerance_lower", 100.0}, {"precursor:mass_tolerance_upper", 100.0}};

// The devices that counted a batch, by the @p log of an index that is gone ("GPU device 2: 7 batches. ")
static int working(const std::string& log)
{
  int devices = 0;
  for (int d = 0; d < 8; ++d)
  {
    const std::string line = "GPU device " + to_string(d) + ": ";
    devices += count(log, line) > count(log, line + "0 batches");
  }
  return devices;
}

// Devices with 140 GiB, of which @p free GiB are free, for the open searches of a scope with @p batch spectra in a batch
struct OpenDevices
{
  OpenDevices(const vector<double>& free, const Size batch) : cards(make_shared<FakeCards>(vector<FakeCards::Card>(free.size(), {140, 139}))), devices(cards)
  {
    for (Size d = 0; d < free.size(); ++d) { cards->cards[d].free = free[d]; }
    hooks.gpus = &devices;
    hooks.open_batch = batch;
  }
  const AllDevices all;
  const shared_ptr<FakeCards> cards;
  Internal::GPU::Devices devices;
  Hooks reset;
  Hooks::Values& hooks = Hooks::set();
};

// Stores a file of 25 spectra, and others of 250
static void storeNine(const Database& db, vector<std::string>& files)
{
  const Peptides peptides(db);
  for (Size f = 0; f < files.size(); ++f) { FileHandler().storeExperiment(files[f], run(peptides, f == 0 ? 20 : 200, f == 0 ? 5 : 50, 40 + f), {FileTypes::MZML}); }
}
#endif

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

START_SECTION((a database in 1, 3, 9 and 24 parts, with and without calibration: the results of the CPU, of the whole database up to 8 parts and with a few PSMs that differ from there on))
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
    for (const int parts : {1, 3, 9, 24})
    {
      if (parts == 24 && calibration) { continue; } // (a sample of 13 proteins)
      const std::string name = to_string(parts) + " parts" + (calibration ? " with calibration" : "");
      const Int size = (300 + parts - 1) / parts; // (150 proteins and their decoys)
      const Searched on_cpu = search(files, db, changed(values, {{"database:chunk_size", size}})),
                     on_device = search(files, db, changed(values, {{"database:chunk_size", size}, {"gpu", "always"}}));
      cases.check(name + ": spectra on the device", on_device.on_device, "all");
      cases.check(name + ": parts", count(on_device.log, "/" + to_string(parts) + " of the database") > 0, parts > 1);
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

#ifndef OPENMS_WINDOWSPLATFORM
START_SECTION((an open search leaves every device available for the next search))
{
  const ScopedVariable visible("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7");
  const OpenDevices devices(vector<double>(8, 139), 1);
  FragmentIndex::startGPUDriver(true);
  TEST_EQUAL(FragmentIndex::numGPUs(), 8)
  TEST_EQUAL(devices.cards->needs, size_t(-1))
}
END_SECTION

START_SECTION((1, 2, 4 and 8 devices, the database whole or in 3 parts: the results of the CPU, with one context per device for the whole search))
{
  const Database db = proteins(150, 120, 31);
  vector<std::string> files(2);
  for (Size f = 0; f < files.size(); ++f) { NEW_TMP_FILE_EXT(files[f], "_" + to_string(f) + ".mzML") }
  storeFiles(db, files);
  const Searched closed_on_cpu = search(files, db, {}), open_on_cpu = search(files, db, open_search);
  const AllDevices all;
  Cases cases;
  for (const int n : {1, 2, 4, 8})
  {
    for (const int size : {0, 100}) // (150 proteins and their decoys)
    {
      const std::string name = to_string(n) + " devices" + (size > 0 ? ", 3 parts" : "");
      const auto cards = make_shared<FakeCards>(vector<FakeCards::Card>(n, {140, 139}));
      Internal::GPU::Devices devices(cards);
      Hooks reset;
      Hooks::Values& hooks = Hooks::set();
      hooks.gpus = &devices;
      hooks.total_memory = 0; // (the plan asks for the free memory)
      const auto searched = [&](const std::string& what, const VerSETest::Values& values, const Searched& on_cpu, const std::string& first, const std::string& others, const int firsts = 4) // (of the first devices, of the others)
      {
        const Searched on_devices = search(files, db, changed(values, {{"gpu", "always"}, {"database:chunk_size", size}}));
        cases.check(name + what + ": spectra on the devices", on_devices.on_device, "all");
        cases.check(name + what + ": the results of the CPU", on_devices.files == on_cpu.files, true);
        std::string contexts = first;
        for (int d = 1; d < n; ++d) { contexts += " " + (d < firsts ? first : others); }
        cases.check(name + what + ": contexts", cards->contexts(), contexts);
      };
      searched("", {}, closed_on_cpu, "1/0", "1/0");
      searched(", next search", {}, closed_on_cpu, "1/0", "1/0");
      FragmentIndex::releaseGPUs();
      searched(", open", open_search, open_on_cpu, "2/1", "1/1", 3); // (two files: no more than three contexts ahead)
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((open searches of one file and of nine on 1, 2, 4 and 8 devices: the results of the CPU with any size of the batches, work for every device that is worth its set-up, and at most two files more than devices in flight))
{
  const ScopedThreads threads(12); // (files overlap)
  const Database db = proteins(60, 120, 32);
  vector<std::string> files(9);
  for (Size f = 0; f < files.size(); ++f) { NEW_TMP_FILE_EXT(files[f], "_" + to_string(f) + ".mzML") }
  storeNine(db, files);
  const vector<std::string> one{files[1]};
  const Searched one_on_cpu = search(one, db, open_search), nine_on_cpu = search(files, db, open_search);
  Cases cases;
  int in_flight = 0; // (the most: how many there are at a time depends on the threads)
  for (const int n : {1, 2, 4, 8})
  {
    for (const int batch : {1, 64})
    {
      const OpenDevices devices(vector<double>(n, 139), batch);
      for (const bool nine : {false, true})
      {
        const std::string name = to_string(n) + " devices, batches of " + to_string(batch) + (nine ? ", nine files" : ", one file");
        const LogText log({&getGlobalLogDebug()});
        const Searched on_devices = search(nine ? files : one, db, changed(open_search, {{"gpu", "always"}}));
        cases.check(name + ": spectra on the devices", on_devices.on_device, "all");
        cases.check(name + ": the results of the CPU", on_devices.files == (nine ? nine_on_cpu : one_on_cpu).files, true);
        // (250 batches for one file and 2,250 for nine, but 4 and 36 of 64 spectra. For nine files, only four devices are claimed ahead: as many
        // as files of 90 batches each are worth)
        cases.check(name + ": devices with work", working(log.str()), batch == 1 ? min(n, nine ? 4 : 2) : 1);
      }
      std::atomic<int> now{0}, most{0};
      VerSEAlgorithm algo;
      configure(algo, changed(open_search, {{"gpu", "always"}}));
      algo.setFileResultConsumer(CountedConsumer(now, most));
      const int before = now;
      most = before;
      TEST_EQUAL(algo.searchWithModificationAnalysis(files, db, vector<std::string>{}, "", false).per_file.size(), 9)
      const std::string name = to_string(n) + " devices, batches of " + to_string(batch) + ", files in flight";
      STATUS(name << ": " << most - before)
      cases.check(name + ", at most", most - before <= n + 2, true);
      in_flight = std::max(in_flight, most - before);
    }
  }
  TEST_TRUE(in_flight > 3)
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((open searches on 4 devices with a database in 3 parts and co-isolated precursors: the results of the CPU, which searches a peptide-mass index without a call of the driver))
{
  const Database db = proteins(60, 120, 32);
  vector<std::string> files(9);
  for (Size f = 0; f < files.size(); ++f) { NEW_TMP_FILE_EXT(files[f], "_" + to_string(f) + ".mzML") }
  storeNine(db, files);
  files.resize(4);
  // Spectra with the ions of two peptides next to each other in m/z, with a survey scan before each
  std::string mixed;
  NEW_TMP_FILE_EXT(mixed, ".mzML")
  {
    vector<AASequence> targets = Peptides(db).targets;
    std::sort(targets.begin(), targets.end(), [](const AASequence& a, const AASequence& b) { return a.getMZ(2) < b.getMZ(2); });
    Random random(3);
    PeakMap spectra;
    for (Size i = 0; i + 1 < targets.size() && spectra.size() < 400; i += 2)
    {
      MSSpectrum survey, spectrum = probe(targets[i], 2, random);
      for (const Size k : {i, i + 1})
      {
        const double mz = targets[k].getMZ(2);
        for (const auto& peak : CoarseIsotopePatternGenerator(5).estimateFromPeptideWeight(targets[k].getMonoWeight()))
        {
          survey.emplace_back(mz + (peak.getMZ() - targets[k].getMonoWeight()) / 2, (k == i ? 1e7 : 5e6) * peak.getIntensity());
        }
      }
      for (Peak1D peak : probe(targets[i + 1], 2, random))
      {
        peak.setIntensity(peak.getIntensity() * 0.5f);
        spectrum.push_back(peak);
      }
      survey.sortByPosition();
      survey.setMSLevel(1);
      spectrum.sortByPosition();
      spectrum.getPrecursors()[0].setIsolationWindowLowerOffset(3.0);
      spectrum.getPrecursors()[0].setIsolationWindowUpperOffset(3.0);
      for (MSSpectrum* s : {&survey, &spectrum})
      {
        s->setRT(double(spectra.size()));
        s->setNativeID("scan=" + to_string(spectra.size() + 1));
        spectra.addSpectrum(*s);
      }
    }
    FileHandler().storeExperiment(mixed, spectra, {FileTypes::MZML});
  }
  const struct { std::string name; vector<std::string> files; VerSETest::Values values; std::string on_device; } rows[] = {
    {"3 parts", files, changed(open_search, {{"database:chunk_size", 40}}), "all"}, // (60 proteins and their decoys)
    {"peptide-mass index", files, changed(open_search, {{"low_memory", "true"}, {"peptide:enzyme_specificity", "none"}, {"peptide:max_size", 12}}), "none"},
    {"co-isolated precursors", {mixed, mixed, mixed, mixed}, changed(open_search, {{"chimeric:enabled", "true"}}), "all"}};
  Cases cases;
  for (const auto& row : rows)
  {
    const ScopedThreads threads(12);
    const Searched on_cpu = search(row.files, db, row.values);
    const OpenDevices devices({139, 139, 139, 139}, 1);
    const LogText log({&getGlobalLogDebug()});
    const Searched on_devices = search(row.files, db, changed(row.values, {{"gpu", "auto"}}));
    cases.check(row.name + ": spectra on the devices", on_devices.on_device, row.on_device);
    cases.check(row.name + ": devices with work", working(log.str()), row.on_device == "all" ? 4 : 0);
    cases.check(row.name + ": the driver is asked", devices.cards->started, row.on_device == "all");
    cases.check(row.name + ": PSMs", on_cpu.psms.size() > 100, true);
    cases.check(row.name + ": the results of the CPU", on_devices.files == on_cpu.files, true);
    STATUS(row.name << ": " << on_cpu.psms.size() << " PSMs")
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

#ifndef __APPLE__
START_SECTION((sliced open search reuses a drained lane and gives up a device whose completion cannot be confirmed))
{
  const ScopedThreads threads(4);
  const Database db = proteins(60, 120, 32);
  vector<std::string> files(1);
  NEW_TMP_FILE_EXT(files[0], ".mzML")
  FileHandler().storeExperiment(files[0], run(Peptides(db), 72, 18, 40), {FileTypes::MZML});
  const Searched on_cpu = search(files, db, open_search);

  Cases cases;
  for (const unsigned sliced_lanes : {0u, 1u, 2u})
  {
    for (const Size drain_fault : {0, 1, 2})
    {
      const OpenDevices devices({139}, 4);
      devices.hooks.device_index = sliced_lanes == 0 ? 0 : 1;
      devices.hooks.lanes = std::max(1u, sliced_lanes);
      devices.hooks.open_upload_fault = 2;
      devices.hooks.open_drain_fault = drain_fault;
      const LogText log;
      const Searched on_device = search(files, db, changed(open_search, {{"gpu", "auto"}}));
      const std::string backend = sliced_lanes == 0 ? "legacy CUDA" : "sliced CUDA with " + to_string(sliced_lanes) + " lanes";
      const std::string name = backend + ", drain fault " + to_string(drain_fault);
      const std::string messages = log.str();
      cases.check(name + ": results of the CPU", on_device.files == on_cpu.files, true);
      cases.check(name + ": upload fault on the first attempt", count(messages, "trying once more: failure injected after upload (test)"), 1);
      const std::string release = "Open fault test: releasing batch 2 on lane ";
      const Size released = messages.find(release);
      cases.check(name + ": returns the lane only after confirmation", released != std::string::npos, drain_fault == 0);
      if (released != std::string::npos)
      {
        const char lane = messages.at(released + release.size());
        const std::string complete = "Open fault test: completed batch ";
        bool reused = false;
        for (Size at = messages.find(complete, released + release.size()); at != std::string::npos; at = messages.find(complete, at + complete.size()))
        {
          const Size end = messages.find_first_of("\x1b\r\n", at); // captured debug lines may end with an ANSI color reset
          if (messages.substr(at, end - at).ends_with(std::string(" on lane ") + lane))
          {
            reused = true;
            break;
          }
        }
        cases.check(name + ": a later batch completes on the same lane", reused, true);
      }
      cases.check(name + ": gives up only an unconfirmed device", count(messages, "giving up the device, continuing on the CPU"), drain_fault == 0 ? 0 : 1);
      cases.check(name + ": retry is blocked after unconfirmed completion", count(messages, "searching them on the CPU: CUDA stream completion could not be confirmed before retry"), drain_fault == 1 ? 1 : 0);
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")

  for (const int index : {0, 1})
  {
    const OpenDevices devices({139}, 4);
    devices.hooks.device_index = index;
    devices.hooks.lanes = 2;
    devices.hooks.open_upload_fault = 2;
    devices.hooks.open_drain_fault = 2;
    TEST_EXCEPTION(Exception::InvalidParameter, search(files, db, changed(open_search, {{"gpu", "always"}})))
  }
}
END_SECTION
#endif

START_SECTION((an open search with a device that fails or that somebody else uses: the others go on without it, and the CPU after the last one, with the results of the CPU))
{
  const ScopedThreads threads(12);
  const Database db = proteins(60, 120, 32);
  vector<std::string> files(9);
  for (Size f = 0; f < files.size(); ++f) { NEW_TMP_FILE_EXT(files[f], "_" + to_string(f) + ".mzML") }
  storeNine(db, files);
  vector<std::string> one(1); // (its 700 batches are work for four devices)
  NEW_TMP_FILE_EXT(one[0], ".mzML")
  FileHandler().storeExperiment(one[0], run(Peptides(db), 560, 140, 50), {FileTypes::MZML});
  const struct { std::string name; int device_fault, batch_fault_every; double free; Size others_go_on, cpu_goes_on; int working; } rows[] = {
    {"one fails", 1, 0, 139, 1, 0, 4},
    {"all fail", -1, 1, 139, 3, 1, 4},
    // (of the 250 batches of a file, the 60th and the 180th fail once, the 120th and the 240th twice: with nine files, a device has more than
    // two of the latter, but so far apart that it counts others in between. Every third batch: it can have three in a row)
    {"every 60th batch fails", -1, 60, 139, 0, 0, 4},
    {"one is in use", -1, 0, 60, 0, 0, 3}};
  Cases cases;
  for (const bool nine : {false, true})
  {
    for (const Size parts : {1, 3}) // (in each part another device fails; if all have failed, the next part asks them again)
    {
      const VerSETest::Values values = changed(open_search, {{"database:chunk_size", parts > 1 ? 40 : 0}});
      const Searched on_cpu = search(nine ? files : one, db, values);
      for (const auto& row : rows)
      {
        const std::string name = row.name + (nine ? ", nine files" : ", one file") + (parts > 1 ? ", 3 parts" : "");
        const OpenDevices devices({139, 139, row.free, 139}, 1);
        devices.hooks.device_fault = row.device_fault;
        devices.hooks.batch_fault_every = row.batch_fault_every;
        const LogText log;
        const Searched on_devices = search(nine ? files : one, db, changed(values, {{"gpu", "auto"}}));
        cases.check(name + ": the results of the CPU", on_devices.files == on_cpu.files, true);
        cases.check(name + ": spectra on the devices", on_devices.on_device == "none", row.cpu_goes_on > 0);
        cases.check(name + ": the others go on", count(log.str(), "continuing on the devices other than "), row.others_go_on * parts);
        cases.check(name + ": the CPU goes on", count(log.str(), "continuing on the CPU"), row.cpu_goes_on * parts);
        // (not of nine files in parts: a thread searches several of them, and the log joins equal lines of a thread)
        if (row.batch_fault_every > 1 && !(nine && parts > 1)) { cases.check(name + ": batches left to the CPU", count(log.str(), "searching them on the CPU: "), (nine ? 16 : 5) * parts); }
        cases.check(name + ": devices with work", working(log.str()), row.working);
      }
    }
  }
  // Eleven batches are work for one device only: when it fails on three, another one counts the others
  {
    OpenDevices devices({139, 139, 139, 139}, 64);
    devices.hooks.device_fault = 0;
    const LogText log;
    const Searched on_devices = search(one, db, changed(open_search, {{"gpu", "auto"}}));
    cases.check("the only one in use fails: the results of the CPU", on_devices.files == search(one, db, open_search).files, true);
    cases.check("the only one in use fails: the others go on", count(log.str(), "continuing on the devices other than 0"), 1);
    cases.check("the only one in use fails: the CPU goes on", count(log.str(), "continuing on the CPU"), 0);
    cases.check("the only one in use fails: devices with work", working(log.str()), 2);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((a part of the database that the devices do not search: they search the next one, and a search that ends on the CPU keeps no context))
{
  // The memory of the device is taken when the search asks for the @p full-th time
  struct Taken : FakeCards
  {
    using FakeCards::FakeCards;
    size_t freeMemory(int device, size_t& total) override
    {
      {
        const std::lock_guard<std::mutex> lock(mutex);
        cards[device].free = cards[device].asked + 1 == full ? 1.0 : 139.0;
      }
      return FakeCards::freeMemory(device, total);
    }
    int full = 0;
  };
  Database db = proteins(300, 120, 31);
  vector<std::string> files(2);
  for (Size f = 0; f < files.size(); ++f) { NEW_TMP_FILE_EXT(files[f], "_" + to_string(f) + ".mzML") }
  storeFiles(db, files);
  const AllDevices all;
  Cases cases;
  // The second of three parts: without the memory for it (each part asks twice), or without a peptide
  for (const bool without_peptides : {false, true})
  {
    const std::string name = without_peptides ? "a part without peptides" : "a device that is full for one part";
    for (Size i = 100; without_peptides && i < 200; ++i) { db[i].sequence = "MK"; }
    const VerSETest::Values values{{"decoys", "ignore"}, {"database:chunk_size", 100}};
    const Searched on_cpu = search(files, db, values);
    const auto cards = make_shared<Taken>(vector<FakeCards::Card>(without_peptides ? 2 : 1, {140, 139}));
    cards->full = without_peptides ? 0 : 3;
    Internal::GPU::Devices devices(cards);
    Hooks reset;
    Hooks::Values& hooks = Hooks::set();
    hooks.gpus = &devices;
    hooks.small_auto = true;
    const Searched on_devices = search(files, db, changed(values, {{"gpu", "auto"}}));
    cases.check(name + ": the results of the CPU", on_devices.files == on_cpu.files, true);
    cases.check(name + ": contexts", cards->contexts(), without_peptides ? "1/0 1/0" : "2/1");
  }

  // The plan asks the devices, and decides for 'low_memory'
  Database large;
  Random random(5);
  for (int i = 0; i < 1500; ++i)
  {
    std::string sequence;
    for (int k = 0; k < 200; ++k) { sequence += "ACDEFGHIKLMNPQRSTVWY"[random.below(20)]; }
    large.push_back({"R" + to_string(i), "", sequence});
  }
  const auto cards = make_shared<FakeCards>(vector<FakeCards::Card>(4, {1.1, 1}));
  Internal::GPU::Devices devices(cards);
  Hooks reset;
  Hooks::Values& hooks = Hooks::set();
  hooks.gpus = &devices;
  hooks.total_memory = 0;
  const ScopedVariable job("SLURM_MEM_PER_NODE", jobMemory(1000));
  const Searched low_memory = search(files, large, {{"gpu", "auto"}, {"decoys", "ignore"}, {"peptide:enzyme_specificity", "none"}, {"peptide:max_size", 25},
                                                    {"modifications:variable", vector<std::string>{"Oxidation (M)"}}});
  cases.check("low_memory", count(low_memory.log, "('low_memory'). Faster than a search in "), 1);
  cases.check("low_memory: contexts", cards->contexts(), "1/1 1/1 1/1 1/1");
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((many cores in place of a device that other programs fill: which searches they take, with the results of the device and no context left))
{
  struct Plan : VerSEAlgorithm
  {
    using VerSEAlgorithm::chooseChunkSize_;
    using VerSEAlgorithm::fragmentIndexParameters_;
    using VerSEAlgorithm::without_gpu_;
  };
  // Of a device, other programs give back memory between the first two questions of a plan, and take it again
  struct Changing : FakeCards
  {
    using FakeCards::FakeCards;
    size_t freeMemory(int device, size_t& total) override
    {
      const size_t free = FakeCards::freeMemory(device, total);
      return changes && ++questions == 2 ? total : free;
    }
    bool changes = false;
    int questions = 0;
  };
  const Database db = proteins(150, 120, 31);
  vector<std::string> files(10);
  for (Size f = 0; f < files.size(); ++f) { NEW_TMP_FILE_EXT(files[f], "_" + to_string(f) + ".mzML") }
  storeFiles(db, files);
  const VerSETest::Values unspecific{{"gpu", "auto"}, {"peptide:enzyme_specificity", "none"}, {"peptide:max_size", 25}};
  const auto plan_with = [](Internal::GPU::Devices& devices, const Size cores = 64)
  {
    Hooks::Values& hooks = Hooks::set();
    hooks.gpus = &devices;
    hooks.total_memory = 0; // (the plan asks for the free memory)
    hooks.card_cores = cores;
  };
  // The free memory in GiB for a third of the peptides that @p algo searches (or of the fragments of an open search)
  const auto third = [&](const Plan& algo, const bool open)
  {
    using namespace Internal::GPU;
#ifdef __APPLE__
    using Platform = MetalPlan;
#else
    using Platform = CudaPlan;
#endif
    FragmentIndex index;
    index.setParameters(algo.fragmentIndexParameters_(false));
    const VerSEResources::SearchSize size = index.estimateSize(db); // (as many decoys)
    const size_t bytes = open ? openSearchMemory(size.fragments * 2 / 3, size.fragments * 2 / 3 / 4096 + 1, size.peptides * 2 / 3, Platform::TILE_BITS)
                              : closedSearchMemory((size.peptides + size.repeats) * 2 / 3, size.residues * 2 / 3, Platform::PEPTIDE_RESERVE);
    return double(bytes) / double(size_t(1) << 30);
  };
  Cases cases;
  struct Row { std::string name; VerSETest::Values values; int threads; Size files; std::string other; bool cores; };
  for (const Row& row : vector<Row>{{"48 threads", {}, 48, 10, "", true}, {"47 threads", {}, 47, 10, "", false}, {"64 threads on 47 cores", {}, 64, 10, "cores", false},
                                    {"nine files", {}, 48, 9, "", false}, {"always", {{"gpu", "always"}}, 48, 10, "", false},
                                    {"tryptic", {{"peptide:enzyme_specificity", "full"}}, 48, 10, "", false}, {"semi-tryptic", {{"peptide:enzyme_specificity", "semi"}}, 48, 10, "", false},
                                    {"an enzyme that cuts everywhere", {{"enzyme", "unspecific cleavage"}, {"peptide:enzyme_specificity", "full"}}, 48, 10, "", true},
                                    {"open", {{"precursor:mass_tolerance_unit", "Da"}, {"precursor:mass_tolerance_lower", 100.0}, {"precursor:mass_tolerance_upper", 100.0}}, 48, 10, "", false},
                                    {"calibrated", calibrated, 48, 10, "", true}, {"calibrated on a sample", changed(calibrated, {{"calibration:recalibrate", "curve"}}), 48, 10, "", false},
                                    {"main memory for the parts only", {}, 48, 10, "memory", false}, {"memory that changes", {}, 48, 10, "changes", true},
                                    {"a larger device", {}, 48, 10, "larger", false}, {"idle", {}, 48, 10, "idle", false}, {"idle, beside a larger one that is full", {}, 48, 10, "beside", false}})
  {
    const ScopedThreads threads(row.threads);
    Plan algo;
    configure(algo, changed(unspecific, row.values));
    const double free = third(algo, row.name == "open");
    const auto cards = make_shared<Changing>(vector<FakeCards::Card>{{row.other == "idle" ? free : row.other == "larger" ? 40 : 24, free}});
    cards->changes = row.other == "changes";
    if (row.other == "beside") { cards->cards = {{140, 1}, {free, free}}; }
    Internal::GPU::Devices devices(cards);
    Hooks reset;
    plan_with(devices, row.other == "cores" ? 47 : 64);
    std::unique_ptr<ScopedVariable> job;
    if (row.other == "memory") { job = std::make_unique<ScopedVariable>("SLURM_MEM_PER_NODE", jobMemory(150)); }
    const auto plan = [&](Plan& planned, size_t& index_memory)
    {
      std::string reason;
      return planned.chooseChunkSize_(db, true, vector<std::string>(files.begin(), files.begin() + row.files), [&]() -> const PeakMap& { static const PeakMap none; return none; },
                                      index_memory, nullptr, reason);
    };
    size_t index_memory = 0, on_host = 0;
    const Size part = plan(algo, index_memory);
    cases.check(row.name + ": the cores search", !algo.without_gpu_.empty(), row.cores);
    if (row.name == "open") { continue; } // (a device with little shared memory gets no open search, and no parts)
    cases.check(row.name + ": in parts", part > 0, !row.cores);
    cases.check(row.name + ": contexts", cards->contexts(), row.cores ? "1/1" : row.other == "beside" ? "1/1 1/0" : "1/0");
    if (!row.cores) { continue; }
    Plan off;
    configure(off, changed(changed(unspecific, row.values), {{"gpu", "off"}}));
    cases.check(row.name + ": 'off'", plan(off, on_host), 0);
    cases.check(row.name + ": memory of the index", index_memory, on_host);
  }

  for (const bool calibration : {false, true})
  {
    const std::string name = calibration ? "search with calibration" : "search";
    const VerSETest::Values values = calibration ? changed(calibrated, unspecific) : unspecific;
    const ScopedThreads threads(48);
    const Searched on_cpu = search(files, db, changed(values, {{"gpu", "off"}})), on_device = search(files, db, changed(values, {{"gpu", "always"}}));
    cases.check(name + ", always: spectra on the device", on_device.on_device, "all");
    Plan algo;
    configure(algo, values);
    const auto cards = make_shared<FakeCards>(vector<FakeCards::Card>{{24, third(algo, false)}});
    Internal::GPU::Devices devices(cards);
    Hooks reset;
    plan_with(devices);
    const Searched on_cores = search(files, db, values);
    cases.check(name + ": spectra on the device", on_cores.on_device, "none");
    cases.check(name + ": the results of the device", on_cores.files == on_device.files, true);
    cases.check(name + ": the results of the CPU", on_cores.files == on_cpu.files, true);
    cases.check(name + ": PSMs", on_cores.psms.size() > 500, true);
    cases.check(name + ": plan", count(on_cores.log, "is searched on the CPU (other programs hold most of the GPU's memory: without a fragment index of each of 4 parts there, 48 threads are faster)."), 1);
    cases.check(name + ": contexts", cards->contexts(), "1/1");
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION
#endif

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
