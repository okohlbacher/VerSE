// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer: Oliver Kohlbacher $
// $Authors: Oliver Kohlbacher $
// --------------------------------------------------------------------------

#include <OpenMS/CONCEPT/ClassTest.h>
#include <OpenMS/test_config.h>
#include <OpenMS/VerSETestHelpers.h>
#include "BrukerTimsTestData.h"

///////////////////////////////
#include <OpenMS/ANALYSIS/ID/VERSE/VerSEAlgorithm.h>
///////////////////////////////

#include <OpenMS/FORMAT/FASTAFile.h>
#include <OpenMS/FORMAT/FileHandler.h>
#include <OpenMS/FORMAT/MzMLFile.h>
#ifdef WITH_MZPEAK
  #include <OpenMS/FORMAT/MzPeakFile.h>
#endif
#include <OpenMS/KERNEL/MSExperiment.h>
#include <OpenMS/METADATA/PeptideIdentificationList.h>
#include <OpenMS/METADATA/ProteinIdentification.h>
#include <OpenMS/SYSTEM/TempFiles.h>

#include "../../../../openms/source/ANALYSIS/ID/VERSE/OmpRootThread.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace OpenMS;
using namespace std;
using Internal::VerSEAlgorithmHelpers::OmpRootThread; // (a std::thread that ran OpenMP tasks must not end: libomp)

// How VerSE reads its files: the database and mzML files in pieces, with several threads, the next file while one is searched

static const char* const SHARED = "SHAREDPEPTIDEK"; // (of all proteins of database())

/// @p n proteins of the FASTA text, about 1,800 residues each, which all end with SHAREDPEPTIDEK
static std::string fasta(const Size n, const std::string& line_break)
{
  VerSETest::Random random(41);
  std::string text;
  for (Size i = 0; i < n; ++i)
  {
    // a '>' in some header lines, before lines that a piece could begin with
    text += ">P" + std::to_string(i) + (i % 5 == 0 ? " > of something" : i % 5 == 1 ? "" : " something") + line_break;
    const Size residues = 1000 + random.below(1600);
    std::string sequence;
    for (Size r = 0; r < residues; ++r) { sequence += "ACDEFGHIKLMNPQRSTVWY"[random.below(20)]; }
    if (i % 7 == 0) { std::transform(sequence.begin(), sequence.begin() + 200, sequence.begin(), [](const char c) { return char(c + 32); }); } // lower case
    if (i % 11 == 0) { sequence[500] = '*'; }
    sequence += std::string("K") + SHARED;
    const Size width = i % 3 == 0 ? sequence.size() : 60; // in one line, or in many
    for (Size at = 0; at < sequence.size(); at += width) { text += sequence.substr(at, width) + line_break; }
    if (i % 13 == 0) { text += line_break; } // an empty line
  }
  return text;
}

static void write(const std::string& filename, const std::string& text)
{
  std::ofstream(filename, std::ios::binary) << text;
}

static MSSpectrum probe(const std::string& peptide, const double rt)
{
  VerSETest::Random random(42);
  MSSpectrum spectrum = VerSETest::probe(AASequence::fromString(peptide), 2, random);
  spectrum.setRT(rt);
  spectrum.setNativeID("scan=" + std::to_string(int(rt)));
  return spectrum;
}

static void configure(VerSEAlgorithm& algo)
{
  Param p = algo.getParameters();
  p.setValue("modifications:fixed", vector<std::string>{});
  p.setValue("modifications:variable", vector<std::string>{});
  p.setValue("calibration:enabled", "false");
  p.setValue("rescore", "false");
  p.setValue("FDR:PSM", 0.0);
  p.setValue("decoys", "ignore");
  p.setValue("gpu", "off");
  algo.setParameters(p);
}

/// The PSMs of a search, one per line: spectrum, peptide, score, and the proteins with their positions
static std::string hits(const PeptideIdentificationList& psms)
{
  std::ostringstream text;
  text.precision(17);
  for (const PeptideIdentification& psm : psms)
  {
    for (const PeptideHit& hit : psm.getHits())
    {
      text << psm.getRT() << ' ' << psm.getMZ() << ' ' << hit.getSequence().toString() << ' ' << hit.getScore();
      for (const PeptideEvidence& evidence : hit.getPeptideEvidences()) { text << ' ' << evidence.getProteinAccession() << '@' << evidence.getStart() << evidence.getAABefore(); }
      text << '\n';
    }
  }
  return text.str();
}

/// The first difference of the spectra of @p a and @p b: "" if there is none
static std::string difference(const PeakMap& a, const PeakMap& b, const bool chromatograms = true)
{
  if (a.size() != b.size()) { return std::to_string(a.size()) + " and " + std::to_string(b.size()) + " spectra"; }
  for (Size i = 0; i < a.size(); ++i)
  {
    if (!(a[i] == b[i])) { return "spectrum " + std::to_string(i) + ": " + a[i].getNativeID() + ", " + b[i].getNativeID(); }
  }
  return !chromatograms || a.getChromatograms() == b.getChromatograms() ? "" : "chromatograms";
}

/// The message of what @p f throws
template <typename F>
static std::string thrown(const F& f)
{
  try { f(); }
  catch (const Exception::BaseException& e) { return std::string(e.getName()) + ": " + e.what(); }
  return "";
}

START_TEST(VerSELoading, "$Id$")

START_SECTION(([EXTRA] a FASTA file read in pieces by several threads gives the entries of FASTAFile))
{
  // One spectrum of a peptide of all proteins: its hit names them all, in their order, and the position of the peptide in each, which
  // depends on the whole sequence before it. A piece has at least 256 KiB, a protein about 1.8 KB: each border is within one.
  NEW_TMP_FILE_EXT(const std::string mzml, ".mzML")
  PeakMap spectra;
  spectra.addSpectrum(probe(SHARED, 1.0));
  MzMLFile().store(mzml, spectra);
  VerSETest::Cases cases;
  for (const auto& [name, line_break, header_only] : vector<tuple<std::string, std::string, bool>>{{"LF", "\n", false}, {"CRLF", "\r\n", false}, {"entries without sequence", "\n", true}})
  {
    NEW_TMP_FILE_EXT(const std::string db, ".fasta")
    std::string text = fasta(1200, line_break);
    // before each protein an entry without sequence, which FASTAFile leaves out: the reader of a piece does not stop at the next one
    if (header_only) { for (Size at = text.find("\n>P"), i = 0; at != std::string::npos; at = text.find("\n>P", at + 20), ++i) { text.insert(at + 1, ">NOTHING" + std::to_string(i) + line_break); } }
    write(db, text);
    TEST_TRUE(text.size() > (Size(2) << 20))
    vector<FASTAFile::FASTAEntry> entries;
    FASTAFile().load(db, entries);
    TEST_EQUAL(entries.size(), 1200)
    VerSEAlgorithm algo;
    configure(algo);
    const auto expected = algo.searchWithModificationAnalysis(vector<std::string>{mzml}, entries, {}, "", false);
    const std::string expected_hits = hits(expected.per_file.at(0).peptide_ids);
    cases.check(name + ": proteins", std::count(expected_hits.begin(), expected_hits.end(), '@'), 1200);
    for (const int threads : {1, 2, 8})
    {
      const VerSETest::ScopedThreads scope(threads);
      const auto result = algo.searchWithModificationAnalysis(vector<std::string>{mzml}, db, {}, "", false);
      const std::string title = name + ", " + std::to_string(threads) + " thread(s)";
      cases.check(title + ": hits", hits(result.per_file.at(0).peptide_ids) == expected_hits, true);
      cases.check(title + ": indexed peptides", result.shared.indexed_peptides, expected.shared.indexed_peptides);
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] an mzML file read in pieces by several threads gives the spectra of MzMLFile))
{
  // 300 spectra, each 4th of MS level 1, some without peaks, one with as many as all others together, and a chromatogram
  VerSETest::Random random(43);
  PeakMap run;
  for (Size i = 0; i < 300; ++i)
  {
    MSSpectrum spectrum = probe("SAMPLEPEPTIDEK", double(i));
    spectrum.getPrecursors()[0].setMZ(400.0 + double(random.below(1000000)) / 1000.0);
    if (i % 17 == 0) { spectrum.clear(false); }
    for (Size k = i == 150 ? 20000 : random.below(100); k > 0; --k) { spectrum.emplace_back(100.0 + double(random.below(1500000)) / 1000.0, float(random.below(1000))); } // (not in order of m/z)
    if (i % 4 == 0) { spectrum.setMSLevel(1); spectrum.setPrecursors({}); }
    run.addSpectrum(spectrum);
  }
  MSChromatogram chromatogram;
  chromatogram.setNativeID("TIC");
  chromatogram.push_back(ChromatogramPeak(1.0, 2.0));
  run.addChromatogram(chromatogram);
  NEW_TMP_FILE_EXT(const std::string plain, ".mzML")
  MzMLFile().store(plain, run);
  std::string text;
  {
    std::ifstream in(plain, std::ios::binary);
    text.assign(std::istreambuf_iterator<char>(in), {});
  }
  const auto replaced = [&text](const std::string& what, const std::string& by)
  {
    std::string other = text;
    const size_t at = other.find(what);
    TEST_TRUE(at != std::string::npos)
    if (at != std::string::npos) { other.replace(at, what.size(), by); }
    return other;
  };
  const size_t middle = text.find("<binary>", text.size() / 3);
  std::string broken = text;
  broken.replace(text.find("</binary>", middle), 9, "</binarx>");
  // each with what the threads cannot do in pieces: they leave the file, and its errors, to MzMLFile
  const auto expect = [](const std::string& filename, const std::function<bool(const MSSpectrum&)>& keep)
  {
    PeakMap expected;
    MzMLFile file;
    file.getOptions().addMSLevel(2);
    file.load(filename, expected);
    auto& spectra = expected.getSpectra();
    if (keep) { spectra.erase(std::remove_if(spectra.begin(), spectra.end(), [&keep](const MSSpectrum& s) { return !keep(s); }), spectra.end()); }
    expected.sortSpectra(true);
    return expected;
  };
  const auto some = [](const MSSpectrum& spectrum) { return spectrum.size() % 3 != 0; };
  VerSETest::Cases cases;
  for (const auto& [name, content] : vector<pair<std::string, std::string>>{
         {"truncated before the XML declaration", "<"},
         {"invalid XML in the run header", replaced("<run ", "<run invalid= ")},
         {"plain", text},
         {"another number of spectra in the header", replaced("<spectrumList count=\"300\"", "<spectrumList count=\"299\"")},
         {"a comment with a tag", replaced("<spectrumList", "<!-- <spectrum > --><spectrumList")},
         {"cut within a spectrum", text.substr(0, middle + 100)},
         {"a wrong end tag", broken}})
  {
    NEW_TMP_FILE_EXT(const std::string filename, ".mzML")
    write(filename, content);
    for (const bool keep : {false, true})
    {
      PeakMap expected;
      const std::function<bool(const MSSpectrum&)> kept = keep ? std::function<bool(const MSSpectrum&)>(some) : nullptr;
      const std::string expected_error = thrown([&]() { expected = expect(filename, kept); });
      for (const int threads : {1, 2, 8})
      {
        const VerSETest::ScopedThreads scope(threads);
        PeakMap read;
        const std::string error = thrown([&]() { read = VerSEAlgorithm::loadSpectra(filename, kept); });
        const std::string title = name + (keep ? ", some of its spectra, " : ", ") + std::to_string(threads) + " thread(s)";
        cases.check(title + ": error", error, expected_error);
        cases.check(title + ": spectra", difference(read, expected, !keep), ""); // (the kept ones without the chromatograms)
      }
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] spectra that are not in the order of their retention times are put into it, equal ones as in the file))
{
  // from 4096 spectra per thread on in parts, which are then merged: 3 of them, 4, and 4 of different size
  VerSETest::Random random(44);
  PeakMap run;
  for (Size i = 0; i < 24000; ++i)
  {
    MSSpectrum spectrum;
    spectrum.setNativeID("scan=" + std::to_string(i));
    spectrum.setMSLevel(2);
    spectrum.setRT(double(random.below(3000)));
    Precursor precursor;
    precursor.setMZ(double(i)); // (the number in the file)
    precursor.setCharge(random.below(7) == 0 ? 3 : 2); // of charge 3: dropped
    spectrum.setPrecursors({precursor});
    spectrum.emplace_back(500.0, 1.0f);
    run.addSpectrum(spectrum);
  }
  NEW_TMP_FILE_EXT(const std::string filename, ".mzML")
  MzMLFile().store(filename, run);
  VerSETest::Cases cases;
  for (const Size n : {16383, 16384, 20000})
  {
    vector<pair<double, int>> expected; // RT, number
    double end = 0.0; // the number of the first spectrum too many
    for (const MSSpectrum& s : run)
    {
      if (s.getPrecursors()[0].getCharge() == 2 && expected.size() < n) { expected.emplace_back(s.getRT(), int(s.getPrecursors()[0].getMZ())); end = s.getPrecursors()[0].getMZ() + 1.0; }
    }
    std::stable_sort(expected.begin(), expected.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    for (const int threads : {1, 8})
    {
      const VerSETest::ScopedThreads scope(threads);
      const PeakMap read = VerSEAlgorithm::loadSpectra(filename, [end](const MSSpectrum& s) { return s.getPrecursors()[0].getCharge() == 2 && s.getPrecursors()[0].getMZ() < end; });
      vector<pair<double, int>> found;
      for (const MSSpectrum& s : read) { found.emplace_back(s.getRT(), int(s.getPrecursors()[0].getMZ())); }
      const std::string title = std::to_string(n) + " spectra, " + std::to_string(threads) + " thread(s)";
      cases.check(title + ": number", found.size(), n);
      cases.check(title + ": order", found == expected, true);
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] the peaks of the first, a middle and the last spectrum are put into the order of m/z, by several readers at a time))
{
  // Files hold the peaks in the order of m/z (the readers of mzML files sort them, and so does the writer of mzPeak files, but not every
  // program that writes some): here the predicate, which sees each spectrum before that, turns those of three spectra around
  std::atomic<int> turned{0};
  const auto turns = [&turned](const MSSpectrum& spectrum)
  {
    const double number = spectrum.getPrecursors()[0].getMZ();
    if (number == 1.0 || number == 151.0 || number == 300.0)
    {
      std::reverse(const_cast<MSSpectrum&>(spectrum).begin(), const_cast<MSSpectrum&>(spectrum).end());
      ++turned;
    }
    return true;
  };
  VerSETest::Cases cases;
  for (const bool in_order : {true, false}) // of the retention times
  {
    VerSETest::Random random(46);
    PeakMap run;
    for (Size i = 1; i <= 300; ++i)
    {
      MSSpectrum spectrum;
      spectrum.setMSLevel(2);
      spectrum.setNativeID("scan=" + std::to_string(i));
      spectrum.setRT(double(in_order ? i : 301 - i));
      Precursor precursor;
      precursor.setMZ(double(i));
      precursor.setCharge(2);
      spectrum.setPrecursors({precursor});
      double mz = 100.0;
      for (Size k = 20 + random.below(60); k > 0; --k) { spectrum.emplace_back(mz += 0.01 + double(random.below(1000)) / 100.0, float(k)); }
      run.addSpectrum(spectrum);
    }
    NEW_TMP_FILE_EXT(const std::string mzml, ".mzML")
    NEW_TMP_FILE_EXT(const std::string whole, ".mzML") // with a comment that keeps the threads from reading it in pieces
    MzMLFile().store(mzml, run);
    {
      std::ifstream in(mzml, std::ios::binary);
      std::string text(std::istreambuf_iterator<char>(in), {});
      write(whole, text.insert(text.find("<spectrumList"), "<!-- <spectrum > -->"));
    }
    vector<pair<std::string, std::string>> files{{"mzML", mzml}, {"mzML in one piece", whole}};
#ifdef WITH_MZPEAK
    NEW_TMP_FILE_EXT(const std::string mzpeak, ".mzpeak")
    MzPeakFile().store(mzpeak, run);
    files.emplace_back("mzPeak", mzpeak);
#endif
    for (const auto& [name, file] : files)
    {
      PeakMap expected;
      FileHandler().loadExperiment(file, expected, {FileTypes::MZML, FileTypes::MZPEAK});
      expected.sortSpectra(true);
      // The mzPeak reader sorts the peaks of a spectrum as it decodes them, before the predicate sees it: nothing sorts them after that
      const bool turning = name != "mzPeak";
      const std::function<bool(const MSSpectrum&)> keep = turning ? std::function<bool(const MSSpectrum&)>(turns) : [](const MSSpectrum&) { return true; };
      for (const int threads : {1, 2, 8})
      {
        turned = 0;
        vector<std::string> found(4);
        vector<OmpRootThread> readers;
        for (std::string& result : found)
        {
          readers.emplace_back([&result, &expected, &keep, &filename = file, threads]()
          {
            const VerSETest::ScopedThreads scope(threads);
            const std::string error = thrown([&]() { result = difference(VerSEAlgorithm::loadSpectra(filename, keep), expected, false); });
            if (!error.empty()) { result = error; }
          });
        }
        for (OmpRootThread& reader : readers) { reader.join(); }
        const std::string title = name + (in_order ? ", " : " in reverse, ") + std::to_string(threads) + " thread(s)";
        cases.check(title + ": turned around", turned.load(), turning ? 12 : 0);
        for (const std::string& result : found) { cases.check(title, result, ""); }
      }
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] a run as mzPeak file gives the spectra and hits of the mzML file))
{
#ifdef WITH_MZPEAK
  // (not the activation methods: MzPeakFile does not write them, and says so)
  PeakMap run;
  FileHandler().loadExperiment(OPENMS_GET_TEST_DATA_PATH("../../../topp/SimpleSearchEngine_1.mzML"), run);
  // and retention times and precursors with all of their digits
  VerSETest::Random random(45);
  for (Size i = 0; i < 100; ++i)
  {
    MSSpectrum spectrum = probe(SHARED, 3000.0 + double(random.below(800000)) / 1001.0);
    spectrum.setNativeID("scan=" + std::to_string(10000 + i));
    spectrum.getPrecursors()[0].setMZ(spectrum.getPrecursors()[0].getMZ() + double(random.below(1000)) / 7.0e7);
    spectrum.getPrecursors()[0].setCharge(i % 4 == 0 ? 0 : i % 4 == 1 ? 3 : 2); // (0: unknown)
    run.addSpectrum(spectrum);
  }
  NEW_TMP_FILE_EXT(const std::string mzml, ".mzML")
  NEW_TMP_FILE_EXT(const std::string mzpeak, ".mzpeak")
  FileHandler().storeExperiment(mzml, run, {FileTypes::MZML});
  FileHandler().loadExperiment(mzml, run, {FileTypes::MZML}); // (its text has 15 digits of them)
  MzPeakFile().store(mzpeak, run);
  const PeakMap a = VerSEAlgorithm::loadSpectra(mzml), b = VerSEAlgorithm::loadSpectra(mzpeak);
  TEST_TRUE(a.size() > 100)
  TEST_EQUAL(a.size(), b.size())
  VerSETest::Cases cases;
  for (Size i = 0; i < std::min(a.size(), b.size()); ++i)
  {
    const std::string name = "spectrum " + std::to_string(i);
    cases.check(name + ": native ID", b[i].getNativeID(), a[i].getNativeID());
    cases.check(name + ": RT", b[i].getRT(), a[i].getRT());
    cases.check(name + ": level", b[i].getMSLevel(), a[i].getMSLevel());
    cases.check(name + ": peaks", std::equal(a[i].begin(), a[i].end(), b[i].begin(), b[i].end()), true);
    cases.check(name + ": precursors", b[i].getPrecursors().size(), a[i].getPrecursors().size());
    if (a[i].getPrecursors().empty() || b[i].getPrecursors().empty()) { continue; }
    const Precursor &p = a[i].getPrecursors()[0], &q = b[i].getPrecursors()[0];
    cases.check(name + ": precursor m/z", q.getMZ(), p.getMZ());
    cases.check(name + ": charge", q.getCharge(), p.getCharge());
  }
  VerSEAlgorithm algo;
  configure(algo);
  vector<FASTAFile::FASTAEntry> db;
  FASTAFile().load(OPENMS_GET_TEST_DATA_PATH("../../../topp/SimpleSearchEngine_1.fasta"), db);
  db.push_back({"SHARED", "", SHARED});
  const auto result = algo.searchWithModificationAnalysis({mzml, mzpeak}, db, {}, "", false);
  TEST_EQUAL(result.per_file.size(), 2)
  const std::string expected = hits(result.per_file.at(0).peptide_ids);
  TEST_TRUE(std::count(expected.begin(), expected.end(), '\n') > 70)
  cases.check("hits", hits(result.per_file.at(1).peptide_ids) == expected, true);
  TEST_STRING_EQUAL(cases.failed, "")
#else
  NOT_TESTABLE // (a build without mzPeak)
#endif
}
END_SECTION

START_SECTION(([EXTRA] [open] a retention time in an mzPeak file is off by its last bit where minutes have too few digits for it))
{
#ifdef WITH_MZPEAK
  // The file has minutes. From 64 min on they are twice as far apart as before, the seconds only from 4096 s on (and so for 15/16 to all
  // of any power of 2). (Percolator's sample of the PSMs of several files does not depend on these bits: VerSEAlgorithm_test.)
  PeakMap run;
  VerSETest::Random random(46);
  for (Size i = 0; i < 400; ++i) { run.addSpectrum(probe(SHARED, (i < 200 ? 3840.0 : 4096.0) + double(random.below(256000)) / 1001.0)); }
  run.sortSpectra(false);
  NEW_TMP_FILE_EXT(const std::string mzpeak, ".mzpeak")
  MzPeakFile().store(mzpeak, run);
  const PeakMap read = VerSEAlgorithm::loadSpectra(mzpeak);
  TEST_EQUAL(read.size(), 400)
  ABORT_IF(read.size() != 400)
  Size other_bits = 0, far = 0, other_bits_later = 0;
  for (Size i = 0; i < 400; ++i)
  {
    const double rt = run[i].getRT(), found = read[i].getRT();
    (i < 200 ? other_bits : other_bits_later) += found != rt;
    far += found != rt && found != std::nextafter(rt, 0.0) && found != std::nextafter(rt, 1.0e9);
  }
  TEST_TRUE(other_bits > 50) // [open] 0 is right
  TEST_EQUAL(other_bits_later, 0)
  TEST_EQUAL(far, 0)
#else
  NOT_TESTABLE // (a build without mzPeak)
#endif
}
END_SECTION

START_SECTION(([EXTRA] a Bruker .d folder gives its MS2 spectra with their precursors and ion mobilities))
{
#ifdef WITH_OPENTIMS
  using namespace BrukerTimsTestData;
  // Three cycles of an MS1 frame and a frame with two precursors, each with a peak in two scans of its window. The windows are given out
  // of their order.
  const TempDir folder;
  const std::string d = makeSyntheticTdf(folder.getPath() + "/run.d", {{1, 0, '+', 0}, {2, 8, '+', 0}, {3, 0, '+', 0}, {4, 8, '+', 0}, {5, 0, '+', 0}, {6, 8, '+', 0}},
    {{1, {{150, 20000, 100}}}, {2, {{150, 20000, 100}, {450, 40000, 80}}}, {3, {{150, 20000, 100}}}, {4, {{150, 30000, 70}, {450, 50000, 60}}},
     {5, {{150, 20000, 100}}}, {6, {{150, 60000, 50}, {450, 70000, 40}}}});
  {
    SqliteConnector conn(d + "/analysis.tdf", SqliteConnector::SqlOpenMode::READWRITE);
    conn.executeStatement("CREATE TABLE Precursors (Id INTEGER PRIMARY KEY, LargestPeakMz REAL, AverageMz REAL, MonoisotopicMz REAL, "
                          "Charge INTEGER, ScanNumber REAL, Intensity REAL, Parent INTEGER);");
    conn.executeStatement("INSERT INTO Precursors VALUES (1, 500.25, 500.3, 500.25, 2, 150.0, 1000.0, 1), (2, 600.5, 600.6, 600.5, 3, 450.0, 1000.0, 1), "
                          "(3, 700.25, 700.3, 700.25, 2, 150.0, 1000.0, 3), (4, 800.5, 800.6, 800.5, 3, 450.0, 1000.0, 3), "
                          "(5, 900.25, 900.3, 900.25, 2, 150.0, 1000.0, 5), (6, 950.5, 950.6, 950.5, 4, 450.0, 1000.0, 5);");
    conn.executeStatement("CREATE TABLE PasefFrameMsMsInfo (Frame INTEGER NOT NULL, ScanNumBegin INTEGER NOT NULL, ScanNumEnd INTEGER NOT NULL, "
                          "IsolationMz REAL NOT NULL, IsolationWidth REAL NOT NULL, CollisionEnergy REAL NOT NULL, Precursor INTEGER, "
                          "PRIMARY KEY(Frame, ScanNumBegin)) WITHOUT ROWID;");
    conn.executeStatement("INSERT INTO PasefFrameMsMsInfo VALUES (6, 400, 501, 950.5, 3.0, 35.0, 6), (6, 100, 201, 900.25, 2.0, 30.0, 5), "
                          "(4, 400, 501, 800.5, 3.0, 35.0, 4), (4, 100, 201, 700.25, 2.0, 30.0, 3), (2, 400, 501, 600.5, 3.0, 35.0, 2), (2, 100, 201, 500.25, 2.0, 30.0, 1);");
  }
  PeakMap first;
  for (const int threads : {1, 8})
  {
    const VerSETest::ScopedThreads scope(threads);
    const PeakMap read = VerSEAlgorithm::loadSpectra(d);
    std::ostringstream text;
    for (const MSSpectrum& s : read)
    {
      text << 'L' << s.getMSLevel() << " RT " << s.getRT() << " m/z " << s.getPrecursors().at(0).getMZ() << " z " << s.getPrecursors()[0].getCharge() << " 1/K0 " << s.getDriftTime()
           << " peaks " << s.size() << " intensity " << (s.empty() ? 0.0f : s[0].getIntensity()) << "; ";
    }
    TEST_STRING_EQUAL(text.str(),
                      "L2 RT 2 m/z 500.25 z 2 1/K0 1.45 peaks 1 intensity 100; L2 RT 2 m/z 600.5 z 3 1/K0 1.15 peaks 1 intensity 80; "
                      "L2 RT 4 m/z 700.25 z 2 1/K0 1.45 peaks 1 intensity 70; L2 RT 4 m/z 800.5 z 3 1/K0 1.15 peaks 1 intensity 60; "
                      "L2 RT 6 m/z 900.25 z 2 1/K0 1.45 peaks 1 intensity 50; L2 RT 6 m/z 950.5 z 4 1/K0 1.15 peaks 1 intensity 40; ")
    if (threads == 1) { first = read; }
    TEST_STRING_EQUAL(difference(read, first), "")
  }
  TEST_EQUAL(VerSEAlgorithm::loadSpectra(d, [](const MSSpectrum& s) { return s.getPrecursors()[0].getCharge() == 2; }).size(), 3)
#else
  NOT_TESTABLE // (a build without the reader)
#endif
}
END_SECTION

START_SECTION(([EXTRA] an error of a file that is read in the background reaches the caller, and a read ends before what it uses))
{
  // Files of 4,000 spectra, so that one is still being read when the search of the file before, or of the database, has failed
  PeakMap run;
  for (Size i = 0; i < 4000; ++i) { run.addSpectrum(probe(i % 100 == 0 ? SHARED : "SAMPLEPEPTIDEK", double(i))); }
  NEW_TMP_FILE_EXT(const std::string good, ".mzML")
  NEW_TMP_FILE_EXT(const std::string cut, ".mzML")
  NEW_TMP_FILE_EXT(const std::string no_fasta, ".fasta")
  MzMLFile().store(good, run);
  {
    std::ifstream in(good, std::ios::binary);
    std::string text(std::istreambuf_iterator<char>(in), {});
    write(cut, text.substr(0, text.size() / 2));
  }
  write(no_fasta, "no header line\n");
  const std::string missing = good + ".missing.mzML";
  const vector<FASTAFile::FASTAEntry> db{{"P", "", SHARED}};
  VerSEAlgorithm algo;
  configure(algo);
  const auto search = [&](const vector<std::string>& files) { return algo.searchWithModificationAnalysis(files, db, {}, "", false); };
  VerSETest::Cases cases;
  for (const int threads : {1, 4, 8})
  {
    const VerSETest::ScopedThreads scope(threads);
    const std::string number = std::to_string(threads) + " thread(s): ";
    for (const auto& [name, files, file] : vector<tuple<std::string, vector<std::string>, std::string>>{
           {"second file missing", {good, missing}, missing}, {"second file cut", {good, cut}, cut}, {"a file after it", {good, cut, good, good}, cut}, {"first file cut", {cut, good}, cut}})
    {
      const std::string error = thrown([&, &files = files]() { search(files); });
      cases.check(number + name + ": the error names the file (" + error + ")", error.find(file) != std::string::npos, true);
    }
    const std::string error = thrown([&]() { algo.searchWithModificationAnalysis({good, good}, no_fasta, {}, "", false); });
    cases.check(number + "no FASTA file: the error names it (" + error + ")", error.find(no_fasta) != std::string::npos, true);
    // and the next search is as any other
    const auto result = search({good, good});
    for (const auto& file : result.per_file) { cases.check(number + "after the errors", std::count_if(file.peptide_ids.begin(), file.peptide_ids.end(), [](const PeptideIdentification& id) { return !id.getHits().empty(); }), 40); }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

END_TEST
