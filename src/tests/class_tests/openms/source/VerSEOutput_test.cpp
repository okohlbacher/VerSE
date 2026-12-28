// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer: Oliver Kohlbacher $
// $Authors: Oliver Kohlbacher $
// --------------------------------------------------------------------------

#include <OpenMS/CONCEPT/ClassTest.h>
#include <OpenMS/test_config.h>
#include <OpenMS/VerSESearches.h>

///////////////////////////
#include <OpenMS/ANALYSIS/ID/VERSE/VerSEAlgorithm.h>
///////////////////////////

#include <OpenMS/CONCEPT/Constants.h>
#include <OpenMS/DATASTRUCTURES/StringUtils.h>
#include <OpenMS/FORMAT/IdXMLFile.h>

#include <clocale>
#include <fstream>
#include <iterator>
#include <locale>
#include <set>
#include <string>
#include <vector>

using namespace OpenMS;
using namespace OpenMS::VerSETest;
using namespace std;

// What VerSE writes is what is read back from its idXML files

static std::string bytes(const std::string& file)
{
  std::ifstream in(file, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

struct Identifications
{
  vector<ProteinIdentification> proteins;
  PeptideIdentificationList psms;
};

static Identifications load(const std::string& file)
{
  Identifications ids;
  IdXMLFile().load(file, ids.proteins, ids.psms);
  return ids;
}

// One PSM of a protein
static Identifications one(const std::string& accession)
{
  Identifications ids;
  ProteinIdentification run;
  run.setIdentifier("run");
  run.setDateTime(DateTime::fromString("2020-01-02T03:04:05", "yyyy-MM-ddThh:mm:ss"));
  run.insertHit(ProteinHit(0.0, 1, accession, ""));
  ids.proteins = {run};
  PeptideHit hit(1234.5678, 1, 2, AASequence::fromString("PEPTIDEK"));
  hit.setPeptideEvidences({PeptideEvidence(accession, 3, 10, 'K', 'A')});
  PeptideIdentification psm;
  psm.setIdentifier("run");
  psm.setRT(1000.25);
  psm.setMZ(500.125);
  psm.setHits({hit});
  ids.psms.push_back(psm);
  return ids;
}

START_TEST(VerSEOutput, "$Id$")

START_SECTION(([EXTRA] every value that a search annotates comes back from its idXML file with its name and type))
{
  const vector<FASTAFile::FASTAEntry> db = proteins(20, 120, 21);
  PeakMap spectra = run(Peptides(db), 30, 6, 1);
  VerSEAlgorithm algo;
  configure(algo, {{"annotate:PSM", vector<std::string>{"ALL"}}, {"annotate:ion_prior_min_psms", 1}, {"annotate:ion_prior_train_fdr", 1.0}, {"report:top_hits", 3}});
  Identifications found;
  algo.search(spectra, db, found.proteins, found.psms);
  std::string first, second;
  NEW_TMP_FILE_EXT(first, "_1.idXML")
  NEW_TMP_FILE_EXT(second, "_2.idXML")
  IdXMLFile().store(first, found.proteins, found.psms);
  Identifications read = load(first);
  ABORT_IF(read.proteins.size() != 1)
  ProteinIdentification::SearchParameters parameters = read.proteins[0].getSearchParameters();
  parameters.removeMetaValue("EnzymeTermSpecificity"); // (see the next section)
  read.proteins[0].setSearchParameters(parameters);
  IdXMLFile().store(second, read.proteins, read.psms);
  TEST_TRUE(bytes(first) == bytes(second))

  ABORT_IF(read.psms.size() != found.psms.size() || found.psms.empty())
  Cases cases;
  std::set<std::string> names;
  const auto compare = [&](const std::string& where, const MetaInfoInterface& written, const MetaInfoInterface& loaded)
  {
    vector<std::string> keys, loaded_keys;
    written.getKeys(keys);
    loaded.getKeys(loaded_keys);
    cases.check(where + " number", loaded_keys.size(), keys.size());
    for (const std::string& key : keys)
    {
      names.insert(key);
      const DataValue &w = written.getMetaValue(key), &l = loaded.getMetaValue(key);
      cases.check(where + " type of " + key, int(l.valueType()), int(w.valueType()));
      cases.check(where + " " + key, l.toString(), w.toString());
    }
  };
  for (Size i = 0; i < found.psms.size(); ++i)
  {
    const std::string where = "PSM " + std::to_string(i);
    compare(where, found.psms[i], read.psms[i]);
    ABORT_IF(read.psms[i].getHits().size() != found.psms[i].getHits().size())
    for (Size h = 0; h < found.psms[i].getHits().size(); ++h) { compare(where + " hit " + std::to_string(h), found.psms[i].getHits()[h], read.psms[i].getHits()[h]); }
  }
  compare("parameters", found.proteins[0].getSearchParameters(), read.proteins[0].getSearchParameters());
  TEST_STRING_EQUAL(cases.failed, "")
  for (const std::string& name : {Constants::UserParam::FRAGMENT_ERROR_MEDIAN_PPM_USERPARAM, Constants::UserParam::PRECURSOR_ERROR_PPM_USERPARAM,
                                  Constants::UserParam::MATCHED_PREFIX_IONS_FRACTION, Constants::UserParam::MATCHED_SUFFIX_IONS_FRACTION, Constants::UserParam::ION_PRIOR_LLR})
  {
    TEST_EQUAL(names.count(name), 1)
  }
}
END_SECTION

START_SECTION(([EXTRA] [open] the specificity of the enzyme is written twice when a file is read and stored again))
{
  Identifications ids = one("P");
  ProteinIdentification::SearchParameters parameters;
  parameters.enzyme_term_specificity = EnzymaticDigestion::SPEC_SEMI;
  ids.proteins[0].setSearchParameters(parameters);
  std::string file;
  NEW_TMP_FILE_EXT(file, ".idXML")
  std::string found; // (the reader leaves it in the meta values too)
  for (int i = 0; i < 3; ++i)
  {
    IdXMLFile().store(file, ids.proteins, ids.psms);
    const std::string text = bytes(file);
    Size n = 0;
    for (size_t at = text.find("EnzymeTermSpecificity"); at != std::string::npos; at = text.find("EnzymeTermSpecificity", at + 1)) { ++n; }
    found += std::to_string(n);
    ids = load(file);
    TEST_EQUAL(ids.proteins[0].getSearchParameters().enzyme_term_specificity, EnzymaticDigestion::SPEC_SEMI)
  }
  TEST_STRING_EQUAL(found, "122")
}
END_SECTION

START_SECTION(([EXTRA] texts with special characters come back as they were, and a decimal comma of the locale changes nothing))
{
  struct Case { std::string name, text, written, read; };
  const auto same = [](const std::string& name, const std::string& text, const std::string& written) { return Case{name, text, written, text}; };
  const vector<Case> table = {
    same("and", "a & b", "a &amp; b"), same("tags", "<x>", "&lt;x&gt;"), same("quote", "\"q\"", "&quot;q&quot;"), same("apostrophe", "5'", "5&apos;"),
    same("escaped", "&amp;", "&amp;amp;"), same("end of data", "]]>", "]]&gt;"), same("comma", "a,b", "a,b"), same("umlaut", "Gr\xC3\xB6\xC3\x9F" "e", "Gr\xC3\xB6\xC3\x9F" "e"),
    same("four bytes", "\xF0\x9F\xA7\xAC", "\xF0\x9F\xA7\xAC"), same("spaces", "  a  b ", "  a  b "),
    {"tab", "a\tb", "a\tb", "a b"}, {"line break", "a\nb", "a\nb", "a b"}}; // (white space in an attribute is a space for a reader of XML)
  Cases cases;
  std::string file;
  NEW_TMP_FILE_EXT(file, ".idXML")
  for (const Case& test : table)
  {
    std::string accession = "P" + test.text; // (white space is no part of an accession)
    StringUtils::removeWhitespaces(accession);
    Identifications ids = one(accession);
    ids.psms[0].getHits()[0].setMetaValue("text", test.text);
    ids.psms[0].getHits()[0].setMetaValue("list", StringList{test.text, "x"});
    IdXMLFile().store(file, ids.proteins, ids.psms);
    std::string written = bytes(file);
    std::erase(written, '\r'); // (Windows ends the lines of a file with \r\n)
    cases.check(test.name + " written", written.find("name=\"text\" value=\"" + test.written + "\"") != std::string::npos, true);
    const Identifications read = load(file);
    const PeptideHit& hit = read.psms[0].getHits()[0];
    cases.check(test.name, hit.getMetaValue("text").toString(), test.read);
    cases.check(test.name + " in a list", hit.getMetaValue("list").toStringList()[0], test.read);
    cases.check(test.name + " in an accession", hit.getPeptideEvidences()[0].getProteinAccession(), accession);
    cases.check(test.name + " in a protein", read.proteins[0].getHits()[0].getAccession(), accession);
  }
  TEST_STRING_EQUAL(cases.failed, "")

  Identifications ids = one("P");
  ids.psms[0].getHits()[0].setMetaValue("number", 1234567.875);
  ids.psms[0].getHits()[0].setMetaValue("numbers", DoubleList{0.5, 12345.25});
  IdXMLFile().store(file, ids.proteins, ids.psms);
  const std::string plain = bytes(file);
  struct Comma : std::numpunct<char>
  {
    char do_decimal_point() const override { return ','; }
    char do_thousands_sep() const override { return '.'; }
    std::string do_grouping() const override { return "\3"; }
  };
  const std::locale before = std::locale::global(std::locale(std::locale(), new Comma));
  for (const char* name : {"de_DE.UTF-8", "de_DE.utf8", "German"}) { if (std::setlocale(LC_NUMERIC, name) != nullptr) { break; } } // (if installed)
  IdXMLFile().store(file, ids.proteins, ids.psms);
  const Identifications read = load(file);
  std::setlocale(LC_NUMERIC, "C");
  std::locale::global(before);
  TEST_TRUE(bytes(file) == plain)
  const Identifications again = load(file); // (the reader makes up the identifiers of the runs)
  TEST_TRUE(text(read.proteins, read.psms) == text(again.proteins, again.psms))
  TEST_EQUAL(double(read.psms[0].getHits()[0].getMetaValue("number")), 1234567.875)
  TEST_EQUAL(read.psms[0].getHits()[0].getScore(), 1234.5678)
  TEST_EQUAL(read.psms[0].getRT(), 1000.25)
}
END_SECTION

START_SECTION(([EXTRA] a run without a protein identification is kept, also after another one))
{
  // (a file of VerSE always has the element)
  Identifications two = one("P");
  ProteinIdentification empty;
  empty.setIdentifier("empty");
  empty.setDateTime(two.proteins[0].getDateTime());
  two.proteins.push_back(empty);
  std::string file;
  NEW_TMP_FILE_EXT(file, ".idXML")
  IdXMLFile().store(file, two.proteins, two.psms);
  TEST_EQUAL(load(file).proteins.size(), 2)

  const std::string head = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<IdXML version=\"1.5\">\n"
                           "<SearchParameters id=\"SP_0\" db=\"\" db_version=\"\" taxonomy=\"\" mass_type=\"monoisotopic\" charges=\"\" enzyme=\"trypsin\" missed_cleavages=\"0\" "
                           "precursor_peak_tolerance=\"0\" peak_mass_tolerance=\"0\"/>\n";
  const auto run = [](const std::string& engine) { return "<IdentificationRun date=\"2020-01-02T03:04:05\" search_engine=\"" + engine + "\" search_engine_version=\"1\" search_parameters_ref=\"SP_0\"/>\n"; };
  const auto engines = [&](const std::string& runs)
  {
    { std::ofstream(file) << head << runs << "</IdXML>\n"; }
    std::string names;
    for (const ProteinIdentification& id : load(file).proteins) { names += id.getSearchEngine() + " "; }
    return names;
  };
  TEST_STRING_EQUAL(engines(run("A")), "A ")
  TEST_STRING_EQUAL(engines(run("A") + run("B")), "A B ")
}
END_SECTION

/////////////////////////////////////////////////////////////
END_TEST
