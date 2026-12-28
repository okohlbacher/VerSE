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

///////////////////////////////
#include <OpenMS/ANALYSIS/ID/FragmentIndex.h>
///////////////////////////////

#include <OpenMS/CHEMISTRY/AASequence.h>
#include <OpenMS/CHEMISTRY/TheoreticalSpectrumGenerator.h>
#include <OpenMS/CONCEPT/Constants.h>
#include <OpenMS/DATASTRUCTURES/ListUtils.h>
#include <OpenMS/KERNEL/MSExperiment.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

using namespace OpenMS;
using namespace std;

using Values = std::map<std::string, ParamValue>;
using Database = std::vector<FASTAFile::FASTAEntry>;

// The index on the CPU against references that are written here: a plain digestion, a scan of all fragments, std::sort

// An index without modifications but for those in @p values, with access to its tables
class Index : public FragmentIndex
{
public:
  explicit Index(const Values& values = {})
  {
    Param p = getParameters();
    p.setValue("modifications:fixed", vector<std::string>{});
    p.setValue("modifications:variable", vector<std::string>{});
    for (const auto& [name, value] : values) { p.setValue(name, value); }
    setParameters(p);
  }
  using FragmentIndex::Fragment;
  using FragmentIndex::fi_fragments_;
  using FragmentIndex::electron_fragments_;
  using FragmentIndex::bucket_min_mz_;
  using FragmentIndex::bucketsize_;
  using FragmentIndex::packed_entries_;
  using FragmentIndex::fragment_min_mz_;
  using FragmentIndex::fragment_max_mz_;
  using FragmentIndex::sortAndBucketFragments_;

  static bool same(const vector<Fragment>& a, const vector<Fragment>& b)
  {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const Fragment& x, const Fragment& y) { return x.peptide_idx_ == y.peptide_idx_ && x.fragment_mz_ == y.fragment_mz_; });
  }

  /// Whether @p fragments and @p minima are what std::sort gives: buckets in the order of the m/z, each in the order of the peptides
  static bool sorted(const vector<Fragment>& fragments, const vector<float>& minima, const size_t bucketsize)
  {
    vector<Fragment> expected = fragments;
    std::sort(expected.begin(), expected.end(), [](const Fragment& a, const Fragment& b) { return std::tie(a.fragment_mz_, a.peptide_idx_) < std::tie(b.fragment_mz_, b.peptide_idx_); });
    vector<float> expected_minima;
    for (size_t i = 0; i < expected.size(); i += bucketsize)
    {
      expected_minima.push_back(expected[i].fragment_mz_);
      std::sort(expected.begin() + i, expected.begin() + std::min(i + bucketsize, expected.size()),
                [](const Fragment& a, const Fragment& b) { return std::tie(a.peptide_idx_, a.fragment_mz_) < std::tie(b.peptide_idx_, b.fragment_mz_); });
    }
    return expected_minima == minima && same(expected, fragments);
  }

  /// All that build() makes: the peptides, the fragments, their buckets and the occurrences that peptide:deduplicate removed
  bool sameIndex(const Index& other) const
  {
    const auto removed = getRemovedOccurrences(), other_removed = other.getRemovedOccurrences();
    return std::equal(getPeptides().begin(), getPeptides().end(), other.getPeptides().begin(), other.getPeptides().end(), [](const Peptide& a, const Peptide& b)
             { return a.protein_idx == b.protein_idx && a.mod_bitmask_ == b.mod_bitmask_ && a.sequence_ == b.sequence_ && a.precursor_mz_ == b.precursor_mz_; })
           && same(fi_fragments_, other.fi_fragments_) && bucket_min_mz_ == other.bucket_min_mz_ && bucketsize_ == other.bucketsize_
           && std::equal(removed.begin(), removed.end(), other_removed.begin(), other_removed.end(), [](const RemovedOccurrence& a, const RemovedOccurrence& b)
             { return a.peptide_idx == b.peptide_idx && a.protein_idx == b.protein_idx && a.start == b.start; });
  }

  /// The spans of the peptides, "protein:first residue+length", in the order of the text
  std::string spans() const
  {
    vector<std::string> spans;
    for (const Peptide& peptide : getPeptides())
    {
      spans.push_back(std::to_string(peptide.protein_idx) + ":" + std::to_string(peptide.sequence_.first) + "+" + std::to_string(peptide.sequence_.second));
    }
    return joined(spans);
  }
  static std::string joined(vector<std::string> texts)
  {
    std::sort(texts.begin(), texts.end());
    std::string all;
    for (const std::string& text : texts) { all += (all.empty() ? "" : " ") + text; }
    return all;
  }

  /// The candidates of @p spectrum, best first: "peptidoform charge isotope-error matched-peaks"
  vector<std::string> candidates(const MSSpectrum& spectrum, const Database& db)
  {
    SpectrumMatchesTopN sms;
    querySpectrum(spectrum, db, sms);
    vector<std::string> lines;
    for (const SpectrumMatch& hit : sms.hits_)
    {
      const Peptide& peptide = getPeptides()[hit.peptide_idx_];
      const AASequence sequence = isPeptideMassMode() ? reconstructRealizedSubSequence(peptide, db, hit.realized_length_, hit.subset_bitmask_)
                                                      : reconstructModifiedSequence(peptide, db);
      lines.push_back(sequence.toString() + " " + std::to_string(hit.precursor_charge_) + " " + std::to_string(hit.isotope_error_) + " " + std::to_string(hit.num_matched_));
    }
    return lines;
  }
};

// The peptides of a tryptic digestion by their definition: a span has two ends at cleavage sites (full), one (semi) or any ends (none)
static std::string digested(const Database& db, const std::string& specificity, const int missed, const bool clip, const Size min_size, const Size max_size)
{
  vector<std::string> spans;
  for (Size p = 0; p < db.size(); ++p)
  {
    const std::string& s = db[p].sequence;
    const auto site = [&s](const Size i) { return i == 0 || i == s.size() || ((s[i - 1] == 'K' || s[i - 1] == 'R') && s[i] != 'P'); };
    for (Size first = 0; first < s.size(); ++first)
    {
      const bool starts = site(first) || (clip && first == 1 && s[0] == 'M');
      int inside = 0; // sites within the span
      for (Size end = first + 1; end <= s.size() && end - first <= max_size; ++end)
      {
        if (end - 1 > first && site(end - 1)) { ++inside; }
        if (end - first < min_size) { continue; }
        const int ends = int(starts) + int(site(end));
        if (specificity == "none" || (inside <= missed && ends >= (specificity == "full" ? 2 : 1)))
        {
          spans.push_back(std::to_string(p) + ":" + std::to_string(first) + "+" + std::to_string(end - first));
        }
      }
    }
  }
  return Index::joined(spans);
}

static float singlyCharged(const AASequence& peptide, const Size ions, const Residue::ResidueType type)
{
  const bool prefix = type == Residue::BIon || type == Residue::CIon;
  return float((prefix ? peptide.getPrefix(ions) : peptide.getSuffix(ions)).getMZ(1, type));
}

// Proteins for a search of peptides without specificity: random ones, and one with 14 to 32 modifiable residues in a row
static Database proteinsWithSites()
{
  Database db = VerSETest::proteins(4, 150, 23);
  std::string sites;
  for (const Size n : {14, 15, 16, 17, 32}) { sites += "GDE" + std::string(n, 'S') + "LAV"; }
  db.push_back({"SITES", "", sites});
  return db;
}
// Spectra of peptides of proteinsWithSites() with none, one and two phosphorylated residues
static MSExperiment spectraOf(const Database& db)
{
  VerSETest::Random random(24);
  MSExperiment spectra;
  const auto add = [&](const std::string& residues, const Size phospho)
  {
    AASequence peptide = AASequence::fromString(residues);
    Size left = phospho;
    for (Size i = 0; i < residues.size() && left > 0; i += 3) { if (residues[i] == 'S') { peptide.setModification(i, "Phospho"); --left; } }
    if (left == 0) { spectra.addSpectrum(VerSETest::probe(peptide, 2 + int(random.below(2)), random, 4, 30)); }
  };
  for (Size p = 0; p + 1 < db.size(); ++p)
  {
    for (Size first = 0; first + 25 < db[p].sequence.size(); first += 9) { for (const Size n : {0, 1, 2}) { add(db[p].sequence.substr(first, 8 + random.below(17)), n); } }
  }
  const std::string& sites = db.back().sequence;
  for (Size first = sites.find("GDE"); first != std::string::npos; first = sites.find("GDE", first + 1))
  {
    for (const Size n : {0, 1, 2}) { add(sites.substr(first, sites.find("LAV", first) + 3 - first), n); }
  }
  return spectra;
}
static const Values& withoutSpecificity()
{
  static const Values values{{"peptide:enzyme_specificity", "none"}, {"peptide:min_size", 8}, {"peptide:max_mass", 3500}, {"peptide:min_mass", 600},
    {"modifications:variable", vector<std::string>{"Phospho (S)"}}, {"scoring:max_candidates_per_spectrum", 1000000}, {"fragment:mass_tolerance", 20.0}};
  return values;
}
static Index indexWithoutSpecificity(const std::string& low_memory, const int max_size, const Values& more = {})
{
  Values values = more;
  values.insert({{"low_memory", low_memory}, {"peptide:max_size", max_size}});
  values.insert(withoutSpecificity().begin(), withoutSpecificity().end());
  return Index(values);
}

START_TEST(FragmentIndexBuild, "$Id$")

START_SECTION(([EXTRA] the peptides of an index are those of a plain digestion))
{
  Database db = VerSETest::proteins(20, 45, 21);
  for (Size p = 0; p < db.size(); p += 2) { db[p].sequence[0] = 'M'; }
  db[2].sequence.replace(0, 3, "MKA"); // a site right after the initial M, and after the first residue of the mature protein
  db[4].sequence.replace(0, 3, "MAK");
  VerSETest::Cases cases;
  for (const std::string specificity : {"full", "semi", "none"})
  {
    for (const int missed : {0, 1, 2})
    {
      for (const std::string clip : {"false", "true"})
      {
        Index index({{"peptide:enzyme_specificity", specificity}, {"peptide:missed_cleavages", missed}, {"peptide:clip_nterm_methionine", clip},
                     {"peptide:min_size", 3}, {"peptide:max_size", 25}, {"peptide:min_mass", 0}});
        index.build(db);
        const std::string expected = digested(db, specificity, missed, clip == "true", 3, 25);
        cases.check(specificity + ", " + std::to_string(missed) + " missed, clip " + clip, index.spans() == expected && !expected.empty(), true);
      }
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] cleavage sites at the ends of a protein, and the limits of length and mass, each at its value and one step outside))
{
  VerSETest::Cases cases;
  const auto spans = [](const std::string& protein, Values values)
  {
    values.insert({{"peptide:missed_cleavages", 0}, {"peptide:min_size", 1}, {"peptide:min_mass", 0}});
    Index index(values);
    index.build({{"P", "", protein}});
    return index.spans();
  };
  for (const auto& [protein, expected] : vector<pair<std::string, std::string>>{
         {"AAAAAAA", "0:0+7"}, {"KAAAAAA", "0:0+1 0:1+6"}, {"AAAAAAK", "0:0+7"}, {"AAKPAAA", "0:0+7"}, {"AARPAAA", "0:0+7"}, {"AAKRAAA", "0:0+3 0:3+1 0:4+3"},
         {"KKK", "0:0+1 0:1+1 0:2+1"}, {"K", "0:0+1"}, {"KP", "0:0+2"}, {"", ""}})
  {
    cases.check("protein " + protein, spans(protein, {}), expected);
  }
  const std::string lengths = "AAAAKCCCCCCKDDDDDDDK"; // 5, 7 and 8 residues
  for (const auto& [min_size, max_size, expected] : vector<tuple<int, int, std::string>>{
         {5, 8, "0:0+5 0:12+8 0:5+7"}, {6, 8, "0:12+8 0:5+7"}, {5, 7, "0:0+5 0:5+7"}, {7, 7, "0:5+7"}, {9, 9, ""}, {5, 0, "0:0+5 0:12+8 0:5+7"}, {21, 0, ""}})
  {
    cases.check("lengths " + std::to_string(min_size) + " to " + std::to_string(max_size), spans(lengths, {{"peptide:min_size", min_size}, {"peptide:max_size", max_size}}), expected);
  }
  const int mass = int(AASequence::fromString("SAMPLEPEPTIDEK").getMZ(1)); // (and a fraction)
  for (const auto& [min_mass, max_mass, expected] : vector<tuple<int, int, std::string>>{
         {mass, 9000, "0:0+14"}, {mass + 1, 9000, ""}, {0, mass + 1, "0:0+14"}, {0, mass, ""}, {mass, mass + 1, "0:0+14"}})
  {
    cases.check("masses " + std::to_string(min_mass) + " to " + std::to_string(max_mass), spans("SAMPLEPEPTIDEK", {{"peptide:min_mass", min_mass}, {"peptide:max_mass", max_mass}}), expected);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] variable modifications sit where their specificity says: at a residue, an end of a peptide or of a protein, or a residue at an end))
{
  const Database db{{"P", "", "QAMKQGGMKQGGM"}, {"Q", "", "NAGQKNAGQ"}};
  VerSETest::Cases cases;
  for (const auto& [name, expected] : vector<pair<std::string, std::string>>{
         {"Oxidation (M)", "QAM(Oxidation)K QGGM(Oxidation) QGGM(Oxidation)K"},
         {"Acetyl (N-term)", ".(Acetyl)NAGQ .(Acetyl)NAGQK .(Acetyl)QAMK .(Acetyl)QGGM .(Acetyl)QGGMK"},
         {"Acetyl (Protein N-term)", ".(Acetyl)NAGQK .(Acetyl)QAMK"},
         {"Gln->pyro-Glu (N-term Q)", ".(Gln->pyro-Glu)QAMK .(Gln->pyro-Glu)QGGM .(Gln->pyro-Glu)QGGMK"},
         {"Amidated (C-term)", "NAGQ.(Amidated) NAGQK.(Amidated) QAMK.(Amidated) QGGM.(Amidated) QGGMK.(Amidated)"},
         {"Amidated (Protein C-term)", "NAGQ.(Amidated) QGGM.(Amidated)"},
         {"Met->Hse (C-term M)", "QGGM.(Met->Hse)"},
         {"Dehydrated (Protein C-term Q)", "NAGQ.(Dehydrated)"}})
  {
    Index index({{"modifications:variable", vector<std::string>{name}}, {"peptide:missed_cleavages", 0}, {"peptide:min_size", 1}, {"peptide:min_mass", 0}});
    index.build(db);
    vector<std::string> modified;
    for (const FragmentIndex::Peptide& peptide : index.getPeptides())
    {
      if (peptide.mod_bitmask_ != 0) { modified.push_back(index.reconstructModifiedSequence(peptide, db).toString()); }
    }
    cases.check(name, Index::joined(modified), expected);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] peptidoforms of equal mass and score are kept in the order of the ids of their modifications, not of the parameter or of addresses))
{
  // GG and Dicarbamidomethyl have one composition. The order of the ids is not that in which the modifications are read.
  const Database db{{"P", "", "SAMPLEKPEPTIDER"}};
  const MSSpectrum spectrum = []()
  {
    VerSETest::Random random(1);
    return VerSETest::probe(AASequence::fromString("SAMPLEK(GG)PEPTIDER"), 2, random);
  }();
  const vector<std::string> variable{"GG (K)", "Dicarbamidomethyl (K)"};
  for (const vector<std::string>& names : {variable, vector<std::string>(variable.rbegin(), variable.rend())})
  {
    Index index({{"modifications:variable", names}, {"precursor:isotope_error_min", 0}});
    index.build(db);
    TEST_STRING_EQUAL(ListUtils::concatenate(index.candidates(spectrum, db), ", "), "SAMPLEK(Dicarbamidomethyl)PEPTIDER 2 0 24, SAMPLEK(GG)PEPTIDER 2 0 24")
    Index one_kept({{"modifications:variable", names}, {"precursor:isotope_error_min", 0}, {"scoring:max_candidates_per_spectrum", 1}});
    one_kept.build(db);
    TEST_STRING_EQUAL(ListUtils::concatenate(one_kept.candidates(spectrum, db), ", "), "SAMPLEK(Dicarbamidomethyl)PEPTIDER 2 0 24")
  }
}
END_SECTION

START_SECTION(([EXTRA] every build of a database gives the same peptides, fragments, buckets and removed occurrences, with any number of threads))
{
  // each protein three times: the occurrences that are removed are enough for the sorts of several threads, and some of those of one
  // peptide are on both sides of a border between the portions of the threads (whose sizes are powers of 2)
  Database db;
  for (int copy = 0; copy < 3; ++copy)
  {
    for (FASTAFile::FASTAEntry& entry : VerSETest::proteins(400, 400, 22)) { db.push_back(std::move(entry)); }
  }
  Values values{{"peptide:missed_cleavages", 2}, {"peptide:deduplicate", "false"}, {"modifications:variable", vector<std::string>{"Oxidation (M)"}}};
  Index all(values);
  all.build(db);
  values["peptide:deduplicate"] = "true";
  Index first(values);
  {
    const VerSETest::ScopedThreads one(1);
    first.build(db);
  }
  TEST_TRUE(first.getRemovedOccurrences().size() > 65536)
  TEST_TRUE(first.bucket_min_mz_.size() > 16)
  // each peptidoform once, and all others among the removed occurrences
  std::set<std::string> peptidoforms;
  for (const FragmentIndex::Peptide& p : first.getPeptides())
  {
    peptidoforms.insert(db[p.protein_idx].sequence.substr(p.sequence_.first, p.sequence_.second) + std::to_string(p.mod_bitmask_));
  }
  TEST_EQUAL(peptidoforms.size(), first.getPeptides().size())
  TEST_EQUAL(first.getPeptides().size() + first.getRemovedOccurrences().size(), all.getPeptides().size())
  VerSETest::Cases cases;
  for (int build = 0; build < 10; ++build)
  {
    const VerSETest::ScopedThreads threads(build == 0 ? 2 : 8);
    Index again(values);
    again.build(db);
    cases.check("build " + std::to_string(build), again.sameIndex(first), true);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] Peptide-mass mode: the candidates do not depend on how the entries are stored, nor on the number of modifiable residues))
{
  // Entries of peptides up to 255 residues are packed. Up to 256 and without a limit they are not: the same peptides here, by their mass.
  // An entry has 4 bits for the number of its modifiable residues, 15 for any more.
  const Database db = proteinsWithSites();
  const MSExperiment spectra = spectraOf(db);
  Index fragments = indexWithoutSpecificity("false", 255);
  fragments.build(db);
  vector<std::string> expected;
  Size modified = 0;
  for (const MSSpectrum& spectrum : spectra)
  {
    expected.push_back(Index::joined(fragments.candidates(spectrum, db)));
    if (expected.back().find("(Phospho)") != std::string::npos) { ++modified; }
  }
  TEST_TRUE(modified > 10)
  VerSETest::Cases cases;
  for (const int max_size : {255, 256, 0})
  {
    for (const int threads : {1, 8})
    {
      const VerSETest::ScopedThreads scope(threads);
      const std::string name = "up to " + std::to_string(max_size) + " residues, " + std::to_string(threads) + " thread(s)";
      Index masses = indexWithoutSpecificity("true", max_size);
      masses.build(db);
      cases.check(name + ": packed", masses.packed_entries_, max_size == 255);
      Size different = 0;
      for (Size i = 0; i < spectra.size(); ++i) { different += Index::joined(masses.candidates(spectra[i], db)) != expected[i]; }
      cases.check(name + ": spectra with other candidates", different, 0);
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] Peptide-mass mode: an index built for some spectra holds the entries that these reach, all of them in an open search))
{
  const Database db = proteinsWithSites();
  const MSExperiment spectra = spectraOf(db);
  MSExperiment some; // each 10th, with its peptide near the upper or the lower end of the precursor window (20 ppm)
  for (Size i = 0; i < spectra.size(); i += 10)
  {
    some.addSpectrum(spectra[i]);
    Precursor& precursor = some.getSpectra().back().getPrecursors()[0];
    precursor.setMZ(precursor.getMZ() * (1.0 + (i % 20 == 0 ? 19.0e-6 : -19.0e-6)));
  }
  const Values open{{"precursor:mass_tolerance_lower", 3.0}, {"precursor:mass_tolerance_upper", 90.0}, {"precursor:mass_tolerance_unit", "Da"}};
  VerSETest::Cases cases;
  for (const int max_size : {255, 256})
  {
    for (const bool is_open : {false, true})
    {
      const std::string name = std::string(is_open ? "open, " : "closed, ") + std::to_string(max_size) + " residues";
      Index all = indexWithoutSpecificity("true", max_size, is_open ? open : Values()), reached = indexWithoutSpecificity("true", max_size, is_open ? open : Values());
      all.build(db);
      reached.build(db, [&some](Size) { return &some; });
      cases.check(name + ": entries", is_open ? reached.getNumFragments() == all.getNumFragments() : reached.getNumFragments() < all.getNumFragments() / 2, true);
      Size different = 0, found = 0;
      for (const MSSpectrum& spectrum : some)
      {
        const vector<std::string> candidates = all.candidates(spectrum, db);
        found += candidates.size();
        different += reached.candidates(spectrum, db) != candidates;
      }
      cases.check(name + ": candidates", found > some.size() / 2, true);
      cases.check(name + ": spectra with other candidates", different, 0);
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] an index built for spectra that reach no peptide is empty, one for spectra without a precursor is whole))
{
  const Database db = proteinsWithSites();
  VerSETest::Random random(25);
  const MSSpectrum far = VerSETest::probe(AASequence::fromString("GGGGGGGK"), 2, random), other = VerSETest::probe(AASequence::fromString(db[0].sequence.substr(3, 12)), 2, random);
  MSSpectrum far_away = far, without = other;
  far_away.getPrecursors()[0].setMZ(1.0e5);
  without.setPrecursors({});
  VerSETest::Cases cases;
  for (const std::string low_memory : {"false", "true"})
  {
    Index whole = indexWithoutSpecificity(low_memory, 16);
    whole.build(db);
    cases.check("low_memory " + low_memory + ": found in the whole index", whole.candidates(other, db).empty(), false);
    for (const auto& [name, spectrum, entries] : vector<tuple<std::string, MSSpectrum, Size>>{{"out of reach", far_away, 0}, {"no precursor", without, whole.getNumFragments()}})
    {
      const std::string title = "low_memory " + low_memory + ", " + name;
      MSExperiment spectra;
      spectra.addSpectrum(spectrum);
      Index index = indexWithoutSpecificity(low_memory, 16);
      index.build(db, [&spectra](Size) { return &spectra; });
      cases.check(title + ": built", index.isBuild(), true);
      cases.check(title + ": fragments", index.getNumFragments(), entries);
      cases.check(title + ": own candidates", index.candidates(spectrum, db).size(), 0);
      // a spectrum that the index is not built for
      cases.check(title + ": candidates of another spectrum", index.candidates(other, db).size(), entries == 0 ? 0 : whole.candidates(other, db).size());
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] fragments in any order are sorted as those that build() delivers in m/z bins))
{
  // build() sorts bin by bin. The general way is for fragments in another order ...
  const Database db = VerSETest::proteins(300, 400, 26);
  Index index({{"peptide:missed_cleavages", 2}});
  index.build(db);
  TEST_TRUE(index.fi_fragments_.size() > 300000)
  TEST_EQUAL(Index::sorted(index.fi_fragments_, index.bucket_min_mz_, index.bucketsize_), true)
  VerSETest::Random random(27);
  vector<Index::Fragment> shuffled = index.fi_fragments_;
  for (Size i = shuffled.size(); i > 1; --i) { std::swap(shuffled[i - 1], shuffled[random.below(i)]); }
  for (const int threads : {1, 8})
  {
    const VerSETest::ScopedThreads scope(threads);
    vector<Index::Fragment> fragments = shuffled;
    vector<float> minima;
    index.sortAndBucketFragments_(fragments, minima, threads);
    TEST_TRUE(minima == index.bucket_min_mz_)
    TEST_TRUE(Index::same(fragments, index.fi_fragments_))
  }

  // ... which build() has with an m/z range of more than 16 powers of 2: the last bin holds all that is above
  Database long_peptide = VerSETest::proteins(1, 1500, 28);
  long_peptide.push_back({"SHORT", "", "SAMPLEPEPTIDE"});
  Index wide({{"enzyme", "no cleavage"}, {"peptide:max_size", 0}, {"peptide:max_mass", 1000000}, {"fragment:min_mz", 0}, {"fragment:max_mz", 1000000}});
  wide.build(long_peptide);
  TEST_EQUAL(wide.getPeptides().size(), 2)
  TEST_TRUE(std::count_if(wide.fi_fragments_.begin(), wide.fi_fragments_.end(), [](const Index::Fragment& f) { return f.fragment_mz_ > 65536.0f; }) > 1000)
  TEST_EQUAL(Index::sorted(wide.fi_fragments_, wide.bucket_min_mz_, wide.bucketsize_), true)
}
END_SECTION

START_SECTION(([EXTRA] the size estimated for a database, or a part of it, is that of the index))
{
  // From a part of the sequences (those of about 250,000 residues), which std::hash picks: other ones on other platforms. Not an
  // upper bound.
  const Database db = VerSETest::proteins(1400, 400, 29);
  Database twice = db;
  twice.insert(twice.end(), db.begin(), db.end());
  VerSETest::Cases cases;
  for (const auto& [name, proteins, values] : vector<tuple<std::string, const Database*, Values>>{
         {"phospho", &db, {{"modifications:variable", vector<std::string>{"Phospho (S)", "Phospho (T)", "Phospho (Y)"}}}},
         {"each protein twice", &twice, {{"peptide:deduplicate", "true"}, {"modifications:variable", vector<std::string>{"Oxidation (M)"}}}},
         {"semi-specific", &db, {{"peptide:enzyme_specificity", "semi"}, {"peptide:missed_cleavages", 0}, {"peptide:max_size", 9}}},
         {"without specificity", &db, {{"peptide:enzyme_specificity", "none"}, {"peptide:min_size", 9}, {"peptide:max_size", 9}}}})
  {
    for (const Size first : {Size(0), proteins->size() / 4})
    {
      Index index(values);
      const Size last = first == 0 ? proteins->size() : first + 900;
      const VerSEResources::SearchSize size = index.estimateSize(*proteins, first, last);
      index.build(Database(proteins->begin() + first, proteins->begin() + last));
      const std::string part = name + (first == 0 ? "" : ", a part");
      cases.check(part + ": residues", size.residues, (last - first) * 400);
      for (const auto& [what, ratio] : {pair<std::string, double>{"peptides", double(size.peptides) / double(index.getPeptides().size())},
                                        {"fragments", double(size.fragments) / double(index.getNumFragments())}})
      {
        if (!(ratio > 0.9 && ratio < 1.1)) { cases.check(part + ": estimated " + what + " by those of the index", ratio, 1.0); }
      }
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] the candidates of a spectrum are those of a scan of all theoretical ions))
{
  // ... of the peptides in its precursor windows: each pair of a peak and an ion within the tolerance counts. The windows, from a few
  // peptides to a third of the index, begin and end anywhere in the buckets. With and without c and z+1 ions.
  const Database db = VerSETest::proteins(120, 300, 30);
  VerSETest::Random random(31);
  VerSETest::Cases cases;
  for (const double tolerance : {0.02, 0.9, 400.0}) // Da: the last one of an open search
  {
    Index index({{"peptide:missed_cleavages", 2}, {"precursor:mass_tolerance_lower", tolerance}, {"precursor:mass_tolerance_upper", tolerance}, {"precursor:mass_tolerance_unit", "Da"},
                 {"fragment:mass_tolerance", 0.02}, {"fragment:mass_tolerance_unit", "Da"}, {"fragment:min_matched_ions", 1}, {"ions:electron_ions", "true"},
                 {"scoring:max_candidates_per_spectrum", 1000000}});
    index.build(db);
    TEST_TRUE(index.bucket_min_mz_.size() > 10)
    vector<AASequence> sequences;
    for (const FragmentIndex::Peptide& peptide : index.getPeptides()) { sequences.push_back(index.reconstructModifiedSequence(peptide, db)); }
    TheoreticalSpectrumGenerator electron_ions;
    Param p = electron_ions.getParameters();
    p.setValue("add_b_ions", "false");
    p.setValue("add_y_ions", "false");
    p.setValue("add_c_ions", "true");
    p.setValue("add_zp1_ions", "true");
    electron_ions.setParameters(p);

    Size compared = 0;
    for (Size query = 0; query < (tolerance > 1.0 ? 6 : 60); ++query)
    {
      // the first and the last peptide of the index, and others
      const AASequence& target = sequences[query == 0 ? 0 : query == 1 ? sequences.size() - 1 : random.below(sequences.size())];
      const int charge = 2 + int(random.below(2));
      MSSpectrum spectrum = VerSETest::probe(target, charge, random, 3, 60);
      PeakSpectrum electron_peaks;
      electron_ions.getSpectrum(electron_peaks, target, 1, 1);
      for (Size i = 0; i < electron_peaks.size(); i += 2) { spectrum.push_back(electron_peaks[i]); }
      spectrum.sortByPosition();
      for (const bool with_electron_ions : {false, true})
      {
        std::map<pair<Size, int>, UInt32> expected; // {peptide, isotope error}: matches
        const float mass = float(spectrum.getPrecursors()[0].getMZ()) * float(charge) - float((charge - 1) * Constants::PROTON_MASS_U);
        for (int isotope = tolerance > 1.0 ? 0 : -2; isotope <= 0; ++isotope)
        {
          const float centre = mass + float(isotope) * float(Constants::C13C12_MASSDIFF_U);
          for (Size i = 0; i < sequences.size(); ++i)
          {
            const float mh = index.getPeptides()[i].precursor_mz_;
            if (!(mh >= centre - float(tolerance) && mh <= centre + float(tolerance))) { continue; }
            UInt32 matches = 0;
            const auto count = [&](const Residue::ResidueType type)
            {
              for (Size k = 3; k < sequences[i].size(); ++k) // (fragment:min_ion_index 2)
              {
                const float mz = singlyCharged(sequences[i], k, type);
                if (mz < 150.0f || mz > 2000.0f) { continue; }
                for (const Peak1D& peak : spectrum)
                {
                  for (int z = 1; z <= 2; ++z)
                  {
                    const float neutral = float(peak.getMZ() * float(z) - (z - 1) * Constants::PROTON_MASS_U);
                    matches += mz >= neutral - 0.02f && mz <= neutral + 0.02f;
                  }
                }
              }
            };
            count(Residue::BIon);
            count(Residue::YIon);
            if (with_electron_ions)
            {
              count(Residue::CIon);
              count(Residue::Zp1Ion);
            }
            if (matches > 0) { expected[{i, isotope}] = matches; }
          }
        }
        FragmentIndex::SpectrumMatchesTopN sms;
        index.querySpectrum(spectrum, db, sms, with_electron_ions);
        std::map<pair<Size, int>, UInt32> found;
        for (const FragmentIndex::SpectrumMatch& hit : sms.hits_) { found[{hit.peptide_idx_, hit.isotope_error_}] = hit.num_matched_; }
        cases.check(std::to_string(tolerance) + " Da, spectrum " + std::to_string(query) + (with_electron_ions ? ", c and z+1" : ""), found == expected && found.size() == sms.hits_.size(), true);
        compared += expected.size();
      }
    }
    TEST_TRUE(compared > (tolerance > 1.0 ? 1000 : 150))
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] query() with a range of peptides at every place gives the fragments of a scan of the index))
{
  const Database db = VerSETest::proteins(6, 300, 32);
  Index index({{"fragment:mass_tolerance", 0.5}, {"fragment:mass_tolerance_unit", "Da"}, {"peptide:min_size", 5}});
  index.build(db);
  const Size n = index.getPeptides().size();
  TEST_TRUE(n > 100)
  Size found = 0, different = 0;
  for (Size peak = 0; peak < 40; ++peak)
  {
    const Peak1D at(index.fi_fragments_[peak * index.fi_fragments_.size() / 40].fragment_mz_, 1.0f);
    const float mz = float(at.getMZ());
    vector<Size> matches(n, 0);
    for (const Index::Fragment& f : index.fi_fragments_) { matches[f.peptide_idx_] += f.fragment_mz_ >= mz - 0.5f && f.fragment_mz_ <= mz + 0.5f; }
    for (Size first = 0; first < n; ++first)
    {
      for (const Size last : {first, first + 1, first + 7, n})
      {
        if (last > n) { continue; }
        vector<Size> hits(n, 0);
        for (const FragmentIndex::Hit& hit : index.query(at, {first, last}, 1)) { ++hits[hit.peptide_idx]; ++found; }
        for (Size i = 0; i < n; ++i) { different += hits[i] != (i >= first && i < last ? matches[i] : 0); }
      }
    }
  }
  TEST_TRUE(found > 10000)
  TEST_EQUAL(different, 0)
}
END_SECTION

START_SECTION(([EXTRA] an index without proteins, peptides or fragments, and one of a single peptide or fragment))
{
  VerSETest::Random random(33);
  const AASequence peptide = AASequence::fromString("SAMPLEPEPTIDEK");
  const MSSpectrum spectrum = VerSETest::probe(peptide, 2, random);
  const Database one{{"P", "", "SAMPLEPEPTIDEK"}};
  const int y4 = int(peptide.getSuffix(4).getMZ(1, Residue::YIon)); // (no other ion within 1 Th of it)
  VerSETest::Cases cases;
  for (const std::string low_memory : {"false", "true"})
  {
    for (const auto& [name, db, more, peptides, matched] : vector<tuple<std::string, Database, Values, Size, std::string>>{
           {"no protein", {}, {}, 0, ""},
           {"an empty protein", {{"P", "", ""}}, {}, 0, ""},
           {"no peptide long enough", {{"P", "", "SAMPLE"}}, {}, 0, ""},
           {"no peptide of the mass", one, {{"peptide:min_mass", 5000}}, 0, ""},
           {"no peptide with the motif", one, {{"peptide:motif", "W"}}, 0, ""},
           {"one peptide", one, {}, 1, "22"},
           {"one fragment", one, {{"fragment:min_mz", y4}, {"fragment:max_mz", y4 + 1}}, 1, "1"},
           {"no fragment: an m/z range of nothing", one, {{"fragment:min_mz", 500}, {"fragment:max_mz", 500}}, 1, ""},
           {"no fragment: ions from the length of the peptide on", one, {{"fragment:min_ion_index", 13}}, 1, ""},
           {"the longest ion of each series", one, {{"fragment:min_ion_index", 12}}, 1, "2"}})
    {
      if (low_memory == "true" && name == "no peptide with the motif") { continue; } // (a mother peptide stays, its prefixes are dropped)
      Values values = more;
      values.insert({{"fragment:min_matched_ions", 1}, {"fragment:max_charge", 1}, {"precursor:isotope_error_min", 0}, {"peptide:min_size", 14}});
      if (low_memory == "true") { values.insert({{"low_memory", low_memory}, {"peptide:enzyme_specificity", "none"}}); }
      std::ostringstream warnings;
      getGlobalLogWarn().insert(warnings);
      Index index(values);
      index.build(db);
      const vector<std::string> candidates = index.candidates(spectrum, db);
      getGlobalLogWarn().remove(warnings);
      const std::string title = name + (low_memory == "true" ? ", low_memory" : "");
      cases.check(title + ": built", index.isBuild(), true);
      cases.check(title + ": peptides", index.getPeptides().size(), peptides);
      cases.check(title + ": candidates", ListUtils::concatenate(candidates, ", "), matched.empty() ? "" : "SAMPLEPEPTIDEK 2 0 " + matched);
      cases.check(title + ": warnings", warnings.str(), "");
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] a fragment at fragment:min_mz or fragment:max_mz is indexed, one a step outside is not))
{
  const AASequence peptide = AASequence::fromString("SAMPLEPEPTIDEK");
  vector<float> ions;
  for (Size k = 3; k < peptide.size(); ++k) { ions.push_back(singlyCharged(peptide, k, Residue::BIon)); ions.push_back(singlyCharged(peptide, k, Residue::YIon)); }
  std::sort(ions.begin(), ions.end());
  const auto indexed = [](const float min_mz, const float max_mz)
  {
    Index index;
    index.fragment_min_mz_ = min_mz; // (the parameters are whole numbers)
    index.fragment_max_mz_ = max_mz;
    index.build({{"P", "", "SAMPLEPEPTIDEK"}});
    vector<float> mzs;
    for (const Index::Fragment& f : index.fi_fragments_) { mzs.push_back(f.fragment_mz_); }
    std::sort(mzs.begin(), mzs.end());
    return mzs;
  };
  const float infinity = std::numeric_limits<float>::infinity();
  for (const Size i : {Size(0), Size(9), ions.size() - 1})
  {
    TEST_TRUE(indexed(ions[i], 5000.0f) == vector<float>(ions.begin() + i, ions.end()))
    TEST_TRUE(indexed(std::nextafter(ions[i], infinity), 5000.0f) == vector<float>(ions.begin() + i + 1, ions.end()))
    TEST_TRUE(indexed(0.0f, ions[i]) == vector<float>(ions.begin(), ions.begin() + i + 1))
    TEST_TRUE(indexed(0.0f, std::nextafter(ions[i], 0.0f)) == vector<float>(ions.begin(), ions.begin() + i))
    TEST_TRUE(indexed(ions[i], ions[i]) == vector<float>{ions[i]})
  }
}
END_SECTION

END_TEST
