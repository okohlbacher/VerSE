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

///////////////////////////////
#include <OpenMS/ANALYSIS/ID/FragmentIndex.h>
///////////////////////////////

using namespace OpenMS;
using namespace OpenMS::VerSETest;
using namespace std;

// The queries of FragmentIndex in detail: windows, borders, the order of the hits, bad peaks, the guards, the peptide-mass mode.
// (Whole settings: VerSESearchMatrix_test)

using Hits = SearchIndex::Hits;

static string text(const Hits& hits)
{
  ostringstream s;
  for (const auto& [peptide, matches, isotope, charge] : hits) { s << peptide << ':' << matches << ':' << isotope << ':' << charge << ' '; }
  return s.str();
}

// Few settings for hits that can be told by hand: unmodified peptides, all b and y ions, one match is enough
static const Settings simple{{"modifications:fixed", Names{}}, {"modifications:variable", Names{}}, {"peptide:missed_cleavages", 0}, {"fragment:min_ion_index", 0},
                             {"fragment:min_matched_ions", 1}, {"fragment:max_charge", 1}, {"fragment:mass_tolerance", 0.02}, {"fragment:mass_tolerance_unit", "Da"},
                             {"precursor:min_charge", 1}, {"precursor:max_charge", 3}, {"precursor:isotope_error_min", 0}, {"precursor:isotope_error_max", 0},
                             {"precursor:mass_tolerance_lower", 0.5}, {"precursor:mass_tolerance_upper", 0.5}, {"precursor:mass_tolerance_unit", "Da"}};

// The mode that indexes the masses of the peptides ('low_memory', only without an enzyme)
static const Settings peptide_masses{{"peptide:enzyme_specificity", "none"}, {"low_memory", "true"}};

// The spectrum of all fragments of @p peptide
static MSSpectrum ownSpectrum(SearchIndex& index, const size_t peptide, const int charge = 1)
{
  const vector<float> mz = index.fragmentsOf(peptide);
  return peaksOf({mz.begin(), mz.end()}, index.getPeptides().at(peptide).precursor_mz_, charge);
}

START_TEST(FragmentIndexQuery, "$Id$")

const Database random_db = proteins(100, 60, 21);

START_SECTION((the order of the hits: matches, size of the isotope error, its sign, charge, peptide))
{
  // Hits given to a query that finds none itself come back ordered and cut
  const auto ordered = [](const Hits& hits, const int most, const int least)
  {
    SearchIndex index(with(simple, {{"scoring:max_candidates_per_spectrum", most}, {"fragment:min_matched_ions", least}}), {{"P", "", "PEPTIDEK"}});
    FragmentIndex::SpectrumMatchesTopN sms;
    for (const auto& [peptide, matches, isotope, charge] : hits)
    {
      FragmentIndex::SpectrumMatch& hit = sms.hits_.emplace_back();
      hit.peptide_idx_ = peptide;
      hit.num_matched_ = matches;
      hit.isotope_error_ = int16_t(isotope);
      hit.precursor_charge_ = uint16_t(charge);
    }
    index.querySpectrum(peaksOf({5000.0}, 5000.0f), sms);
    return text(SearchIndex::plain(sms));
  };
  struct Row { const char* name; Hits hits; int most, least; Hits expected; };
  const vector<Row> rows{ // {peptide, matches, isotope error, charge}
    {"none", {}, 5, 1, {}},
    {"one", {{7, 3, 0, 2}}, 5, 1, {{7, 3, 0, 2}}},
    {"more matches", {{1, 3, 0, 2}, {2, 5, 0, 2}, {3, 4, 0, 2}}, 5, 1, {{2, 5, 0, 2}, {3, 4, 0, 2}, {1, 3, 0, 2}}},
    {"more matches before all else", {{1, 3, 0, 1}, {9, 4, 3, 5}}, 5, 1, {{9, 4, 3, 5}, {1, 3, 0, 1}}},
    {"isotope error closer to 0", {{1, 3, -2, 2}, {2, 3, 1, 2}, {3, 3, 0, 2}, {4, 3, 3, 2}}, 5, 1, {{3, 3, 0, 2}, {2, 3, 1, 2}, {1, 3, -2, 2}, {4, 3, 3, 2}}},
    {"-1 before +1", {{1, 3, 1, 2}, {2, 3, -1, 2}}, 5, 1, {{2, 3, -1, 2}, {1, 3, 1, 2}}},
    {"isotope error before charge", {{1, 3, 1, 1}, {2, 3, 0, 4}}, 5, 1, {{2, 3, 0, 4}, {1, 3, 1, 1}}},
    {"lower charge", {{1, 3, -1, 3}, {2, 3, -1, 2}}, 5, 1, {{2, 3, -1, 2}, {1, 3, -1, 3}}},
    {"charge before peptide", {{1, 3, 0, 3}, {2, 3, 0, 2}, {0, 3, 0, 3}}, 5, 1, {{2, 3, 0, 2}, {0, 3, 0, 3}, {1, 3, 0, 3}}},
    {"tie at the cut", {{5, 3, 0, 2}, {4, 3, 0, 2}, {3, 3, 0, 2}, {2, 3, 0, 2}, {9, 7, 0, 2}}, 3, 1, {{9, 7, 0, 2}, {2, 3, 0, 2}, {3, 3, 0, 2}}},
    {"tie at the cut, one kept", {{5, 3, 1, 2}, {6, 3, -1, 2}, {7, 3, 2, 2}}, 1, 1, {{6, 3, -1, 2}}},
    {"too few matches", {{1, 3, 0, 2}, {2, 4, 0, 2}, {3, 5, 0, 2}}, 5, 4, {{3, 5, 0, 2}, {2, 4, 0, 2}}},
    {"all with too few matches", {{1, 3, 0, 2}, {2, 2, 0, 2}}, 1, 4, {}},
    {"as many as kept", {{3, 3, 0, 2}, {2, 3, 0, 2}, {1, 3, 0, 2}}, 3, 1, {{1, 3, 0, 2}, {2, 3, 0, 2}, {3, 3, 0, 2}}}};
  Cases cases;
  for (const Row& row : rows)
  {
    cases.check(row.name, ordered(row.hits, row.most, row.least), text(row.expected));
    cases.check(string(row.name) + ", other way round", ordered(Hits(row.hits.rbegin(), row.hits.rend()), row.most, row.least), text(row.expected));
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((fragment:min_matched_ions 0 - 1 - 4 against candidates with 0 - 3 - 4 matches))
{
  Cases cases;
  for (const bool with_fragments : {true, false})
  {
    for (const auto& [least, expected] : vector<pair<int, vector<size_t>>>{{0, {0, 1, 1}}, {1, {0, 1, 1}}, {4, {0, 0, 1}}}) // (0: still no hit without a match)
    {
      const Database db{{"P", "", "PEPTIDEK"}};
      SearchIndex all(simple, db), index(with(simple, {{"fragment:min_matched_ions", least}}), db, with_fragments);
      const MSSpectrum own = ownSpectrum(all, 0);
      for (size_t i = 0; i < 3; ++i)
      {
        MSSpectrum spectrum = own;
        spectrum.resize(vector<size_t>{1, 3, 4}[i]);
        if (i == 0) { spectrum[0].setMZ(400.0); }
        cases.check("at least " + to_string(least) + ", spectrum " + to_string(i), index.query(spectrum, db).hits_.size(), expected[i]);
      }
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((precursor:isotope_error_min and precursor:isotope_error_max: one mass for each charge and isotope error))
{
  const Database db{{"P", "", "PEPTIDEK"}};
  const float mass = SearchIndex(simple, db).getPeptides()[0].precursor_mz_;
  Cases cases;
  for (const auto& [from, to] : vector<pair<int, int>>{{0, 0}, {-2, 0}, {-5, 5}, {1, 2}})
  {
    for (const bool with_fragments : {true, false})
    {
      SearchIndex index(with(simple, {{"precursor:isotope_error_min", from}, {"precursor:isotope_error_max", to}}), db, with_fragments);
      for (int charge = 1; charge <= 3; ++charge)
      {
        for (int error = -7; error <= 7; ++error)
        {
          // y2 and a precursor that needs this isotope error; its charge is not known, and no other one gives a mass near that of the peptide
          MSSpectrum spectrum = peaksOf({276.1554}, float(mass - error * Constants::C13C12_MASSDIFF_U), charge);
          spectrum.getPrecursors()[0].setCharge(0);
          cases.check(to_string(from) + " to " + to_string(to) + ", charge " + to_string(charge) + ", error " + to_string(error), text(SearchIndex::plain(index.query(spectrum, db))),
                      error >= from && error <= to ? text({{0, 1, error, charge}}) : "");
        }
      }
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((the borders of the precursor window to one float))
{
  // A peptide of 2442 to 2563 Da: floats are 2^-12 Da apart, and 1 ppm is a bit more than 10 of them
  SearchIndex any(simple, random_db);
  size_t heavy = 0;
  while (heavy + 1 < any.getPeptides().size() && any.getPeptides()[heavy].precursor_mz_ < 2460.0f) { ++heavy; }
  const float mass = any.getPeptides()[heavy].precursor_mz_;
  TEST_TRUE(mass > 2460.0f && mass < 2560.0f)
  struct Row { const char* unit; double lower, upper; int below, above; }; // the most floats the precursor may be below and above the peptide
  const vector<Row> rows{{"Da", 0.5, 0.25, 1024, 2048}, // (the peptide 1024 floats above the precursor is at its upper border)
                         {"Da", 0.0, 0.5, 2048, 0},
                         {"Da", 0.5, 0.0, 0, 2048},
                         {"ppm", 1.0, 1.0, 10, 10},
                         {"ppm", 0.0, 1.0, 10, 0},
                         {"Da", 0.0, 1e-6, 0, 0}}; // (lost in the float: the peptide itself only)
  Cases cases;
  for (const Row& row : rows)
  {
    for (const bool with_fragments : {true, false})
    {
      SearchIndex index(with(simple, {{"precursor:mass_tolerance_unit", row.unit}, {"precursor:mass_tolerance_lower", row.lower}, {"precursor:mass_tolerance_upper", row.upper}}), random_db, with_fragments);
      for (const auto& [steps, found] : vector<pair<int, bool>>{{-row.below - 1, false}, {-row.below, true}, {0, true}, {row.above, true}, {row.above + 1, false}})
      {
        MSSpectrum spectrum = ownSpectrum(any, heavy);
        spectrum.getPrecursors()[0].setMZ(stepsFrom(mass, steps)); // (of charge 1: the mass)
        const Hits hits = SearchIndex::plain(index.query(spectrum, random_db));
        ostringstream name;
        name << row.lower << " to " << row.upper << ' ' << row.unit << ", " << steps << " floats" << (with_fragments ? "" : ", without fragments");
        cases.check(name.str(), !hits.empty() && get<0>(hits[0]) == heavy, found);
      }
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((precursor windows below and above and across the ends of the index))
{
  Cases cases;
  for (const Settings& window : vector<Settings>{{}, {{"precursor:mass_tolerance_lower", 100.0}, {"precursor:mass_tolerance_upper", 500.0}}, {{"precursor:mass_tolerance_lower", 0.0}, {"precursor:mass_tolerance_upper", 1e-6}},
                                                 {{"precursor:mass_tolerance_lower", 1e6}, {"precursor:mass_tolerance_upper", 1e6}}})
  {
    SearchIndex index(with(simple, window), random_db), without(with(simple, window), random_db, false);
    const size_t n = index.getPeptides().size();
    const float lightest = index.getPeptides().front().precursor_mz_, heaviest = index.getPeptides().back().precursor_mz_;
    size_t hits = 0;
    for (const float mass : {-1000.0f, 0.0f, 1.0f, lightest - 501.0f, lightest - 0.5f, stepsFrom(lightest, -1), lightest, stepsFrom(lightest, 1), heaviest - 50.0f, stepsFrom(heaviest, -1),
                             heaviest, stepsFrom(heaviest, 1), heaviest + 0.5f, heaviest + 101.0f, 1e9f, numeric_limits<float>::infinity(), numeric_limits<float>::quiet_NaN()})
    {
      for (const size_t peptide : {size_t(0), n - 1})
      {
        MSSpectrum spectrum = ownSpectrum(index, peptide);
        spectrum.getPrecursors()[0].setMZ(mass);
        const Hits expected = index.allPairs(spectrum);
        hits += expected.size();
        cases.check(to_string(mass), text(SearchIndex::plain(index.query(spectrum, random_db))), text(expected));
        cases.check(to_string(mass) + " without fragments", text(SearchIndex::plain(without.query(spectrum, random_db))), text(expected));
      }
    }
    TEST_TRUE(hits > 0)
    TEST_TRUE(index.getPeptidesInMassWindow(1000.0f, {1.0f, -1.0f}) == (pair<size_t, size_t>(0, 0))) // (reversed)
    TEST_TRUE(index.getPeptidesInMassWindow(1000.0f, {-1e6f, 1e6f}) == (pair<size_t, size_t>(0, n)))
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((a peak that is not finite changes no hit))
{
  const float inf = numeric_limits<float>::infinity(), nan = numeric_limits<float>::quiet_NaN();
  const double largest = numeric_limits<float>::max(); // (its window ends at infinity; x86-64 had 2^63 bins then, ARM one)
  const Settings open{{"precursor:mass_tolerance_lower", 100.0}, {"precursor:mass_tolerance_upper", 500.0}};
  Cases cases;
  for (const string unit : {"Da", "ppm"})
  {
    const Settings tolerance{{"fragment:mass_tolerance", 20.0}, {"fragment:mass_tolerance_unit", unit}, {"scoring:max_candidates_per_spectrum", 10}};
    for (const auto& [name, settings, with_fragments] : vector<tuple<string, Settings, bool>>{
           {"closed", {}, true}, {"without fragments", {}, false}, {"open", open, true}, {"open without fragments", open, false}, {"peptide masses", peptide_masses, true}, {"open peptide masses", with(open, peptide_masses), true}})
    {
      SearchIndex index(with(with(simple, unit == "ppm" ? tolerance : Settings{}), settings), random_db, with_fragments), all(simple, random_db);
      const MSSpectrum good = ownSpectrum(all, 100, 2);
      const Hits expected = SearchIndex::plain(index.query(good, random_db));
      cases.check(name + ", hits", !expected.empty() && index.isPeptideMassMode() == (settings.size() > 1 && settings.back().first == "low_memory"), true);
      for (const double mz : {double(nan), double(inf), -double(inf), 1e300, -1e300, largest, -largest})
      {
        for (const size_t at : {size_t(0), good.size() / 2, good.size()})
        {
          MSSpectrum bad = good;
          Peak1D peak;
          peak.setMZ(mz);
          bad.insert(bad.begin() + at, peak);
          cases.check(name + ' ' + unit + ", m/z " + (std::abs(mz) == 1e300 ? (mz < 0 ? "-1e300" : "1e300") : to_string(mz)) + " at " + to_string(at), text(SearchIndex::plain(index.query(bad, random_db))), text(expected));
        }
      }
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((the peptide-mass mode gives the hits of the fragment index: isotope errors and charges and cuts and long peptides))
{
  // Peptides of more than 255 residues, or of any length: the entries are not packed then
  const auto lines = [](FragmentIndex& index, const Database& db, const MSSpectrum& spectrum)
  {
    FragmentIndex::SpectrumMatchesTopN sms;
    index.querySpectrum(spectrum, db, sms);
    ostringstream s;
    for (const FragmentIndex::SpectrumMatch& hit : sms.hits_)
    {
      const FragmentIndex::Peptide& peptide = index.getPeptides()[hit.peptide_idx_];
      const bool masses = index.isPeptideMassMode();
      s << (masses ? index.reconstructRealizedSubSequence(peptide, db, hit.realized_length_, hit.subset_bitmask_) : index.reconstructModifiedSequence(peptide, db)).toString() << " of "
        << peptide.protein_idx << ' ' << hit.num_matched_ << ' ' << hit.isotope_error_ << ' ' << hit.precursor_charge_ << '\n';
    }
    return s.str();
  };
  Cases cases;
  const Database db = proteins(12, 80, 31);
  for (const int longest : {0, 20, 255, 256})
  {
    for (const int candidates : {1, 7, 1000})
    {
      const Settings settings = with(simple, {{"peptide:enzyme_specificity", "none"}, {"peptide:max_size", longest}, {"scoring:max_candidates_per_spectrum", candidates},
                                              {"precursor:isotope_error_min", -2}, {"precursor:isotope_error_max", 1}, {"fragment:max_charge", 2}, {"modifications:variable", Names{"Oxidation (M)", "Acetyl (Protein N-term)"}},
                                              {"precursor:mass_tolerance_lower", 0.05}, {"precursor:mass_tolerance_upper", 0.1}, {"peptide:deduplicate", candidates == 7 ? "true" : "false"}});
      SearchIndex fragments(settings, db), masses(with(settings, peptide_masses), db);
      const string name = "up to " + to_string(longest) + " residues, " + to_string(candidates) + " candidates";
      cases.check(name, masses.isPeptideMassMode() && !fragments.isPeptideMassMode(), true);
      Random random(17);
      size_t hits = 0;
      for (int i = 0; i < 40; ++i)
      {
        const FragmentIndex::Peptide& peptide = fragments.getPeptides()[random.below(fragments.getPeptides().size())];
        MSSpectrum spectrum = probe(fragments.reconstructModifiedSequence(peptide, db), 1 + i % 3, random, 3, 10, TheoreticalSpectrumGenerator(), 2);
        Precursor& precursor = spectrum.getPrecursors()[0];
        precursor.setMZ(precursor.getMZ() + (i % 4 - 1) * Constants::C13C12_MASSDIFF_U / precursor.getCharge());
        if (i % 5 == 0) { precursor.setCharge(0); }
        const string expected = lines(fragments, db, spectrum);
        hits += size_t(count(expected.begin(), expected.end(), '\n'));
        cases.check(name + ", spectrum " + to_string(i), lines(masses, db, spectrum), expected);
      }
      cases.check(name + ", hits", hits >= 40, true);
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((a closed search on the thread of an open one that counted in more than a million cells))
{
  // The table of counts belongs to the thread; a closed search gives a large one back
  const Database db = proteins(1500, 45, 41);
  const Settings many = with(simple, {{"peptide:enzyme_specificity", "none"}, {"fragment:min_mz", 500}, {"fragment:max_mz", 505}});
  SearchIndex open(with(many, {{"precursor:mass_tolerance_lower", 1e5}, {"precursor:mass_tolerance_upper", 1e5}}), db), closed(simple, random_db);
  TEST_TRUE(open.getPeptides().size() > (size_t(1) << 20))
  Cases cases;
  size_t open_hits = 0;
  for (size_t i = 0; i < closed.getPeptides().size(); i += 40)
  {
    const MSSpectrum spectrum = ownSpectrum(closed, i, 2);
    if (i % 80 == 0) { open_hits += open.query(spectrum, db).hits_.size(); }
    cases.check(to_string(i), text(SearchIndex::plain(closed.query(spectrum, random_db))), text(closed.allPairs(spectrum)));
  }
  TEST_TRUE(open_hits > 0)
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((querySpectrum() of what cannot be searched: no hit and a message where the caller made a mistake))
{
  const Database db{{"P", "", "PEPTIDEK"}};
  SearchIndex index(simple, db), without(simple, db, false), masses(with(simple, peptide_masses), db);
  FragmentIndex not_built;
  const MSSpectrum good = ownSpectrum(index, 0);
  MSSpectrum empty = good, level_1 = good, no_precursor = good, two_precursors = good;
  empty.clear(false);
  level_1.setMSLevel(1);
  no_precursor.setPrecursors({});
  two_precursors.getPrecursors().push_back(two_precursors.getPrecursors()[0]);
  struct Row { const char* name; FragmentIndex& index; const MSSpectrum& spectrum; Database db; size_t hits; const char* message; };
  const vector<Row> rows{{"good", index, good, db, 1, ""}, {"good, without fragments", without, good, db, 1, ""}, {"good, peptide masses", masses, good, db, 1, ""},
                         {"not built", not_built, good, db, 0, "not yet build"},
                         {"no peaks", index, empty, db, 0, ""},
                         {"MS1", index, level_1, db, 0, ""},
                         {"no precursor", index, no_precursor, db, 0, "Number of precursors is not equal 1"},
                         {"two precursors", index, two_precursors, db, 0, "Number of precursors is not equal 1"},
                         {"no proteins, not needed", index, good, {}, 1, ""},
                         {"no proteins, without fragments", without, good, {}, 0, "(1 entries, got 0)"},
                         {"no proteins, peptide masses", masses, good, {}, 0, "(1 entries, got 0)"}};
  Cases cases;
  for (const Row& row : rows)
  {
    ostringstream log;
    getGlobalLogWarn().insert(log);
    getGlobalLogError().insert(log);
    FragmentIndex::SpectrumMatchesTopN sms;
    row.index.querySpectrum(row.spectrum, row.db, sms);
    OPENMS_LOG_WARN << std::flush; // (the messages end without)
    OPENMS_LOG_ERROR << std::flush;
    getGlobalLogWarn().remove(log);
    getGlobalLogError().remove(log);
    cases.check(row.name, sms.hits_.size(), row.hits);
    cases.check(string(row.name) + ": " + log.str(), log.str().find(row.message) != string::npos && log.str().empty() == (*row.message == 0), true);
  }
  FragmentIndex::SpectrumMatchesTopN sms;
  masses.querySpectrum(good, sms); // (without the proteins)
  cases.check("peptide masses, no proteins given", sms.hits_.size(), 0);
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

END_TEST
