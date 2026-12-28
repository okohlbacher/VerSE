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
#include <OpenMS/ANALYSIS/ID/VERSE/VerSEAlgorithm.h>
#include "../../../../openms/source/ANALYSIS/ID/GPU/CandidateScorer.h"
#include "../../../../openms/source/ANALYSIS/ID/VERSE/SpectrumGenerators.h"
///////////////////////////////

#include <OpenMS/ANALYSIS/ID/HyperScore.h>
#include <OpenMS/FORMAT/FASTAFile.h>
#include <OpenMS/FORMAT/FileHandler.h>
#include <OpenMS/METADATA/PeptideIdentificationList.h>
#include <OpenMS/METADATA/ProteinIdentification.h>
#include <OpenMS/SYSTEM/TempFiles.h>

using namespace OpenMS;
using namespace OpenMS::VerSETest;
using namespace std;

// The scores of the candidates and the hits that are kept: scoreSpectraAgainstIndex_() on spectra as they are, against scores computed
// here from the ions of TheoreticalSpectrumGenerator; isotope errors and mass differences of whole searches.

// An algorithm whose steps a test can call. The CPU searches, without decoys, calibration and rescoring, if not told otherwise
class Scorer : public VerSEAlgorithm
{
public:
  using VerSEAlgorithm::AnnotatedHit_;
  using VerSEAlgorithm::CandidatePoolStats_;
  using VerSEAlgorithm::ScanRoute_;
  using VerSEAlgorithm::SpectrumGenerators_;
  using VerSEAlgorithm::deviceScoreModel_;
  using VerSEAlgorithm::fragmentIndexParameters_;
  using VerSEAlgorithm::mass_accuracy_score_;
  using VerSEAlgorithm::scoreSpectraAgainstIndex_;
  using VerSEAlgorithm::spectrumGenerators_;

  explicit Scorer(const Settings& settings)
  {
    Param p = getParameters();
    for (const auto& [name, value] : with({{"gpu", "off"}, {"decoys", "ignore"}, {"rescore", "false"}, {"calibration:enabled", "false"}, {"FDR:PSM", 0.0}, {"scoring:fragment_charges", "multiple"},
                                           {"modifications:fixed", Names{}}, {"modifications:variable", Names{}}}, settings)) { p.setValue(name, value); }
    setParameters(p);
  }

  struct Found
  {
    vector<vector<AnnotatedHit_>> hits;
    vector<CandidatePoolStats_> pools;
    explicit Found(size_t spectra) : hits(spectra), pools(spectra) {}

    /// The hits of a spectrum as text, with all digits of the scores
    string text(size_t spectrum) const
    {
      ostringstream s;
      s << hexfloat;
      for (const AnnotatedHit_& hit : hits[spectrum])
      {
        s << hit.sequence.toString() << ' ' << hit.score << ' ' << hit.applied_charge << ' ' << hit.isotope_error << ' ' << hit.matched_prefix_ions << '+' << hit.matched_suffix_ions << '\n';
      }
      const CandidatePoolStats_& pool = pools[spectrum];
      s << pool.count << ' ' << pool.sum << ' ' << pool.sumsq << ' ' << pool.best << ' ' << pool.second_best;
      return s.str();
    }
  };

  double tolerance() const { return getParameters().getValue("fragment:mass_tolerance"); }
  bool ppm() const { return getParameters().getValue("fragment:mass_tolerance_unit") == "ppm"; }

  /// Searches @p spectra with an index of @p part, the proteins of @p all (if given) from @p offset on
  void find(const PeakMap& spectra, const Database& part, Found& found, const Database* all = nullptr, size_t offset = 0, bool with_fragments = true) const
  {
    FragmentIndex index;
    index.setParameters(fragmentIndexParameters_());
    SearchIndex::gpuTestHooks_().host_without_fragments = !with_fragments;
    index.build(part);
    SearchIndex::gpuTestHooks_().host_without_fragments = false;
    scoreSpectraAgainstIndex_(spectra, index, part, spectrumGenerators_(), tolerance(), ppm(), FragmentIndex::isOpenSearchMode(getParameters().getValue("precursor:mass_tolerance_lower"),
                              getParameters().getValue("precursor:mass_tolerance_upper"), getParameters().getValue("precursor:mass_tolerance_unit") == "ppm"),
                              found.hits, found.pools, "", nullptr, all, offset);
  }

  /// Searches @p spectra with one index for each Da of peptide mass (database:partition_strategy compact)
  void findByMass(const PeakMap& spectra, const Database& db, Found& found) const
  {
    TempDir temp;
    SearchIndex::MassBins bins;
    bins.directory = temp.getPath();
    bins.width = 1;
    bins.compact = true;
    SearchIndex index;
    index.setParameters(fragmentIndexParameters_());
    index.partition(db, 100, bins);
    vector<ScanRoute_> routes(bins.counts.size());
    for (size_t i = 0; i < spectra.size(); ++i)
    {
      const vector<Size> visits = index.routes(spectra[i], bins);
      for (const Size bin : visits)
      {
        routes[bin].order.push_back(i);
        routes[bin].final_visit.push_back(bin == visits.back());
      }
    }
    for (size_t bin = 0; bin < routes.size(); ++bin)
    {
      if (routes[bin].order.empty()) { continue; }
      index.buildBin(db, bins, bin);
      scoreSpectraAgainstIndex_(spectra, index, db, spectrumGenerators_(), tolerance(), ppm(), false, found.hits, found.pools, "", nullptr, &db, 0, &routes[bin]);
    }
  }

  /// The score of @p sequence from the ions of TheoreticalSpectrumGenerator with their names
  double score(const MSSpectrum& spectrum, const AASequence& sequence, int charge, HyperScore::PSMDetail& detail) const
  {
    PeakSpectrum ions;
    const int most = getParameters().getValue("fragment:max_charge");
    spectrumGenerators_().forSpectrum(spectrum).getSpectrum(ions, sequence, 1, max(1, min(charge - 1, most)));
    return mass_accuracy_score_ ? HyperScore::computeMassAccuracy(tolerance(), ppm(), spectrum, ions, getParameters().getValue("scoring:mass_error_sd"), detail)
                                : HyperScore::computeWithDetail(tolerance(), ppm(), spectrum, ions, detail);
  }
};

static PeakMap spectraOf(vector<MSSpectrum> spectra)
{
  PeakMap map;
  for (MSSpectrum& spectrum : spectra)
  {
    spectrum.setRT(double(map.size()));
    spectrum.setNativeID("scan=" + to_string(map.size() + 1));
    map.addSpectrum(spectrum);
  }
  return map;
}

/// The PSMs of a whole search
static PeptideIdentificationList psmsOf(const Scorer& algo, PeakMap spectra, const Database& db)
{
  vector<ProteinIdentification> proteins;
  PeptideIdentificationList psms;
  return algo.search(spectra, db, proteins, psms) == VerSEAlgorithm::ExitCodes::EXECUTION_OK ? psms : PeptideIdentificationList();
}

/// Messages of a scope
class Messages
{
public:
  Messages() { getGlobalLogWarn().insert(log_); getGlobalLogInfo().insert(log_); }
  ~Messages() { getGlobalLogWarn().remove(log_); getGlobalLogInfo().remove(log_); }
  size_t count(const string& text)
  {
    OPENMS_LOG_WARN << flush;
    OPENMS_LOG_INFO << flush;
    size_t n = 0;
    const string all = log_.str();
    for (size_t at = all.find(text); at != string::npos; at = all.find(text, at + 1)) { ++n; }
    return n;
  }

private:
  ostringstream log_;
};

// The peptides of one composition, each also with I in the place of L: 52 candidates of one mass, any two of them with the same score
static Database isobaric()
{
  Database db;
  string residues = "DEGLNSTV";
  for (int i = 0; i < 26; ++i)
  {
    for (int k = 0; k < 1009; ++k) { next_permutation(residues.begin(), residues.end()); }
    for (const char leucine : {'L', 'I'})
    {
      string sequence = residues + "K";
      replace(sequence.begin(), sequence.end(), 'L', leucine);
      db.push_back({"P" + to_string(db.size()), "", sequence});
    }
  }
  return db;
}

// Small peptides with every ion, searched in a narrow window
static const Settings exact{{"fragment:mass_tolerance", 20.0}, {"fragment:mass_tolerance_unit", "ppm"}, {"fragment:min_matched_ions", 3}, {"fragment:min_ion_index", 0},
                            {"fragment:max_charge", 1}, {"precursor:min_charge", 2}, {"precursor:max_charge", 4}, {"precursor:mass_tolerance_lower", 10.0},
                            {"precursor:mass_tolerance_upper", 10.0}, {"precursor:mass_tolerance_unit", "ppm"}, {"peptide:missed_cleavages", 0}};

START_TEST(VerSEScoring, "$Id$")

START_SECTION((the scores of the hits are those of the ions of TheoreticalSpectrumGenerator, to the last bit))
{
  Cases cases;
  struct Row { string name; Settings settings; };
  for (const Row& row : vector<Row>{{"b, y", {}},
                                    {"a, b, c", {{"ions:add_a_ions", "true"}, {"ions:add_c_ions", "true"}, {"ions:add_y_ions", "false"}}},
                                    {"x, y, z", {{"ions:add_x_ions", "true"}, {"ions:add_z_ions", "true"}, {"ions:add_b_ions", "false"}}},
                                    {"c, z+1", {{"ions:add_b_ions", "false"}, {"ions:add_y_ions", "false"}, {"ions:add_c_ions", "true"}, {"ions:add_zp1_ions", "true"}}},
                                    {"all", {{"ions:add_a_ions", "true"}, {"ions:add_c_ions", "true"}, {"ions:add_x_ions", "true"}, {"ions:add_z_ions", "true"}, {"ions:add_zp1_ions", "true"}}},
                                    {"b, y without weights", {{"scoring:method", "hyperscore"}}},
                                    {"b, y in Da", {{"fragment:mass_tolerance", 0.5}, {"fragment:mass_tolerance_unit", "Da"}}}})
  {
    const Database db = proteins(60, 60, 71);
    const Scorer algo(with(with(exact, {{"fragment:max_charge", 4}, {"precursor:max_charge", 5}, {"report:top_hits", 5}, {"modifications:fixed", Names{"Carbamidomethyl (C)"}},
                                        {"modifications:variable", Names{"Oxidation (M)", "Phospho (S)", "Acetyl (Protein N-term)", "Amidated (C-term)"}}}), row.settings));
    FragmentIndex forms;
    forms.setParameters(algo.fragmentIndexParameters_());
    forms.build(db);
    Random random(72);
    vector<MSSpectrum> spectra;
    for (int i = 0; i < 200; ++i)
    {
      const int charge = 2 + i % 4;
      const AASequence sequence = forms.reconstructModifiedSequence(forms.getPeptides().at(random.below(forms.getPeptides().size())), db);
      spectra.push_back(probe(sequence, charge, random, 3, 20, algo.spectrumGenerators_().standard, charge));
      for (Peak1D& peak : spectra.back()) { peak.setMZ(peak.getMZ() * (1.0 + (double(random.below(2001)) - 1000.0) * 1e-8)); } // (up to 10 ppm)
      spectra.back().sortByPosition();
    }
    const PeakMap map = spectraOf(spectra);
    Scorer::Found found(map.size());
    algo.find(map, db, found);
    size_t hits = 0, other = 0;
    set<int> charges;
    for (size_t i = 0; i < map.size(); ++i)
    {
      for (const auto& hit : found.hits[i])
      {
        HyperScore::PSMDetail detail;
        const double score = algo.score(map[i], hit.sequence, hit.applied_charge, detail);
        ++hits;
        charges.insert(hit.applied_charge);
        if (score == hit.score && detail.matched_prefix_ions == hit.matched_prefix_ions && detail.matched_suffix_ions == hit.matched_suffix_ions) { continue; }
        if (++other <= 3) { cases.check(row.name + ", " + hit.sequence.toString() + ' ' + to_string(hit.applied_charge) + '+', hit.score, score); }
      }
    }
    cases.check(row.name + ", other scores or ions", other, 0);
    cases.check(row.name + ", hits", hits >= 200 && charges == set<int>{2, 3, 4, 5}, true);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((of 52 candidates the 5 best are kept, equal scores in the order of the sequences))
{
  const Database db = isobaric();
  Random random(81);
  vector<MSSpectrum> spectra;
  for (size_t i = 0; i < db.size(); i += 5) { spectra.push_back(probe(AASequence::fromString(db[i].sequence), 2, random, 3, 40)); }
  const PeakMap map = spectraOf(spectra);
  const Scorer algo(with(exact, {{"report:top_hits", 5}, {"fragment:min_matched_ions", 1}, {"scoring:max_candidates_per_spectrum", 100}}));
  // at once, and the two halves one after the other (which compares the candidates with the hits kept before)
  Scorer::Found at_once(map.size()), halves(map.size());
  algo.find(map, db, at_once);
  const Database first(db.begin(), db.begin() + 26), second(db.begin() + 26, db.end());
  algo.find(map, second, halves);
  algo.find(map, first, halves);
  Cases cases;
  size_t ties = 0;
  for (size_t i = 0; i < map.size(); ++i)
  {
    // all candidates, sorted
    vector<pair<double, string>> all;
    double sum = 0.0;
    for (const auto& protein : db)
    {
      HyperScore::PSMDetail detail;
      all.emplace_back(-algo.score(map[i], AASequence::fromString(protein.sequence), 2, detail), protein.sequence);
    }
    sort(all.begin(), all.end());
    ties += all[4].first == all[5].first;
    ostringstream expected;
    for (size_t k = 0; k < 5; ++k) { expected << all[k].second << ' ' << -all[k].first << ' '; }
    for (const auto& [score, sequence] : all) { sum -= score; }
    for (const Scorer::Found* found : {&at_once, &halves})
    {
      const string name = "spectrum " + to_string(i) + (found == &halves ? ", halves" : "");
      using Hit = Scorer::AnnotatedHit_; // (MSVC refuses Scorer::AnnotatedHit_::hasBetterScore)
      vector<Hit> hits = found->hits[i];
      sort(hits.begin(), hits.end(), Hit::hasBetterScore);
      ostringstream got;
      for (const auto& hit : hits) { got << hit.sequence.toString() << ' ' << hit.score << ' '; }
      cases.check(name, got.str(), expected.str());
      cases.check(name + ", candidates", found->pools[i].count, 52);
      cases.check(name + ", best", found->pools[i].best, -all[0].first);
      cases.check(name + ", sum of the scores", std::abs(found->pools[i].sum - sum) < 1e-9 * sum, true);
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
  TEST_EQUAL(ties, map.size()) // (the fifth and the sixth are a pair)
}
END_SECTION

START_SECTION((hits of equal scores: isomers and labels in one order, however and whenever their modifications were made))
{
  using Hit = Scorer::AnnotatedHit_;
  // modifications of a mass, which are not in the database until they are used, made here in both orders
  for (const auto& [one, two] : vector<pair<string, string>>{{"PEPS[+222.25]TSIDEK", "PEPS[+111.25]TSIDEK"}, {"PEPS[+113.25]TSIDEK", "PEPS[+224.25]TSIDEK"}})
  {
    Hit a, b;
    a.sequence = AASequence::fromString(one);
    b.sequence = AASequence::fromString(two);
    const bool a_first = a.sequence[3].getModification()->getFullId() < b.sequence[3].getModification()->getFullId();
    TEST_EQUAL(Hit::hasBetterScore(a, b), a_first)
    TEST_EQUAL(Hit::hasBetterScore(b, a), !a_first)
    TEST_EQUAL(a_first, one.find("+1") != string::npos)
  }
  // From the first to the last one: any two of them in this order, from any order before
  const Names expected{"LEPSTSIDEK", "LEPSTSLDEK", "PEPSTSIDEK", "PEPSTSLDEK", "PEPSTS(Phospho)IDEK", "PEPST(Phospho)SIDEK", "PEPS(Phospho)TSIDEK",
                       "PEPS(Phospho)TS(Phospho)IDEK", ".(Acetyl)PEPSTSIDEK", "PEPSTSIDEKK", "PEPSTSIDEKK(Label:13C(6))", "PEPSTSIDEKK(Label:13C(6)15N(2))", "PEPSTSIDEK(Label:13C(6))K"};
  vector<Hit> hits;
  for (const string& sequence : expected)
  {
    Hit hit;
    hit.sequence = AASequence::fromString(sequence);
    hit.score = 7.0;
    hit.applied_charge = 2;
    hits.push_back(hit);
  }
  Hit charge_3 = hits[0], isotope = hits[0];
  charge_3.applied_charge = 3;
  isotope.isotope_error = 1;
  hits.insert(hits.begin() + 1, {isotope, charge_3});
  Names names;
  for (const Hit& hit : hits) { names.push_back(hit.sequence.toString() + '/' + to_string(hit.applied_charge) + '/' + to_string(hit.isotope_error)); }
  Random random(5);
  Cases cases;
  for (int run = 0; run < 50; ++run)
  {
    vector<Hit> sorted = hits;
    for (size_t i = sorted.size(); i > 1; --i) { swap(sorted[i - 1], sorted[random.below(i)]); }
    sort(sorted.begin(), sorted.end(), Hit::hasBetterScore);
    for (size_t i = 0; i < sorted.size(); ++i)
    {
      cases.check("run " + to_string(run) + ", place " + to_string(i), sorted[i].sequence.toString() + '/' + to_string(sorted[i].applied_charge) + '/' + to_string(sorted[i].isotope_error), names[i]);
    }
    if (!cases.failed.empty()) { break; }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((a search in parts gives the hits and scores of the whole database, also where the least matches so far cut a part short))
{
  const Database db = proteins(600, 45, 91);
  Cases cases;
  for (const int candidates : {1, 3, 50})
  {
    const Scorer algo(with(exact, {{"scoring:max_candidates_per_spectrum", candidates}, {"report:top_hits", 5}, {"fragment:min_matched_ions", 1}, {"peptide:missed_cleavages", 1},
                                   {"modifications:variable", Names{"Oxidation (M)"}}, {"precursor:mass_tolerance_unit", "Da"}, {"precursor:mass_tolerance_lower", 0.6}, {"precursor:mass_tolerance_upper", 0.6}}));
    FragmentIndex index;
    index.setParameters(algo.fragmentIndexParameters_());
    index.build(db);
    Random random(92);
    vector<MSSpectrum> spectra;
    for (int i = 0; i < 150; ++i)
    {
      const auto& peptide = index.getPeptides().at(random.below(index.getPeptides().size()));
      spectra.push_back(probe(index.reconstructModifiedSequence(peptide, db), 2 + i % 2, random, 2, 60));
    }
    const PeakMap map = spectraOf(spectra);
    Scorer::Found whole(map.size());
    algo.find(map, db, whole);
    for (const bool with_fragments : {true, false})
    {
      Scorer::Found parts(map.size());
      size_t cut = 0; // spectra whose list is full before the last part
      for (const auto& [from, to] : vector<pair<size_t, size_t>>{{0, 150}, {150, 400}, {400, 600}})
      {
        algo.find(map, Database(db.begin() + from, db.begin() + to), parts, &db, from, with_fragments);
        if (to == 400) { cut = count_if(parts.pools.begin(), parts.pools.end(), [&](const auto& pool) { return int(pool.shortlist.size()) == candidates && pool.shortlist.back().matches > 1; }); }
      }
      const string name = to_string(candidates) + " candidates" + (with_fragments ? "" : ", without fragments");
      if (candidates < 50) { cases.check(name + ": lists with a least number of matches", cut > 25, true); }
      for (size_t i = 0; i < map.size(); ++i) { cases.check(name + ", spectrum " + to_string(i), parts.text(i), whole.text(i)); }
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")

  // Parts by mass: only there the least number of matches of a full list is handed to the next part. A candidate with as many
  // matches and a smaller isotope error still enters the list
  for (const int candidates : {1, 3})
  {
    const Scorer algo(with(exact, {{"scoring:max_candidates_per_spectrum", candidates}, {"report:top_hits", 5}, {"fragment:min_matched_ions", 1}, {"peptide:missed_cleavages", 1},
                                   {"modifications:variable", Names{"Oxidation (M)"}}, {"peptide:min_mass", 900}, {"peptide:max_mass", 960}, {"precursor:mass_tolerance_lower", 100.0},
                                   {"precursor:mass_tolerance_upper", 100.0}}));
    FragmentIndex index;
    index.setParameters(algo.fragmentIndexParameters_());
    index.build(db);
    Random random(94);
    vector<MSSpectrum> spectra;
    for (int i = 0; i < 150; ++i)
    {
      const auto& peptide = index.getPeptides().at(random.below(index.getPeptides().size()));
      spectra.push_back(probe(index.reconstructModifiedSequence(peptide, db), 2 + i % 2, random, 2, 60));
    }
    const PeakMap map = spectraOf(spectra);
    Scorer::Found whole(map.size()), parts(map.size());
    algo.find(map, db, whole);
    algo.findByMass(map, db, parts);
    for (size_t i = 0; i < map.size(); ++i) { cases.check(to_string(candidates) + " candidates, by mass, spectrum " + to_string(i), parts.text(i), whole.text(i)); }
  }
  TEST_STRING_EQUAL(cases.failed, "")

  // A part gives no candidate below that number
  SearchIndex index(with(exact, {{"fragment:min_matched_ions", 1}, {"scoring:max_candidates_per_spectrum", 100}, {"precursor:mass_tolerance_unit", "Da"}, {"precursor:mass_tolerance_lower", 0.6},
                                       {"precursor:mass_tolerance_upper", 0.6}}), db);
  Random random(93);
  const MSSpectrum spectrum = probe(index.reconstructModifiedSequence(index.getPeptides().at(700), db), 2, random, 2, 200);
  const SearchIndex::Hits all = SearchIndex::plain(index.query(spectrum, db));
  for (const uint32_t least : {0u, 1u, 2u, 3u, get<1>(all.front()), get<1>(all.front()) + 1})
  {
    FragmentIndex::SpectrumMatchesTopN sms;
    sms.match_floor = least;
    index.querySpectrum(spectrum, db, sms);
    SearchIndex::Hits expected = all;
    erase_if(expected, [least](const auto& hit) { return get<1>(hit) < least; });
    cases.check("at least " + to_string(least) + " matches", SearchIndex::plain(sms) == expected, true);
  }
  cases.check("hits of few and of many matches", get<1>(all.back()) == 1 && get<1>(all.front()) > 5, true);
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((scoreSpectraAgainstIndex_() refuses arguments that do not belong together))
{
  const Database db = proteins(6, 60, 3), other = proteins(6, 60, 4), first(db.begin(), db.begin() + 3), last(db.begin() + 3, db.end());
  const Scorer algo(exact);
  Random random(1);
  const PeakMap spectra = spectraOf({probe(AASequence::fromString("PEPTIDEK"), 2, random)}), none;
  FragmentIndex index;
  index.setParameters(algo.fragmentIndexParameters_());
  index.build(db);
  const auto generators = algo.spectrumGenerators_();
  const Scorer::ScanRoute_ route{{0}, {1}}, short_route{{0}, {}};
  Scorer::Found good(1), pools_missing(1), hits_missing(1), with_list(1);
  pools_missing.pools.clear();
  hits_missing.hits.clear();
  with_list.pools[0].shortlist.resize(1);
  const auto call = [&](const Database& part, Scorer::Found& found, const PeakMap* query_spectra, const Database* all, size_t offset, const Scorer::ScanRoute_* way)
  { algo.scoreSpectraAgainstIndex_(spectra, index, part, generators, 20.0, true, false, found.hits, found.pools, "", query_spectra, all, offset, way); };
  // a route over the bins of the mass needs the whole database
  TEST_EXCEPTION(Exception::IllegalArgument, call(db, good, nullptr, nullptr, 0, &route))
  TEST_EXCEPTION(Exception::IllegalArgument, call(first, good, nullptr, &db, 0, &route))
  TEST_EXCEPTION(Exception::IllegalArgument, call(db, good, nullptr, &db, 1, &route))
  TEST_EXCEPTION(Exception::IllegalArgument, call(db, good, nullptr, &db, 0, &short_route))
  // the proteins of a part are those of the database from its offset on
  TEST_EXCEPTION(Exception::IllegalArgument, call(last, good, nullptr, &db, 4, nullptr))
  TEST_EXCEPTION(Exception::IllegalArgument, call(last, good, nullptr, &db, 7, nullptr))
  TEST_EXCEPTION(Exception::IllegalArgument, call(last, good, nullptr, &db, 2, nullptr))
  TEST_EXCEPTION(Exception::IllegalArgument, call({db[0], db[2]}, good, nullptr, &db, 0, nullptr))
  // the first part starts without candidates
  TEST_EXCEPTION(Exception::IllegalArgument, call(first, with_list, nullptr, &db, 0, nullptr))
  // one entry per spectrum
  TEST_EXCEPTION(Exception::InvalidSize, call(db, pools_missing, nullptr, nullptr, 0, nullptr))
  TEST_EXCEPTION(Exception::InvalidSize, call(db, hits_missing, nullptr, nullptr, 0, nullptr))
  TEST_EXCEPTION(Exception::InvalidSize, call(db, good, &none, nullptr, 0, nullptr))
  call(db, good, &spectra, nullptr, 0, nullptr);
  call(db, good, nullptr, &db, 0, &route);
  TEST_EQUAL(good.pools[0].scoring_thread >= 0, true)
}
END_SECTION

START_SECTION((a hit with more than 65535 matched ions of a side))
{
  // One peak and a tolerance that covers every ion: 6600 b and 6600 y ions at 10 charges
  const Database db{{"P", "", string(6600, 'G') + "K"}};
  const Scorer algo(with(exact, {{"fragment:mass_tolerance", 1e6}, {"fragment:mass_tolerance_unit", "Da"}, {"fragment:max_charge", 10}, {"precursor:max_charge", 11}, {"peptide:max_size", 0},
                                 {"peptide:max_mass", 500000}, {"fragment:min_mz", 0}, {"fragment:max_mz", 500000}, {"precursor:mass_tolerance_unit", "Da"}, {"precursor:mass_tolerance_lower", 0.5},
                                 {"precursor:mass_tolerance_upper", 0.5}}));
  for (const int charge : {10, 11})
  {
    const PeakMap spectra = spectraOf({peaksOf({500.0}, float(AASequence::fromString(db[0].sequence).getMZ(1)), charge)});
    Scorer::Found found(1);
    algo.find(spectra, db, found);
    TEST_EQUAL(found.hits[0].size(), 1)
    ABORT_IF(found.hits[0].empty())
    // (as Size: TEST_EQUAL converts the expected number to the type of the other, which would cut both to 16 bits)
    TEST_EQUAL(Size(found.hits[0][0].matched_prefix_ions), Size(6600 * (charge - 1)))
    TEST_EQUAL(Size(found.hits[0][0].matched_suffix_ions), Size(6600 * (charge - 1)))
  }
}
END_SECTION

START_SECTION((precursor charges 8 to 11 with fragments up to charge 10))
{
  // Every ion of the peptide up to the charge below that of the precursor is a peak: all match
  const string peptide = "ACDEFGHILMNPQSTVWYACDEFGHIK";
  const Database db{{"P", "", peptide}, {"Q", "", "SAMPLEK"}};
  const Scorer algo(with(exact, {{"fragment:max_charge", 10}, {"precursor:max_charge", 11}}));
  Random random(1);
  const auto generators = algo.spectrumGenerators_();
  for (const int charge : {8, 9, 10, 11})
  {
    const PeakMap spectra = spectraOf({probe(AASequence::fromString(peptide), charge, random, 0, 0, generators.standard, charge - 1)});
    Scorer::Found found(1);
    algo.find(spectra, db, found);
    TEST_EQUAL(found.hits[0].size(), 1)
    ABORT_IF(found.hits[0].empty())
    TEST_EQUAL(found.hits[0][0].matched_prefix_ions, (peptide.size() - 1) * (charge - 1))
    TEST_EQUAL(found.hits[0][0].matched_suffix_ions, (peptide.size() - 1) * (charge - 1))
  }
}
END_SECTION

START_SECTION((what a device scores: the limits of its model))
{
  struct Row { string name; Settings settings; double tolerance; bool scored; };
  Cases cases;
  for (const Row& row : vector<Row>{{"defaults", {}, 20.0, true},
                                    {"64 candidates", {{"scoring:max_candidates_per_spectrum", 64}}, 20.0, true},
                                    {"65 candidates", {{"scoring:max_candidates_per_spectrum", 65}}, 20.0, false},
                                    {"64 hits kept", {{"scoring:max_candidates_per_spectrum", 64}, {"report:top_hits", 64}}, 20.0, true},
                                    {"65 hits kept", {{"scoring:max_candidates_per_spectrum", 64}, {"report:top_hits", 65}}, 20.0, false},
                                    {"scores without weights", {{"scoring:method", "hyperscore"}}, 20.0, false},
                                    {"repeated peptides", {{"peptide:deduplicate", "false"}}, 20.0, false},
                                    {"no tolerance", {}, 0.0, false},
                                    {"a tolerance below 0", {}, -1.0, false},
                                    {"an infinite tolerance", {}, numeric_limits<double>::infinity(), false},
                                    {"a tolerance that is not a number", {}, numeric_limits<double>::quiet_NaN(), false}})
  {
    const Scorer algo(with(exact, row.settings));
    cases.check(row.name, algo.deviceScoreModel_(algo.spectrumGenerators_(), row.tolerance, true) != nullptr, row.scored);
  }
  // The highest charge of the fragments, by that of the precursor. The device leaves those above ScoreModel::MAX_ION_CHARGE to the CPU
  const Scorer algo(with(exact, {{"fragment:max_charge", 10}, {"report:top_hits", 3}, {"fragment:min_matched_ions", 4}}));
  const auto model = algo.deviceScoreModel_(algo.spectrumGenerators_(), 12.0, true);
  ABORT_IF(model == nullptr)
  using Internal::GPU::ScoreModel;
  for (const auto& [precursor, fragments] : vector<pair<int, int>>{{0, 1}, {1, 1}, {2, 1}, {3, 2}, {8, 7}, {9, 8}, {10, 9}, {11, 10}, {12, 10}, {255, 10}})
  {
    cases.check("precursor charge " + to_string(precursor), int(model->max_ion_charge[precursor]), fragments);
    cases.check("precursor charge " + to_string(precursor) + " on the device", model->max_ion_charge[precursor] <= ScoreModel::MAX_ION_CHARGE, precursor <= 9);
  }
  TEST_STRING_EQUAL(cases.failed, "")
  TEST_EQUAL(model->tolerance, 12.0f / 1e6f)
  TEST_EQUAL(model->ppm, 1)
  TEST_EQUAL(model->keep, 3)
  TEST_EQUAL(model->min_matched_ions, 4)
  TEST_EQUAL(model->num_series[0], 2)
  TEST_EQUAL(model->num_series[1], 4)
  TEST_EQUAL(model->protons[8], 8 * Constants::PROTON_MASS_U)
}
END_SECTION

START_SECTION((isotope errors of the PSMs: 5 below and above, in both conventions))
{
  const Database db{{"P", "", "THQPSANLDIK"}, {"Q", "", "GWSADELK"}, {"R", "", "HPFNQGTIMSYR"}};
  Random random(1);
  vector<MSSpectrum> spectra;
  const vector<int> errors{5, -5, 0, 4, -4}; // observed - theoretical
  for (const int error : errors)
  {
    MSSpectrum spectrum = probe(AASequence::fromString(db[spectra.size() % 3].sequence), 2, random);
    Precursor& precursor = spectrum.getPrecursors()[0];
    precursor.setMZ(precursor.getMZ() + error * Constants::C13C12_MASSDIFF_U / 2);
    spectra.push_back(spectrum);
  }
  Cases cases;
  for (const string convention : {"observed_minus_theoretical", "theoretical_minus_observed"})
  {
    const Scorer algo(with(exact, {{"precursor:isotope_error_min", -5}, {"precursor:isotope_error_max", 5}, {"report:isotope_error_convention", convention}}));
    const PeptideIdentificationList psms = psmsOf(algo, spectraOf(spectra), db);
    cases.check(convention + ", PSMs", psms.size(), errors.size());
    for (const PeptideIdentification& psm : psms)
    {
      const size_t i = stoul(psm.getSpectrumReference().substr(5)) - 1;
      ABORT_IF(psm.getHits().empty())
      const PeptideHit& hit = psm.getHits()[0];
      cases.check(convention + ", peptide " + to_string(i), hit.getSequence().toString(), db[i % 3].sequence);
      cases.check(convention + ", error " + to_string(errors[i]), int(hit.getMetaValue(Constants::UserParam::ISOTOPE_ERROR)), convention[0] == 'o' ? errors[i] : -errors[i]);
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((equal matches at two isotope errors: the candidate kept is that closer to 0, of -1 and 1 that at -1))
{
  const AASequence peptide = AASequence::fromString("THQPSANLDIK");
  const Database db{{"P", "", peptide.toString()}};
  Random random(1);
  MSSpectrum spectrum = probe(peptide, 2, random);
  Cases cases;
  struct Row { string name; double shift; int least, most, kept; }; // shift: of the precursor (Da)
  for (const Row& row : vector<Row>{{"0 and -1", 0.4, -1, 1, 0}, {"0 and 1", -0.4, -1, 1, 0}, {"-1 and -2", 1.4, -2, 1, -1}, {"1 and 2", -1.4, -2, 2, 1}})
  {
    MSSpectrum shifted = spectrum;
    shifted.getPrecursors()[0].setMZ(peptide.getMZ(2) + row.shift / 2);
    for (const int candidates : {1, 10})
    {
      SearchIndex index(with(exact, {{"modifications:variable", Names{}}, {"precursor:mass_tolerance_unit", "Da"}, {"precursor:mass_tolerance_lower", 0.7}, {"precursor:mass_tolerance_upper", 0.7},
                                     {"precursor:isotope_error_min", row.least}, {"precursor:isotope_error_max", row.most}, {"scoring:max_candidates_per_spectrum", candidates}}), db);
      const SearchIndex::Hits hits = SearchIndex::plain(index.query(shifted, db));
      cases.check(row.name + ", hits", hits.size(), min<size_t>(candidates, 2));
      if (!hits.empty()) { cases.check(row.name + ", the first", get<2>(hits[0]), row.kept); }
    }
  }
  // -1 and 1: two peptides, L and I, one neutron beside the precursor on either side
  const Database two{{"P", "", "THQPSANLDIK"}, {"Q", "", "THQPSANIDLK"}};
  SearchIndex index(with(exact, {{"modifications:variable", Names{}}, {"precursor:isotope_error_min", -1}, {"precursor:isotope_error_max", 1}, {"scoring:max_candidates_per_spectrum", 1}}), two);
  for (const int error : {-1, 1})
  {
    spectrum.getPrecursors()[0].setMZ(peptide.getMZ(2) - error * Constants::C13C12_MASSDIFF_U / 2);
    const SearchIndex::Hits hits = SearchIndex::plain(index.query(spectrum, two));
    cases.check("only at " + to_string(error), hits.empty() ? 99 : get<2>(hits[0]), error);
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((the features of a PSM, against values by hand))
{
  // The precursor is the first 13C peak, 2 ppm too heavy; the spectrum has b4, y7 to y10 (3 ppm too heavy), one peak between b2 (276.134)
  // and y2 (276.155), and 4 other peaks, all of the same intensity. y9 is b9 too, as F + Q weigh as much as E + K + water
  namespace Name = Constants::UserParam;
  const AASequence peptide = AASequence::fromString("FQPSANLDIEK");
  const auto b = [&](Size n) { return peptide.getPrefix(n).getMZ(1, Residue::BIon); };
  const auto y = [&](Size n) { return peptide.getSuffix(n).getMZ(1, Residue::YIon); };
  MSSpectrum spectrum;
  spectrum.setMSLevel(2);
  for (const double ion : {b(4), y(7), y(8), y(9), y(10)}) { spectrum.emplace_back(ion * (1 + 3e-6), 100.0f); }
  for (const double other : {(b(2) + y(2)) / 2, 300.6, 480.6, 700.6, 900.6}) { spectrum.emplace_back(other, 100.0f); }
  spectrum.sortByPosition();
  Precursor precursor;
  precursor.setCharge(2);
  precursor.setMZ(peptide.getMZ(2) * (1 + 2e-6) + Constants::C13C12_MASSDIFF_U / 2);
  spectrum.setPrecursors({precursor});
  Cases cases;
  for (const Names& annotations : {Names{"ALL"}, Names{Name::PRECURSOR_ERROR_PPM_USERPARAM, Name::FRAGMENT_ERROR_MEDIAN_PPM_USERPARAM, Name::NUM_MATCHED_PEAKS, Name::MATCHED_ION_CURRENT_FRACTION,
                                                         Name::LONGEST_PEPTIDE_ION_SEQUENCE, Name::COMPLEMENTARY_IONS_FRACTION}})
  {
    const Scorer algo(with(exact, {{"fragment:mass_tolerance", 60.0}, {"precursor:isotope_error_min", -1}, {"precursor:isotope_error_max", 1}, {"annotate:PSM", annotations}}));
    const PeptideIdentificationList psms = psmsOf(algo, spectraOf({spectrum}), {{"P", "", peptide.toString()}});
    ABORT_IF(psms.size() != 1 || psms[0].getHits().empty())
    for (const auto& [name, expected] : vector<pair<string, double>>{
           {Name::ISOTOPE_ERROR, 1},
           {Name::PRECURSOR_ERROR_PPM_USERPARAM, 2},
           {Name::FRAGMENT_ERROR_MEDIAN_PPM_USERPARAM, 3},
           {Name::NUM_MATCHED_PEAKS, 8},                  // (ions: b2, b4, b9, y2, y7 to y10)
           {Name::MATCHED_ION_CURRENT_FRACTION, 0.6},     // (peaks: 6 of 10)
           {Name::LONGEST_PEPTIDE_ION_SEQUENCE, 4},       // y7 to y10
           {Name::COMPLEMENTARY_IONS_FRACTION, 0.3}})     // b2 with y9, b4 with y7, b9 with y2, of 10 bonds
    {
      const double value = psms[0].getHits()[0].getMetaValue(name, -1.0);
      cases.check(annotations[0] + ", " + name + " " + to_string(value), abs(value - expected) < 1e-4, true);
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION((an open search has one query per charge, no calibration, and gives the mass difference of each hit))
{
  const Settings open = with(exact, {{"precursor:mass_tolerance_unit", "Da"}, {"precursor:mass_tolerance_lower", 100.0}, {"precursor:mass_tolerance_upper", 100.0},
                                     {"precursor:isotope_error_min", -1}, {"precursor:isotope_error_max", 3}, {"calibration:enabled", "true"}});
  // A peptide with each mass difference, one of them modified by the search
  struct Row { string peptide; double difference; string found; };
  const vector<Row> rows{{"THQPSANLDIK", 0.0, "THQPSANLDIK"}, {"GWSADELK", 15.994915, "GWSADELK"}, {"QPFNQGTIDSYR", -17.026549, "QPFNQGTIDSYR"}, {"LEVMDNAK", 79.966331, "LEVMDNAK"},
                         {"SGMTDLEYR", 15.994915, "SGM(Oxidation)TDLEYR"}};
  Database db;
  vector<MSSpectrum> spectra;
  Random random(1);
  for (const Row& row : rows)
  {
    db.push_back({"P" + to_string(db.size()), "", row.peptide});
    MSSpectrum spectrum = probe(AASequence::fromString(row.found), 2, random);
    spectrum.getPrecursors()[0].setMZ(AASequence::fromString(row.peptide).getMZ(2) + row.difference / 2);
    spectra.push_back(spectrum);
  }
  MSSpectrum no_charge = spectra[0];
  no_charge.getPrecursors()[0].setCharge(0);
  spectra.push_back(no_charge);

  Cases cases;
  for (const int part : {0, 2}) // proteins; 0: the whole database
  {
    Messages log; // (the parameters are checked as they are set)
    const Scorer algo(with(open, {{"modifications:variable", Names{"Oxidation (M)"}}, {"database:chunk_size", part}}));
    PeakMap map = spectraOf(spectra);
    vector<ProteinIdentification> proteins;
    PeptideIdentificationList psms;
    const string way = part == 0 ? "whole, " : "in parts, ";
    cases.check(way + "exit code", int(algo.search(map, db, proteins, psms)), int(VerSEAlgorithm::ExitCodes::EXECUTION_OK));
    cases.check(way + "messages about isotope errors", log.count("Isotope-error iteration collapses to [0, 0]") > 0, true);
    cases.check(way + "messages about the calibration", log.count("calibration not applicable in open-search mode"), 1);
    ABORT_IF(proteins.size() != 1)
    vector<string> keys;
    proteins[0].getSearchParameters().getKeys(keys);
    cases.check(way + "results of a calibration", count_if(keys.begin(), keys.end(), [](const string& key) { return key.rfind("calibration:", 0) == 0; }), 0);
    cases.check(way + "PSMs", psms.size(), spectra.size());
    for (const PeptideIdentification& psm : psms)
    {
      const size_t i = stoul(psm.getSpectrumReference().substr(5)) - 1;
      const Row& row = rows[i % rows.size()];
      ABORT_IF(psm.getHits().empty())
      const PeptideHit& hit = psm.getHits()[0];
      const string name = way + "spectrum " + to_string(i);
      const double difference = hit.getMetaValue("DeltaMass"), expected = row.found == row.peptide ? row.difference : 0.0;
      cases.check(name + ", peptide", hit.getSequence().toString(), row.found);
      cases.check(name + ", isotope error", int(hit.getMetaValue(Constants::UserParam::ISOTOPE_ERROR)), 0);
      cases.check(name + ", charge", hit.getCharge(), 2);
      if (std::abs(difference - expected) > 1e-4) { cases.check(name + ", mass difference", difference, expected); }
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")

  // The candidates of a peptide: one at the charge given, one per charge without it (not times the isotope errors)
  Scorer::Found found(2);
  Scorer(open).find(spectraOf({spectra[0], no_charge}), {db[0]}, found);
  TEST_EQUAL(found.pools[0].count, 1)
  TEST_EQUAL(found.pools[1].count <= 3 && !found.hits[1].empty(), true)
}
END_SECTION

START_SECTION((the modification analysis of three files, one of them without a PSM))
{
  const Database db = proteins(100, 60, 111);
  const Scorer algo(with(exact, {{"precursor:mass_tolerance_unit", "Da"}, {"precursor:mass_tolerance_lower", 100.0}, {"precursor:mass_tolerance_upper", 100.0}}));
  FragmentIndex index;
  index.setParameters(algo.fragmentIndexParameters_());
  index.build(db);
  // @p n spectra of peptides with @p difference
  Random random(112);
  const auto file = [&](const size_t n, const double difference, size_t peptide)
  {
    vector<MSSpectrum> spectra;
    for (size_t i = 0; i < n; ++i, peptide += 7)
    {
      const AASequence sequence = index.reconstructModifiedSequence(index.getPeptides().at(peptide), db);
      spectra.push_back(probe(sequence, 2, random));
      spectra.back().getPrecursors()[0].setMZ(sequence.getMZ(2) + difference / 2);
    }
    return spectra;
  };
  vector<MSSpectrum> first = file(6, 15.994915, 10), third = file(8, 79.966331, 60);
  const vector<MSSpectrum> same = file(5, 0.0, 120);
  first.insert(first.end(), same.begin(), same.end());
  std::string database;
  NEW_TMP_FILE(database)
  database += ".fasta";
  FASTAFile().store(database, db);
  StringList files;
  for (const vector<MSSpectrum>& spectra : {first, vector<MSSpectrum>{peaksOf({150.5, 160.5, 170.5}, 1500.0f)}, third})
  {
    files.push_back(database + to_string(files.size()) + ".mzML");
    FileHandler().storeExperiment(files.back(), spectraOf(spectra), {FileTypes::MZML});
  }
  const auto result = algo.searchWithModificationAnalysis(files, database);
  ABORT_IF(result.per_file.size() != 3)
  TEST_EQUAL(result.per_file[0].peptide_ids.size(), 11)
  TEST_EQUAL(result.per_file[1].peptide_ids.size(), 0)
  TEST_EQUAL(result.per_file[2].peptide_ids.size(), 8)
  TEST_TRUE(result.per_file[1].exit_code == VerSEAlgorithm::ExitCodes::EXECUTION_OK)
  TEST_TRUE(result.aggregate.is_open_search)
  const auto& masses = result.aggregate.modification_analysis.delta_mass_stats;
  TEST_EQUAL(masses.total_psms, 19)
  TEST_EQUAL(masses.unmodified_psms, 5)
  TEST_EQUAL(masses.modified_psms, 14)
  map<int, int> counts;
  for (const auto& entry : masses.entries) { counts[int(std::lround(entry.delta_mass))] += entry.count; }
  TEST_EQUAL(counts[16], 6)
  TEST_EQUAL(counts[80], 8)
  TEST_EQUAL(result.per_file[1].modification_analysis.delta_mass_stats.total_psms, 0)
}
END_SECTION

START_SECTION((a peak whose intensity is infinite or not a number counts as none))
{
  const Database db = proteins(100, 60, 121);
  const Scorer algo(exact);
  FragmentIndex index;
  index.setParameters(algo.fragmentIndexParameters_());
  index.build(db);
  const auto found = [&](const vector<MSSpectrum>& spectra)
  {
    ostringstream s;
    for (const PeptideIdentification& psm : psmsOf(algo, spectraOf(spectra), db))
    {
      s << psm.getSpectrumReference() << ' ';
      for (const PeptideHit& hit : psm.getHits()) { s << hit.getSequence().toString() << ' ' << hit.getScore() << '\n'; }
    }
    return s.str();
  };
  Random random(122);
  vector<MSSpectrum> without;
  for (size_t i = 0; i < 9; ++i) { without.push_back(probe(index.reconstructModifiedSequence(index.getPeptides().at(10 + 20 * i), db), 2, random)); }
  const float inf = numeric_limits<float>::infinity();
  Cases cases;
  for (const float intensity : {inf, -inf, numeric_limits<float>::quiet_NaN()})
  {
    // before, between and after the ions, or an ion itself (which the other spectrum does not have then)
    vector<MSSpectrum> spectra = without, expected = without;
    for (size_t i = 0; i < spectra.size(); ++i)
    {
      if (i < 6) { spectra[i].emplace_back(vector<double>{110.0, 500.123, 1999.0}[i % 3], intensity); }
      else
      {
        spectra[i][i].setIntensity(intensity);
        expected[i].erase(expected[i].begin() + i);
      }
      spectra[i].sortByPosition();
    }
    const string want = found(expected);
    cases.check("intensity " + to_string(intensity), found(spectra), want);
    cases.check("PSMs", size_t(count(want.begin(), want.end(), '\n')), spectra.size());
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

END_TEST
