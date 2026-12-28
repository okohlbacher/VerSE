// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer: Oliver Kohlbacher $
// $Authors: Oliver Kohlbacher $
// --------------------------------------------------------------------------

#pragma once

// Inputs for the search for candidates, all generated, each with the digest of its hits: for the search on the CPU with and without
// fragments (VerSESearchMatrix_test) and for the devices, which have to give the same hits.
// - matrixCases(): the settings of a search, every value of one with every value of each other one
// - kernelCases(): the borders of the kernels

#include <OpenMS/VerSETestHelpers.h>
#include <OpenMS/MATH/MathFunctions.h>

#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <tuple>
#include <utility>

namespace OpenMS::VerSETest
{
  using Settings = std::vector<std::pair<std::string, ParamValue>>;
  using Database = std::vector<FASTAFile::FASTAEntry>;
  using Names = std::vector<std::string>;

  /// @p settings, and those of @p changes in their place
  inline Settings with(Settings settings, const Settings& changes)
  {
    settings.insert(settings.end(), changes.begin(), changes.end()); // (the last value of a parameter counts)
    return settings;
  }

  /// An index on the CPU, with or without fragments, whose fragments a test can read
  class SearchIndex : public FragmentIndex
  {
  public:
    using FragmentIndex::gpuTestHooks_;
    using FragmentIndex::MassBins;
    using FragmentIndex::buildBin;
    using FragmentIndex::partition;
    using FragmentIndex::routes;
    using Hits = std::vector<std::tuple<size_t, uint32_t, int, int>>; ///< peptide, matches, isotope error and charge, the best first

    SearchIndex() = default;
    SearchIndex(const Settings& settings, const Database& db, bool with_fragments = true)
    {
      Param p = getParameters();
      for (const auto& [name, value] : settings) { p.setValue(name, value); }
      p.setValue("gpu", "off");
      setParameters(p);
      gpuTestHooks_().host_without_fragments = !with_fragments;
      build(db);
      gpuTestHooks_().host_without_fragments = false;
    }

    static Hits plain(const SpectrumMatchesTopN& sms)
    {
      Hits hits;
      for (const SpectrumMatch& hit : sms.hits_) { hits.emplace_back(hit.peptide_idx_, hit.num_matched_, hit.isotope_error_, hit.precursor_charge_); }
      return hits;
    }

    SpectrumMatchesTopN query(const MSSpectrum& spectrum, const Database& db, bool electron = false)
    {
      SpectrumMatchesTopN sms;
      querySpectrum(spectrum, db, sms, electron);
      return sms;
    }

    /// The lowest m/z of each bucket of fragments
    const std::vector<float>& bucketMinima() const { return bucket_min_mz_; }

    /// The m/z of the fragments of @p peptide, ascending
    std::vector<float> fragmentsOf(size_t peptide, bool electron = false)
    {
      sortByPeptide_();
      const ByPeptide& of = electron ? electron_ : standard_;
      return {of.mz.begin() + of.start.at(peptide), of.mz.begin() + of.start.at(peptide + 1)};
    }

    /// The hits of @p spectrum, found by comparing every peak at every fragment charge with every fragment of every peptide whose mass
    /// fits, and ordered by the rules in the documentation of the search
    Hits allPairs(const MSSpectrum& spectrum, bool electron = false)
    {
      sortByPeptide_();
      const Param& p = getParameters();
      const auto number = [&p](const char* name) { return float(double(p.getValue(name))); };
      const auto integer = [&p](const char* name) { return int(p.getValue(name)); };
      const bool ppm = p.getValue("precursor:mass_tolerance_unit") == "ppm", fragment_ppm = p.getValue("fragment:mass_tolerance_unit") == "ppm";
      const float lower = number("precursor:mass_tolerance_lower"), upper = number("precursor:mass_tolerance_upper"), tolerance = number("fragment:mass_tolerance");
      const bool open = isOpenSearchMode(lower, upper, ppm);
      const Precursor& precursor = spectrum.getPrecursors()[0];
      std::vector<uint16_t> charges;
      precursorCharges(precursor, integer("precursor:min_charge"), integer("precursor:max_charge"), charges, p.getValue("precursor:recorded_charge_outside_range") == "search");
      Hits hits;
      for (const uint16_t charge : charges)
      {
        std::vector<std::pair<float, float>> windows;
        for (int z = 1; z <= std::min<int>(charge, integer("fragment:max_charge")); ++z)
        {
          for (const Peak1D& peak : spectrum)
          {
            const float mz = peak.getMZ() * float(z) - (z - 1) * Constants::PROTON_MASS_U;
            const float half = fragment_ppm ? Math::ppmToMass(tolerance, mz) : tolerance;
            if (std::isfinite(mz)) { windows.emplace_back(mz - half, mz + half); }
          }
        }
        const float mass = float(precursor.getMZ()) * charge - (charge - 1) * Constants::PROTON_MASS_U;
        for (int isotope = open ? 0 : integer("precursor:isotope_error_min"); isotope <= (open ? 0 : integer("precursor:isotope_error_max")); ++isotope)
        {
          const float shifted = mass + float(isotope) * float(Constants::C13C12_MASSDIFF_U);
          const float lowest = shifted + (ppm ? -Math::ppmToMass(lower, shifted) : -lower), highest = shifted + (ppm ? Math::ppmToMass(upper, shifted) : upper);
          for (size_t i = 0; i < fi_peptides_.size(); ++i)
          {
            if (!(fi_peptides_[i].precursor_mz_ >= lowest && fi_peptides_[i].precursor_mz_ <= highest)) { continue; }
            uint32_t matches = 0;
            for (const ByPeptide* of : {&standard_, &electron_})
            {
              if (of == &electron_ && !electron) { continue; }
              for (size_t f = of->start[i]; f < of->start[i + 1]; ++f)
              {
                for (const auto& [from, to] : windows) { matches += of->mz[f] >= from && of->mz[f] <= to; }
              }
            }
            if (matches >= std::max(1u, uint32_t(integer("fragment:min_matched_ions")))) { hits.emplace_back(i, matches, isotope, charge); }
          }
        }
      }
      std::sort(hits.begin(), hits.end(), before);
      hits.resize(std::min(hits.size(), size_t(integer("scoring:max_candidates_per_spectrum"))));
      return hits;
    }

    /// More matches, the isotope error closer to 0, the negative one of two, the lower charge, the lighter peptide
    static bool before(const Hits::value_type& a, const Hits::value_type& b)
    {
      const auto rank = [](const Hits::value_type& hit)
      { return std::tuple(-int64_t(std::get<1>(hit)), std::abs(std::get<2>(hit)), std::get<2>(hit), std::get<3>(hit), std::get<0>(hit)); };
      return rank(a) < rank(b);
    }

  private:
    struct ByPeptide
    {
      std::vector<size_t> start;
      std::vector<float> mz;
    };

    void sortByPeptide_()
    {
      if (!standard_.start.empty()) { return; }
      for (const auto& [fragments, of] : {std::pair{&fi_fragments_, &standard_}, std::pair{&electron_fragments_, &electron_}})
      {
        of->start.assign(fi_peptides_.size() + 2, 0);
        for (const Fragment& f : *fragments) { ++of->start[f.peptide_idx_ + 2]; }
        std::partial_sum(of->start.begin(), of->start.end(), of->start.begin());
        of->mz.resize(fragments->size());
        for (const Fragment& f : *fragments) { of->mz[of->start[f.peptide_idx_ + 1]++] = f.fragment_mz_; }
        for (size_t i = 0; i < fi_peptides_.size(); ++i) { std::sort(of->mz.begin() + of->start[i], of->mz.begin() + of->start[i + 1]); }
      }
    }

    ByPeptide standard_, electron_;
  };

  struct SearchCase
  {
    std::string name;
    std::string digest; ///< of the hits of all spectra (hitDigest())
    Settings settings;  ///< of FragmentIndex
    Database db;
    std::vector<MSSpectrum> spectra;
    std::vector<char> electron; ///< the spectra searched with the c and z+1 ions as well (empty: none)
    bool electronSpectrum(size_t i) const { return !electron.empty() && electron[i]; }
  };

  /// The hits of all spectra of @p c as text: the same with every way of searching, on every platform
  inline std::string hitDigest(const SearchCase& c, const std::vector<FragmentIndex::SpectrumMatchesTopN>& sms, const FragmentIndex& index)
  {
    std::vector<std::string> lines;
    for (size_t i = 0; i < sms.size(); ++i) { addHits(lines, std::to_string(i), sms[i], index, c.db); }
    return digest(lines);
  }

  /// The digest of the hits of a case, by its name: if the hits change on purpose, those that the failing test names
  inline std::string storedDigest(const std::string& name)
  {
    static const std::map<std::string, std::string> digests{
      {"matrix 0", "57ede86ef0b7d135"}, {"matrix 1", "4a22235b646852c3"}, {"matrix 2", "54e7063f1813fc5"}, {"matrix 3", "af65b6fe50bbcdcd"},
      {"matrix 4", "709da525ce1170bc"}, {"matrix 5", "e39f461f93e8f68e"}, {"matrix 6", "e0e2dbc97bb20fd6"}, {"matrix 7", "23eab66747ec82ed"},
      {"matrix 8", "d0e4c1423001ed9e"}, {"matrix 9", "8c61aa2ee6920be6"}, {"matrix 10", "7a80d1bfdf2e272b"}, {"matrix 11", "2d85ee874d5e5d91"},
      {"matrix 12", "215f2f5937b66d50"}, {"matrix 13", "8ac512f9d418a36a"}, {"matrix 14", "cfdac646ae173794"}, {"matrix 15", "2a8a4af7d7e2f3ad"},
      {"matrix 16", "36fe45e034d27d1b"}, {"matrix 17", "b844af4f5e8aac7e"}, {"matrix 18", "be4687e4748ef77c"}, {"matrix 19", "25f7b400ff594f0c"},
      {"matrix 20", "81577431adb71188"}, {"matrix 21", "a85165a653f6b9d4"}, {"matrix 22", "3491187e07a0d55c"}, {"matrix 23", "ba1fab9c31455455"},
      {"matrix 24", "c3cd12358b52cff6"}, {"matrix 25", "52517b9e4d57e828"}, {"matrix 26", "1fc9605cf9c7dd5a"}, {"tiles", "af29481ff764b7b8"},
      {"buckets at 0 ppm", "8145799210aa9455"}, {"buckets at 20 ppm", "9640ea65be48b928"}, {"buckets at 1500000 ppm", "f4ffb6acd0d30b93"},
      {"open bounds ppm", "b600d7d5f57cb198"}, {"open bounds Da", "63ce5ff5dc490cfe"}, {"closed bounds ppm", "dcb37372d3ce259a"},
      {"closed bounds Da", "dcb37372d3ce259a"}, {"closed bounds of one float", "a9d721130e00fb5d"},
      {"254 to 1000 matches, at least 1", "e90df42eb1662761"}, {"254 to 1000 matches, at least 255", "2923c093750c05c3"},
      {"ties, open", "67b8431e60cae927"}, {"ties, closed", "67b8431e60cae927"}, {"65535 matches", "3c0d5fbfffefd35c"},
      {"65536 matches", "44983c62ad5ad0e8"}, {"0 to 30000 windows", "db5825fe1aebe6e5"}, {"1, 16384 and 16385 peptides", "644c7c7ac66f5c18"},
      {"charge series", "b7b26ce00af670ea"}, {"peaks to clean", "857a1fe61abd97bf"}, {"HCD, ETD and EThcD", "c5e26e28f98949"},
      {"55 bins", "a6f2df400de20115"}, {"56 bins", "a6f2df400de20115"}, {"57 bins", "a6f2df400de20115"}, {"62 bins", "a100ad1faad9c894"},
      {"63 bins", "a100ad1faad9c894"}, {"64 bins", "a100ad1faad9c894"}, {"no peptides modified", "24b6e444e9c25c7b"},
      {"few peptides modified", "752456a390839252"}, {"most peptides modified", "827c928013d293db"},
      {"two modifications of one mass", "b79695b599de1a1d"}, {"every fragment of 2000 peptides", "8ec9a17f4b8bbfeb"},
      {"sites, M clipped", "9ba327903a7156f7"}, {"sites", "3addce15889ac427"}, {"ions from 2", "b6bb56f9f6bb59d5"},
      {"ions from 3", "1a21f6e0718ecc41"}, {"a ions", "6fe7d4dd173a2c9c"}, {"b ions", "b5b297c8ea33415a"}, {"c ions", "1f5e7368f6612781"},
      {"x ions", "6d13011804cb4028"}, {"y ions", "571db542c417286e"}, {"z ions", "571db542c417286e"}, {"z+1 ions", "571db542c417286e"},
      {"all ions from m/z 500 to 520", "2cbfe62aabc20f9c"}, {"ions from m/z 1 to 8000", "a88d3fd5873dc4e7"}, {"ions from m/z 0", "4607ff27a5bc4387"},
      {"31 to 33 sites", "ddb1a70e1d1b9597"}, {"modifications that are not decoded", "fde910b59c9edf0e"},
      {"five modifications of a residue", "f772caf5c6fec4d9"}, {"heavy peptides", "50f5682795d290f2"}};
    const auto found = digests.find(name);
    return found == digests.end() ? "not stored" : found->second;
  }

  /// Number @p n (0 to 26) of the matrix: 13 settings with 3 values each. The runs of the orthogonal array OA(27, 13, 3, 2) have any two
  /// values of any two settings together in 3 of the 27 cases. (Setting f is a direction of the space of 3 digits: the value is the
  /// product with the digits of n, modulo 3.)
  inline SearchCase matrixCase(const size_t n)
  {
    static const int directions[13][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 0}, {1, 2, 0}, {1, 0, 1}, {1, 0, 2},
                                          {0, 1, 1}, {0, 1, 2}, {1, 1, 1}, {1, 1, 2}, {1, 2, 1}, {1, 2, 2}};
    int next = 0;
    const auto value = [&]() // of the next setting
    {
      const int* d = directions[next++];
      return size_t(d[0] * int(n % 3) + d[1] * int(n / 3 % 3) + d[2] * int(n / 9)) % 3;
    };
    const size_t specificity = value(), series = value(), electron = value(), fragment_charge = value();
    SearchCase c;
    c.name = "matrix " + std::to_string(n);
    c.digest = storedDigest(c.name);
    c.settings = with({{"peptide:enzyme_specificity", Names{"full", "semi", "none"}[specificity]},
                       {"peptide:max_size", std::vector<int>{40, 20, 11}[specificity]},
                       {"peptide:deduplicate", n % 2 ? "true" : "false"},
                       {"ions:electron_ions", electron ? "true" : "false"},
                       {"fragment:max_charge", int(fragment_charge) + 1}},
                      std::vector<Settings>{{}, {{"ions:add_a_ions", "true"}, {"ions:add_x_ions", "true"}},
                                            {{"ions:add_b_ions", "false"}, {"ions:add_y_ions", "false"}, {"ions:add_c_ions", "true"}, {"ions:add_z_ions", "true"}}}[series]);
    const std::vector<std::vector<Settings>> others{
      {{{"peptide:missed_cleavages", 0}}, {{"peptide:missed_cleavages", 1}}, {{"peptide:missed_cleavages", 2}}},
      {{{"modifications:variable", Names{}}},
       {{"modifications:variable", Names{"Oxidation (M)"}}},
       {{"modifications:variable", Names{"Oxidation (M)", "Phospho (S)", "Acetyl (Protein N-term)", "Gln->pyro-Glu (N-term Q)"}}}},
      {{{"modifications:fixed", Names{}}},
       {{"modifications:fixed", Names{"Carbamidomethyl (C)"}}},
       {{"modifications:fixed", Names{"Carbamidomethyl (C)", "TMT6plex (K)", "TMT6plex (N-term)"}}}},
      {{{"precursor:mass_tolerance_lower", 10.0}, {"precursor:mass_tolerance_upper", 10.0}, {"precursor:mass_tolerance_unit", "ppm"}},
       {{"precursor:mass_tolerance_lower", 0.0}, {"precursor:mass_tolerance_upper", 0.6}, {"precursor:mass_tolerance_unit", "Da"}},
       {{"precursor:mass_tolerance_lower", 1.0}, {"precursor:mass_tolerance_upper", 20.0}, {"precursor:mass_tolerance_unit", "Da"}}}, // (open)
      {{{"fragment:mass_tolerance", 10.0}, {"fragment:mass_tolerance_unit", "ppm"}},
       {{"fragment:mass_tolerance", 0.02}, {"fragment:mass_tolerance_unit", "Da"}},
       {{"fragment:mass_tolerance", 0.4}, {"fragment:mass_tolerance_unit", "Da"}}},
      {{{"precursor:isotope_error_min", 0}, {"precursor:isotope_error_max", 0}},
       {{"precursor:isotope_error_min", -2}, {"precursor:isotope_error_max", 0}},
       {{"precursor:isotope_error_min", -1}, {"precursor:isotope_error_max", 3}}},
      {{{"precursor:min_charge", 2}, {"precursor:max_charge", 3}},
       {{"precursor:min_charge", 1}, {"precursor:max_charge", 4}},
       {{"precursor:min_charge", 2}, {"precursor:max_charge", 2}, {"precursor:recorded_charge_outside_range", "search"}}},
      {{{"scoring:max_candidates_per_spectrum", 1}}, {{"scoring:max_candidates_per_spectrum", 10}}, {{"scoring:max_candidates_per_spectrum", 100}}},
      {{{"fragment:min_matched_ions", 0}}, {{"fragment:min_matched_ions", 3}}, {{"fragment:min_matched_ions", 6}}}};
    for (const std::vector<Settings>& values : others) { c.settings = with(c.settings, values[value()]); }

    c.db = proteins(300, 45, 100 + n);
    const SearchIndex index(c.settings, c.db);
    TheoreticalSpectrumGenerator generator;
    Param ions = generator.getParameters();
    for (const char* ion : {"a", "b", "c", "x", "y", "z"}) { ions.setValue(std::string("add_") + ion + "_ions", index.getParameters().getValue(std::string("ions:add_") + ion + "_ions")); }
    ions.setValue("add_first_prefix_ion", "true");
    generator.setParameters(ions);
    Random random(200 + n);
    for (size_t i = 0; i < 400; ++i)
    {
      const AASequence sequence = index.reconstructModifiedSequence(index.getPeptides()[random.below(index.getPeptides().size())], c.db);
      const int charge = 1 + int(random.below(4)), isotope = int(random.below(6)) - 2;
      MSSpectrum spectrum = probe(sequence, charge, random, 2 + random.below(3), 10, generator, charge > 2 ? 2 : 1);
      Precursor& precursor = spectrum.getPrecursors()[0];
      if (i % 3 == 0) { precursor.setMZ(precursor.getMZ() - isotope * Constants::C13C12_MASSDIFF_U / charge); }
      if (i % 5 == 0) { precursor.setCharge(0); } // (not known)
      c.spectra.push_back(spectrum);
      c.electron.push_back(electron == 2 || (electron == 1 && i % 3 == 1));
    }
    return c;
  }
  /// Proteins of the tryptic @p peptide one after the other, @p n times in all
  inline void repeat(Database& db, const std::string& peptide, size_t n)
  {
    for (size_t most = 60000 / peptide.size(); n > 0; n -= std::min(n, most))
    {
      std::string sequence;
      for (size_t i = 0; i < std::min(n, most); ++i) { sequence += peptide; }
      db.push_back({"R" + std::to_string(db.size()), "", sequence});
    }
  }

  /// Proteins of @p n tryptic peptides of @p length residues of @p residues and a K
  inline void addTryptic(Database& db, size_t n, size_t length, Random& random, const std::string& residues = "ACDEFGHILMNQSTVWY")
  {
    for (size_t i = 0; i < n; i += 100)
    {
      std::string sequence;
      for (size_t k = 0; k < std::min<size_t>(100, n - i); ++k)
      {
        for (size_t r = 1; r < length; ++r) { sequence += residues[random.below(residues.size())]; }
        sequence += 'K';
      }
      db.push_back({"T" + std::to_string(db.size()), "", sequence});
    }
  }

  /// An MS2 spectrum of @p mz for the precursor of @p mass (M+H)+ at @p charge
  inline MSSpectrum peaksOf(const std::vector<double>& mz, float mass, int charge = 2)
  {
    MSSpectrum spectrum;
    for (const double m : mz) { spectrum.emplace_back(m, 10.0f); }
    Precursor precursor;
    precursor.setCharge(charge);
    precursor.setMZ((double(mass) + (charge - 1) * Constants::PROTON_MASS_U) / charge);
    spectrum.setPrecursors({precursor});
    spectrum.setMSLevel(2);
    return spectrum;
  }

  /// @p x moved by @p steps floats
  inline float stepsFrom(float x, int steps)
  {
    for (; steps > 0; --steps) { x = std::nextafter(x, std::numeric_limits<float>::infinity()); }
    for (; steps < 0; ++steps) { x = std::nextafter(x, -std::numeric_limits<float>::infinity()); }
    return x;
  }

  /// The spectra of @p peptide of @p c.db with a window that begins or ends at every fragment, or one float beside it
  inline void addBounds(SearchCase& c, SearchIndex& index, size_t peptide, float tolerance, bool ppm)
  {
    const float mass = index.getPeptides().at(peptide).precursor_mz_;
    for (const int side : {-1, 1})
    {
      for (const int steps : {-1, 0, 1})
      {
        std::vector<double> mz;
        for (const float f : index.fragmentsOf(peptide)) { mz.push_back(stepsFrom(f + side * (ppm ? f * tolerance * 1e-6f : tolerance), steps)); }
        std::sort(mz.begin(), mz.end());
        c.spectra.push_back(peaksOf(mz, mass));
      }
    }
  }

  /// The cases at the borders of the kernels: numbers of windows, peptides, matches, ties and modifications
  inline std::vector<SearchCase> kernelCases()
  {
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    const Settings plain{{"modifications:fixed", Names{}}, {"modifications:variable", Names{}}, {"peptide:missed_cleavages", 0}, {"peptide:max_size", 0},
                         {"fragment:min_matched_ions", 1}, {"fragment:min_ion_index", 0}, {"fragment:max_charge", 1}, {"precursor:min_charge", 1},
                         {"precursor:max_charge", 5}, {"precursor:isotope_error_min", 0}, {"precursor:isotope_error_max", 0},
                         {"fragment:mass_tolerance", 0.02}, {"fragment:mass_tolerance_unit", "Da"}, {"scoring:max_candidates_per_spectrum", 4}};
    const Settings open{{"precursor:mass_tolerance_lower", 100.0}, {"precursor:mass_tolerance_upper", 500.0}, {"precursor:mass_tolerance_unit", "Da"}};
    const Settings wide{{"precursor:mass_tolerance_lower", 0.6}, {"precursor:mass_tolerance_upper", 0.6}, {"precursor:mass_tolerance_unit", "Da"}}; // (closed)
    const auto fragment_ppm = [](double tolerance) { return Settings{{"fragment:mass_tolerance", tolerance}, {"fragment:mass_tolerance_unit", "ppm"}}; };
    const auto variable = [](const Names& names, int most) { return Settings{{"modifications:variable", names}, {"modifications:variable_max_per_peptide", most}}; };

    std::vector<SearchCase> cases;
    const auto add = [&cases](const std::string& name, const Settings& settings, const Database& db, const auto& fill)
    {
      SearchCase c{name, storedDigest(name), settings, db, {}, {}};
      SearchIndex index(settings, db);
      fill(c, index);
      cases.push_back(std::move(c));
    };
    // @p n spectra of peptides from all of the index, with @p noise further peaks
    const auto probes = [](size_t n, Size noise = 5, int charge = 2, int fragment_charge = 1)
    {
      return [=](SearchCase& c, SearchIndex& index)
      {
        Random random(n + noise);
        for (size_t i = 0; i < n; ++i)
        {
          const FragmentIndex::Peptide& peptide = index.getPeptides().at(random.below(index.getPeptides().size()));
          c.spectra.push_back(probe(index.reconstructModifiedSequence(peptide, c.db), charge, random, 4, noise, TheoreticalSpectrumGenerator(), fragment_charge));
        }
      };
    };
    // the peaks of @p copies spectra of @p peptide in one
    const auto copies = [](const std::string& peptide, size_t copies)
    {
      Random random(1);
      MSSpectrum spectrum = probe(AASequence::fromString(peptide), 2, random);
      const MSSpectrum one = spectrum;
      for (size_t i = 1; i < copies; ++i) { spectrum.insert(spectrum.end(), one.begin(), one.end()); }
      spectrum.sortByPosition();
      return spectrum;
    };
    Random random(7);
    const Database mixed = proteins(300, 60, 3);

    // ---- the index of the open search ----
    {
      Database db; // over 3 tiles of 32,768 peptides; those of 7 residues have no fragment
      addTryptic(db, 40000, 7, random, "AGSV");
      addTryptic(db, 60000, 20, random);
      add("tiles", with(with(plain, open), {{"fragment:min_ion_index", 6}, {"peptide:min_size", 7}}), db, probes(12));
    }
    for (const double ppm : {0.0, 20.0, 1.5e6}) // (the last one: windows from below 0)
    {
      add("buckets at " + std::to_string(int(ppm)) + " ppm", with(with(plain, open), fragment_ppm(ppm)), mixed,
          [&](SearchCase& c, SearchIndex& index)
          {
            const std::vector<float>& minima = index.bucketMinima();
            std::vector<double> all{-inf};
            for (const float mz : {minima[0] - 1.0f, minima[0], stepsFrom(minima[1], -1), minima[1], minima[2], minima.back(), minima.back() + 5000.0f})
            {
              c.spectra.push_back(peaksOf({mz}, 1500.0f));
              all.push_back(mz);
            }
            all.push_back(inf);
            c.spectra.push_back(peaksOf(all, 1500.0f));
            all.push_back(nan);
            c.spectra.push_back(peaksOf(all, 1500.0f));
          });
    }
    // ---- the bounds of the windows, bit by bit ----
    for (const bool is_open : {true, false})
    {
      for (const bool ppm : {true, false})
      {
        const std::string name = std::string(is_open ? "open" : "closed") + " bounds " + (ppm ? "ppm" : "Da");
        add(name, with(with(plain, is_open ? open : wide), ppm ? fragment_ppm(10) : Settings{}), mixed,
            [&](SearchCase& c, SearchIndex& index) { for (const size_t peptide : {100, 500, 900}) { addBounds(c, index, peptide, ppm ? 10.0f : 0.02f, ppm); } });
      }
    }
    add("closed bounds of one float", with(with(plain, wide), {{"fragment:mass_tolerance", 1e-6}}), mixed,
        [](SearchCase& c, SearchIndex& index) { for (const size_t peptide : {100, 500, 900}) { addBounds(c, index, peptide, 1e-6f, false); } });
    // ---- numbers of matches, ties ----
    for (const int least : {1, 255})
    {
      add("254 to 1000 matches, at least " + std::to_string(least), with(with(plain, open), {{"fragment:min_matched_ions", least}}), mixed,
          [](SearchCase& c, SearchIndex& index)
          {
            for (const size_t n : {254, 255, 256, 1000}) { c.spectra.push_back(peaksOf(std::vector<double>(n, index.fragmentsOf(900)[3]), index.getPeptides().at(900).precursor_mz_)); }
          });
    }
    for (const bool is_open : {true, false})
    {
      Database db; // equal counts over several tiles, slices and jobs; two better ones at the end
      repeat(db, "LNDTSVGEK", 70000);
      repeat(db, "NLDTSVGEK", 2);
      add(is_open ? "ties, open" : "ties, closed", with(plain, is_open ? open : wide), db, [&](SearchCase& c, SearchIndex&)
          {
            c.spectra = {copies("LNDTSVGEK", 1), copies("NLDTSVGEK", 1), copies("GEVSTDNLK", 1), copies("LNDTSVGEK", 20), copies("NLDTSVGEK", 40)}; // (up to 16, then more than 255 matches)
          });
    }
    for (const int matches : {65535, 65536})
    {
      const size_t fragments = matches == 65535 ? 15 : 16;
      Database db; // (every window holds every fragment)
      addTryptic(db, 50, fragments + 1, random);
      add(std::to_string(matches) + " matches", with(with(plain, wide), {{"ions:add_y_ions", "false"}, {"fragment:mass_tolerance", 5000.0}, {"fragment:min_mz", 0}}), db,
          [&](SearchCase& c, SearchIndex& index) { c.spectra.push_back(peaksOf(std::vector<double>(matches / fragments, 500.0), index.getPeptides().at(20).precursor_mz_)); });
    }
    // ---- numbers of windows and of peptides ----
    add("0 to 30000 windows", with(plain, wide), mixed, [&](SearchCase& c, SearchIndex& index)
        {
          for (const size_t n : {100, 0, 512, 513, 1, 30000})
          {
            std::vector<double> mz;
            for (size_t i = 0; i < n; ++i) { mz.push_back(120.0 + double(random.below(2000000)) / 1000.0); }
            std::sort(mz.begin(), mz.end());
            c.spectra.push_back(peaksOf(mz, index.getPeptides().at(900).precursor_mz_));
          }
        });
    {
      Database db; // jobs of 16,384 peptides; the last peptide is at the end of the residues
      repeat(db, "LNDTSVGEK", 16384);
      repeat(db, "LNDTSVGEEK", 16385);
      repeat(db, "WLNDTSVGEEK", 1);
      add("1, 16384 and 16385 peptides", with(plain, wide), db, [&](SearchCase& c, SearchIndex&)
          { c.spectra = {copies("LNDTSVGEK", 1), copies("LNDTSVGEEK", 1), copies("WLNDTSVGEEK", 1), copies("WLNDTSVGEEK", 100)}; });
    }
    // ---- the peaks and the charges ----
    add("charge series", with(with(plain, wide), {{"fragment:max_charge", 3}}), mixed, [&](SearchCase& c, SearchIndex& index)
        {
          for (const int charge : {1, 2, 3, 5})
          {
            probes(3, 60, charge, 3)(c, index);
            MSSpectrum& last = c.spectra.back();
            for (size_t i = 0, n = last.size(); i < n; ++i) { last.emplace_back((last[i].getMZ() + Constants::PROTON_MASS_U) / 2, 5.0f); } // (of one mass at charge 1 and 2)
            last.sortByPosition();
          }
        });
    add("peaks to clean", with(plain, wide), mixed, [&](SearchCase& c, SearchIndex& index)
        {
          const float mass = index.getPeptides().at(900).precursor_mz_;
          std::vector<double> mz;
          for (const float f : index.fragmentsOf(900)) { mz.push_back(f); }
          c.spectra.push_back(peaksOf(mz, mass));
          c.spectra.push_back(peaksOf(std::vector<double>(mz.rbegin(), mz.rend()), mass)); // (not sorted)
          for (const double bad : {double(nan), double(inf), -double(inf), 1e300, -5.0, 0.0, 0.5, 100.0, 149.99, 2000.01, 5000.0})
          {
            for (const size_t at : {size_t(0), mz.size() / 2, mz.size()})
            {
              std::vector<double> with_bad = mz;
              with_bad.insert(with_bad.begin() + at, bad);
              c.spectra.push_back(peaksOf(with_bad, mass));
            }
          }
          for (const double tolerance : {0.0, 0.5, 1.0}) { c.spectra.push_back(peaksOf({150.0 - tolerance, 2000.0 + tolerance}, mass)); }
        });
    add("HCD, ETD and EThcD", with(with(plain, wide), {{"ions:electron_ions", "true"}}), mixed, [&](SearchCase& c, SearchIndex& index)
        {
          probes(30)(c, index);
          for (size_t i = 0; i < 30; ++i) { c.electron.push_back(i % 3 != 0); }
          TheoreticalSpectrumGenerator generator;
          Param ions = generator.getParameters();
          ions.setValue("add_c_ions", "true");
          ions.setValue("add_zp1_ions", "true");
          generator.setParameters(ions);
          for (size_t i = 1; i < 30; i += 3)
          { c.spectra[i] = probe(index.reconstructModifiedSequence(index.getPeptides().at(30 * i), c.db), 2, random, 3, 5, generator); }
        });
    for (const int bins : {55, 56, 57, 62, 63, 64}) // of a window: 2 x tolerance x 2^15
    {
      add(std::to_string(bins) + " bins", with(with(plain, wide), fragment_ppm(bins / 0.065536)), mixed, probes(20));
    }
    // ---- the modifications and the fragments ----
    for (const auto& [name, names, most] : std::vector<std::tuple<std::string, Names, int>>{
           {"no", {}, 2}, {"few", {"Oxidation (M)"}, 1}, {"most", {"Oxidation (M)", "Phospho (S)", "Phospho (T)", "Phospho (Y)", "Acetyl (N-term)"}, 3}})
    {
      add(name + " peptides modified", with(with(plain, wide), variable(names, most)), Database(mixed.begin(), mixed.begin() + 100), [&](SearchCase& c, SearchIndex& index)
          {
            probes(20)(c, index);
            probes(1, 3000)(c, index); // (dense)
          });
    }
    add("two modifications of one mass", with(with(plain, wide), variable({"Dimethyl (K)", "Ethyl (K)"}, 1)), mixed, probes(20));
    add("every fragment of 2000 peptides", with(with(plain, {{"fragment:mass_tolerance", 1e-6}}), variable({"Oxidation (M)", "Phospho (S)", "Phospho (T)", "Phospho (Y)", "Acetyl (N-term)"}, 2)), mixed,
        [](SearchCase& c, SearchIndex& index)
        {
          for (size_t i = 0, n = index.getPeptides().size(); i < 2000; ++i)
          {
            const std::vector<float> mz = index.fragmentsOf(i * n / 2000);
            c.spectra.push_back(peaksOf({mz.begin(), mz.end()}, index.getPeptides().at(i * n / 2000).precursor_mz_));
          }
        });
    for (const bool clip : {true, false})
    {
      Database db;
      for (const char* sequence : {"MSAMPLEK", "MSAMPLERMSAMPLEKTESTMEK", "MMSAMPLEKSLYMESK", "SAMPLEMRMSAMPLEM", "MASSESMEEK"}) { db.push_back({"S" + std::to_string(db.size()), "", sequence}); }
      add(clip ? "sites, M clipped" : "sites",
          with(with(plain, variable({"Acetyl (Protein N-term)", "Carbamyl (N-term)", "Amidated (Protein C-term)", "Label:18O(1) (C-term)", "Oxidation (M)", "Phospho (S)"}, 3)),
               {{"peptide:clip_nterm_methionine", clip ? "true" : "false"}, {"peptide:min_size", 5}}), db,
          [](SearchCase& c, SearchIndex& index)
          {
            for (size_t i = 0; i < index.getPeptides().size(); ++i)
            {
              const std::vector<float> mz = index.fragmentsOf(i);
              c.spectra.push_back(peaksOf({mz.begin(), mz.end()}, index.getPeptides().at(i).precursor_mz_));
            }
          });
    }
    for (const auto& [name, settings] : std::vector<std::tuple<std::string, Settings>>{
           {"ions from 2", {{"fragment:min_ion_index", 1}}},
           {"ions from 3", {{"fragment:min_ion_index", 2}}},
           {"a ions", {{"ions:add_y_ions", "false"}, {"ions:add_b_ions", "false"}, {"ions:add_a_ions", "true"}}},
           {"b ions", {{"ions:add_y_ions", "false"}}},
           {"c ions", {{"ions:add_y_ions", "false"}, {"ions:add_b_ions", "false"}, {"ions:add_c_ions", "true"}}},
           {"x ions", {{"ions:add_y_ions", "false"}, {"ions:add_b_ions", "false"}, {"ions:add_x_ions", "true"}}},
           {"y ions", {{"ions:add_b_ions", "false"}}},
           {"z ions", {{"ions:add_y_ions", "false"}, {"ions:add_b_ions", "false"}, {"ions:add_z_ions", "true"}}},
           {"z+1 ions", {{"ions:add_y_ions", "false"}, {"ions:add_b_ions", "false"}, {"ions:add_zp1_ions", "true"}}},
           {"all ions from m/z 500 to 520", {{"ions:add_a_ions", "true"}, {"ions:add_c_ions", "true"}, {"ions:add_x_ions", "true"}, {"ions:add_z_ions", "true"}, {"ions:add_zp1_ions", "true"}, {"fragment:min_mz", 500}, {"fragment:max_mz", 520}}},
           {"ions from m/z 1 to 8000", {{"fragment:min_mz", 1}, {"fragment:max_mz", 8000}}},
           {"ions from m/z 0", {{"fragment:min_mz", 0}}}})
    {
      add(name, with(with(plain, wide), settings), mixed, [](SearchCase& c, SearchIndex& index)
          {
            for (size_t i = 100; i < index.getPeptides().size(); i += 100)
            {
              const std::vector<float> mz = index.fragmentsOf(i);
              if (!mz.empty()) { c.spectra.push_back(peaksOf({mz.begin(), mz.end()}, index.getPeptides().at(i).precursor_mz_)); }
            }
          });
    }
    for (const auto& [name, sequences, names, most] : std::vector<std::tuple<std::string, Names, Names, int>>{
           {"31 to 33 sites", {std::string(31, 'S') + "AK", std::string(32, 'S') + "AK", std::string(33, 'S') + "AK"}, {"Phospho (S)"}, 1},
           {"modifications that are not decoded", {"MASSM" + std::string(57, 'A') + "K", "MASSM" + std::string(58, 'A') + "K", "MSMSMTEAMK", "QMSSK"},
            {"Acetyl (N-term)", "Carbamyl (N-term)", "Gln->pyro-Glu (N-term Q)", "Amidated (C-term)", "Oxidation (M)", "Phospho (S)"}, 4},
           {"five modifications of a residue", {"AALSKEEAK", "EEMTSAGK"}, {"Phospho (S)", "Acetyl (S)", "Methyl (S)", "Carbamyl (S)", "Sulfo (S)", "Dimethyl (K)"}, 2},
           {"heavy peptides", {std::string(59, 'W') + "K", std::string(100, 'W') + "M" + std::string(98, 'W') + "K"}, {"Dethiomethyl (M)"}, 1}})
    {
      Database db;
      for (const std::string& sequence : sequences) { db.push_back({"M" + std::to_string(db.size()), "", sequence}); }
      add(name, with(with(plain, variable(names, most)), {{"peptide:min_size", 5}, {"fragment:max_mz", 50000}, {"peptide:max_mass", 50000}}), db, [](SearchCase& c, SearchIndex& index)
          {
            const size_t n = index.getPeptides().size();
            for (size_t i = 0; i < n; i += 1 + n / 100)
            {
              const std::vector<float> mz = index.fragmentsOf(i);
              c.spectra.push_back(peaksOf({mz.begin(), mz.end()}, index.getPeptides().at(i).precursor_mz_));
            }
          });
    }
    return cases;
  }
}
