// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer: Oliver Kohlbacher $
// $Authors: Oliver Kohlbacher $
// --------------------------------------------------------------------------

#pragma once

// The cases of the kernels of the GPU search (CUDA and Metal): small searches, each made to drive some branches of the device code, which
// carry the same numbers there ("[B042]"; src/tests/verse/kernel-branches.tsv lists them). VerSEKernels_test searches each on the CPU,
// for a stored digest, and on the device, for the hits of the CPU.
//
// Most cases take the peaks of their spectra from the fragments of the CPU's own index, bit for bit, so that a count tells of each of them.

#include <OpenMS/VerSETestHelpers.h>

#include <OpenMS/CHEMISTRY/AASequence.h>
#include <OpenMS/CHEMISTRY/ModificationsDB.h>
#include <OpenMS/CHEMISTRY/ResidueDB.h>
#include <OpenMS/CONCEPT/Constants.h>
#include <OpenMS/KERNEL/MSExperiment.h>

#include <cmath>
#include <functional>
#include <limits>
#include <map>

namespace OpenMS::VerSETest
{
  /// A search of a case, and what is known of it on the device
  struct KernelInput
  {
    Param params = FragmentIndex().getParameters();
    std::vector<FASTAFile::FASTAEntry> db;
    MSExperiment spectra;
    std::vector<char> electron;          ///< per spectrum (empty: none is electron-activated)
    std::vector<float> then;             ///< the fragment tolerances of further queries, one after the other
    float min_mz = 0.0f, max_mz = 0.0f;  ///< of the fragments, where whole numbers (the parameters) do not do
    Size left = 0;                       ///< spectra with peaks that the device leaves to the CPU
    Size times = 1;                      ///< the device searches them so many times
    SignedSize undecoded = -1;           ///< peptides whose modifications the counting kernel takes from their slots (-1: not checked)
    int indexed = -1;                    ///< whether the device takes a fragment index if asked to (-1: not checked)
    std::string log;                     ///< what the log of the device says (empty: no failure)
    std::string index_log;               ///< likewise, if it was asked for a fragment index
    bool index_again = false;            ///< whether an index with the records on the device is used again after a tolerance that it does not take
    SignedSize jobs = -1, dense = 0;     ///< the blocks of the counting kernel, and those for many windows (CUDA; -1: not checked)
    Size batch_fault_every = 0;          ///< these two: hooks of the device
    Size open_buffer_fault = 0;

    /// Closed search of whole proteins, 0.001 Da for the fragments, without modifications but that of C, nor isotope errors
    KernelInput()
    {
      set("enzyme", "no cleavage");
      set("peptide:min_size", 1);
      set("peptide:max_size", 0);
      set("peptide:max_mass", 100000);
      set("peptide:clip_nterm_methionine", "false");
      set("modifications:variable", std::vector<std::string>{});
      set("precursor:min_charge", 1);
      set("precursor:mass_tolerance_lower", 5.0);
      set("precursor:mass_tolerance_upper", 5.0);
      set("precursor:isotope_error_min", 0);
      set("precursor:isotope_error_max", 0);
      set("fragment:mass_tolerance", 0.001);
      set("fragment:mass_tolerance_unit", "Da");
      set("fragment:max_charge", 1);
      set("fragment:min_ion_index", 0);
      set("fragment:min_matched_ions", 1);
    }

    void set(const std::string& name, const ParamValue& value) { params.setValue(name, value); }

    /// Open search from @p lower Da below to @p upper Da above
    void open(double lower, double upper)
    {
      set("precursor:mass_tolerance_unit", "Da");
      set("precursor:mass_tolerance_lower", lower);
      set("precursor:mass_tolerance_upper", upper);
    }

    void protein(const std::string& sequence) { db.push_back({"P" + std::to_string(db.size()), "", sequence}); }

    /// A spectrum of @p peaks for a peptide of (M+H)+ @p mass; its charge may be left open (@p known false)
    MSSpectrum& add(std::vector<double> peaks, double mass, int charge = 2, bool known = true)
    {
      std::sort(peaks.begin(), peaks.end(), [](double a, double b) { return a < b; });
      MSSpectrum spectrum;
      for (Size i = 0; i < peaks.size(); ++i) { spectrum.emplace_back(peaks[i], float(10 + i * 7919 % 90)); }
      Precursor precursor;
      precursor.setMZ((mass + (charge - 1) * Constants::PROTON_MASS_U) / charge);
      precursor.setCharge(known ? charge : 0);
      spectrum.setPrecursors({precursor});
      spectrum.setMSLevel(2);
      spectra.addSpectrum(spectrum);
      return spectra.getSpectra().back();
    }
  };

  /// The fragment index of a case, with what the cases need of its inside
  class KernelIndex : public FragmentIndex
  {
  public:
    using Hooks = GPUTestHooks_;
    static Hooks& hooks() { return gpuTestHooks_(); }

    KernelIndex(const KernelInput& in, const std::string& gpu)
    {
      use(in, gpu);
      build(in.db);
    }

    void use(const KernelInput& in, const std::string& gpu)
    {
      Param p = in.params;
      p.setValue("gpu", gpu);
      setParameters(p);
      if (in.max_mz > 0.0f)
      {
        fragment_min_mz_ = in.min_mz;
        fragment_max_mz_ = in.max_mz;
      }
    }

    /// Those of every peptide, ascending (on the CPU only)
    std::vector<std::vector<float>> fragments() const
    {
      std::vector<std::vector<float>> of(fi_peptides_.size());
      for (const std::vector<Fragment>* all : {&fi_fragments_, &electron_fragments_})
      {
        for (const Fragment& f : *all) { of[f.peptide_idx_].push_back(f.fragment_mz_); }
      }
      for (std::vector<float>& f : of) { std::sort(f.begin(), f.end()); }
      return of;
    }

    /// The least m/z of every bucket of an open search
    const std::vector<float>& buckets() const { return bucket_min_mz_; }
  };

  /// @p residues in another order
  inline std::string shuffled(std::string residues, Random& random)
  {
    for (Size k = residues.size(); k > 1; --k) { std::swap(residues[k - 1], residues[random.below(k)]); }
    return residues;
  }

  /// @p n proteins of the residues of @p target, all of one mass: the first @p shared ones as there, the others in any order. The prefix
  /// ions of @p target match at least as many times.
  inline void family(KernelInput& in, const std::string& target, Size shared, Size n, Random& random)
  {
    for (Size i = 0; i < n; ++i) { in.protein(target.substr(0, shared) + shuffled(target.substr(shared), random)); }
  }

  /// A spectrum for every @p step -th peptide from @p first on: its fragments as the CPU has them, as @p change leaves them
  using Change = std::function<void(std::vector<double>& peaks, Size peptide)>;
  inline void probes(KernelInput& in, const Change& change = {}, Size step = 1, Size first = 0, int charge = 2)
  {
    const KernelIndex index(in, "off");
    const std::vector<std::vector<float>> fragments = index.fragments();
    for (Size p = first; p < fragments.size(); p += step)
    {
      std::vector<double> peaks(fragments.at(p).begin(), fragments.at(p).end());
      if (change) { change(peaks, p); }
      in.add(peaks, index.getPeptides().at(p).precursor_mz_, charge);
    }
  }

  /// @p mz moved by @p steps floats
  inline float moved(float mz, int steps)
  {
    for (; steps > 0; --steps) { mz = std::nextafter(mz, std::numeric_limits<float>::max()); }
    for (; steps < 0; ++steps) { mz = std::nextafter(mz, 0.0f); }
    return mz;
  }

  /// Spectra whose windows of @p tolerance end at a fragment of the CPU, or up to two floats beside it, on either side
  inline void edges(KernelInput& in, double tolerance, bool ppm, Size step = 1)
  {
    for (const int side : {-1, 1})
    {
      for (int steps = -2; steps <= 2; ++steps)
      {
        probes(in, [&](std::vector<double>& peaks, Size)
        {
          for (double& mz : peaks) { mz = moved(float(ppm ? mz / (1.0 + side * tolerance * 1e-6) : mz + side * tolerance), steps); }
        }, step);
      }
    }
  }

  /// @p n peaks: those of @p peaks again and again
  inline std::vector<double> repeated(const std::vector<double>& peaks, Size n)
  {
    std::vector<double> all;
    for (Size i = 0; i < n; ++i) { all.push_back(peaks[i % peaks.size()]); }
    return all;
  }

  /// The prefix ions of @p sequence (unmodified, without C): as many of them match a peptide as residues at its start, but for the last
  inline std::vector<double> prefixIons(const std::string& sequence)
  {
    std::vector<double> ions;
    double sum = Constants::PROTON_MASS_U;
    for (Size i = 0; i + 1 < sequence.size(); ++i)
    {
      sum += ResidueDB::getInstance()->getResidue(sequence[i])->getMonoWeight(Residue::Internal);
      ions.push_back(sum);
    }
    return ions;
  }

  /// The number of proteins that share so many first residues with the target of a spectrum: its table of counts
  struct CountTable
  {
    std::vector<std::pair<Size, Size>> shared; ///< residues, proteins
    Size times = 1;                            ///< each peak of the spectrum so many times: so many matches per ion
    Size spectra = 1;                          ///< the same spectrum again
  };

  /// A mass, its proteins and a spectrum of prefix ions for each of @p tables
  inline void countTables(KernelInput& in, const std::vector<CountTable>& tables, uint64_t seed)
  {
    Random random(seed);
    std::vector<std::pair<std::string, const CountTable*>> targets;
    for (Size t = 0; t < tables.size(); ++t)
    {
      const std::string target = shuffled("AADEFGHILMNPQSTVVWY" + std::string(1, "GASPVTLNDQEM"[t]), random);
      targets.emplace_back(target, &tables[t]);
      for (const auto& [shared, proteins] : tables[t].shared) { family(in, target, shared, proteins, random); }
    }
    for (const auto& [target, table] : targets)
    {
      const std::vector<double> ions = prefixIons(target);
      double mass = Constants::PROTON_MASS_U + Residue::getInternalToFull().getMonoWeight();
      for (const char aa : target) { mass += ResidueDB::getInstance()->getResidue(aa)->getMonoWeight(Residue::Internal); }
      for (Size i = 0; i < table->spectra; ++i) { in.add(repeated(ions, ions.size() * table->times), mass); }
    }
  }

  /// @p n proteins that trypsin cuts; @p modified: M, S, T and Y and the peptides' N-termini may be modified
  inline void tryptic(KernelInput& in, Size n, Size length, uint64_t seed, bool modified)
  {
    in.db = proteins(n, length, seed);
    in.set("enzyme", "Trypsin");
    in.set("peptide:min_size", 7);
    in.set("peptide:max_size", 40);
    if (modified)
    {
      in.set("modifications:variable", std::vector<std::string>{"Oxidation (M)", "Phospho (S)", "Phospho (T)", "Phospho (Y)", "Acetyl (N-term)"});
    }
  }

  /// @p n variable modifications of a residue each
  inline void manyModifications(KernelInput& in, Size n)
  {
    std::vector<std::string> names, some;
    ModificationsDB::getInstance()->getAllSearchModifications(names);
    std::sort(names.begin(), names.end());
    for (const std::string& name : names)
    {
      if (some.size() < n && name.size() > 4 && name[name.size() - 3] == '(' && std::string("CM").find(name[name.size() - 2]) == std::string::npos) { some.push_back(name); }
    }
    tryptic(in, 5, 100, 45, false);
    in.set("modifications:variable", some);
    in.set("modifications:variable_max_per_peptide", 1);
  }

  struct KernelCase
  {
    std::string name;     ///< that of the row of the test catalogue first
    std::string branches; ///< of the device code
    std::string digest;   ///< of the hits on the CPU
    std::function<void(KernelInput&)> make;
  };

  /// The digest of the hits of a case: if they change on purpose, that which the failing test names
  inline std::string storedHits(const std::string& name)
  {
    static const std::map<std::string, std::string> digests{
      {"K-WIN-01 charges merged", "735d72b3a827ccc4"}, {"K-WIN-02 bounds in Da", "5dbabd937e52348c"}, {"K-WIN-02 bounds in ppm", "a27da2976a0214c1"},
      {"K-WIN-02 bounds of windows of a third of their m/z", "ba75cc9c2a9364f0"},
      {"K-WIN-03 peaks to clean", "2c98e40331efa964"}, {"K-WIN-04 a tolerance the index does not take, and back", "2080c0392380c21"},
      {"K-COUNT-01 windows in shared and device memory", "5f06c7c894f79d91"}, {"K-COUNT-02 m/z bins", "df66b1e0a02586c8"},
      {"K-COUNT-02 a window from below m/z 1", "141fc4bd73b0ca58"}, {"K-COUNT-03 a fragment in windows of two charges", "5eb86a4c64478b6d"},
      {"K-COUNT-04 sizes of the jobs", "1a8213de7e9f9197"}, {"K-COUNT-05 all modifications decoded", "ea27af32f4957435"},
      {"K-COUNT-05 some not decoded", "20047bb9036db60a"}, {"K-COUNT-05 most not decoded", "a4ba2ce942024de6"},
      {"K-COUNT-06 electron-activated spectra beside others", "2cc813b487564880"}, {"K-COUNT-07 65,535 matches", "ae5f6fa79910da3"},
      {"K-COUNT-07 65,536 matches", "f84afc9d0f32247d"}, {"K-COUNT-11 1024 queries of many jobs", "90fd30a0b10557b5"},
      {"K-COUNT-11 1025 queries of many jobs", "fdf62379cf650d1f"}, {"K-COUNT-11 2048 queries of many jobs", "291faacea14af52e"},
      {"K-COUNT-08 a spectrum of many windows beside others", "5f5ff05d3f2aa3dc"},
      {"K-COUNT-12 two modifications of one mass on a residue", "eaa82a6f89296b64"}, {"K-FRAG-01 every fragment", "c572f9b1490a3dd"},
      {"K-FRAG-02 sites of modifications, without clipped M", "406d452913612575"}, {"K-FRAG-02 sites of modifications, with clipped M", "d06647ea86e12392"},
      {"K-FRAG-03 a ions alone", "5e27e5b2bee37395"}, {"K-FRAG-03 b ions alone", "74774a01553dbce1"}, {"K-FRAG-03 c ions alone", "11ba8d5e23e341af"},
      {"K-FRAG-03 x ions alone", "149f8c1712695acb"}, {"K-FRAG-03 y ions alone", "f5c188bc6b60494c"}, {"K-FRAG-03 z ions alone", "e186b39ea0b73c0d"},
      {"K-FRAG-03 zp1 ions alone", "e7826102ddbb0745"}, {"K-FRAG-03 ions from 1 residues on", "809048b511644afc"},
      {"K-FRAG-03 ions from 2 residues on", "cf6c05e5f412c95d"}, {"K-FRAG-03 ions from 3 residues on", "aa7258b07c3d253c"},
      {"K-FRAG-03 an m/z range that ends at fragments", "deae59c95ff64e62"}, {"K-FRAG-03 an m/z range that ends beside fragments", "2cab0244974ac71d"},
      {"K-FRAG-04 more sites than slots", "a52d4b4838f56985"}, {"K-FRAG-05 limits of decoded modifications", "ac21830829027807"},
      {"K-FRAG-05 modifications of one residue inside and at the ends", "18ba0b93f6cef71d"},
      {"K-FRAG-06 long and heavy peptides, and losses", "f50917159a2537ce"}, {"K-FRAG-07 127 modifications", "1235df415bb2eed3"},
      {"K-FRAG-07 128 modifications", "cd45bbf12f120a08"}, {"K-SEL-01 candidates of a job", "714ae5f81f63ec4e"},
      {"K-SEL-02 more candidates than room for their keys", "3c4b8bfe03f97b5d"},
      {"K-SEL-02 8 candidates in the bin of 255 and more matches", "7bede2ecddfa4b89"}, {"K-SEL-02 9 candidates in the bin of 255 and more matches", "9261484534214c01"}, {"K-SEL-04 candidates of several jobs", "f8642a7d782e83f4"},
      {"K-INDEX-02 too many fragments for a group", "80bd199136d3e98b"}, {"K-INDEX-03 fragments from 156 to 157", "a1367ca2830588af"},
      {"K-INDEX-03 fragments from 150 to 2000", "1fab7e77da0b854c"}, {"K-INDEX-03 fragments from 600 to 700", "2fcea77d4cb3ac15"},
      {"K-INDEX-03 fragments from 60 to 4000", "7cec01637ba4ada6"}, {"K-INDEX-04 windows of a query", "cb0ca5c32d317c93"},
      {"K-INDEX-05 windows of 55 bins", "81cd974a05b9d1b0"}, {"K-INDEX-05 windows of 56 bins", "ac0650c66ad8d4c7"},
      {"K-INDEX-05 windows of 57 bins", "55077a679280983e"}, {"K-INDEX-05 windows of 62 bins", "307e7c4eec4d02ee"},
      {"K-INDEX-05 windows of 63 bins", "c152db20bd2b2cff"}, {"K-INDEX-05 windows of 64 bins", "4b11fcdaffa5dfc4"},
      {"K-OPEN-01 a few buckets", "351e47ec8281a2c6"}, {"K-OPEN-01 many tiles", "afd4bb6a984bae83"},
      {"K-OPEN-03 windows at the ends of buckets", "4e82ca8f5dbb09eb"}, {"K-OPEN-03 windows without width", "2233e92f0f29e41e"},
      {"K-OPEN-03 windows wider than their m/z", "f39d28d85126878a"}, {"K-OPEN-03 windows that end before they start", "cbf29ce484222325"},
      {"K-OPEN-04 ends of the windows", "cefac5185c8d2307"}, {"K-OPEN-05 counts around 255", "d1ded93de5de113d"},
      {"K-OPEN-06 candidates of a query", "66d8f36349b087ee"}, {"K-OPEN-07 a full candidate buffer", "1d3c4176b7c06ad1"},
      {"K-OPEN-08 spectra left to the CPU", "4187e456b4d4e97c"}, {"K-OPEN-09 every fourth batch fails", "bd024254cd0bbe07"},
      {"K-OPEN-09 all batches fail", "4c7adb8e14d4cd2"}, {"K-OPEN-10 command buffer 1 of 4 fails", "45bf1faee3f45e92"},
      {"K-OPEN-10 command buffer 2 of 4 fails", "bb0de6a30b5a5726"}, {"K-OPEN-10 command buffer 4 of 4 fails", "7eca5bf068b2af86"}};
    const auto found = digests.find(name);
    return found == digests.end() ? "not stored" : found->second;
  }

  inline const std::vector<KernelCase>& kernelTable()
  {
    static const std::vector<KernelCase> cases = []()
    {
      std::vector<KernelCase> all;
      const auto add = [&all](const std::string& name, const std::string& branches, std::function<void(KernelInput&)> make)
      {
        all.push_back({name, branches, storedHits(name), std::move(make)});
      };
      const double inf = std::numeric_limits<double>::infinity(), nan = std::numeric_limits<double>::quiet_NaN();

      // ---- The windows of a query ----
      add("K-WIN-01 charges merged", "B033 B034 B035 B037", [](KernelInput& in)
      {
        // each ion at the charges 1 to 3: windows of all series with the same middle, or next to each other
        tryptic(in, 20, 100, 11, false);
        in.set("fragment:max_charge", 3);
        in.set("precursor:max_charge", 3);
        in.set("precursor:isotope_error_min", -1);
        in.set("precursor:isotope_error_max", 1);
        in.set("fragment:mass_tolerance", 0.01);
        const KernelIndex index(in, "off");
        const std::vector<std::vector<float>> fragments = index.fragments();
        for (Size p = 0; p < fragments.size(); ++p)
        {
          std::vector<double> peaks;
          for (Size i = 0; i < fragments.at(p).size(); ++i)
          {
            const double mz = fragments.at(p)[i];
            if (i % 4 != 3) { peaks.push_back(mz); }
            if (i % 4 != 2) { peaks.push_back((mz + Constants::PROTON_MASS_U) / 2); }
            if (i % 4 != 1) { peaks.push_back((mz + 2 * Constants::PROTON_MASS_U) / 3 + 0.001 * double(i % 5)); }
          }
          in.add(peaks, index.getPeptides().at(p).precursor_mz_, 1 + p % 3, p % 4 != 0);
        }
      });
      add("K-WIN-02 bounds in Da", "B036 B049 B050 B051", [](KernelInput& in)
      {
        tryptic(in, 20, 100, 12, false);
        in.set("fragment:mass_tolerance", 0.02);
        in.then = {0.0033f, 1e-6f};
        edges(in, 0.02, false);
        edges(in, 0.0033, false, 3);
        edges(in, 0.0, false, 3);
      });
      add("K-WIN-02 bounds in ppm", "B036", [](KernelInput& in)
      {
        tryptic(in, 20, 100, 13, false);
        in.set("fragment:mass_tolerance", 10.0);
        in.set("fragment:mass_tolerance_unit", "ppm");
        in.then = {3.3f, 27.0f};
        edges(in, 10.0, true);
        edges(in, 3.3, true, 3);
        edges(in, 27.0, true, 3);
      });
      add("K-WIN-02 bounds of windows of a third of their m/z", "B036", [](KernelInput& in)
      {
        // so wide that a fused multiplication and subtraction would give another float for many of them
        tryptic(in, 20, 100, 16, false);
        in.set("fragment:mass_tolerance", 300000.0);
        in.set("fragment:mass_tolerance_unit", "ppm");
        in.indexed = 0;
        edges(in, 300000.0, true);
      });
      add("K-WIN-03 peaks to clean", "B038 B039 B040 B041", [inf, nan](KernelInput& in)
      {
        tryptic(in, 10, 100, 14, false);
        in.set("fragment:max_charge", 2);
        in.then = {-0.01f, 0.001f}; // (no window holds anything at the first)
        probes(in, [](std::vector<double>& peaks, Size p)
        {
          for (Size i = p % 2; i < peaks.size(); i += 2) { peaks[i] = (peaks[i] + Constants::PROTON_MASS_U) / 2; } // (some below the least m/z at charge 1)
        });
        for (Size i = 0; i < in.spectra.size(); ++i)
        {
          MSSpectrum& spectrum = in.spectra[i];
          if (i % 5 == 1) { std::reverse(spectrum.begin(), spectrum.end()); }
          if (i % 5 == 2) { spectrum.insert(spectrum.begin() + spectrum.size() / 2, Peak1D(nan, 1.0f)); }
          if (i % 5 == 3) { spectrum.insert(spectrum.begin() + spectrum.size() / 2, Peak1D(inf, 1.0f)); }
          if (i % 5 == 4)
          {
            spectrum.insert(spectrum.begin(), Peak1D(-inf, 1.0f));
            spectrum.emplace_back(nan, 1.0f);
          }
        }
      });
      add("K-WIN-04 a tolerance the index does not take, and back", "", [](KernelInput& in)
      {
        tryptic(in, 20, 100, 15, false);
        in.set("fragment:mass_tolerance", 10.0);
        in.set("fragment:mass_tolerance_unit", "ppm");
        in.then = {2000.0f, 5.0f, 10.0f};
        in.index_log = "a window can span 64 m/z bins";
        in.index_again = true;
        probes(in, [](std::vector<double>& peaks, Size p)
        {
          for (Size i = 0; i < peaks.size(); ++i) { peaks[i] *= 1.0 + 1e-6 * double((i * 7 + p) % 13); }
        });
      });

      // ---- The counting kernel ----
      add("K-COUNT-01 windows in shared and device memory", "B042 B043 B128", [](KernelInput& in)
      {
        tryptic(in, 20, 100, 21, false);
        const KernelIndex index(in, "off");
        const std::vector<std::vector<float>> fragments = index.fragments();
        Size p = 0;
        for (const Size windows : {0, 1, 2, 100, 511, 512, 513, 1024, 5000, 30000, 7})
        {
          std::vector<double> peaks(fragments.at(p).begin(), fragments.at(p).end());
          for (Size i = peaks.size(); i < windows; ++i) { peaks.push_back(150.5 + 1849.0 * double(i) / double(windows)); }
          peaks.resize(windows);
          in.add(peaks, index.getPeptides().at(p++).precursor_mz_);
        }
      });
      add("K-COUNT-02 m/z bins", "B045 B046 B047 B048", [](KernelInput& in)
      {
        // windows within a word of 32 bins, over its end and over several words, from below the least to above the greatest m/z
        tryptic(in, 20, 100, 22, false);
        in.set("fragment:mass_tolerance", 0.02);
        in.then = {0.3f, 5.0f, 40.0f};
        probes(in, [](std::vector<double>& peaks, Size p)
        {
          std::vector<double> some;
          const double shift[] = {-39.0, -4.9, -0.29, -0.019, 0.0, 0.019, 0.29, 4.9, 39.0};
          for (Size i = 0; i < (p % 4 == 0 ? 1 : 9) && i < peaks.size(); ++i) { some.push_back(peaks[(i * 5 + p) % peaks.size()] + shift[(i + p) % 9]); }
          if (p % 4 == 1) { some = {peaks.front() - 0.01, peaks.back() + 0.01, 149.99, 2000.01, 115.0, 2035.0}; }
          peaks = some;
        });
      });
      add("K-COUNT-02 a window from below m/z 1", "B044", [](KernelInput& in)
      {
        tryptic(in, 20, 100, 23, false);
        in.set("fragment:min_mz", 50);
        in.set("fragment:mass_tolerance", 60.0);
        probes(in, [](std::vector<double>& peaks, Size p) { peaks = {p % 2 == 0 ? 40.0 : 59.5, 700.0}; });
      });
      add("K-COUNT-03 a fragment in windows of two charges", "B049 B050 B051 B052 B090", [](KernelInput& in)
      {
        tryptic(in, 20, 100, 24, false);
        in.set("fragment:max_charge", 2);
        in.set("fragment:mass_tolerance", 0.01);
        for (int k = 0; k < 6; ++k)
        {
          probes(in, [k](std::vector<double>& peaks, Size p)
          {
            std::vector<double> both;
            for (Size i = 0; i < peaks.size(); ++i)
            {
              const float mz = float(peaks[i]);
              both.push_back(moved(mz + 0.01f, int((i + k + p) % 5) - 2));
              both.push_back((moved(mz - 0.01f, int((i * 3 + k) % 5) - 2) + Constants::PROTON_MASS_U) / 2);
            }
            peaks = both;
          }, 3, k % 3);
        }
      });
      add("K-COUNT-04 sizes of the jobs", "B053 B060 B097 B130", [](KernelInput& in)
      {
        // so many peptides of a mass: one, a job and one more of each size a device has, more than a slice
        Random random(25);
        const std::vector<Size> sizes{1, 2, 256, 257, 512, 513, 1024, 1025, 2048, 2049, 8193, 16384, 16385};
        const std::string last = "GASPVTLNDQEMH";
        std::vector<std::string> targets;
        for (Size i = 0; i < sizes.size(); ++i)
        {
          targets.push_back(shuffled(std::string("GGAASSPVTL") + last[i], random));
          family(in, targets.back(), 0, sizes[i], random);
        }
        in.set("scoring:max_candidates_per_spectrum", 10);
        const KernelIndex index(in, "off");
        const std::vector<std::vector<float>> fragments = index.fragments();
        const std::vector<FragmentIndex::Peptide>& peptides = index.getPeptides();
        for (Size p = 0; p < peptides.size(); ++p)
        {
          const bool first = p == 0 || peptides[p].precursor_mz_ - peptides[p - 1].precursor_mz_ > 0.01f;
          const bool end = p + 1 == peptides.size() || peptides[p + 1].precursor_mz_ - peptides[p].precursor_mz_ > 0.01f;
          if (!first && !end && peptides[p].protein_idx + 1 != in.db.size() && p % 2047 != 0) { continue; }
          in.add({fragments.at(p).begin(), fragments.at(p).end()}, peptides[p].precursor_mz_);
        }
      });
      // the three kernels for the modifications: none, some or most peptides hold them in their slots; each with a spectrum of many windows
      for (int slots = 0; slots < 3; ++slots)
      {
        add(slots == 0 ? "K-COUNT-05 all modifications decoded" : slots == 1 ? "K-COUNT-05 some not decoded" : "K-COUNT-05 most not decoded",
            slots == 0 ? "B056" : slots == 1 ? "B054 B085" : "B055", [slots](KernelInput& in)
        {
          Random random(26 + slots);
          in.set("modifications:variable", std::vector<std::string>{"Oxidation (M)"});
          // a peptide with two M: 4 forms, the unmodified one is always decoded, the 3 others up to 63 residues
          for (Size i = 0; i < 60; ++i) { in.protein(shuffled("MMGASPVTLNDQEHFRYWKG", random)); }
          const Size longer = slots == 0 ? 0 : slots == 1 ? 10 : 300;
          for (Size i = 0; i < longer; ++i) { in.protein(shuffled("MM" + std::string(20, 'G') + std::string(20, 'A') + std::string(22, 'S'), random)); }
          in.undecoded = 3 * longer;
          probes(in, [](std::vector<double>& peaks, Size p)
          {
            if (p % 97 == 5) { for (Size i = 0; i < 29000; ++i) { peaks.push_back(150.5 + 0.06 * double(i)); } }
          }, 1 + longer / 50);
        });
      }
      add("K-COUNT-06 electron-activated spectra beside others", "B058", [](KernelInput& in)
      {
        tryptic(in, 20, 100, 29, true);
        in.set("ions:electron_ions", "true");
        probes(in, {}, 7);
        for (Size i = 0; i < in.spectra.size(); ++i) { in.electron.push_back(i % 3 != 0); }
      });
      // 257 windows over a fragment and 255 fragments of the longest peptide: 65,535 matches at most; one window more is left to the CPU
      add("K-COUNT-07 65,535 matches", "B057", [](KernelInput& in)
      {
        Random random(30);
        const std::string residues = shuffled(std::string(30, 'G') + std::string(30, 'A') + std::string(25, 'S'), random);
        in.protein(residues);
        in.protein(residues.substr(0, 84));
        in.set("ions:add_a_ions", "true");
        in.set("fragment:max_mz", 8000);
        in.open(0.9, 0.9);
        const KernelIndex index(in, "off");
        const std::vector<std::vector<float>> fragments = index.fragments();
        for (const Size times : {257, 258})
        {
          const std::vector<double> peaks(fragments.back().begin(), fragments.back().end());
          in.add(repeated(peaks, peaks.size() * times), index.getPeptides().back().precursor_mz_);
        }
        in.left = 1;
      });
      add("K-COUNT-07 65,536 matches", "B057", [](KernelInput& in)
      {
        Random random(31);
        in.protein(shuffled(std::string(50, 'G') + std::string(50, 'A') + std::string(28, 'S'), random));
        in.set("fragment:max_mz", 8000);
        const KernelIndex index(in, "off");
        const std::vector<std::vector<float>> fragments = index.fragments();
        for (const Size times : {255, 256})
        {
          const std::vector<double> peaks(fragments[0].begin(), fragments[0].end());
          in.add(repeated(peaks, peaks.size() * times), index.getPeptides().at(0).precursor_mz_);
        }
        in.left = 1;
      });
      // 16 jobs of 2,048 peptides per spectrum: 16,384 jobs, one more, and most of a batch (Metal: 16,384 in a command buffer)
      for (const Size spectra : {1024, 1025, 2048})
      {
        add("K-COUNT-11 " + std::to_string(spectra) + " queries of many jobs", spectra == 2048 ? "B103" : "", [spectra](KernelInput& in)
        {
          Random random(32);
          const std::string target = "GASPVTL";
          for (Size i = 0; i < 32768; ++i) { in.protein(shuffled(target, random)); }
          in.protein("GASPVTLN");
          in.set("scoring:max_candidates_per_spectrum", spectra == 2048 ? 30 : 4);
          in.set("fragment:min_matched_ions", 4);
          const KernelIndex index(in, "off");
          const std::vector<std::vector<float>> fragments = index.fragments();
          for (Size i = 0; i < spectra; ++i)
          {
            const Size p = i == 1024 ? 32768 : i * 15;
            in.add({fragments.at(p).begin(), fragments.at(p).end()}, index.getPeptides().at(p).precursor_mz_);
          }
        });
      }
      add("K-COUNT-08 a spectrum of many windows beside others", "", [](KernelInput& in)
      {
        // (a query per spectrum, of fewer peptides than a job takes)
        tryptic(in, 40, 100, 34, true);
        probes(in, {}, 1);
        in.spectra.getSpectra().resize(200);
        std::vector<double> peaks;
        for (Size i = 0; i < 30000; ++i) { peaks.push_back(150.5 + 1849.0 * double(i) / 30000.0); }
        in.add(peaks, KernelIndex(in, "off").getPeptides().at(100).precursor_mz_);
        in.jobs = 201;
        in.dense = 1;
      });
      add("K-COUNT-12 two modifications of one mass on a residue", "", [](KernelInput& in)
      {
        tryptic(in, 20, 100, 33, false);
        in.set("modifications:variable", std::vector<std::string>{"GG (K)", "Dicarbamidomethyl (K)", "Oxidation (M)"});
        in.times = 10;
        probes(in, {}, 3);
      });

      // ---- The fragments ----
      add("K-FRAG-01 every fragment", "B061 B062 B063 B064 B065 B075 B076 B081 B087 B088 B089", [](KernelInput& in)
      {
        tryptic(in, 30, 100, 41, true);
        in.set("fragment:mass_tolerance", 1e-6);
        probes(in, {}, 2);
      });
      for (const bool clip : {false, true})
      {
        add(std::string("K-FRAG-02 sites of modifications, ") + (clip ? "with" : "without") + " clipped M", "B064 B065 B066 B067 B068 B069 B078 B082 B083", [clip](KernelInput& in)
        {
          // the same peptides at the start, behind the first M or another residue, inside and at the end of a protein
          const std::string p = "SAMPLEGDTK", q = "QLDEFGHIR", r = "MNDWTYLSEK";
          for (const std::string& sequence : {"M" + p + q + r, p + q, q + p + r, r, "M" + q, "A" + p, "M" + r, r + q}) { in.protein(sequence); }
          in.set("enzyme", "Trypsin");
          in.set("peptide:enzyme_specificity", "none");
          in.set("peptide:min_size", 9);
          in.set("peptide:max_size", 11);
          in.set("peptide:clip_nterm_methionine", clip ? "true" : "false");
          in.set("modifications:variable", std::vector<std::string>{"Oxidation (M)", "Acetyl (N-term)", "Formyl (Protein N-term)", "Amidated (C-term)",
                                                                   "Gln->pyro-Glu (N-term Q)", "Met-loss (Protein N-term M)", "Lys-loss (Protein C-term K)",
                                                                   "Arg-loss (C-term R)"});
          in.set("fragment:mass_tolerance", 1e-6);
          probes(in);
        });
      }
      for (const std::string series : {"a", "b", "c", "x", "y", "z", "zp1"})
      {
        add("K-FRAG-03 " + series + " ions alone", "B072", [series](KernelInput& in)
        {
          tryptic(in, 20, 100, 42, true);
          for (const std::string other : {"a", "b", "c", "x", "y", "z", "zp1"}) { in.set("ions:add_" + other + "_ions", other == series ? "true" : "false"); }
          in.set("fragment:mass_tolerance", 1e-6);
          probes(in, {}, 5);
        });
      }
      for (const int least : {0, 1, 2})
      {
        add("K-FRAG-03 ions from " + std::to_string(least + 1) + " residues on", "B070", [least](KernelInput& in)
        {
          tryptic(in, 20, 100, 43, true);
          in.set("fragment:mass_tolerance", 1e-6);
          probes(in, {}, 5); // (all ions)
          in.set("fragment:min_ion_index", least);
        });
      }
      for (const int steps : {0, 1})
      {
        add(std::string("K-FRAG-03 an m/z range that ends ") + (steps == 0 ? "at" : "beside") + " fragments", "B071", [steps](KernelInput& in)
        {
          tryptic(in, 20, 100, 44, false);
          in.set("fragment:mass_tolerance", 1e-6);
          probes(in);
          std::vector<float> all;
          for (const std::vector<float>& f : KernelIndex(in, "off").fragments()) { all.insert(all.end(), f.begin(), f.end()); }
          std::sort(all.begin(), all.end());
          in.min_mz = moved(all[all.size() / 5], steps);
          in.max_mz = moved(all[all.size() * 4 / 5], -steps);
        });
      }
      add("K-FRAG-04 more sites than slots", "B074 B086", [](KernelInput& in)
      {
        for (const Size sites : {31, 32, 33}) { in.protein("G" + std::string(sites, 'S') + "AGLK"); in.protein("GAGLA" + std::string(sites, 'S')); }
        in.set("modifications:variable", std::vector<std::string>{"Phospho (S)"});
        in.set("fragment:max_mz", 6000);
        in.set("fragment:mass_tolerance", 1e-6);
        in.set("scoring:max_candidates_per_spectrum", 1000);
        probes(in, {}, 3);
      });
      add("K-FRAG-05 limits of decoded modifications", "B073 B077 B079 B080 B081 B082 B083 B084", [](KernelInput& in)
      {
        in.set("modifications:variable", std::vector<std::string>{"Oxidation (M)", "Acetyl (N-term)", "Carbamyl (N-term)", "Formyl (N-term)", "Propionyl (N-term)",
                                                                 "Amidated (C-term)", "Methyl (C-term)", "Gln->pyro-Glu (N-term Q)", "Acetyl (K)",
                                                                 "Methyl (K)", "Dimethyl (K)", "Trimethyl (K)", "GG (K)"});
        in.set("modifications:variable_max_per_peptide", 4);
        in.set("fragment:mass_tolerance", 1e-6);
        for (const char* sequence : {"SAMPLEGDTR", "MAMAMGGSTR", "MAMAMGGSMR", "QLDEFGHIR", "GASKGASR", "MGASK", "QK", "GK"}) { in.protein(sequence); }
        in.protein(std::string(30, 'G') + "M" + std::string(32, 'A'));
        in.protein(std::string(30, 'G') + "M" + std::string(33, 'A'));
        in.undecoded = 257; // (more than 63 residues, a fourth N-terminal modification, a fifth of K, more than 3 modified residues)
        probes(in);
      });
      add("K-FRAG-05 modifications of one residue inside and at the ends", "B080 B082 B083", [](KernelInput& in)
      {
        // Of E and K, the first two may be anywhere, the third and the fourth only at an end: each has another mass
        in.set("modifications:variable", std::vector<std::string>{"Methyl (E)", "Cation:Na (E)", "Glu->pyro-Glu (N-term E)", "Glu->pyro-Glu+Methyl (N-term E)",
                                                                 "Acetyl (K)", "Methyl (K)", "Lys-loss (Protein C-term K)", "Didehydro (C-term K)"});
        in.set("fragment:mass_tolerance", 1e-6);
        for (const char* sequence : {"EAGSPLTK", "EDGKVTELK", "SEAGLEK", "EGASPLR"}) { in.protein(sequence); }
        in.undecoded = 0;
        probes(in);
      });
      add("K-FRAG-06 long and heavy peptides, and losses", "B075 B143 B144", [](KernelInput& in)
      {
        for (const Size residues : {60, 61, 200}) { in.protein(std::string(residues, 'W') + "GK"); }
        in.protein("MSWWWWWWGAK");
        in.set("modifications:variable", std::vector<std::string>{"Trp->Gly (W)", "Met-loss (Protein N-term M)", "Lys-loss (Protein C-term K)"});
        in.set("fragment:min_mz", 200);
        in.set("fragment:max_mz", 38000);
        in.set("fragment:mass_tolerance", 1e-6);
        in.log = "trying once more: GPU candidate buffer overflow."; // (more than 255 matches, as K-SEL-02)
        probes(in, {}, 3);
      });
      for (const Size modifications : {127, 128})
      {
        add("K-FRAG-07 " + std::to_string(modifications) + " modifications", "", [modifications](KernelInput& in)
        {
          manyModifications(in, modifications);
          probes(in, {}, 5);
        });
      }

      // ---- The selection ----
      add("K-SEL-01 candidates of a job", "B059 B091 B092 B093 B094 B096", [](KernelInput& in)
      {
        // none, fewer than 4, 4, more at the cut, a cut in the bin of 255 and more matches, all at the cut (one peptide 50 times)
        in.set("scoring:max_candidates_per_spectrum", 4);
        in.set("fragment:min_matched_ions", 5);
        countTables(in, {{{{0, 40}}}, {{{14, 3}, {0, 40}}}, {{{14, 3}, {9, 1}, {0, 40}}}, {{{14, 2}, {9, 50}}}, {{{9, 40}, {14, 1}}, 9}, {{{14, 3}, {11, 3}, {9, 50}}, 28}, {{{20, 50}}}}, 51);
      });
      add("K-SEL-02 more candidates than room for their keys", "B095", [](KernelInput& in)
      {
        // CUDA: 8 places for the keys of a job; Metal: 8 per job and 32,768 for the batch. The second attempt has a place for every peptide.
        in.set("scoring:max_candidates_per_spectrum", 4);
        in.log = "trying once more: GPU candidate buffer overflow.";
        countTables(in, {{{{12, 300}}, 30}, {{{12, 1000}}, 30, 40}}, 52);
      });
      for (const Size candidates : {8, 9})
      {
        add("K-SEL-02 " + std::to_string(candidates) + " candidates in the bin of 255 and more matches", "B095", [candidates](KernelInput& in)
        {
          // CUDA: as many as there are places for the keys of a job, and one more
          in.set("scoring:max_candidates_per_spectrum", 4);
#ifndef __APPLE__
          if (candidates > 8) { in.log = "trying once more: GPU candidate buffer overflow."; } // (Metal has room for them)
#endif
          countTables(in, {{{{12, candidates}}, 30, 40}}, 54);
        });
      }
      add("K-SEL-04 candidates of several jobs", "B098 B099 B100 B101", [](KernelInput& in)
      {
        in.set("scoring:max_candidates_per_spectrum", 6);
        in.set("fragment:min_matched_ions", 4);
#ifndef __APPLE__
        in.log = "trying once more: GPU candidate buffer overflow."; // (the spectrum of more than 255 matches; Metal has room for them)
#endif
        countTables(in, {{{{0, 100}, {16, 1}}},                                    // one job, a candidate or a few
                         {{{0, 40000}}},                                         // several, with few candidates
                         {{{8, 20000}, {12, 1}, {0, 20000}}},                      // ties over the jobs
                         {{{12, 5}, {10, 20000}, {14, 2}, {11, 20000}}},             // more than 12 keys, the best ones last
                         {{{14, 40}, {12, 20000}}, 40},                            // more than 255 matches
                         {{{3, 10}}}}, 53);                                       // none
      });

      // ---- The fragment index ----
      add("K-INDEX-02 too many fragments for a group", "B117", [](KernelInput& in)
      {
        // peptides of 600 G and more, in a row of 727: 8,256 of them, with 4 ions per 57 Da, i.e. 8 or 9 in a group of 64 bins
        in.protein(std::string(727, 'G'));
        in.set("enzyme", "Trypsin");
        in.set("peptide:enzyme_specificity", "none");
        in.set("peptide:min_size", 600);
        in.set("ions:add_a_ions", "true");
        in.set("ions:add_x_ions", "true");
        in.min_mz = 32768.0f;
        in.max_mz = 33500.0f;
        in.indexed = 0;
        in.index_log = "a group of 64 m/z bins"; // (holds more than 65535 fragments)
        probes(in, {}, 200);
      });
      const std::vector<std::pair<int, int>> ranges{{156, 157}, {150, 2000}, {600, 700}, {60, 4000}}; // (the first: y1 of H)
      for (const auto& [low, high] : ranges)
      {
        add("K-INDEX-03 fragments from " + std::to_string(low) + " to " + std::to_string(high), "B114 B115 B118 B119 B120 B131 B132", [low = low, high = high](KernelInput& in)
        {
          Random random(61);
          in.set("modifications:variable", std::vector<std::string>{"Oxidation (M)"});
          in.set("fragment:min_mz", low);
          in.set("fragment:max_mz", high);
          for (Size i = 0; i < 20000; ++i) { in.protein(shuffled(i % 50 != 0 ? "GASPVTLNDQEH" : "MGASPVTLNDQEH" + std::string(55, 'A'), random)); }
          in.indexed = 1;
          probes(in, {}, 101);
          const KernelIndex index(in, "off"); // and the first and the last peptide of a slice
          const std::vector<std::vector<float>> fragments = index.fragments();
          for (const Size p : {0, 8191, 8192, 16383, 16384, int(fragments.size()) - 1}) { in.add({fragments.at(p).begin(), fragments.at(p).end()}, index.getPeptides().at(p).precursor_mz_); }
        });
      }
      add("K-INDEX-04 windows of a query", "B125 B126 B128 B129", [](KernelInput& in)
      {
        tryptic(in, 100, 200, 62, false);
        in.set("fragment:mass_tolerance", 0.02);
        in.indexed = 1;
        const KernelIndex index(in, "off");
        const std::vector<std::vector<float>> fragments = index.fragments();
        Size p = 0;
        for (const Size windows : {511, 512, 513, 1024, 1025, 1536, 3000, 4, 1, 9})
        {
          p += 13;
          std::vector<double> peaks(fragments.at(p).begin(), fragments.at(p).end());
          for (Size i = peaks.size(); i < windows; ++i) { peaks.push_back(150.5 + 1849.0 * double(i) / double(windows)); }
          peaks.resize(windows);
          if (windows > 5) { std::copy_n(std::vector<double>{149.99, 150.0, 150.01, 1999.99, 2000.01}.begin(), 5, peaks.end() - 5); }
          in.add(peaks, index.getPeptides().at(p).precursor_mz_);
        }
      });
      for (const int bins : {55, 56, 57, 62, 63, 64})
      {
        add("K-INDEX-05 windows of " + std::to_string(bins) + " bins", bins == 56 ? "B126" : "", [bins](KernelInput& in)
        {
          tryptic(in, 20, 100, 63, false);
          in.set("fragment:mass_tolerance", bins / 256.0); // (a bin is 1/128 wide at m/z 150)
          in.indexed = bins <= 56;
          probes(in, [bins](std::vector<double>& peaks, Size p)
          {
            for (Size i = 0; i < peaks.size(); ++i) { peaks[i] += bins / 256.0 * (double((i + p) % 9) / 4.0 - 1.0); }
          });
        });
      }

      // ---- The open search ----
      add("K-OPEN-01 a few buckets", "B001 B002 B006 B012 B014", [](KernelInput& in)
      {
        tryptic(in, 60, 200, 71, true);
        in.open(150.0, 500.0);
        probes(in, {}, 97);
      });
      add("K-OPEN-01 many tiles", "B003 B004 B013 B015", [](KernelInput& in)
      {
        // 70,000 peptides, the last ones without fragments of low m/z: no peptide of their tile in the first buckets
        Random random(72);
        for (Size i = 0; i < 40000; ++i) { in.protein(shuffled("GASPVTLNDQ", random)); }
        for (Size i = 0; i < 30000; ++i) { in.protein("WW" + shuffled("FYWHMEEDDNN", random) + "WW"); }
        in.open(2000.0, 2000.0);
        in.set("fragment:min_matched_ions", 3);
        in.set("fragment:min_ion_index", 1);
        probes(in, {}, 3501);
      });
      add("K-OPEN-03 windows at the ends of buckets", "B005 B007 B008 B009 B010 B011", [inf, nan](KernelInput& in)
      {
        tryptic(in, 60, 200, 73, true);
        in.open(500.0, 500.0);
        in.set("fragment:mass_tolerance", 1e-6);
        const KernelIndex index(in, "off");
        const std::vector<float>& buckets = index.buckets();
        for (const int steps : {-1, 0, 1})
        {
          std::vector<double> peaks;
          for (const float mz : buckets) { peaks.push_back(moved(mz, steps)); }
          in.add(peaks, 1500.0);
          in.add({peaks.front()}, 1500.0);
          in.add({peaks[1]}, 1500.0);
        }
        in.add({1.0, 100.0, 3000.0}, 1500.0);                          // below the first one, above all
        in.add({buckets[1], buckets[2], buckets[2] + 0.001}, 1500.0);
        in.add({-inf, buckets[1]}, 1500.0);
        in.add({buckets[1]}, 1500.0).emplace_back(nan, 1.0f);
        in.add({buckets[1]}, 1500.0).emplace_back(inf, 1.0f);
      });
      for (const double tolerance : {0.0, 1.5e6, -5.0})
      {
        add(std::string("K-OPEN-03 windows ") + (tolerance == 0.0 ? "without width" : tolerance > 0.0 ? "wider than their m/z" : "that end before they start"), "B009 B010", [tolerance, inf](KernelInput& in)
        {
          tryptic(in, 60, 200, 74, true);
          in.open(500.0, 500.0);
          in.set("fragment:mass_tolerance", tolerance);
          in.set("fragment:mass_tolerance_unit", "ppm");
          probes(in, [&](std::vector<double>& peaks, Size p)
          {
            peaks.resize(std::min<Size>(peaks.size(), 8));
            if (p % 2 == 0) { peaks.push_back(-inf); }
          }, 301);
        });
      }
      add("K-OPEN-04 ends of the windows", "B016 B017", [](KernelInput& in)
      {
        tryptic(in, 40, 100, 75, false);
        in.open(1.5, 1.5); // (few peptides: from within a tile up to within a tile)
        in.set("fragment:mass_tolerance", 0.02);
        edges(in, 0.02, false);
      });
      add("K-OPEN-05 counts around 255", "B018 B019 B020 B021", [](KernelInput& in)
      {
        in.open(300.0, 300.0);
        in.set("fragment:min_matched_ions", 8);
        for (Size i = 0; i < 2; ++i) { Random random(76 + i); family(in, i == 0 ? "GASPVTLNDQEHFMYWGASP" : "PSAGWYMFHEQDNLTVPSAG", 9, 300, random); }
        const KernelIndex index(in, "off");
        const std::vector<std::vector<float>> fragments = index.fragments();
        for (const Size matches : {7, 8, 9, 254, 255, 256, 257, 1000})
        {
          for (const Size p : {10, 11, 400, 401})
          {
            in.add(repeated({fragments.at(p).begin(), fragments.at(p).begin() + std::min<Size>(matches, 16)}, matches), index.getPeptides().at(p).precursor_mz_);
          }
        }
      });
      add("K-OPEN-06 candidates of a query", "B022 B023 B024 B025 B026 B028 B029 B030 B031 B032", [](KernelInput& in)
      {
        // as K-SEL-01; ties over several tiles and none at all
        in.open(100.0, 100.0);
        in.set("scoring:max_candidates_per_spectrum", 4);
        in.set("fragment:min_matched_ions", 6);
        countTables(in, {{{{0, 40}}}, {{{14, 3}, {0, 40}}}, {{{14, 3}, {10, 1}, {0, 40}}}, {{{14, 2}, {10, 50}}}, {{{10, 40000}, {15, 1}}}, {{{14, 3}, {11, 3}, {10, 50}}, 28}, {{{3, 9}}}, {{{20, 50}}}}, 77);
      });
      add("K-OPEN-07 a full candidate buffer", "B027", [](KernelInput& in)
      {
        // more keys than the 8 per job and 131,072 (CUDA) or 32,768 (Metal) for the batch: an error, the CPU searches
        in.open(100.0, 100.0);
        in.set("scoring:max_candidates_per_spectrum", 4);
        countTables(in, {{{{12, 5000}}, 25, 40}}, 78);
        in.left = 40;
        in.log = "searching them on the CPU: GPU candidate buffer overflow.";
      });
      add("K-OPEN-08 spectra left to the CPU", "", [](KernelInput& in)
      {
        tryptic(in, 60, 200, 79, true);
        in.set("ions:electron_ions", "true");
        in.open(150.0, 500.0);
        probes(in, {}, 97);
        in.add({}, 1500.0);                                                         // no peak
        in.add({160.0, 170.0}, 50000.0);                                            // no candidate (done)
        in.electron.assign(in.spectra.size(), 0);
        in.electron[3] = 1;                                                         // electron-activated
        std::swap(in.spectra[4][0], in.spectra[4][1]);                              // not sorted
        const std::vector<double> peaks(300, in.spectra[5][5].getMZ());
        in.add(peaks, 1500.0);                                                      // 300 windows over 7 x 40 fragments
        in.electron.push_back(0);
        in.left = 3;
      });
      for (const Size every : {2, 1})
      {
        add(every == 2 ? "K-OPEN-09 every fourth batch fails" : "K-OPEN-09 all batches fail", "", [every](KernelInput& in)
        {
          // batches of 2,048 spectra; of those that fail every other one also at the second attempt
          tryptic(in, 10, 100, 80, false);
          in.open(150.0, 500.0);
          probes(in, [](std::vector<double>& peaks, Size) { peaks.resize(std::min<Size>(peaks.size(), 5)); });
          const std::vector<MSSpectrum> some = in.spectra.getSpectra();
          std::vector<MSSpectrum>& all = in.spectra.getSpectra();
          const Size n = every == 2 ? 13 * 2048 : 4 * 2048 + 100;
          all.clear();
          for (Size i = 0; i < n; ++i) { all.push_back(some[i % some.size()]); }
          const auto searched = [&all](Size begin, Size end)
          {
            return Size(std::count_if(all.begin() + begin, all.begin() + end, [](const MSSpectrum& s) { return !s.empty(); }));
          };
          in.batch_fault_every = every;
          in.left = every == 1 ? searched(0, n) : searched(3 * 2048, 4 * 2048) + searched(7 * 2048, 8 * 2048) + searched(11 * 2048, 12 * 2048);
          in.log = every == 1 ? "GPU search failed on 3 batches in a row, continuing on the CPU." : "searching them on the CPU: failure injected (test)";
        });
      }
      for (const Size buffer : {1, 2, 4})
      {
        add("K-OPEN-10 command buffer " + std::to_string(buffer) + " of 4 fails", "", [buffer](KernelInput& in)
        {
          // 2,000 spectra of 8 charges, each over 9 tiles of Metal: 144,000 jobs, up to 65,536 in a command buffer
          Random random(81);
          for (Size i = 0; i < 66000; ++i) { in.protein(shuffled("GASPVTLNDQ", random)); }
          in.open(4000.0, 4000.0);
          in.set("precursor:max_charge", 8);
          in.set("fragment:min_matched_ions", 2);
          in.set("scoring:max_candidates_per_spectrum", 4);
          probes(in, [](std::vector<double>& peaks, Size p) { peaks = {peaks[p % 5], peaks[5 + p % 7], peaks[12]}; }, 33);
          for (MSSpectrum& spectrum : in.spectra) { spectrum.getPrecursors()[0].setCharge(0); }
          in.open_buffer_fault = buffer;
#ifdef __APPLE__
          in.log = "trying once more: Metal: fragment counting: ";
#endif
        });
      }
      return all;
    }();
    return cases;
  }

  /// A whole search whose candidates the device scores (CUDA): the spectra of the case beside ordinary ones
  struct ScoreCase
  {
    std::string name;     ///< as in KernelCase
    std::string branches;
    int scored;           ///< so many spectra of the case are scored on the device; -1: none of the batch, also not the ordinary ones
    std::string fault;    ///< IndexRequest::fault
    std::function<void(KernelInput&)> make;
  };

  inline std::vector<ScoreCase> scoreTable()
  {
    const double inf = std::numeric_limits<double>::infinity(), nan = std::numeric_limits<double>::quiet_NaN();
    // the settings of all cases and the proteins of the ordinary spectra
    const auto start = [](KernelInput& in)
    {
      tryptic(in, 30, 100, 91, false);
      in.set("peptide:max_size", 0);
      in.set("precursor:min_charge", 2);
      in.set("precursor:max_charge", 4);
      in.set("precursor:mass_tolerance_lower", 20.0);
      in.set("precursor:mass_tolerance_upper", 20.0);
      in.set("fragment:mass_tolerance", 20.0);
      in.set("fragment:mass_tolerance_unit", "ppm");
      in.set("fragment:min_matched_ions", 3);
      in.set("scoring:max_candidates_per_spectrum", 30);
    };
    // peptides of the residues of a target, which begin with so many of them as there, and a K
    const auto relatives = [](KernelInput& in, const std::string& of, Size shared, Size n, Random& random)
    {
      for (Size i = 0; i < n; ++i) { in.protein(of.substr(0, shared) + shuffled(of.substr(shared), random) + "K"); }
    };
    const auto massOf = [](const std::string& sequence) { return AASequence::fromString(sequence).getMZ(1); };
    const std::string target = "ADEFGHLLSQSTVEAW";
    std::vector<ScoreCase> all;
    const auto add = [&](const std::string& name, const std::string& branches, int scored, const std::string& fault, const std::function<void(KernelInput&)>& make)
    {
      all.push_back({name, branches, scored, fault, [start, make](KernelInput& in) { start(in); make(in); }});
    };

    add("K-SCORE-02 equal candidates of two isotope errors", "B104 B105 B107 B109", 4, "", [=](KernelInput& in)
    {
      in.set("precursor:isotope_error_min", -1);
      in.set("precursor:isotope_error_max", 1);
      Random random(92);
      for (Size i = 0; i < 4; ++i)
      {
        const std::string first = shuffled(target, random);
        in.protein(first + "NK"); // (D and N: as many prefix ions match, 0.98 Da apart)
        in.protein(first + "DK");
        relatives(in, first + "N", 5, 10, random);
        in.add(prefixIons(first + "N"), massOf(first + "NK"), 2 + int(i % 2), i % 2 == 0);
      }
    });
    add("K-SCORE-03 a modification that is not decoded", "B107", 0, "", [=](KernelInput& in)
    {
      Random random(93);
      const std::string sequence = shuffled("M" + std::string(20, 'G') + std::string(20, 'A') + std::string(22, 'S'), random) + "K"; // (64 residues)
      in.protein(sequence);
      in.set("modifications:variable", std::vector<std::string>{"Oxidation (M)"});
      std::vector<double> ions = prefixIons(sequence);
      for (Size i = sequence.find('M'); i < ions.size(); ++i) { ions[i] += 15.994915; }
      in.add(ions, massOf(sequence) + 15.994915);
    });
    for (const int queries : {128, 130})
    {
      add("K-SCORE-04 " + std::to_string(queries) + " queries of a spectrum", "", queries == 128 ? 1 : -1, "", [=](KernelInput& in)
      {
        Random random(95);
        in.protein(target + "K");
        relatives(in, target, 5, 10, random);
        in.set("precursor:min_charge", 1);
        in.set("precursor:max_charge", queries == 128 ? 16 : 13); // (of 8 isotope errors, or 10)
        in.set("precursor:isotope_error_min", queries == 128 ? -3 : -5);
        in.set("precursor:isotope_error_max", 4);
        in.add(prefixIons(target), massOf(target + "K"), 2, false);
      });
    }
    for (const int candidates : {64, 65})
    {
      add("K-SCORE-04 " + std::to_string(candidates) + " candidates of a spectrum", "", candidates == 64 ? 1 : -1, "", [=](KernelInput& in)
      {
        Random random(96);
        in.protein(target + "K");
        relatives(in, target, 5, 100, random);
        in.set("scoring:max_candidates_per_spectrum", candidates);
        in.add(prefixIons(target), massOf(target + "K"));
      });
    }
    add("K-SCORE-04 64 candidates of a spectrum, scored by the CPU", "", 0, "", [=](KernelInput& in)
    {
      Random random(96);
      in.protein(target + "K");
      relatives(in, target, 5, 100, random);
      in.set("scoring:max_candidates_per_spectrum", 64);
      std::vector<double> peaks; // (ions between two peaks, as in K-SCORE-05: the device leaves the scores to the CPU, which needs all candidates)
      for (const double ion : prefixIons(target)) { peaks.insert(peaks.end(), {ion - 0.001, ion + 0.001}); }
      in.add(peaks, massOf(target + "K"));
    });
    add("K-SCORE-04 fragments of charge 9", "B107", 0, "", [=](KernelInput& in)
    {
      Random random(97);
      relatives(in, target, 5, 10, random);
      in.set("fragment:max_charge", 9);
      in.set("precursor:max_charge", 12);
      in.add(prefixIons(target), massOf(target + "K"), 10);
    });
    // The peptides of all swaps of two neighbours in the target: each has a prefix ion of its own in place of one of the target. All of these
    // have peaks of one intensity, 1 ppm and a little (1e-8 of it) off: the scores differ by less than the device can tell
    const auto near_ties = [=](KernelInput& in)
    {
      Random random(98);
      relatives(in, target, 3, 8, random);
      std::vector<double> peaks;
      const auto peak = [&peaks](double ion) { peaks.push_back(ion * (1.0 + 1e-6 * (1.0 + 1e-8 * double(peaks.size())))); };
      for (const double ion : prefixIons(target + "K")) { peak(ion); }
      in.protein(target + "K");
      for (Size i = 3; i + 1 < target.size(); ++i)
      {
        std::string swapped = target + "K";
        std::swap(swapped[i], swapped[i + 1]);
        if (swapped == target + "K") { continue; }
        in.protein(swapped);
        peak(prefixIons(swapped)[i]);
      }
      MSSpectrum& spectrum = in.add(peaks, massOf(target + "K"));
      for (Peak1D& p : spectrum) { p.setIntensity(50.0f); }
    };
    add("K-SCORE-05 near ties", "", 1, "", near_ties);
    add("K-SCORE-05 without memory for the scoring", "", -1, "score", near_ties);
    add("K-SCORE-05 ions between two peaks, and candidates of one score", "", 0, "", [=](KernelInput& in)
    {
      Random random(99);
      relatives(in, target, 5, 10, random);
      std::vector<double> peaks;
      for (const double ion : prefixIons(target)) { peaks.insert(peaks.end(), {ion - 0.001, ion + 0.001}); }
      in.add(peaks, massOf(target + "K"));
      const std::string twins = "SAMPLETHREEVV";
      for (const char* pair : {"LL", "LI", "IL", "II"}) { in.protein(twins + pair + "K"); }
      in.add(prefixIons(twins), massOf(twins + "LLK"));
    });
    // Peaks without a finite intensity above 0 are left out before the search
    for (const auto& [name, intensity] : {std::pair("a peak of no number", nan), std::pair("an infinite peak", inf), std::pair("no peak above 0", 0.0)})
    {
      add(std::string("K-SCORE-06 ") + name, "", intensity == 0.0 ? 0 : 1, "", [=, intensity = float(intensity)](KernelInput& in)
      {
        Random random(100);
        relatives(in, target, 5, 10, random);
        MSSpectrum& spectrum = in.add(prefixIons(target), massOf(target + "K"));
        spectrum[7].setIntensity(intensity);
        if (intensity == 0.0f) { for (Peak1D& p : spectrum) { p.setIntensity(0.0f); } }
      });
    }
    return all;
  }
}
