// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer: Oliver Kohlbacher $
// $Authors: Oliver Kohlbacher $
// --------------------------------------------------------------------------

#pragma once

// Small searches for the tests of VerSE: the parameters, spectra of generated proteins, the threads, and the results as text

#include <OpenMS/VerSETestHelpers.h>

#include <OpenMS/ANALYSIS/ID/VERSE/VerSEAlgorithm.h>
#include <OpenMS/FORMAT/FileHandler.h>
#include <OpenMS/FORMAT/IdXMLFile.h>
#include <OpenMS/KERNEL/MSExperiment.h>
#include <OpenMS/METADATA/PeptideIdentificationList.h>
#include <OpenMS/METADATA/ProteinIdentification.h>
#include <OpenMS/SYSTEM/File.h>
#include <OpenMS/SYSTEM/TempFiles.h>

#include <atomic>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

namespace OpenMS::VerSETest
{
  using Values = std::map<std::string, ParamValue>;

  /// A closed search on the CPU, with decoys, without calibration, rescoring and FDR filters; then @p values
  inline void configure(VerSEAlgorithm& algo, const Values& values = {})
  {
    Param p = algo.getParameters();
    p.setValue("precursor:mass_tolerance_lower", 10.0);
    p.setValue("precursor:mass_tolerance_upper", 10.0);
    p.setValue("precursor:mass_tolerance_unit", "ppm");
    p.setValue("modifications:fixed", std::vector<std::string>{});
    p.setValue("modifications:variable", std::vector<std::string>{"Oxidation (M)"});
    p.setValue("calibration:enabled", "false");
    p.setValue("rescore", "false");
    p.setValue("FDR:PSM", 0.0);
    p.setValue("decoys", "generate");
    p.setValue("gpu", "off");
    for (const auto& [name, value] : values) { p.setValue(name, value); }
    algo.setParameters(p);
  }

  /// The peptides of @p db and those of its decoys, as a search indexes them
  struct Peptides
  {
    std::vector<AASequence> targets, decoys;
    explicit Peptides(const std::vector<FASTAFile::FASTAEntry>& db)
    {
      VerSEAlgorithm algo;
      configure(algo);
      const VerSEAlgorithm::SearchContext context = algo.prepareContext(db, false);
      for (const auto& entry : context.fragment_index.getPeptides())
      {
        (entry.protein_idx < db.size() ? targets : decoys).push_back(context.fragment_index.reconstructModifiedSequence(entry, context.db));
      }
    }
  };

  /// A run with the spectra of @p targets and of @p decoys peptides drawn from @p peptides, in turns. Those of decoys have about 8 of their
  /// ions, as matches by chance, those of targets all: Percolator can tell them apart
  inline PeakMap run(const Peptides& peptides, Size targets, Size decoys, uint64_t seed)
  {
    Random random(seed);
    PeakMap spectra;
    for (Size i = 0; i < targets + decoys; ++i)
    {
      const bool decoy = decoys > 0 && i % ((targets + decoys) / decoys) == 0;
      const std::vector<AASequence>& from = decoy ? peptides.decoys : peptides.targets;
      const AASequence* peptide = &from[random.below(from.size())];
      while (decoy && peptide->size() < 12) { peptide = &from[random.below(from.size())]; }
      MSSpectrum spectrum = probe(*peptide, 2 + int(i % 2), random, 0, decoy ? 0 : 20);
      if (decoy)
      {
        std::vector<Size> kept;
        for (Size k = 0; k < spectrum.size(); k += spectrum.size() / 8) { kept.push_back(k); }
        spectrum.select(kept);
      }
      spectrum.setNativeID("scan=" + std::to_string(i + 1));
      spectrum.setRT(double(i));
      spectra.addSpectrum(std::move(spectrum));
    }
    return spectra;
  }

  /// Counts its copies: a file in flight is searched by a copy of the algorithm, which has one of the consumer
  struct CountedConsumer
  {
    std::atomic<int>* now;
    std::atomic<int>* most;
    CountedConsumer(std::atomic<int>& n, std::atomic<int>& m) : now(&n), most(&m) { add(); }
    CountedConsumer(const CountedConsumer& other) : now(other.now), most(other.most) { add(); }
    CountedConsumer& operator=(const CountedConsumer&) = delete;
    ~CountedConsumer() { --*now; }
    void add()
    {
      const int n = ++*now;
      int m = *most;
      while (m < n && !most->compare_exchange_weak(m, n)) {}
    }
    void operator()(Size, const VerSEAlgorithm::SearchResult&) const {}
  };

  /// What a search says about a file as the text of its idXML file, without the identifier and the date of the run
  inline std::string text(std::vector<ProteinIdentification> proteins, PeptideIdentificationList peptides)
  {
    for (ProteinIdentification& run : proteins)
    {
      run.setIdentifier("run");
      run.setDateTime(DateTime());
    }
    for (PeptideIdentification& psm : peptides) { psm.setIdentifier("run"); }
    const std::string file = TempFiles::getTemporaryFile();
    IdXMLFile().store(file, proteins, peptides);
    std::string content;
    {
      std::ifstream in(file, std::ios::binary);
      content.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    File::remove(file);
    return content;
  }
  inline std::string text(const VerSEAlgorithm::SearchResult& result) { return text(result.protein_ids, result.peptide_ids); }
}
