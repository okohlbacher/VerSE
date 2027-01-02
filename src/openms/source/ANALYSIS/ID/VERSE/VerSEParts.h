// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer:  $
// $Authors: Raphael Förster $
// --------------------------------------------------------------------------

// Database partitioning shared by the search and its tests. Keep this independent
// of the background readers, which use private library symbols.

#pragma once

#include "OmpRootThread.h"
#include <OpenMS/ANALYSIS/ID/VERSE/VerSEAlgorithm.h>
#include <OpenMS/KERNEL/MSExperiment.h>
#include <OpenMS/SYSTEM/TempFiles.h>

#include <algorithm>
#include <atomic>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace OpenMS
{
  /// A spectrum file of a search in parts of the database, from its preparation to its search against the last part
  struct VerSEAlgorithm::FileInParts_
  {
    PeakMap spectra, query_spectra, evidence_spectra;
    FragmentIonLikelihoodModel::PeakLists ion_evidence;
    std::string ion_evidence_file; ///< that holds ion_evidence meanwhile (empty: ion_evidence does)
    bool evidence_to_come = false; ///< evidence_spectra and ion_evidence (of all peaks) are made of query_spectra after the last part
    PeakCharges_ peak_charges;
    std::vector<std::vector<FragmentIndex::RankedPeptide>> calibration_candidates; ///< of the parts searched so far
    CalibrationResult_ calibration; ///< (the spectra are corrected already)
    bool electron_ions = false; ///< some spectra are scored with c and z+1 ions (ions:by_activation)
    std::vector<std::vector<AnnotatedHit_>> hits;
    std::vector<CandidatePoolStats_> pool_stats;
    std::span<const FASTAFile::FASTAEntry> last_part; ///< still to search: the proteins of the index of the context (empty: none)
    Size offset = 0; ///< of last_part in the database
    Size without_lists = 0; ///< the searched spectra, until the first part is searched
  };

  /**
    @brief The search of spectrum files against a database in parts (database:chunk_size), one index at a time

    The index of a part (or of a mass bin: database:partition_strategy) is built once and searched with all files before the next one is
    built. This is done here for all parts but the last one, whose index is left in the context: search(spectra, ctx, ...) goes on from
    there with each file (in_parts_), so that the last part, the post-processing and the rescoring are those of a search without parts.
  */
  class VerSEAlgorithm::DatabaseParts_
  {
  public:
    /// @p ctx: with the database and its decoy marker; @p stats: gets the numbers of the indices; @p files: their names; @p threads: of
    /// the search (this thread may have fewer now: BackgroundSpectra)
    DatabaseParts_(const VerSEAlgorithm& algo, SearchContext& ctx, SharedSearchStats& stats, std::vector<std::string> files, int threads, std::string reason = "database:chunk_size");
    ~DatabaseParts_() { if (maker_.joinable()) { maker_.join(); } }

    /// Prepares the files from @p first on and searches them, but for the last part (the files before: done with the index). Returns the
    /// end of these files: the first one that @p another(i), asked before each further file i is read, did not take (or that of all files).
    /// @p read(i): the spectra of file i, asked for in the order of the files. @p at_a_time > 1: up to that many files at a time, on helper
    /// threads, the first ones next to the build of the first index; 1: one file after the other on this thread
    Size search(Size first, const std::function<PeakMap(Size)>& read, const std::function<bool(Size)>& another, Size at_a_time);

    /// From now on, the peptides of the parts are kept for the next build of their indices where they leave @p reserve bytes of memory,
    /// and @p for_files more if further files come, and given up once less is left. To be called before the second index is built
    void keepPeptides(const size_t reserve, const size_t for_files)
    {
      kept_.resize(parts_);
      reserve_ = reserve;
      reserve_for_files_ = for_files;
    }

    /// From now on, the files wait for the other parts without their evidence spectra, which are made of the query spectra after the last
    /// part: this saves a third of the memory of a file, but takes longer. Returns whether they do: not if the calibration corrects the m/z of
    /// the query spectra
    bool makeEvidenceLater()
    {
      return evidence_later_ = partition_ == "protein" && algo_.query_raw_spectrum_ && !(algo_.calibration_enabled_ && algo_.calibration_recalibrate_ != "none");
    }

    /// Whether every file is searched against the parts twice, first for its calibration
    bool calibratesOnParts() const;

    Size parts() const { return parts_; }

    static constexpr size_t MASS_PEPTIDE_BUILD_BYTES = 48; ///< estimated peak bytes per generated entry while preparing mass ranges

    /// The parts are ranges of the peptide list of the whole database, sorted by mass, not parts of its proteins: a spectrum then has
    /// candidates in the part or two that hold its precursor mass only. To be called before search(); for closed searches with a
    /// fragment index. The results are the same.
    void divideByMass(size_t whole_limit, size_t range_limit)
    {
      by_mass_ = true;
      mass_whole_limit_ = whole_limit;
      mass_range_limit_ = range_limit;
    }

    /// Whether the memory holds an index now (it is built next to the first files)
    bool indexed() const { return indexed_; }

    /// The memory of the candidate lists that the prepared files do not have yet, because no part was searched with them (at most: full lists)
    size_t listsToCome() const;

    /// File @p i after search(), handed over
    std::shared_ptr<FileInParts_> take(const Size i) { return std::move(files_[i]); }

  private:
    void prepare_(const VerSEAlgorithm& algo, Size i, PeakMap&& spectra);
    /// Whether file @p i belongs to these files, with its @p spectra; if not (the memory, or it cannot be read), they end with the one before
    bool takes_(Size i, PeakMap& spectra);
    /// Builds the index of ctx_ with @p build, timed; the first one, but for a @p sample for the calibration, gives the plan line
    void index_(const std::function<void(FragmentIndex&)>& build, bool sample = false);
    /// The proteins of part @p part, in the database of ctx_ (by_mass_: all)
    std::span<const FASTAFile::FASTAEntry> proteins_(const Size part) const
    {
      if (by_mass_) { return ctx_.db; }
      const Size size = algo_.database_chunk_size_, offset = offsetOf_(part);
      return std::span<const FASTAFile::FASTAEntry>(ctx_.db).subspan(offset, std::min(size, ctx_.db.size() - offset));
    }
    /// Of the proteins of part @p part in the database
    Size offsetOf_(const Size part) const { return by_mass_ ? 0 : part * algo_.database_chunk_size_; }
    /// Builds the mass ranges before the first search pass. Returns false if protein parts are needed instead.
    bool makeRanges_();
    /// Indexes part @p part with index_(), unless the files before have left it there. Where a device searches the parts, the peptides
    /// of part @p next (none: parts_) are made next to its set-up for this one and its search
    void indexPart_(Size part, Size next);
    /// Makes the peptides of part @p part on a thread of its own, unless they are there or the memory does not hold them: those of
    /// the part before take @p bytes
    void makePeptides_(Size part, size_t bytes);
    /// Before the next index is built: takes the peptides out of the index of ctx_, that of a part, if they are to be kept.
    /// @p next_kept: the next index takes its peptides from the kept ones
    void keepPart_(bool next_kept);
    /// Adds the index of ctx_ to stats_
    void count_();
    /// Calls @p index, which builds the index, and @p work(search, i) for each file i, which searches the file against it with that instance
    void pass_(const std::function<void()>& index, const std::function<void(const VerSEAlgorithm&, Size)>& work);
    /// Calls @p work for the @p files, several at a time; in the first pass, once they are read and prepared
    void eachFile_(const std::vector<Size>& files, const std::function<void(const VerSEAlgorithm&, Size)>& work);
    /// Calibration pass of file @p i with the index of ctx_, that of the proteins @p db: a sample, or @p part of the database
    void calibrate_(const VerSEAlgorithm& algo, Size i, std::span<const FASTAFile::FASTAEntry> db, const CalibrationPart_* part = nullptr);
    /// Searches file @p i against the index of ctx_, that of part (or bin) @p part: proteins @p db, from @p offset on in the database
    void score_(const VerSEAlgorithm& algo, Size i, Size part, std::span<const FASTAFile::FASTAEntry> db, Size offset,
                const ScanRoute_* route = nullptr);
    /// database:partition_strategy other than protein: all mass bins, one after the other
    void searchBins_();

    const VerSEAlgorithm& algo_;
    SearchContext& ctx_;
    SharedSearchStats& stats_;
    const std::vector<std::string> names_;
    const std::string partition_;
    const Size parts_; ///< (of the proteins, or of the peptide list: by_mass_)
    bool by_mass_ = false; ///< divideByMass()
    bool ranges_made_ = false; ///< makeRanges_()
    size_t mass_whole_limit_ = 0, mass_range_limit_ = 0; ///< maximum generated entries in the list and one range
    const int threads_;
    bool beside_ = false; ///< several files at a time
    Size at_a_time_ = 1;
    bool evidence_later_ = false; ///< makeEvidenceLater()
    std::function<PeakMap(Size)> read_;
    std::function<bool(Size)> another_;
    std::string reason_; ///< of the parts, for the plan line; empty once it is logged
    std::vector<std::shared_ptr<FileInParts_>> files_; ///< those of the group, from first_ up to end_
    Size first_ = 0, end_ = 0;
    std::atomic<bool> indexed_{false}; ///< indexed()
    std::atomic<Size> without_lists_{0}; ///< listsToCome(): the spectra of these files
    std::shared_future<void> index_ready_; ///< the end of the build of the index
    std::optional<std::pair<Size, bool>> part_indexed_; ///< the part whose index ctx_ holds, and whether with c and z+1 ions (none: another index)
    std::vector<FragmentIndex::KeptPeptides> kept_; ///< the peptides of each part for its next index (empty: none are kept)
    size_t reserve_ = 0, reserve_for_files_ = 0; ///< keepPeptides()
    Internal::VerSEAlgorithmHelpers::OmpRootThread maker_; ///< of made_ (makePeptides_())
    std::future<FragmentIndex::KeptPeptides> made_; ///< the peptides of part made_part_, for its next index (not valid: none)
    Size made_part_ = 0;
    bool reading_ = false; ///< files are read and prepared next to the build of the index (pass_())
    std::optional<std::pair<Size, size_t>> after_reading_; ///< the arguments of makePeptides_() for the end of that
    bool again_ = true;      ///< the part whose index ctx_ holds is indexed again
    bool more_files_ = true; ///< further files come after this group (before its first pass has ended: perhaps)
    std::unique_ptr<TempDir> temporary_; ///< (mass bins)
  };

  namespace Internal::VerSEAlgorithmHelpers
  {
    /// Exclusive ends of nonempty ranges of a mass-sorted peptide list, or empty if a range would exceed its budget.
    inline std::vector<Size> peptideMassRangeEnds(std::span<const FragmentIndex::Peptide> peptides, Size parts, Size range_limit)
    {
      if (parts == 0 || peptides.size() < parts) return {};

      double mass = 0;
#pragma omp parallel for schedule(static) reduction(+: mass)
      for (SignedSize i = 0; i < static_cast<SignedSize>(peptides.size()); ++i) { mass += peptides[i].precursor_mz_; }
      std::vector<Size> ends(parts);
      double sum = 0;
      for (Size part = 0, end = 0; part < parts; ++part)
      {
        const Size begin = end;
        // Reserve one peptide for each remaining range even if a single heavy peptide dominates the mass.
        const Size limit = peptides.size() - (parts - 1 - part);
        const double until = mass * double(part + 1) / double(parts);
        do { sum += peptides[end++].precursor_mz_; }
        while (end < limit && (part + 1 == parts || sum < until));
        if (end - begin > range_limit) return {};
        ends[part] = end;
      }
      return ends;
    }
  }
}
