// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer:  $
// $Authors: Raphael Förster $
// --------------------------------------------------------------------------

// VerSEAlgorithm: the search of spectrum files against a database in parts (see DatabaseParts_ in VerSEImpl.h)

#include <OpenMS/ANALYSIS/ID/VERSE/VerSEAlgorithm.h>
#include "VerSEImpl.h"

#include <OpenMS/CONCEPT/LogStream.h>
#include <OpenMS/DATASTRUCTURES/StringUtils.h>
#include <OpenMS/SYSTEM/StopWatch.h>
#include <OpenMS/SYSTEM/SysInfo.h>

#include <algorithm>
#include <numeric>

namespace OpenMS
{
  using namespace Internal::VerSEAlgorithmHelpers;

  VerSEAlgorithm::DatabaseParts_::DatabaseParts_(const VerSEAlgorithm& algo, SearchContext& ctx, SharedSearchStats& stats, std::vector<std::string> files,
                                                  const int threads, std::string reason) :
    algo_(algo), ctx_(ctx), stats_(stats), names_(std::move(files)),
    partition_(algo.param_.getValue("database:partition_strategy").toString()),
    parts_((ctx.db.size() + algo.database_chunk_size_ - 1) / algo.database_chunk_size_), threads_(threads), reason_(std::move(reason)), files_(names_.size())
  {
    ctx_.fragment_index.keepGPUs();
    if (algo_.chimeric_enabled_)
    {
      OPENMS_LOG_WARN << "[VerSE] chimeric:enabled is not supported with database:chunk_size > 0 and is ignored." << std::endl;
    }
    if (partition_ != "protein")
    {
      FragmentIndex preflight;
      preflight.setParameters(algo_.fragmentIndexParameters_(false));
      preflight.validatePartition(ctx_.db, algo_.database_chunk_size_, static_cast<int>(algo_.param_.getValue("database:mass_bin_width")));
      temporary_ = std::make_unique<TempDir>();
    }
  }

  void VerSEAlgorithm::DatabaseParts_::prepare_(const VerSEAlgorithm& algo, const Size i, PeakMap&& spectra)
  {
    files_[i] = std::make_shared<FileInParts_>();
    FileInParts_& file = *files_[i];
    file.spectra = std::move(spectra);
    file.electron_ions = algo.countElectronActivated_(file.spectra) > 0;
    file.evidence_to_come = evidence_later_;
    algo.preprocessSearchedSpectra_(file.spectra, names_[i], file.evidence_to_come && !algo_.ion_prior_scored_peaks_ ? nullptr : &file.ion_evidence,
                                     algo_.param_.getValue("annotate:local_fragment_evidence").toBool() && !file.evidence_to_come ? &file.evidence_spectra : nullptr,
                                     algo_.keepsMeasuredPeaks_() ? &file.query_spectra : nullptr, &file.peak_charges);
    const SpectraCounts_ counts = algo.countSpectra_(file.spectra);
    file.without_lists = counts.ms2 - counts.charge_out_of_range;
    without_lists_ += file.without_lists;
    file.hits.resize(file.spectra.size());
    file.pool_stats.resize(file.spectra.size());
    // The file waits for the other parts in memory: without the room of the peaks that are not searched
    for (PeakMap* spectra : {&file.spectra, &file.query_spectra, &file.evidence_spectra})
    {
#pragma omp parallel for schedule(static)
      for (SignedSize s = 0; s < static_cast<SignedSize>(spectra->size()); ++s)
      {
        try { (*spectra)[s].shrink_to_fit(); }
        catch (const std::bad_alloc&) {} // (MSVC: no memory for the copy; the spectrum stays as it is)
      }
    }
    if (partition_ != "compact" && partition_ != "scheduled") { return; }
    if (algo_.self_trained_ion_priors_)
    {
      file.ion_evidence_file = temporary_->getPath() + "/ions-" + StringUtils::toStr(i);
      file.ion_evidence.spill(file.ion_evidence_file);
    }
  }

  size_t VerSEAlgorithm::DatabaseParts_::listsToCome() const
  {
    return without_lists_ * static_cast<Size>(static_cast<int>(algo_.param_.getValue("scoring:max_candidates_per_spectrum"))) * sizeof(FragmentIndex::RankedPeptide);
  }

  bool VerSEAlgorithm::DatabaseParts_::takes_(const Size i, PeakMap& spectra)
  {
    std::string why = "The memory does not hold the spectra of all files";
    const auto fits = [&]()
    {
      const bool index_to_come = beside_ && !indexed_;
      if (another_(i)) { return true; }
      // While the first index is being built, its memory counts in full on top of what it has taken already: asked again then
      if (!index_to_come) { return false; }
      index_ready_.wait();
      return another_(i);
    };
    if (i == first_ || fits())
    {
      try
      {
        spectra = read_(i);
        return true;
      }
      catch (const std::exception& e)
      {
        // The files before get their results, as in a search without parts. The next search() reads this file again, and throws.
        if (i == first_) { throw; }
        why = names_[i] + " could not be read (" + e.what() + ")";
      }
    }
    end_ = i;
    OPENMS_LOG_INFO << "[VerSE] " << why << ": files " << first_ + 1 << " to " << end_
                    << " are searched against all parts of the database, then the next ones." << std::endl;
    return false;
  }

  bool VerSEAlgorithm::DatabaseParts_::calibratesOnParts() const
  {
    return algo_.calibration_enabled_ && !algo_.isOpenSearchMode_() && !algo_.calibratesOnSample_(parts_);
  }

  void VerSEAlgorithm::DatabaseParts_::keepPart_(const bool next_kept)
  {
    if (!part_indexed_ || kept_.empty()) { return; }
    if (by_mass_) // (the ranges are the peptide list: never given up)
    {
      indexed_ = false;
      kept_[part_indexed_->first] = ctx_.fragment_index.keepPeptides();
      return;
    }
    if (!again_) { return; }
    const size_t bytes = next_kept ? 0 : ctx_.fragment_index.getPeptides().capacity() * sizeof(FragmentIndex::Peptide);
    const size_t memory = VerSEResources::availableMemory(); // (0: unknown)
    const size_t reserve = reserve_ + (more_files_ ? reserve_for_files_ : 0);
    if (memory > 0 && memory < reserve) // the files come first
    {
      OPENMS_LOG_DEBUG << "[VerSE] " << gibibytes(memory) << " of memory are left: the peptides of the parts are not kept any more." << std::endl;
      std::vector<FragmentIndex::KeptPeptides>().swap(kept_);
    }
    // (else those of this part, if there is room beside those of the parts before)
    else if (memory == 0 || memory - reserve >= bytes)
    {
      indexed_ = false;
      kept_[part_indexed_->first] = ctx_.fragment_index.keepPeptides();
    }
  }

  void VerSEAlgorithm::DatabaseParts_::index_(const std::function<void(FragmentIndex&)>& build, const bool sample)
  {
    StopWatch watch;
    watch.start();
    indexed_ = false;
    part_indexed_.reset();
    ctx_.fragment_index.clear();
    ctx_.fragment_index.setParameters(algo_.fragmentIndexParameters_(ctx_.electron_ions));
    build(ctx_.fragment_index);
    indexed_ = true;
    ctx_.fragment_index.keepParts();
    if (!sample && !reason_.empty()) // (the first one)
    {
      algo_.logPlan_(ctx_.fragment_index, "the database of " + StringUtils::toStr(ctx_.db.size()) + " proteins (incl. decoys) in "
                     + (by_mass_ ? StringUtils::toStr(parts_) + " parts by peptide mass" :
                        partition_ == "protein" ? StringUtils::toStr(parts_) + " parts of up to " + StringUtils::toStr(algo_.database_chunk_size_) : std::string("mass bins"))
                     + " for " + StringUtils::toStr(names_.size()) + " files (" + reason_ + "), the first one");
      reason_.clear();
    }
    watch.stop();
    stats_.seconds_index_build += watch.getClockTime();
  }

  void VerSEAlgorithm::DatabaseParts_::makePeptides_(const Size part, const size_t bytes)
  {
    if (by_mass_ || part >= parts_ || made_.valid() || (!kept_.empty() && !kept_[part].peptides.empty())) { return; }
    // (the peptides of a small database are made in no time, but those of two parts at once would raise the peak memory)
    if (ctx_.db.size() < 1'000'000 && !FragmentIndex::gpuTestHooks_().small_auto) { return; }
    if (reading_) // the files need the threads, and the memory they take is not known: once all are prepared (eachFile_())
    {
      after_reading_.emplace(part, bytes);
      return;
    }
    // (until the repeated ones are removed, the peptides take up to about three times the memory)
    const size_t memory = VerSEResources::availableMemory(); // (0: unknown)
    if (memory > 0 && memory < reserve_ + reserve_for_files_ + listsToCome() + 3 * bytes) { return; }
#ifdef _OPENMP
    const int threads = std::max(threads_, omp_get_max_threads()); // (threads_ is 1 where search() was given the spectra)
#else
    const int threads = threads_;
#endif
    if (SysInfo::getAvailableThreads() < 4 * static_cast<Size>(threads)) { return; } // (its threads, and as many to sort)
    const auto make = std::make_shared<std::packaged_task<FragmentIndex::KeptPeptides()>>(
      [this, part, threads, parameters = algo_.fragmentIndexParameters_(ctx_.electron_ions)]()
      {
        setThreadsOfHelper(threads);
        FragmentIndex index;
        index.setParameters(parameters);
        return index.partPeptides(proteins_(part));
      });
    try { maker_ = OmpRootThread([make]() { (*make)(); }, threads); }
    catch (const std::system_error&) { return; } // no thread: made when the part is indexed
    made_ = make->get_future();
    made_part_ = part;
  }

  void VerSEAlgorithm::DatabaseParts_::indexPart_(const Size part, const Size next)
  {
    const std::pair<Size, bool> wanted {part, ctx_.electron_ions};
    if (part_indexed_ == wanted) { return; }
    const bool made = made_.valid() && made_part_ == part;
    keepPart_(made || (!kept_.empty() && (!kept_[part].peptides.empty() || (part_indexed_ && part_indexed_->first == part))));
    index_([this, part, next, made](FragmentIndex& index)
    {
      OPENMS_LOG_INFO << "[VerSE] Part " << part + 1 << "/" << parts_ << " of the database"
                      << (made ? " (its peptides were made next to the search of the part before)" : "") << std::endl;
      const auto bytes = [](const std::vector<FragmentIndex::Peptide>& peptides) { return peptides.size() * sizeof(FragmentIndex::Peptide); };
      FragmentIndex::KeptPeptides peptides;
      if (made)
      {
        try { peptides = made_.get(); }
        catch (...) {} // (made again below, which throws if it fails again)
        maker_.join();
      }
      else
      {
        if (!kept_.empty()) { peptides = std::exchange(kept_[part], {}); }
      }
      if (!by_mass_ && peptides.peptides.empty()) { index.buildPart(proteins_(part)); }
      else
      {
        if (made) { makePeptides_(next, bytes(peptides.peptides)); } // (a device searched the part before)
        index.buildAgain(proteins_(part), std::move(peptides));
      }
      if (index.isWithoutFragments()) { makePeptides_(next, bytes(index.getPeptides())); }
    });
    part_indexed_ = wanted;
  }

  bool VerSEAlgorithm::DatabaseParts_::makeRanges_()
  {
    FragmentIndex index;
    index.setParameters(algo_.fragmentIndexParameters_(ctx_.electron_ions));
    const size_t available = VerSEResources::availableMemory();
    const size_t usable = available - VerSEResources::reserve(available);
    const auto all = index.partPeptides(ctx_.db, std::min(mass_whole_limit_, usable / MASS_PEPTIDE_BUILD_BYTES));
    const auto ends = peptideMassRangeEnds(all.peptides, parts_, mass_range_limit_);
    if (ends.empty()) return false;

    std::vector<FragmentIndex::KeptPeptides> ranges(parts_);
    for (Size part = 0, begin = 0; part < parts_; ++part)
    {
      ranges[part].peptides.assign(all.peptides.begin() + begin, all.peptides.begin() + ends[part]);
      begin = ends[part];
    }
    kept_ = std::move(ranges);
    return true;
  }

  void VerSEAlgorithm::DatabaseParts_::count_()
  {
    const FragmentIndex& index = ctx_.fragment_index;
    const Size gpu_fragments = index.getNumGPUFragments(); // (as in the search without parts)
    stats_.indexed_peptides += index.getPeptides().size();
    stats_.indexed_fragments += gpu_fragments > 0 ? gpu_fragments : index.getNumFragments();
    stats_.indexed_fragments_gpu = stats_.indexed_fragments_gpu && gpu_fragments > 0; // (in every part)
    if (index.isPeptideMassMode()) { stats_.peptide_mass_mode = true; }
  }

  void VerSEAlgorithm::DatabaseParts_::pass_(const std::function<void()>& index, const std::function<void(const VerSEAlgorithm&, Size)>& work)
  {
    std::vector<Size> files(end_ - first_);
    std::iota(files.begin(), files.end(), first_);
    while (!files.empty())
    {
      // In the first pass, next to the first files, which are read and prepared meanwhile
      const bool first = files_[first_] == nullptr;
      reading_ = first;
      after_reading_.reset();
      std::promise<void> built;
      index_ready_ = built.get_future().share();
      const auto build_index = [&]()
      {
        try { index(); built.set_value(); }
        catch (...) { built.set_exception(std::current_exception()); }
      };
      OmpRootThread builder;
      const OnScopeExit join([&builder]() { if (builder.joinable()) { builder.join(); } });
      if (first) { builder = OmpRootThread([this, &build_index]() { setThreadsOfHelper(threads_); build_index(); }, threads_); }
      else { build_index(); }

      // ions:by_activation: the index holds c and z+1 ions if any file has electron-activated spectra. Only those spectra are matched
      // against them (see scoreSpectraAgainstIndex_()), so the other files get the results they would get alone. Whether a file has them
      // is known once it is read: those that come to an index without these ions are searched against the next one.
      const bool electron_ions = ctx_.electron_ions;
      std::vector<Size> again;
      std::mutex again_mutex;
      eachFile_(files, [&](const VerSEAlgorithm& algo, const Size i)
      {
        std::shared_future<void>(index_ready_).get(); // (rethrows what the build threw)
        if (files_[i]->electron_ions && !electron_ions)
        {
          const std::lock_guard<std::mutex> lock(again_mutex);
          again.push_back(i);
          return;
        }
        work(algo, i);
      });
      if (first) { more_files_ = end_ < files_.size(); } // (known now; the build of the index, which reads it, has ended)
      if (!again.empty())
      {
        OPENMS_LOG_INFO << "[VerSE] " << again.size() << " files with electron-activated spectra: once more with c and z+1 ions in the index." << std::endl;
        if (builder.joinable()) { builder.join(); }
        ctx_.electron_ions = true;
      }
      files = std::move(again);
    }
  }

  void VerSEAlgorithm::DatabaseParts_::eachFile_(const std::vector<Size>& files, const std::function<void(const VerSEAlgorithm&, Size)>& work)
  {
    const bool first = files_[first_] == nullptr;
    if (!beside_)
    {
      for (const Size i : files) { work(algo_, i); }
      return;
    }
    std::mutex next_mutex; // of next, and held while the spectra of a file are taken: in the order of the files
    std::mutex turn_mutex; // held by the file that the cores search
    Size next = 0;
    std::atomic<Size> prepared{0};
    std::vector<std::exception_ptr> errors(files.size() + 1); // (the last one: no file was taken)
    const int team = std::max(1, threads_ / 3); // (as the files in flight in the multi-file search)
    const auto run = [&](const VerSEAlgorithm& algo)
    {
      setThreadsOfHelper(team);
      while (true)
      {
        Size k = files.size();
        try
        {
          PeakMap spectra;
          {
            const std::lock_guard<std::mutex> lock(next_mutex);
            if (next < files.size() && first && !takes_(files[next], spectra)) { next = files.size(); }
            if (next == files.size()) { return; }
            k = next++;
          }
          if (first) { prepare_(algo, files[k], std::move(spectra)); }
          // Where the cores search, the files take turns with all threads, as those against a whole database do: with a third
          // each, most cores would be idle with few files and at the end of every pass. (With more files at a time, planned for
          // a GPU that was lost since, the cores are busy, and so many teams of all threads might not start.)
          const std::shared_future<void> index(index_ready_);
          index.wait();
          if (first && ++prepared == files.size()) // (not if the memory does not hold all files)
          {
            reading_ = false;
            if (after_reading_) { makePeptides_(after_reading_->first, after_reading_->second); }
          }
          std::unique_lock<std::mutex> turn(turn_mutex, std::defer_lock);
          const bool in_turn = at_a_time_ <= 3 && !ctx_.fragment_index.searchesOnGPU();
          if (in_turn)
          {
            turn.lock();
            setThreadsOfHelper(threads_);
          }
          work(algo, files[k]);
          if (in_turn) { setThreadsOfHelper(team); }
        }
        catch (...)
        {
          errors[k] = std::current_exception();
          const std::lock_guard<std::mutex> lock(next_mutex);
          next = files.size(); // (no further file)
        }
      }
    };
    std::vector<OmpRootThread> workers;
    const auto join = [&workers]() { for (OmpRootThread& worker : workers) { if (worker.joinable()) { worker.join(); } } };
    const OnScopeExit joined(join);
    while (workers.size() < std::min(at_a_time_, files.size()))
    {
      // A copy of the instance holds the members a search writes; its loops have the same number of threads throughout
      const auto algo = std::make_shared<VerSEAlgorithm>(algo_);
      algo->constant_team_ = true;
      workers.emplace_back([&run, algo]() { run(*algo); }, team);
    }
    join();
    for (const std::exception_ptr& error : errors) { if (error) { std::rethrow_exception(error); } } // (that of the first file)
  }

  void VerSEAlgorithm::DatabaseParts_::calibrate_(const VerSEAlgorithm& algo, const Size i, std::span<const FASTAFile::FASTAEntry> db, const CalibrationPart_* part)
  {
    FileInParts_& file = *files_[i];
    PeakMap* query = algo.keepsMeasuredPeaks_() ? &file.query_spectra : nullptr;
    const CalibrationResult_* const given = algo.calibrationGiven_(i);
    if (given != nullptr && part != nullptr && !part->last) { return; }
    file.calibration = given != nullptr ? *given
                       : algo.runCalibrationPass_(file.spectra, ctx_.fragment_index, db, query, ctx_.have_decoys ? ctx_.decoy_string : std::string(),
                                                  ctx_.decoy_is_prefix, &file.peak_charges, part);
    algo.applyRecalibration_(file.calibration, file.spectra, query, file.evidence_spectra.empty() ? nullptr : &file.evidence_spectra,
                             &file.ion_evidence, &file.peak_charges);
    if (!algo.query_raw_spectrum_) { freeInParallel(file.query_spectra); } // (kept for the calibration only)
  }

  void VerSEAlgorithm::DatabaseParts_::score_(const VerSEAlgorithm& algo, const Size i, const Size part,
                                              std::span<const FASTAFile::FASTAEntry> db, const Size offset, const ScanRoute_* route)
  {
    FileInParts_& file = *files_[i];
    FragmentIndex::Tolerances tolerances = ctx_.fragment_index.getTolerances();
    file.calibration.narrow(tolerances);
    algo.scoreSpectraAgainstIndex_(file.spectra, ctx_.fragment_index, db, algo.spectrumGenerators_(),
                                   file.calibration.success ? file.calibration.fragment_tolerance : algo.fragment_mass_tolerance_,
                                   algo.fragment_mass_tolerance_unit_ == "ppm", algo.isOpenSearchMode_(), file.hits, file.pool_stats,
                                   "  file " + StringUtils::toStr(i + 1) + " part " + StringUtils::toStr(part + 1),
                                   algo.query_raw_spectrum_ ? &file.query_spectra : nullptr, &ctx_.db, offset, route, &tolerances,
                                   route ? std::nullopt : std::optional<bool>(false));
    without_lists_ -= std::exchange(file.without_lists, 0);
  }

  void VerSEAlgorithm::DatabaseParts_::searchBins_()
  {
    StopWatch watch;
    watch.start();
    FragmentIndex::MassBins bins;
    bins.width = static_cast<float>(static_cast<int>(algo_.param_.getValue("database:mass_bin_width")));
    bins.compact = partition_ == "compact" || partition_ == "scheduled";
    bins.scheduled = partition_ == "scheduled";
    bins.directory = temporary_->getPath();
    FragmentIndex planner;
    planner.setParameters(algo_.fragmentIndexParameters_(ctx_.electron_ions));
    planner.partition(ctx_.db, algo_.database_chunk_size_, bins);
    std::vector<std::vector<ScanRoute_>> routes(bins.counts.size(), std::vector<ScanRoute_>(files_.size()));
    for (Size i = first_; i < end_; ++i)
    {
      const PeakMap* query = algo_.query_raw_spectrum_ ? &files_[i]->query_spectra : nullptr;
      for (const SignedSize scan : algo_.scoringOrder_(files_[i]->spectra, query))
      {
        const auto visits = planner.routes((query != nullptr ? *query : files_[i]->spectra)[scan], bins);
        for (const Size b : visits)
        {
          routes[b][i].scheduled = bins.scheduled;
          routes[b][i].order.push_back(scan);
          routes[b][i].final_visit.push_back(b == visits.back());
        }
      }
    }
    watch.stop();
    stats_.seconds_index_build += watch.getClockTime();
    OPENMS_LOG_INFO << "[VerSE] Mass partitioning seconds " << watch.getClockTime() << std::endl;

    for (Size b = 0; b < routes.size(); ++b)
    {
      if (std::all_of(routes[b].begin(), routes[b].end(), [](const ScanRoute_& route) { return route.order.empty(); })) { continue; }
      OPENMS_LOG_INFO << "[VerSE] Mass bin " << b + 1 << "/" << routes.size() << std::endl;
      index_([&](FragmentIndex& index) { index.buildBin(ctx_.db, bins, b); });
      count_();
      for (Size i = first_; i < end_; ++i)
      {
        if (!routes[b][i].order.empty()) { score_(algo_, i, b, ctx_.db, 0, &routes[b][i]); }
      }
    }
    indexed_ = false;
    ctx_.fragment_index.clear();
  }

  Size VerSEAlgorithm::DatabaseParts_::search(const Size first, const std::function<PeakMap(Size)>& read, const std::function<bool(Size)>& another, const Size at_a_time)
  {
    if (by_mass_ && !ranges_made_)
    {
      StopWatch watch;
      watch.start();
      try { ranges_made_ = by_mass_ = makeRanges_(); }
      catch (const std::bad_alloc&) { by_mass_ = false; }
      watch.stop();
      stats_.seconds_index_build += watch.getClockTime();
      if (!by_mass_) { OPENMS_LOG_INFO << "[VerSE] The peptide list does not fit the planned mass ranges. Searching protein parts." << std::endl; }
    }
    first_ = first;
    end_ = files_.size();
    beside_ = at_a_time > 1 && partition_ == "protein";
    at_a_time_ = at_a_time;
    read_ = read;
    another_ = another;
    without_lists_ = 0;
    again_ = true;
    // (the same for each group of files, but for the c and z+1 ions, which the last one has if any has)
    stats_.indexed_peptides = stats_.indexed_fragments = 0;
    stats_.indexed_fragments_gpu = true;
    if (!beside_)
    {
      PeakMap spectra;
      for (Size i = first_; i < end_ && takes_(i, spectra); ++i)
      {
        prepare_(algo_, i, std::move(spectra));
        if (files_[i]->electron_ions) { ctx_.electron_ions = true; }
      }
    }
    if (partition_ != "protein") { searchBins_(); return end_; }
    more_files_ = beside_ || end_ < files_.size();

    bool calibrate = algo_.calibration_enabled_ && !algo_.isOpenSearchMode_();
    if (calibrate && algo_.calibratesOnSample_(parts_))
    {
      const std::vector<FASTAFile::FASTAEntry> sample = algo_.buildCalibrationSample_(ctx_.db);
      // (not expected where the memory that is free now made the parts)
      const bool by_memory = first == 0 && static_cast<int>(algo_.param_.getValue("database:chunk_size")) == 0;
      (by_memory ? OPENMS_LOG_WARN : OPENMS_LOG_INFO) << "[VerSE] Calibration on a sample of the database (" << sample.size() << " proteins), not on all of its " << parts_ << " parts ("
                      << (algo_.calibration_recalibrate_ == "curve" ? "calibration:recalibrate curve takes several passes" :
                          parts_ > VerSEResources::GPU_MAX_PARTS ? "too many" : "low_memory")
                      << "), which changes about 1 % of the PSMs." << (by_memory ? " With more free memory (also of the GPU), the parts are fewer." : "") << std::endl;
      pass_([&]() { keepPart_(false); index_([&sample](FragmentIndex& index) { index.build(sample); }, true); }, [&](const VerSEAlgorithm& algo, const Size i) { calibrate_(algo, i, sample); });
      calibrate = false;
    }
    // The calibration spectra of a file are searched against every part, for the hits in the whole database: in reverse
    // order, so that the first part, the last one here, is searched with the calibrated tolerances right away, and the last part, the
    // first one here, is still indexed for the files before
    const auto calibrate_part = [this](const VerSEAlgorithm& algo, const Size i, const Size part)
    {
      const CalibrationPart_ p {ctx_.db, offsetOf_(part), part == 0, files_[i]->calibration_candidates};
      calibrate_(algo, i, proteins_(part), &p);
    };
    for (Size part = parts_ - 1; calibrate && part > 0; --part)
    {
      pass_([this, part]() { indexPart_(part, part - 1); }, [&](const VerSEAlgorithm& algo, const Size i) { calibrate_part(algo, i, part); });
    }
    // Without calibration passes, a group that finds the last part indexed (the one before left it there) takes the parts from the
    // end: one build less. The candidates of the parts are merged in any order (not so in peptide-mass mode;
    // ranges of peptide mass are kept as they are, in their order)
    const bool down = !calibrate && !by_mass_ && part_indexed_ && part_indexed_->first + 1 == parts_ && !ctx_.fragment_index.isPeptideMassMode();
    for (Size k = 0; k < parts_; ++k)
    {
      const Size part = down ? parts_ - 1 - k : k;
      const Size offset = offsetOf_(part);
      if (k > 0) { again_ = more_files_; } // (the part before: by the next files)
      if (k + 1 < parts_)
      {
        pass_([this, part, down]() { indexPart_(part, down ? part - 1 : part + 1); }, [&](const VerSEAlgorithm& algo, const Size i)
        {
          if (calibrate && part == 0)
          {
            calibrate_part(algo, i, part);
            std::vector<std::vector<FragmentIndex::RankedPeptide>>().swap(files_[i]->calibration_candidates);
          }
          score_(algo, i, part, proteins_(part), offset);
        });
      }
      else
      {
        indexPart_(part, parts_);
        for (Size i = first_; i < end_; ++i)
        {
          files_[i]->last_part = proteins_(part);
          files_[i]->offset = offset;
        }
      }
      count_();
    }
    const auto kept = by_mass_ ? 0 : std::count_if(kept_.begin(), kept_.end(), [](const FragmentIndex::KeptPeptides& part) { return !part.peptides.empty(); });
    if (kept > 0)
    {
      OPENMS_LOG_DEBUG << "[VerSE] After files " << first_ + 1 << " to " << end_ << ", the peptides of " << kept << " parts stay in memory for the next files." << std::endl;
    }
    return end_;
  }

  std::vector<std::vector<int>> VerSEAlgorithm::gpusOfParts_(const FragmentIndex& index, const VerSEResources::SearchSize& part, const Size parts, const size_t part_memory,
                                                             const std::vector<std::string>& files) const
  {
    const size_t available = VerSEResources::availableMemory(); // (0: unknown)
    if (available > 0 && available - VerSEResources::reserve(available) < parts * part_memory + VerSEResources::spectraBound(files, 3)) { return {}; }
    const std::vector<int> devices = index.gpusFor(part);
    if (devices.size() < parts) { return {}; }
    std::vector<std::vector<int>> gpus(parts);
    for (Size d = 0; d < devices.size(); ++d) { gpus[d % parts].push_back(devices[d]); }
    return gpus;
  }

  void VerSEAlgorithm::indexPartsBeside_(SearchContext& ctx, const Param& parameters, const std::vector<std::vector<int>>& gpus, const size_t part_memory,
                                         const Size files, const std::string& reason) const
  {
    const Size parts = gpus.size();
    ctx.part_size = database_chunk_size_;
    ctx.other_parts.resize(parts - 1);
    for (Size p = 0; p < parts; ++p) { ctx.indexOfPart(p).clear(); } // (a rebuild: the memory of all first)
    // Until the repeated ones are removed, the peptides of a part take a multiple of their memory
    const size_t available = VerSEResources::availableMemory(); // (0: unknown)
    const Size at_a_time = std::clamp<Size>((available - VerSEResources::reserve(available)) / std::max<size_t>(1, 2 * part_memory), 1, parts);
    int threads = 1;
#ifdef _OPENMP
    threads = std::max(1, omp_get_max_threads() / static_cast<int>(at_a_time));
#endif
    std::atomic<Size> next {0};
    std::vector<std::exception_ptr> errors(parts);
    const auto build = [&]()
    {
      setThreadsOfHelper(threads);
      for (Size p = next++; p < parts; p = next++)
      {
        try
        {
          FragmentIndex& index = ctx.indexOfPart(p);
          index.shareGPUs(FragmentIndex::claimGPUs(gpus[p]));
          index.keepGPUs();
          index.setNumFiles(files);
          index.setParameters(parameters);
          index.replanIfGPULost(true); // (the search starts again then, with one part after the other)
          index.buildPart(ctx.proteinsOfPart(p));
          index.keepParts();
        }
        catch (...)
        {
          errors[p] = std::current_exception();
          next = parts; // (no further part)
        }
      }
    };
    {
      std::vector<OmpRootThread> workers;
      const OnScopeExit join([&workers]() { for (OmpRootThread& worker : workers) { worker.join(); } });
      workers.reserve(at_a_time);
      workers.emplace_back(build, threads);
      try { while (workers.size() < at_a_time) { workers.emplace_back(build, threads); } }
      catch (const std::system_error&) {} // (no more threads: fewer at a time)
    }
    for (const std::exception_ptr& error : errors) { if (error) { std::rethrow_exception(error); } }
    for (Size p = 0; p < parts; ++p)
    {
      logPlan_(ctx.indexOfPart(p), "part " + StringUtils::toStr(p + 1) + "/" + StringUtils::toStr(parts) + " of the database of " + StringUtils::toStr(ctx.db.size())
               + " proteins (incl. decoys), each on devices of its own for " + StringUtils::toStr(files) + " files (" + reason + ")");
    }
  }
} // namespace OpenMS
