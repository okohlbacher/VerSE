// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer:  $
// $Authors: Raphael Förster $
// --------------------------------------------------------------------------

// Private implementation header of VerSEAlgorithm: the declarations, types and inline helpers that its source
// files (VerSEAlgorithm*.cpp) share. Not installed.

#pragma once

#include "OmpRootThread.h"
#include "SpectrumGenerators.h"
#include <OpenMS/ANALYSIS/ID/VERSE/VerSEAlgorithm.h>

#include <OpenMS/ANALYSIS/ID/FragmentIndex.h>
#include <OpenMS/CHEMISTRY/TheoreticalSpectrumGenerator.h>
#include <OpenMS/CONCEPT/Constants.h>
#include <OpenMS/SYSTEM/TempFiles.h>
#include <OpenMS/SYSTEM/SysInfo.h>
#include <OpenMS/DATASTRUCTURES/Param.h>
#include <OpenMS/FORMAT/FASTAFile.h>
#include <OpenMS/FORMAT/OPTIONS/PeakFileOptions.h>
#include <OpenMS/METADATA/PeptideIdentificationList.h>
#include <OpenMS/KERNEL/MSExperiment.h>
#include <OpenMS/KERNEL/MSSpectrum.h>
#include <OpenMS/KERNEL/StandardTypes.h>
#ifdef WITH_ONNX
#include <OpenMS/ML/PEPTDEEP/PeptDeepMS2Inference.h>
#include <OpenMS/ML/PEPTDEEP/PeptDeepRTInference.h>
#endif

#include <algorithm>
#if defined(_OPENMP) && defined(__GLIBCXX__) // libstdc++'s parallel mode (not libc++)
#include <parallel/algorithm> // __gnu_parallel::nth_element (medianAndMADBySelection)
#define VERSE_GNU_PARALLEL
#endif
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
  #include <omp.h>
#endif

#if defined(__linux__)
  #include <cstdint>
  #include <sys/mman.h> // madvise (resizeWithParallelFaults)
  #include <unistd.h>   // sysconf
#endif

namespace OpenMS
{
  /// See VerSEAlgorithm::peptdeep_sessions_ (empty in a build without ONNX Runtime, where PeptDeep cannot predict)
  struct VerSEAlgorithm::PeptDeepSessions_
  {
#ifdef WITH_ONNX
    std::mutex loading; ///< held to load the models: the files call annotatePeptDeepFeatures_() at the same time
    std::unique_ptr<PeptDeepMS2Inference> ms2;
    std::unique_ptr<PeptDeepRTInference> rt; ///< (loaded last: set once both are)
#endif
  };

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
    /// The proteins of part @p part, in the database of ctx_
    std::span<const FASTAFile::FASTAEntry> proteins_(const Size part) const
    {
      const Size size = algo_.database_chunk_size_, offset = part * size;
      return std::span<const FASTAFile::FASTAEntry>(ctx_.db).subspan(offset, std::min(size, ctx_.db.size() - offset));
    }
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
    const Size parts_; ///< (of the proteins)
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

  namespace Internal
  {
    /// The registry guard of the multi-file search (defined in MetaInfoRegistry.cpp): while on, the meta value
    /// names that the calling thread registers in MetaInfo's registry are counted; returns the previous setting
    bool countMetaNamesOfThread(bool on);
    /// The index the next name of MetaInfo's registry gets, and the count of the names registered while counted, read
    /// together
    std::pair<UInt, UInt> metaNameCounts();
  }

  namespace Internal::VerSEAlgorithmHelpers
  {
    /// The FragmentIndex parameters that VerSEAlgorithm does not share with it: it sets them itself when it passes its
    /// parameters on (fragmentIndexParameters_()). 'decoys' is VerSE's own enum (auto/generate/ignore), the FragmentIndex
    /// gets 'false'; 'ions:electron_ions' follows from the spectra of the index; 'fragment:min_matched_ions' is VerSE's
    /// minimum over all scored ions, the FragmentIndex gets 1 (a candidate needs one matched index ion); 'low_memory' 'auto' is
    /// decided by VerSEAlgorithm::chooseChunkSize_(), the FragmentIndex gets 'true' or 'false'. Every other
    /// FragmentIndex parameter is one of VerSE's, defined in the same way (checked in the constructor,
    /// FragmentIndex::checkSharedParameters()).
    inline const std::vector<std::string>& fragmentIndexParametersNotShared()
    {
      static const std::vector<std::string> names{"decoys", "ions:electron_ions", "fragment:min_matched_ions", "low_memory"};
      return names;
    }

#ifdef _OPENMP
/// omp_get_level(), which the OpenMP 2.0 of MSVC lacks: there an inactive enclosing region (if(false), one thread)
/// counts as none, which only makes the thread lending of BackgroundSpectra a no-op inside such a region.
inline int parallelLevel()
{
  #if _OPENMP >= 200805
  return omp_get_level();
  #else
  return omp_in_parallel() ? 1 : 0;
  #endif
}
#endif

    // The large parallel loops (preprocessing, scoring) that the searches of this process run at the moment: with several
    // files in flight, each with all threads oversubscribed the CPUs, and the loops waited at their ends for threads that
    // did not run. Counted while an object lives.
    struct ActiveLoop
    {
      static inline std::atomic<int> count{0};
      ActiveLoop() { ++count; }
      ActiveLoop(const ActiveLoop&) = delete;
      ActiveLoop& operator=(const ActiveLoop&) = delete;
      ~ActiveLoop() { --count; }

      /// The team of a loop (that counts itself) in a search with @p threads threads: its share, at least a third
      static int team(const int threads) { return std::max({1, threads / std::max(1, count.load()), (threads + 2) / 3}); }

      /// The threads of a loop (that counts itself) if all of them share @p threads: one more in turn, so that the
      /// remainder of the division works as well (8 loops of 64 threads with 21 each had 7 threads each: 56)
      static int share(const int threads)
      {
        static std::atomic<unsigned> turn {0};
        const int loops = std::max(1, count.load());
        return (threads + static_cast<int>(turn++ % loops)) / loops;
      }
    };

    // Destroys the elements of a large container with the OpenMP threads, then the container itself. Destroying the
    // spectra, hits and identifications of a search one after the other is a serial step of 10 - 100 ms each at the
    // end of a search; the elements own their memory, so they can be destroyed in any order.
    // In equal static parts per thread: glibc returns a block to the arena of the thread that allocated it, under that
    // arena's lock. The peak lists were made by the static loop of preprocessSpectra_ (the same parts of the same
    // team), so each thread frees into its own arena; in dynamic chunks most frees waited for the lock of another
    // thread's arena (futex system calls: HeLa 25pc_50_25 at 64 threads 0.44 s for the query spectra instead of 0.06).
    // (Only where the memory goes back depends on this: with another team size or a container changed in between,
    // some frees cross arenas, with the same result.)
    template <typename Container>
    void freeInParallel(Container& container)
    {
      const SignedSize n = static_cast<SignedSize>(container.size());
#pragma omp parallel for schedule(static) if (n >= 256)
      for (SignedSize i = 0; i < n; ++i)
      {
        [[maybe_unused]] const auto released = std::move(container[i]);
      }
      Container().swap(container);
    }

    // Destroys the database of a search. For millions of proteins this takes long even in parallel: their strings lie all over
    // the arenas of glibc, whose locks the threads wait for (77.5 million entries, 64 threads: 15 s). One thread then does it
    // next to what follows, and nobody waits for it: a process that ends meanwhile gives all its memory back at once.
    inline void releaseDatabase(std::vector<FASTAFile::FASTAEntry>& db)
    {
#if defined(__linux__)
      if (db.size() >= 1'000'000)
      {
        try
        {
          std::thread([released = std::move(db)]() {}).detach();
          return;
        }
        catch (...) {} // no thread, or no memory for it: released already, by this one
      }
#endif
      freeInParallel(db);
    }

    // Destroys the elements of a large container on the OpenMP threads that allocated them (owner(i): the thread
    // number of element i in a team of the same size; other numbers are spread over the team), then the container:
    // as freeInParallel(), for elements that a dynamically scheduled loop made. Each thread looks at all owners and
    // frees its own elements, into its own arena.
    template <typename Container, typename Owner>
    void freeOnOwnerThreads(Container& container, const Owner& owner)
    {
      const SignedSize n = static_cast<SignedSize>(container.size());
#pragma omp parallel if (n >= 256)
      {
#ifdef _OPENMP
        const int team = omp_get_num_threads();
        const int me = omp_get_thread_num();
#else
        const int team = 1;
        const int me = 0;
#endif
        for (SignedSize i = 0; i < n; ++i)
        {
          const int o = owner(i);
          if ((o >= 0 ? o % team : 0) == me) { [[maybe_unused]] const auto released = std::move(container[i]); }
        }
      }
      Container().swap(container);
    }

    inline void freeInParallel(PeakMap& spectra)
    {
      freeInParallel(spectra.getSpectra());
      spectra.clear(true);
    }

    // Resizes @p v to @p n elements as resize() does; on Linux, the pages of the storage that it allocates for them are
    // first faulted in by the OpenMP threads (madvise(MADV_POPULATE_WRITE) on parts of the range, Linux 5.14 or later; no
    // access to the storage itself), so that the serial construction of the elements does not take the page faults of
    // the whole block one after the other (619,000 empty spectra, 465 MB: 0.21 s, then 0.015 s for the faults in parallel
    // and 0.07 s for the construction at 64 threads). Elsewhere, or if the call fails, as resize().
    template <typename T>
    void resizeWithParallelFaults(std::vector<T>& v, const Size n)
    {
#if defined(__linux__)
      if (n > v.capacity())
      {
        v.reserve(n);
        const uintptr_t page = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
        const uintptr_t begin = (reinterpret_cast<uintptr_t>(v.data() + v.size()) + page - 1) / page * page;
        const uintptr_t end = reinterpret_cast<uintptr_t>(v.data() + n) / page * page; // whole pages of the new elements
        const SignedSize pages = end > begin ? static_cast<SignedSize>((end - begin) / page) : 0;
        if (pages >= 1024)
        {
          constexpr int populate_write = 23; // MADV_POPULATE_WRITE (EINVAL before Linux 5.14: then the faults come later)
          const SignedSize parts = 256;
#pragma omp parallel for schedule(dynamic, 1)
          for (SignedSize part = 0; part < parts; ++part)
          {
            const uintptr_t from = begin + static_cast<uintptr_t>(pages * part / parts) * page;
            const uintptr_t to = begin + static_cast<uintptr_t>(pages * (part + 1) / parts) * page;
            if (to > from) { madvise(reinterpret_cast<void*>(from), to - from, populate_write); }
          }
        }
      }
#endif
      v.resize(n);
    }

    // Whether MSExperiment::sortSpectra(false) would leave @p spectra as they are: their retention times ascend (equal ones
    // keep their order in its sort) and none is NaN (which would make the order depend on the sort). An O(n) check that
    // saves the O(n log n) sort (0.1-0.2 s for the 250,000 spectra of a timsTOF run).
    inline bool inRetentionTimeOrder(const PeakMap& spectra)
    {
      const MSSpectrum::RTLess rt_less;
      return std::none_of(spectra.begin(), spectra.end(), [](const MSSpectrum& spectrum) { return std::isnan(spectrum.getRT()); })
             && std::adjacent_find(spectra.begin(), spectra.end(),
                                   [&rt_less](const MSSpectrum& a, const MSSpectrum& b) { return rt_less(b, a); }) == spectra.end();
    }
    /// The m/z of the monoisotopic precursor peak of an observed precursor m/z that FragmentIndex matched at the isotope
    /// offset @p isotope_offset (13C spacings, theoretical minus observed: it searches shifted_mass = precursor_mass +
    /// isotope_offset * C13C12, so M_theo ~ M_obs + isotope_offset * C13C12): observed + offset * C13C12 / charge. The
    /// precursor errors of the PSMs (PRECURSOR_ERROR_PPM_USERPARAM), of the calibration and of the run statistics are
    /// those of this m/z.
    inline double monoisotopicPrecursorMZ(double observed_mz, int isotope_offset, double charge)
    {
      return observed_mz + static_cast<double>(isotope_offset) * Constants::C13C12_MASSDIFF_U / charge;
    }
    // For the log
    inline std::string gibibytes(const size_t bytes)
    {
      const size_t tenths = (bytes / 1024 * 10 + (size_t(1) << 19)) >> 20;
      return std::to_string(tenths / 10) + "." + std::to_string(tenths % 10) + " GiB";
    }
    // Calls f when the scope ends, also when an exception leaves it (f must not throw then).
    template <typename F>
    class OnScopeExit
    {
    public:
      explicit OnScopeExit(F f) : f_(std::move(f)) {}
      OnScopeExit(const OnScopeExit&) = delete;
      OnScopeExit& operator=(const OnScopeExit&) = delete;
      ~OnScopeExit() { f_(); }

    private:
      F f_;
    };

    // A thread that runs a closed search on the GPU (FragmentIndex::querySpectraOnGPU()): the short loops of its batches have
    // OpenMP threads of their own there (VerSEResources::feederThreads()), and the team of the calling thread keeps its size:
    // libgomp ends the threads that a smaller team leaves out and starts them again, which made the calibration of a file
    // nearly three times as long. What query throws is in error after join().
    template <typename F>
    OmpRootThread feederThread(F query, std::exception_ptr& error)
    {
      int threads = 1;
#ifdef _OPENMP
      threads = omp_get_max_threads();
#endif
      return OmpRootThread([query, threads, &error]()
      {
        setThreadsOfHelper(threads); // (as the calling thread; feederThreads() of them run)
        try { query(); }
        catch (...) { error = std::current_exception(); } // (it must not leave the thread)
      }, VerSEResources::feederThreads(threads));
    }

    // Background reads of spectra that lend OpenMP threads of this thread (BackgroundSpectra, below):
    // takeBackThreadsOfEndedRead() gives this thread its threads back if the read has ended (called between the phases
    // of a search, outside of parallel regions); startDeferredRead() starts a read that waits for the rescoring of the
    // search before it; readLendsThreads(): whether a read lends threads of this thread now.
    void takeBackThreadsOfEndedRead();
    void startDeferredRead();
    bool readLendsThreads();
    // helpersOversubscribe(): whether helper threads next to the OpenMP threads of this thread (a reader of its own,
    // a release of dropped hits or spectra) would exceed the logical CPUs of the process. With as many threads as CPUs,
    // the threads that spin at a barrier take the CPUs of the threads that work: at 128 threads on 64 cores with SMT
    // the 8,000-spectrum runs of the benchmark took twice the wall of 64 threads (1.9 s with OMP_WAIT_POLICY=passive,
    // 3.1 s with the default spinning, 1.5 s at 64 threads). The helpers then take threads of this thread instead.
    bool helpersOversubscribe();
    // The first exception that a parallel loop caught (lowest index; others are dropped), rethrown after the loop: an
    // exception must not leave an OpenMP region
    struct FirstError
    {
      std::exception_ptr error;
      SignedSize index = std::numeric_limits<SignedSize>::max();
      void set(SignedSize i)
      {
#pragma omp critical (VerSEAlgorithm_firstError)
        if (i < index)
        {
          index = i;
          error = std::current_exception();
        }
      }
      void rethrow() const
      {
        if (error) std::rethrow_exception(error);
      }
    };

    // A cleavage rule of the form "(?<=[KR])" with an optional "(?!P)" (Trypsin, Trypsin/P, Lys-C, Arg-C, ...; as
    // FragmentIndex's regex-free digest): a site after a residue of the first set unless the next one blocks it
    struct SegmentRule
    {
      std::array<bool, 256> after{};
      std::array<bool, 256> not_before{};
    };

    // True (and @p rule filled) if @p regex is exactly "(?<=[" + letters A-Z + "])", optionally followed by "(?!" + one
    // letter + ")"; every other rule is left to the regex
    inline bool parseSegmentRule(const std::string& regex, SegmentRule& rule)
    {
      const auto is_letter = [](char c) { return c >= 'A' && c <= 'Z'; };
      if (regex.compare(0, 5, "(?<=[") != 0) return false;
      Size i = 5;
      for (; i < regex.size() && is_letter(regex[i]); ++i) rule.after[static_cast<unsigned char>(regex[i])] = true;
      if (i == 5 || regex.compare(i, 2, "])") != 0) return false;
      i += 2;
      if (i == regex.size()) return true;
      if (regex.size() != i + 5 || regex.compare(i, 3, "(?!") != 0 || !is_letter(regex[i + 3]) || regex[i + 4] != ')') return false;
      rule.not_before[static_cast<unsigned char>(regex[i + 3])] = true;
      return true;
    }
    // The per-spectrum containers of scoreSpectraAgainstIndex_(), one set per thread for the whole run: the candidates
    // of the query and the theoretical spectrum of the scorer. Constructed and destroyed once per spectrum, they
    // returned their buffers to the allocator 8,000 times per thread and took fresh ones; kept per thread and cleared
    // between spectra, they keep the capacity the largest spectrum of the thread needed and allocate nothing else. The
    // query appends to the candidates, so they are cleared before every query. (A function-local thread_local, not one
    // in the loop body, so that the OpenMP data-sharing clauses of the loop do not see it.)
    struct ScoringScratch_
    {
      FragmentIndex::SpectrumMatchesTopN top_sms;
      PeakSpectrum theo_spectrum;
      std::vector<uint8_t> theo_ion_series;
    };
    inline ScoringScratch_& scoringScratch_()
    {
      thread_local ScoringScratch_ scratch;
      return scratch;
    }

    // A helper thread that releases spectra, joined when this goes, after the release held before (see
    // releaseSpectraLater_())
    struct SpectraRelease
    {
      std::shared_ptr<void> before;
      std::thread thread;

      ~SpectraRelease()
      {
        if (thread.joinable()) { thread.join(); }
      }
    };

    Param rescoringPercolatorParameters(Param pp, int threads, const VerSEAlgorithm::PercolatorTraining& training,
                                        const Param& extra);

    std::string rescoringEnzyme(const std::string& enzyme, const VerSEAlgorithm::PercolatorTraining& training);

    void annotateStratumQValues(PeptideIdentificationList& peptide_ids);

    // Lets the thread that waits for a spectra reader (BackgroundSpectra::get()) parse chunks of its loadMzMLChunked()
    // with its own OpenMP threads, which would idle otherwise, instead of only waiting for the end of the read.
    class ChunkHelp
    {
    public:
      /// By the reader: from now on, help() runs @p work (which parses chunks until none is left) ...
      void open(std::function<void()> work)
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!done_) { work_ = std::move(work); }
        changed_.notify_all();
      }

      /// ... until the reader closes: waits for the helpers that run it. Also by the reader once it reads no more chunks.
      void close() noexcept
      {
        std::unique_lock<std::mutex> lock(mutex_);
        work_ = nullptr;
        done_ = true;
        changed_.notify_all();
        changed_.wait(lock, [this]() { return helpers_ == 0; });
      }

      /// By the waiting thread: runs the work (with the OpenMP threads of this thread) if the reader opens it, or returns
      /// once the reader closes. The thread then waits for the spectra.
      void help()
      {
        std::function<void()> work;
        {
          std::unique_lock<std::mutex> lock(mutex_);
#ifdef _OPENMP
          waiting_threads_ = omp_get_max_threads();
#else
          waiting_threads_ = 1;
#endif
          changed_.wait(lock, [this]() { return work_ || done_; });
          if (!work_) { return; }
          work = work_;
          ++helpers_;
        }
        const OnScopeExit leave([this]()
        {
          std::lock_guard<std::mutex> lock(mutex_);
          --helpers_;
          changed_.notify_all();
        });
        work();
      }

      /// By the reader: whether the reader took its threads from the thread that waits (see readBorrowsThreads())
      void setLent(const bool lent) { lent_ = lent; }

      /// By the reader, after the chunks: the OpenMP threads for its remaining parallel work, its own @p reader_threads
      /// and, once the thread that waits for the spectra does (help() was called; it does nothing else until it has
      /// them), those of that thread, too (if they were lent: the threads of both; otherwise as many as the larger team)
      int joinThreads(const int reader_threads)
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (waiting_threads_ == 0) { return reader_threads; }
        return lent_ ? reader_threads + waiting_threads_ : std::max(reader_threads, waiting_threads_);
      }

    private:
      std::mutex mutex_;
      std::condition_variable changed_;
      std::function<void()> work_;
      int helpers_ = 0;
      bool done_ = false;
      int waiting_threads_ = 0; // OpenMP threads of the thread that waits for the spectra; 0: it does not wait yet
      bool lent_ = false;
    };

    void loadFASTA(const std::string& filename, std::vector<FASTAFile::FASTAEntry>& entries);

    PeakMap loadMS2Spectra(const std::string& filename, int threads, ChunkHelp* help = nullptr, int chunk_threads = 0,
                           const PeakFileOptions& options = {}, const std::function<bool(const MSSpectrum&)>& keep = {});
    extern thread_local int consumer_lent_threads;
    extern thread_local int reader_lent_threads;

    // The OpenMP threads of this thread, with those that a BackgroundConsumer has lent
    [[maybe_unused]] inline int threadsGiven()
    {
#ifdef _OPENMP
      return omp_get_max_threads() + consumer_lent_threads + reader_lent_threads; // (the budget, loans included)
#else
      return 1;
#endif
    }

    // The OpenMP threads a spectrum file is read with, of those of this thread: at most 16 (the chunked read gets no
    // faster with more). A read in the foreground gets all of them. A read in the background (BackgroundSpectra) takes
    // its threads from this thread, which helps with the rest of the read when it takes the spectra: next to the index
    // build an eighth of them, at least one (measured at 16 and 64 threads on 8,000-spectrum files of six instrument
    // types, against a reader with a quarter or all of the threads next to all threads of this thread: no more busy
    // threads than these, 12-17% less CPU time, 3% more wall time at 16 threads and 4-5% less at 64; a fixed share
    // without the help: 7-10% more wall time at 16 threads, as either side idles its share once it is done); next to the
    // search of another file a quarter, at least one, which this thread takes back between the phases of the search
    // once the read has ended.
    inline int readerThreads([[maybe_unused]] bool background, [[maybe_unused]] bool next_to_index_build = true)
    {
#ifdef _OPENMP
      const int threads = threadsGiven();
      if (!background) { return std::min(threads, 16); }
      return std::clamp(threads / (next_to_index_build ? 8 : 4), 1, 16);
#else
      return 1;
#endif
    }

    // The threads whose number sets the chunks of a read in the background (see loadMzMLChunked()): as many as such a
    // read had before it took its threads from those of this thread (a quarter, at least two; or all, at most 16, if
    // the index build waits for it), so that a file is cut into the same chunks as before. The order in which the
    // parsers of the chunks register the names of the meta values they meet first depends on the chunks.
    inline int chunkThreads([[maybe_unused]] bool awaited)
    {
#ifdef _OPENMP
      const int threads = threadsGiven();
      return awaited ? std::min(threads, 16) : std::clamp(threads / 4, std::min(threads, 2), 16);
#else
      return 1;
#endif
    }

    // The spectra of a file that a helper thread reads (loadMS2Spectra()) with some of the OpenMP threads of this thread
    // (see readerThreads()), while this thread runs its parallel regions with the others: together they keep to the
    // threads they were given (-threads). With all of its threads next to the reader, this thread kept up to twice as
    // many busy (29 cores at 16 threads while the FASTA file was read and the peptides generated and sorted), which
    // costs time wherever the process may not use more cores than it was given (a CPU quota, a shared machine). This
    // thread gets its threads back when it takes the spectra (get()) or no longer waits for them (destruction, start()
    // of the next read). The helper sets its OpenMP threads itself: a new thread starts with the default of the process
    // (OMP_NUM_THREADS or all cores), not with what was set for this one (e.g. by TOPPBase from -threads).
    // Whether a read in the background takes its threads from this thread (see BackgroundSpectra): only if this thread
    // has fewer threads than the process has physical cores (SysInfo::getAvailablePhysicalCores()). With as many threads
    // as cores, or more, the reader runs next to them with threads of its own (chunkThreads()), as before the budget
    // (measured on 64 cores, 20 files: at 64 and 128 threads 1-2% more wall time and 1-7% more CPU time than with the
    // budget; at 16 threads unchanged). Never on a runtime that keeps one number of threads for the whole process
    // (SysInfo::ompThreadCountIsGlobal(), MSVC's vcomp): the loans are per-thread numbers, and a helper thread
    // that set its own would set this thread's (a search of three HeLa files with -threads 12 ran on 3 threads: the
    // reader's quarter, which nothing set back; 128 s instead of about 45 s).
    inline bool readBorrowsThreads()
    {
#ifdef _OPENMP
      if (SysInfo::ompThreadCountIsGlobal()) { return false; }
      static const int cores = static_cast<int>(SysInfo::getAvailablePhysicalCores());
      return threadsGiven() < cores || helpersOversubscribe(); // (or the reader's own threads would exceed the CPUs)
#else
      return false;
#endif
    }

    class BackgroundSpectra;
    extern thread_local BackgroundSpectra* lending_read;
    extern thread_local BackgroundSpectra* deferred_read;

    class BackgroundSpectra
    {
    public:
      BackgroundSpectra() = default;

      /// @p options: what is read (see loadMS2Spectra())
      explicit BackgroundSpectra(const std::string& filename, const bool awaited = false, const PeakFileOptions& options = {})
      {
        start(filename, awaited, 0, options);
      }

      BackgroundSpectra(const BackgroundSpectra&) = delete;
      BackgroundSpectra& operator=(const BackgroundSpectra&) = delete;

      ~BackgroundSpectra()
      {
        if (deferred_read == this) { deferred_read = nullptr; }
        restoreThreads_();
        join_();
      }

      /// Starts to read @p filename, with @p reader_threads (default: readerThreads(true)) of the threads of this thread,
      /// after the read before (if any) has ended and this thread has its threads back. @p awaited: the index build waits
      /// for the spectra (see chunkThreads()). Used by the thread that created it only.
      void start(const std::string& filename, const bool awaited = false, const int reader_threads = 0,
                 const PeakFileOptions& options = {})
      {
        if (deferred_read == this) { deferred_read = nullptr; }
        deferred_ = nullptr;
        restoreThreads_();
        const int chunk_threads = chunkThreads(awaited);
        const bool borrow = readBorrowsThreads();
        const int threads = !borrow ? std::max(chunk_threads, reader_threads) : reader_threads > 0 ? reader_threads : readerThreads(true);
        join_(); // the helper of a read before
        spectra_ = std::future<PeakMap>();
        help_ = std::make_shared<ChunkHelp>();
        help_->setLent(borrow);
        auto task = std::make_shared<std::packaged_task<PeakMap()>>([&filename, threads, chunk_threads, options, help = help_]()
        {
          const OnScopeExit done([&help]() { help->close(); }); // get() waits no longer for chunks to parse
          // the regions of the read take their threads from their clauses; a global number stays the process's
          setThreadsOfHelper(threads);
          Internal::countMetaNamesOfThread(true); // (as in ReadAhead)
          const OnScopeExit uncounted([]() { Internal::countMetaNamesOfThread(false); });
          return loadMS2Spectra(filename, threads, help.get(), chunk_threads, options);
        });
        spectra_ = task->get_future();
        thread_ = OmpRootThread([task]() { (*task)(); }, threads);
#ifdef _OPENMP
        if (!borrow) { return; }
        own_threads_ = omp_get_max_threads();
        omp_set_num_threads(std::max(1, own_threads_ - threads));
        reader_lent_threads = own_threads_ - std::max(1, own_threads_ - threads);
        // taken back early (takeBackThreadsOfEndedRead()) only outside of parallel regions, where this thread runs a
        // single task, whose ICV this is
        if (parallelLevel() == 0) { lending_read = this; }
#endif
      }

      /// Like start(@p filename, false, readerThreads(true, false)), but only when this thread calls startDeferredRead()
      /// (or get()): during the rescoring of the search before, whose Percolator training uses at most 9 threads.
      void startDeferred(const std::string& filename, const PeakFileOptions& options = {})
      {
#ifdef _OPENMP
        if (parallelLevel() != 0 || !readBorrowsThreads()) { start(filename, false, readerThreads(true, false), options); return; } // see start()
#endif
        restoreThreads_();
        join_(); // the helper of a read before
        spectra_ = std::future<PeakMap>();
        help_ = nullptr;
        deferred_ = &filename;
        deferred_options_ = options;
        deferred_read = this;
      }

      /// Starts a deferred read (startDeferred())
      void startNow()
      {
        if (deferred_ != nullptr) { start(*deferred_, false, readerThreads(true, false), deferred_options_); }
      }

      bool valid() const { return spectra_.valid() || deferred_ != nullptr; }

      /// Whether the spectra are read (valid() only)
      bool ready() const { return deferred_ == nullptr && spectra_.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }

      /// Gives this thread its threads back if the spectra are read
      void takeBackThreadsIfRead()
      {
        if (own_threads_ > 0 && ready()) { restoreThreads_(); }
      }

      /// The spectra (valid() only; waits for them; rethrows what the reader threw). Meanwhile, the threads of this
      /// thread that the reader leaves parse chunks of the file with it (see ChunkHelp).
      PeakMap get()
      {
        startNow();
        {
          const OnScopeExit restore([this]() { restoreThreads_(); }); // also if help() throws
          if (help_) { help_->help(); }
        }
        return spectra_.get();
      }

    private:
      void join_() { if (thread_.joinable()) { thread_.join(); } }

      void restoreThreads_() noexcept
      {
#ifdef _OPENMP
        if (own_threads_ > 0) { omp_set_num_threads(own_threads_); reader_lent_threads = 0; }
#endif
        own_threads_ = 0;
        if (lending_read == this) { lending_read = nullptr; }
      }

      std::shared_ptr<ChunkHelp> help_;
      std::future<PeakMap> spectra_;
      OmpRootThread thread_; // the helper
      int own_threads_ = 0; // of this thread, while the helper reads; 0: not reduced
      const std::string* deferred_ = nullptr; // the file of a deferred read
      PeakFileOptions deferred_options_;      // ... and what is read
    };

    // Reads the files of a multi-file search after the first one, in their order, on threads that live as long as this
    // object: each starts the next read as soon as it is done with one, whatever the thread that starts the searches does or
    // waits for, while fewer than a given number of files (window) are being read or wait to be taken.
    class ReadAhead
    {
    public:
      /// @p files of @p locations, @p reads at a time with @p threads OpenMP threads each, in turn on one of @p processors
      ReadAhead(std::vector<Size> files, const std::vector<std::string>& locations, const int reads, const Size window,
                const int threads, const PeakFileOptions& options, const int processors) :
        files_(std::move(files)), spectra_(files_.size()), help_(files_.size()), processor_(files_.size()), window_(window)
      {
        const int chunk_threads = chunkThreads(false);
        readers_.reserve(reads);
        for (int r = 0; r < reads; ++r)
        try
        {
          readers_.emplace_back([this, &locations, threads, chunk_threads, options]()
          {
            setThreadsOfHelper(threads);
            Internal::countMetaNamesOfThread(true); // (names of a file that is read do not disturb the order of those that VerSE writes)
            const OnScopeExit uncounted([]() { Internal::countMetaNamesOfThread(false); }); // (libomp: the thread takes other jobs later)
            while (true)
            {
              Size k;
              {
                std::unique_lock<std::mutex> lock(mutex_);
                changed_.wait(lock, [this]() { return stop_ || next_ == files_.size() || next_ < taken_ + std::max(window_, awaited_); });
                if (stop_ || next_ == files_.size()) { return; }
                k = next_++;
              }
              const OnScopeExit done([this, k]() { help_[k].close(); }); // take() waits no longer for chunks to parse
              processor_[k] = Processor::ofThread();
              try
              {
                PeakMap spectra = loadMS2Spectra(locations[files_[k]], threads, &help_[k], chunk_threads, options);
                const size_t bytes = VerSEResources::spectraMemory(spectra);
                {
                  const std::lock_guard<std::mutex> lock(mutex_);
                  bytes_ += bytes;
                }
                spectra_[k].set_value(std::move(spectra));
              }
              catch (...) { spectra_[k].set_exception(std::current_exception()); }
            }
          }, threads, processors > 1 ? r % processors : Processor::ALL);
        }
        catch (...) { if (readers_.empty()) { throw; } } // (no more threads or memory: the others read all files)
      }

      ReadAhead(const ReadAhead&) = delete;
      ReadAhead& operator=(const ReadAhead&) = delete;

      ~ReadAhead()
      {
        {
          const std::lock_guard<std::mutex> lock(mutex_);
          stop_ = true;
        }
        changed_.notify_all();
        for (OmpRootThread& reader : readers_) { reader.join(); }
      }

      /// From now on, at most @p window files are being read or wait to be taken (0: a file is read once take() waits for it)
      void setWindow(const Size window)
      {
        {
          const std::lock_guard<std::mutex> lock(mutex_);
          window_ = window;
        }
        changed_.notify_all();
      }

      /// The memory of the spectra read so far, also of those taken
      size_t bytes()
      {
        const std::lock_guard<std::mutex> lock(mutex_);
        return bytes_;
      }

      /// Whether @p file is the next one to take
      bool next(const Size file) const { return taken_ < files_.size() && files_[taken_] == file; }

      /// The spectra of the next file (waits for them and helps to parse the chunks of an mzML file; rethrows what the read
      /// threw). By one thread only. @p processor: set to the one that they were read on
      PeakMap take(int* processor = nullptr)
      {
        {
          const std::lock_guard<std::mutex> lock(mutex_);
          awaited_ = 1;
        }
        changed_.notify_all();
        help_[taken_].help();
        std::future<PeakMap> read = spectra_[taken_].get_future();
        read.wait();
        if (processor != nullptr) { *processor = processor_[taken_]; }
        {
          const std::lock_guard<std::mutex> lock(mutex_);
          ++taken_;
          awaited_ = 0;
        }
        changed_.notify_all();
        return read.get();
      }

    private:
      const std::vector<Size> files_;
      std::vector<std::promise<PeakMap>> spectra_; // of each file
      std::vector<ChunkHelp> help_;
      std::vector<int> processor_; // that each is read on (take())
      std::mutex mutex_;
      std::condition_variable changed_;
      Size next_ = 0;  // the first file not being read yet
      Size taken_ = 0; // the first file not taken yet (written by take() only)
      Size window_;    // setWindow()
      Size awaited_ = 0; // 1: take() waits
      size_t bytes_ = 0; // bytes()
      bool stop_ = false;
      std::vector<OmpRootThread> readers_; // (last: they use the others)
    };

    // The consumer of the multi-file search's results (VerSEAlgorithm::setFileResultConsumer()), one result at a time, on a
    // helper thread with two of the OpenMP threads of this thread (one if it has fewer than 8), which lends them (lowers
    // its own) until it takes them back where it starts a phase after the helper has ended
    // (takeBackThreadsOfEndedRead()), when it starts the next consumer, or at the end (finish(), destruction). Only if a read in the background never takes threads from
    // this thread (readBorrowsThreads() false): this thread's number of threads is then changed here only, so it can be
    // set back as it was. Otherwise, or with a single thread, or outside of the top level, the consumer runs here. On a
    // runtime that keeps one number of threads for the process (SysInfo::ompThreadCountIsGlobal()) the helper
    // does not set its number with omp_set_num_threads() (that would set this thread's) but with
    // SysInfo::setOmpThreadsOfThisThread(), which the idXML writer and the QPX export size their teams by.
    // On a GPU the multi-file search asks for more threads and a queue (start()): there the search of a file waited for
    // the idXML of the file five before (the writer formats about 250 MB/s per thread) while the CPUs were mostly idle.
    // There the helpers' threads come on top of this thread's (not lent), and further helpers (start(): writers) take
    // queued results as well, so that several files are consumed at a time (each by one helper, from start to end; the
    // consumer must allow that). A read then never borrows threads and the helpers lend none.
    // The threads of a consumer's helper chosen by BackgroundConsumer::start(), of: the OpenMP threads of the calling
    // thread (@p threads), whether it runs at the top level (@p top_level), readBorrowsThreads() (@p read_borrows),
    // helpersOversubscribe() (@p oversubscribe), the threads asked for (@p wanted_threads; 0: the default) and whether
    // results queue for the helper (@p queued). 0: no helper (the consumer runs on the calling thread); @p lend: the
    // threads are taken from the calling thread's team, else they come on top of it.
    inline int consumerHelperThreads(const int threads, const bool top_level, const bool read_borrows, const bool oversubscribe,
                                     const int wanted_threads, const bool queued, bool& lend)
    {
      lend = true;
      if (!top_level || threads <= 1) { return 0; }
      if (!read_borrows && !(wanted_threads > 0 && queued))
      {
        return wanted_threads > 0 ? std::min(wanted_threads, threads - 1) : std::min(2, std::max(1, threads / 4));
      }
      // With as many threads as CPUs the reader borrows threads of this thread (see helpersOversubscribe()), and the
      // two loans cannot be juggled at once: the consumer then gets one thread of its own (the idXML writer is serial),
      // one more than the CPUs, so that the write still overlaps the search of the next file instead of running here.
      if (wanted_threads == 0 && !oversubscribe) { return 0; }
      lend = false;
      return wanted_threads > 0 ? wanted_threads : 1;
    }
    class BackgroundConsumer;
    extern thread_local BackgroundConsumer* lending_consumer;

    class BackgroundConsumer
    {
    public:
      BackgroundConsumer() = default;
      BackgroundConsumer(const BackgroundConsumer&) = delete;
      BackgroundConsumer& operator=(const BackgroundConsumer&) = delete;
      ~BackgroundConsumer() { finish(); }

      /// Calls @p consumer(@p index, @p result) on a helper thread or here (see above), after the consumer before.
      /// @p wanted_threads > 0: the helper gets that many threads (lent as above, else on top of this thread's), also
      /// where the consumer would otherwise run here. @p queued > 0: while a helper runs, up to that many results wait for
      /// it (consumed in order) instead of this thread waiting for the consumer before; with @p wanted_threads > 0 the
      /// helpers' threads then come on top of this thread's. @p writers > 1 (where the helpers' threads are not lent): up to
      /// that many helpers take queued results, so the results are taken in order but may end out of order.
      void start(const VerSEAlgorithm::FileResultConsumer& consumer, const Size index, const VerSEAlgorithm::SearchResult& result,
                 [[maybe_unused]] const int wanted_threads = 0, const Size queued = 0, const int writers = 1)
      {
        if (queued > 0 && started_())
        {
          std::unique_lock<std::mutex> lock(queue_mutex_);
          queue_space_.wait(lock, [&]() { return queue_.size() < queued || done_.load(std::memory_order_relaxed); });
          if (!done_.load(std::memory_order_relaxed))
          {
            queue_.push_back({&consumer, index, &result});
            // (a helper runs: done_ is false; it takes this result unless another one does)
            const auto end = std::begin(running_) + (lend_ ? 0 : std::min<int>(writers, std::size(running_)));
            const auto free = std::find(std::begin(running_), end, false);
            const int idle = free != end ? static_cast<int>(free - std::begin(running_)) : -1;
            if (idle >= 0) { running_[idle] = true; }
            lock.unlock();
            if (idle >= 0 && !spawn_(idle, nullptr))
            {
              // no thread: the running helper takes the result (it ends only once the queue is empty)
              const std::lock_guard<std::mutex> relock(queue_mutex_);
              running_[idle] = false;
              helperEnded_();
            }
            return;
          }
        }
        finish();
        int helper_threads = 0;
#ifdef _OPENMP
        const int threads = omp_get_max_threads();
        // Two threads, not a quarter: the consumer (the idXML output of VerSE) has the search of the next file to run
        // next to, and with glibc's malloc (default arena settings) each further thread of its team can populate an
        // arena of its own, whose freed memory may remain resident. Search of 6 timsTOF HeLa runs in one process at
        // 64 threads (kim, 64 cores; 16 / 2 helper threads):
        // max RSS 25.9 / 24.5 GiB, wall time 38.2 / 37.2 s, identical output (the idXML of the largest run written in
        // about 2.5 s instead of 1.5 s, still during the search of the next one). The next consumer waits for the one
        // before, so searches shorter than that write wait for it: that run followed by two small ones (0.4 GB) took
        // 17.4 instead of 15.4 s (4 / 8 helper threads: 15.9 / 15.6 s, and less of the memory saved).
        bool lend = true; // the helper's threads are taken from this thread's team
        helper_threads = consumerHelperThreads(threads, parallelLevel() == 0, readBorrowsThreads(), helpersOversubscribe(),
                                               wanted_threads, queued > 0, lend);
#endif
        if (helper_threads > 0)
        {
          helper_threads_ = helper_threads;
#ifdef _OPENMP
          lend_ = lend; // (more helpers only where the threads are not lent: a loan per helper is not juggled)
#endif
          done_ = false;
          running_[0] = true;
          const Queued first{&consumer, index, &result};
          if (spawn_(0, &first))
          {
#ifdef _OPENMP
            if (lend && !SysInfo::ompThreadCountIsGlobal()) // (there it would take them from the searches in flight)
            {
              own_threads_ = threads;
              omp_set_num_threads(threads - helper_threads);
              consumer_lent_threads = helper_threads;
              lending_consumer = this;
            }
#endif
            return;
          }
          running_[0] = false; // no thread: here
        }
        try { consumer(index, result); } catch (...) {}
      }

      /// Gives this thread its threads back if the consumer has ended (at the top level only)
      void takeBackThreadsIfDone()
      {
        if (started_() && done_.load(std::memory_order_acquire)) { finish(); }
      }

      /// Waits for the consumer and gives this thread its threads back
      void finish() noexcept
      {
        for (OmpRootThread& helper : helpers_)
        {
          if (helper.joinable()) { helper.join(); }
        }
#ifdef _OPENMP
        if (own_threads_ > 0) { omp_set_num_threads(own_threads_); consumer_lent_threads = 0; }
#endif
        own_threads_ = 0;
        if (lending_consumer == this) { lending_consumer = nullptr; }
      }

    private:
      struct Queued
      {
        const VerSEAlgorithm::FileResultConsumer* consumer;
        Size index;
        const VerSEAlgorithm::SearchResult* result;
      };

      bool started_() const { return std::any_of(std::begin(helpers_), std::end(helpers_), [](const OmpRootThread& h) { return h.joinable(); }); }

      // Starts helper @p h (running_[h] set) on @p first, else on the queue; false if no thread could be started
      bool spawn_(const int h, const Queued* first)
      {
        if (helpers_[h].joinable()) { helpers_[h].join(); } // (it has ended: running_[h] was false)
        try
        {
          helpers_[h] = OmpRootThread([this, h, item = first != nullptr ? *first : Queued{nullptr, 0, nullptr}, helper_threads = helper_threads_]()
          {
            SysInfo::setOmpThreadsOfThisThread(helper_threads); // (see above; also where the runtime keeps a number per thread)
            setThreadsOfHelper(helper_threads);
            Queued next = item;
            while (true)
            {
              if (next.consumer != nullptr)
              {
                try { (*next.consumer)(next.index, *next.result); } catch (...) {} // (the consumer handles its errors)
              }
              std::unique_lock<std::mutex> lock(queue_mutex_);
              if (queue_.empty())
              {
                running_[h] = false;
                helperEnded_();
                break;
              }
              next = queue_.front();
              queue_.pop_front();
              queue_space_.notify_all();
            }
          }, helper_threads_);
          return true;
        }
        catch (...) { return false; }
      }

      // With queue_mutex_ held, after running_[h] became false: done_ once no helper runs (the queue is empty then)
      void helperEnded_()
      {
        if (std::any_of(std::begin(running_), std::end(running_), [](const bool runs) { return runs; })) { return; }
        done_.store(true, std::memory_order_release);
        queue_space_.notify_all();
      }

      OmpRootThread helpers_[VerSEResources::MOST_WRITERS];
      bool running_[VerSEResources::MOST_WRITERS] = {}; // helper h runs (with queue_mutex_ held; set by start() before it starts)
      int helper_threads_ = 0; // the threads of each helper
      bool lend_ = true; // the helpers' threads are lent by this thread (one helper only)
      std::atomic<bool> done_{false}; // no helper runs (set with queue_mutex_ held, once queue_ is empty)
      std::mutex queue_mutex_;
      std::condition_variable queue_space_;
      std::deque<Queued> queue_; // the results that wait for a helper (start(): queued)
      int own_threads_ = 0; // of this thread, while the helper runs; 0: not lowered
    };

    /// The file order of everything that may register a meta value name while the files of a search are post-processed
    /// next to each other (see the multi-file search): a counter per point, the number of files, from the first one on,
    /// that have passed it. File i passes a point after the files before it (await(), then pass()).
    struct Order
    {
      std::mutex m;
      std::condition_variable cv;
      Size taken = 0;   ///< files below: the result is taken (finish_file(), which registers the names of the run's meta values)
      Size entered = 0; ///< files below: Percolator's core entered (its PIN column names registered), or it never will
      Size applied = 0; ///< files below: the rescoring in file order left (the write-back too; or the search ended)
      Size ended = 0;   ///< files below: the post-processing ended
      /// One post-processing at a time (await(ended, i)): without a rescoring per file, and once the registry guard fired
      std::atomic<bool> one_at_a_time{false};
      bool rescored_before = false; ///< a file before was rescored (used in the rescorings in file order only)

      void await(const Size& counter, const Size i)
      {
        std::unique_lock<std::mutex> lock(m);
        cv.wait(lock, [&counter, i]() { return counter >= i; });
      }
      void pass(Size& counter, const Size i)
      {
        {
          const std::lock_guard<std::mutex> lock(m);
          counter = std::max(counter, i + 1);
        }
        cv.notify_all();
      }

      /// The turns of file i, held by its thread. Its end leaves every turn that the file has not left, each after the
      /// file before: the rescoring in file order, then the post-processing.
      struct Turn
      {
        enum class Rescoring { BEFORE, IN, LEFT }; ///< its rescoring in file order (IN: also after the core, or kept to the end)
        Turn(Order& order, const Size file) : o(order), i(file) {}
        Turn(const Turn&) = delete;
        Turn& operator=(const Turn&) = delete;
        /// A file that did not leave its rescoring in file order (it kept it to the end of its post-processing, or its search
        /// ended or failed before or in it) leaves it after the file before: else the next file's rescoring could run next
        /// to that of the file before (Percolator's process-wide state; the order of the names registered).
        void leaveRescoring()
        {
          if (rescoring != Rescoring::LEFT) { o.await(o.applied, i); }
          rescoring = Rescoring::LEFT;
          o.pass(o.entered, i);
          o.pass(o.applied, i);
        }
        ~Turn()
        {
          leaveRescoring();
          o.await(o.ended, i);
          o.pass(o.ended, i);
        }
        Order& o;
        const Size i;
        Rescoring rescoring = Rescoring::BEFORE;
      };
    };
  } // namespace Internal::VerSEAlgorithmHelpers
} // namespace OpenMS
