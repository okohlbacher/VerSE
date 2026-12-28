// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// Plain C++17 without OpenMS headers: included by nvcc, by FragmentCounterMetal.mm and by FragmentIndex.cpp. Only built
// WITH_CUDA or WITH_METAL.
#include "CandidateScorer.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

/// The functions that FragmentIndex_gpu_faults_test calls: a Windows DLL shows only what is marked
#ifdef _WIN32
  #define OPENMS_GPU_FOR_TESTS __declspec(dllexport)
#else
  #define OPENMS_GPU_FOR_TESTS
#endif

namespace OpenMS::Internal::GPU
{
  /// Layout of FragmentIndex::Fragment
  struct Fragment
  {
    uint32_t peptide;
    float mz;
  };

  /// The m/z range a peak matches at one fragment charge (both ends included)
  struct MzWindow
  {
    float lo;
    float hi;
  };

  /// Count the matches of the windows [window_begin, window_end) for the peptides [first, last)
  struct Query
  {
    uint32_t first;
    uint32_t last;
    uint32_t window_begin;
    uint32_t window_end;
  };

  struct Candidate
  {
    uint32_t peptide;
    uint32_t count; ///< matched (window, fragment) pairs; 0: unused slot
  };

  /**
    @brief A fragment index on the GPU (CUDA or Metal), and the counting of matched fragments for wide precursor windows.

    The peptides are split into tiles whose counters fit into the shared memory of a thread block. A block scans, in every
    bucket a window reaches, only the fragments of its tile (looked up in a table: a bucket is sorted by peptide). All
    m/z comparisons are float comparisons of the values the CPU compares, and the rest is integer: the counts are exact.

    Every function throws std::runtime_error if the device fails (e.g. out of memory). The counter stays usable for
    another call then (unless the device itself has failed): the memory for the queries is allocated at the start, grows
    only for a batch larger than all before it, and is released only after the larger one was allocated.
  */
  class FragmentCounter
  {
  public:
    static constexpr uint32_t MAX_COUNT = 65535;   ///< a peptide must not be able to reach more matches in a query
    static constexpr size_t MAX_QUERIES = 65536;   ///< per call of count()

    /// Uploads an index to GPU device @p device: buckets of @p bucket_size (at most 65535) fragments, ascending in m/z,
    /// each sorted by peptide
    FragmentCounter(int device, const Fragment* fragments, size_t num_fragments, const float* bucket_min_mz, size_t num_buckets,
                    size_t bucket_size, size_t num_peptides);
    ~FragmentCounter();

    /// For every query its @p top_n best candidates with at least @p min_count (>= 1) matches, by descending count, then
    /// ascending peptide: candidates[q * top_n ...], the slots that remain have count 0. Unit tests only: @p failing, from 1 on,
    /// is a command buffer of the counting that fails (Metal).
    void count(const std::vector<Query>& queries, const std::vector<MzWindow>& windows, uint32_t top_n, uint32_t min_count,
               std::vector<Candidate>& candidates, size_t failing = 0);

    /// Number of GPU devices (0 without a driver)
    static int numDevices();

    /// The threads that wait in chooseDevice() although their caller has given them up (TIMEOUT_S): the driver does not answer, and another call
    /// would wait as well. While there is one, chooseDevice() and the calls below that ask or release a device return at once, as without one.
    static inline std::atomic<int> driver_hangs{0};

    /// Whether @p device has the shared memory per block that the open search needs (NVIDIA: not Turing and older; asks for no context)
    static bool countsOn(int device);

    /**
      @brief The GPU device with the most free memory (the first of them) if it has @p required bytes, else -1

      @p free receives the free memory in bytes of every device, by device number (empty without a device). Asking a device
      creates a CUDA context on it, which holds some of its memory: a context created here is kept only on the device chosen
      (for the counters, until releaseDevices()), the others are destroyed again. A call that only asks for the memory
      (@p claim false, no counter follows) does not count as one that chose the device: releaseDevice() of the call that
      chooses it then still destroys the context, and a call that chooses another device does.
    */
    static int chooseDevice(size_t required, std::vector<size_t>& free, bool claim = true);

    /// The free memory in bytes of device @p device, which chooseDevice() chose before (0 if the device fails)
    static OPENMS_GPU_FOR_TESTS size_t freeMemory(int device);

    /// The largest total memory in bytes of the GPU devices. Unlike chooseDevice(), it creates no CUDA context (which
    /// takes 0.15 to 1 s) and keeps none: a size decision that the free memory is checked for later asks this. 0 without
    /// a device, if the driver does not tell, and on Metal (whose chooseDevice() costs nothing).
    static size_t totalMemory();

    /// Whether another device than the one chosen can search as well: it has @p required bytes, and nobody else uses it (nine
    /// tenths of its memory are free). Its context is kept until releaseDevices() then, else destroyed again. It counts as
    /// a call that chose the device: releaseDevice() gives the context up if the device does not search after all.
    static bool keepIfIdle(int device, size_t required);

    /// Device memory for an index of this size, with some left for the queries
    static size_t requiredMemory(size_t num_fragments, size_t num_buckets, size_t num_peptides);

    /// Destroys the CUDA contexts kept by chooseDevice(), after the last use of the devices (nothing without one, nor while
    /// another thread is in chooseDevice() or freeMemory(), e.g. in a hung driver: the end of the process releases them then)
    static void releaseDevices();

    /// Destroys the CUDA context of device @p device if a single call of chooseDevice() or keepIfIdle() kept it and created
    /// it, e.g. for a search that then stays on the CPU (true); one that more calls chose, or that was there before, stays.
    /// No counter of the caller may be on the device any more.
    static bool releaseDevice(int device);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
  };

  /// Where the counters report what they recover from (FragmentIndex: the log of OpenMS)
  inline std::atomic<void (*)(const std::string&)> log_sink{nullptr};
  inline void logMessage(const std::string& message)
  {
    if (const auto sink = log_sink.load()) sink(message);
  }

  /// Unit tests only (FragmentIndex's GPU test hooks): less than the GPU takes, for the next kernels that are compiled (Metal)
  inline std::string metal_limits;

  /// Layout of FragmentIndex::Peptide
  struct Peptide
  {
    uint32_t protein;
    uint32_t mod_bits; ///< active modification slots
    uint16_t start;
    uint16_t length;
    uint32_t mods;     ///< the float m/z on the host; on the device the decoded modifications (PeptideCounter)
  };

  /// What FragmentIndex::generateFragmentsForSeries_() and FragmentIndex::buildModSlots_() compute fragments from
  struct PeptideModel
  {
    /// Where a variable modification applies; those that a fixed modification excludes are left out
    enum Site : uint32_t { ANYWHERE, N_TERM, PROTEIN_N_TERM, C_TERM, PROTEIN_C_TERM };
    struct Modification
    {
      double delta;
      uint32_t site;
    };
    static constexpr uint32_t MAX_MODIFICATIONS = 128;

    double residue_mass[128];
    double fixed_delta[128];
    double fixed_nterm;
    double fixed_cterm;
    double proton;
    double prefix_offsets[3];       ///< b, a, c: the used ones first, then those for electron-activated spectra only
    double suffix_offsets[4];       ///< y, x, z, z+1: likewise
    uint32_t num_prefix, num_prefix_electron; ///< without and with the ions for electron-activated spectra
    uint32_t num_suffix, num_suffix_electron;
    uint32_t min_ion_index;
    float min_mz;
    float max_mz;
    bool clip_nterm_methionine;
    // modifications[residue_mods[aa] ... residue_mods[aa + 1]) of residue aa, in the order of their slots; the terminal
    // ones that are not specific to a residue lie at [nterm_mods, cterm_mods) and [cterm_mods, end_mods)
    uint32_t residue_mods[129];
    uint32_t nterm_mods, cterm_mods, end_mods;
    Modification modifications[MAX_MODIFICATIONS];
  };

  /// What FragmentIndex tells a PeptideCounter about a fragment index on the device (VerSEResources decides where it is built)
  struct IndexRequest
  {
    /// NONE: count without an index; DEVICE: the GPU builds it; HOST: the CPU builds it (Metal only, else as DEVICE)
    enum Build : uint8_t { NONE, DEVICE, HOST };
    Build build = NONE;
    uint32_t top_n = 0;      ///< candidates per query the search asks for (CUDA: a counter that cannot select so many is not made)
    size_t most_fragments = SIZE_MAX; ///< at most so many fragments (CUDA: the records stay from the start if they fit beside them)
    size_t keep_free = 0;    ///< device memory the index leaves free (for the buffers of the batches)
    uint32_t threads = 1;    ///< that the loops of the backend on the host take at most (Metal; those of CUDA ask OpenMP)
    std::string unsuited;    ///< why an index does not suit the search, on any device (empty: it does)
    // Unit tests only (FragmentIndex's GPU test hooks):
    std::string fault;       ///< failures injected into the index: "smoke" (the build), "load" (its kernels), n (every n-th index batch), "memory" (CUDA: no memory for the index batches), "room" (CUDA: none for the entries beside records put in their place), "shared" (CUDA: a third of the shared memory the build takes at once), "hang" (CUDA: the batches do not end in time, with a limit of 2 s for the process from then on), "score" (CUDA, also without an index: no memory for the scoring of a batch)
    bool streamed = false;   ///< the peptide records are not kept on the device next to the index (as when memory is short)
    // Further values of fault. CUDA: "pinned1" and "pinned2" (the first or second pinned block of the batches is not to be had), "upload" (the first
    // batch on the index fails, and then the upload of the records). Metal: "build_stop" (the build on the GPU stops after its first command buffer),
    // "build_timeout" (it has no time), n and "hang" as CUDA
  };

  /**
    @brief Peptides on the GPU, and the counting of their matched fragments without a fragment index.

    The fragments of every peptide in a precursor window are generated on the device and looked up among the peaks of the
    spectrum. For narrow windows in databases so large that their fragment index takes longer to build than to search, or
    does not fit into the memory. The masses are sums of the same doubles in the same order as on the CPU, and the m/z
    comparisons are float comparisons: the counts are exact.

    Every function throws std::runtime_error if the device fails (e.g. out of memory). As with a FragmentCounter, the
    counter stays usable: a failed batch can be uploaded again. After work that did not end in time (TIMEOUT_S), the device
    gets no more: every call fails from then on, of every counter on it, and none is chosen on it again.
  */
  class PeptideCounter
  {
  public:
    static constexpr uint32_t MAX_COUNT = FragmentCounter::MAX_COUNT;
    static constexpr size_t MAX_QUERIES = FragmentCounter::MAX_QUERIES;
    static constexpr uint32_t MAX_LANES = 4;

    struct ElectronQuery : Query
    {
      uint32_t electron; ///< 1: an electron-activated spectrum
      uint32_t series;   ///< ascending series its windows consist of (Staged::masses)
      uint32_t sorted;   ///< (set by the counter)
    };

    /// Uploads to GPU device @p device the peptides and the residues of protein p at
    /// residues[protein_start[p] ... protein_start[p + 1]). It also builds a fragment index of the peptides where @p index
    /// asks for one and the ions and the device suit it (indexState()). The caller keeps @p peptides
    /// (or the copy of them it gives to setPeptides() later) unchanged while the counter exists. @p weights: for stageScoring()
    PeptideCounter(int device, const Peptide* peptides, size_t num_peptides, const std::vector<char>& residues,
                   const std::vector<uint32_t>& protein_start, const PeptideModel& model, const ResidueWeights& weights,
                   const IndexRequest& index = {});
    ~PeptideCounter();

    /// What became of the fragment index, for the log (empty without a request)
    std::string indexState() const;

    /// The fragments of the fragment index (0 without one)
    size_t indexedFragments() const;

    /// The lanes of the device (at most MAX_LANES; one if its memory is short): lane l has the slots 2 l and 2 l + 1. Lanes
    /// are used at the same time, each by one thread: stage(), upload(), launch() and finish() of different lanes may run
    /// next to each other; a retry (upload() to finish()), wait(), setTolerance() and setPeptides() not next to an upload()
    /// or a launch().
    uint32_t lanes() const;

    /// Pinned host memory of a slot for the queries and windows of a batch (stage())
    struct Staged
    {
      ElectronQuery* queries;
      /// The windows by their middle m, which the device widens by the tolerance (stage()). Those of a query are
      /// ElectronQuery::series series one after the other, each ascending and without NaN. The end of series s, counted from
      /// window_begin, are the bits of masses[window_begin - 1 - s]: queries that differ in the number of series share them.
      float* masses;
    };

    /**
      @brief FragmentCounter::count() in steps, so that the device counts one batch while the host prepares the next

      The batches of a lane alternate between its two slots (0 and 1 below), which have their own buffers on the device. stage() gives the
      pinned host memory of a slot for a batch of @p num_queries queries and @p num_masses entries of Staged::masses, whose windows
      have the fragment tolerance @p tolerance (in ppm if @p ppm). The caller fills it (with any threads); upload()
      copies it to the device beside the counting of the other slot; launch() queues its counting and the selection of its
      candidates and returns; finish() waits for them and returns the candidates. A slot
      is staged again only after it is finished (a failed batch can be uploaded again from what was staged). In the order
      stage(s) and upload(s), launch(s), stage(1 - s) and upload(1 - s), launch(1 - s), finish(s), stage(s) and upload(s),
      launch(s), finish(1 - s), ... the device counts a batch while the host waits for the candidates of the one before
      (the device need not wait for the host between them); with finish(s) before launch(1 - s) the order is serial.
    */
    Staged stage(uint32_t slot, size_t num_queries, size_t num_masses, float tolerance, bool ppm);

    /// Pinned host memory of a slot for what the scoring of a batch's candidates needs (stageScoring())
    struct StagedScoring
    {
      ScoreModel* model = nullptr;       ///< nullptr: this device does not score
      ScoredSpectrum* spectra = nullptr;
      uint32_t* ranks = nullptr;         ///< queryRank() of every query
      double* mz = nullptr;              ///< the peaks of the spectra one after the other
      float* intensity = nullptr;
    };
    /// Between stage() and upload(): launch() then scores the candidates of the @p num_spectra spectra of the batch as well, with
    /// what the caller fills in here (0: it does not after all). Not a second attempt. CUDA only, with the peptide records on the
    /// device; not next to the second attempt of another batch, which may put them there. @p every: scored() gives the score of
    /// every candidate, too.
    StagedScoring stageScoring(uint32_t slot, size_t num_spectra, size_t num_peaks, bool every);
    /// Of a scored batch: each spectrum's pool and its candidates, @p top_n places each (of upload())
    struct Scored
    {
      const SpectrumScores* spectra = nullptr; ///< nullptr: not scored
      const RankedCandidate* candidates = nullptr;
      const CandidateScore* every = nullptr;   ///< of each candidate (nullptr: not asked for)
    };
    /// After finish(), valid as long as its candidates; finish() returns nullptr for a scored batch
    Scored scored(uint32_t slot) const;

    /// @p retry: the second attempt of a batch whose first one failed (after wait()); the counter takes the path for it
    /// from how the first one failed (with the fragment index: the counting kernel, or the index after another failure)
    void upload(uint32_t slot, uint32_t top_n, uint32_t min_count, bool retry = false);
    void launch(uint32_t slot);
    /// The candidates as in FragmentCounter::count(), valid until the slot is launched again
    const Candidate* finish(uint32_t slot);
    /// Whether finish() of a launched slot would return without waiting for the device
    bool finished(uint32_t slot) const;

    /// Before the first batch of a query: windows of this fragment tolerance that can span too many m/z bins (windowBins()) are counted
    /// without the fragment index. The tolerance of a batch is that of stage().
    void setTolerance(float tolerance, bool ppm);

    /// The constructor's peptides from now on at @p peptides, e.g. a copy of them whose owner queries now: the records are
    /// uploaded from there if the fragment index is dropped (streamed records). Throws std::runtime_error if @p num_peptides differs.
    void setPeptides(const Peptide* peptides, size_t num_peptides);

    /// What the fragment index did over the run, for the log (nothing if none was built), and for how many peptides the counting kernel
    /// does not have the modifications decoded. CUDA: and its blocks by the shared memory of their launch
    std::string indexSummary() const;

    /// Waits until the device has done the uploads, the counting and the selections given to it, e.g. when a caller leaves
    /// a launched slot without finish() (an exception), before the next caller uploads into it, or before a failed batch is
    /// tried again. Clears the error such a batch left.
    void wait() noexcept;

    /// Device memory for this many peptides and residues, with some left for the queries
    static OPENMS_GPU_FOR_TESTS size_t requiredMemory(size_t num_peptides, size_t num_residues);

    /// The most windows of a query (a denser spectrum is left to the CPU)
    size_t maxWindows() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
  };
}
