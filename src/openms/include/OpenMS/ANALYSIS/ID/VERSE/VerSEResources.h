// Copyright (c) 2002-present, The OpenMS Team -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer:  $
// $Authors: Oliver Kohlbacher $
// --------------------------------------------------------------------------

#pragma once

#include <OpenMS/config.h>
#include <OpenMS/CONCEPT/Types.h>

#include <cstddef>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace OpenMS
{
  class MSExperiment;

  /**
    @brief What VerSE derives from the memory and the cores of the machine: when the GPU searches, who builds its index,
    how many files are read and started ahead, and into how many parts a database is split

    The backends decide by themselves what depends on the device (its memory, the geometry of its kernels).
  */
  struct OPENMS_DLLAPI VerSEResources
  {
    /// gpu 'auto': a closed search of @p files files goes to the GPU from this upper bound of its fragments (open searches always).
    /// Below, the CPU search is about as fast as the setup of the device, which several files share (A30, 32 cores, 298 million
    /// fragments, ten files: 4.7 to 5.3 s with the GPU, 7.3 to 8.0 s without).
    static constexpr size_t gpuMinFragments(const Size files) { return 350'000'000 / (files < 1 ? 1 : files > 8 ? 8 : files); }

    /// What the plans take from the platform. (An argument, so that the tests check the plan of each platform on every one)
    struct Platform
    {
      /// Whether the GPU takes its memory from that of the host (Metal): a fragment index on the device then counts as main
      /// memory (deviceIndexMemory(), databaseParts())
      bool gpu_shares_memory;
      /// Device memory a fragment index on the GPU leaves free, for the buffers of the batches (IndexRequest::keep_free): they
      /// took up to 1 GiB. If a batch needs more on CUDA, the index is freed. Metal: the memory is that of the host, too.
      size_t gpu_index_keep_free;
      size_t gpu_peptide_bytes; ///< main memory of a peptide in a search without fragments on the host (indexMemory())
    };
    static constexpr Platform ON_MAC {true, size_t(8) << 30, 48};
    static constexpr Platform ELSEWHERE {false, size_t(2) << 30, 40};
#ifdef __APPLE__
    static constexpr Platform HERE = ON_MAC;
#else
    static constexpr Platform HERE = ELSEWHERE;
#endif
    static constexpr size_t GPU_INDEX_KEEP_FREE = HERE.gpu_index_keep_free;
    static constexpr bool GPU_SHARES_MEMORY = HERE.gpu_shares_memory;

    /// A part of a database is searched about this many times as fast per peptide with its fragment index on the device as
    /// without (Mac Studio, one Astral file against an ocean metagenome: 211 s for each of four parts without it, 13 s for
    /// each of nine with it): databaseParts() takes up to this many times the parts so that the index of each fits
    static constexpr Size GPU_INDEX_GAIN = 8;

    /// The part of @p memory available that a plan leaves unused: the estimates are not exact, and macOS gives the last
    /// tenth of the memory it reports as free only by compressing other memory (Mac Studio, 224 GiB available: with 216 GiB
    /// used, 34 GiB were compressed; with 200 GiB, 3 GiB)
    static constexpr size_t reserve(const size_t memory) { return memory / 10; }

    /// Whether @p memory available (0: unknown, no) holds an index of @p num_fragments fragments on the host with its bucket
    /// directories (hostIndexMemory()) and @p spectra bytes for the files, next to the reserve(). With @p beside_peptides,
    /// the index is built beside a device that searches so many peptides without one.
    static bool hostIndexFits(size_t num_fragments, size_t beside_peptides, size_t spectra, size_t memory);

    /// Whether indexing at most @p num_fragments fragments on the host with @p threads threads pays beside a device that needs
    /// @p seconds_left for the rest of the search alone: if that is longer than the build takes for that bound, a third longer
    /// than it takes for the fragments of an unspecific digest (three quarters of the bound). On A30 nodes, ten files then stay
    /// in (64 cores: 21.6 s with the host index, 33.9 s without; 32 cores: 30 and 39 s), five not (64 cores: 13.2 and 13.1 s).
    static bool hostIndexPays(double seconds_left, size_t num_fragments, Size threads);

    /// The bytes that hostIndexFits() asks for the index
    static size_t hostIndexMemory(size_t num_fragments, size_t beside_peptides);

    /// Metal: whether the GPU builds the fragment index of the GPU search, else the CPU (whose build scales with the
    /// performance cores: faster than the GPU's with more than 16). CUDA: always the GPU.
    static bool indexOnGPU();
    static constexpr bool indexOnGPU(int performance_cores) { return performance_cores <= 16; }

    /// The OpenMP threads that feed the GPU for one of the files, of the @p threads of its search: the loops of a batch are short
    static int feederThreads(int threads);

    /// How many files a GPU search with @p threads threads hands to the consumer of the results (the idXML writer) at a time, on helpers with
    /// up to four threads each: the results of a group of files come within seconds of each other
    static constexpr int writers(const Size threads) { return threads < 48 ? 2 : threads < 16 * MOST_WRITERS ? static_cast<int>(threads / 16) : MOST_WRITERS; }
    static constexpr int MOST_WRITERS = 8;

    /// The files of a search of several files that are in memory at the same time
    struct FilesInFlight
    {
      Size most = 3;       ///< at most this many are searched or post-processed (one: a file after the other)
      Size ahead = 1;      ///< so many may start before those in flight have the GPU
      Size read_ahead = 1; ///< so many files are read ahead of the one searched (none: only once it is finished),
      Size reads = 1;      ///< and so many of them at a time
      bool few_threads = false; ///< the threads that can be started limit them: each search keeps to a third of the threads
    };

    /// The files in flight of a search with @p threads threads if @p files files fit into the memory (0: unknown): up to
    /// three for eight threads, at least six. More than six pay off where the searches wait for the CPUs and the GPU idles.
    /// @p startable: the threads that can be started, those of the calling thread included (SysInfo::getAvailableThreads())
    static FilesInFlight filesInFlight(Size files, Size threads, Size startable = std::numeric_limits<Size>::max());

    /// Open search queue depth, bounded by the current memory and thread limit.
    static Size openFilesInFlight(Size limit, int gpus, Size threads);

    /// With how many of @p threads threads several files can be searched, one after the other, if only @p startable can be started
    static Size threadsWithin(Size threads, Size startable);

    /// The memory that the peaks of @p spectra take, in bytes
    static size_t spectraMemory(const MSExperiment& spectra);

    /// The bytes of the input at @p location: of the file, or of the files of a folder (0 if unknown, as for a remote one)
    static size_t inputBytes(const std::string& location);

    /// The memory that the spectra of the @p most largest of @p files take at most, from the sizes of the files
    static size_t spectraBound(const std::vector<std::string>& files, Size most);

    /// The memory that the spectra of each of @p files take, from the spectra @p first of the first one and the sizes of the files (inputBytes(); as
    /// the first one where a size is unknown): an mzPeak file is about 5 times smaller than the mzML file; at least half the size as mzML, should
    /// the first file have few MS2 spectra
    static std::vector<size_t> estimateSpectra(const std::vector<std::string>& files, const MSExperiment& first);

    /// How many files with @p spectra bytes of spectra each fit into the memory available now less the reserve(), with one of them loaded: at least
    /// one, 0 if either is unknown. A file takes about twice its spectra, three times during its search (measured with 40 GiB).
    /// The queries and windows for a GPU are not counted: they are made for 2,048 spectra at a time (500 peaks, charges up to 5: 20 MB).
    /// @p index: the memory that an index still to be built will take; @p loaded: the spectra (bytes) of other files that are in memory
    /// already, which count as well
    static Size filesInMemory(size_t spectra, size_t index = 0, size_t loaded = 0);

    /**
      @brief Whether the files of a search in parts leave room for the peptides of all parts, from which the indices are built again:
      if this saves more time than the further groups of files cost

      Built from its kept peptides, an index takes 0.47 (on the device; 0.30 of the CPU time) and 0.77 (on the host) of the time of
      its first build (HLA database, unspecific digest). A further group of files costs up to a third of a build of each part besides (90 HLA
      files, 8 parts, 12 cores with a GeForce RTX 5070). With six files on Metal, five groups that kept the peptides took 36 s, two that did
      not 24 s (medians of five runs). More memory never gives them up again, unless it holds all files in one group without them.

      @param[in] peptides The bytes of the peptides of all parts
      @param[in] file The bytes that a file takes on average
      @param[in] files The number of files
      @param[in] room The memory left for the files of a group and the peptides
      @param[in] parts The number of parts
      @param[in] calibrated Each group of files takes the index of each part but one twice, first for the calibration
      @param[in] on_gpu The device searches the parts, and builds their fragment indices
    */
    static bool peptidesKept(size_t peptides, size_t file, Size files, size_t room, Size parts, bool calibrated, bool on_gpu);

    /// The memory that this process may still allocate, in bytes (0 if unknown)
    static size_t availableMemory();

    /// Asked before memory is filled with @p what, which takes at least @p bytes: a warning if that is more than is left, as the system may
    /// end the process without a message. An exception if it cannot fit: under the limit of a cgroup (container, batch job) or a SLURM job,
    /// if it is more than what is left and all that this process has taken together (part of which may be free to be used again). The free
    /// memory of the machine is no such limit (the system swaps or compresses). The memory that a SLURM job asked for is one, although not every
    /// cluster enforces it. Up to 256 MiB too much pass, as what is left is not known better than that. @p advice: a sentence, what to do.
    /// @exception Exception::InvalidParameter with a message that names the memory
    static void requireMemory(size_t bytes, const std::string& what, const std::string& advice);

    /// The size of a database search, estimated by FragmentIndex::estimateSize()
    struct SearchSize
    {
      size_t peptides = 0;  ///< peptidoforms
      size_t fragments = 0; ///< their fragments
      size_t residues = 0;
      double candidates = 0.0; ///< the peptidoforms in the precursor windows of the spectra given (one in n windows counts n times); 0 without
      size_t repeats = 0;   ///< further peptidoforms that a build generates, and removes after it has asked for the memory of a device
    };

    /// How the peptidoforms of a search spread over the proteins (FragmentIndex::estimateSize(): those of its sample)
    struct ProteinShares
    {
      std::vector<size_t> holders; ///< [m]: the peptidoforms whose sequence m proteins hold (all in [1] without peptide:deduplicate)
      size_t most = 0;             ///< the peptidoforms of one protein, at most
      size_t squares = 0;          ///< the sum of the squares of the numbers of all proteins
      size_t collapsed = 0;        ///< the peptidoforms whose repeats a build does not generate (SearchSize::repeats has those of the others)
    };

    /**
      @brief The size of the largest of @p n parts of a database whose proteins are in a random order

      A peptide that m proteins hold is in n (1 - (1 - 1/n)^m) of the parts, so that each has more than the n-th part of the @p whole: 1.37 times
      for five parts of an ocean metagenome (38.8 million proteins), 4.4 times for 16 of the human proteins with all isoforms (tryptic). Above that
      mean, the largest part has the protein with the most peptidoforms, and a standard deviation of what random proteins have. Of the largest of 2 to 16
      real parts (75 databases and digests, 301 to 1 million proteins), 3 % at most were missing, and 5.5 % with 1,000 proteins; databaseParts()
      adds 5 %. Of 24 and 32 parts of three databases (20,416 to 572,130 proteins), 2.3 % at most were missing. More can be missing with more parts, or a few
      hundred long proteins among many short ones (made up: up to 31 %).
    */
    static SearchSize largestPart(const SearchSize& whole, const ProteinShares& shares, Size n);

    /// With more parts than this for the GPU, the whole database is searched on the CPU if the main memory holds its index
    /// (the parts as counted without the fragment index of a device that shares the memory: with it they may be more)
    static constexpr Size GPU_MAX_PARTS = 8;

    /// The most parts of a database with so many @p residues (decoys included) that a device is given so that it holds the fragment index of each,
    /// where they pay (indexedPartsPay()). An open search has no such index, and a calibrated one takes at most GPU_MAX_PARTS for its sake
    /// (VerSEAlgorithm::chooseChunkSize_()). Where a GPU shares the memory of the host and that holds its index, GPU_INDEX_GAIN limits them.
    ///
    /// 32 for a large metagenome on a device with memory of its own: an A30 needs 24 for 38.8 million proteins of the ocean (13 billion residues). In a
    /// simulation, one Astral file takes 186 s so, and 853 s in the 4 parts whose peptides the A30 holds. The human proteins (23 million residues) need
    /// that many only with many modifications or without an enzyme, on a small GPU. The simulation gives them 0.3 to 1.3 times the time of the
    /// parts without an index, by what a spectrum is assumed to take there; no search has measured it, so that 16 stay their limit.
    static constexpr Size gpuMaxIndexedParts(const size_t residues, const Platform& platform = HERE)
    {
      return !platform.gpu_shares_memory && residues >= (size_t(1) << 30) ? 32 : 16;
    }

    /**
      @name When the whole database is searched in another way instead of in parts (VerSEAlgorithm::chooseChunkSize_())

      Estimated from the peptidoforms, which are indexed once whatever is searched, and the candidates of all files (SearchSize). The
      constants are of closed, unspecific searches of HLA class II runs (8 to 25 residues; a spectrum has 1 candidate per 8,000 peptidoforms).
    */
    //@{
    /// Without a GPU and without enzyme specificity: whether an index of the peptide masses (parameter low_memory), which generates the
    /// fragments of each candidate at every query, is clearly faster than the fragment indices of all parts: with fewer candidates than
    /// LOW_MEMORY_CANDIDATES per peptidoform, or, if the search is @p calibrated and so indexes the parts twice, LOW_MEMORY_CANDIDATES_CALIBRATED.
    ///
    /// Measured on servers with 64 GiB (human proteins, one to three files): with 1.6, 3.4 and 5.5 candidates per peptidoform it took 0.52, 0.93 and
    /// 1.35 times as long as the parts on 12 cores, 0.40, 0.63 and 0.88 times on 64; with a calibration 0.38, 0.69 and 1.01, or 0.29, 0.47 and 0.68
    /// times. Other files with 3.0 to 3.7 took 1.03 to 1.15 times as long on 12 cores without a calibration, 0.75 to 0.82 on 64. With three
    /// phosphorylations, whose combinations are tried for each candidate, 0.6, 2.0 and 3.7: 0.24, 0.67 and 1.67 (32 cores); 2.3: 1.28 (12 cores).
    static bool lowMemoryPays(const SearchSize& size, bool calibrated);
    static constexpr double LOW_MEMORY_CANDIDATES = 2.0;
    static constexpr double LOW_MEMORY_CANDIDATES_CALIBRATED = 3.5; // (MSVC: a declaration of its own in an exported class)

    /// Without enzyme specificity: whether @p cores cores with the fragment index of the whole database are faster than a GPU with memory of its
    /// own that searches it in parts, the largest of them @p part: where other programs leave less than half of the GPU's @p total memory, and the
    /// @p free one does not hold the fragment index of each part. The numbers of cores and files that this takes, and the total memory up to which a
    /// GPU counts as slow enough, are those of the measurements in VerSEAlgorithm::chooseChunkSize_(): an A30 has 24 GiB, an A100 is 1.6 times as fast.
    static bool coresPay(const SearchSize& part, size_t free, size_t total, Size cores, Size files, const Platform& platform = HERE);
    static constexpr Size CORES_FIRST = 48;
    static constexpr Size CORES_FIRST_FILES = 10;
    static constexpr size_t CORES_FIRST_GPU = size_t(24) << 30;

    /// The GPUs that a closed search keeps busy with @p cores cores, which prepare and rescore the spectra, if each GPU has @p total memory and holds
    /// the fragment index of the whole database, @p index bytes: one for each CORES_PER_GPU cores if the index fills it, fewer the less it takes, and
    /// more for windows wider than two of +/- 20 ppm (@p window: Da at 1000 Da, the isotope errors together). A GPU more costs a copy of the index.
    ///
    /// Measured with 64 cores (90 HLA files, class II, calibrated): one H200, 42 % of its memory taken, was busy for 32 to 36 % of the time, and further ones
    /// only took time (15.0, 15.4, 16.8 and 20.1 s with one, two, four and eight). One A30, 60 % taken, was busy for 44 to 50 %, and a second one saved 0.5 of 14 s.
    static Size gpusForCores(size_t index, size_t total, double window, Size cores);
    static constexpr Size CORES_PER_GPU = 32;

    /// Whether more parts than the memory asks for, so that the GPU holds the fragment index of each, are faster than fewer without one, where
    /// @p builds indices are made for them (a calibration takes each part but one twice): from three files and a third as many files as builds on.
    ///
    /// Such parts are several times as fast as a GPU without an index (90 HLA files: A30, 64 cores, 3 parts 41 s, the whole database 263 s; RTX
    /// 5070, 12 cores, 8 parts 187 s, the whole 356 s), but few spectra do not pay for the builds (RTX 5070, ten files: 8 parts 30 s, the whole 51 s;
    /// with a calibration, 15 builds, 46 and 55 s). Measured with the peptides generated in each build: where they are kept (peptidesKept()), a second one costs less.
    ///
    /// Those files have about 50,000 MS2 spectra each. A larger one (up to 740,000) counts as several: one for each 50,000 of @p spectra, those of all
    /// files (0: unknown).
    static bool indexedPartsPay(Size files, Size spectra, Size builds);

    /// At most as many MS2 spectra as in @p bytes of spectraBound(), whatever the format of the files (measured: 43 to 180 kB each)
    static constexpr Size mostSpectra(const size_t bytes) { return bytes >> 15; }
    //@}

    /// Main memory of the index of a search: measured as 48 bytes per peptide and 8 per fragment, and up to half a byte per
    /// fragment for the bucket directories of the query; with the closed search on the GPU, which leaves the fragments out,
    /// 22 to 39 bytes per peptide (Metal: and the 16 of the device's copy). The peptides are those generated, with their repeats:
    /// with 1 to 12.6 times as many as distinct ones, 35 to 66 bytes for each of them on a Mac (without fragments).
    static size_t indexMemory(const SearchSize& size, bool without_fragments, const Platform& platform = HERE);

    /// Memory of the fragment index on the device of a closed search on the GPU: 4 bytes per fragment and 16 per peptide for
    /// the starts of its bins (measured on Metal: 87.37 GiB for 20.29e9 fragments of 0.81e9 peptides)
    static size_t deviceIndexMemory(const SearchSize& size);

    /// The same with what the build of the index on a device with memory of its own (CUDA) takes besides: two buffers for the records (16 bytes) of
    /// up to 2^25 peptides each. The starts of the bins take 7.8 of the 16 bytes per peptide of deviceIndexMemory() (measured): from 134
    /// million peptides on, the buffers fit into the rest. And the residues, of which a part of a large tryptic database has many.
    static size_t deviceIndexBuildMemory(const SearchSize& size);

    /**
      @brief The fewest parts of a database whose indices fit, one at a time, into the memory

      @param[in] largest_part The size of the search of the largest of n parts (n = 1: of the whole database), estimated: 5 % are added to that of a
                 part. It can be larger than the n-th part of the whole, as proteins of different parts share peptides. Called only for an n
                 that fits if they do not: if a part holds an even share and 10 % more, n % for 11 to 50 parts, 50 % for more.
      @param[in] memory_whole Main memory left for the index of the whole database
      @param[in] memory_parts The same for a part (less with several files: the spectra of all of them, which are searched in groups if they do not fit)
      @param[in] without_fragments Whether the search on the GPU leaves the fragments out (a closed search)
      @param[in] fits_gpu Whether the GPU holds a search of this size; empty: the search stays on the CPU
      @param[in] gpu_only The CPU does not take over (gpu 'always'), however many parts the GPU needs
      @param[in] gpu_index_in_memory The GPU that searches takes its memory from that of the host (GPU_SHARES_MEMORY) and builds
                 a fragment index: the database stays whole if the main memory holds, next to its index, its fragment index on
                 the device (deviceIndexMemory()). Else the parts are such that it holds these of a part and leaves the memory
                 free that the index does (GPU_INDEX_KEEP_FREE) and @p reserve. They are at most GPU_INDEX_GAIN times the parts
                 without the index on the device, and the most of these that the GPU still searches if no fewer fit: the device
                 builds its index by the memory of the machine, also where less is available.
      @param[in] reserve Memory that several parts with the index of such a device leave unused (a search in parts keeps more
                 next to its index than one of the whole database)
      @param[in] fits_gpu_index If set: whether the GPU holds the fragment index of a search of this size next to its peptides. The
                 parts are then the fewest with such an index, if they are at most gpuMaxIndexedParts() (or, with
                 @p gpu_index_in_memory, GPU_INDEX_GAIN times those without it).
      @param[in] platform The platform that searches
      @return 1: the whole database at once; 0: no number of parts up to 256 fits (256 parts are taken if an even share and 10 % more fits)
    */
    static Size databaseParts(const std::function<SearchSize(Size)>& largest_part, size_t memory_whole, size_t memory_parts, bool without_fragments,
                              const std::function<bool(const SearchSize&)>& fits_gpu, bool gpu_only = false, bool gpu_index_in_memory = false,
                              size_t reserve = 0, const std::function<bool(const SearchSize&)>& fits_gpu_index = {}, const Platform& platform = HERE);
  };
}
