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

    /// Device memory a fragment index on the GPU leaves free, for the buffers of the batches (IndexRequest::keep_free): they
    /// took up to 1 GiB. If a batch needs more on CUDA, the index is freed. Metal: the memory is that of the host, too.
#ifdef __APPLE__
    static constexpr size_t GPU_INDEX_KEEP_FREE = size_t(8) << 30;
#else
    static constexpr size_t GPU_INDEX_KEEP_FREE = size_t(2) << 30;
#endif

    /// Whether the GPU takes its memory from that of the host (Metal): a fragment index on the device then counts as main
    /// memory (deviceIndexMemory(), databaseParts())
#ifdef __APPLE__
    static constexpr bool GPU_SHARES_MEMORY = true;
#else
    static constexpr bool GPU_SHARES_MEMORY = false;
#endif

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

    /// The OpenMP threads that feed the GPU for one of the files, of the @p threads of its search: the loops of a batch are short
    static int feederThreads(int threads);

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

    /// With how many of @p threads threads several files can be searched, one after the other, if only @p startable can be started
    static Size threadsWithin(Size threads, Size startable);

    /// The memory that the peaks of @p spectra take, in bytes
    static size_t spectraMemory(const MSExperiment& spectra);

    /// The bytes of the input at @p location: of the file, or of the files of a folder (0 if unknown, as for a remote one)
    static size_t inputBytes(const std::string& location);

    /// The memory that the spectra of the @p most largest of @p files take at most, from the sizes of the files
    static size_t spectraBound(const std::vector<std::string>& files, Size most);

    /// How many files with @p spectra bytes of spectra each fit into the memory available now less the reserve(), with one of them loaded: at least
    /// one, 0 if either is unknown. A file takes about twice its spectra, three times during its search (measured with 40 GiB).
    /// @p index: the memory that an index still to be built will take; @p loaded: the spectra (bytes) of other files that are in memory
    /// already, which count as well
    static Size filesInMemory(size_t spectra, size_t index = 0, size_t loaded = 0);

    /// The memory that this process may still allocate, in bytes (0 if unknown)
    static size_t availableMemory();

    /// The size of a database search, estimated by FragmentIndex::estimateSize()
    struct SearchSize
    {
      size_t peptides = 0;  ///< peptidoforms
      size_t fragments = 0; ///< their fragments
      size_t residues = 0;
    };

    /// With more parts than this for the GPU, the whole database is searched on the CPU if the main memory holds its index
    /// (the parts as counted without the fragment index of a device that shares the memory: with it they may be more)
    static constexpr Size GPU_MAX_PARTS = 8;

    /// The most parts that a device with memory of its own is given so that it holds the fragment index of each. (Whether that
    /// pays, by the number of files: VerSEAlgorithm::chooseChunkSize_())
    static constexpr Size GPU_MAX_INDEXED_PARTS = 16;

    /// Main memory of the index of a search: measured as 48 bytes per peptide and 8 per fragment, and up to half a byte per
    /// fragment for the bucket directories of the query; with the closed search on the GPU, which leaves the fragments out,
    /// 22 to 39 bytes per peptide (Metal: and the 16 of the device's copy)
    static size_t indexMemory(const SearchSize& size, bool without_fragments);

    /// Memory of the fragment index on the device of a closed search on the GPU: 4 bytes per fragment and 16 per peptide for
    /// the starts of its bins (measured on Metal: 87.37 GiB for 20.29e9 fragments of 0.81e9 peptides)
    static size_t deviceIndexMemory(const SearchSize& size);

    /**
      @brief The fewest parts of a database whose indices fit, one at a time, into the memory

      @param[in] largest_part The size of the search of the largest of n parts (n = 1: of the whole database). A part can be larger than
                 the n-th part of the whole, as proteins of different parts share peptides. Called only for an n that fits if they do not.
      @param[in] memory_whole Main memory left for the index of the whole database
      @param[in] memory_parts The same for a part (less with several files: the spectra of all of them, which are searched in groups if they do not fit)
      @param[in] without_fragments Whether the search on the GPU leaves the fragments out (a closed search)
      @param[in] fits_gpu Whether the GPU holds a search of this size; empty: the search stays on the CPU
      @param[in] gpu_only The CPU does not take over (gpu 'always'), however many parts the GPU needs
      @param[in] gpu_index_in_memory The GPU that searches takes its memory from that of the host (GPU_SHARES_MEMORY) and builds
                 a fragment index: the database stays whole if the main memory holds, next to its index, its fragment index on
                 the device (deviceIndexMemory()). Else the parts are such that it holds these of a part and leaves the memory
                 free that the index does (GPU_INDEX_KEEP_FREE) and @p reserve. They are at most GPU_INDEX_GAIN times the parts
                 without the index on the device, and that many if no fewer fit: the device builds its index by the memory of
                 the machine, also where less is available.
      @param[in] reserve Memory that several parts with the index of such a device leave unused (a search in parts keeps more
                 next to its index than one of the whole database)
      @param[in] fits_gpu_index If set: whether the GPU holds the fragment index of a search of this size next to its peptides. The
                 parts are then the fewest with such an index, if they are at most GPU_MAX_INDEXED_PARTS (or, with
                 @p gpu_index_in_memory, GPU_INDEX_GAIN times those without it).
      @return 1: the whole database at once; 0: no number of parts up to 256 fits
    */
    static Size databaseParts(const std::function<SearchSize(Size)>& largest_part, size_t memory_whole, size_t memory_parts, bool without_fragments,
                              const std::function<bool(const SearchSize&)>& fits_gpu, bool gpu_only = false, bool gpu_index_in_memory = false,
                              size_t reserve = 0, const std::function<bool(const SearchSize&)>& fits_gpu_index = {});
  };
}
