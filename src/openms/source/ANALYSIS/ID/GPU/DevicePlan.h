// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// What the GPU search plans from numbers alone: memory, lanes, launches, batches. No call of a device: each number of one is an
// argument, so that VerSEResources_test checks the plan for any device on any machine. Plain C++17, included by both backends
// (FragmentCounter.cu, FragmentCounterMetal.mm), by FragmentIndex.cpp and by the tests.
#include "FragmentCounter.h"
#include "FragmentCounterCommon.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace OpenMS::Internal::GPU
{
  /// FragmentCounter::requiredMemory() with tiles of 2^@p tile_bits peptides
  inline size_t openSearchMemory(size_t num_fragments, size_t num_buckets, size_t num_peptides, uint32_t tile_bits)
  {
    const size_t num_tiles = (num_peptides + (size_t(1) << tile_bits) - 1) >> tile_bits;
    return num_fragments * sizeof(Fragment) + num_buckets * (sizeof(float) + (num_tiles + 1) * sizeof(uint16_t)) + MEMORY_RESERVE;
  }

  /// PeptideCounter::requiredMemory() with @p reserve bytes for the batches
  inline size_t closedSearchMemory(size_t num_peptides, size_t num_residues, size_t reserve)
  {
    return num_peptides * sizeof(Peptide) + num_residues + reserve;
  }

  /// The number of chunks of @p size that hold @p n
  inline size_t chunksOf(size_t n, size_t size) { return (n + size - 1) / size; }

  /// The bytes of the index entries of @p peptides peptides, at the @p entries of the first @p done of them
  inline double projectedBytes(size_t entries, size_t done, size_t peptides)
  {
    return double(entries) / double(done) * double(peptides) * sizeof(uint32_t);
  }

  /// The device with the most free memory (the first of them) if it has @p required bytes, else -1
  inline int mostFree(const std::vector<size_t>& free, size_t required)
  {
    const auto most = std::max_element(free.begin(), free.end());
    return most != free.end() && *most >= required ? int(most - free.begin()) : -1;
  }

  /// Nobody else uses the device (nine tenths of its memory are free), and it has @p required bytes
  inline bool idle(size_t free, size_t total, size_t required) { return free >= required && free >= total / 10 * 9; }

  /// For the log of a search that takes @p device alone: that there are others (@p devices with it). Empty: there are none
  inline std::string devicesNotUsed(size_t devices, int device)
  {
    if (devices < 2) return {};
    return "The search uses GPU device " + std::to_string(device) + " only, one of " + std::to_string(devices)
           + ". To use several, name them in the environment variable CUDA_VISIBLE_DEVICES (e.g. 0,1).";
  }

  /// The numbers of the devices that CUDA_VISIBLE_DEVICES = @p names has, if it is a list of different numbers; else empty (names of
  /// devices, or a list that CUDA reads only in part: it ends at the first number that no device has)
  inline std::vector<size_t> devicesListed(const std::string& names)
  {
    std::vector<size_t> numbers;
    for (size_t begin = 0, end = 0; begin <= names.size(); begin = end + 1)
    {
      end = std::min(names.find(',', begin), names.size());
      if (end == begin || end - begin > 4 || names.find_first_not_of("0123456789", begin) < end) return {};
      const size_t number = std::stoul(names.substr(begin, end - begin));
      if (std::find(numbers.begin(), numbers.end(), number) != numbers.end()) return {};
      numbers.push_back(number);
    }
    return numbers;
  }

  /// How many devices CUDA_VISIBLE_DEVICES = @p names has, if these are the numbers from 0 on, each once and in any order; else 0
  inline size_t devicesNamed(const std::string& names)
  {
    const std::vector<size_t> numbers = devicesListed(names);
    for (const size_t n : numbers) if (n >= numbers.size()) return 0;
    return numbers.size();
  }

  /// NVML and CUDA ordinals can differ even on identical cards. Only a complete
  /// list (validated by devicesListed) is independent of that permutation.
  inline bool canNarrowVisibility(const std::vector<size_t>& listed, size_t devices, bool divided)
  {
    return !divided && devices != 0 && listed.size() == devices
           && std::all_of(listed.begin(), listed.end(), [devices](size_t n) { return n < devices; });
  }

  /// FragmentCounter::speed() of an H200: 132 SMs at 1980 MHz
  constexpr size_t H200_SPEED = 132 * 1980;

  /// How many of @p devices an open search of @p batches batches is worth. n devices take batches * b / n + n * s seconds, s to set one up (their
  /// contexts are made one after the other) and b for a batch: least at n = sqrt(batches * b / s), and s is about 40 b (measured on eight H200:
  /// 860 batches took 28.8, 17.4, 13.4 and 14.5 s on 1, 2, 4 and 8 of them). A device of less @p speed (FragmentCounter::speed(); 0: not known)
  /// takes longer for a batch, by the ratio to an H200.
  inline size_t openSearchDevices(size_t batches, size_t devices, size_t speed = H200_SPEED)
  {
    const double per_device = 40.0 * double(speed == 0 ? H200_SPEED : speed) / double(H200_SPEED); // (batches)
    return std::clamp<size_t>(size_t(std::sqrt(batches / per_device)), 1, std::max<size_t>(devices, 1));
  }

  /// The devices that an open search of @p files files claims before its spectra are known, of files of 90 batches each: one more than these
  /// are worth, for larger files or one that fails, up to four. Four at least where the @p total memory of a device (0: not known) is not
  /// that of a fast one, as the speed is known only with a context: each that starts takes 0.3 s, which a search of one or two files does not
  /// get back.
  inline size_t openSearchClaim(size_t files, size_t devices, size_t total)
  {
    const size_t worth = openSearchDevices(files * 90, devices);
    return std::max(worth, total < (size_t(64) << 30) ? 4 : std::min<size_t>(worth + 1, 4));
  }

  /// Whether the 16 bits of the device hold the match counts of a spectrum with @p overlap windows over one m/z, for peptides
  /// of @p max_fragments fragments, and its @p windows (@p max_windows: PeptideCounter::maxWindows()); else it is left to the CPU
  inline bool deviceCounts(size_t overlap, size_t max_fragments, size_t windows, size_t max_windows)
  {
    return overlap * max_fragments <= PeptideCounter::MAX_COUNT && windows <= max_windows;
  }

  /// Whether a batch with @p spectra spectra and @p queries queries ends before a spectrum with @p more
  inline bool batchEnds(size_t spectra, size_t queries, size_t more) { return spectra > 0 && queries + more > PeptideCounter::MAX_QUERIES; }

  /// Prefer a less occupied open-search GPU, using the number of assigned batches only to break ties.
  inline bool preferOpenSlot(double load, double best_load, size_t batches, size_t best_batches)
  {
    return load < best_load || (load < 1 && load == best_load && batches < best_batches);
  }

  /// The plan of the CUDA backend
  struct CudaPlan
  {
    static constexpr uint32_t WARP = 32;
    static constexpr uint32_t TILE_BITS = 15;           ///< FragmentCounter: peptides per tile: 2^15 16-bit counters = 64 kB of shared memory
    static constexpr uint32_t COUNTER_BYTES = (1u << TILE_BITS) * 2; ///< dynamic shared memory: a kernel may declare only 48 kB statically
    static constexpr uint32_t BLOCK = 1024;             ///< threads per block of its counting kernel
    static constexpr uint32_t PEPTIDE_BLOCK = 512;      ///< PeptideCounter: threads per block, one peptide at a time each
    static constexpr uint32_t PEPTIDE_JOB = PEPTIDE_BLOCK * 32; ///< peptides per block
    static constexpr uint32_t SLICE_BITS = 14;          ///< peptides per slice of the fragment index
    static constexpr size_t OPEN_SEARCH_KEYS = (size_t(512) << 20) / sizeof(uint64_t); ///< per active open-search lane
    static constexpr uint32_t CHUNK_SLICES = 2048;      ///< the build streams the peptides in chunks of 0.5 GiB
    /// For the batches of a lane, what an index leaves, too (VerSEResources::GPU_INDEX_KEEP_FREE; measured: 0.6 GiB)
    static constexpr size_t PEPTIDE_RESERVE = size_t(2) << 30;

    /// Bounds the candidate keys of an open-search batch, including a retry if any query can reach the last histogram bin.
    struct OpenSearchKeys
    {
      size_t normal = 0, all = 0;
      bool may_overflow = false;

      void addQuery(size_t first, size_t last, size_t top_n)
      {
        if (first >= last) return;
        const size_t slices = ((last - 1) >> SLICE_BITS) - (first >> SLICE_BITS) + 1;
        normal += std::min(last - first, 2 * top_n * slices);
        all += last - first;
      }

      bool addSpectrum(const OpenSearchKeys& spectrum, size_t limit)
      {
        const bool retry = may_overflow || spectrum.may_overflow;
        const size_t used = retry ? all : normal, more = retry ? spectrum.all : spectrum.normal;
        if (used > limit || more > limit - used) return false;
        normal += spectrum.normal;
        all += spectrum.all;
        may_overflow = retry;
        return true;
      }
    };

    /// FragmentCounter::countsOn(): whether @p optin bytes of shared memory per block are enough for the open search
    static bool openSearch(size_t optin)
    {
      constexpr size_t static_bytes = (BINS + BLOCK + 1) * sizeof(uint32_t); // (countKernel: histogram, ties, cut)
      return optin >= COUNTER_BYTES + static_bytes;
    }

    /// The index left the reserve for the batches of a lane: another lane for each further reserve that is free
    static uint32_t lanes(size_t free) { return uint32_t(std::clamp<size_t>(free / MEMORY_RESERVE, 1, PeptideCounter::MAX_LANES)); }

    /// Bytes of shared memory of selectKernel: twice the candidates of a query, and a warp's
    static size_t selectSharedBytes(uint32_t top_n) { return 2 * (2 * size_t(top_n) + WARP) * sizeof(uint64_t); }
    /// The most candidates of a query that @p optin bytes hold
    static size_t mostSelected(size_t optin) { return (optin / (2 * sizeof(uint64_t)) - WARP) / 2; }

    /// Dynamic shared memory of the counting kernel (peptideKernel) for spectra of up to @p max_windows windows, with @p words words of bins
    static size_t peptideSharedBytes(uint32_t words, uint32_t max_windows)
    {
      return PEPTIDE_JOB * sizeof(uint16_t) + words * 2 * sizeof(uint32_t) + (size_t(words) + 1) * 2 * sizeof(uint16_t)
             + size_t(max_windows) * 2 * sizeof(float) + 16; // (+16: the counts aligned to 16 bytes for selectWarp())
    }
    /// The most windows of a query that fit the shared memory of a block of that kernel, @p optin bytes
    static size_t sharedWindows(size_t optin, uint32_t words)
    {
      constexpr size_t static_bytes = 128 * sizeof(double) + BINS * sizeof(uint32_t) + PEPTIDE_BLOCK * sizeof(uint32_t) + 64;
      const size_t fixed = peptideSharedBytes(words, 0) + static_bytes;
      return optin <= fixed ? 0 : std::min<size_t>(65535, (optin - fixed) / (2 * sizeof(float)));
    }

    /// The most windows of a launch at which a device keeps b blocks of that kernel per SM resident ([b]; -1: none), if it keeps
    /// @p blocks(windows): by bisection, as fewer windows need less shared memory, so never fit fewer blocks
    template <typename Blocks>
    static void occupancyEdges(const Blocks& blocks, size_t window_limit, long (&most_windows)[5])
    {
      std::fill_n(most_windows, 5, -1L);
      for (int b = 1; b < 5 && blocks(0) >= b; ++b)
      {
        long lo = 0, hi = long(window_limit);
        while (lo < hi)
        {
          const long mid = hi - (hi - lo) / 2;
          if (blocks(mid) >= b) lo = mid; else hi = mid - 1;
        }
        most_windows[b] = lo;
      }
    }
    /// The blocks per SM that the device keeps resident in a launch for queries of up to @p windows windows
    static int residentBlocks(const long (&most_windows)[5], uint32_t windows)
    {
      int blocks = 0;
      while (blocks < 4 && most_windows[blocks + 1] >= long(windows)) ++blocks;
      return blocks;
    }

    /// The launches of a batch: jobs [0, num_dense) for the DENSE kernel, the next num_large, whose queries have up to max_windows
    /// windows (0: one launch), and the rest with up to small_windows
    struct Launches
    {
      size_t num_dense = 0, num_large = 0;
      uint32_t max_windows = 0, small_windows = 0;
    };
    /// The jobs of the queries with more windows than @p window_limit come first in @p jobs: the DENSE kernel counts them. The
    /// shared memory of a launch of the others follows the one with the most windows, as in a batch without those queries: if
    /// the spectra over the edge to one more block per SM hold less than half of the peptides, their jobs come next and are
    /// counted by themselves. @p windows(job): those of its query, at most @p max_windows
    template <typename Job, typename Windows>
    static Launches splitJobs(std::vector<Job>& jobs, const Windows& windows, uint32_t max_windows, size_t window_limit, const long (&most_windows)[5])
    {
      Launches l;
      l.max_windows = max_windows;
      // the jobs from first on with more windows than edge, to the front of them
      const auto front = [&](size_t first, long edge)
      {
        const auto begin = jobs.begin() + first;
        return size_t(std::stable_partition(begin, jobs.end(), [&](const Job& job) { return windows(job) > edge; }) - begin);
      };
      if (l.max_windows > window_limit)
      {
        l.num_dense = front(0, long(window_limit));
        l.max_windows = 0;
        for (size_t i = l.num_dense; i < jobs.size(); ++i) l.max_windows = std::max<uint32_t>(l.max_windows, windows(jobs[i]));
      }
      const int blocks = residentBlocks(most_windows, l.max_windows); // per SM, in one launch
      const long edge = blocks < 4 ? most_windows[blocks + 1] : -1;
      if (edge < 0) return l;
      size_t large = 0, all = 0;
      for (size_t i = l.num_dense; i < jobs.size(); ++i)
      {
        const Job& job = jobs[i];
        all += job.count;
        if (windows(job) > edge) large += job.count;
        else l.small_windows = std::max<uint32_t>(l.small_windows, windows(job));
      }
      if (large == 0) l.max_windows = l.small_windows; // (the queries with more have index jobs only)
      if (large == 0 || 2 * large >= all) return l;
      l.num_large = front(l.num_dense, edge);
      return l;
    }

    /// The counting kernel by the modifications: SLOTS finds the slots of every peptide, DECODED_ONLY has them decoded, DECODED finds those of some
    enum class ModPath { SLOTS, DECODED, DECODED_ONLY };
    /// The mixed kernel runs the slot path as well as the branch to it: with most peptides on the slot path the slot kernel is as fast
    static ModPath modPath(size_t undecoded, size_t num_peptides)
    {
      return undecoded == 0 ? ModPath::DECODED_ONLY : undecoded <= num_peptides / 2 ? ModPath::DECODED : ModPath::SLOTS;
    }

    /// Whether @p free bytes hold, beside the @p taken ones of the build and @p keep_free, the @p records bytes of all peptides and more than
    /// @p fragments entries: the build then puts the records straight to their place
    static bool recordsInPlace(size_t free, size_t taken, size_t records, size_t keep_free, size_t fragments)
    {
      return free > taken + records + keep_free && fragments < (free - taken - records - keep_free) / sizeof(uint32_t);
    }
    /// Whether @p free bytes hold the @p entries of a chunk, and after them the @p projected bytes of the rest, beside @p keep_free (else the
    /// build is given up)
    static bool chunkFits(size_t free, size_t entries, size_t keep_free, double projected)
    {
      const size_t bytes = entries * sizeof(uint32_t);
      return free >= bytes + keep_free && projected <= double(free) - double(bytes) - double(keep_free);
    }
  };

  /// The plan of the Metal backend
  struct MetalPlan
  {
    static constexpr uint32_t TILE_BITS = 13;       ///< FragmentCounter: peptides per tile: 2^13 16-bit counters = 16 KB of threadgroup memory (max 32 KB)
    static constexpr uint32_t SLICE_BITS = 13;      ///< peptides per slice of the fragment index
    static constexpr uint32_t CHUNK_SLICES = 2048;  ///< the CPU counts so many slices, then projects the entries
    static constexpr uint32_t BUILD_SLICES = 512;   ///< the GPU builds so many per command buffer (both passes)
    static constexpr uint32_t LANES = 2;
    static constexpr size_t PEPTIDE_RESERVE = MEMORY_RESERVE;

    /// What the fragment index may take: the @p free working set of the GPU, and at most the @p physical memory the process does
    /// not hold yet (@p footprint), less a 16th of it for the host's data and the files in flight after the build
    static size_t indexMemory(size_t free, uint64_t physical, uint64_t footprint)
    {
      const uint64_t held = footprint + physical / 16;
      return std::min<size_t>(free, physical > held ? size_t(physical - held) : 0);
    }

    /// Whether the GPU builds the index of @p peptides peptides (GPU_BUILD_MAX_BYTES), else the CPU
    static bool gpuBuilds(size_t peptides) { return peptides * GPU_BUILD_PEPTIDE_BYTES <= GPU_BUILD_MAX_BYTES; }

    /// Who builds the index of @p peptides peptides if @p asked to: NONE where @p free bytes do not hold its @p starts (of bins and
    /// groups) beside @p keep_free
    static IndexRequest::Build builder(IndexRequest::Build asked, size_t peptides, size_t starts, size_t keep_free, size_t free)
    {
      if (asked == IndexRequest::NONE || starts + keep_free > free) return IndexRequest::NONE;
      return asked == IndexRequest::DEVICE && gpuBuilds(peptides) ? IndexRequest::DEVICE : IndexRequest::HOST;
    }
    /// Whether @p free bytes hold the @p projected ones of all entries, beside 4 bytes for each of the @p peptides (their decoded
    /// modifications, during the build by the CPU) and @p keep_free
    static bool entriesFit(size_t free, double projected, size_t peptides, size_t keep_free)
    {
      return projected + double(keep_free) + double(peptides * sizeof(uint32_t)) <= double(free);
    }
  };

  // What the back ends rely on, checked in every build
  static_assert(MAX_WINDOW_BINS < GROUP - 1, "the bin of an entry within its group tells whether it lies in a window");
  static_assert(CudaPlan::PEPTIDE_JOB == 1u << CudaPlan::SLICE_BITS && GROUP == 2 * CudaPlan::WARP);
  static_assert(MetalPlan::LANES >= 1 && MetalPlan::LANES <= PeptideCounter::MAX_LANES, "a lane has two slots of those the caller keeps");
}
