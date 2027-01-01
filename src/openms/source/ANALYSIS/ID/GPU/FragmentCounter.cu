// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause

#include "DeviceClaim.h"
#include "DeviceLayouts.h"
#include "DevicePlan.h"
#include "FragmentCounter.h"
#include "FragmentCounterCommon.h"

#include <cudaTypedefs.h> // PFN_cu... (with their versions: CUDA 13 has no others)
#include <cuda_runtime.h>
#include <cub/block/block_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <thrust/iterator/transform_iterator.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef __linux__
#include <cerrno>
#include <cstddef>
#include <dlfcn.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#endif

namespace OpenMS::Internal::GPU
{
  namespace
  {
    using Plan = CudaPlan;
    constexpr uint32_t TILE_BITS = Plan::TILE_BITS;
    constexpr uint32_t TILE = 1u << TILE_BITS;
    constexpr uint32_t COUNTER_BYTES = Plan::COUNTER_BYTES;
    constexpr uint32_t BLOCK = Plan::BLOCK;
    constexpr uint32_t CELLS = TILE / BLOCK;       // counters per thread in the sweep
    constexpr uint32_t WARP = Plan::WARP;

    void check(cudaError_t error, const char* what)
    {
      if (error == cudaSuccess) return;
      cudaGetLastError(); // (a failed batch is tried again: a later check of this thread must not report this error)
      throw std::runtime_error(std::string("CUDA: ") + what + ": " + cudaGetErrorString(error));
    }

    struct OutOfMemory : std::runtime_error { using std::runtime_error::runtime_error; };

    /// By device: set when completion cannot be confirmed. It gets no more work, and its allocations stay until process exit.
    std::atomic<bool> stuck_devices[64];
    std::atomic<bool>& stuck(int device) { return stuck_devices[device % 64]; }
    int currentDevice()
    {
      int device = 0;
      check(cudaGetDevice(&device), "current device");
      return device;
    }
    std::atomic<double> time_limit{TIMEOUT_S}; ///< (another one only in a test)
    std::atomic<int> pinned_fault{0};          ///< (test) n > 0: the n-th pinned block from now on is not to be had

    /// A place in a stream that the host waits for with a time limit, which cudaStreamSynchronize() and the like do not
    /// have. The driver calls signal() there: the host sleeps until then, as with cudaEventBlockingSync.
    class Mark
    {
      struct State
      {
        std::mutex mutex;
        std::condition_variable changed;
        bool reached = false;
      };
      using Shared = std::shared_ptr<State>;
      cudaStream_t stream_;
      Shared state_ = std::make_shared<State>(); ///< (shared with the driver, which may call later than anybody waits)

      static void CUDART_CB signal(void* data)
      {
        const std::unique_ptr<Shared> state(static_cast<Shared*>(data));
        {
          const std::lock_guard<std::mutex> lock((*state)->mutex);
          (*state)->reached = true;
        }
        (*state)->changed.notify_all();
      }

    public:
      /// Behind all that @p stream has been given
      Mark(cudaStream_t stream, const char* what) : stream_(stream)
      {
        auto state = std::make_unique<Shared>(state_);
        check(cudaLaunchHostFunc(stream, &signal, state.get()), what);
        state.release(); // (signal() frees it)
      }

      /// Throws if the work before it failed or did not end in time (it is bounded and takes well under a second, so the
      /// GPU hangs or belongs to somebody else then)
      void wait(const char* what) const
      {
        auto& stalled = stuck(currentDevice());
        double waited = 0.0; // between two looks at most 1 s counts: the clock goes on while the process is stopped
        auto last = std::chrono::steady_clock::now();
        for (bool reached = false;;)
        {
          // (an error: the driver does not call signal() then. On Windows this also hands the work to the device.)
          const cudaError_t state = cudaStreamQuery(stream_);
          if (state != cudaErrorNotReady) check(state, what);
          if (reached || state == cudaSuccess) return;
          if (stalled || waited > time_limit)
          {
            stalled = true;
            throw std::runtime_error(std::string("CUDA: ") + what + ": the GPU did not finish in time and is not used again");
          }
          {
            std::unique_lock<std::mutex> lock(state_->mutex); // (not held in a call of the driver, which may hold a lock of its own in signal())
            reached = state_->changed.wait_for(lock, std::chrono::milliseconds(100), [this]() { return state_->reached; });
          }
          const auto now = std::chrono::steady_clock::now();
          waited += std::min(1.0, std::chrono::duration<double>(now - last).count());
          last = now;
        }
      }
    };

    /// cudaStreamSynchronize() with a time limit
    void waitFor(cudaStream_t stream, const char* what)
    {
      const cudaError_t state = cudaStreamQuery(stream);
      if (state == cudaErrorNotReady) Mark(stream, what).wait(what);
      else check(state, what);
    }

    /// Keep a device and its allocations out of use unless all submitted work is confirmed complete.
    template <typename Wait>
    bool confirmCudaIdle(int device, Wait wait) noexcept
    {
      if (stuck(device)) return false;
      try
      {
        check(cudaSetDevice(device), "device selection for drain");
        wait();
      }
      catch (...)
      {
        // Even a host allocation failure in waitFor() can precede completion. This also prevents context reset.
        stuck(device) = true;
        cudaGetLastError();
        return false;
      }
      cudaGetLastError();
      return true;
    }

    /// A device (or pinned host) array that only grows
    template <typename T, bool HOST = false>
    struct Buffer
    {
      T* data = nullptr;
      size_t capacity = 0;

      int owner = 0; // A failed device lookup during unwinding must not authorize a free.

      Buffer() = default;
      Buffer(const Buffer&) = delete;
      Buffer& operator=(const Buffer&) = delete;
      ~Buffer() { release(); }

      void release()
      {
        if (data != nullptr && !stuck(owner)) { HOST ? cudaFreeHost(data) : cudaFree(data); }
        data = nullptr;
        capacity = 0;
      }

      /// Allocates before it frees: if the device has not the memory, the buffer keeps its own (for a later, smaller batch)
      T* need(size_t n)
      {
        if (n <= capacity) return data;
        const int device = currentDevice();
        if (stuck(device)) throw std::runtime_error("CUDA: the GPU did not finish earlier work");
        const auto allocate = [](void*& p, size_t size) { return HOST ? cudaMallocHost(&p, size * sizeof(T)) : cudaMalloc(&p, size * sizeof(T)); };
        size_t size = capacity > 0 ? n + n / 4 : n; // (a quarter more once it grows: fewer allocations)
        void* p = nullptr;
        cudaError_t error = HOST && pinned_fault > 0 && --pinned_fault == 0 ? cudaErrorMemoryAllocation : allocate(p, size);
        if (error != cudaSuccess && size > n)
        {
          cudaGetLastError();
          error = allocate(p, size = n);
        }
        if (!HOST && error == cudaErrorMemoryAllocation)
        {
          cudaGetLastError();
          throw OutOfMemory("CUDA: memory allocation: out of memory");
        }
        check(error, "memory allocation");
        release();
        owner = device;
        data = static_cast<T*>(p);
        capacity = size;
        return data;
      }
    };

    struct Visit
    {
      uint32_t bucket;
      float lo;
      float hi;
    };

    struct Job
    {
      uint32_t query;
      uint32_t tile;
    };

    struct Index
    {
      const Fragment* fragments;
      const float* bucket_min_mz;
      const uint16_t* tile_start; // [bucket * (num_tiles + 1) + tile]: first fragment of the tile in the bucket
      size_t num_fragments;
      uint32_t num_buckets;
      uint32_t bucket_size;
      uint32_t num_tiles;
    };

    /// One thread per (bucket, tile boundary)
    __global__ void tileStartKernel(Index index, uint16_t* tile_start)
    {
      const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      const size_t row = index.num_tiles + 1;
      if (i >= size_t(index.num_buckets) * row) return; // [B001]
      const size_t bucket = i / row;
      const uint64_t peptide = uint64_t(i % row) << TILE_BITS;
      const Fragment* begin = index.fragments + bucket * index.bucket_size;
      uint32_t lo = 0;
      uint32_t hi = uint32_t(min(size_t(index.bucket_size), index.num_fragments - bucket * index.bucket_size)); // [B002]
      while (lo < hi)
      {
        const uint32_t mid = (lo + hi) / 2;
        if (begin[mid].peptide < peptide) lo = mid + 1; else hi = mid; // [B003]
      }
      tile_start[i] = uint16_t(lo); // [B004]
    }

    /// The buckets [begin, end) a window reaches, as FragmentIndex::queryPeaks()
    __device__ void bucketRange(const Index& index, const MzWindow& w, uint32_t& begin, uint32_t& end)
    {
      uint32_t lo = 0, hi = index.num_buckets; // lower_bound(w.lo)
      while (lo < hi)
      {
        const uint32_t mid = (lo + hi) / 2;
        if (index.bucket_min_mz[mid] < w.lo) lo = mid + 1; else hi = mid; // [B007]
      }
      begin = lo != 0 ? lo - 1 : 0; // [B008]
      hi = index.num_buckets;                  // upper_bound(w.hi)
      while (lo < hi)
      {
        const uint32_t mid = (lo + hi) / 2;
        if (!(w.hi < index.bucket_min_mz[mid])) lo = mid + 1; else hi = mid; // [B009]
      }
      end = max(lo, begin); // [B010]
    }

    __global__ void countVisitsKernel(Index index, const MzWindow* windows, uint32_t num_windows, uint32_t* visit_start)
    {
      const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
      if (i > num_windows) return; // [B005]
      uint32_t begin = 0, end = 0;
      if (i < num_windows) bucketRange(index, windows[i], begin, end); // [B006]
      visit_start[i] = end - begin;            // one element more than windows: the total after the scan
    }

    __global__ void fillVisitsKernel(Index index, const MzWindow* windows, uint32_t num_windows, const uint32_t* visit_start, Visit* visits)
    {
      const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
      if (i >= num_windows) return;
      uint32_t begin, end;
      bucketRange(index, windows[i], begin, end);
      Visit* out = visits + visit_start[i];
      for (uint32_t b = begin; b < end; ++b) *out++ = Visit{b, windows[i].lo, windows[i].hi}; // [B011]
    }

    /// The end of a counting kernel: appends the candidates of a block that can be in the top_n of their query. Every thread
    /// holds CELLS of the 16-bit @p counts; histogram [BINS], ties [threads of the block] and cut are shared memory.
    __device__ void selectCandidates(const uint16_t* counts, uint32_t* histogram, uint32_t* ties, uint32_t& cut, uint32_t query,
                                     uint32_t first_peptide, uint32_t top_n, uint32_t min_count, uint32_t* query_histograms,
                                     uint64_t* keys, unsigned long long* num_keys, uint32_t capacity)
    {
      const uint32_t thread = threadIdx.x;
      const uint32_t lane = thread % WARP;
      if (thread < BINS) histogram[thread] = 0;
      __syncthreads();
      const uint32_t cells = thread * CELLS;
      for (uint32_t c = cells; c < cells + CELLS; ++c)
      {
        const uint32_t n = counts[c];
        if (n >= min_count) atomicAdd(&histogram[min(n, BINS - 1)], 1u); // [B019] [B020]
      }
      __syncthreads();

      // The count of the top_n-th best candidate of the query among the blocks counted so far: no candidate below it can be
      // in the final top n. Other blocks may add to the histogram meanwhile, which can only raise it.
      uint32_t* query_histogram = query_histograms + size_t(query) * BINS;
      if (thread < BINS)
      {
        // every bin is read by its own thread: one after the other, the 255 reads took longer than the counting
        const uint32_t own = histogram[thread];
        histogram[thread] = own + atomicAdd(&query_histogram[thread], own); // (an atomic read where own is 0) [B021]
      }
      __syncthreads();
      if (thread == 0)
      {
        uint32_t sum = 0;
        uint32_t bin = BINS - 1;
        for (; bin > min_count; --bin)
        {
          sum += histogram[bin];
          if (sum >= top_n) break; // [B022]
        }
        cut = max(bin, min_count); // [B023]
      }
      __syncthreads();

      // Candidates at the cut: only the first top_n of the block (ties go to the smaller peptide index). In the last bin,
      // which holds different counts, all.
      const bool limit_ties = cut < BINS - 1; // [B024]
      uint32_t above = 0, at = 0;
      for (uint32_t c = cells; c < cells + CELLS; ++c)
      {
        above += counts[c] > cut || (!limit_ties && counts[c] == cut);
        at += limit_ties && counts[c] == cut;
      }
      ties[thread] = at;
      __syncthreads();
      // exclusive prefix sum: within the warps, then over the warps
      uint32_t before = 0;
      for (uint32_t t = thread - lane; t < thread; ++t) before += ties[t];
      __syncthreads();
      if (lane == WARP - 1) histogram[thread / WARP] = before + at;
      __syncthreads();
      for (uint32_t w = 0; w < thread / WARP; ++w) before += histogram[w];

      const uint32_t take = before >= top_n ? 0 : min(at, top_n - before); // [B025]
      const uint32_t n = above + take;
      if (n == 0) return; // [B026]
      // 64 bits: the reservations of a batch can pass 2^32 (all candidates in the last bin); finish() reports the overflow
      const unsigned long long reserved = atomicAdd(num_keys, (unsigned long long)n);
      if (reserved + n > capacity) return; // [B027]
      uint32_t out = uint32_t(reserved);
      uint32_t taken = 0;
      for (uint32_t c = cells; c < cells + CELLS; ++c)
      {
        const uint32_t count = counts[c];
        const bool tie = limit_ties && count == cut;
        if (count < cut || (tie && taken == take)) continue; // [B028]
        taken += tie;
        keys[out++] = makeKey(query, count, first_peptide + c);
      }
    }

    /// One block per job: counts the matches of a query in one tile and appends the candidates that can be in its top n
    __global__ void countKernel(Index index, const Job* jobs, const Query* queries, const uint32_t* visit_start, const Visit* visits,
                                uint32_t top_n, uint32_t min_count, uint32_t* query_histograms, uint64_t* keys, unsigned long long* num_keys, uint32_t capacity)
    {
      extern __shared__ uint32_t counters[];       // [TILE / 2]: two 16-bit counters per word
      __shared__ uint32_t histogram[BINS];
      __shared__ uint32_t ties[BLOCK];
      __shared__ uint32_t cut;

      const uint32_t thread = threadIdx.x;
      const Job job = jobs[blockIdx.x];
      const Query query = queries[job.query];

      for (uint32_t i = thread; i < TILE / 2; i += BLOCK) counters[i] = 0; // [B012]
      __syncthreads();

      // a warp per visit; its lanes read the fragments of the tile side by side
      const uint32_t lane = thread % WARP;
      const uint32_t visit_end = visit_start[query.window_end];
      for (uint32_t v = visit_start[query.window_begin] + thread / WARP; v < visit_end; v += BLOCK / WARP) // [B013]
      {
        const Visit visit = visits[v];
        const uint16_t* start = index.tile_start + size_t(visit.bucket) * (index.num_tiles + 1) + job.tile; // [B014]
        const uint32_t end = start[1];
        const Fragment* bucket = index.fragments + size_t(visit.bucket) * index.bucket_size;
        for (uint32_t i = start[0] + lane; i < end; i += WARP) // [B015]
        {
          const Fragment f = bucket[i];
          if (f.mz >= visit.lo && f.mz <= visit.hi && f.peptide >= query.first && f.peptide < query.last) // [B016] [B017]
          {
            const uint32_t cell = f.peptide & (TILE - 1);
            atomicAdd(&counters[cell / 2], 1u << (16 * (cell & 1))); // [B018]
          }
        }
      }
      __syncthreads();

      selectCandidates(reinterpret_cast<const uint16_t*>(counters), histogram, ties, cut, job.query, job.tile << TILE_BITS, top_n, min_count,
                       query_histograms, keys, num_keys, capacity);
    }

    // ---- PeptideCounter: no fragment index ----

    constexpr uint32_t PEPTIDE_BLOCK = Plan::PEPTIDE_BLOCK;
    constexpr uint32_t PEPTIDE_JOB = Plan::PEPTIDE_JOB;
    constexpr uint32_t PEPTIDE_CELLS = PEPTIDE_JOB / PEPTIDE_BLOCK; // peptides per thread

    struct PeptideJob
    {
      uint32_t query;
      uint32_t first;
      uint32_t count;
      uint32_t place; ///< of its keys (KeyPlaces)
    };

    /// Where the jobs of the counting kernels write their keys: job j to [start[place], start[place + 1]) of keys, their number to
    /// count[place] (0 before). The places of a query follow each other, with ascending peptides.
    struct KeyPlaces
    {
      const uint32_t* start;
      uint32_t* count;
      uint64_t* keys;
      uint32_t* error; ///< KEY_OVERFLOW: a job has more keys than room (none are written)
    };

    struct PeptideData
    {
      const Peptide* peptides;
      const char* residues;           // 8-byte aligned, with 8 bytes before and after the first and the last residue
      const uint32_t* protein_start;
      const PeptideModel* model;
      uint32_t first_bin;
      uint32_t last_bin;              // counted from first_bin
      uint32_t words;                 // of 64 bins
      /// Copies of the model's scalars that decodedFragments() reads, in the kernel parameters (the constant bank: operands
      /// without a register or a load); the same values, so the same sums
      struct Hot
      {
        double fixed_nterm, fixed_cterm, proton;
        double prefix_offsets[3], suffix_offsets[4];
        uint32_t num_prefix, num_prefix_electron, num_suffix, num_suffix_electron, min_ion_index;
        float min_mz, max_mz;
      } hot;
    };

    /// The bin of an m/z, ascending with it (the bits of positive floats ascend with their values)
    __device__ uint32_t mzBin(const PeptideData& data, float mz)
    {
      if (!(mz >= 1.0f)) return 0; // [B044]
      const uint32_t bin = __float_as_uint(mz) >> MZ_SHIFT;
      return bin <= data.first_bin ? 0 : min(bin - data.first_bin, data.last_bin); // [B045] [B046]
    }

    /// The peaks of a query in shared memory
    struct Peaks
    {
      const uint32_t* bins;           // a bit per m/z bin: a window overlaps it
      const uint16_t* lo_rank;        // per word of 64 bins (and one more): the number of lower bounds in the words before
      const uint16_t* hi_rank;        // likewise of the upper bounds
      const float* lo;
      const float* hi;

      /// The number of windows that contain mz
      __device__ uint32_t count(const PeptideData& data, float mz) const
      {
        const uint32_t bin = mzBin(data, mz);
        if (!((bins[bin / 32] >> (bin % 32)) & 1)) return 0; // [B049]
        const uint32_t word = bin / 64;
        uint32_t below = lo_rank[word]; // lower bounds <= mz
        for (const uint32_t end = lo_rank[word + 1]; below < end && lo[below] <= mz; ++below) {} // [B050]
        uint32_t ended = hi_rank[word]; // upper bounds < mz
        for (const uint32_t end = hi_rank[word + 1]; ended < end && hi[ended] < mz; ++ended) {} // [B051]
        return below - ended; // [B052]
      }
    };

    /// Reads residues one after the other with a load per 8 of them
    struct ResidueReader
    {
      const uint64_t* words;
      size_t word = SIZE_MAX;
      uint64_t value = 0;

      __device__ explicit ResidueReader(const char* residues) : words(reinterpret_cast<const uint64_t*>(residues)) {}
      __device__ uint32_t operator()(size_t i)
      {
        if (i / 8 != word)
        {
          word = i / 8;
          value = words[word];
        }
        return uint32_t(value >> (8 * (i % 8))) & 0x7F; // [B060]
      }
    };

    /// FragmentIndex::buildModSlots_() for the slots of one residue, which start at @p slot: adds the active ones to the
    /// masses and returns the number of slots
    struct PeptideEnds { bool first, last, protein_first, protein_last; };
    __device__ bool applies(uint32_t site, const PeptideEnds& ends)
    {
      switch (site)
      {
        case PeptideModel::ANYWHERE: return true; // [B064]
        case PeptideModel::N_TERM: return ends.first; // [B065]
        case PeptideModel::PROTEIN_N_TERM: return ends.first && ends.protein_first; // [B066]
        case PeptideModel::C_TERM: return ends.last; // [B067]
        default: return ends.last && ends.protein_last; // [B068]
      }
    }
    __device__ bool active(uint32_t bits, uint32_t slot) { return slot < 32 && ((bits >> slot) & 1); } // [B074]

    __device__ uint32_t residueSlots(const PeptideModel& model, uint32_t aa, const PeptideEnds& ends)
    {
      uint32_t n = 0;
      for (uint32_t m = model.residue_mods[aa]; m < model.residue_mods[aa + 1]; ++m) n += applies(model.modifications[m].site, ends);
      return n;
    }
    __device__ void applySlots(const PeptideModel& model, uint32_t aa, const PeptideEnds& ends, uint32_t bits, uint32_t slot,
                               double& residue, double& nterm, double& cterm)
    {
      for (uint32_t m = model.residue_mods[aa]; m < model.residue_mods[aa + 1]; ++m)
      {
        const PeptideModel::Modification& mod = model.modifications[m];
        if (!applies(mod.site, ends)) continue;
        if (active(bits, slot))
        {
          if (mod.site == PeptideModel::ANYWHERE) residue += mod.delta;
          else if (mod.site == PeptideModel::N_TERM || mod.site == PeptideModel::PROTEIN_N_TERM) nterm += mod.delta;
          else cterm += mod.delta;
        }
        ++slot;
      }
    }

    /// The fragments of a peptide: FragmentIndex::generatePeptidoformFragments_() with the sums in its order. @p sink(mz)
    /// receives every m/z in [min_mz, max_mz].
    template <typename Sink>
    __device__ __forceinline__ void slotFragments(const PeptideData& data, const double* total_mass, const Peptide& p, bool electron, Sink& sink)
    {
      const PeptideModel& model = *data.model;
      const uint32_t num_prefix = electron ? model.num_prefix_electron : model.num_prefix; // [B072]
      const uint32_t num_suffix = electron ? model.num_suffix_electron : model.num_suffix;
      const uint32_t protein = data.protein_start[p.protein];
      const size_t begin = size_t(protein) + p.start;
      const uint32_t length = p.length;
      const uint32_t bits = p.mod_bits;
      ResidueReader residue_at(data.residues);

      const auto look_up = [&](double mass)
      {
        const float mz = float(mass); // [B075]
        if (mz >= model.min_mz && mz <= model.max_mz) sink(mz); // [B071]
      };

      PeptideEnds ends{false, false, false, false};
      double nterm = model.fixed_nterm;
      double cterm = model.fixed_cterm;
      uint32_t slot = 0;
      if (bits != 0)
      {
        ends.protein_first = p.start == 0 || (model.clip_nterm_methionine && p.start == 1 && residue_at(protein) == 'M'); // [B069]
        ends.protein_last = begin + length == data.protein_start[p.protein + 1];
        for (uint32_t m = model.nterm_mods; m < model.cterm_mods; ++m)
        {
          if (model.modifications[m].site == PeptideModel::PROTEIN_N_TERM && !ends.protein_first) continue;
          if (active(bits, slot)) nterm += model.modifications[m].delta;
          ++slot;
        }
      }

      double prefix = 0.0;
      for (uint32_t i = 0; i < length; ++i)
      {
        if (bits == 0 && i + 1 == length) break; // [B061]
        const uint32_t aa = residue_at(begin + i);
        double mass = total_mass[aa];
        if (bits != 0 && model.residue_mods[aa] != model.residue_mods[aa + 1]) // [B062]
        {
          ends.first = i == 0;
          ends.last = i + 1 == length;
          double delta = model.fixed_delta[aa];
          applySlots(model, aa, ends, bits, slot, delta, nterm, cterm);
          slot += residueSlots(model, aa, ends);
          mass = model.residue_mass[aa] + delta;
        }
        if (i == 0) prefix = model.proton + nterm; // [B063]
        if (i + 1 == length) break;
        prefix += mass;
        if (i + 1 <= model.min_ion_index) continue; // [B070]
        for (uint32_t k = 0; k < num_prefix; ++k) look_up(prefix + model.prefix_offsets[k]);
      }
      if (bits != 0)
      {
        uint32_t end_slot = slot;
        for (uint32_t m = model.cterm_mods; m < model.end_mods; ++m)
        {
          if (model.modifications[m].site == PeptideModel::PROTEIN_C_TERM && !ends.protein_last) continue;
          if (active(bits, end_slot)) cterm += model.modifications[m].delta;
          ++end_slot;
        }
      }

      double suffix = model.proton + cterm;
      double ignored = 0.0;
      for (uint32_t i = 0; i + 1 < length; ++i)
      {
        const uint32_t j = length - 1 - i;
        const uint32_t aa = residue_at(begin + j);
        double mass = total_mass[aa];
        if (bits != 0 && model.residue_mods[aa] != model.residue_mods[aa + 1])
        {
          ends.first = false;
          ends.last = i == 0;
          slot -= residueSlots(model, aa, ends); // [B073]
          double delta = model.fixed_delta[aa];
          applySlots(model, aa, ends, bits, slot, delta, ignored, ignored);
          mass = model.residue_mass[aa] + delta;
        }
        suffix += mass;
        if (i + 1 <= model.min_ion_index) continue;
        for (uint32_t k = 0; k < num_suffix; ++k) look_up(suffix + model.suffix_offsets[k]);
      }
    }

    /// The matches of all fragments of a peptide
    __device__ uint32_t countPeptide(const PeptideData& data, const Peaks& peaks, const double* total_mass, const Peptide& p, bool electron)
    {
      uint32_t matches = 0;
      const auto count = [&](float mz) { matches += peaks.count(data, mz); };
      slotFragments(data, total_mass, p, electron, count);
      return matches; // [B090]
    }

    /*
      The active slots of a peptide, decoded once (decodeKernel) into Peptide::mods, so that countPeptide() need not walk
      the slots of every residue in every query. FragmentIndex::build() activates at most one slot per position and per
      terminus. Bits 0-2: the N-terminal modification, 0 for none, 1-3 for modifications[nterm_mods + 0..2], 4-7 for
      modifications[residue_mods[first residue] + 0..3]; bits 3-5 likewise the C-terminal one (cterm_mods, last residue);
      bits 6-7: the number of modified residues, whose bytes follow by ascending position:
      position << 2 | m - residue_mods[residue]. Peptides that do not fit get SLOT_PATH and are counted from their slots.
    */
    constexpr uint32_t SLOT_PATH = 0xFFFFFFFF; // (three modified residues at position 63: not a valid value)
    constexpr uint32_t MAX_DECODED_LENGTH = 63;

    __device__ uint32_t decodeModifications(const PeptideData& data, const Peptide& p)
    {
      const uint32_t bits = p.mod_bits;
      if (bits == 0) return 0; // [B076]
      if (p.length > MAX_DECODED_LENGTH) return SLOT_PATH; // [B077]
      const PeptideModel& model = *data.model;
      const uint32_t protein = data.protein_start[p.protein];
      const size_t begin = size_t(protein) + p.start;
      const uint32_t length = p.length;
      ResidueReader residue_at(data.residues);

      // the slots in the order of countPeptide()
      PeptideEnds ends{false, false, false, false};
      ends.protein_first = p.start == 0 || (model.clip_nterm_methionine && p.start == 1 && residue_at(protein) == 'M');
      ends.protein_last = begin + length == data.protein_start[p.protein + 1];
      uint32_t nterm = 0, cterm = 0, num = 0, residues = 0, slot = 0;
      bool fits = true;
      for (uint32_t m = model.nterm_mods; m < model.cterm_mods; ++m)
      {
        if (model.modifications[m].site == PeptideModel::PROTEIN_N_TERM && !ends.protein_first) continue; // [B078]
        if (active(bits, slot))
        {
          fits &= nterm == 0 && m - model.nterm_mods < 3; // [B079]
          nterm = 1 + m - model.nterm_mods;
        }
        ++slot;
      }
      for (uint32_t i = 0; i < length; ++i)
      {
        const uint32_t aa = residue_at(begin + i);
        ends.first = i == 0;
        ends.last = i + 1 == length;
        for (uint32_t m = model.residue_mods[aa]; m < model.residue_mods[aa + 1]; ++m)
        {
          const uint32_t site = model.modifications[m].site;
          if (!applies(site, ends)) continue;
          if (active(bits, slot))
          {
            const uint32_t index = m - model.residue_mods[aa];
            fits &= index < 4; // [B080]
            if (site == PeptideModel::ANYWHERE)
            {
              fits &= num < 3 && (num == 0 || (residues >> (8 * (num - 1)) & 0xFF) >> 2 != i); // [B081]
              if (num < 3) residues |= (i << 2 | (index & 3)) << (8 * num);
              ++num;
            }
            else if (site == PeptideModel::N_TERM || site == PeptideModel::PROTEIN_N_TERM)
            {
              fits &= nterm == 0;
              nterm = 4 + (index & 3); // [B082]
            }
            else
            {
              fits &= cterm == 0;
              cterm = 4 + (index & 3);
            }
          }
          ++slot;
        }
      }
      for (uint32_t m = model.cterm_mods; m < model.end_mods; ++m)
      {
        if (model.modifications[m].site == PeptideModel::PROTEIN_C_TERM && !ends.protein_last) continue;
        if (active(bits, slot))
        {
          fits &= cterm == 0 && m - model.cterm_mods < 3; // [B083]
          cterm = 1 + m - model.cterm_mods;
        }
        ++slot;
      }
      return fits ? nterm | cterm << 3 | num << 6 | residues << 8 : SLOT_PATH; // [B084]
    }

    __global__ void decodeKernel(PeptideData data, Peptide* peptides, size_t num_peptides, unsigned long long* slot_path)
    {
      const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (i >= num_peptides) return;
      const uint32_t mods = decodeModifications(data, peptides[i]);
      peptides[i].mods = mods;
      if (mods == SLOT_PATH) atomicAdd(slot_path, 1ull); // [B085]
    }

    /// slotFragments() for decoded modifications (mods != SLOT_PATH): the same sums in the same order. A residue mass with
    /// a modification is residue_mass + (fixed_delta + delta), which total_mass holds without one.
    template <typename Sink>
    __device__ __forceinline__ void decodedFragments(const PeptideData& data, const double* total_mass, const uint4 record, bool electron, Sink& sink)
    {
      const PeptideModel& model = *data.model;
      const PeptideData::Hot& h = data.hot;
      const uint32_t num_prefix = electron ? h.num_prefix_electron : h.num_prefix;
      const uint32_t num_suffix = electron ? h.num_suffix_electron : h.num_suffix;
      const size_t begin = size_t(data.protein_start[record.x]) + (record.z & 0xFFFF);
      const uint32_t length = record.z >> 16;
      const uint32_t mods = record.w;
      ResidueReader residue_at(data.residues);

      const auto look_up = [&](double mass)
      {
        const float mz = float(mass);
        if (mz >= h.min_mz && mz <= h.max_mz) sink(mz);
      };
      const auto modified = [&](uint32_t aa, uint32_t residue)
      {
        return model.residue_mass[aa] + (model.fixed_delta[aa] + model.modifications[model.residue_mods[aa] + (residue & 3)].delta);
      };
      const auto terminal = [&](uint32_t code, uint32_t first, uint32_t aa)
      {
        return model.modifications[code < 4 ? first + code - 1 : model.residue_mods[aa] + code - 4].delta; // [B088]
      };

      uint32_t ahead = mods >> 6 & 3, next = mods >> 8; // the modified residues ahead, the next one in the low byte
      double prefix = 0.0;
      for (uint32_t i = 0; i + 1 < length; ++i)
      {
        const uint32_t aa = residue_at(begin + i);
        double mass = total_mass[aa];
        if (ahead != 0 && (next & 0xFF) >> 2 == i) // [B087]
        {
          mass = modified(aa, next);
          next >>= 8;
          --ahead;
        }
        if (i == 0)
        {
          double nterm = h.fixed_nterm;
          if ((mods & 7) != 0) nterm += terminal(mods & 7, model.nterm_mods, aa);
          prefix = h.proton + nterm;
        }
        prefix += mass;
        if (i + 1 <= h.min_ion_index) continue; // [B089]
        for (uint32_t k = 0; k < num_prefix; ++k) look_up(prefix + h.prefix_offsets[k]);
      }

      double cterm = h.fixed_cterm;
      if ((mods >> 3 & 7) != 0) cterm += terminal(mods >> 3 & 7, model.cterm_mods, residue_at(begin + length - 1));
      double suffix = h.proton + cterm;
      uint32_t left = mods >> 6 & 3; // the modified residues ahead from the right: the next one is byte left - 1
      for (uint32_t i = 0; i + 1 < length; ++i)
      {
        const uint32_t j = length - 1 - i;
        const uint32_t aa = residue_at(begin + j);
        double mass = total_mass[aa];
        const uint32_t residue = mods >> (8 * left);
        if (left != 0 && (residue & 0xFF) >> 2 == j)
        {
          mass = modified(aa, residue);
          --left;
        }
        suffix += mass;
        if (i + 1 <= h.min_ion_index) continue;
        for (uint32_t k = 0; k < num_suffix; ++k) look_up(suffix + h.suffix_offsets[k]);
      }
    }

    /// countPeptide() for decoded modifications
    __device__ uint32_t countDecoded(const PeptideData& data, const Peaks& peaks, const double* total_mass, const uint4 record, bool electron)
    {
      uint32_t matches = 0;
      const auto count = [&](float mz) { matches += peaks.count(data, mz); };
      decodedFragments(data, total_mass, record, electron, count);
      return matches;
    }

    /// How peptideKernel counts peptides with variable modifications: countPeptide() from the slots, countDecoded() and
    /// countPeptide() for SLOT_PATH, countDecoded() only (no peptide has SLOT_PATH)
    using ModPath = Plan::ModPath;

    __device__ __forceinline__ void selectWarp(const uint32_t* counters, uint32_t first, uint32_t width, uint32_t* histogram, uint32_t* totals,
      uint32_t& cut, uint32_t query, uint32_t first_peptide, uint32_t top_n, uint32_t min_count, const KeyPlaces& places, uint32_t place);

    /// The bounds of the window of middle @p m as the CPU computes them (rounded after every step, no fused operation)
    __device__ __forceinline__ float2 windowBounds(float m, WindowTolerance tolerance)
    {
      const float half = __fadd_rn(__fmul_rn(tolerance.relative, m), tolerance.absolute); // [B036]
      return make_float2(__fsub_rn(m, half), __fadd_rn(m, half));
    }

    /// One block per list: the lower and the upper bounds of its windows, each sorted. Both ascend with the middle, so the
    /// place of a window is its rank in the merge of the series (equal middles: the one of the first series first).
    __global__ void mergeKernel(const WindowList* lists, const float* masses, WindowTolerance tolerance, float* window_lo, float* window_hi)
    {
      const WindowList list = lists[blockIdx.x];
      const float* middle = masses + list.begin;
      const uint32_t* ends = reinterpret_cast<const uint32_t*>(middle) - 1; // (of series s: ends[-s])
      for (uint32_t i = threadIdx.x; i < list.count; i += blockDim.x)
      {
        const float m = middle[i];
        uint32_t rank = 0, begin = 0;
        for (uint32_t s = 0; s < list.series; ++s)
        {
          const uint32_t end = ends[-int(s)];
          uint32_t first = begin, last = end;
          if (i >= begin && i < end) first = last = i; // [B033]
          while (first < last) // [B034]
          {
            const uint32_t mid = (first + last) / 2;
            if (i >= end ? middle[mid] <= m : middle[mid] < m) first = mid + 1; else last = mid; // [B035]
          }
          rank += first - begin;
          begin = end;
        }
        const float2 bounds = windowBounds(m, tolerance);
        window_lo[list.sorted + rank] = bounds.x;
        window_hi[list.sorted + rank] = bounds.y;
      }
    }

    /// One block per job: counts the matches of a query for up to PEPTIDE_JOB peptides (the body of the peptide kernel).
    /// DENSE: the windows of the query do not fit the shared memory and are read from the device memory (max_windows is 0).
    template <ModPath MODS, bool DENSE>
    __device__ __forceinline__ void countJob(const PeptideData& data, const PeptideJob* jobs, const PeptideCounter::ElectronQuery* queries,
                                             const float* window_lo, const float* window_hi, uint32_t max_windows, uint32_t top_n,
                                             uint32_t min_count, const KeyPlaces& places)
    {
      extern __shared__ uint32_t memory[];
      __shared__ double total_mass[128];
      __shared__ uint32_t histogram[BINS];
      __shared__ uint32_t totals[PEPTIDE_BLOCK]; // (selectWarp() uses a word per warp; maxWindows() counts all of them)
      __shared__ uint32_t cut;

      uint32_t* bins = memory;
      float* shared_lo = reinterpret_cast<float*>(bins + 2 * data.words);
      float* shared_hi = shared_lo + max_windows;
      uint16_t* lo_rank = reinterpret_cast<uint16_t*>(shared_hi + max_windows);
      uint16_t* hi_rank = lo_rank + data.words + 1;
      // (16-byte aligned: selectWarp() reads them as uint4)
      uint16_t* counts = reinterpret_cast<uint16_t*>((reinterpret_cast<uintptr_t>(hi_rank + data.words + 1) + 15) & ~uintptr_t(15));

      const uint32_t thread = threadIdx.x;
      const PeptideJob job = jobs[blockIdx.x];
      const PeptideCounter::ElectronQuery query = queries[job.query];
      const uint32_t num_windows = query.window_end - query.window_begin;
      const float *lo = shared_lo, *hi = shared_hi;
      if constexpr (DENSE) // [B042]
      {
        lo = window_lo + query.sorted;
        hi = window_hi + query.sorted;
      }

      if (thread < 128) total_mass[thread] = data.model->residue_mass[thread] + data.model->fixed_delta[thread];
      if (thread < BINS) histogram[thread] = 0; // (selectWarp() takes it zeroed)
      for (uint32_t i = thread; i < 2 * data.words; i += PEPTIDE_BLOCK) bins[i] = 0;
      for (uint32_t i = thread; !DENSE && i < num_windows; i += PEPTIDE_BLOCK) // [B043]
      {
        shared_lo[i] = window_lo[query.sorted + i];
        shared_hi[i] = window_hi[query.sorted + i];
      }
      __syncthreads();
      // the bins of the windows: lo[i] and hi[i], both sorted, cover what the windows cover
      for (uint32_t i = thread; i < num_windows; i += PEPTIDE_BLOCK)
      {
        const uint32_t last = mzBin(data, hi[i]);
        for (uint32_t b = mzBin(data, lo[i]); b <= last; b = (b / 32 + 1) * 32) // [B047]
        {
          const uint32_t upto = min(last, b | 31u) % 32;
          atomicOr(&bins[b / 32], (0xFFFFFFFFu << (b % 32)) & (0xFFFFFFFFu >> (31 - upto)));
        }
      }
      for (uint32_t w = thread; w <= data.words; w += PEPTIDE_BLOCK)
      {
        const auto before = [&](const float* bounds) // [B048]
        {
          uint32_t first = 0, last = num_windows;
          while (first < last)
          {
            const uint32_t mid = (first + last) / 2;
            if (mzBin(data, bounds[mid]) / 64 < w) first = mid + 1; else last = mid;
          }
          return uint16_t(first);
        };
        lo_rank[w] = before(lo);
        hi_rank[w] = before(hi);
      }
      __syncthreads();

      const Peaks peaks{bins, lo_rank, hi_rank, lo, hi};
      for (uint32_t k = 0; k < PEPTIDE_CELLS; ++k)
      {
        // the lanes of a warp take neighbouring peptides, which have about the same length
        const uint32_t i = k * PEPTIDE_BLOCK + thread;
        uint32_t count = 0;
        if (i < job.count) // [B053]
        {
          if constexpr (MODS == ModPath::SLOTS) // [B055]
          {
            count = countPeptide(data, peaks, total_mass, data.peptides[job.first + i], query.electron != 0);
          }
          else
          {
            // all four fields at once (a peptide is 16 bytes, at a multiple of 16)
            const uint4 record = reinterpret_cast<const uint4*>(data.peptides)[job.first + i];
            if (MODS == ModPath::DECODED && record.w == SLOT_PATH) // [B054]
            {
              count = countPeptide(data, peaks, total_mass, data.peptides[job.first + i], query.electron != 0);
            }
            else
            {
              count = countDecoded(data, peaks, total_mass, record, query.electron != 0); // [B056] [B058]
            }
          }
        }
        counts[i] = uint16_t(count); // [B057]
      }
      __syncthreads();
      selectWarp(reinterpret_cast<const uint32_t*>(counts), 0, job.count, histogram, totals, cut, job.query, job.first, top_n, min_count, places, job.place); // [B059]
    }

    template <ModPath MODS, bool DENSE>
    __global__ void peptideKernel(PeptideData data, const PeptideJob* jobs, const PeptideCounter::ElectronQuery* queries,
                                  const float* window_lo, const float* window_hi, uint32_t max_windows, uint32_t top_n,
                                  uint32_t min_count, KeyPlaces places)
    {
      countJob<MODS, DENSE>(data, jobs, queries, window_lo, window_hi, max_windows, top_n, min_count, places);
    }

    using PeptideKernel = decltype(&peptideKernel<ModPath::SLOTS, false>);

    /// peptideKernel for the modifications of @p mods
    template <bool DENSE>
    PeptideKernel peptideKernelFor(ModPath mods)
    {
      switch (mods)
      {
        case ModPath::SLOTS: return &peptideKernel<ModPath::SLOTS, DENSE>;
        case ModPath::DECODED: return &peptideKernel<ModPath::DECODED, DENSE>;
        default: return &peptideKernel<ModPath::DECODED_ONLY, DENSE>;
      }
    }

    /// The final cut of every query: the count of its top_n-th best candidate
    __global__ void finalCutKernel(const uint32_t* query_histograms, uint32_t num_queries, uint32_t top_n, uint32_t min_count, uint32_t* cuts)
    {
      const uint32_t q = blockIdx.x * blockDim.x + threadIdx.x;
      if (q >= num_queries) return;
      uint32_t sum = 0, bin = BINS - 1;
      for (; bin > min_count; --bin)
      {
        sum += query_histograms[size_t(q) * BINS + bin];
        if (sum >= top_n) break; // [B029]
      }
      cuts[q] = max(bin, min_count);
    }

    struct ReachesCut
    {
      const uint32_t* cuts;
      __device__ bool operator()(uint64_t key) const { return keyCount(key) >= cuts[keyQuery(key)]; } // [B030]
    };

    struct Widen
    {
      __host__ __device__ uint64_t operator()(uint32_t x) const { return x; }
    };

    /// No candidate: sorts after every key (a key has a count of at least 1)
    constexpr uint64_t NO_KEY = ~uint64_t(0);

    /// The first top_n of the sorted keys of every query (NO_KEY ones at the end are left out)
    __global__ void gatherKernel(const uint64_t* keys, uint32_t num_keys, uint32_t num_queries, uint32_t top_n, Candidate* out)
    {
      const uint32_t q = blockIdx.x * blockDim.x + threadIdx.x;
      if (q >= num_queries) return;
      uint32_t lo = 0, hi = num_keys;
      const uint64_t key = uint64_t(q) << 48;
      while (lo < hi)
      {
        const uint32_t mid = lo + (hi - lo) / 2;
        if (keys[mid] < key) lo = mid + 1; else hi = mid; // [B031]
      }
      for (uint32_t k = 0; k < top_n; ++k, ++lo)
      {
        const bool valid = lo < num_keys && keyQuery(keys[lo]) == q && keys[lo] != NO_KEY; // [B032]
        out[size_t(q) * top_n + k] = valid ? Candidate{uint32_t(keys[lo]), keyCount(keys[lo])} : Candidate{0, 0};
      }
    }

    /// A warp per query: the top_n smallest of the keys its jobs left (places [query_places[q], query_places[q + 1])), sorted.
    /// Dynamic shared memory: Plan::selectSharedBytes().
    __global__ void selectKernel(const uint32_t* query_places, KeyPlaces places, uint32_t top_n, Candidate* out)
    {
      extern __shared__ uint64_t held[];
      constexpr uint32_t ALL = 0xFFFFFFFFu;
      const uint32_t lane = threadIdx.x, q = blockIdx.x;
      uint64_t* const sorted = held + 2 * top_n + WARP;
      uint32_t n = 0;          // keys held, at most 2 * top_n between two steps
      uint64_t bound = NO_KEY; // the top_n-th best of a part of them: no key from it on is needed
      const auto rank = [&]()  // leaves the top_n best, sorted (the keys differ) [B099]
      {
        for (uint32_t k = lane; k < n; k += WARP)
        {
          uint32_t smaller = 0;
          for (uint32_t j = 0; j < n; ++j) smaller += held[j] < held[k];
          if (smaller < top_n) sorted[smaller] = held[k];
        }
        __syncwarp();
        n = min(n, top_n);
        for (uint32_t k = lane; k < n; k += WARP) held[k] = sorted[k];
        __syncwarp();
        if (n == top_n) bound = held[top_n - 1]; // [B100]
      };
      for (uint32_t p = query_places[q], last = query_places[q + 1]; p < last; ++p) // [B098]
      {
        const uint64_t* const keys = places.keys + places.start[p];
        const uint32_t count = places.count[p];
        for (uint32_t i = lane; i < count + lane; i += WARP)
        {
          const uint64_t key = i < count ? keys[i] : NO_KEY;
          const uint32_t take = __ballot_sync(ALL, key < bound);
          if (key < bound) held[n + __popc(take & ((1u << lane) - 1))] = key;
          __syncwarp();
          n += __popc(take);
          if (n > 2 * top_n) rank();
        }
      }
      rank();
      for (uint32_t k = lane; k < top_n; k += WARP)
      {
        out[size_t(q) * top_n + k] = k < n ? Candidate{uint32_t(held[k]), keyCount(held[k])} : Candidate{0, 0}; // [B101]
      }
    }

    uint32_t blocksFor(size_t n, uint32_t block) { return uint32_t(std::max<size_t>(1, (n + block - 1) / block)); }

    size_t aligned(size_t bytes) { return (bytes + 255) & ~size_t(255); }

    // ---- The scoring of the candidates ----
    constexpr uint32_t SCORE_BLOCK = ScoreModel::MAX_CANDIDATES; // threads per block, a candidate each

    /// What launch() scores a batch from
    struct ScoringInput
    {
      const ScoreModel* model;
      const ScoredSpectrum* spectra;
      const uint32_t* ranks; ///< queryRank() of every query
      const double* mz;
      const float* intensity;
    };

    /// The ions of a peptide (uint4 of its record, the modifications decoded) for @p scorer: the sums of leanIonSeriesSpectrum()
    __device__ void scoreIons(const PeptideData& data, const ResidueWeights& weights, const ScoreModel& model, const uint4 record,
                              const uint32_t electron, const uint32_t max_charge, IonScorer& scorer)
    {
      const uint32_t length = record.z >> 16, mods = record.w;
      const uint32_t num_series = model.num_series[electron];
      if (length < 2 || mods == SLOT_PATH || num_series == 0 || max_charge > ScoreModel::MAX_ION_CHARGE) // [B107]
      {
        scorer.certain = false;
        return;
      }
      const PeptideModel& peptide_model = *data.model;
      const size_t begin = size_t(data.protein_start[record.x]) + (record.z & 0xFFFF);
      ResidueReader residue_at(data.residues);
      const auto terminal = [&](uint32_t code, uint32_t first, size_t residue)
      {
        return weights.modification[code < 4 ? first + code - 1 : peptide_model.residue_mods[residue_at(residue)] + code - 4];
      };
      const double n_term = (mods & 7) != 0 ? terminal(mods & 7, peptide_model.nterm_mods, begin) : weights.n_term;
      const double c_term = (mods >> 3 & 7) != 0 ? terminal(mods >> 3 & 7, peptide_model.cterm_mods, begin + length - 1) : weights.c_term;
      const uint32_t modified = mods >> 6 & 3;
      for (uint32_t charge = 1; charge <= max_charge; ++charge)
      {
        for (uint32_t k = 0; k < num_series; ++k)
        {
          const ScoreModel::Series& series = model.series[electron][k];
          double sum = model.protons[charge] + (series.prefix ? n_term : c_term);
          uint32_t met = 0; // of the modified residues, whose bytes ascend in mods
          scorer.startSeries();
          for (uint32_t i = 0; i + 1 < length; ++i)
          {
            const uint32_t position = series.prefix ? i : length - 1 - i;
            const uint32_t aa = residue_at(begin + position);
            double weight = weights.residue[aa];
            if (met < modified)
            {
              const uint32_t residue = mods >> (8 * (series.prefix ? met + 1 : modified - met)) & 0xFF;
              if (residue >> 2 == position)
              {
                weight = weights.modification[peptide_model.residue_mods[aa] + (residue & 3)];
                ++met;
              }
            }
            if (!(weight >= 0.0)) // (not known, or the ions would not ascend) [B108]
            {
              scorer.certain = false;
              return;
            }
            sum += weight;
            if (i > 0 || !series.prefix || model.add_first_prefix_ion[electron]) scorer.add((sum + series.offset) / charge, series); // [B109]
          }
        }
      }
    }

    /// A block per spectrum: merges the candidates of its queries (each query's in the order of gatherKernel()) and cuts them as
    /// FragmentIndex::trimHits() does, scores each with a thread, and sums the scores up (@p every: and gives each of them)
    __global__ void scoreKernel(PeptideData data, const ResidueWeights* weights, ScoringInput input, const Candidate* candidates,
                                uint32_t top_n, SpectrumScores* scores, RankedCandidate* ranked, CandidateScore* every)
    {
      __shared__ uint64_t heads[ScoreModel::MAX_QUERIES]; // sort key of the next candidate of each query
      __shared__ uint8_t taken[ScoreModel::MAX_QUERIES];
      __shared__ RankedCandidate best[ScoreModel::MAX_CANDIDATES];
      __shared__ double score[ScoreModel::MAX_CANDIDATES];
      __shared__ uint32_t matched[ScoreModel::MAX_CANDIDATES];
      __shared__ uint32_t count, uncertain;
      const uint32_t thread = threadIdx.x;
      const ScoredSpectrum s = input.spectra[blockIdx.x];
      const ScoreModel& model = *input.model;

      const auto load = [&](uint32_t q)
      {
        const uint32_t query = s.first_query + q;
        const Candidate c = taken[q] < top_n ? candidates[size_t(query) * top_n + taken[q]] : Candidate{0, 0}; // [B105]
        heads[q] = c.count == 0 ? NO_KEY : uint64_t(0xFFFFu - c.count) << 48 | uint64_t(input.ranks[query]) << 32 | c.peptide; // [B104]
      };
      for (uint32_t q = thread; q < s.num_queries; q += SCORE_BLOCK)
      {
        taken[q] = 0;
        load(q);
      }
      __syncthreads();
      if (thread == 0)
      {
        uint32_t n = 0;
        for (; n < top_n; ++n)
        {
          uint32_t first = 0;
          uint64_t key = NO_KEY;
          for (uint32_t q = 0; q < s.num_queries; ++q)
          {
            if (heads[q] < key)
            {
              key = heads[q];
              first = q;
            }
          }
          if (key == NO_KEY) break;
          best[n] = {uint32_t(key), uint16_t(0xFFFFu - uint32_t(key >> 48)), uint16_t(first)};
          ++taken[first];
          load(first);
        }
        count = n;
        uncertain = s.num_peaks == ScoredSpectrum::UNSORTED; // [B106]
      }
      __syncthreads();
      if (thread < count)
      {
        const RankedCandidate c = best[thread];
        ranked[size_t(blockIdx.x) * top_n + thread] = c;
        IonScorer scorer(model, input.mz + s.first_peak, input.intensity + s.first_peak, s.num_peaks == ScoredSpectrum::UNSORTED ? 0 : s.num_peaks);
        scoreIons(data, *weights, model, reinterpret_cast<const uint4*>(data.peptides)[c.peptide], s.electron,
                  model.max_ion_charge[input.ranks[s.first_query + c.query] & 0xFF], scorer);
        score[thread] = scorer.score();
        matched[thread] = scorer.matched;
        if (!scorer.certain) atomicOr(&uncertain, 1u);
        if (every != nullptr)
        {
          const bool certain = scorer.certain && s.num_peaks != ScoredSpectrum::UNSORTED;
          every[size_t(blockIdx.x) * top_n + thread] = {certain ? score[thread] : double(NAN), scorer.matched};
        }
      }
      __syncthreads();
      if (thread == 0) scores[blockIdx.x] = summarizeScores(model, score, matched, count, uncertain == 0);
    }

    // ---- The fragment index of PeptideCounter ----
    /*
      Slice s holds the peptides [s << SLICE_BITS, (s + 1) << SLICE_BITS). The m/z bins are those of mzBin() without its
      clamps: bin = (bits(mz) >> MZ_SHIFT) - bin0 with bin0 = bits(min_mz) >> MZ_SHIFT, in groups of GROUP bins. Per slice,
      the entries lie in bin order; an entry is a fragment: bits 17-31 the 15 low bits of its float m/z (its bin tells the rest),
      then its peptide p within the slice as the place of its 16-bit counter: bits 2-14 the byte offset of the word p / 2, bit 16
      the half p % 2. A slice starts at a multiple of 4 entries. The entries of bin b of slice s start at
      group_start[s][b / GROUP] + bin_start[s][b], counted from the slice's first entry; both rows are read through binRow()
      and groupRow(), whose offsets pass 2^32 on the largest databases (s * bin_row from s = 69,256).
    */
    constexpr uint32_t SLICE_BITS = Plan::SLICE_BITS;
    constexpr uint32_t ENTRY_MZ_BITS = 15;
    constexpr uint32_t ENTRY_VECTOR = 4;                // entries per load of the index kernel
    constexpr uint32_t SLICE = 1u << SLICE_BITS;
    static_assert(SLICE == PEPTIDE_JOB, "a slice of the index is a job of the counting kernel");
    static_assert(MZ_SHIFT + GROUP_BITS == ENTRY_MZ_BITS && SLICE_BITS + 1 < 32 - ENTRY_MZ_BITS, "the parts of an entry");
    static_assert(GROUP == 2 * WARP, "a warp scans a group: two 16-bit counters per lane");
    constexpr uint32_t BUILD_BLOCK = 1024;              // threads of a block of the build kernels, one slice per block
    constexpr uint32_t MAX_GROUPS = 2 * BUILD_BLOCK;    // the group starts of a slice: one scan, two per thread
    constexpr size_t GROUP_SHARED = (GROUP / 2 + 1) * sizeof(uint32_t); // shared memory of the build kernels per group: its counters and its start
    constexpr uint32_t CHUNK_SLICES = Plan::CHUNK_SLICES;
    static_assert(sizeof(size_t) == 8, "the rows of the index pass 2^32 entries");

    /// Bits of the error word of the build and of the counting kernels
    enum IndexError : uint32_t
    {
      BIN_OVERFLOW = 1,   ///< a bin of a slice holds more than 65535 fragments
      GROUP_OVERFLOW = 2, ///< a group of a slice holds more than 65535 fragments
      WIDE_WINDOW = 4,    ///< a window of the index kernel spans 64 bins or more: the m/z bits of an entry do not tell whether it lies in it
      OUTSIDE_INDEX = 8,  ///< a job of the index kernel names a slice the index does not hold
      KEY_OVERFLOW = 16   ///< (of both counting kernels) KeyPlaces::error
    };

    /// The fragment index of the slices [first_slice, last_slice), as the build kernels and the index kernel see it
    struct IndexView
    {
      uint32_t* const* entries;   ///< [s - first_slice]: the first entry of slice s
      uint16_t* bin_start;        ///< the rows of [first_slice, last_slice), bin_row each: binRow()
      uint32_t* group_start;      ///< likewise num_groups each: groupRow()
      size_t bin_base, group_base; ///< first_slice * bin_row, first_slice * num_groups
      uint32_t first_slice, last_slice;
      uint32_t bin0, num_bins;    ///< bin of min_mz; bins up to that of max_mz
      uint32_t bin_row;           ///< num_groups * GROUP: the bins of a row, from num_bins on holding the end of their group
      uint32_t num_groups;        ///< (num_bins + 1) / GROUP rounded up: bin num_bins gives the end of the last bin
      float min_mz, max_mz;       ///< every entry lies in [min_mz, max_mz] (the windows are clipped to it)
    };

    // The rows of slice s by its absolute number, in 64 bits (no other expression addresses a row)
    __host__ __device__ inline uint16_t* binRow(const IndexView& v, uint32_t s) { return v.bin_start + (size_t(s) * v.bin_row - v.bin_base); }
    __host__ __device__ inline uint32_t* groupRow(const IndexView& v, uint32_t s) { return v.group_start + (size_t(s) * v.num_groups - v.group_base); }

    __host__ __device__ inline uint32_t indexEntry(uint32_t mz_bits, uint32_t local)
    {
      return mz_bits << (32 - ENTRY_MZ_BITS) | (local & 1) << 16 | (local >> 1) << 2; // [B119]
    }
    __host__ inline size_t wholeVectors(size_t entries) { return (entries + ENTRY_VECTOR - 1) / ENTRY_VECTOR * ENTRY_VECTOR; }

    /// The fragments of the ion series of all spectra that are not electron-activated (the index holds no others) of the
    /// peptide @p record as the host holds it (mods is not decoded): those of countPeptide() and countDecoded()
    template <typename Sink>
    __device__ __forceinline__ void indexedFragments(const PeptideData& data, const double* total_mass, uint4 record, Sink& sink)
    {
      Peptide p;
      p.protein = record.x;
      p.mod_bits = record.y;
      p.start = uint16_t(record.z & 0xFFFF);
      p.length = uint16_t(record.z >> 16);
      p.mods = record.w;
      const uint32_t mods = decodeModifications(data, p);
      if (mods == SLOT_PATH) // [B115]
      {
        slotFragments(data, total_mass, p, false, sink);
        return;
      }
      record.w = mods;
      decodedFragments(data, total_mass, record, false, sink);
    }

    /// The number of peptides of slice @p s
    __device__ __forceinline__ uint32_t slicePeptides(uint32_t s, size_t num_peptides)
    {
      return uint32_t(min(size_t(SLICE), num_peptides - (size_t(s) << SLICE_BITS))); // [B114]
    }

    /**
      Pass 1 of the build, a block per slice of the chunk of slices that starts at @p first (its peptides at @p records):
      counts the fragments per bin in shared memory, two 16-bit counters per word, and writes the slice's rows of bin_start
      and group_start and its number of entries. Error bits BIN_OVERFLOW and GROUP_OVERFLOW (the build is given up then).
      Of the bins only those of the groups [@p first_group, @p first_group + @p num_groups): a device whose blocks have less
      shared memory takes them in several launches, in order (the entries of a range follow those of the range before it).
      Dynamic shared memory: GROUP_SHARED bytes per group.
    */
    __global__ void __launch_bounds__(BUILD_BLOCK, 1) binCountKernel(PeptideData data, IndexView index, const uint4* records, uint32_t first,
      uint32_t first_group, uint32_t num_groups, size_t num_peptides, uint32_t* slice_count, uint32_t* error)
    {
      extern __shared__ uint32_t counters[];
      __shared__ double total_mass[128];
      __shared__ typename cub::BlockScan<uint32_t, BUILD_BLOCK>::TempStorage scan;
      __shared__ uint32_t errors;
      uint32_t* group_total = counters + num_groups * (GROUP / 2);
      const uint32_t thread = threadIdx.x;
      const uint32_t s = first + blockIdx.x;
      const uint32_t first_bin = index.bin0 + first_group * GROUP;
      const uint32_t before_range = first_group == 0 ? 0 : slice_count[s - index.first_slice]; // the entries of the ranges before this one
      if (thread < 128) total_mass[thread] = data.model->residue_mass[thread] + data.model->fixed_delta[thread];
      if (thread == 0) errors = 0;
      for (uint32_t i = thread; i < num_groups * (GROUP / 2); i += BUILD_BLOCK) counters[i] = 0;
      __syncthreads();

      // the threads of a warp take neighbouring peptides, of about the same length
      bool overflow = false;
      const auto count = [&](float mz)
      {
        const uint32_t bin = (__float_as_uint(mz) >> MZ_SHIFT) - first_bin;
        if (bin >= num_groups * GROUP) return; // (also below the range: wrapped)
        const uint32_t shift = 16 * (bin & 1);
        const uint32_t old = atomicAdd(&counters[bin / 2], 1u << shift);
        overflow |= (old >> shift & 0xFFFF) == 0xFFFF;
      };
      const uint4* slice_records = records + (size_t(blockIdx.x) << SLICE_BITS);
      const uint32_t n = slicePeptides(s, num_peptides);
      for (uint32_t p = thread; p < n; p += BUILD_BLOCK) indexedFragments(data, total_mass, slice_records[p], count);
      if (overflow) atomicOr(&errors, uint32_t(BIN_OVERFLOW)); // [B116]
      __syncthreads();

      // the bin starts within each group: a warp per group, a lane per word of two bins
      const uint32_t lane = thread % WARP;
      uint32_t* bin_start = reinterpret_cast<uint32_t*>(binRow(index, s) + first_group * GROUP);
      for (uint32_t g = thread / WARP; g < num_groups; g += BUILD_BLOCK / WARP)
      {
        const uint32_t word = counters[g * WARP + lane];
        const uint32_t even_bin = word & 0xFFFF, pair = even_bin + (word >> 16);
        uint32_t sum = pair; // inclusive over the lanes
        for (uint32_t d = 1; d < WARP; d *= 2)
        {
          const uint32_t other = __shfl_up_sync(0xFFFFFFFFu, sum, d);
          if (lane >= d) sum += other;
        }
        const uint32_t before = sum - pair;
        bin_start[g * WARP + lane] = (before & 0xFFFF) | (before + even_bin) << 16;
        if (lane == WARP - 1)
        {
          group_total[g] = sum;
          if (sum > 0xFFFF) atomicOr(&errors, uint32_t(GROUP_OVERFLOW)); // [B117]
        }
      }
      __syncthreads();

      // the group starts within the slice
      uint32_t starts[2];
      for (uint32_t k = 0; k < 2; ++k) starts[k] = 2 * thread + k < num_groups ? group_total[2 * thread + k] : 0;
      uint32_t total = 0;
      cub::BlockScan<uint32_t, BUILD_BLOCK>(scan).ExclusiveSum(starts, starts, total); // [B118]
      uint32_t* group_start = groupRow(index, s) + first_group;
      for (uint32_t k = 0; k < 2; ++k)
      {
        if (2 * thread + k < num_groups) group_start[2 * thread + k] = before_range + starts[k];
      }
      if (thread == 0)
      {
        slice_count[s - index.first_slice] = before_range + total;
        if (errors != 0) atomicOr(error, errors);
      }
    }

    /// Pass 2 of the build, blocks and ranges of groups as in pass 1: the same fragments again, each written as an entry at the cursor of its bin
    /// (shared memory, started from the slice's bin starts). The order within a bin follows the atomics.
    __global__ void __launch_bounds__(BUILD_BLOCK, 1) binFillKernel(PeptideData data, IndexView index, const uint4* records, uint32_t first,
                                                                    uint32_t first_group, uint32_t num_groups, size_t num_peptides)
    {
      extern __shared__ uint32_t cursors[];
      __shared__ double total_mass[128];
      uint32_t* group_start = cursors + num_groups * (GROUP / 2);
      const uint32_t thread = threadIdx.x;
      const uint32_t s = first + blockIdx.x;
      const uint32_t first_bin = index.bin0 + first_group * GROUP;
      if (thread < 128) total_mass[thread] = data.model->residue_mass[thread] + data.model->fixed_delta[thread];
      const uint4* bins = reinterpret_cast<const uint4*>(binRow(index, s) + first_group * GROUP); // (a group: 128 B)
      for (uint32_t i = thread; i < num_groups * (GROUP / 8); i += BUILD_BLOCK) reinterpret_cast<uint4*>(cursors)[i] = bins[i];
      const uint32_t* groups = groupRow(index, s) + first_group;
      for (uint32_t g = thread; g < num_groups; g += BUILD_BLOCK) group_start[g] = groups[g];
      __syncthreads();

      uint32_t* entries = index.entries[s - index.first_slice];
      const uint4* slice_records = records + (size_t(blockIdx.x) << SLICE_BITS);
      const uint32_t n = slicePeptides(s, num_peptides);
      for (uint32_t p = thread; p < n; p += BUILD_BLOCK)
      {
        const auto fill = [&](float mz)
        {
          const uint32_t bits = __float_as_uint(mz);
          const uint32_t bin = (bits >> MZ_SHIFT) - first_bin;
          if (bin >= num_groups * GROUP) return;
          const uint32_t shift = 16 * (bin & 1);
          const uint32_t old = atomicAdd(&cursors[bin / 2], 1u << shift); // [B120]
          entries[group_start[bin >> GROUP_BITS] + (old >> shift & 0xFFFF)] = indexEntry(bits, p);
        };
        indexedFragments(data, total_mass, slice_records[p], fill);
      }
    }

    /// A job of the index kernel: the peptides [range & 0xFFFF, range >> 16) of slice `slice` (within the slice) for query
    /// `query`
    struct IndexJob
    {
      uint32_t query;
      uint32_t slice;
      uint32_t range;
      uint32_t place; ///< of its keys (KeyPlaces)
    };

    /**
      The keys of the candidates of a block of PeptideCounter's kernels that can be in the top_n of their query (512 threads,
      thread t holding the cells [32t, 32t + 32) of the 16-bit @p counters): those above the cut, the count of the block's
      top_n-th best one, and at it the first top_n in peptide order, all in peptide order at the place of the job. Other blocks
      of the query are not asked: selectKernel takes the best of all. A thread reads its cells as 4 uint4, rotated by t / 2 so that
      the 8 threads of a quarter warp read distinct banks, and only where they reach the job's peptides [@p first, first + @p width);
      a block without a count of min_count returns at once. @p histogram ([BINS]) is zero at the call; @p totals holds a word per warp.
    */
    __device__ __forceinline__ void selectWarp(const uint32_t* counters, uint32_t first, uint32_t width, uint32_t* histogram, uint32_t* totals,
      uint32_t& cut, uint32_t query, uint32_t first_peptide, uint32_t top_n, uint32_t min_count, const KeyPlaces& places, uint32_t place)
    {
      constexpr uint32_t ALL = 0xFFFFFFFFu, WARPS = PEPTIDE_BLOCK / WARP, VECTORS = PEPTIDE_CELLS / 8;
      const uint32_t thread = threadIdx.x, lane = thread % WARP, warp = thread / WARP;
      const uint4* cells = reinterpret_cast<const uint4*>(counters) + VECTORS * thread;
      bool any = false; // a cell of the thread reaches min_count
      if (PEPTIDE_CELLS * thread < first + width && PEPTIDE_CELLS * (thread + 1) > first) // [B097]
      {
#pragma unroll
        for (uint32_t j = 0; j < VECTORS; ++j)
        {
          const uint4 v = cells[(j + thread / 2) % VECTORS];
          const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (uint32_t k = 0; k < 8; ++k)
          {
            const uint32_t n = k % 2 == 0 ? words[k / 2] & 0xFFFF : words[k / 2] >> 16;
            if (n < min_count) continue;
            atomicAdd(&histogram[min(n, BINS - 1)], 1u); // [B092]
            any = true;
          }
        }
      }
      if (!__syncthreads_or(any)) return; // [B091]

      // The cut of selectCandidates: the highest bin above min_count from which the bins up to BINS - 1 hold top_n
      // candidates, else min_count. Lane l sums the 8 bins from BINS - 1 - 8l down; the first lane whose sum with those of
      // the lanes before it reaches top_n holds the cut.
      if (warp == 0)
      {
        uint32_t sum = 0;
#pragma unroll
        for (uint32_t k = 0; k < 8; ++k)
        {
          const uint32_t b = BINS - 1 - 8 * lane - k;
          sum += b > min_count ? histogram[b] : 0;
        }
        uint32_t upto = sum;
        for (uint32_t d = 1; d < WARP; d *= 2)
        {
          const uint32_t other = __shfl_up_sync(ALL, upto, d);
          if (lane >= d) upto += other;
        }
        const uint32_t reached = __ballot_sync(ALL, upto >= top_n);
        if (reached == 0) // [B093]
        {
          if (lane == 0) cut = min_count;
        }
        else if (lane == uint32_t(__ffs(reached)) - 1)
        {
          uint32_t b = BINS - 1 - 8 * lane;
          for (sum = upto - sum;; --b)
          {
            sum += b > min_count ? histogram[b] : 0;
            if (sum >= top_n) break;
          }
          cut = b;
        }
      }
      __syncthreads();

      // Candidates above the cut, and at it only the first top_n of the block in peptide order (in the last bin, which
      // holds different counts, all): a scan over the threads of their counts at and above the cut, packed into a word
      // (each at most 16384 per block)
      const uint32_t c = cut;
      const bool limit_ties = c < BINS - 1;
      uint32_t at = 0, above = 0;
      if (any) // (else no count reaches the cut, which is at least min_count)
      {
#pragma unroll
        for (uint32_t j = 0; j < VECTORS; ++j)
        {
          const uint4 v = cells[(j + thread / 2) % VECTORS];
          const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (uint32_t k = 0; k < 8; ++k)
          {
            const uint32_t n = k % 2 == 0 ? words[k / 2] & 0xFFFF : words[k / 2] >> 16;
            above += n > c || (!limit_ties && n == c);
            at += limit_ties && n == c;
          }
        }
      }
      const uint32_t own = at | above << 16;
      uint32_t upto = own;
      for (uint32_t d = 1; d < WARP; d *= 2)
      {
        const uint32_t other = __shfl_up_sync(ALL, upto, d);
        if (lane >= d) upto += other;
      }
      if (lane == WARP - 1) totals[warp] = upto;
      __syncthreads();
      uint32_t warps = lane < WARPS ? totals[lane] : 0;
      for (uint32_t d = 1; d < WARPS; d *= 2)
      {
        const uint32_t other = __shfl_up_sync(ALL, warps, d);
        if (lane >= d) warps += other;
      }
      const uint32_t block = __shfl_sync(ALL, warps, WARPS - 1);
      const uint32_t earlier = __shfl_sync(ALL, warps, (warp + WARP - 1) % WARP);
      const uint32_t before = upto - own + (warp > 0 ? earlier : 0);
      // the ties taken are the first top_n of the scan: before this thread min(ties before it, top_n)
      const uint32_t ties_before = before & 0xFFFF;
      const uint32_t take = ties_before >= top_n ? 0 : min(at, top_n - ties_before); // [B094]
      const uint32_t total = (block >> 16) + min(block & 0xFFFF, top_n);
      const uint32_t start = places.start[place];
      if (total > places.start[place + 1] - start) // (only with the cut in the last bin) [B095]
      {
        if (thread == 0) atomicOr(places.error, uint32_t(KEY_OVERFLOW));
        return;
      }
      if (thread == 0) places.count[place] = total;
      if (above + take == 0) return; // [B096]
      uint64_t* out = places.keys + start + (before >> 16) + min(ties_before, top_n);
      uint32_t taken = 0;
      for (uint32_t j = 0; j < VECTORS; ++j)
      {
        const uint4 v = cells[j];
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (uint32_t k = 0; k < 8; ++k)
        {
          const uint32_t count = k % 2 == 0 ? words[k / 2] & 0xFFFF : words[k / 2] >> 16;
          const bool tie = limit_ties && count == c;
          if (count < c || (tie && taken == take)) continue;
          taken += tie;
          *out++ = makeKey(query, count, first_peptide + PEPTIDE_CELLS * thread + 8 * j + k);
        }
      }
    }

    /**
      One block per IndexJob: counts the matches of the query's windows among the entries of the job's slice for the
      peptides of the job, then writes the keys of the candidates that can be in the query's top n, as the counting kernel (the
      global peptide of a cell is slice << SLICE_BITS | cell).

      A window (in any order), clipped to [min_mz, max_mz], counts the entries of its bins whose m/z lies in it: an entry is a
      fragment in [min_mz, max_mz], so the clip changes no count. The m/z are compared by their 15 low bits, relative to the lower
      bound: exact as long as a window and its first bin span fewer than 64 bins, as they do where the tolerance suits the index
      (else error bit WIDE_WINDOW).

      The scan lays the vectors of 4 entries that the windows touch end to end, over the block in rounds of 512 windows: each warp
      takes an equal share of a round's steps of 32 vectors (a window of thousands of entries keeps no warp waiting for it), a lane
      a vector per step. All peptides of the slice are counted; those outside the job are cleared before selectWarp() selects the
      candidates.
    */
    __global__ void __launch_bounds__(PEPTIDE_BLOCK, 4) indexKernel(IndexView index, const IndexJob* jobs,
      const PeptideCounter::ElectronQuery* queries, const float* masses, WindowTolerance tolerance, uint32_t top_n, uint32_t min_count,
      KeyPlaces places)
    {
      constexpr uint32_t ALL = 0xFFFFFFFFu, WARPS = PEPTIDE_BLOCK / WARP, MZ_AT = 32 - ENTRY_MZ_BITS;
      constexpr uint32_t ROUND = PEPTIDE_BLOCK; // windows per round
      __shared__ __align__(16) uint32_t counters[SLICE / 2]; // two 16-bit counters per word
      __shared__ uint32_t histogram[BINS];
      __shared__ uint32_t totals[WARPS];        // of selectWarp()
      __shared__ uint32_t cut;
      __shared__ uint32_t start[ROUND];         // of the round's windows with entries, in the round's sequence of vectors
      __shared__ uint4 records[ROUND];          // their offset (vectors[offset + x] is vector x of the sequence), lower bound, width, first entry
      __shared__ uint32_t ends[ROUND];          // the ends of their entries
      __shared__ uint32_t flags[ROUND];         // a word per lane: a window starts at its vector of its warp's step
      __shared__ uint2 warp_totals[WARPS];      // of the round: windows with entries, vectors

      const uint32_t thread = threadIdx.x;
      const uint32_t lane = thread % WARP;
      const IndexJob job = jobs[blockIdx.x];
      if (job.slice < index.first_slice || job.slice >= index.last_slice) // [B124]
      {
        if (thread == 0) atomicOr(places.error, uint32_t(OUTSIDE_INDEX));
        return;
      }
      const PeptideCounter::ElectronQuery query = queries[job.query];
      const uint32_t first = job.range & 0xFFFF;
      const uint32_t width = (job.range >> 16) - first;
      const uint16_t* bin_start = binRow(index, job.slice);
      const uint32_t* group_start = groupRow(index, job.slice);
      const uint4* vectors = reinterpret_cast<const uint4*>(index.entries[job.slice - index.first_slice]);
      for (uint32_t i = thread; i < SLICE / 8; i += PEPTIDE_BLOCK) reinterpret_cast<uint4*>(counters)[i] = make_uint4(0, 0, 0, 0);
      if (thread < BINS) histogram[thread] = 0;
      flags[thread] = 0;
      __syncthreads();

      const uint32_t warp = thread / WARP, lower = (1u << lane) - 1; // the lanes below this one
      bool wide = false;
      for (uint32_t round = query.window_begin; round < query.window_end; round += ROUND) // [B125]
      {
        // window w: its entries [begin, end) in n vectors, and its bounds in the top bits of an entry, the upper one from the lower one on
        const uint32_t w = round + thread;
        uint32_t begin = 0, end = 0, low = 0, span = 0, n = 0;
        if (w < query.window_end)
        {
          const float2 own = windowBounds(masses[w], tolerance);
          const float l = fmaxf(own.x, index.min_mz), h = fminf(own.y, index.max_mz);
          if (l <= h) // [B126]
          {
            const uint32_t lo = __float_as_uint(l), hi = __float_as_uint(h);
            const uint32_t bl = (lo >> MZ_SHIFT) - index.bin0, bh = (hi >> MZ_SHIFT) - index.bin0; // (bh < num_bins)
            begin = group_start[bl >> GROUP_BITS] + bin_start[bl];
            end = group_start[(bh + 1) >> GROUP_BITS] + bin_start[bh + 1];
            low = lo << MZ_AT;
            span = (hi - lo) << MZ_AT | ((1u << MZ_AT) - 1);
            // (an entry of bin bl below lo is at least 2^15 - 511 above it in 15 bits: hi - lo must stay below that)
            if (bh - bl >= GROUP - 1) wide = true; // [B127]
            else if (begin < end) n = (end + ENTRY_VECTOR - 1) / ENTRY_VECTOR - begin / ENTRY_VECTOR; // [B128]
          }
        }
        // the round's windows with entries, in order, and their vectors end to end
        const uint32_t with = __ballot_sync(ALL, n > 0);
        uint32_t at = n;
        for (uint32_t d = 1; d < WARP; d *= 2)
        {
          const uint32_t other = __shfl_up_sync(ALL, at, d);
          if (lane >= d) at += other;
        }
        if (lane == WARP - 1) warp_totals[warp] = make_uint2(__popc(with), at);
        __syncthreads();
        uint2 upto = lane < WARPS ? warp_totals[lane] : make_uint2(0, 0);
        for (uint32_t d = 1; d < WARPS; d *= 2)
        {
          const uint32_t k = __shfl_up_sync(ALL, upto.x, d), x = __shfl_up_sync(ALL, upto.y, d);
          if (lane >= d) upto = make_uint2(upto.x + k, upto.y + x);
        }
        const uint32_t K = __shfl_sync(ALL, upto.x, WARPS - 1), T = __shfl_sync(ALL, upto.y, WARPS - 1);
        const uint32_t k0 = __shfl_sync(ALL, upto.x, (warp + WARP - 1) % WARP), x0 = __shfl_sync(ALL, upto.y, (warp + WARP - 1) % WARP);
        if (n > 0)
        {
          const uint32_t k = (warp > 0 ? k0 : 0) + __popc(with & lower), x = (warp > 0 ? x0 : 0) + at - n;
          start[k] = x;
          records[k] = make_uint4(begin / ENTRY_VECTOR - x, low, span, begin); // (the offset wraps in 32 bits)
          ends[k] = end;
        }
        __syncthreads();

        // The warp's steps; P: the windows that start before the step (a binary search, then carried). A vector of the step
        // belongs to the window that starts last at or before it.
        const uint32_t steps = (T + WARP - 1) / WARP, last = steps * (warp + 1) / WARPS;
        uint32_t step = steps * warp / WARPS, P = 0;
        for (uint32_t hi = step < last ? K : 0; P < hi;)
        {
          const uint32_t mid = (P + hi) / 2;
          if (start[mid] < step * WARP) P = mid + 1; else hi = mid;
        }
        for (; step < last; ++step)
        {
          const uint32_t b = step * WARP;
          for (uint32_t k = P + lane;; k += WARP) // (the windows from P on start at b or later, in order)
          {
            const uint32_t x = k < K ? start[k] - b : ALL;
            const bool in = x < WARP;
            if (in) flags[WARP * warp + x] = 1;
            if (__ballot_sync(ALL, in) != ALL) break;
          }
          __syncwarp();
          const uint32_t begun = __ballot_sync(ALL, flags[thread] != 0);
          flags[thread] = 0;
          __syncwarp();
          const uint32_t k = P + __popc(begun & (lower | 1u << lane)) - 1;
          P += __popc(begun);
          const uint4 r = records[k];
          const uint32_t place = r.x + min(b + lane, T - 1);
          const uint4 v = __ldg(vectors + place);
          // the entries [from, to) of the vector are the window's (none of a repeated read past the end of the sequence)
          const int from = int(r.w - ENTRY_VECTOR * place), to = b + lane < T ? int(ends[k] - ENTRY_VECTOR * place) : 0;
          const uint32_t entry[ENTRY_VECTOR] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int j = 0; j < int(ENTRY_VECTOR); ++j)
          {
            const uint32_t e = entry[j];
            if (j < from || j >= to || e - r.y > r.z) continue; // [B129]
            atomicAdd(counters + (e >> 2 & (SLICE / 2 - 1)), (e & 0x10000) != 0 ? 0x10000u : 1u);
          }
        }
      }
      if (wide) atomicOr(places.error, uint32_t(WIDE_WINDOW));
      __syncthreads();
      if (PEPTIDE_CELLS * thread < first || PEPTIDE_CELLS * (thread + 1) > first + width)
      {
        uint16_t* cells = reinterpret_cast<uint16_t*>(counters) + PEPTIDE_CELLS * thread;
        for (uint32_t c = 0; c < PEPTIDE_CELLS; ++c)
        {
          if (PEPTIDE_CELLS * thread + c - first >= width) cells[c] = 0; // [B130]
        }
      }
      __syncthreads();

      const uint32_t first_peptide = job.slice << SLICE_BITS;
      selectWarp(counters, first, width, histogram, totals, cut, job.query, first_peptide, top_n, min_count, places, job.place);
    }
  }

  namespace
  {
#ifdef __GNUC__ // (GCC, Clang: checks the arguments)
  std::string format(const char* pattern, ...) __attribute__((format(printf, 1, 2)));
#endif
  std::string format(const char* pattern, ...)
  {
    char text[1024];
    va_list args;
    va_start(args, pattern);
    std::vsnprintf(text, sizeof(text), pattern, args);
    va_end(args);
    return text;
  }

  /// Why a build of the fragment index was given up: kind (memory, overflow) and detail for the log
  struct IndexAbort
  {
    std::string kind, detail;
  };

  /// The device and what both counters need on it
  struct Device
  {
    int device = 0;
    Buffer<uint32_t> histograms, cuts;
    Buffer<unsigned long long> sizes; ///< [0]: the keys the kernel reserved, [1]: those kept by the final cut, [2]: bucket visits
    Buffer<uint64_t> keys, kept;
    Buffer<Candidate> out;
    Buffer<char> temp;          // of CUB
    Buffer<char, true> staging; // pinned

    /// The current device of a thread is its own: every entry point of the counters selects it for the calling thread
    void select() const
    {
      if (!stuck(device)) check(cudaSetDevice(device), "device selection");
      if (stuck(device)) throw std::runtime_error("CUDA: the GPU did not finish earlier work");
    }

    /// At the start, what any batch needs: a batch allocates only if it needs more than all before it
    void reserve()
    {
      histograms.need(FragmentCounter::MAX_QUERIES * BINS);
      cuts.need(FragmentCounter::MAX_QUERIES);
      sizes.need(3);
    }

    /// Before the counting kernel, which appends up to @p capacity keys
    void prepare(uint32_t num_queries, size_t capacity, uint32_t top_n)
    {
      if (capacity > INT_MAX) throw std::runtime_error("The GPU batch is too large."); // (DeviceSelect counts in int)
      histograms.need(size_t(num_queries) * BINS);
      keys.need(capacity);
      kept.need(capacity);
      out.need(size_t(num_queries) * top_n);
      size_t select = 0, sort = 0;
      cub::DoubleBuffer<uint64_t> sorted(kept.data, keys.data);
      check(cub::DeviceSelect::If(nullptr, select, keys.data, kept.data, sizes.data + 1, int(capacity), ReachesCut{cuts.data}), "selection");
      check(cub::DeviceRadixSort::SortKeys(nullptr, sort, sorted, uint32_t(capacity)), "sort");
      temp.need(std::max(select, sort));
      check(cudaMemset(histograms.data, 0, size_t(num_queries) * BINS * sizeof(uint32_t)), "memset");
      check(cudaMemset(sizes.data, 0, sizeof(unsigned long long)), "memset");
    }

    /// After it: the top_n of every query, in out
    void finish(uint32_t num_queries, size_t capacity, uint32_t top_n, uint32_t min_count)
    {
      unsigned long long reserved = 0;
      waitFor(nullptr, "fragment counting");
      check(cudaMemcpy(&reserved, sizes.data, sizeof(reserved), cudaMemcpyDeviceToHost), "fragment counting");
      if (reserved > capacity) throw std::runtime_error("GPU candidate buffer overflow.");
      finalCutKernel<<<blocksFor(num_queries, 256), 256>>>(histograms.data, num_queries, top_n, min_count, cuts.data);
      check(cudaGetLastError(), "final cut");
      // the keys that reach the final cut of their query, sorted, in the memory of prepare()
      size_t bytes = 0;
      check(cub::DeviceSelect::If(nullptr, bytes, keys.data, kept.data, sizes.data + 1, int(reserved), ReachesCut{cuts.data}), "selection");
      check(cub::DeviceSelect::If(temp.need(bytes), bytes, keys.data, kept.data, sizes.data + 1, int(reserved), ReachesCut{cuts.data}), "selection");
      unsigned long long n = 0;
      waitFor(nullptr, "selection");
      check(cudaMemcpy(&n, sizes.data + 1, sizeof(n), cudaMemcpyDeviceToHost), "selection");
      cub::DoubleBuffer<uint64_t> sorted(kept.data, keys.data); // (the keys are not needed any more)
      check(cub::DeviceRadixSort::SortKeys(nullptr, bytes, sorted, uint32_t(n)), "sort");
      check(cub::DeviceRadixSort::SortKeys(temp.need(bytes), bytes, sorted, uint32_t(n)), "sort");
      gatherKernel<<<blocksFor(num_queries, 256), 256>>>(sorted.Current(), uint32_t(n), num_queries, top_n, out.data);
      check(cudaGetLastError(), "gather");
    }

    /// Copy through the pinned staging buffer, filled by the OpenMP threads: several times the rate of a pageable copy
    void upload(void* to, const void* from, size_t bytes, cudaStream_t stream = nullptr, bool fail_after_upload = false)
    {
      constexpr size_t chunk = size_t(64) << 20;
      char* pinned = staging.need(std::min(std::max<size_t>(bytes, size_t(1) << 20), chunk));
      for (size_t done = 0; done < bytes; done += chunk)
      {
        const size_t n = std::min(chunk, bytes - done);
        const char* source = static_cast<const char*>(from) + done;
        constexpr long piece = 1 << 20;
#pragma omp parallel for schedule(static) if (n > size_t(4) * piece)
        for (long p = 0; p < long((n + piece - 1) / piece); ++p)
        {
          std::memcpy(pinned + p * piece, source + p * piece, std::min<size_t>(piece, n - p * piece));
        }
        try
        {
          check(cudaMemcpyAsync(static_cast<char*>(to) + done, pinned, n, cudaMemcpyHostToDevice, stream), "upload");
          if (fail_after_upload) throw std::runtime_error("failure injected after upload (test)");
          waitFor(stream, "upload");
        }
        catch (...)
        {
          // Also used during construction, before a search-level lease owns these buffers.
          confirmCudaIdle(device, [&]() { waitFor(stream, "drain upload"); });
          throw;
        }
      }
    }
  };
  }

  struct FragmentCounter::Impl : Device
  {
    Index index{};
    Buffer<Fragment> fragments;
    Buffer<float> bucket_min_mz;
    Buffer<uint16_t> tile_start;
    // of count(), kept between the calls
    Buffer<Query> queries;
    Buffer<MzWindow> windows;
    Buffer<uint32_t> visit_start;
    Buffer<Visit> visits;
    Buffer<Job> jobs;
    std::vector<Job> host_jobs;
    // The peptides (holdPeptides()), and the scoring of a batch with them
    PeptideData data{};
    Buffer<Peptide> peptides;
    Buffer<char> residues;
    Buffer<uint32_t> protein_start;
    Buffer<PeptideModel> model;
    Buffer<ResidueWeights> weights;
    Buffer<ScoreModel> score_model;
    Buffer<ScoredSpectrum> spectra;
    Buffer<uint32_t> ranks;
    Buffer<double> mz;
    Buffer<float> intensity;
    Buffer<SpectrumScores> scores;
    Buffer<RankedCandidate> ranked;
    Buffer<CandidateScore> every;
    cudaStream_t beside = nullptr; ///< of the uploads for the scoring; does not wait for the default stream

    ~Impl() { if (beside != nullptr && !stuck(device)) cudaStreamDestroy(beside); }

    /// The memory for the scoring of a batch; false: it is not there, the CPU scores the batch
    bool scoringFits(const Scoring& s, uint32_t top_n)
    {
      if (data.peptides == nullptr || s.spectra.empty() || top_n > ScoreModel::MAX_CANDIDATES) return false;
      try
      {
        const size_t num_ranked = s.spectra.size() * top_n;
        score_model.need(1);
        spectra.need(s.spectra.size());
        ranks.need(s.ranks.size());
        mz.need(s.mz.size());
        intensity.need(s.intensity.size());
        scores.need(s.spectra.size());
        ranked.need(num_ranked);
        if (s.give_every) every.need(num_ranked);
      }
      catch (const OutOfMemory&) { return false; }
      return true;
    }

    /// What the scoring needs, while the device counts the batch
    void uploadScoring(const Scoring& s)
    {
      upload(score_model.data, s.model, sizeof(ScoreModel), beside);
      upload(spectra.data, s.spectra.data(), s.spectra.size() * sizeof(ScoredSpectrum), beside);
      upload(ranks.data, s.ranks.data(), s.ranks.size() * sizeof(uint32_t), beside);
      upload(mz.data, s.mz.data(), s.mz.size() * sizeof(double), beside);
      upload(intensity.data, s.intensity.data(), s.intensity.size() * sizeof(float), beside);
    }

    /// After finish()
    void score(Scoring& s, uint32_t top_n)
    {
      const ScoringInput input{score_model.data, spectra.data, ranks.data, mz.data, intensity.data};
      scoreKernel<<<uint32_t(s.spectra.size()), SCORE_BLOCK>>>(data, weights.data, input, out.data, top_n, scores.data, ranked.data,
                                                               s.give_every ? every.data : nullptr);
      check(cudaGetLastError(), "scoring");
      waitFor(nullptr, "scoring");
      const size_t num_ranked = s.spectra.size() * top_n;
      s.scores.resize(s.spectra.size());
      s.ranked.resize(num_ranked);
      check(cudaMemcpy(s.scores.data(), scores.data, s.scores.size() * sizeof(SpectrumScores), cudaMemcpyDeviceToHost), "download");
      check(cudaMemcpy(s.ranked.data(), ranked.data, num_ranked * sizeof(RankedCandidate), cudaMemcpyDeviceToHost), "download");
      if (s.give_every)
      {
        s.every.resize(num_ranked);
        check(cudaMemcpy(s.every.data(), every.data, num_ranked * sizeof(CandidateScore), cudaMemcpyDeviceToHost), "download");
      }
      s.scored = true;
    }
  };

  namespace
  {
    /// A function of the driver library that the runtime has loaded (linked, the library would stop the program on a
    /// machine without a driver); nullptr if it has none of this name. These calls need no CUDA context and create none.
    void* driverEntry(const char* symbol)
    {
      void* f = nullptr;
#if CUDART_VERSION >= 13000 // (the other one is deprecated there)
      return cudaGetDriverEntryPointByVersion(symbol, &f, 12000, cudaEnableDefault) == cudaSuccess ? f : nullptr;
#else
      return cudaGetDriverEntryPoint(symbol, &f, cudaEnableDefault) == cudaSuccess ? f : nullptr;
#endif
    }

#ifdef __linux__
    /// Return idle UUIDs only for a complete mask of undivided devices. A partial
    /// mask still allows a memory estimate when all devices have the same capacity.
    std::vector<std::string> unusedDevices(const std::vector<size_t>& listed, size_t& total, bool& of_each)
    {
      of_each = false;
      std::vector<std::string> unused;
      void* const library = dlopen("libnvidia-ml.so.1", RTLD_NOW);
      if (library == nullptr) return unused;
      struct Memory { unsigned long long total, free, used; };
      const auto init = reinterpret_cast<int (*)()>(dlsym(library, "nvmlInit_v2"));
      const auto shutdown = reinterpret_cast<int (*)()>(dlsym(library, "nvmlShutdown"));
      const auto count = reinterpret_cast<int (*)(unsigned int*)>(dlsym(library, "nvmlDeviceGetCount_v2"));
      const auto get = reinterpret_cast<int (*)(unsigned int, void**)>(dlsym(library, "nvmlDeviceGetHandleByIndex_v2"));
      const auto get_memory = reinterpret_cast<int (*)(void*, Memory*)>(dlsym(library, "nvmlDeviceGetMemoryInfo"));
      const auto get_name = reinterpret_cast<int (*)(void*, char*, unsigned int)>(dlsym(library, "nvmlDeviceGetUUID"));
      const auto get_model = reinterpret_cast<int (*)(void*, char*, unsigned int)>(dlsym(library, "nvmlDeviceGetName"));
      const auto get_mig = reinterpret_cast<int (*)(void*, unsigned int*, unsigned int*)>(dlsym(library, "nvmlDeviceGetMigMode"));
      if (init != nullptr && shutdown != nullptr && count != nullptr && get != nullptr && get_memory != nullptr && get_name != nullptr && get_model != nullptr && init() == 0)
      {
        unsigned int devices = 0;
        bool good = count(&devices) == 0 && std::all_of(listed.begin(), listed.end(), [&devices](const size_t n) { return n < devices; });
        total = SIZE_MAX;
        bool alike = true; // all of one model with the same memory
        bool divided = get_mig == nullptr;
        std::string model_of_first;
        for (unsigned int d = 0; good && d < devices; ++d)
        {
          void* device = nullptr;
          Memory memory{};
          char name[96] = "", model[96] = "";
          good = get(d, &device) == 0 && get_memory(device, &memory) == 0 && get_name(device, name, sizeof(name)) == 0
                 && get_model(device, model, sizeof(model)) == 0;
          unsigned int mig = 0, mig_next = 0;
          if (good && !divided)
          {
            const int status = get_mig(device, &mig, &mig_next);
            constexpr int NOT_SUPPORTED = 3; // NVML_ERROR_NOT_SUPPORTED on non-MIG cards
            divided = status == 0 ? mig != 0 : status != NOT_SUPPORTED;
          }
          if (d == 0) model_of_first = model;
          alike = alike && model_of_first == model && (d == 0 || memory.total == total);
          total = std::min<size_t>(total, memory.total);
          if (idle(memory.free, memory.total, 1)) unused.push_back(name);
        }
        if (!good || !canNarrowVisibility(listed, devices, divided)) unused.clear();
        of_each = good && devices > 0 && alike && !divided;
        shutdown();
      }
      dlclose(library);
      return unused;
    }

    /// Whether this process gets @p device before all others that ask here, until it ends. (A name in the abstract namespace of the sockets: no
    /// file, and it goes with the process. NVML does not show a device as used before the other process has its index there.)
    bool takeDevice(const std::string& device)
    {
      sockaddr_un address{};
      address.sun_family = AF_UNIX;
      const std::string name = "verse-" + device;
      if (name.size() >= sizeof(address.sun_path)) return true;
      std::memcpy(address.sun_path + 1, name.data(), name.size());
      const int s = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
      if (s < 0) return true; // (no sockets here: as without others)
      if (bind(s, reinterpret_cast<const sockaddr*>(&address), socklen_t(offsetof(sockaddr_un, sun_path) + 1 + name.size())) == 0) return true; // (stays open)
      const bool taken = errno == EADDRINUSE;
      close(s);
      return !taken;
    }
#endif

    struct CudaDriver : DeviceDriver
    {
      /// Where CUDA_VISIBLE_DEVICES is a list of device numbers. The driver starts all that it sees, 0.3 s each on a machine with eight H200.
      size_t hideUnneeded([[maybe_unused]] const Needed& needed) override
      {
        size_t total = 0;
        bool of_each = false;
#ifdef __linux__
        const char* const visible = std::getenv("CUDA_VISIBLE_DEVICES");
        const std::vector<size_t> listed = visible == nullptr ? std::vector<size_t>() : devicesListed(visible);
        if (listed.empty()) return 0;
        const std::vector<std::string> unused = unusedDevices(listed, total, of_each);
        const size_t enough = unused.empty() ? listed.size() : needed(total);
        if (enough < unused.size())
        {
          std::string names;
          for (const std::string& name : devicesToStart(unused, enough, takeDevice)) names += (names.empty() ? "" : ",") + name;
          setenv("CUDA_VISIBLE_DEVICES", names.c_str(), 1);
        }
#endif
        return of_each ? total : 0;
      }

      std::vector<size_t> totalMemory() override
      {
        int devices = 0; // (this starts the driver, without a context)
        if (cudaGetDeviceCount(&devices) != cudaSuccess) devices = 0;
        static const auto get = reinterpret_cast<PFN_cuDeviceGet_v2000>(driverEntry("cuDeviceGet"));
        static const auto get_total = reinterpret_cast<PFN_cuDeviceTotalMem_v3020>(driverEntry("cuDeviceTotalMem"));
        std::vector<size_t> bytes(size_t(devices), 0);
        for (int d = 0; d < devices && get != nullptr && get_total != nullptr; ++d)
        {
          CUdevice device = 0;
          if (get(&device, d) != CUDA_SUCCESS || get_total(&bytes[d], device) != CUDA_SUCCESS) bytes[d] = 0;
        }
        return bytes;
      }

      bool hasContext(const int d) override
      {
        static const auto get = reinterpret_cast<PFN_cuDeviceGet_v2000>(driverEntry("cuDeviceGet"));
        static const auto get_state = reinterpret_cast<PFN_cuDevicePrimaryCtxGetState_v7000>(driverEntry("cuDevicePrimaryCtxGetState"));
        CUdevice device = 0;
        unsigned int flags = 0;
        int active = 1;
        return get == nullptr || get_state == nullptr || get(&device, d) != CUDA_SUCCESS || get_state(device, &flags, &active) != CUDA_SUCCESS
               || active != 0;
      }

      size_t freeMemory(const int device, size_t& total) override { return FragmentCounter::freeMemory(device, &total); }

      void destroyContext(const int device) override
      {
        // (after a cudaSetDevice() that failed, the reset would be that of another device: the current one of this thread)
        if (!stuck(device) && cudaSetDevice(device) == cudaSuccess) cudaDeviceReset();
      }
    };
  }

  Devices& FragmentCounter::devices()
  {
    static Devices* const devices = new Devices(std::make_shared<CudaDriver>()); // (never destroyed: other threads may still use it at the end)
    return *devices;
  }

  bool FragmentCounter::countsOn(const int device)
  {
    int optin = 0;
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) == cudaSuccess) return Plan::openSearch(size_t(optin));
    cudaGetLastError();
    return true; // (unknown: its set-up tells)
  }

  size_t FragmentCounter::speed(const int device)
  {
    int sms = 0, khz = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess
        || cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, device) != cudaSuccess)
    {
      cudaGetLastError();
      return 0;
    }
    return size_t(sms) * size_t(khz / 1000);
  }

  size_t FragmentCounter::freeMemory(const int device, size_t* const total)
  {
    size_t free = 0, all = 0;
    if (stuck(device) || cudaSetDevice(device) != cudaSuccess || cudaMemGetInfo(&free, &all) != cudaSuccess)
    {
      cudaGetLastError(); // (not to be reported by a later check of this thread)
      return 0;
    }
    if (total != nullptr) *total = all;
    return free;
  }

  FragmentCounter::FragmentCounter(int device, const Fragment* fragments, size_t num_fragments, const float* bucket_min_mz,
                                   size_t num_buckets, size_t bucket_size, size_t num_peptides) :
    impl_(new Impl)
  {
    if (bucket_size == 0 || bucket_size > 65535 || num_buckets >= UINT32_MAX || num_peptides >= UINT32_MAX || num_fragments == 0)
    {
      throw std::runtime_error("The fragment index does not fit the GPU search.");
    }
    impl_->device = device;
    try
    {
      impl_->select();
      check(cudaFuncSetAttribute(countKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, COUNTER_BYTES), "shared memory");
      impl_->reserve();

      Index& index = impl_->index;
      index.num_fragments = num_fragments;
      index.num_buckets = uint32_t(num_buckets);
      index.bucket_size = uint32_t(bucket_size);
      index.num_tiles = uint32_t((num_peptides + TILE - 1) >> TILE_BITS);
      impl_->upload(impl_->fragments.need(num_fragments), fragments, num_fragments * sizeof(Fragment));
      impl_->upload(impl_->bucket_min_mz.need(num_buckets), bucket_min_mz, num_buckets * sizeof(float));
      index.fragments = impl_->fragments.data;
      index.bucket_min_mz = impl_->bucket_min_mz.data;
      const size_t table = num_buckets * (size_t(index.num_tiles) + 1);
      uint16_t* tile_start = impl_->tile_start.need(table);
      index.tile_start = tile_start;
      tileStartKernel<<<blocksFor(table, 256), 256>>>(index, tile_start);
      waitFor(nullptr, "tile table");
    }
    catch (...)
    {
      if (!waitForIdle()) (void)impl_.release();
      throw;
    }
  }

  FragmentCounter::~FragmentCounter()
  {
    if (!waitForIdle()) (void)impl_.release(); // an outstanding transfer may still access its buffers
  }

  bool FragmentCounter::waitForIdle() noexcept
  {
    return confirmCudaIdle(impl_->device, [&]()
    {
      waitFor(nullptr, "drain legacy CUDA search");
      if (impl_->beside != nullptr) waitFor(impl_->beside, "drain legacy CUDA scoring uploads");
    });
  }

  void FragmentCounter::count(const std::vector<Query>& queries, const std::vector<MzWindow>& windows, uint32_t top_n, uint32_t min_count,
                              std::vector<Candidate>& candidates, size_t failing, Scoring* scoring)
  try
  {
    if (scoring != nullptr) scoring->scored = false;
    candidates.clear();
    const auto none = [&]() { candidates.assign(queries.size() * top_n, Candidate{0, 0}); };
    if (queries.empty() || windows.empty() || top_n == 0) return none();
    if (queries.size() > MAX_QUERIES) throw std::runtime_error("Too many queries in one GPU batch.");
    min_count = std::max(min_count, 1u);
    if (min_count >= BINS - 1) throw std::runtime_error("fragment:min_matched_ions is too large for the GPU search.");
    Impl& d = *impl_;
    d.select();

    d.host_jobs.clear();
    for (uint32_t q = 0; q < queries.size(); ++q)
    {
      if (queries[q].first >= queries[q].last || queries[q].window_begin >= queries[q].window_end) continue;
      for (uint32_t t = queries[q].first >> TILE_BITS; t <= (queries[q].last - 1) >> TILE_BITS; ++t) d.host_jobs.push_back({q, t});
    }
    if (d.host_jobs.empty()) return none();
    const bool to_score = scoring != nullptr && d.scoringFits(*scoring, top_n); // (while the device is idle: a buffer that grows frees its old block)
    const size_t num_jobs = d.host_jobs.size();
    const uint32_t num_queries = uint32_t(queries.size());
    const uint32_t num_windows = uint32_t(windows.size());

    d.upload(d.jobs.need(num_jobs), d.host_jobs.data(), num_jobs * sizeof(Job), nullptr, failing != 0);
    d.upload(d.queries.need(num_queries), queries.data(), num_queries * sizeof(Query));
    d.upload(d.windows.need(num_windows), windows.data(), num_windows * sizeof(MzWindow));

    uint32_t* visit_start = d.visit_start.need(size_t(num_windows) + 1);
    countVisitsKernel<<<blocksFor(size_t(num_windows) + 1, 256), 256>>>(d.index, d.windows.data, num_windows, visit_start);
    // their sum, then their starts (the last one: the sum); CUB in the memory of the batches before
    const thrust::transform_iterator<Widen, const uint32_t*, uint64_t> visits_of(visit_start, Widen{});
    size_t bytes = 0;
    check(cub::DeviceReduce::Sum(nullptr, bytes, visits_of, d.sizes.data + 2, num_windows), "bucket lookup");
    check(cub::DeviceReduce::Sum(d.temp.need(bytes), bytes, visits_of, d.sizes.data + 2, num_windows), "bucket lookup");
    unsigned long long num_visits = 0;
    waitFor(nullptr, "bucket lookup");
    check(cudaMemcpy(&num_visits, d.sizes.data + 2, sizeof(num_visits), cudaMemcpyDeviceToHost), "bucket lookup");
    if (num_visits > UINT32_MAX - BLOCK) throw std::runtime_error("Too many bucket visits in one GPU batch.");
    check(cub::DeviceScan::ExclusiveSum(nullptr, bytes, visit_start, visit_start, num_windows + 1), "bucket lookup");
    check(cub::DeviceScan::ExclusiveSum(d.temp.need(bytes), bytes, visit_start, visit_start, num_windows + 1), "bucket lookup");
    if (num_visits > d.visits.capacity) waitFor(nullptr, "bucket lookup"); // (to grow, it frees its old block: PeptideCounter::Impl::grow())
    d.visits.need(num_visits);
    fillVisitsKernel<<<blocksFor(num_windows, 256), 256>>>(d.index, d.windows.data, num_windows, visit_start, d.visits.data);

    // A job emits fewer than top_n candidates above the cut and at most top_n at it. Only with the cut in the last bin (counts
    // of 255 and more) it can emit more; the check below covers that.
    const size_t capacity = num_jobs * 2 * top_n + size_t(4) * TILE;
    d.prepare(num_queries, capacity, top_n);
    countKernel<<<uint32_t(num_jobs), BLOCK, COUNTER_BYTES>>>(d.index, d.jobs.data, d.queries.data, visit_start, d.visits.data, top_n, min_count,
                                              d.histograms.data, d.keys.data, d.sizes.data, uint32_t(capacity));
    if (to_score) d.uploadScoring(*scoring);
    d.finish(num_queries, capacity, top_n, min_count);
    if (to_score)
    {
      d.score(*scoring, top_n);
      return;
    }
    waitFor(nullptr, "gather");
    candidates.resize(size_t(num_queries) * top_n);
    check(cudaMemcpy(candidates.data(), d.out.data, candidates.size() * sizeof(Candidate), cudaMemcpyDeviceToHost), "download");
  }
  catch (...)
  {
    // Drain on the submitting thread, including builds that use a per-thread default stream.
    (void)waitForIdle();
    throw;
  }

  bool FragmentCounter::holdsPeptides() const { return impl_->data.peptides != nullptr; }

  bool FragmentCounter::holdPeptides(const Peptide* peptides, size_t num_peptides, const std::vector<char>& residues,
                                     const std::vector<uint32_t>& protein_start, const PeptideModel& model, const ResidueWeights& weights)
  try
  {
    Impl& d = *impl_;
    d.select();
    if (freeMemory(d.device) < closedSearchMemory(num_peptides, residues.size() + protein_start.size() * sizeof(uint32_t), MEMORY_RESERVE)) return false;
    try
    {
      d.upload(d.peptides.need(num_peptides), peptides, num_peptides * sizeof(Peptide));
      d.upload(d.residues.need(residues.size() + 8), residues.data(), residues.size());
      d.upload(d.protein_start.need(protein_start.size()), protein_start.data(), protein_start.size() * sizeof(uint32_t));
      d.upload(d.model.need(1), &model, sizeof(model));
      d.upload(d.weights.need(1), &weights, sizeof(weights));
    }
    catch (const OutOfMemory&) // (another process took it)
    {
      if (!waitForIdle()) throw;
      d.residues.release();
      d.peptides.release();
      return false;
    }
    check(cudaStreamCreateWithFlags(&d.beside, cudaStreamNonBlocking), "stream");
    PeptideData data{};
    data.peptides = d.peptides.data;
    data.residues = d.residues.data;
    data.protein_start = d.protein_start.data;
    data.model = d.model.data;
    check(cudaMemset(d.sizes.data, 0, sizeof(unsigned long long)), "memset"); // (counts the peptides that do not fit: the CPU scores those)
    decodeKernel<<<blocksFor(num_peptides, 256), 256>>>(data, d.peptides.data, num_peptides, d.sizes.data);
    check(cudaGetLastError(), "modification decoding");
    waitFor(nullptr, "modification decoding");
    d.data = data;
    return true;
  }
  catch (...)
  {
    (void)waitForIdle();
    throw;
  }

  size_t FragmentCounter::requiredMemory(size_t num_fragments, size_t num_buckets, size_t num_peptides)
  {
    return openSearchMemory(num_fragments, num_buckets, num_peptides, TILE_BITS);
  }

  struct PeptideCounter::Impl : Device
  {
    PeptideData data{};
    Buffer<Peptide> peptides;
    Buffer<char> residues;
    Buffer<uint32_t> protein_start;
    Buffer<PeptideModel> model;
    Buffer<ResidueWeights> weights;
    /// How the last attempt of a batch failed (the retry of upload() acts on it)
    enum class Failure { NONE, INDEX, MEMORY, KEYS, OTHER };
    /// A batch: its queries and the middles of their windows one after the other in pinned memory (stage()), and its jobs, copied
    /// to the device in one go each, the jobs behind the rest; and what its counting and selection use, apart from the
    /// other slot's
    struct Slot
    {
      Buffer<char, true> host, jobs;
      Buffer<char> device;
      size_t masses_at = 0, jobs_at = 0;           ///< byte offsets (the queries at 0)
      size_t index_at = 0, lists_at = 0;           ///< likewise of the index jobs and of the window lists, behind the jobs
      size_t query_places_at = 0, key_start_at = 0, jobs_bytes = 0; ///< of the places of the keys behind those, and the end
      std::vector<WindowList> lists;               ///< of the counting kernel's queries (listWindows())
      size_t num_sorted = 0;                       ///< their windows
      Buffer<float> bounds;                        ///< the lower bounds of those, sorted, then the upper ones (mergeKernel)
      size_t num_jobs = 0;                         ///< of the counting kernel (pairs jobs)
      size_t num_index_jobs = 0;                   ///< of the index kernel
      size_t capacity = 0;
      uint32_t num_queries = 0, max_windows = 0, top_n = 0, min_count = 0;
      WindowTolerance tolerance;                   ///< stage()
      Failure failure = Failure::NONE;
      std::string failed;                          ///< what failed (for the log of a retry)
      Buffer<uint32_t> key_count;                ///< KeyPlaces::count
      Buffer<uint64_t> keys;
      Buffer<Candidate> out;
      Buffer<Candidate, true> candidates;        ///< pinned, downloaded from out
      Buffer<uint32_t> error;                    ///< of the counting kernels (IndexError)
      Buffer<uint32_t, true> host_error;         ///< pinned, downloaded from it
      // The scoring of the candidates (stageScoring()): what is uploaded for it, and its results
      Buffer<char, true> scoring_host;
      Buffer<char> scoring_device;
      size_t num_spectra = 0;                    ///< 0: not scored
      size_t spectra_at = 0, ranks_at = 0, mz_at = 0, intensity_at = 0, scoring_bytes = 0; ///< byte offsets (the model at 0)
      Buffer<SpectrumScores> scores;
      Buffer<SpectrumScores, true> host_scores;
      Buffer<RankedCandidate> ranked;
      Buffer<RankedCandidate, true> host_ranked;
      bool give_every = false;                   ///< of these candidates, the scores as well:
      Buffer<CandidateScore> every;
      Buffer<CandidateScore, true> host_every;
      bool scored = false;                       ///< launch() did it
      cudaStream_t stream = nullptr;           ///< upload and counting; does not wait for the default stream
      /// Its selections, of a higher priority than the counting: their blocks go ahead of those of the batches counted beside them
      cudaStream_t selection = nullptr;
      cudaEvent_t counted = nullptr;
      /// The pairs jobs [0, num_dense) are those of the queries with more windows than the shared memory holds (the DENSE
      /// kernel). Of the others, the next num_large are those of the spectra with the most windows, counted in a launch of
      /// their own (0: one launch); the rest have up to small_windows windows
      size_t num_dense = 0, num_large = 0;
      uint32_t small_windows = 0;
      std::vector<PeptideJob> host_jobs;         ///< (these four: scratch of makeJobs())
      std::vector<IndexJob> index_jobs, sorted_index_jobs;
      std::vector<uint32_t> job_at;
      std::vector<uint32_t> query_places, key_start; ///< selectKernel(), KeyPlaces::start
    };
    Slot slots[2 * MAX_LANES];
    uint32_t lanes = 1;
    /// One launch() at a time per device (the shared memory of a kernel is set before its launch), of all counters
    static inline std::mutex launching[64];
    std::mutex counting;                     ///< stats, index_failures and index_batches
    ModPath path = ModPath::SLOTS;
    /// The most windows of a launch at which the device keeps b blocks of the counting kernel per SM resident (-1: none)
    long most_windows[5] = {-1, -1, -1, -1, -1};
    size_t window_limit = 0; ///< Plan::sharedWindows(); queries with more are counted by the DENSE kernel
    /// Blocks of the counting kernel launched with b of them per SM resident (Plan::residentBlocks()), [5]: of the DENSE kernel (launch())
    size_t counted_blocks[6] = {};

    const Peptide* host_peptides = nullptr; ///< the caller's (for the build and for an upload after the constructor: setPeptides())
    size_t num_peptides = 0;             ///< at most so many while made is set
    std::function<size_t(size_t)> made;  ///< IndexRequest::made, until all peptides are there

    /// The fragment index, as the build allocated it
    struct DeviceIndex
    {
      IndexView view{};
      Buffer<uint16_t> bin_start;
      Buffer<uint32_t> group_start, slice_count;
      Buffer<uint32_t*> entry_table;
      std::vector<std::unique_ptr<Buffer<uint32_t>>> chunks; ///< the entries of each chunk of slices
      std::vector<uint32_t> counts;      ///< entries per slice
      std::vector<uint32_t*> entries;    ///< entry_table on the host
      size_t num_entries = 0;
    };
    std::unique_ptr<DeviceIndex> index;  ///< nullptr: none
    std::atomic<size_t> indexed {0};     ///< its fragments, for other threads: 0 before the index is freed
    std::string index_state;             ///< indexState()
    size_t keep_free = 0;                ///< IndexRequest::keep_free
    size_t max_keys = UINT32_MAX;        ///< IndexRequest::max_keys
    enum IndexEnd { NO_INDEX, BUILT, DROPPED, GIVEN_UP };
    IndexEnd index_end = NO_INDEX;       ///< BUILT, then DROPPED or GIVEN_UP
    bool pairs_only = false;             ///< setTolerance(): the windows of this query can span 64 bins (resident records)
    std::atomic<size_t> index_failures {0};           ///< in a row
    size_t index_fault_every = 0;        ///< IndexRequest::fault n (test)
    bool memory_fault = false;           ///< IndexRequest::fault "memory" (test): no batch on the index gets memory
    bool hang_fault = false;             ///< IndexRequest::fault "hang" (test): the batches do not end in time
    bool room_fault = false;             ///< IndexRequest::fault "room" (test): the entries do not fit beside records put in their place
    bool score_fault = false;            ///< IndexRequest::fault "score" (test): no batch gets memory for its scoring
    bool upload_fault = false;           ///< IndexRequest::fault "upload" (test): the records cannot be uploaded once the index is dropped
    bool records_uploaded = false;       ///< the index build left all peptide records in peptides (not decoded yet), or uploadRecords() did
    bool decoded = false;                ///< the peptide records are on the device with their modifications decoded, as the scoring needs them
    size_t num_undecoded = 0;            ///< of them, those with SLOT_PATH
    size_t index_batches = 0;            ///< finished with index jobs
    cudaFuncAttributes index_attributes = {}; ///< of indexKernel, as compiled for the device
    struct IndexStats
    {
      size_t batches = 0, index_jobs = 0, pairs_jobs = 0, retry_jobs = 0; ///< first attempts, but retry_jobs
      size_t retries_pairs = 0, retries_index = 0, failures_index = 0, failures_other = 0;
    } stats;

    ~Impl()
    {
      if (stuck(device)) return;
      for (Slot& s : slots)
      {
        if (s.counted != nullptr) cudaEventDestroy(s.counted);
        for (cudaStream_t stream : {s.stream, s.selection}) if (stream != nullptr) cudaStreamDestroy(stream);
      }
    }

    /// Confirm completion on every stream before the counter or any of its buffers can be reused.
    bool drain() const noexcept
    {
      return confirmCudaIdle(device, [&]()
      {
        for (const Slot& s : slots)
        {
          for (cudaStream_t stream : {s.stream, s.selection})
          {
            if (stream != nullptr) waitFor(stream, "drain");
          }
        }
      });
    }

    /// Room for @p n elements in @p buffer of a slot. To grow, it frees its old block, and cudaFree() can wait for the batches of
    /// the other slots, without a time limit: they end first. Throws if they do not.
    template <typename T, bool HOST>
    T* grow(Buffer<T, HOST>& buffer, const size_t n) const
    {
      if (buffer.data != nullptr && n > buffer.capacity)
      {
        if (!drain()) throw std::runtime_error("CUDA: cannot confirm that the GPU has finished using its buffers");
        select();
      }
      return buffer.need(n);
    }

    /// The counting kernel of path, for launches with up to @p bytes of dynamic shared memory
    PeptideKernel kernelFor(size_t bytes, bool dense = false) const
    {
      const PeptideKernel kernel = dense ? peptideKernelFor<true>(path) : peptideKernelFor<false>(path);
      check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)), "shared memory");
      return kernel;
    }

    /// Sets most_windows for the counting kernel of path (after uploadRecords())
    void findOccupancyEdges()
    {
      const std::lock_guard<std::mutex> one(launching[device % 64]); // (it sets the shared memory of the kernel)
      const PeptideKernel kernel = kernelFor(Plan::peptideSharedBytes(data.words, uint32_t(window_limit)));
      const auto blocks = [&](long windows)
      {
        int n = 0;
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kernel, PEPTIDE_BLOCK, Plan::peptideSharedBytes(data.words, uint32_t(windows))), "occupancy");
        return n;
      };
      Plan::occupancyEdges(blocks, window_limit, most_windows);
    }

    /// The jobs of @p s in the order of their launches (Plan::splitJobs())
    void splitJobs(Slot& s)
    {
      const ElectronQuery* queries = reinterpret_cast<const ElectronQuery*>(s.host.data);
      const Plan::Launches launches = Plan::splitJobs(s.host_jobs, [queries](const PeptideJob& job) { return queries[job.query].window_end - queries[job.query].window_begin; },
                                                      s.max_windows, window_limit, most_windows);
      s.num_dense = launches.num_dense;
      s.num_large = launches.num_large;
      s.max_windows = launches.max_windows;
      s.small_windows = launches.small_windows;
    }

    /// Waits until all peptides are there
    void awaitPeptides()
    {
      if (made) num_peptides = made(SIZE_MAX);
      made = nullptr;
    }

    /// The peptide records on the device for the counting kernel, their modifications decoded
    void uploadRecords()
    {
      awaitPeptides();
      if (upload_fault) throw OutOfMemory("injected failure");
      if (!records_uploaded) upload(peptides.need(num_peptides), host_peptides, num_peptides * sizeof(Peptide));
      records_uploaded = true;
      data.peptides = peptides.data;
      Buffer<unsigned long long> slot_path;
      unsigned long long undecoded = 0;
      try
      {
        check(cudaMemset(slot_path.need(1), 0, sizeof(unsigned long long)), "memset");
        decodeKernel<<<blocksFor(num_peptides, 256), 256>>>(data, peptides.data, num_peptides, slot_path.data);
        check(cudaGetLastError(), "modification decoding");
        waitFor(nullptr, "modification decoding");
        check(cudaMemcpy(&undecoded, slot_path.data, sizeof(undecoded), cudaMemcpyDeviceToHost), "modification decoding");
      }
      catch (...)
      {
        confirmCudaIdle(device, [&]() { waitFor(nullptr, "drain modification decoding"); });
        throw;
      }
      path = Plan::modPath(undecoded, num_peptides);
      num_undecoded = undecoded;
      decoded = true;
    }

    static size_t freeMemory()
    {
      size_t free = 0, total = 0;
      check(cudaMemGetInfo(&free, &total), "free memory");
      return free;
    }

    /// Streamed records: the index alone on the device, without the peptide records
    bool streamed() const { return index && data.peptides == nullptr; }

    /// Streamed records: frees the index and uploads the peptide records; the counting kernel counts from here on. The device must be
    /// idle.
    void dropIndex(const std::string& why)
    {
      indexed = 0;
      index.reset();
      index_end = DROPPED;
      logMessage(format("GPU fragment index dropped: %s; the counting kernel generates the fragments of every peptide from here on",
                   why.c_str()));
      uploadRecords();
      findOccupancyEdges();
    }

    /// Resident records: frees the index; the counting kernel counts from here on. The device must be idle.
    void giveUpIndex(const std::string& why)
    {
      indexed = 0;
      index.reset();
      index_end = GIVEN_UP;
      logMessage(format("GPU fragment index given up: %s; the counting kernel generates the fragments of every peptide from here on",
                   why.c_str()));
    }

    /// indexKernel on one job (the first indexed slice, one window at min_mz, top_n 1) before a run depends on the index:
    /// throws if its launch, its run or its error word fails
    void smokeTest() const
    {
      const IndexView& v = index->view;
      const uint32_t peptides = uint32_t(std::min<size_t>(SLICE, num_peptides - (size_t(v.first_slice) << SLICE_BITS)));
      const IndexJob job{0, v.first_slice, peptides << 16, 0};
      const uint32_t key_start[2] = {0, SLICE};
      PeptideCounter::ElectronQuery query{};
      query.first = v.first_slice << SLICE_BITS;
      query.last = query.first + peptides;
      query.window_end = 1;
      Buffer<IndexJob> jobs;
      Buffer<PeptideCounter::ElectronQuery> queries;
      Buffer<float> window;
      Buffer<uint32_t> start, count, error;
      Buffer<uint64_t> keys;
      uint32_t errors = 0;
      try
      {
        check(cudaMemcpy(jobs.need(1), &job, sizeof(job), cudaMemcpyHostToDevice), "smoke test");
        check(cudaMemcpy(queries.need(1), &query, sizeof(query), cudaMemcpyHostToDevice), "smoke test");
        check(cudaMemcpy(window.need(1), &v.min_mz, sizeof(float), cudaMemcpyHostToDevice), "smoke test");
        check(cudaMemcpy(start.need(2), key_start, sizeof(key_start), cudaMemcpyHostToDevice), "smoke test");
        check(cudaMemset(count.need(1), 0, sizeof(uint32_t)), "smoke test");
        check(cudaMemset(error.need(1), 0, sizeof(uint32_t)), "smoke test");
        indexKernel<<<1, PEPTIDE_BLOCK>>>(v, jobs.data, queries.data, window.data, WindowTolerance{}, 1, 1,
                                          KeyPlaces{start.data, count.data, keys.need(SLICE), error.data});
        check(cudaGetLastError(), "index kernel launch");
        waitFor(nullptr, "index kernel");
        check(cudaMemcpy(&errors, error.data, sizeof(errors), cudaMemcpyDeviceToHost), "smoke test");
      }
      catch (...)
      {
        confirmCudaIdle(device, [&]() { waitFor(nullptr, "drain index smoke test"); });
        throw;
      }
      if (errors != 0) throw std::runtime_error(format("error bits %u", errors));
    }

    /// The fragment index of the peptides where @p request, @p model and the device suit one, with index_state for the log.
    /// False if the records are not to be uploaded now (streamed records).
    bool buildIndex(const PeptideModel& model, const IndexRequest& request)
    {
      const std::string fallback = "; the counting kernel generates the fragments of every peptide.";
      const auto unused = [&](const std::string& why)
      {
        index_state = "GPU fragment index not used: " + why + fallback;
        return true;
      };
      const auto freed = [&](const std::string& why)
      {
        if (stuck(device)) throw std::runtime_error(why); // (no counter: the caller indexes the fragments on the CPU)
        index.reset();
        cudaGetLastError();
        index_state = "GPU fragment index freed: " + why + fallback;
        return true;
      };
      const auto bits = [](float mz)
      {
        uint32_t b;
        std::memcpy(&b, &mz, sizeof(b));
        return b;
      };
      if (!request.unsuited.empty()) return unused(request.unsuited);
      IndexView v{};
      v.min_mz = model.min_mz;
      v.max_mz = model.max_mz;
      v.bin0 = bits(model.min_mz) >> MZ_SHIFT;
      v.num_bins = (bits(model.max_mz) >> MZ_SHIFT) - v.bin0 + 1;
      v.num_groups = (v.num_bins + GROUP) / GROUP; // (with bin num_bins)
      v.bin_row = v.num_groups * GROUP;
      if (v.num_groups > MAX_GROUPS)
      {
        return unused(format("the fragment m/z range %g to %g has %u bins, more than the %u the build scans", model.min_mz, model.max_mz,
                             v.num_bins, MAX_GROUPS * GROUP - 1));
      }
      v.first_slice = 0;
      v.last_slice = uint32_t(chunksOf(num_peptides, SLICE));

      // The module with the build kernels, loaded (and compiled by the driver from the PTX) before the build. A failure of
      // the index's kernels (e.g. of their JIT, which lazy loading leaves to their first use) leaves the counting kernel.
      uint32_t range_groups = v.num_groups; // the groups per launch of the build kernels
      try
      {
        cudaFuncAttributes count_attributes{}, fill_attributes{};
        check(cudaFuncGetAttributes(&count_attributes, binCountKernel), "kernel attributes");
        check(cudaFuncGetAttributes(&fill_attributes, binFillKernel), "kernel attributes");
        check(cudaFuncGetAttributes(&index_attributes, indexKernel), "kernel attributes");
        int optin = 0;
        check(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device), "device attributes");
        const size_t static_bytes = std::max(count_attributes.sharedSizeBytes, fill_attributes.sharedSizeBytes);
        // All groups at once take up to 133 kB of shared memory per block; a consumer card has 99 kB and builds in two ranges
        const size_t room = size_t(optin) > static_bytes ? (size_t(optin) - static_bytes) / GROUP_SHARED : 0;
        if (room == 0) return unused(format("the build needs more shared memory per block than the %d B of the device", optin));
        range_groups = uint32_t(std::min<size_t>(range_groups, room));
        if (request.fault == "shared") range_groups = v.num_groups / 3 + 1;
        const size_t shared_bytes = range_groups * GROUP_SHARED;
        check(cudaFuncSetAttribute(binCountKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(shared_bytes)), "shared memory");
        check(cudaFuncSetAttribute(binFillKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(shared_bytes)), "shared memory");
        if (request.fault == "load") throw std::runtime_error("injected failure");
      }
      catch (const std::exception& e)
      {
        cudaGetLastError();
        return unused(std::string("kernel load: ") + e.what());
      }

      std::string again; // (for the log)
      if (range_groups < v.num_groups) again = format(" Built in %u ranges of m/z bins.", (v.num_groups + range_groups - 1) / range_groups);
      try
      {
        // The records go straight to their place where they fit beside the index, for which 4/5 of the most fragments is assumed (many
        // are outside the m/z range); if that was too few, once more with the records through buffers
        const size_t fragments = request.streamed ? SIZE_MAX : request.most_fragments / 5 * 4;
        room_fault = request.fault == "room";
        try { buildSlices(v, range_groups, fragments); }
        catch (const IndexAbort& abort)
        {
          // Stream cleanup can quarantine the device during the memory abort.
          if (stuck(device) || abort.kind != "memory" || peptides.data == nullptr) throw;
          index.reset();
          peptides.release();
          again += " Built a second time, with the records through buffers: " + abort.detail + ".";
          buildSlices(v, range_groups, SIZE_MAX);
        }
        if (stuck(device)) throw std::runtime_error("CUDA: cannot confirm completion of the index build");
      }
      catch (const IndexAbort& abort)
      {
        return freed(abort.kind + ": " + abort.detail);
      }
      catch (const std::exception& e)
      {
        return freed(std::string("build kernel: ") + e.what());
      }
      size_t free_after = 0;
      try
      {
        if (request.fault == "smoke") throw std::runtime_error("injected failure");
        smokeTest();
        free_after = freeMemory();
      }
      catch (const std::exception& e)
      {
        return freed(std::string("smoke test: ") + e.what());
      }

      // Resident records: the peptide records stay on the device beside the index, for the counting kernel. Streamed records:
      // only the index.
      const size_t records = num_peptides * sizeof(Peptide);
      std::string resident = "yes";
      const bool fits = records_uploaded || free_after >= records + keep_free;
      if (!fits)
      {
        resident = format("no (%.1f GiB free, the records need %.1f GiB beside the %.1f GiB to keep)", gib(free_after), gib(records),
                          gib(keep_free));
      }
      else if (request.streamed)
      {
        resident = "no (asked for)";
      }
      index_end = BUILT;
      const DeviceIndex& x = *index;
      const uint32_t num_slices = x.view.last_slice;
      indexed = x.num_entries;
      const size_t bytes = x.num_entries * sizeof(uint32_t) + size_t(num_slices) * (v.bin_row * sizeof(uint16_t) + v.num_groups * sizeof(uint32_t));
      index_state = format("GPU fragment index: %u slices of %u peptides, %zu fragments, %.2f GiB, %.1f GiB free after the build; peptide "
                           "records on the device: ", num_slices, SLICE, x.num_entries, gib(bytes), gib(free_after))
                    + resident + "." + again;
      return fits && !request.streamed;
    }

    /// The build of the slices [v.first_slice, v.last_slice) into index, in chunks of CHUNK_SLICES: the records of a chunk
    /// are streamed into one of two device buffers by a staging thread while the passes run on the other one. With peptides that
    /// are still being made, for as many slices as they can fill, if the records go straight to their place; the last slices may
    /// remain empty and are left out then. Throws IndexAbort or std::runtime_error (the caller frees the index).
    void buildSlices(IndexView v, const uint32_t range_groups, const size_t fragments)
    {
      v.last_slice = std::min(v.last_slice, uint32_t(chunksOf(num_peptides, SLICE)));
      const uint32_t first = v.first_slice, n = v.last_slice - first;
      uint32_t last = v.last_slice;
      const size_t first_peptide = size_t(first) << SLICE_BITS;
      const size_t end_peptide = std::min(num_peptides, size_t(last) << SLICE_BITS);
      const size_t chunk_peptides = std::min(size_t(CHUNK_SLICES) << SLICE_BITS, end_peptide - first_peptide);
      const size_t num_chunks = chunksOf(n, CHUNK_SLICES);
      const size_t meta = size_t(n) * (size_t(v.bin_row) * sizeof(uint16_t) + size_t(v.num_groups) * sizeof(uint32_t) + sizeof(uint32_t)
                                       + sizeof(uint32_t*));
      const size_t buffers = 2 * chunk_peptides * sizeof(Peptide);
      const size_t free0 = freeMemory();
      // The records straight to their place, or through two buffers
      const size_t all_records = num_peptides * sizeof(Peptide);
      const bool in_place = n == chunksOf(num_peptides, SLICE) && Plan::recordsInPlace(free0, meta + buffers, all_records, keep_free, fragments);
      if (made && !in_place) // (short of memory: with the numbers of the peptides that there are)
      {
        awaitPeptides();
        return buildSlices(v, range_groups, fragments);
      }
      if (meta + buffers + keep_free > free0)
      {
        throw IndexAbort{"memory", format("%.2f GiB of offsets and %.2f GiB of record buffers, %.1f GiB free, %.1f GiB to keep", gib(meta),
                                          gib(buffers), gib(free0), gib(keep_free))};
      }
      const auto allocate = [](auto& buffer, size_t count, const char* what)
      {
        try { return buffer.need(std::max<size_t>(count, 1)); }
        catch (const std::exception& e) { throw IndexAbort{"memory", std::string(what) + ": " + e.what()}; }
      };
      index = std::make_unique<DeviceIndex>();
      DeviceIndex& x = *index;
      v.bin_start = allocate(x.bin_start, size_t(n) * v.bin_row, "bin starts");
      v.group_start = allocate(x.group_start, size_t(n) * v.num_groups, "group starts");
      v.entries = allocate(x.entry_table, n, "entry table");
      v.bin_base = size_t(first) * v.bin_row;
      v.group_base = size_t(first) * v.num_groups;
      allocate(x.slice_count, n, "entry counts");
      x.view = v;
      x.counts.assign(n, 0);
      x.entries.assign(n, nullptr);
      Buffer<uint4> records[2];
      if (in_place) allocate(peptides, num_peptides, "records");
      else for (Buffer<uint4>& r : records) allocate(r, chunk_peptides, "record buffers");
      const auto recordsOf = [&](size_t chunk)
      {
        return in_place ? reinterpret_cast<uint4*>(peptides.data + ((first + chunk * CHUNK_SLICES) << SLICE_BITS)) : records[chunk % 2].data;
      };
      Buffer<uint32_t> error;
      allocate(error, 1, "error word");
      constexpr size_t PIECE = size_t(16) << 20; // of the staging thread's copies through pinned memory (to pin 128 MB takes 70 ms)
      Buffer<char, true> staging;
      allocate(staging, 2 * PIECE, "pinned staging");
      Buffer<uint32_t, true> host_counts; // of a chunk, and the error word behind them
      allocate(host_counts, CHUNK_SLICES + 1, "pinned counts");
      Buffer<uint32_t*, true> host_table;
      allocate(host_table, CHUNK_SLICES, "pinned entry table");

      struct Streams
      {
        int device;
        cudaStream_t copy = nullptr, build = nullptr;
        std::vector<cudaEvent_t> events;
        ~Streams() // (before the buffers of their copies and kernels are freed, also after an abort)
        {
          if (!confirmCudaIdle(device, [&]()
          {
            for (cudaStream_t s : {copy, build}) if (s != nullptr) waitFor(s, "drain index build");
          })) return;
          for (cudaEvent_t e : events) if (e != nullptr) cudaEventDestroy(e);
          for (cudaStream_t s : {copy, build}) if (s != nullptr) cudaStreamDestroy(s);
        }
        cudaEvent_t event()
        {
          cudaEvent_t e = nullptr;
          check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event");
          events.push_back(e);
          return e;
        }
      } streams {device};
      check(cudaStreamCreateWithFlags(&streams.copy, cudaStreamNonBlocking), "stream");
      check(cudaStreamCreateWithFlags(&streams.build, cudaStreamNonBlocking), "stream");
      const cudaStream_t copy = streams.copy, build = streams.build;
      cudaEvent_t copied[2], filled[2];
      for (int k = 0; k < 2; ++k)
      {
        copied[k] = streams.event();
        filled[k] = streams.event();
      }
      check(cudaMemsetAsync(error.data, 0, sizeof(uint32_t), build), "memset");

      // The staging thread: chunk j to records[j % 2] once pass 2 of chunk j - 2 is queued (the copy waits for it on the
      // device), through two pinned pieces. Declared last: destroyed (joined) before the buffers it uses.
      struct Stager
      {
        std::mutex mutex;
        std::condition_variable changed;
        size_t staged = 0, filled = 0; ///< chunks whose copy, and whose pass 2, is queued
        size_t all = SIZE_MAX;         ///< the number of all peptides once it is known to be less than num_peptides
        bool stop = false;
        std::exception_ptr error;
        std::thread thread;
        ~Stager()
        {
          {
            const std::lock_guard<std::mutex> lock(mutex);
            stop = true;
          }
          changed.notify_all();
          if (thread.joinable()) thread.join();
        }
      } stager;
#ifdef _OPENMP
      const int threads = made ? std::min(omp_get_max_threads(), 16) : omp_get_max_threads(); // (the others are making the peptides)
#endif
      stager.thread = std::thread([&]()
      {
        try
        {
          select();
#ifdef _OPENMP
          const int team = threads; // (MSVC does not capture what only a directive names)
#endif
          size_t piece = 0;
          std::unique_ptr<const Mark> pieces[2]; // behind the copy of the piece in each half of staging
          for (size_t j = 0; j < num_chunks; ++j)
          {
            {
              std::unique_lock<std::mutex> lock(stager.mutex);
              stager.changed.wait(lock, [&]() { return stager.stop || stager.filled + 2 > j; });
              if (stager.stop) return;
            }
            if (j >= 2) check(cudaStreamWaitEvent(copy, filled[j % 2], 0), "event");
            const size_t begin = size_t(first + j * CHUNK_SLICES) << SLICE_BITS;
            size_t bytes = (std::min(end_peptide, begin + (size_t(CHUNK_SLICES) << SLICE_BITS)) - begin) * sizeof(Peptide);
            size_t all = SIZE_MAX;
            const char* from = reinterpret_cast<const char*>(host_peptides + begin);
            char* to = reinterpret_cast<char*>(recordsOf(j));
            for (size_t done = 0; done < bytes; done += PIECE, ++piece)
            {
              if (made)
              {
                all = made(begin + std::min(bytes, done + PIECE) / sizeof(Peptide));
                bytes = std::min(bytes, (std::max(all, begin) - begin) * sizeof(Peptide));
                if (done >= bytes) break;
              }
              const size_t size = std::min(PIECE, bytes - done);
              char* pinned = staging.data + (piece % 2) * PIECE;
              if (pieces[piece % 2]) pieces[piece % 2]->wait("record upload");
              constexpr long part = 1 << 20;
#pragma omp parallel for schedule(static) num_threads(team)
              for (long p = 0; p < long((size + part - 1) / part); ++p)
              {
                std::memcpy(pinned + p * part, from + done + p * part, std::min<size_t>(part, size - p * part));
              }
              check(cudaMemcpyAsync(to + done, pinned, size, cudaMemcpyHostToDevice, copy), "record upload");
              pieces[piece % 2] = std::make_unique<const Mark>(copy, "record upload");
            }
            check(cudaEventRecord(copied[j % 2], copy), "event");
            {
              const std::lock_guard<std::mutex> lock(stager.mutex);
              stager.all = all;
              stager.staged = bytes == 0 ? num_chunks : j + 1;
            }
            stager.changed.notify_all();
            if (bytes == 0) return;
          }
        }
        catch (...)
        {
          {
            const std::lock_guard<std::mutex> lock(stager.mutex);
            stager.error = std::current_exception();
          }
          stager.changed.notify_all();
        }
      });

      size_t peptides_done = 0;
      for (size_t k = 0; k < num_chunks; ++k)
      {
        {
          std::unique_lock<std::mutex> lock(stager.mutex);
          stager.changed.wait(lock, [&]() { return stager.error || stager.staged > k; });
          if (stager.error) std::rethrow_exception(stager.error);
          num_peptides = std::min(num_peptides, stager.all);
          last = std::min(last, uint32_t(chunksOf(num_peptides, SLICE)));
        }
        const uint32_t s0 = first + uint32_t(k) * CHUNK_SLICES, s1 = std::min(last, s0 + CHUNK_SLICES), ns = s1 - s0;
        if (s0 >= last) break;
        check(cudaStreamWaitEvent(build, copied[k % 2], 0), "event");
        for (uint32_t g = 0; g < v.num_groups; g += range_groups)
        {
          const uint32_t groups = std::min(range_groups, v.num_groups - g);
          binCountKernel<<<ns, BUILD_BLOCK, groups * GROUP_SHARED, build>>>(data, v, recordsOf(k), s0, g, groups, num_peptides, x.slice_count.data, error.data);
        }
        check(cudaGetLastError(), "index build, pass 1");
        check(cudaMemcpyAsync(host_counts.data, x.slice_count.data + (s0 - first), ns * sizeof(uint32_t), cudaMemcpyDeviceToHost, build), "index build");
        check(cudaMemcpyAsync(host_counts.data + CHUNK_SLICES, error.data, sizeof(uint32_t), cudaMemcpyDeviceToHost, build), "index build");
        waitFor(build, "index build, pass 1");
        const uint32_t errors = host_counts.data[CHUNK_SLICES];
        if (errors != 0)
        {
          throw IndexAbort{"overflow", format("slices %u to %u: %s", s0, s1 - 1, (errors & GROUP_OVERFLOW) != 0
                                              ? "a group of 64 m/z bins holds more than 65535 fragments" : "a bin holds more than 65535 fragments")};
        }
        size_t entries = 0, fragments = 0; // with and without the unused places at the ends of the slices
        for (uint32_t i = 0; i < ns; ++i)
        {
          fragments += x.counts[s0 - first + i] = host_counts.data[i];
          entries += wholeVectors(host_counts.data[i]);
        }
        // the entries of the chunk only if keep_free stays free, and the build is given up as soon as the rest, at the entries
        // per peptide so far (fewer than later: they grow with the mass up to max_mz), cannot fit
        const size_t free_now = freeMemory();
        peptides_done = std::min(end_peptide, size_t(s1) << SLICE_BITS) - first_peptide;
        const double projected = projectedBytes(x.num_entries + entries, peptides_done, end_peptide - first_peptide - peptides_done);
        if (!Plan::chunkFits(free_now, entries, keep_free, projected) || (room_fault && in_place))
        {
          throw IndexAbort{"memory", format("slices %u to %u need %.2f GiB of entries and the slices after them about %.1f GiB more; %.1f GiB "
                                            "free, %.1f GiB to keep", s0, s1 - 1, gib(entries * sizeof(uint32_t)), projected / double(size_t(1) << 30),
                                            gib(free_now), gib(keep_free))};
        }
        x.chunks.push_back(std::make_unique<Buffer<uint32_t>>());
        uint32_t* chunk = allocate(*x.chunks.back(), entries, "entries");
        size_t at = 0;
        for (uint32_t i = 0; i < ns; ++i)
        {
          host_table.data[i] = x.entries[s0 - first + i] = chunk + at;
          at += wholeVectors(x.counts[s0 - first + i]);
        }
        check(cudaMemcpyAsync(x.entry_table.data + (s0 - first), host_table.data, ns * sizeof(uint32_t*), cudaMemcpyHostToDevice, build), "index build");
        for (uint32_t g = 0; g < v.num_groups; g += range_groups)
        {
          const uint32_t groups = std::min(range_groups, v.num_groups - g);
          binFillKernel<<<ns, BUILD_BLOCK, groups * GROUP_SHARED, build>>>(data, v, recordsOf(k), s0, g, groups, num_peptides);
        }
        check(cudaGetLastError(), "index build, pass 2");
        check(cudaEventRecord(filled[k % 2], build), "event");
        {
          const std::lock_guard<std::mutex> lock(stager.mutex);
          ++stager.filled;
        }
        stager.changed.notify_all();
        x.num_entries += fragments;
      }
      waitFor(build, "index build, pass 2");
      stager.thread.join();
      if (stager.error) std::rethrow_exception(stager.error);
      records_uploaded = in_place;
      x.view.last_slice = last;
      made = nullptr;
    }

    /**
      The jobs of the batch staged in @p s, into s.jobs (pinned: pairs jobs, then index jobs, each part from a
      multiple of 256 bytes) and the slot's counts, offsets and capacity. With @p use_index, an index job per (query, slice)
      for the indexed slices, sorted by slice (the jobs of a slice run close together and share its entries in the L2), and
      pairs jobs of PEPTIDE_JOB peptides for the parts of a query outside them; else only pairs jobs. A job has room for the keys
      above the cut, fewer than top_n, and at most top_n at it. Only with the cut in the last bin (counts of 255 and more) it can
      have more: @p all_keys gives it room for all its peptides.
    */
    void makeJobs(Slot& s, bool use_index, bool all_keys)
    {
      const ElectronQuery* queries = reinterpret_cast<const ElectronQuery*>(s.host.data);
      const uint32_t top_n = s.top_n;
      const uint32_t first_indexed = use_index ? index->view.first_slice : 0, last_indexed = use_index ? index->view.last_slice : 0;
      std::vector<PeptideJob>& host_jobs = s.host_jobs;
      std::vector<IndexJob>&index_jobs = s.index_jobs, &sorted_index_jobs = s.sorted_index_jobs;
      size_t num_keys = 0;
      const auto place = [&](size_t peptides) // of the keys of the next job
      {
        const size_t added = all_keys ? peptides : std::min<size_t>(2 * size_t(top_n), peptides);
        if (added > max_keys - num_keys) throw std::runtime_error("The GPU batch is too large.");
        s.key_start.push_back(uint32_t(num_keys));
        num_keys += added;
        return uint32_t(s.key_start.size() - 1);
      };
      const auto pairs = [&place](std::vector<PeptideJob>& jobs, uint32_t q, size_t first, size_t last)
      {
        for (; first < last; first += PEPTIDE_JOB)
        {
          const uint32_t n = uint32_t(std::min<size_t>(PEPTIDE_JOB, last - first));
          jobs.push_back({q, uint32_t(first), n, place(n)});
        }
      };
      host_jobs.clear();
      index_jobs.clear();
      s.query_places.clear();
      s.key_start.clear();
      s.max_windows = 0;
      for (uint32_t q = 0; q < s.num_queries; ++q)
      {
        s.query_places.push_back(uint32_t(s.key_start.size())); // (the jobs of a query are made by ascending peptides)
        const ElectronQuery& query = queries[q];
        if (query.first >= query.last || query.window_begin >= query.window_end) continue;
        s.max_windows = std::max(s.max_windows, query.window_end - query.window_begin);
        const size_t from = std::max<size_t>(query.first, size_t(first_indexed) << SLICE_BITS);
        const size_t to = std::min<size_t>(query.last, size_t(last_indexed) << SLICE_BITS);
        if (from >= to)
        {
          pairs(host_jobs, q, query.first, query.last);
          continue;
        }
        pairs(host_jobs, q, query.first, from);
        for (size_t slice = from >> SLICE_BITS; slice <= (to - 1) >> SLICE_BITS; ++slice)
        {
          const size_t begin = std::max(from, slice << SLICE_BITS) - (slice << SLICE_BITS);
          const size_t end = std::min(to, (slice + 1) << SLICE_BITS) - (slice << SLICE_BITS);
          index_jobs.push_back({q, uint32_t(slice), uint32_t(begin | end << 16), place(end - begin)});
        }
        pairs(host_jobs, q, to, query.last);
      }
      s.query_places.push_back(uint32_t(s.key_start.size()));
      s.key_start.push_back(uint32_t(num_keys));
      if (top_n == 0)
      {
        host_jobs.clear();
        index_jobs.clear();
      }
      s.num_jobs = host_jobs.size();
      s.num_index_jobs = index_jobs.size();
      s.num_sorted = listWindows(reinterpret_cast<ElectronQuery*>(s.host.data), host_jobs, s.lists);
      if (s.num_jobs == 0 && s.num_index_jobs == 0) return;
      if (s.max_windows > 65535) throw std::runtime_error("A spectrum has too many peaks for the GPU search.");
      if (s.num_jobs > 0 && data.peptides == nullptr) throw std::runtime_error("GPU fragment index: jobs for the counting kernel without the peptide records");
      s.capacity = num_keys;
      splitJobs(s);
      if (s.num_index_jobs > 1) // stable, by slice: a counting sort over the slices the batch reaches
      {
        uint32_t lowest = UINT32_MAX, highest = 0;
        for (const IndexJob& job : index_jobs)
        {
          lowest = std::min(lowest, job.slice);
          highest = std::max(highest, job.slice);
        }
        std::vector<uint32_t>& at = s.job_at;
        at.assign(size_t(highest - lowest) + 2, 0);
        for (const IndexJob& job : index_jobs) ++at[job.slice - lowest + 1];
        std::partial_sum(at.begin(), at.end(), at.begin());
        sorted_index_jobs.resize(index_jobs.size());
        for (const IndexJob& job : index_jobs) sorted_index_jobs[at[job.slice - lowest]++] = job;
        index_jobs.swap(sorted_index_jobs);
      }
      const size_t pairs_bytes = s.num_jobs * sizeof(PeptideJob), index_bytes = s.num_index_jobs * sizeof(IndexJob);
      s.index_at = s.jobs_at + aligned(pairs_bytes);
      s.lists_at = s.index_at + aligned(index_bytes);
      s.query_places_at = s.lists_at + aligned(s.lists.size() * sizeof(WindowList));
      s.key_start_at = s.query_places_at + aligned(s.query_places.size() * sizeof(uint32_t));
      s.jobs_bytes = s.key_start_at + s.key_start.size() * sizeof(uint32_t) - s.jobs_at;
      char* jobs = grow(s.jobs, s.jobs_bytes);
      std::memcpy(jobs + (s.query_places_at - s.jobs_at), s.query_places.data(), s.query_places.size() * sizeof(uint32_t));
      std::memcpy(jobs + (s.key_start_at - s.jobs_at), s.key_start.data(), s.key_start.size() * sizeof(uint32_t));
      std::memcpy(jobs, host_jobs.data(), pairs_bytes);
      std::memcpy(jobs + (s.index_at - s.jobs_at), index_jobs.data(), index_bytes);
      std::memcpy(jobs + (s.lists_at - s.jobs_at), s.lists.data(), s.lists.size() * sizeof(WindowList));
    }

    /// The staged batch and the jobs of @p s to the device, on its stream
    void uploadJobs(Slot& s)
    {
      char* device = grow(s.device, s.jobs_at + s.jobs_bytes);
      check(cudaMemcpyAsync(device, s.host.data, s.jobs_at, cudaMemcpyHostToDevice, s.stream), "upload");
      check(cudaMemcpyAsync(device + s.jobs_at, s.jobs.data, s.jobs_bytes, cudaMemcpyHostToDevice, s.stream), "upload");
      if (s.num_spectra == 0) return;
      try
      {
        if (score_fault) throw OutOfMemory("injected failure");
        grow(s.scoring_device, s.scoring_bytes);
        grow(s.scores, s.num_spectra);
        grow(s.host_scores, s.num_spectra);
        grow(s.ranked, s.num_spectra * s.top_n);
        grow(s.host_ranked, s.num_spectra * s.top_n);
        if (s.give_every)
        {
          grow(s.every, s.num_spectra * s.top_n);
          grow(s.host_every, s.num_spectra * s.top_n);
        }
      }
      catch (const std::exception&) // no memory for it: the CPU scores the batch (as a failed batch, it would cost the index)
      {
        s.num_spectra = 0;
        return;
      }
      check(cudaMemcpyAsync(s.scoring_device.data, s.scoring_host.data, s.scoring_bytes, cudaMemcpyHostToDevice, s.stream), "upload");
    }

  };

  size_t PeptideCounter::maxWindows() const
  {
    return impl_->window_limit == 0 ? 0 : 65535;
  }

  size_t PeptideCounter::requiredMemory(size_t num_peptides, size_t num_residues)
  {
    return closedSearchMemory(num_peptides, num_residues, Plan::PEPTIDE_RESERVE);
  }

  PeptideCounter::PeptideCounter(int device, const Peptide* peptides, size_t num_peptides, const std::vector<char>& residues,
                                 const std::vector<uint32_t>& protein_start, const PeptideModel& model, const ResidueWeights& weights,
                                 const IndexRequest& index) :
    impl_(new Impl)
  {
    if (num_peptides == 0 || num_peptides >= UINT32_MAX) throw std::runtime_error("The peptides do not fit the GPU search.");
    Impl& d = *impl_;
    d.device = device;
    d.max_keys = std::min<size_t>(UINT32_MAX, index.max_keys);
    d.select();
    // selectKernel holds twice the candidates of a query, and a warp's, in the shared memory of a block: a search that asks for
    // more is refused here, before anything is built
    int optin = 0;
    check(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device), "device attributes");
    if (Plan::selectSharedBytes(index.top_n) > size_t(optin))
    {
      throw std::runtime_error(format("scoring:max_candidates_per_spectrum %u is more than the GPU search selects (at most %zu on this device)",
                                      index.top_n, Plan::mostSelected(size_t(optin))));
    }
    d.host_peptides = peptides;
    d.num_peptides = num_peptides;
    d.made = index.made;
    d.upload(d.residues.need(residues.size() + 8), residues.data(), residues.size());
    d.upload(d.protein_start.need(protein_start.size()), protein_start.data(), protein_start.size() * sizeof(uint32_t));
    d.upload(d.model.need(1), &model, sizeof(model));
    d.upload(d.weights.need(1), &weights, sizeof(weights));
    // What any batch needs, at the start (as FragmentCounter's): a batch allocates only if it needs more than all before it
    const auto reserve = [](Impl::Slot& s)
    {
      s.error.need(1);
      s.host_error.need(1);
    };
    for (Impl::Slot* s = d.slots; s != d.slots + 2; ++s) reserve(*s);
    const auto bin = [](float mz)
    {
      uint32_t bits;
      mz = std::max(mz, 1.0f);
      std::memcpy(&bits, &mz, sizeof(bits));
      return bits >> MZ_SHIFT;
    };
    PeptideData& data = d.data;
    data.residues = d.residues.data;
    data.protein_start = d.protein_start.data;
    data.model = d.model.data;
    data.first_bin = bin(model.min_mz);
    data.last_bin = std::max(bin(model.max_mz), data.first_bin) - data.first_bin;
    data.words = data.last_bin / 64 + 1;
    data.hot.fixed_nterm = model.fixed_nterm;
    data.hot.fixed_cterm = model.fixed_cterm;
    data.hot.proton = model.proton;
    for (int k = 0; k < 3; ++k) data.hot.prefix_offsets[k] = model.prefix_offsets[k];
    for (int k = 0; k < 4; ++k) data.hot.suffix_offsets[k] = model.suffix_offsets[k];
    data.hot.num_prefix = model.num_prefix;
    data.hot.num_prefix_electron = model.num_prefix_electron;
    data.hot.num_suffix = model.num_suffix;
    data.hot.num_suffix_electron = model.num_suffix_electron;
    data.hot.min_ion_index = model.min_ion_index;
    data.hot.min_mz = model.min_mz;
    data.hot.max_mz = model.max_mz;

    // The fragment index is built before the records are uploaded: their memory decides whether they stay
    d.keep_free = index.keep_free;
    d.hang_fault = index.fault == "hang";
    d.score_fault = index.fault == "score";
    if (index.build == IndexRequest::NONE || d.buildIndex(model, index)) d.uploadRecords();
    if (d.index)
    {
      // (tests) every n-th batch on the index fails as an index failure
      d.index_fault_every = size_t(std::max(0L, std::strtol(index.fault.c_str(), nullptr, 10)));
      d.memory_fault = index.fault == "memory";
      d.upload_fault = index.fault == "upload";
      if (d.upload_fault) d.index_fault_every = 1;
    }
    d.window_limit = Plan::sharedWindows(size_t(optin), data.words);
    if (d.data.peptides != nullptr) d.findOccupancyEdges(); // (streamed records: when the index is dropped)
    int least = 0, greatest = 0;
    check(cudaDeviceGetStreamPriorityRange(&least, &greatest), "stream priorities");
    d.lanes = Plan::lanes(Impl::freeMemory());
    for (uint32_t i = 0; i < 2 * d.lanes; ++i)
    {
      Impl::Slot& s = d.slots[i];
      reserve(s);
      check(cudaStreamCreateWithPriority(&s.stream, cudaStreamNonBlocking, least), "stream");
      check(cudaStreamCreateWithPriority(&s.selection, cudaStreamNonBlocking, greatest), "stream");
      check(cudaEventCreateWithFlags(&s.counted, cudaEventDisableTiming), "event");
    }
    pinned_fault = index.fault == "pinned1" ? 1 : index.fault == "pinned2" ? 2 : 0;
  }

  std::string PeptideCounter::indexState() const { return impl_->index_state; }

  uint32_t PeptideCounter::lanes() const { return impl_->lanes; }

  size_t PeptideCounter::indexedFragments() const { return impl_->indexed; }

  PeptideCounter::~PeptideCounter()
  {
    if (!waitForIdle()) (void)impl_.release(); // an outstanding transfer may still access its buffers
  }

  void PeptideCounter::wait() noexcept
  {
    (void)waitForIdle();
  }

  bool PeptideCounter::waitForIdle() noexcept
  {
    return impl_->drain();
  }

  PeptideCounter::Staged PeptideCounter::stage(uint32_t slot, size_t num_queries, size_t num_masses, float tolerance, bool ppm)
  {
    if (num_queries > MAX_QUERIES) throw std::runtime_error("Too many queries in one GPU batch.");
    Impl& d = *impl_;
    Impl::Slot& s = d.slots[slot];
    s.num_queries = uint32_t(num_queries);
    s.tolerance = windowTolerance(tolerance, ppm);
    s.masses_at = aligned(num_queries * sizeof(ElectronQuery));
    s.jobs_at = aligned(s.masses_at + num_masses * sizeof(float));
    s.num_spectra = 0;
    s.scored = false;
    s.failure = Impl::Failure::NONE;
    d.select();
    char* host = d.grow(s.host, s.jobs_at);
    return {reinterpret_cast<ElectronQuery*>(host), reinterpret_cast<float*>(host + s.masses_at)};
  }

  PeptideCounter::StagedScoring PeptideCounter::stageScoring(uint32_t slot, size_t num_spectra, size_t num_peaks, bool every)
  {
    Impl& d = *impl_;
    Impl::Slot& s = d.slots[slot];
    s.num_spectra = 0;
    if (num_spectra == 0 || !d.decoded) return {};
    s.spectra_at = aligned(sizeof(ScoreModel));
    s.ranks_at = s.spectra_at + aligned(num_spectra * sizeof(ScoredSpectrum));
    s.mz_at = s.ranks_at + aligned(s.num_queries * sizeof(uint32_t));
    s.intensity_at = s.mz_at + aligned(num_peaks * sizeof(double));
    s.scoring_bytes = s.intensity_at + num_peaks * sizeof(float);
    d.select();
    char* host = nullptr;
    try { host = d.grow(s.scoring_host, s.scoring_bytes); }
    catch (const std::exception&) { return {}; } // (no pinned memory for it: the CPU scores the batch)
    s.num_spectra = num_spectra;
    s.give_every = every;
    return {reinterpret_cast<ScoreModel*>(host), reinterpret_cast<ScoredSpectrum*>(host + s.spectra_at), reinterpret_cast<uint32_t*>(host + s.ranks_at),
            reinterpret_cast<double*>(host + s.mz_at), reinterpret_cast<float*>(host + s.intensity_at)};
  }

  PeptideCounter::Scored PeptideCounter::scored(uint32_t slot) const
  {
    const Impl::Slot& s = impl_->slots[slot];
    return s.scored ? Scored{s.host_scores.data, s.host_ranked.data, s.give_every ? s.host_every.data : nullptr} : Scored{};
  }

  void PeptideCounter::upload(uint32_t slot, uint32_t top_n, uint32_t min_count, bool retry)
  {
    Impl& d = *impl_;
    Impl::Slot& s = d.slots[slot];
    try
    {
      s.top_n = top_n;
      s.min_count = std::max(min_count, 1u);
      if (s.min_count >= BINS - 1) throw std::runtime_error("fragment:min_matched_ions is too large for the GPU search.");
      d.select();
      bool use_index = d.index && !d.pairs_only;
      if (retry)
      {
        s.num_spectra = 0; // (should the scoring have failed: the CPU scores the batch)
        // (the device is idle: count() waited for the first attempt)
        const bool index_failure = s.failure == Impl::Failure::INDEX;
        ++(index_failure ? d.stats.failures_index : d.stats.failures_other);
        if (d.index && s.failure == Impl::Failure::MEMORY) // the index makes room for the batches
        {
          d.streamed() ? d.dropIndex(s.failed) : d.giveUpIndex(s.failed);
          use_index = false;
        }
        if (use_index && !d.streamed()) // resident records: the counting kernel, which needs nothing of the index
        {
          use_index = false;
          if (index_failure)
          {
            logMessage(format("GPU fragment index: batch retried on the pairs kernel (index failure: %s)", s.failed.c_str()));
            if (++d.index_failures >= MAX_INDEX_FAILURES)
            {
              d.giveUpIndex(format("%zu index failures in a row (the last: %s)", d.index_failures.load(), s.failed.c_str()));
            }
          }
        }
        else if (use_index && index_failure) // streamed records: retrying the index would fail again
        {
          d.dropIndex("index failure: " + s.failed);
          use_index = false;
        }
        ++(use_index ? d.stats.retries_index : d.stats.retries_pairs);
      }
      const bool all_keys = retry && s.failure == Impl::Failure::KEYS;
      s.failure = Impl::Failure::NONE;
      d.makeJobs(s, use_index, all_keys);
      std::unique_lock<std::mutex> counted(d.counting);
      if (retry)
      {
        d.stats.retry_jobs += s.num_index_jobs + s.num_jobs;
      }
      else if (s.num_index_jobs + s.num_jobs > 0)
      {
        ++d.stats.batches;
        d.stats.index_jobs += s.num_index_jobs;
        d.stats.pairs_jobs += s.num_jobs;
      }
      counted.unlock();
      if (s.num_jobs == 0 && s.num_index_jobs == 0) return;
      d.uploadJobs(s);
    }
    catch (const std::exception& e)
    {
      if (s.failure == Impl::Failure::NONE) s.failure = dynamic_cast<const OutOfMemory*>(&e) ? Impl::Failure::MEMORY : Impl::Failure::OTHER;
      s.failed = e.what();
      throw;
    }
  }

  /// (test: IndexRequest::fault "hang") Runs for 3 to 8 s: the device hangs for a host that waits for 2 s
  __global__ void hangKernel()
  {
    for (const long long begin = clock64(); clock64() - begin < 10000000000LL;) {}
  }

  void PeptideCounter::launch(uint32_t slot)
  {
    Impl& d = *impl_;
    Impl::Slot& s = d.slots[slot];
    const std::lock_guard<std::mutex> one(d.launching[d.device % 64]);
    try
    {
      if (s.num_jobs == 0 && s.num_index_jobs == 0) return;
      d.select();
      if (s.num_index_jobs > 0 && !d.index) // dropped or given up since the upload: the counting kernel's jobs
      {
        waitFor(s.stream, "upload");
        d.makeJobs(s, false, false);
        d.uploadJobs(s);
      }
      if (s.num_index_jobs > 0 && d.memory_fault) throw OutOfMemory("injected failure");
      const size_t shared_bytes = Plan::peptideSharedBytes(d.data.words, s.max_windows);
      // the counting kernel for the modifications of the peptides, with the shared memory of this batch
      const PeptideKernel kernel = s.num_jobs > 0 ? d.kernelFor(shared_bytes) : nullptr;
      // The buffers of the slot only grow, rarely after the first batches (which waits for the device: grow())
      const size_t num_out = size_t(s.num_queries) * s.top_n;
      const size_t num_places = s.key_start.size() - 1;
      Candidate* out = d.grow(s.out, num_out);
      const size_t num_ranked = s.num_spectra * s.top_n;
      s.scored = num_ranked > 0 && s.top_n <= ScoreModel::MAX_CANDIDATES && d.data.peptides != nullptr;
      Candidate* candidates = s.scored ? nullptr : d.grow(s.candidates, num_out);
      uint32_t* error = s.error.need(1);
      const KeyPlaces places{reinterpret_cast<const uint32_t*>(s.device.data + s.key_start_at), d.grow(s.key_count, num_places), d.grow(s.keys, s.capacity), error};
      const size_t select_bytes = Plan::selectSharedBytes(s.top_n);
      check(cudaFuncSetAttribute(selectKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(select_bytes)), "too many candidates per spectrum for the shared memory");

      if (d.hang_fault)
      {
        time_limit = 2.0;
        hangKernel<<<1, 1, 0, s.stream>>>();
      }
      check(cudaMemsetAsync(places.count, 0, num_places * sizeof(uint32_t), s.stream), "memset");
      check(cudaMemsetAsync(error, 0, sizeof(uint32_t), s.stream), "memset");
      const char* inputs = s.device.data;
      const auto* queries = reinterpret_cast<const ElectronQuery*>(inputs);
      const auto* masses = reinterpret_cast<const float*>(inputs + s.masses_at);
      if (s.num_index_jobs > 0)
      {
        indexKernel<<<uint32_t(s.num_index_jobs), PEPTIDE_BLOCK, 0, s.stream>>>(d.index->view, reinterpret_cast<const IndexJob*>(inputs + s.index_at),
          queries, masses, s.tolerance, s.top_n, s.min_count, places);
        const cudaError_t launched = cudaGetLastError();
        if (launched != cudaSuccess)
        {
          s.failure = Impl::Failure::INDEX;
          check(launched, "GPU fragment index: index kernel launch");
        }
      }
      if (s.num_jobs > 0)
      {
        float* const window_lo = d.grow(s.bounds, 2 * s.num_sorted);
        float* const window_hi = window_lo + s.num_sorted;
        mergeKernel<<<uint32_t(s.lists.size()), 256, 0, s.stream>>>(reinterpret_cast<const WindowList*>(inputs + s.lists_at), masses, s.tolerance,
                                                                    window_lo, window_hi);
        // (dense: no windows in the shared memory)
        const auto count = [&](size_t first, size_t n, uint32_t max_windows, bool dense = false)
        {
          if (n == 0) return;
          d.counted_blocks[dense ? 5 : Plan::residentBlocks(d.most_windows, max_windows)] += n;
          const PeptideKernel chosen = dense ? d.kernelFor(Plan::peptideSharedBytes(d.data.words, 0), true) : kernel;
          chosen<<<uint32_t(n), PEPTIDE_BLOCK, Plan::peptideSharedBytes(d.data.words, max_windows), s.stream>>>(d.data,
            reinterpret_cast<const PeptideJob*>(inputs + s.jobs_at) + first, queries, window_lo, window_hi, max_windows, s.top_n,
            s.min_count, places);
        };
        const size_t rest = s.num_dense + s.num_large;
        count(0, s.num_dense, 0, true);
        count(s.num_dense, s.num_large, s.max_windows);
        count(rest, s.num_jobs - rest, s.num_large > 0 ? s.small_windows : s.max_windows);
        check(cudaGetLastError(), "peptide kernel launch");
      }
      check(cudaEventRecord(s.counted, s.stream), "event");

      // The selection, queued now: the device waits for the host neither before it nor before the counting of the next batch,
      // beside which it runs
      check(cudaStreamWaitEvent(s.selection, s.counted, 0), "event");
      selectKernel<<<s.num_queries, WARP, select_bytes, s.selection>>>(reinterpret_cast<const uint32_t*>(inputs + s.query_places_at), places, s.top_n, out);
      check(cudaGetLastError(), "selection");
      if (s.scored)
      {
        const char* in = s.scoring_device.data;
        const ScoringInput input{reinterpret_cast<const ScoreModel*>(in), reinterpret_cast<const ScoredSpectrum*>(in + s.spectra_at),
                                 reinterpret_cast<const uint32_t*>(in + s.ranks_at), reinterpret_cast<const double*>(in + s.mz_at),
                                 reinterpret_cast<const float*>(in + s.intensity_at)};
        scoreKernel<<<uint32_t(s.num_spectra), SCORE_BLOCK, 0, s.selection>>>(d.data, d.weights.data, input, out, s.top_n, s.scores.data, s.ranked.data,
                                                                                    s.give_every ? s.every.data : nullptr);
        check(cudaGetLastError(), "scoring");
        check(cudaMemcpyAsync(s.host_scores.data, s.scores.data, s.num_spectra * sizeof(SpectrumScores), cudaMemcpyDeviceToHost, s.selection), "download");
        check(cudaMemcpyAsync(s.host_ranked.data, s.ranked.data, num_ranked * sizeof(RankedCandidate), cudaMemcpyDeviceToHost, s.selection), "download");
        if (s.give_every) check(cudaMemcpyAsync(s.host_every.data, s.every.data, num_ranked * sizeof(CandidateScore), cudaMemcpyDeviceToHost, s.selection), "download");
      }
      else check(cudaMemcpyAsync(candidates, out, num_out * sizeof(Candidate), cudaMemcpyDeviceToHost, s.selection), "download");
      check(cudaMemcpyAsync(s.host_error.need(1), error, sizeof(uint32_t), cudaMemcpyDeviceToHost, s.selection), "download");
#ifdef _WIN32
      cudaStreamQuery(s.selection); // the driver (WDDM) collects commands: this hands them to the device while the host goes on
#endif
    }
    catch (const std::exception& e)
    {
      if (s.failure == Impl::Failure::NONE) s.failure = dynamic_cast<const OutOfMemory*>(&e) ? Impl::Failure::MEMORY : Impl::Failure::OTHER;
      s.failed = e.what();
      throw;
    }
  }

  const Candidate* PeptideCounter::finish(uint32_t slot)
  {
    Impl& d = *impl_;
    Impl::Slot& s = d.slots[slot];
    try
    {
      d.select();
      if (s.num_jobs == 0 && s.num_index_jobs == 0)
      {
        const size_t num_out = size_t(s.num_queries) * s.top_n;
        Candidate* none = d.grow(s.candidates, num_out);
        std::fill_n(none, num_out, Candidate{0, 0});
        return none;
      }
      waitFor(s.selection, "fragment counting"); // (asleep, not spinning on a core that the preparation of the next spectra can use)
      const std::lock_guard<std::mutex> counted(d.counting);
      const uint32_t errors = *s.host_error.data;
      const bool injected = s.num_index_jobs > 0 && d.index_fault_every > 0 && ++d.index_batches % d.index_fault_every == 0;
      if ((errors & (WIDE_WINDOW | OUTSIDE_INDEX)) != 0 || injected)
      {
        s.failure = Impl::Failure::INDEX;
        throw std::runtime_error(std::string("GPU fragment index: ") + ((errors & OUTSIDE_INDEX) != 0 ? "a job outside the indexed slices"
                                 : (errors & WIDE_WINDOW) != 0 ? "a window spans 64 m/z bins or more" : "injected failure"));
      }
      if ((errors & KEY_OVERFLOW) != 0)
      {
        s.failure = Impl::Failure::KEYS;
        throw std::runtime_error("GPU candidate buffer overflow.");
      }
      if (s.num_index_jobs > 0) d.index_failures = 0;
      return s.scored ? nullptr : s.candidates.data;
    }
    catch (const std::exception& e)
    {
      if (s.failure == Impl::Failure::NONE) s.failure = dynamic_cast<const OutOfMemory*>(&e) ? Impl::Failure::MEMORY : Impl::Failure::OTHER;
      s.failed = e.what();
      throw;
    }
  }

  bool PeptideCounter::finished(uint32_t slot) const
  {
    const Impl::Slot& s = impl_->slots[slot];
    return (s.num_jobs == 0 && s.num_index_jobs == 0) || cudaSetDevice(impl_->device) != cudaSuccess
           || cudaStreamQuery(s.selection) != cudaErrorNotReady; // (an error: finish() reports it)
  }

  void PeptideCounter::setTolerance(float tolerance, bool ppm)
  {
    Impl& d = *impl_;
    if (!d.index) return;
    const bool suited = indexTakesWindows(tolerance, ppm, d.index->view.min_mz);
    if (suited == !d.pairs_only) return; // (no change)
    const std::string what = format("fragment:mass_tolerance %g %s", tolerance, ppm ? "ppm" : "Da");
    if (!suited && d.streamed()) // streamed records: without them nothing else can count
    {
      wait();
      d.select();
      d.dropIndex(what + ": a window can span 64 m/z bins");
      return;
    }
    d.pairs_only = !suited;
    logMessage(format(suited ? "GPU fragment index used again from this query on: %s"
                                : "GPU fragment index not used for this query: %s: a window can span 64 m/z bins", what.c_str()));
  }

  void PeptideCounter::setPeptides(const Peptide* peptides, size_t num_peptides)
  {
    if (num_peptides != impl_->num_peptides) throw std::runtime_error("The peptides of the GPU search are not those on the device.");
    impl_->host_peptides = peptides;
  }

  std::string PeptideCounter::indexSummary() const
  {
    const Impl& d = *impl_;
    const size_t* n = d.counted_blocks;
    const long* w = d.most_windows;
    std::string counting = format("counting kernel: %zu, %zu, %zu and %zu blocks launched with 1, 2, 3 and 4 of them per SM (queries of up to "
                                        "%ld, %ld, %ld and %ld windows), %zu for queries of more than %zu windows",
                                        n[1], n[2], n[3], n[4], w[1], w[2], w[3], w[4], n[5], d.window_limit);
    if (d.decoded) counting += format("; modifications decoded for all but %zu of %zu peptides", d.num_undecoded, d.num_peptides);
    if (d.index_end == Impl::NO_INDEX) return counting;
    const char* const end[] = {"", "built", "dropped", "given up"};
    const Impl::IndexStats& x = d.stats;
    std::string text = format("GPU fragment index summary: state %s; batches %zu; jobs: index %zu, pairs %zu (first attempts), %zu (retries); "
                              "retries: pairs %zu, index %zu; failures: index %zu, other %zu; indexKernel %d registers, %zu B local memory; ",
                              end[d.index_end], x.batches, x.index_jobs, x.pairs_jobs, x.retry_jobs, x.retries_pairs, x.retries_index,
                              x.failures_index, x.failures_other, d.index_attributes.numRegs, d.index_attributes.localSizeBytes);
    return text + counting;
  }
}
