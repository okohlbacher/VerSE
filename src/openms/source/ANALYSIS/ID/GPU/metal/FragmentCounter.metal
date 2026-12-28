// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause

// The kernels of FragmentCounter (open search over the CPU-built fragment index) for Apple GPUs: a port of tileStartKernel,
// countVisitsKernel, fillVisitsKernel, countKernel and selectCandidates of FragmentCounter.cu. Compiled at run time by
// FragmentCounterMetal.mm (embedded as a string), with fast math off: every m/z comparison is a float comparison of values
// the CPU computed, every count an integer, so the candidates equal those of the CPU and of the CUDA build.
//
// TILE_BITS and BLOCK come from the host as preprocessor macros. The counters of a tile are threadgroup memory, which is at
// most 32 KB on Apple GPUs: TILE_BITS 13 gives 16 KB (CUDA: 15, 64 KB). The candidates do not depend on the tile size.

#include <metal_stdlib>
using namespace metal;

#ifndef TILE_BITS
#define TILE_BITS 13
#endif
#ifndef BLOCK
#define BLOCK 1024
#endif

constant constexpr uint TILE = 1u << TILE_BITS;
constant constexpr uint CELLS = TILE / BLOCK;  // counters per thread in the sweep
constant constexpr uint BINS = 256;            // of the count histograms; the last one holds all larger counts
constant constexpr uint WARP = 32;             // threads per simdgroup on Apple GPUs (checked by the host)

struct Fragment { uint peptide; float mz; };
struct MzWindow { float lo; float hi; };
struct Query { uint first; uint last; uint window_begin; uint window_end; };
struct Visit { uint bucket; float lo; float hi; };
struct Job { uint query; uint tile; };

/// Mirrors IndexParams of FragmentCounterMetal.mm
struct IndexParams
{
  ulong num_fragments;
  uint num_buckets;
  uint bucket_size;
  uint num_tiles;
  uint count;        ///< threads of the launch that do work (tileStart: table entries; visits: windows)
};

/// Mirrors CountParams of FragmentCounterMetal.mm
struct CountParams
{
  uint top_n;
  uint min_count;
  uint capacity;
  uint job_offset;   ///< the first job of this launch (the jobs of a batch are launched in chunks)
};

// Sort key of a candidate: query, descending count, peptide
inline ulong makeKey(uint query, uint count, uint peptide)
{
  return (ulong(query) << 48) | (ulong(0xFFFFu - count) << 32) | ulong(peptide);
}

/// One thread per (bucket, tile boundary): binary search of the first fragment of the tile in the bucket
kernel void tileStartKernel(constant IndexParams& index [[buffer(0)]],
                            device const Fragment* fragments [[buffer(1)]],
                            device ushort* tile_start [[buffer(2)]],
                            uint i [[thread_position_in_grid]])
{
  if (i >= index.count) return; // [B001]
  const uint row = index.num_tiles + 1;
  const uint bucket = i / row;
  const ulong peptide = ulong(i % row) << TILE_BITS;
  device const Fragment* begin = fragments + ulong(bucket) * index.bucket_size;
  uint lo = 0;
  uint hi = uint(min(ulong(index.bucket_size), index.num_fragments - ulong(bucket) * index.bucket_size)); // [B002]
  while (lo < hi)
  {
    const uint mid = (lo + hi) / 2;
    if (ulong(begin[mid].peptide) < peptide) lo = mid + 1; else hi = mid; // [B003]
  }
  tile_start[i] = ushort(lo); // [B004]
}

/// The buckets [begin, end) a window reaches, as FragmentIndex::queryPeaks()
inline void bucketRange(constant IndexParams& index, device const float* bucket_min_mz, MzWindow w, thread uint& begin, thread uint& end)
{
  uint lo = 0, hi = index.num_buckets; // lower_bound(w.lo)
  while (lo < hi)
  {
    const uint mid = (lo + hi) / 2;
    if (bucket_min_mz[mid] < w.lo) lo = mid + 1; else hi = mid; // [B007]
  }
  begin = lo != 0 ? lo - 1 : 0; // [B008]
  hi = index.num_buckets;               // upper_bound(w.hi)
  while (lo < hi)
  {
    const uint mid = (lo + hi) / 2;
    if (!(w.hi < bucket_min_mz[mid])) lo = mid + 1; else hi = mid; // [B009]
  }
  end = max(lo, begin); // [B010]
}

/// The number of buckets every window reaches; one element more than windows (0): the total after the scan
kernel void countVisitsKernel(constant IndexParams& index [[buffer(0)]],
                              device const float* bucket_min_mz [[buffer(1)]],
                              device const MzWindow* windows [[buffer(2)]],
                              device uint* visit_start [[buffer(3)]],
                              uint i [[thread_position_in_grid]])
{
  if (i > index.count) return; // [B005]
  uint begin = 0, end = 0;
  if (i < index.count) bucketRange(index, bucket_min_mz, windows[i], begin, end); // [B006]
  visit_start[i] = end - begin;
}

/// Expands the (window, bucket) visits at the scanned visit_start
kernel void fillVisitsKernel(constant IndexParams& index [[buffer(0)]],
                             device const float* bucket_min_mz [[buffer(1)]],
                             device const MzWindow* windows [[buffer(2)]],
                             device const uint* visit_start [[buffer(3)]],
                             device Visit* visits [[buffer(4)]],
                             uint i [[thread_position_in_grid]])
{
  if (i >= index.count) return;
  uint begin, end;
  const MzWindow w = windows[i];
  bucketRange(index, bucket_min_mz, w, begin, end);
  device Visit* out = visits + visit_start[i];
  for (uint b = begin; b < end; ++b) *out++ = Visit{b, w.lo, w.hi}; // [B011]
}

/// The 16-bit counter of cell @p c (two per word, the even cell in the low half, as the little-endian uint16 view of CUDA)
inline uint countAt(threadgroup const uint* counters, uint c) { return (counters[c >> 1] >> (16 * (c & 1))) & 0xFFFFu; }

/// One threadgroup per job: counts the matches of a query in one tile and appends the candidates that can be in its top n
/// (countKernel + selectCandidates of FragmentCounter.cu)
[[max_total_threads_per_threadgroup(BLOCK)]]
kernel void countKernel(constant IndexParams& index [[buffer(0)]],
                        device const Fragment* fragments [[buffer(1)]],
                        device const ushort* tile_start [[buffer(2)]],
                        device const Job* jobs [[buffer(3)]],
                        device const Query* queries [[buffer(4)]],
                        device const uint* visit_start [[buffer(5)]],
                        device const Visit* visits [[buffer(6)]],
                        constant CountParams& params [[buffer(7)]],
                        device atomic_uint* query_histograms [[buffer(8)]],
                        device ulong* keys [[buffer(9)]],
                        device atomic_uint* num_keys [[buffer(10)]], ///< [0]: keys reserved, [1]: overflow (capacity passed)
                        uint group [[threadgroup_position_in_grid]],
                        uint tid [[thread_position_in_threadgroup]])
{
  threadgroup uint counters[TILE / 2];     // two 16-bit counters per word
  threadgroup uint histogram[BINS];
  threadgroup uint cut_shared;
  threadgroup uint key_totals[BLOCK / WARP];
  threadgroup uint base_shared;

  const Job job = jobs[params.job_offset + group];
  const Query query = queries[job.query];
  const uint lane = tid % WARP;
  const uint warp = tid / WARP;

  for (uint i = tid; i < TILE / 2; i += BLOCK) counters[i] = 0; // [B012]
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // a simdgroup per visit; its lanes read the fragments of the tile side by side
  const uint visit_end = visit_start[query.window_end];
  for (uint v = visit_start[query.window_begin] + warp; v < visit_end; v += BLOCK / WARP) // [B013]
  {
    const Visit visit = visits[v];
    device const ushort* start = tile_start + ulong(visit.bucket) * (index.num_tiles + 1) + job.tile; // [B014]
    const uint end = start[1];
    device const Fragment* bucket = fragments + ulong(visit.bucket) * index.bucket_size;
    for (uint i = uint(start[0]) + lane; i < end; i += WARP) // [B015]
    {
      const Fragment f = bucket[i];
      if (f.mz >= visit.lo && f.mz <= visit.hi && f.peptide >= query.first && f.peptide < query.last) // [B016] [B017]
      {
        const uint cell = f.peptide & (TILE - 1);
        atomic_fetch_add_explicit((threadgroup atomic_uint*)&counters[cell / 2], 1u << (16 * (cell & 1)), memory_order_relaxed); // [B018]
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // ---- selectCandidates<CELLS> ----
  const uint top_n = params.top_n;
  const uint min_count = params.min_count;
  if (tid < BINS) histogram[tid] = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint cells = tid * CELLS;
  for (uint c = cells; c < cells + CELLS; ++c)
  {
    const uint n = countAt(counters, c);
    if (n >= min_count) atomic_fetch_add_explicit((threadgroup atomic_uint*)&histogram[min(n, BINS - 1)], 1u, memory_order_relaxed); // [B019] [B020]
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // The count of the top_n-th best candidate of the query among the threadgroups counted so far: no candidate below it can
  // be in the final top n. Other threadgroups may add to the histogram meanwhile, which can only raise it.
  device atomic_uint* query_histogram = query_histograms + ulong(job.query) * BINS;
  if (tid < BINS)
  {
    const uint own = histogram[tid];
    histogram[tid] = own + atomic_fetch_add_explicit(&query_histogram[tid], own, memory_order_relaxed); // [B021]
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0)
  {
    uint sum = 0;
    uint bin = BINS - 1;
    for (; bin > min_count; --bin)
    {
      sum += histogram[bin];
      if (sum >= top_n) break; // [B022]
    }
    cut_shared = max(bin, min_count); // [B023]
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint cut = cut_shared;

  // Candidates at the cut: only the first top_n of the threadgroup (ties go to the smaller peptide index). In the last bin,
  // which holds different counts, all.
  const bool limit_ties = cut < BINS - 1; // [B024]
  uint above = 0, at = 0;
  for (uint c = cells; c < cells + CELLS; ++c)
  {
    const uint n = countAt(counters, c);
    above += (n > cut || (!limit_ties && n == cut)) ? 1u : 0u;
    at += (limit_ties && n == cut) ? 1u : 0u;
  }
  // exclusive prefix sum: within the simdgroups, then over them (histogram is free again: the cut is read)
  uint before = simd_prefix_exclusive_sum(at);
  if (lane == WARP - 1) histogram[warp] = before + at;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint w = 0; w < warp; ++w) before += histogram[w];

  const uint take = before >= top_n ? 0 : min(at, top_n - before); // [B025]
  const uint n = above + take;
  // One reservation per threadgroup (as indexKernel): a scan of the threads' keys, then a 32-bit CAS that never passes the
  // capacity (no 64-bit atomic add in MSL); a threadgroup whose keys do not fit sets the overflow word and writes none, and
  // the host reports the overflow as the CUDA build does
  uint mine = simd_prefix_exclusive_sum(n);
  if (lane == WARP - 1) key_totals[warp] = mine + n;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint k = 0; k < warp; ++k) mine += key_totals[k];
  if (tid == 0)
  {
    uint total = 0;
    for (uint k = 0; k < BLOCK / WARP; ++k) total += key_totals[k];
    uint reserved = total == 0 ? 0 : atomic_load_explicit(&num_keys[0], memory_order_relaxed);
    while (total != 0)
    {
      if (ulong(reserved) + total > ulong(params.capacity)) // [B027]
      {
        atomic_fetch_or_explicit(&num_keys[1], 1u, memory_order_relaxed);
        reserved = 0xFFFFFFFFu;
        break;
      }
      if (atomic_compare_exchange_weak_explicit(&num_keys[0], &reserved, reserved + total, memory_order_relaxed, memory_order_relaxed)) break;
    }
    base_shared = reserved;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (n == 0 || base_shared == 0xFFFFFFFFu) return; // [B026]
  uint out = base_shared + mine;
  uint taken = 0;
  const uint first_peptide = job.tile << TILE_BITS;
  for (uint c = cells; c < cells + CELLS; ++c)
  {
    const uint count = countAt(counters, c);
    const bool tie = limit_ties && count == cut;
    if (count < cut || (tie && taken == take)) continue; // [B028]
    taken += tie ? 1u : 0u;
    keys[out++] = makeKey(job.query, count, first_peptide + c);
  }
}

// ---- PeptideCounter: the closed search over a fragment index of the peptides ----
//
// indexKernel<false> of FragmentCounter.cu (a simdgroup per 32 windows, then selectCandidates) over a fragment index built
// by binCountKernel and binFillKernel or by the CPU (FragmentCounterMetal.mm, the same entries). A slice
// holds 2^SLICE_BITS peptides; SLICE_BITS 13 (CUDA: 14) keeps its 16-bit counters at 16 KB of threadgroup memory. An entry:
// bits 0-8 the low bits of its float m/z, bits 9-21 its peptide within the slice, bits 22-27 its bin within its group of 64.

#ifndef SLICE_BITS
#define SLICE_BITS 13
#endif
#ifndef INDEX_BLOCK
#define INDEX_BLOCK 512
#endif

constant constexpr uint SLICE = 1u << SLICE_BITS;
constant constexpr uint INDEX_CELLS = SLICE / INDEX_BLOCK; // counters per thread in the selection
constant constexpr uint MZ_SHIFT = 9;
constant constexpr uint GROUP_BITS = 6;
constant constexpr uint GROUP = 1u << GROUP_BITS;
constant constexpr uint STEP = 4;                           // entries a lane loads before it uses them
constant constexpr uint WIDE_WINDOW = 4;                    // error bits as in FragmentCounter.cu
constant constexpr uint OUTSIDE_INDEX = 8;

struct ElectronQuery { uint first; uint last; uint window_begin; uint window_end; uint electron; uint series; uint sorted; };
struct WindowTolerance { float relative; float absolute; };
struct WindowList { uint begin; uint count; uint series; uint sorted; };

/// The bounds of the window of middle @p m as the CPU computes them (rounded after every step, no fused operation)
inline float2 windowBounds(float m, constant WindowTolerance& tolerance)
{
#pragma METAL fp contract(off)
  const float relative = tolerance.relative * m;
  const float width = relative + tolerance.absolute; // [B036]
  return float2(m - width, m + width);
}

/// One threadgroup per list: the lower and the upper bounds of its windows, each sorted (mergeKernel of FragmentCounter.cu)
kernel void mergeKernel(device const WindowList* lists [[buffer(0)]],
                        device const float* masses [[buffer(1)]],
                        constant WindowTolerance& tolerance [[buffer(2)]],
                        device float* window_lo [[buffer(3)]],
                        device float* window_hi [[buffer(4)]],
                        uint group [[threadgroup_position_in_grid]],
                        uint tid [[thread_position_in_threadgroup]],
                        uint threads [[threads_per_threadgroup]])
{
  const WindowList list = lists[group];
  device const float* middle = masses + list.begin;
  for (uint i = tid; i < list.count; i += threads)
  {
    const float m = middle[i];
    uint rank = 0, begin = 0;
    for (uint s = 0; s < list.series; ++s)
    {
      const uint end = as_type<uint>(masses[list.begin - 1 - s]);
      uint first = begin, last = end;
      if (i >= begin && i < end) first = last = i; // [B033]
      while (first < last) // [B034]
      {
        const uint mid = (first + last) / 2;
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
struct IndexJob { uint query; uint slice; uint range; };     ///< range: the peptides [range & 0xFFFF, range >> 16) of the slice

/// One thread per 16 KB page of a buffer range (the prefault of the index): it reads a word of the page, so that the GPU maps
/// the pages of the fragment index while the CPU still builds the rest, not in the first batch of the search
kernel void touchKernel(device const uint* data [[buffer(0)]],
                        constant ulong& words [[buffer(1)]],
                        device atomic_uint* sink [[buffer(2)]],
                        uint gid [[thread_position_in_grid]])
{
  const ulong i = ulong(gid) * 4096;
  if (i < words && data[i] == 0xA5A5A5A5u) atomic_fetch_add_explicit(sink, 1u, memory_order_relaxed); // [B132]
}

/// Mirrors IndexViewParams of FragmentCounterMetal.mm (the rows of slice s start at s * bin_row and s * num_groups)
struct IndexView
{
  uint first_slice;
  uint last_slice;
  uint bin0;       ///< bin of min_mz
  uint num_bins;
  uint bin_row;    ///< num_groups * GROUP
  uint num_groups;
  float min_mz;
  float max_mz;
};

/// One threadgroup per IndexJob: the matches of the query's windows among the entries of the job's slice for the job's
/// peptides, then the keys of the candidates that can be in the query's top n (indexKernel<false> + selectCandidates)
[[max_total_threads_per_threadgroup(INDEX_BLOCK)]]
kernel void indexKernel(constant IndexView& v [[buffer(0)]],
                        device const IndexJob* jobs [[buffer(1)]],
                        device const ElectronQuery* queries [[buffer(2)]],
                        device const float* masses [[buffer(3)]],
                        constant WindowTolerance& tolerance [[buffer(4)]],
                        device const ushort* bin_starts [[buffer(5)]],
                        device const uint* group_starts [[buffer(6)]],
                        device const ulong* entry_offsets [[buffer(7)]],
                        device const uint* all_entries [[buffer(8)]],
                        constant CountParams& params [[buffer(9)]],
                        device atomic_uint* query_histograms [[buffer(10)]],
                        device ulong* keys [[buffer(11)]],
                        device atomic_uint* num_keys [[buffer(12)]], ///< [0]: keys reserved, [1]: overflow (capacity passed)
                        device atomic_uint* error [[buffer(13)]],
                        uint group [[threadgroup_position_in_grid]],
                        uint tid [[thread_position_in_threadgroup]])
{
  constexpr uint LOW = (1u << MZ_SHIFT) - 1;
  threadgroup uint counters[SLICE / 2];   // two 16-bit counters per word
  threadgroup uint histogram[BINS];
  threadgroup uint cut_shared;
  threadgroup uint any_shared;
  threadgroup uint key_totals[INDEX_BLOCK / WARP];
  threadgroup uint base_shared;

  const IndexJob job = jobs[params.job_offset + group];
  if (job.slice < v.first_slice || job.slice >= v.last_slice) // [B124]
  {
    if (tid == 0) atomic_fetch_or_explicit(error, OUTSIDE_INDEX, memory_order_relaxed);
    return; // (the whole threadgroup: job is uniform)
  }
  const ElectronQuery query = queries[job.query];
  const uint first = job.range & 0xFFFFu;
  const uint width = (job.range >> 16) - first;
  device const ushort* bin_start = bin_starts + ulong(job.slice) * v.bin_row;
  device const uint* group_start = group_starts + ulong(job.slice) * v.num_groups;
  device const uint* entries = all_entries + entry_offsets[job.slice];
  const uint lane = tid % WARP;
  const uint warp = tid / WARP;

  for (uint i = tid; i < SLICE / 2; i += INDEX_BLOCK) counters[i] = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // A simdgroup per 32 windows: their entries end to end, each lane loads STEP of them per step
  bool wide = false;
  for (uint w0 = query.window_begin + tid - lane; w0 < query.window_end; w0 += INDEX_BLOCK) // [B125]
  {
    // Window w: its entries [begin, begin + n) and its bounds as bits relative to the first bits of its first bin bl (lo's
    // bin): lo's low 9 bits, hi's below 64 << 9, in bits 6-14 and 15-29, with bl's place in its group in bits 0-5
    uint bounds = 0, begin = 0, n = 0;
    const uint w = w0 + lane;
    if (w < query.window_end)
    {
      const float2 own = windowBounds(masses[w], tolerance);
      const float l = fmax(own.x, v.min_mz), h = fmin(own.y, v.max_mz);
      if (l <= h) // [B126]
      {
        const uint lo = as_type<uint>(l), hi = as_type<uint>(h);
        const uint bl = (lo >> MZ_SHIFT) - v.bin0, bh = (hi >> MZ_SHIFT) - v.bin0; // (bh < num_bins)
        if (bh - bl >= GROUP) // [B127]
        {
          wide = true;
        }
        else
        {
          begin = group_start[bl >> GROUP_BITS] + bin_start[bl];
          const uint end = group_start[(bh + 1) >> GROUP_BITS] + bin_start[bh + 1];
          n = end - begin;
          bounds = (hi - ((v.bin0 + bl) << MZ_SHIFT)) << 15 | (lo & LOW) << 6 | (bl & (GROUP - 1));
        }
      }
    }
    uint at = simd_prefix_inclusive_sum(n);
    const uint total = simd_shuffle(at, WARP - 1);
    at -= n;
    const uint offset = begin - at; // entry x of the sequence, in this lane's window, is entries[offset + x] (32-bit wrap)
    for (uint step = 0; step < total; step += STEP * WARP) // [B128]
    {
      uint owner[STEP], entry[STEP];
      for (uint u = 0; u < STEP; ++u)
      {
        const uint x = min(step + u * WARP + lane, total - 1);
        uint o = 0; // the last window that starts at or before x: the one that holds it (it has entries)
        for (uint d = WARP / 2; d > 0; d /= 2)
        {
          if (simd_shuffle(at, ushort(o + d)) <= x) o += d;
        }
        const uint from = simd_shuffle(offset, ushort(o));
        owner[u] = simd_shuffle(bounds, ushort(o));
        entry[u] = entries[uint(from + x)];
      }
      for (uint u = 0; u < STEP; ++u)
      {
        const uint e = entry[u], b = owner[u];
        const uint mz = (((e >> (MZ_SHIFT + SLICE_BITS)) - b) & (GROUP - 1)) << MZ_SHIFT | (e & LOW);
        const uint cell = e >> MZ_SHIFT & (SLICE - 1);
        if (step + u * WARP + lane < total && (b >> 6 & LOW) <= mz && mz <= b >> 15 && cell - first < width) // [B129] [B130]
        {
          atomic_fetch_add_explicit((threadgroup atomic_uint*)&counters[cell / 2], 1u << (16 * (cell & 1)), memory_order_relaxed);
        }
      }
    }
  }
  if (wide) atomic_fetch_or_explicit(error, WIDE_WINDOW, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // ---- selectCandidates<INDEX_CELLS> (as in countKernel), with two shortcuts of selectWarp() in FragmentCounter.cu that
  // leave the candidates as they are: a threadgroup without a count of min_count returns at once (it would add nothing to
  // the query histogram and emit nothing), and a bin it adds nothing to is only read (any value read is at most the final
  // one, which can only lower the cut) ----
  const uint top_n = params.top_n;
  const uint min_count = params.min_count;
  if (tid < BINS) histogram[tid] = 0;
  if (tid == 0) any_shared = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint cells = tid * INDEX_CELLS;
  bool any = false;
  for (uint c = cells; c < cells + INDEX_CELLS; ++c)
  {
    const uint n = countAt(counters, c);
    if (n < min_count) continue;
    atomic_fetch_add_explicit((threadgroup atomic_uint*)&histogram[min(n, BINS - 1)], 1u, memory_order_relaxed);
    any = true;
  }
  if (simd_any(any) && lane == 0) any_shared = 1;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (any_shared == 0) return; // (uniform over the threadgroup) [B091]
  device atomic_uint* query_histogram = query_histograms + ulong(job.query) * BINS;
  if (tid < BINS && tid >= min_count) // (the bins below min_count stay 0, and the cut reads none up to min_count)
  {
    const uint own = histogram[tid];
    if (own > 0) histogram[tid] = own + atomic_fetch_add_explicit(&query_histogram[tid], own, memory_order_relaxed);
    else if (tid > min_count) histogram[tid] = atomic_load_explicit(&query_histogram[tid], memory_order_relaxed); // [B131]
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0)
  {
    uint sum = 0;
    uint bin = BINS - 1;
    for (; bin > min_count; --bin)
    {
      sum += histogram[bin];
      if (sum >= top_n) break;
    }
    cut_shared = max(bin, min_count);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint cut = cut_shared;

  const bool limit_ties = cut < BINS - 1;
  uint above = 0, at = 0;
  for (uint c = cells; c < cells + INDEX_CELLS; ++c)
  {
    const uint n = countAt(counters, c);
    above += (n > cut || (!limit_ties && n == cut)) ? 1u : 0u;
    at += (limit_ties && n == cut) ? 1u : 0u;
  }
  uint before = simd_prefix_exclusive_sum(at);
  if (lane == WARP - 1) histogram[warp] = before + at;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint k = 0; k < warp; ++k) before += histogram[k];

  const uint take = before >= top_n ? 0 : min(at, top_n - before);
  const uint n = above + take;
  // One reservation per threadgroup (as selectWarp()): a scan of the threads' keys, then a 32-bit CAS that never passes the
  // capacity (no 64-bit atomic add in MSL); a threadgroup whose keys do not fit sets the overflow word and writes none
  uint mine = simd_prefix_exclusive_sum(n);
  if (lane == WARP - 1) key_totals[warp] = mine + n;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint k = 0; k < warp; ++k) mine += key_totals[k];
  if (tid == 0)
  {
    uint total = 0;
    for (uint k = 0; k < INDEX_BLOCK / WARP; ++k) total += key_totals[k];
    uint reserved = total == 0 ? 0 : atomic_load_explicit(&num_keys[0], memory_order_relaxed);
    while (total != 0)
    {
      if (ulong(reserved) + total > ulong(params.capacity))
      {
        atomic_fetch_or_explicit(&num_keys[1], 1u, memory_order_relaxed);
        reserved = 0xFFFFFFFFu;
        break;
      }
      if (atomic_compare_exchange_weak_explicit(&num_keys[0], &reserved, reserved + total, memory_order_relaxed, memory_order_relaxed)) break;
    }
    base_shared = reserved;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (n == 0 || base_shared == 0xFFFFFFFFu) return;
  uint out = base_shared + mine;
  uint taken = 0;
  const uint first_peptide = job.slice << SLICE_BITS;
  for (uint c = cells; c < cells + INDEX_CELLS; ++c)
  {
    const uint count = countAt(counters, c);
    const bool tie = limit_ties && count == cut;
    if (count < cut || (tie && taken == take)) continue;
    taken += tie ? 1u : 0u;
    keys[out++] = makeKey(job.query, count, first_peptide + c);
  }
}

// ---- PeptideCounter without a fragment index: the counting kernel (peptideKernel of FragmentCounter.cu) ----
//
// Compiled in a library of its own (FragmentCounterMetal.mm) with PEPTIDE_JOB, PEPTIDE_BLOCK and WORDS: a job counts up to
// PEPTIDE_JOB peptides of one query, which generates the fragments of each peptide and looks them up among the windows of
// the query's spectrum. Apple GPUs have no fp64: the masses are summed in software (soft-fp64 below), an exact IEEE binary64
// addition with round to nearest even, and rounded to float in the same way, so every m/z is the float of the CPU and of the
// CUDA build (the sums are additions only, of the same doubles in the same order).

#ifdef PEPTIDE_JOB

#ifndef PEPTIDE_BLOCK
#define PEPTIDE_BLOCK 256
#endif

// ---- soft-fp64: Berkeley SoftFloat 3e's f64_add and f64_to_f32 (round to nearest even), on the bits of the doubles. No
// infinities or NaNs occur (masses of peptides); subnormals and signed zeros are exact all the same. ----

constant constexpr ulong F64_FRAC = 0x000FFFFFFFFFFFFFul;

inline ulong shiftRightJam64(ulong a, uint dist)
{
  return dist < 63 ? (a >> dist) | ulong((a << ((0u - dist) & 63u)) != 0) : ulong(a != 0); // [B133]
}

inline ulong roundPackF64(ulong sign, int exp, ulong sig)
{
  uint round_bits = uint(sig & 0x3FF);
  if (uint(exp) >= 0x7FDu && exp < 0) // [B134]
  {
    sig = shiftRightJam64(sig, uint(-exp));
    exp = 0;
    round_bits = uint(sig & 0x3FF);
  }
  sig = (sig + 0x200) >> 10;
  if (round_bits == 0x200) sig &= ~ulong(1); // [B135]
  if (sig == 0) exp = 0; // [B136]
  return (sign << 63) + (ulong(uint(exp)) << 52) + sig;
}

inline ulong normRoundPackF64(ulong sign, int exp, ulong sig)
{
  const int shift = int(clz(sig)) - 1;
  exp -= shift;
  if (shift >= 10 && uint(exp) < 0x7FDu) return (sign << 63) + (ulong(sig != 0 ? uint(exp) : 0u) << 52) + (sig << uint(shift - 10));
  return roundPackF64(sign, exp, sig << uint(shift));
}

inline ulong addMagsF64(ulong a, ulong b, ulong sign)
{
  int exp_a = int((a >> 52) & 0x7FF), exp_b = int((b >> 52) & 0x7FF);
  ulong sig_a = a & F64_FRAC, sig_b = b & F64_FRAC;
  const int diff = exp_a - exp_b;
  int exp_z;
  ulong sig_z;
  if (diff == 0) // [B138]
  {
    if (exp_a == 0) return a + sig_b; // [B137]
    exp_z = exp_a;
    sig_z = (0x0020000000000000ul + sig_a + sig_b) << 9;
  }
  else
  {
    sig_a <<= 9;
    sig_b <<= 9;
    if (diff < 0) // [B139]
    {
      exp_z = exp_b;
      sig_a = exp_a != 0 ? sig_a + 0x2000000000000000ul : sig_a << 1;
      sig_a = shiftRightJam64(sig_a, uint(-diff));
    }
    else
    {
      exp_z = exp_a;
      sig_b = exp_b != 0 ? sig_b + 0x2000000000000000ul : sig_b << 1;
      sig_b = shiftRightJam64(sig_b, uint(diff));
    }
    sig_z = 0x2000000000000000ul + sig_a + sig_b;
    if (sig_z < 0x4000000000000000ul) // [B140]
    {
      --exp_z;
      sig_z <<= 1;
    }
  }
  return roundPackF64(sign, exp_z, sig_z);
}

inline ulong subMagsF64(ulong a, ulong b, ulong sign)
{
  int exp_a = int((a >> 52) & 0x7FF), exp_b = int((b >> 52) & 0x7FF);
  ulong sig_a = a & F64_FRAC, sig_b = b & F64_FRAC;
  const int diff = exp_a - exp_b;
  if (diff == 0)
  {
    long sig_diff = long(sig_a) - long(sig_b);
    if (sig_diff == 0) return 0; // (+0 when rounding to nearest) [B141]
    if (exp_a != 0) --exp_a;
    if (sig_diff < 0)
    {
      sign ^= 1;
      sig_diff = -sig_diff;
    }
    int shift = int(clz(ulong(sig_diff))) - 11;
    int exp_z = exp_a - shift;
    if (exp_z < 0) // [B142]
    {
      shift = exp_a;
      exp_z = 0;
    }
    return (sign << 63) + (ulong(uint(exp_z)) << 52) + (ulong(sig_diff) << uint(shift));
  }
  sig_a <<= 10;
  sig_b <<= 10;
  int exp_z;
  ulong sig_z;
  if (diff < 0) // [B143]
  {
    sign ^= 1;
    sig_a += exp_a != 0 ? 0x4000000000000000ul : sig_a;
    sig_a = shiftRightJam64(sig_a, uint(-diff));
    sig_b |= 0x4000000000000000ul;
    exp_z = exp_b;
    sig_z = sig_b - sig_a;
  }
  else
  {
    sig_b += exp_b != 0 ? 0x4000000000000000ul : sig_b;
    sig_b = shiftRightJam64(sig_b, uint(diff));
    sig_a |= 0x4000000000000000ul;
    exp_z = exp_a;
    sig_z = sig_a - sig_b;
  }
  return normRoundPackF64(sign, exp_z - 1, sig_z);
}

/// a + b of the doubles with the bits @p a and @p b
inline ulong f64Add(ulong a, ulong b)
{
  const ulong sign_a = a >> 63;
  return sign_a == (b >> 63) ? addMagsF64(a, b, sign_a) : subMagsF64(a, b, sign_a); // [B144]
}

/// float(a) of the double with the bits @p a
inline float f64ToF32(ulong a)
{
  const uint sign = uint(a >> 63);
  int exp = int((a >> 52) & 0x7FF);
  const ulong frac = a & F64_FRAC;
  uint sig = uint(frac >> 22) | uint((frac & 0x3FFFFFul) != 0);
  if (exp == 0 && sig == 0) return as_type<float>(sign << 31); // [B145]
  if (exp == 0x7FF) return as_type<float>(sign << 31 | 0x7F800000u | (sig != 0 ? 0x400000u : 0u));
  exp -= 0x381;
  sig |= 0x40000000u;
  uint round_bits = sig & 0x7F;
  if (uint(exp) >= 0xFDu)
  {
    if (exp < 0)
    {
      const uint dist = uint(-exp);
      sig = dist < 31 ? (sig >> dist) | uint((sig << ((0u - dist) & 31u)) != 0) : uint(sig != 0);
      exp = 0;
      round_bits = sig & 0x7F;
    }
    else if (exp > 0xFD || sig + 0x40 >= 0x80000000u)
    {
      return as_type<float>(sign << 31 | 0x7F800000u);
    }
  }
  sig = (sig + 0x40) >> 7;
  if (round_bits == 0x40) sig &= ~1u; // [B146]
  if (sig == 0) exp = 0;
  return as_type<float>((sign << 31) + (uint(exp) << 23) + sig);
}

// ---- the peptides and their fragments ----

constant constexpr uint PEPTIDE_CELLS = PEPTIDE_JOB / PEPTIDE_BLOCK; // peptides per thread
constant constexpr uint SLOT_PATH = 0xFFFFFFFFu;
constant constexpr uint MAX_DECODED_LENGTH = 63;
constant constexpr uint SITE_ANYWHERE = 0, SITE_N_TERM = 1, SITE_PROTEIN_N_TERM = 2, SITE_C_TERM = 3;

struct Peptide { uint protein; uint mod_bits; ushort start; ushort length; uint mods; };
struct PeptideJob { uint query; uint first; uint count; };

/// PeptideModel of FragmentCounter.h with the bits of its doubles (the host checks the offsets)
struct Modification { ulong delta; uint site; uint pad; };
struct PeptideModel
{
  ulong residue_mass[128];
  ulong fixed_delta[128];
  ulong fixed_nterm;
  ulong fixed_cterm;
  ulong proton;
  ulong prefix_offsets[3];
  ulong suffix_offsets[4];
  uint num_prefix, num_prefix_electron;
  uint num_suffix, num_suffix_electron;
  uint min_ion_index;
  float min_mz;
  float max_mz;
  uchar clip_nterm_methionine;
  uchar pad[3];
  uint residue_mods[129];
  uint nterm_mods, cterm_mods, end_mods;
  Modification modifications[128];
};

/// The bins of the peaks (as PeptideData of FragmentCounter.cu)
struct PeptideView
{
  uint first_bin;
  uint last_bin;    ///< counted from first_bin
  uint tg_windows;  ///< windows a query may have to keep them in threadgroup memory (peptideKernel with WINDOWS_TG)
  uint pad;
};

constant uint MOD_PATH [[function_constant(0)]];   ///< 0 slots, 1 decoded (and slots for SLOT_PATH), 2 decoded only
constant bool WINDOWS_TG [[function_constant(1)]]; ///< the windows of a query in threadgroup memory (else read from the device)

/// The bin of an m/z, ascending with it
inline uint mzBin(constant PeptideView& v, float mz)
{
  if (!(mz >= 1.0f)) return 0; // [B044]
  const uint bin = as_type<uint>(mz) >> MZ_SHIFT;
  return bin <= v.first_bin ? 0 : min(bin - v.first_bin, v.last_bin); // [B045] [B046]
}

/// The peaks of a query: a bit per m/z bin, the ranks of the bounds per word of 64 bins, the bounds (threadgroup memory or
/// device memory: F)
template <typename F>
struct Peaks
{
  threadgroup const uint* bins;
  threadgroup const ushort* lo_rank;
  threadgroup const ushort* hi_rank;
  F lo;
  F hi;
  uint first_bin;
  uint last_bin;

  /// The number of windows that contain mz
  uint count(float mz) const
  {
    uint bin = 0;
    if (mz >= 1.0f)
    {
      const uint b = as_type<uint>(mz) >> MZ_SHIFT;
      bin = b <= first_bin ? 0 : min(b - first_bin, last_bin);
    }
    if (((bins[bin / 32] >> (bin % 32)) & 1) == 0) return 0; // [B049]
    const uint word = bin / 64;
    uint below = lo_rank[word]; // lower bounds <= mz
    for (const uint end = lo_rank[word + 1]; below < end && lo[below] <= mz; ++below) {} // [B050]
    uint ended = hi_rank[word]; // upper bounds < mz
    for (const uint end = hi_rank[word + 1]; ended < end && hi[ended] < mz; ++ended) {} // [B051]
    return below - ended; // [B052]
  }
};

/// Reads residues one after the other with a load per 8 of them
struct ResidueReader
{
  device const ulong* words;
  ulong word;
  ulong value;

  uint at(ulong i)
  {
    if (i / 8 != word)
    {
      word = i / 8;
      value = words[word];
    }
    return uint(value >> (8 * (i % 8))) & 0x7F; // [B060]
  }
};

struct PeptideEnds { bool first, last, protein_first, protein_last; };

inline bool applies(uint site, thread const PeptideEnds& ends)
{
  switch (site)
  {
    case SITE_ANYWHERE: return true; // [B064]
    case SITE_N_TERM: return ends.first; // [B065]
    case SITE_PROTEIN_N_TERM: return ends.first && ends.protein_first; // [B066]
    case SITE_C_TERM: return ends.last; // [B067]
    default: return ends.last && ends.protein_last; // [B068]
  }
}
inline bool active(uint bits, uint slot) { return slot < 32 && ((bits >> slot) & 1) != 0; } // [B074]

inline uint residueSlots(constant PeptideModel& model, uint aa, thread const PeptideEnds& ends)
{
  uint n = 0;
  for (uint m = model.residue_mods[aa]; m < model.residue_mods[aa + 1]; ++m) n += applies(model.modifications[m].site, ends) ? 1u : 0u;
  return n;
}
inline void applySlots(constant PeptideModel& model, uint aa, thread const PeptideEnds& ends, uint bits, uint slot, thread ulong& residue,
                       thread ulong& nterm, thread ulong& cterm)
{
  for (uint m = model.residue_mods[aa]; m < model.residue_mods[aa + 1]; ++m)
  {
    const uint site = model.modifications[m].site;
    if (!applies(site, ends)) continue;
    if (active(bits, slot))
    {
      if (site == SITE_ANYWHERE) residue = f64Add(residue, model.modifications[m].delta);
      else if (site == SITE_N_TERM || site == SITE_PROTEIN_N_TERM) nterm = f64Add(nterm, model.modifications[m].delta);
      else cterm = f64Add(cterm, model.modifications[m].delta);
    }
    ++slot;
  }
}

/// The matches of the fragments of a peptide with their m/z in [min_mz, max_mz] (the sink of the generation)
template <typename F>
struct Matches
{
  Peaks<F> peaks;
  float min_mz, max_mz;
  uint matches;

  void lookUp(ulong mass)
  {
    const float mz = f64ToF32(mass); // [B075]
    if (mz >= min_mz && mz <= max_mz) matches += peaks.count(mz); // [B071]
  }
};

/// slotFragments() + countPeptide() of FragmentCounter.cu: FragmentIndex::generatePeptidoformFragments_() with the sums in
/// its order
template <typename S>
void slotFragments(constant PeptideModel& model, device const ulong* residue_words, device const uint* protein_start,
                   threadgroup const ulong* total_mass, Peptide p, bool electron, thread S& sink)
{
  const uint num_prefix = electron ? model.num_prefix_electron : model.num_prefix; // [B072]
  const uint num_suffix = electron ? model.num_suffix_electron : model.num_suffix;
  const uint protein = protein_start[p.protein];
  const ulong begin = ulong(protein) + p.start;
  const uint length = p.length;
  const uint bits = p.mod_bits;
  ResidueReader residue_at{residue_words, ~0ul, 0};

  PeptideEnds ends{false, false, false, false};
  ulong nterm = model.fixed_nterm;
  ulong cterm = model.fixed_cterm;
  uint slot = 0;
  if (bits != 0)
  {
    ends.protein_first = p.start == 0 || (model.clip_nterm_methionine != 0 && p.start == 1 && residue_at.at(protein) == 'M'); // [B069]
    ends.protein_last = begin + length == ulong(protein_start[p.protein + 1]);
    for (uint m = model.nterm_mods; m < model.cterm_mods; ++m)
    {
      if (model.modifications[m].site == SITE_PROTEIN_N_TERM && !ends.protein_first) continue;
      if (active(bits, slot)) nterm = f64Add(nterm, model.modifications[m].delta);
      ++slot;
    }
  }

  ulong prefix = 0;
  for (uint i = 0; i < length; ++i)
  {
    if (bits == 0 && i + 1 == length) break; // [B061]
    const uint aa = residue_at.at(begin + i);
    ulong mass = total_mass[aa];
    if (bits != 0 && model.residue_mods[aa] != model.residue_mods[aa + 1]) // [B062]
    {
      ends.first = i == 0;
      ends.last = i + 1 == length;
      ulong delta = model.fixed_delta[aa];
      applySlots(model, aa, ends, bits, slot, delta, nterm, cterm);
      slot += residueSlots(model, aa, ends);
      mass = f64Add(model.residue_mass[aa], delta);
    }
    if (i == 0) prefix = f64Add(model.proton, nterm); // [B063]
    if (i + 1 == length) break;
    prefix = f64Add(prefix, mass);
    if (i + 1 <= model.min_ion_index) continue; // [B070]
    for (uint k = 0; k < num_prefix; ++k) sink.lookUp(f64Add(prefix, model.prefix_offsets[k]));
  }
  if (bits != 0)
  {
    uint end_slot = slot;
    for (uint m = model.cterm_mods; m < model.end_mods; ++m)
    {
      if (model.modifications[m].site == 4 /* PROTEIN_C_TERM */ && !ends.protein_last) continue;
      if (active(bits, end_slot)) cterm = f64Add(cterm, model.modifications[m].delta);
      ++end_slot;
    }
  }

  ulong suffix = f64Add(model.proton, cterm);
  ulong ignored = 0;
  for (uint i = 0; i + 1 < length; ++i)
  {
    const uint j = length - 1 - i;
    const uint aa = residue_at.at(begin + j);
    ulong mass = total_mass[aa];
    if (bits != 0 && model.residue_mods[aa] != model.residue_mods[aa + 1])
    {
      ends.first = false;
      ends.last = i == 0;
      slot -= residueSlots(model, aa, ends); // [B073]
      ulong delta = model.fixed_delta[aa];
      applySlots(model, aa, ends, bits, slot, delta, ignored, ignored);
      mass = f64Add(model.residue_mass[aa], delta);
    }
    suffix = f64Add(suffix, mass);
    if (i + 1 <= model.min_ion_index) continue;
    for (uint k = 0; k < num_suffix; ++k) sink.lookUp(f64Add(suffix, model.suffix_offsets[k]));
  }
}

template <typename F>
uint countPeptide(constant PeptideModel& model, device const ulong* residue_words, device const uint* protein_start,
                  threadgroup const ulong* total_mass, Peptide p, bool electron, thread Matches<F>& sink)
{
  sink.matches = 0;
  slotFragments(model, residue_words, protein_start, total_mass, p, electron, sink);
  return sink.matches; // [B090]
}

/// decodedFragments() + countDecoded() of FragmentCounter.cu for decoded modifications (not SLOT_PATH): the same sums in
/// the same order. A residue mass with a modification is residue_mass + (fixed_delta + delta).
template <typename F>
uint countDecoded(constant PeptideModel& model, device const ulong* residue_words, device const uint* protein_start,
                  threadgroup const ulong* total_mass, Peptide p, bool electron, thread Matches<F>& sink)
{
  const uint num_prefix = electron ? model.num_prefix_electron : model.num_prefix;
  const uint num_suffix = electron ? model.num_suffix_electron : model.num_suffix;
  const ulong begin = ulong(protein_start[p.protein]) + p.start;
  const uint length = p.length;
  const uint mods = p.mods;
  ResidueReader residue_at{residue_words, ~0ul, 0};
  sink.matches = 0;

  uint ahead = mods >> 6 & 3, next = mods >> 8; // the modified residues ahead, the next one in the low byte
  ulong prefix = 0;
  for (uint i = 0; i + 1 < length; ++i)
  {
    const uint aa = residue_at.at(begin + i);
    ulong mass = total_mass[aa];
    if (ahead != 0 && (next & 0xFF) >> 2 == i) // [B087]
    {
      mass = f64Add(model.residue_mass[aa], f64Add(model.fixed_delta[aa], model.modifications[model.residue_mods[aa] + (next & 3)].delta));
      next >>= 8;
      --ahead;
    }
    if (i == 0)
    {
      ulong nterm = model.fixed_nterm;
      const uint code = mods & 7;
      if (code != 0) nterm = f64Add(nterm, model.modifications[code < 4 ? model.nterm_mods + code - 1 : model.residue_mods[aa] + code - 4].delta); // [B088]
      prefix = f64Add(model.proton, nterm);
    }
    prefix = f64Add(prefix, mass);
    if (i + 1 <= model.min_ion_index) continue; // [B089]
    for (uint k = 0; k < num_prefix; ++k) sink.lookUp(f64Add(prefix, model.prefix_offsets[k]));
  }

  ulong cterm = model.fixed_cterm;
  const uint code = mods >> 3 & 7;
  if (code != 0)
  {
    const uint aa = residue_at.at(begin + length - 1);
    cterm = f64Add(cterm, model.modifications[code < 4 ? model.cterm_mods + code - 1 : model.residue_mods[aa] + code - 4].delta);
  }
  ulong suffix = f64Add(model.proton, cterm);
  uint left = mods >> 6 & 3; // the modified residues ahead from the right: the next one is byte left - 1
  for (uint i = 0; i + 1 < length; ++i)
  {
    const uint j = length - 1 - i;
    const uint aa = residue_at.at(begin + j);
    ulong mass = total_mass[aa];
    const uint residue = mods >> (8 * left);
    if (left != 0 && (residue & 0xFF) >> 2 == j)
    {
      mass = f64Add(model.residue_mass[aa], f64Add(model.fixed_delta[aa], model.modifications[model.residue_mods[aa] + (residue & 3)].delta));
      --left;
    }
    suffix = f64Add(suffix, mass);
    if (i + 1 <= model.min_ion_index) continue;
    for (uint k = 0; k < num_suffix; ++k) sink.lookUp(f64Add(suffix, model.suffix_offsets[k]));
  }
  return sink.matches;
}

/// The counts of the peptides of a job, thread @p tid's ones at k * PEPTIDE_BLOCK + tid (neighbouring lanes take neighbouring
/// peptides, which have about the same length)
template <typename F>
void countCells(constant PeptideModel& model, device const Peptide* peptides, device const ulong* residues, device const uint* protein_start,
                threadgroup const ulong* total_mass, PeptideJob job, bool electron, Peaks<F> peaks, threadgroup ushort* counts, uint tid)
{
  Matches<F> sink{peaks, model.min_mz, model.max_mz, 0};
  for (uint k = 0; k < PEPTIDE_CELLS; ++k)
  {
    const uint i = k * PEPTIDE_BLOCK + tid;
    uint count = 0;
    if (i < job.count) // [B053]
    {
      const Peptide p = peptides[job.first + i];
      if (MOD_PATH == 0 || (MOD_PATH == 1 && p.mods == SLOT_PATH)) count = countPeptide(model, residues, protein_start, total_mass, p, electron, sink); // [B054] [B055]
      else count = countDecoded(model, residues, protein_start, total_mass, p, electron, sink); // [B056]
    }
    counts[i] = ushort(count); // [B057]
  }
}

/// One threadgroup per PeptideJob: the counts of up to PEPTIDE_JOB peptides of a query, then the keys of the candidates that
/// can be in its top n (peptideKernel + selectCandidates of FragmentCounter.cu)
[[max_total_threads_per_threadgroup(PEPTIDE_BLOCK)]]
kernel void peptideKernel(constant PeptideModel& model [[buffer(0)]],
                          device const Peptide* peptides [[buffer(1)]],
                          device const ulong* residues [[buffer(2)]],
                          device const uint* protein_start [[buffer(3)]],
                          constant PeptideView& view [[buffer(4)]],
                          device const PeptideJob* jobs [[buffer(5)]],
                          device const ElectronQuery* queries [[buffer(6)]],
                          device const float* window_lo [[buffer(7)]],
                          device const float* window_hi [[buffer(8)]],
                          constant CountParams& params [[buffer(9)]],
                          device atomic_uint* query_histograms [[buffer(10)]],
                          device ulong* keys [[buffer(11)]],
                          device atomic_uint* num_keys [[buffer(12)]], ///< [0]: keys reserved, [1]: overflow (capacity passed)
                          threadgroup float* tg_windows [[threadgroup(0)]], ///< (WINDOWS_TG) [2 * view.tg_windows]: lo, then hi
                          uint group [[threadgroup_position_in_grid]],
                          uint tid [[thread_position_in_threadgroup]])
{
  threadgroup ulong total_mass[128];
  threadgroup uint bins[2 * WORDS];             // a bit per m/z bin: a window overlaps it
  threadgroup ushort lo_rank[WORDS + 1];        // per word of 64 bins: the lower bounds in the words before
  threadgroup ushort hi_rank[WORDS + 1];        // likewise of the upper bounds
  threadgroup ushort counts[PEPTIDE_JOB];
  threadgroup uint histogram[BINS];
  threadgroup uint cut_shared;
  threadgroup uint key_totals[PEPTIDE_BLOCK / WARP];
  threadgroup uint base_shared;

  const PeptideJob job = jobs[params.job_offset + group];
  const ElectronQuery query = queries[job.query];
  const uint num_windows = query.window_end - query.window_begin;
  device const float* lo_device = window_lo + query.sorted;
  device const float* hi_device = window_hi + query.sorted;
  threadgroup float* lo_tg = tg_windows;
  threadgroup float* hi_tg = tg_windows + view.tg_windows;
  const uint lane = tid % WARP;
  const uint warp = tid / WARP;

  for (uint i = tid; i < 128; i += PEPTIDE_BLOCK) total_mass[i] = f64Add(model.residue_mass[i], model.fixed_delta[i]);
  for (uint i = tid; i < 2 * WORDS; i += PEPTIDE_BLOCK) bins[i] = 0;
  if (WINDOWS_TG) // [B043]
  {
    for (uint i = tid; i < num_windows; i += PEPTIDE_BLOCK)
    {
      lo_tg[i] = lo_device[i];
      hi_tg[i] = hi_device[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // the bins of the windows: lo[i] and hi[i], both sorted, cover what the windows cover
  for (uint i = tid; i < num_windows; i += PEPTIDE_BLOCK)
  {
    const uint last = mzBin(view, hi_device[i]);
    for (uint b = mzBin(view, lo_device[i]); b <= last; b = (b / 32 + 1) * 32) // [B047]
    {
      const uint upto = min(last, b | 31u) % 32;
      atomic_fetch_or_explicit((threadgroup atomic_uint*)&bins[b / 32], (0xFFFFFFFFu << (b % 32)) & (0xFFFFFFFFu >> (31 - upto)),
                               memory_order_relaxed);
    }
  }
  for (uint w = tid; w <= WORDS; w += PEPTIDE_BLOCK) // [B048]
  {
    uint first = 0, last = num_windows;
    while (first < last)
    {
      const uint mid = (first + last) / 2;
      if (mzBin(view, lo_device[mid]) / 64 < w) first = mid + 1; else last = mid;
    }
    lo_rank[w] = ushort(first);
    first = 0;
    last = num_windows;
    while (first < last)
    {
      const uint mid = (first + last) / 2;
      if (mzBin(view, hi_device[mid]) / 64 < w) first = mid + 1; else last = mid;
    }
    hi_rank[w] = ushort(first);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const bool electron = query.electron != 0; // [B058]
  if (WINDOWS_TG)
  {
    const Peaks<threadgroup const float*> peaks{bins, lo_rank, hi_rank, lo_tg, hi_tg, view.first_bin, view.last_bin};
    countCells(model, peptides, residues, protein_start, total_mass, job, electron, peaks, counts, tid);
  }
  else // [B042]
  {
    const Peaks<device const float*> peaks{bins, lo_rank, hi_rank, lo_device, hi_device, view.first_bin, view.last_bin};
    countCells(model, peptides, residues, protein_start, total_mass, job, electron, peaks, counts, tid);
  }
  for (uint i = tid; i < BINS; i += PEPTIDE_BLOCK) histogram[i] = 0; // (a threadgroup may have fewer threads than bins)
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // ---- selectCandidates<PEPTIDE_CELLS> (as in indexKernel: one key reservation per threadgroup) ----
  const uint top_n = params.top_n;
  const uint min_count = params.min_count;
  const uint cells = tid * PEPTIDE_CELLS;
  for (uint c = cells; c < cells + PEPTIDE_CELLS; ++c)
  {
    const uint n = counts[c];
    if (n >= min_count) atomic_fetch_add_explicit((threadgroup atomic_uint*)&histogram[min(n, BINS - 1)], 1u, memory_order_relaxed); // [B092]
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device atomic_uint* query_histogram = query_histograms + ulong(job.query) * BINS;
  for (uint i = tid; i < BINS; i += PEPTIDE_BLOCK)
  {
    const uint own = histogram[i];
    histogram[i] = own + atomic_fetch_add_explicit(&query_histogram[i], own, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0)
  {
    uint sum = 0;
    uint bin = BINS - 1;
    for (; bin > min_count; --bin)
    {
      sum += histogram[bin];
      if (sum >= top_n) break; // [B093]
    }
    cut_shared = max(bin, min_count);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint cut = cut_shared;

  const bool limit_ties = cut < BINS - 1;
  uint above = 0, at = 0;
  for (uint c = cells; c < cells + PEPTIDE_CELLS; ++c)
  {
    const uint n = counts[c];
    above += (n > cut || (!limit_ties && n == cut)) ? 1u : 0u;
    at += (limit_ties && n == cut) ? 1u : 0u;
  }
  uint before = simd_prefix_exclusive_sum(at);
  if (lane == WARP - 1) histogram[warp] = before + at;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint k = 0; k < warp; ++k) before += histogram[k];

  const uint take = before >= top_n ? 0 : min(at, top_n - before); // [B094]
  const uint n = above + take;
  uint mine = simd_prefix_exclusive_sum(n);
  if (lane == WARP - 1) key_totals[warp] = mine + n;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint k = 0; k < warp; ++k) mine += key_totals[k];
  if (tid == 0)
  {
    uint total = 0;
    for (uint k = 0; k < PEPTIDE_BLOCK / WARP; ++k) total += key_totals[k];
    uint reserved = total == 0 ? 0 : atomic_load_explicit(&num_keys[0], memory_order_relaxed);
    while (total != 0)
    {
      if (ulong(reserved) + total > ulong(params.capacity)) // [B095]
      {
        atomic_fetch_or_explicit(&num_keys[1], 1u, memory_order_relaxed);
        reserved = 0xFFFFFFFFu;
        break;
      }
      if (atomic_compare_exchange_weak_explicit(&num_keys[0], &reserved, reserved + total, memory_order_relaxed, memory_order_relaxed)) break; // [B059]
    }
    base_shared = reserved;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (n == 0 || base_shared == 0xFFFFFFFFu) return; // [B096]
  uint out = base_shared + mine;
  uint taken = 0;
  for (uint c = cells; c < cells + PEPTIDE_CELLS; ++c)
  {
    const uint count = counts[c];
    const bool tie = limit_ties && count == cut;
    if (count < cut || (tie && taken == take)) continue;
    taken += tie ? 1u : 0u;
    keys[out++] = makeKey(job.query, count, job.first + c);
  }
}

// ---- the fragment index built on the GPU: buildIndexOnGpu() of FragmentCounterMetal.mm ----
// A threadgroup of 256 threads per slice; thread t generates the peptides [32 t, 32 t + 32) of the slice in order (a
// block). Every loop is bounded by the slice (8,192 peptides, their entries, the bins of a row) and the loops over
// peptides, tiles and entries also poll the cancel word the host sets past its timeout.
// - binCountKernel (pass 1): counts the fragments per m/z bin in the slice's row (device memory, two 16-bit counters per
//   word) and per block, turns the row into the bin starts within each group, writes the group starts and the slice's
//   number of entries.
// - binFillKernel (pass 2): (A) each thread writes the entries of its block in peptide order, each with its bin, at the
//   block's start in scratch: the slice's entries in peptide order (the order of the CPU build within a bin). (B) a stable
//   split of these into 256 buckets of about equal size (a bucket: consecutive bins), tiles of 2,048 entries, ranks by
//   simd_ballot. (C) a thread per bucket places its entries, in their order, at the cursor of their bin. No atomics on
//   the entries, no sort: the work of a thread is linear in its block, the slice's entries / 256 and its bucket.

/// Mirrors BuildView of FragmentCounterMetal.mm
struct BuildView
{
  uint first;         ///< the slice of threadgroup 0
  uint bin0;
  uint num_bins;
  uint bin_row;
  uint num_groups;
  float min_mz;
  float max_mz;
  uint pad;
  ulong num_peptides;
  ulong entry_base;   ///< binFillKernel: the first entry of slice first (the scratch holds the entries from there)
};

constant constexpr uint BUILD_BIN_OVERFLOW = 1, BUILD_GROUP_OVERFLOW = 2, BUILD_MISMATCH = 8;
constant constexpr uint BUILD_THREADS = 256;                    // per threadgroup (checked by the host)
constant constexpr uint BUILD_SIMDS = BUILD_THREADS / WARP;
constant constexpr uint BUILD_BLOCK = SLICE / BUILD_THREADS;   // peptides of a thread
constant constexpr uint BUILD_BUCKETS = BUILD_THREADS;
constant constexpr uint BUILD_TILE_STEPS = 8;                   // entries of a lane per tile
constant constexpr uint BUILD_POLL = 4096;                      // entries between two polls of the cancel word

/// The first entry of a bin within its slice
inline uint binStart(threadgroup const uint* groups, device const ushort* starts, uint bin) { return groups[bin >> GROUP_BITS] + uint(starts[bin]); }

inline bool cancelled(device atomic_uint* cancel) { return atomic_load_explicit(cancel, memory_order_relaxed) != 0; }

/// The sink of pass 1: counts a fragment in its bin and in the block
struct BinCounter
{
  device atomic_uint* counters;
  uint bin0;
  float min_mz, max_mz;
  bool overflow;
  uint n;

  void lookUp(ulong mass)
  {
    const float mz = f64ToF32(mass);
    if (!(mz >= min_mz && mz <= max_mz)) return;
    const uint bin = (as_type<uint>(mz) >> MZ_SHIFT) - bin0;
    const uint shift = 16 * (bin & 1);
    const uint old = atomic_fetch_add_explicit(&counters[bin / 2], 1u << shift, memory_order_relaxed);
    overflow = overflow || ((old >> shift) & 0xFFFFu) == 0xFFFFu;
    ++n;
  }
};

/// The sink of pass 2 (A): the entry and its bin, in the order of generation, at the next place of the block
struct BinWriter
{
  device ulong* out;
  uint at, end;
  uint bin0;
  float min_mz, max_mz;
  uint local;

  void lookUp(ulong mass)
  {
    const float mz = f64ToF32(mass);
    if (!(mz >= min_mz && mz <= max_mz)) return;
    const uint bits = as_type<uint>(mz);
    const uint bin = (bits >> MZ_SHIFT) - bin0;
    if (at < end) out[at] = ulong(bin) << 32 | ((bits & ((1u << MZ_SHIFT) - 1)) | local << MZ_SHIFT | (bin & (GROUP - 1)) << (MZ_SHIFT + SLICE_BITS)); // [B119]
    ++at;
  }
};

kernel void binCountKernel(constant PeptideModel& model [[buffer(0)]],
                           device const Peptide* peptides [[buffer(1)]],  ///< those of the slices of this dispatch
                           device const ulong* residues [[buffer(2)]],
                           device const uint* protein_start [[buffer(3)]],
                           constant BuildView& v [[buffer(4)]],
                           device uint* bin_start [[buffer(5)]],   ///< the rows of bin starts as words of two
                           device uint* group_start [[buffer(6)]],
                           device uint* slice_count [[buffer(7)]],
                           device atomic_uint* error [[buffer(8)]],
                           device uint* block_total [[buffer(9)]], ///< [slice * 256 + block]: its entries
                           device atomic_uint* cancel [[buffer(10)]],
                           threadgroup uint* group_total [[threadgroup(0)]], ///< [num_groups]
                           uint group [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint simd [[simdgroup_index_in_threadgroup]])
{
  threadgroup ulong total_mass[128];
  threadgroup atomic_uint errors;
  threadgroup uint stop;
  const uint s = v.first + group;
  const uint words = v.bin_row / 2;
  device uint* row = bin_start + ulong(s) * words;
  for (uint i = tid; i < 128; i += BUILD_THREADS) total_mass[i] = f64Add(model.residue_mass[i], model.fixed_delta[i]);
  for (uint i = tid; i < words; i += BUILD_THREADS) row[i] = 0;
  if (tid == 0) atomic_store_explicit(&errors, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  const ulong first = ulong(s) << SLICE_BITS;
  const uint n = uint(min(ulong(SLICE), v.num_peptides - first));
  BinCounter counter{(device atomic_uint*)row, v.bin0, v.min_mz, v.max_mz, false, 0};
  device const Peptide* mine = peptides + (ulong(group) << SLICE_BITS);
  for (uint p = tid * BUILD_BLOCK, end = min(p + BUILD_BLOCK, n); p < end; ++p) // [B114]
  {
    if (cancelled(cancel)) break;
    slotFragments(model, residues, protein_start, total_mass, mine[p], false, counter); // [B115]
  }
  block_total[ulong(s) * BUILD_THREADS + tid] = counter.n;
  if (counter.overflow) atomic_fetch_or_explicit(&errors, BUILD_BIN_OVERFLOW, memory_order_relaxed); // [B116]
  if (tid == 0) stop = cancelled(cancel) ? 1u : 0u;
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (stop != 0) return; // (the same for the whole threadgroup) [B123]

  // the bin starts within each group: a simdgroup per group, a lane per word of two bins
  for (uint g = simd; g < v.num_groups; g += BUILD_SIMDS)
  {
    const uint word = row[g * WARP + lane];
    const uint first_bin = word & 0xFFFFu, pair = first_bin + (word >> 16);
    const uint sum = simd_prefix_inclusive_sum(pair);
    const uint before = sum - pair;
    row[g * WARP + lane] = (before & 0xFFFFu) | ((before + first_bin) & 0xFFFFu) << 16;
    if (lane == WARP - 1)
    {
      group_total[g] = sum;
      if (sum > 0xFFFFu) atomic_fetch_or_explicit(&errors, BUILD_GROUP_OVERFLOW, memory_order_relaxed); // [B117]
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // the group starts within the slice: the first simdgroup, a lane per run of groups
  if (simd == 0)
  {
    const uint per = (v.num_groups + WARP - 1) / WARP;
    const uint lo = min(lane * per, v.num_groups), hi = min(lo + per, v.num_groups);
    uint own = 0;
    for (uint g = lo; g < hi; ++g) own += group_total[g]; // [B118]
    uint at = simd_prefix_exclusive_sum(own);
    device uint* groups = group_start + ulong(s) * v.num_groups;
    for (uint g = lo; g < hi; ++g)
    {
      groups[g] = at;
      at += group_total[g];
    }
    if (lane == WARP - 1)
    {
      slice_count[s] = at;
      const uint e = atomic_load_explicit(&errors, memory_order_relaxed);
      if (e != 0) atomic_fetch_or_explicit(error, e, memory_order_relaxed);
    }
  }
}

kernel void binFillKernel(constant PeptideModel& model [[buffer(0)]],
                          device const Peptide* peptides [[buffer(1)]],  ///< those of the slices of this dispatch
                          device const ulong* residues [[buffer(2)]],
                          device const uint* protein_start [[buffer(3)]],
                          constant BuildView& v [[buffer(4)]],
                          device const uint* bin_start [[buffer(5)]],
                          device const uint* group_start [[buffer(6)]],
                          device const ulong* entry_offset [[buffer(7)]],
                          device uint* all_entries [[buffer(8)]],
                          device const uint* block_total [[buffer(9)]],
                          device ulong* scratch_a [[buffer(10)]],  ///< the entries of the dispatch's slices in peptide order
                          device ulong* scratch_b [[buffer(11)]],  ///< the same split into buckets
                          device uint* cursors [[buffer(12)]],     ///< a row of bins per threadgroup of the dispatch
                          device atomic_uint* error [[buffer(13)]],
                          device atomic_uint* cancel [[buffer(14)]],
                          threadgroup uint* groups [[threadgroup(0)]], ///< [num_groups]
                          uint group [[threadgroup_position_in_grid]],
                          uint tid [[thread_position_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint simd [[simdgroup_index_in_threadgroup]])
{
  threadgroup ulong total_mass[128];
  threadgroup uint block_at[BUILD_THREADS + 1];
  threadgroup uint warp_count[BUILD_SIMDS][BUILD_BUCKETS];
  threadgroup uint bucket_lo[BUILD_BUCKETS + 1];  // the first entry of each bucket (within the slice)
  threadgroup uint bucket_bin[BUILD_BUCKETS + 1]; // its first bin
  threadgroup uint bucket_at[BUILD_BUCKETS];
  threadgroup uint stop;
  const uint s = v.first + group;
  device const ushort* starts = (device const ushort*)(bin_start + ulong(s) * (v.bin_row / 2));
  device const uint* group_row = group_start + ulong(s) * v.num_groups;
  for (uint i = tid; i < 128; i += BUILD_THREADS) total_mass[i] = f64Add(model.residue_mass[i], model.fixed_delta[i]);
  for (uint g = tid; g < v.num_groups; g += BUILD_THREADS) groups[g] = group_row[g];
  block_at[tid] = block_total[ulong(s) * BUILD_THREADS + tid];
  for (uint w = 0; w < BUILD_SIMDS; ++w) warp_count[w][tid] = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // the blocks' starts: the first simdgroup, a lane per 8 blocks
  if (simd == 0)
  {
    constexpr uint PER = BUILD_THREADS / WARP;
    uint own = 0;
    for (uint b = lane * PER; b < lane * PER + PER; ++b) own += block_at[b];
    uint at = simd_prefix_exclusive_sum(own);
    for (uint b = lane * PER; b < lane * PER + PER; ++b)
    {
      const uint here = block_at[b];
      block_at[b] = at;
      at += here;
    }
    if (lane == WARP - 1) block_at[BUILD_THREADS] = at;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong offset = entry_offset[s];
  const uint total = uint(entry_offset[s + 1] - offset);
  device uint* entries = all_entries + offset;
  device ulong* a = scratch_a + (offset - v.entry_base);
  device ulong* b = scratch_b + (offset - v.entry_base);

  // (A) the entries of the block in peptide order
  {
    const ulong first = ulong(s) << SLICE_BITS;
    const uint n = uint(min(ulong(SLICE), v.num_peptides - first));
    device const Peptide* mine = peptides + (ulong(group) << SLICE_BITS);
    BinWriter writer{a, block_at[tid], min(block_at[tid + 1], total), v.bin0, v.min_mz, v.max_mz, 0};
    for (uint p = tid * BUILD_BLOCK, end = min(p + BUILD_BLOCK, n); p < end; ++p)
    {
      if (cancelled(cancel)) break;
      writer.local = p;
      slotFragments(model, residues, protein_start, total_mass, mine[p], false, writer);
    }
    if (writer.at != writer.end && !cancelled(cancel)) atomic_fetch_or_explicit(error, BUILD_MISMATCH, memory_order_relaxed); // [B121]
  }
  // the buckets: bucket k holds the bins b with floor(start(b) * 256 / total) = k (whole bins, consecutive)
  {
    const ulong target = ulong(tid) * total;
    uint lo = 0, hi = v.num_bins;
    while (lo < hi) // (at most 18 steps)
    {
      const uint mid = (lo + hi) / 2;
      if (ulong(binStart(groups, starts, mid)) * BUILD_BUCKETS >= target) hi = mid;
      else lo = mid + 1;
    }
    bucket_bin[tid] = lo;
    bucket_lo[tid] = bucket_at[tid] = binStart(groups, starts, lo);
    if (tid == 0)
    {
      bucket_bin[BUILD_BUCKETS] = v.num_bins;
      bucket_lo[BUILD_BUCKETS] = total;
      stop = cancelled(cancel) || (atomic_load_explicit(error, memory_order_relaxed) & BUILD_MISMATCH) != 0 ? 1u : 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (stop != 0) return;

  // (B) the stable split into the buckets: a tile of 2,048 entries, simdgroup w takes [256 w, 256 w + 256) of it, a lane an
  // entry per step; an entry's rank: the entries of its bucket in the simdgroups before, in the steps before, in the lanes before
  for (uint tile = 0; tile < total; tile += BUILD_THREADS * BUILD_TILE_STEPS)
  {
    ulong item[BUILD_TILE_STEPS];
    uint bucket[BUILD_TILE_STEPS], rank[BUILD_TILE_STEPS];
    for (uint k = 0; k < BUILD_TILE_STEPS; ++k)
    {
      const uint i = tile + simd * (WARP * BUILD_TILE_STEPS) + k * WARP + lane;
      const bool valid = i < total;
      const ulong it = valid ? a[i] : 0;
      uint bk = BUILD_BUCKETS;
      if (valid) bk = min(BUILD_BUCKETS - 1, uint(ulong(binStart(groups, starts, uint(it >> 32))) * BUILD_BUCKETS / total));
      uint peers = uint(static_cast<simd_vote::vote_t>(simd_ballot(valid)));
      for (uint bit = 0; bit < 9; ++bit)
      {
        const bool set = ((bk >> bit) & 1) != 0;
        const uint vote = uint(static_cast<simd_vote::vote_t>(simd_ballot(set)));
        peers &= set ? vote : ~vote;
      }
      const uint leader = peers != 0 ? ctz(peers) : 0;
      const uint before = (valid && lane == leader) ? warp_count[simd][bk] : 0;
      const uint at = simd_shuffle(before, ushort(leader));
      item[k] = it;
      bucket[k] = bk;
      rank[k] = at + popcount(peers & ((1u << lane) - 1u));
      if (valid && lane == leader) warp_count[simd][bk] = at + popcount(peers);
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      uint run = bucket_at[tid]; // (thread k: bucket k)
      for (uint w = 0; w < BUILD_SIMDS; ++w)
      {
        const uint c = warp_count[w][tid];
        warp_count[w][tid] = run;
        run += c;
      }
      bucket_at[tid] = run;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < BUILD_TILE_STEPS; ++k)
    {
      if (bucket[k] < BUILD_BUCKETS) b[warp_count[simd][bucket[k]] + rank[k]] = item[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint w = 0; w < BUILD_SIMDS; ++w) warp_count[w][tid] = 0;
    if (tid == 0) stop = cancelled(cancel) ? 1u : 0u;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (stop != 0) return;
  }

  // (C) a thread per bucket: its entries, in their order, at the cursor of their bin
  {
    device uint* cursor = cursors + ulong(group) * v.bin_row;
    const uint b0 = bucket_bin[tid], b1 = bucket_bin[tid + 1];
    for (uint bin = b0; bin < b1; ++bin)
    {
      if ((bin - b0) % BUILD_POLL == BUILD_POLL - 1 && cancelled(cancel)) return;
      cursor[bin] = binStart(groups, starts, bin);
    }
    const uint lo = bucket_lo[tid], hi = bucket_lo[tid + 1];
    for (uint i = lo; i < hi; ++i)
    {
      if ((i - lo) % BUILD_POLL == BUILD_POLL - 1 && cancelled(cancel)) return;
      const ulong it = b[i];
      const uint bin = uint(it >> 32);
      if (bin < b0 || bin >= b1) // (cannot happen with consistent rows) [B122]
      {
        atomic_fetch_or_explicit(error, BUILD_MISMATCH, memory_order_relaxed);
        return;
      }
      const uint at = cursor[bin]++; // [B120]
      if (at < total) entries[at] = uint(it);
    }
  }
}

#endif // PEPTIDE_JOB
