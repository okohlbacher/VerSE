// Copyright (c) 2002-present, The OpenMS Team -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer:  $
// $Authors: Oliver Kohlbacher $
// --------------------------------------------------------------------------

#include <OpenMS/ANALYSIS/ID/VERSE/VerSEResources.h>

#include <OpenMS/CONCEPT/LogStream.h>
#include <OpenMS/FORMAT/FileHandler.h>
#include <OpenMS/KERNEL/MSExperiment.h>
#include <OpenMS/SYSTEM/PathUtils.h>
#include <OpenMS/SYSTEM/SysInfo.h>

#include <algorithm>
#include <filesystem>
#include <functional>
#include <limits>
#include <numeric>
#include <string>

#ifdef __APPLE__
#include <sys/sysctl.h>
#endif


namespace OpenMS
{
  namespace
  {
    /// (0: unknown; none left is 1)
    size_t memoryLeft(std::string& source)
    {
      size_t kb = 0;
      return SysInfo::getAvailableMemory(kb, source) ? std::max<size_t>(kb * 1024, 1) : 0;
    }

    double gib(const size_t bytes) { return double(bytes) / double(size_t(1) << 30); }

    Size readsAtATime(const Size files, const Size threads) { return files >= 8 ? std::clamp<Size>(std::min(files / 4, threads / 9), 2, 10) : 1; }

    // The most threads that a search of several files with @p threads threads has: those of the calling thread, the build of the
    // index and three searches with all threads (CPU), a quarter each for a single reader and the release of hits, up to eight per reader ahead, the writers; and
    // for each file in flight a third of the threads and the feeder of its query (VerSEAlgorithm::scoreSpectraAgainstIndex_()).
    Size threadsTaken(const Size threads, const Size reads, const Size files_in_flight)
    {
      return threads * 9 / 2 + 8 * reads + 16 + files_in_flight * (threads / 3 + VerSEResources::feederThreads(static_cast<int>(threads)));
    }
  }

  int VerSEResources::feederThreads(const int threads) { return std::min(threads, std::max(16, threads / 6)); }

  bool VerSEResources::hostIndexFits(const size_t num_fragments, const size_t beside_peptides, const size_t spectra, const size_t memory)
  {
    const size_t index = hostIndexMemory(num_fragments, beside_peptides), usable = memory - reserve(memory);
    return memory > 0 && index <= usable && spectra <= usable - index;
  }

  bool VerSEResources::hostIndexPays(const double seconds_left, const size_t num_fragments, const Size threads)
  {
    constexpr double fragments_per_second = 27e6; // of one thread (A30 nodes: 13.13e9 fragments in 8.7 s with 56 threads, in 14.7 s with 28)
    return seconds_left > double(num_fragments) / (fragments_per_second * double(threads));
  }

  size_t VerSEResources::hostIndexMemory(const size_t num_fragments, const size_t beside_peptides)
  {
    // what the fragments take on the host, and its index of the peptides more than that of the device
    return indexMemory({beside_peptides, num_fragments, 0}, false) - indexMemory({beside_peptides, 0, 0}, true);
  }

  bool VerSEResources::indexOnGPU()
  {
#ifdef __APPLE__
    int performance_cores = 0;
    size_t length = sizeof(performance_cores);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &performance_cores, &length, nullptr, 0) == 0) return performance_cores <= 16;
#endif
    return true;
  }

  Size VerSEResources::threadsWithin(Size threads, const Size startable)
  {
    while (threads > 1 && threadsTaken(threads, readsAtATime(1000, threads), 1) > startable) { --threads; }
    return threads;
  }

  VerSEResources::FilesInFlight VerSEResources::filesInFlight(const Size files, const Size threads, const Size startable)
  {
    FilesInFlight limits;
    if (files == 0) { return limits; }
    // With many threads the searches take the files faster than two reads bring them. Most of the files read ahead wait: they
    // are read while the index is built, when the GPU and most CPUs have nothing else to do: a head start of some seconds. Later the
    // searches take the files as fast as they are read.
    limits.reads = readsAtATime(files, threads);
    limits.read_ahead = files >= 8 ? std::min(files / 4, 4 * limits.reads) : files >= 2 ? 1 : 0;
    limits.most = std::clamp<Size>(files - std::min(files, limits.read_ahead), 1, std::max<Size>(6, threads * 3 / 8));
    limits.few_threads = threadsTaken(threads, limits.reads, limits.most) > startable;
    while (limits.most > 1 && threadsTaken(threads, limits.reads, limits.most) > startable) { --limits.most; }
    if (limits.most >= 6) { limits.ahead = std::clamp<Size>(limits.most / 3, 2, 6); }
    return limits;
  }

  size_t VerSEResources::spectraMemory(const MSExperiment& spectra)
  {
    size_t bytes = 0;
    for (const MSSpectrum& spectrum : spectra)
    {
      bytes += sizeof(MSSpectrum) + spectrum.size() * sizeof(Peak1D);
      for (const auto& array : spectrum.getFloatDataArrays()) { bytes += array.size() * sizeof(float); }
    }
    return bytes;
  }

  size_t VerSEResources::inputBytes(const std::string& location)
  {
    const std::filesystem::path path = to_path(location);
    std::error_code error;
    if (!std::filesystem::is_directory(path, error))
    {
      const auto bytes = std::filesystem::file_size(path, error);
      return error ? 0 : static_cast<size_t>(bytes);
    }
    size_t bytes = 0;
    for (std::filesystem::recursive_directory_iterator entry(path, error), end; !error && entry != end; entry.increment(error))
    {
      std::error_code unknown;
      const auto file = entry->is_regular_file(unknown) ? entry->file_size(unknown) : 0;
      if (!unknown) { bytes += static_cast<size_t>(file); }
    }
    return bytes;
  }

  size_t VerSEResources::spectraBound(const std::vector<std::string>& files, const Size most)
  {
    std::vector<size_t> bounds;
    for (const std::string& file : files)
    {
      std::error_code error;
      std::filesystem::path path = to_path(file);
      size_t factor = 4; // (measured: 2 to 3.5 times an MS2-only mzML, 6 times an mzPeak file)
      if (std::filesystem::is_directory(path, error)) { path /= "analysis.tdf_bin"; } // Bruker .d
      else if (FileHandler::getTypeByFileName(file) == FileTypes::MZPEAK) { factor = 8; }
      const size_t bytes = std::filesystem::file_size(path, error); // (a remote location: unknown, left out)
      if (!error) { bounds.push_back(factor * bytes); }
    }
    std::sort(bounds.begin(), bounds.end(), std::greater<>());
    return std::accumulate(bounds.begin(), bounds.begin() + std::min(bounds.size(), most), size_t(0));
  }

  Size VerSEResources::filesInMemory(const size_t spectra, const size_t index, const size_t loaded)
  {
    std::string source;
    const size_t memory = memoryLeft(source), usable = memory - reserve(memory);
    const Size files = memory > 0 && spectra > 0 ? std::max<Size>(1, (usable - std::min(usable, index) + 2 * loaded) / (2 * spectra)) : 0;
    OPENMS_LOG_DEBUG << "[VerSE] The " << gib(memory) << " GiB available (" << (source.empty() ? "unknown" : source) << "): "
                     << files << " files with " << gib(spectra) << " GiB of spectra each." << std::endl;
    return files;
  }

  size_t VerSEResources::availableMemory()
  {
    std::string source;
    return memoryLeft(source);
  }

  size_t VerSEResources::indexMemory(const SearchSize& size, const bool without_fragments)
  {
#ifdef __APPLE__
    constexpr size_t gpu_bytes = 48;
#else
    constexpr size_t gpu_bytes = 40;
#endif
    // (with the bucket directories of the query: 4 bytes per 8 to 16 fragments, FragmentIndex::buildDirectories_())
    return without_fragments ? gpu_bytes * size.peptides : 48 * size.peptides + 8 * size.fragments + size.fragments / 2;
  }

  size_t VerSEResources::deviceIndexMemory(const SearchSize& size) { return 4 * size.fragments + 16 * size.peptides; }

  Size VerSEResources::databaseParts(const std::function<SearchSize(Size)>& largest_part, const size_t memory_whole, const size_t memory_parts,
                                     const bool without_fragments, const std::function<bool(const SearchSize&)>& fits_gpu, const bool gpu_only,
                                     const bool gpu_index_in_memory, const size_t reserve, const std::function<bool(const SearchSize&)>& fits_gpu_index)
  {
    constexpr Size max_parts = 256;
    const SearchSize whole = largest_part(1);
    SearchSize estimated = whole; // the largest of estimated_parts parts, as estimated last
    Size estimated_parts = 1;
    // (device_index: the GPU holds a fragment index as well, in the main memory if gpu_index_in_memory. Parts leave memory
    // unused then; the whole database does not: it is not split if it fits next to the bound of the spectra)
    const auto fits = [&](const Size parts, const bool gpu, const bool device_index)
    {
      const bool in_memory = device_index && gpu_index_in_memory;
      const size_t unused = parts > 1 ? GPU_INDEX_KEEP_FREE + reserve : 0;
      const auto holds = [&](const SearchSize& part)
      {
        return part.peptides < std::numeric_limits<uint32_t>::max() // (the index numbers them with 32 bits)
               && indexMemory(part, gpu && without_fragments) + (in_memory ? deviceIndexMemory(part) + unused : 0)
                    <= (parts == 1 ? memory_whole : memory_parts)
               && (!gpu || fits_gpu(part)) && (!device_index || !fits_gpu_index || fits_gpu_index(part));
      };
      // Asked first of an even share of the whole, which costs no estimate. With the index of the device, where the parts
      // are many: of the share of the parts estimated last, as more parts share more peptides
      const bool of_last = device_index && parts > estimated_parts;
      const SearchSize& all = of_last ? estimated : whole;
      const Size shares = of_last ? estimated_parts : 1;
      if (!holds({all.peptides * shares / parts, all.fragments * shares / parts, all.residues * shares / parts})) { return false; }
      if (parts == 1) { return true; }
      const SearchSize part = largest_part(parts);
      const auto more = [](const size_t n) { return n + n / 10; }; // (it is an estimate)
      estimated = {more(part.peptides), more(part.fragments), more(part.residues)};
      estimated_parts = parts;
      return holds(estimated);
    };
    const auto fewest = [&](const bool gpu, const Size first, const Size last, const bool device_index)
    {
      for (Size parts = first; parts <= last; ++parts) { if (fits(parts, gpu, device_index)) { return parts; } }
      return Size(0);
    };
    if (fits_gpu)
    {
      const Size parts = fewest(true, 1, max_parts, false);
      if (gpu_only || (parts > 0 && (parts <= GPU_MAX_PARTS || !fits(1, false, false))))
      {
        const bool with_index = (gpu_index_in_memory || fits_gpu_index) && without_fragments && parts > 0;
        const Size most = gpu_index_in_memory ? std::min(max_parts, GPU_INDEX_GAIN * parts) : GPU_MAX_INDEXED_PARTS;
        const Size indexed = with_index ? fewest(true, parts, most, true) : 0;
        // (no fewer fit: in the main memory, the smallest index that is worth its parts)
        return indexed > 0 ? indexed : with_index && gpu_index_in_memory ? most : parts;
      }
    }
    return fewest(false, 1, max_parts, false);
  }
}
