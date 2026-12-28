// Copyright (c) 2002-present, The OpenMS Team -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer:  $
// $Authors: Oliver Kohlbacher $
// --------------------------------------------------------------------------

#include <OpenMS/ANALYSIS/ID/VERSE/VerSEResources.h>

#include <OpenMS/CONCEPT/Exception.h>
#include <OpenMS/CONCEPT/LogStream.h>
#include <OpenMS/DATASTRUCTURES/StringUtils.h>
#include <OpenMS/FORMAT/FileHandler.h>
#include <OpenMS/KERNEL/MSExperiment.h>
#include <OpenMS/SYSTEM/PathUtils.h>
#include <OpenMS/SYSTEM/SysInfo.h>

#include <algorithm>
#include <cmath>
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
    if (sysctlbyname("hw.perflevel0.physicalcpu", &performance_cores, &length, nullptr, 0) == 0) return indexOnGPU(performance_cores);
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

  std::vector<size_t> VerSEResources::estimateSpectra(const std::vector<std::string>& files, const MSExperiment& first)
  {
    const size_t first_spectra = spectraMemory(first);
    size_t first_bytes = 0;
    std::vector<size_t> spectra;
    for (const std::string& file : files)
    {
      size_t bytes = inputBytes(file); // (a folder, Bruker .d: its files)
      if (FileHandler::getTypeByFileName(file) == FileTypes::MZPEAK) { bytes *= 5; }
      if (spectra.empty()) { first_bytes = bytes; }
      const double scale = first_bytes > 0 && bytes > 0 ? double(bytes) / double(first_bytes) : 1.0;
      spectra.push_back(std::max(size_t(double(first_spectra) * scale), bytes / 2));
    }
    return spectra;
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

  bool VerSEResources::peptidesKept(const size_t peptides, const size_t file, const Size files, const size_t room, const Size parts, const bool calibrated, const bool on_gpu)
  {
    // The groups of files if @p fit files fit into the first one. (The results of the files before cost a later group about a file.)
    // Not rounded: rounded, one more group with the peptides or without would decide, and more memory could lose them again
    const auto groups = [files](const Size fit) { return files <= fit ? 1.0 : std::max(2.0, double(files - 1) / double(fit - 1)); };
    // (the peptides take the place of whole files)
    const Size fit = room / std::max<size_t>(1, file), place = Size(std::ceil(double(peptides) / double(std::max<size_t>(1, file))));
    if (fit < place + 2) { return false; } // (a later group would have no file)
    // In builds of the index of a part: those of each group of files, and what else the group costs
    const double builds = calibrated ? 2.0 - 1.0 / double(parts) : 1.0, again = on_gpu ? 0.5 : 0.8, group = 0.25;
    const double with = groups(fit - place), without = groups(fit);
    return 1.0 + again * (with * builds - 1.0) + with * group < without * (builds + group);
  }

  size_t VerSEResources::availableMemory()
  {
    std::string source;
    return memoryLeft(source);
  }

  void VerSEResources::requireMemory(const size_t bytes, const std::string& what, const std::string& advice)
  {
    std::string source;
    const size_t memory = memoryLeft(source), slack = size_t(256) << 20;
    if (memory == 0 || bytes <= memory + slack) { return; }
    // Memory that the process has taken may be free inside it, to be used again: only more than both together is too much for certain
    size_t taken_kb = 0;
    const bool certain = source != "free system memory" && SysInfo::getProcessMemoryConsumption(taken_kb) && bytes > memory + taken_kb * 1024 + slack;
    const auto tenths = [](const size_t of) { return StringUtils::toStr(std::round(10.0 * gib(of)) / 10.0); };
    const std::string message = what + " takes at least " + tenths(bytes) + " GiB of memory, but only " + tenths(memory) + " GiB are left (" + source + "). " + advice;
    if (certain) { throw Exception::InvalidParameter(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION, message); }
    OPENMS_LOG_WARN << "[VerSE] " << message << std::endl;
  }

  size_t VerSEResources::indexMemory(const SearchSize& size, const bool without_fragments, const Platform& platform)
  {
    // (with the bucket directories of the query: 4 bytes per 8 to 16 fragments, FragmentIndex::buildDirectories_())
    return without_fragments ? platform.gpu_peptide_bytes * size.peptides : 48 * size.peptides + 8 * size.fragments + size.fragments / 2;
  }

  size_t VerSEResources::deviceIndexMemory(const SearchSize& size) { return 4 * size.fragments + 16 * size.peptides; }

  size_t VerSEResources::deviceIndexBuildMemory(const SearchSize& size)
  {
    const size_t buffers = 32 * std::min(size.peptides, size_t(1) << 25);
    return 4 * size.fragments + std::max(16 * size.peptides, 8 * size.peptides + buffers) + size.residues;
  }

  bool VerSEResources::lowMemoryPays(const SearchSize& size, const bool calibrated)
  {
    return size.candidates < (calibrated ? LOW_MEMORY_CANDIDATES_CALIBRATED : LOW_MEMORY_CANDIDATES) * double(size.peptides);
  }

  Size VerSEResources::databaseParts(const std::function<SearchSize(Size)>& largest_part, const size_t memory_whole, const size_t memory_parts,
                                     const bool without_fragments, const std::function<bool(const SearchSize&)>& fits_gpu, const bool gpu_only,
                                     const bool gpu_index_in_memory, const size_t reserve, const std::function<bool(const SearchSize&)>& fits_gpu_index,
                                     const Platform& platform)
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
      const size_t unused = parts > 1 ? platform.gpu_index_keep_free + reserve : 0;
      const auto holds = [&](const SearchSize& part)
      {
        return part.peptides < std::numeric_limits<uint32_t>::max() // (the index numbers them with 32 bits)
               && indexMemory(part, gpu && without_fragments, platform) + (in_memory ? deviceIndexMemory(part) + unused : 0)
                    <= (parts == 1 ? memory_whole : memory_parts)
               && (!gpu || fits_gpu(part)) && (!device_index || !fits_gpu_index || fits_gpu_index(part));
      };
      // It is an estimate, and the more parts, the more the largest one has above an even share: of the human proteins (unspecific, with three
      // phosphorylations) 7 % of 8 parts, 23 % of 28 and 34 % of 40. The most parts are taken with a tenth: else the database would stay whole
      const auto more = [percent = parts == 1 ? 0 : parts == max_parts ? 10 : std::min<Size>(50, std::max<Size>(10, parts))](const SearchSize& s)
      {
        return SearchSize{s.peptides + s.peptides * percent / 100, s.fragments + s.fragments * percent / 100, s.residues + s.residues * percent / 100};
      };
      // Asked first of an even share of the whole, which costs no estimate. With the index of the device, where the parts
      // are many: of the share of the parts estimated last, as more parts share more peptides
      const bool of_last = device_index && parts > estimated_parts;
      const SearchSize& all = of_last ? estimated : whole;
      const Size shares = of_last ? estimated_parts : 1;
      if (!holds(more({all.peptides * shares / parts, all.fragments * shares / parts, all.residues * shares / parts}))) { return false; }
      if (parts == 1) { return true; }
      estimated = largest_part(parts);
      estimated_parts = parts;
      return holds(more(estimated));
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
