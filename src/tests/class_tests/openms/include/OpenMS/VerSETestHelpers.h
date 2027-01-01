// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer: Oliver Kohlbacher $
// $Authors: Oliver Kohlbacher $
// --------------------------------------------------------------------------

#pragma once

// What the tests of VerSE share: generated proteins and spectra, a digest of hits, tables of cases, the memory of a pretended job.
// The same on every platform and standard library: no std:: distribution, no std::hash and no function of libm.

#include <OpenMS/ANALYSIS/ID/FragmentIndex.h>
#include <OpenMS/CHEMISTRY/AASequence.h>
#include <OpenMS/CHEMISTRY/TheoreticalSpectrumGenerator.h>
#include <OpenMS/CONCEPT/LogStream.h>
#include <OpenMS/FORMAT/FASTAFile.h>
#include <OpenMS/KERNEL/MSSpectrum.h>
#include <OpenMS/SYSTEM/SysInfo.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef _OPENMP
  #include <omp.h>
#endif

namespace OpenMS::VerSETest
{
  /// splitmix64
  class Random
  {
  public:
    explicit Random(uint64_t seed) : state_(seed) {}
    uint64_t next()
    {
      uint64_t z = (state_ += 0x9E3779B97F4A7C15ull);
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
      return z ^ (z >> 31);
    }
    size_t below(size_t n) { return size_t(next() % n); }

  private:
    uint64_t state_;
  };

  /// @p n proteins G0, G1, ... of @p length residues, each of the 20 as often
  inline std::vector<FASTAFile::FASTAEntry> proteins(Size n, Size length, uint64_t seed)
  {
    Random random(seed);
    std::vector<FASTAFile::FASTAEntry> db;
    for (Size p = 0; p < n; ++p)
    {
      std::string sequence;
      for (Size i = 0; i < length; ++i) { sequence += "ACDEFGHIKLMNPQRSTVWY"[random.below(20)]; }
      db.push_back({"G" + std::to_string(p), "", sequence});
    }
    return db;
  }

  /// @p n different tryptic peptides of 10 to 16 residues
  inline std::vector<AASequence> peptides(Size n, uint64_t seed)
  {
    Random random(seed);
    std::vector<AASequence> result;
    for (Size i = 0; i < n; ++i)
    {
      std::string residues;
      for (Size length = 9 + random.below(7); length > 0; --length) { residues += "ADEFGHILMNQSTVWY"[random.below(16)]; }
      result.push_back(AASequence::fromString(residues + (random.below(2) == 0 ? "K" : "R")));
    }
    return result;
  }

  /// Proteins of 20 of @p peptides each
  inline std::vector<FASTAFile::FASTAEntry> database(const std::vector<AASequence>& peptides)
  {
    std::vector<FASTAFile::FASTAEntry> db;
    for (Size i = 0; i < peptides.size(); ++i)
    {
      if (i % 20 == 0) { db.push_back({"P" + std::to_string(i / 20), "", ""}); }
      db.back().sequence += peptides[i].toString();
    }
    return db;
  }

  /// A spectrum that searches for @p sequence: its ions of @p generator (b and y ions) up to @p max_fragment_charge, all but every
  /// @p missing -th (0: all), and @p noise further peaks
  inline MSSpectrum probe(const AASequence& sequence, int charge, Random& random, Size missing = 0, Size noise = 0,
                          const TheoreticalSpectrumGenerator& generator = TheoreticalSpectrumGenerator(), int max_fragment_charge = 1)
  {
    PeakSpectrum ions;
    generator.getSpectrum(ions, sequence, 1, max_fragment_charge);
    MSSpectrum spectrum;
    for (Size i = 0; i < ions.size(); ++i)
    {
      if (missing == 0 || i % missing != missing - 1) { spectrum.emplace_back(ions[i].getMZ(), float(10 + random.below(90))); }
    }
    for (Size i = 0; i < noise; ++i)
    {
      const double mz = 150.0 + double(random.below(1500000)) / 1000.0; // (drawn first on every compiler)
      spectrum.emplace_back(mz, float(1 + random.below(10)));
    }
    spectrum.sortByPosition();
    Precursor precursor;
    precursor.setMZ(sequence.getMZ(charge));
    precursor.setCharge(charge);
    spectrum.setPrecursors({precursor});
    spectrum.setMSLevel(2);
    return spectrum;
  }

  /// The hits of the spectrum @p name as lines of integers and the peptide as text: no number of an entry, which another index numbers
  /// differently, and no score
  inline void addHits(std::vector<std::string>& lines, const std::string& name, const FragmentIndex::SpectrumMatchesTopN& sms, const FragmentIndex& index,
                      const std::vector<FASTAFile::FASTAEntry>& db)
  {
    for (const FragmentIndex::SpectrumMatch& hit : sms.hits_)
    {
      std::ostringstream line;
      line << name << ' ' << index.reconstructModifiedSequence(index.getPeptides()[hit.peptide_idx_], db).toString() << ' ' << hit.precursor_charge_ << ' '
           << hit.isotope_error_ << ' ' << hit.num_matched_;
      lines.push_back(line.str());
    }
  }

  /// FNV-1a (64 bits) over the sorted @p lines, as hexadecimal number
  inline std::string digest(std::vector<std::string> lines)
  {
    std::sort(lines.begin(), lines.end());
    uint64_t hash = 0xCBF29CE484222325ull;
    for (const std::string& line : lines)
    {
      for (const char c : line + '\n') { hash = (hash ^ uint8_t(c)) * 0x100000001B3ull; }
    }
    std::ostringstream text;
    text << std::hex << hash;
    return text.str();
  }

  /// The number of OpenMP threads of this thread for the time of a scope
  class ScopedThreads
  {
  public:
#ifdef _OPENMP
    explicit ScopedThreads(int threads) : before_(omp_get_max_threads()) { omp_set_num_threads(threads); }
    ~ScopedThreads() { omp_set_num_threads(before_); }
#else
    explicit ScopedThreads(int) : before_(1) {}
#endif
    ScopedThreads(const ScopedThreads&) = delete;
    ScopedThreads& operator=(const ScopedThreads&) = delete;

  private:
    const int before_;
  };

  /// The cases of a table that fail, by name: TEST_STRING_EQUAL(cases.failed, "") after the last one
  struct Cases
  {
    std::string failed;
    template <typename T>
    void check(const std::string& name, const T& value, const std::type_identity_t<T>& expected)
    {
      if (value == expected) { return; }
      std::ostringstream text;
      text << "[" << name << ": " << value << " instead of " << expected << "] ";
      failed += text.str();
    }
  };

  /// The messages of a scope. It leaves the global logs with the scope, also with an exception: they would write to a stream that is gone.
  class LogText
  {
  public:
    explicit LogText(std::vector<Logger::LogStream*> streams = {&getGlobalLogDebug(), &getGlobalLogInfo(), &getGlobalLogWarn()}) : streams_(std::move(streams))
    {
      for (Logger::LogStream* stream : streams_) { stream->insert(text_); }
    }
    ~LogText() { for (Logger::LogStream* stream : streams_) { stream->remove(text_); } }
    LogText(const LogText&) = delete;
    LogText& operator=(const LogText&) = delete;
    std::string str() const { return text_.str(); }

  private:
    std::ostringstream text_;
    std::vector<Logger::LogStream*> streams_;
  };

  /// Whether the searches of a scope were done by the device, by their log: "[VerSE] Candidates of N of M spectra searched on the GPU"
  /// for each file and part of the database with a spectrum that the device did. (Not the number of these lines: the log joins equal ones.)
  class DeviceLog
  {
  public:
    DeviceLog() { getGlobalLogInfo().insert(log_); }
    ~DeviceLog() { getGlobalLogInfo().remove(log_); }
    DeviceLog(const DeviceLog&) = delete;
    DeviceLog& operator=(const DeviceLog&) = delete;

    /// "none", "all" (including spectra resolved without counting), or the first line reporting partial coverage
    std::string onDevice() const
    {
      const std::string text = log_.str(), message = "[VerSE] Candidates of ";
      size_t at = text.find(message);
      bool submitted = false;
      std::string partial;
      for (; at != std::string::npos; at = text.find(message, at + 1))
      {
        const std::string report = text.substr(at, text.find('\n', at) - at);
        std::istringstream line(report.substr(message.size()));
        Size spectra = 0, all = 0, empty = 0;
        std::string of;
        line >> spectra >> of >> all;
        const std::string empty_marker = ", empty precursor ranges on host: ";
        if (const auto pos = report.find(empty_marker); pos != std::string::npos)
        {
          std::istringstream(report.substr(pos + empty_marker.size())) >> empty;
        }
        submitted |= spectra > 0;
        if (spectra + empty != all && partial.empty()) { partial = report; }
      }
      if (!submitted) return "none";
      return partial.empty() ? "all" : partial;
    }

  private:
    std::ostringstream log_; // (of all threads)
  };

#ifndef OPENMS_WINDOWSPLATFORM
  /// An environment variable for the time of a scope, then as before
  class ScopedVariable
  {
  public:
    ScopedVariable(const char* name, const std::string& value) : name_(name)
    {
      if (const char* before = std::getenv(name)) { before_ = before; set_ = true; }
      setenv(name, value.c_str(), 1);
    }
    ~ScopedVariable()
    {
      if (set_) { setenv(name_, before_.c_str(), 1); }
      else { unsetenv(name_); }
    }
    ScopedVariable(const ScopedVariable&) = delete;
    ScopedVariable& operator=(const ScopedVariable&) = delete;

  private:
    const char* name_;
    std::string before_;
    bool set_ = false;
  };

  /// A search may take all devices (CUDA_VISIBLE_DEVICES, which keeps its value if it has one: the driver reads it)
  struct AllDevices : ScopedVariable
  {
    AllDevices() : ScopedVariable("CUDA_VISIBLE_DEVICES", std::getenv("CUDA_VISIBLE_DEVICES") != nullptr ? std::getenv("CUDA_VISIBLE_DEVICES") : "0") {}
  };

  /// Only the first device of CUDA_VISIBLE_DEVICES, for tests that count what one device does. Before the first call of the driver
  struct FirstDevice : ScopedVariable
  {
    FirstDevice() : ScopedVariable("CUDA_VISIBLE_DEVICES", first()) {}

    static std::string first()
    {
      const char* names = std::getenv("CUDA_VISIBLE_DEVICES");
      const std::string all = names != nullptr ? names : "0";
      return all.substr(0, all.find(','));
    }
  };

  /// The memory request (MB) of a SLURM job that leaves this process about @p left_mb MB
  inline std::string jobMemory(size_t left_mb)
  {
    size_t used_kb = 0;
    SysInfo::getProcessMemoryConsumption(used_kb);
    return std::to_string(used_kb / 1024 + left_mb);
  }
#endif
}
