// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer:  $
// $Authors: Raphael Förster $
// --------------------------------------------------------------------------

#include <OpenMS/ANALYSIS/ID/VERSE/VerSEAlgorithm.h>
#include "VerSEImpl.h"

#include <OpenMS/ANALYSIS/ID/AhoCorasickAmbiguous.h>
#include <OpenMS/ANALYSIS/ID/BasicProteinInferenceAlgorithm.h>
#include <OpenMS/ANALYSIS/ID/FalseDiscoveryRate.h>
#include <OpenMS/ANALYSIS/ID/IDScoreSwitcherAlgorithm.h>
#include <OpenMS/ANALYSIS/ID/PeptideIndexing.h>
#include <OpenMS/ANALYSIS/ID/Scores.h>
#include <OpenMS/ANALYSIS/ID/FragmentIndex.h>
#include <OpenMS/CHEMISTRY/ProteaseDB.h>
#include <OpenMS/CHEMISTRY/ProteaseDigestion.h>
#include <OpenMS/CONCEPT/Constants.h>
#include <OpenMS/DATASTRUCTURES/Param.h>
#include <OpenMS/FORMAT/FASTAFile.h>
#include <OpenMS/CONCEPT/LogStream.h>
#include <OpenMS/METADATA/PeptideIdentificationList.h>
#include <OpenMS/METADATA/ProteinIdentification.h>
#include <OpenMS/PROCESSING/ID/IDFilter.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <string_view>
#include <tuple>
#include <unordered_set>
#include <utility>

#ifdef _OPENMP
  #include <omp.h>
#endif

using namespace std;

namespace OpenMS
{
  using namespace Internal::VerSEAlgorithmHelpers;

  namespace
  {
    // Whether a fully specific span may start at @p pos (< protein.size()): a site of @p rule, the protein start, or within
    // the first three residues of a protein that starts with M
    bool isSpecificStart(const SegmentRule& rule, const std::string& protein, Size pos)
    {
      return pos == 0 || (pos <= 2 && protein[0] == 'M')
             || (rule.after[static_cast<unsigned char>(protein[pos - 1])] && !rule.not_before[static_cast<unsigned char>(protein[pos])]);
    }

    // ProteaseDigestion::isValidProduct(protein, pos, length, true, true, false) of a fully specific digestion with the
    // enzyme of @p rule, without the regex: isSpecificStart(), and the end is a site or the protein end.
    // (isValidProduct_() tokenizes [pos - 2, end + 2): every site p inside it with pos - 2 < p < end + 2 sees the residues
    // p - 1 and p.) Requires 0 <= pos, 0 < length, pos + length <= protein.size().
    bool isValidFullySpecific(const SegmentRule& rule, const std::string& protein, Size pos, Size length)
    {
      const Size end = pos + length;
      return isSpecificStart(rule, protein, pos)
             && (end == protein.size()
                 || (rule.after[static_cast<unsigned char>(protein[end - 1])] && !rule.not_before[static_cast<unsigned char>(protein[end])]));
    }

  // =====================================================================
  // Protein mapping from the fragment index (peptide:protein_mapping = index):
  // what PeptideIndexing::run() writes, without PeptideIndexing (the spans of the hits from the index, or with a
  // protein-terminal modification or a database in parts from a pass over the database for the hits' sequences)
  // =====================================================================
    bool isAmbiguousResidue(const char c)
    {
      return c == 'B' || c == 'J' || c == 'Z' || c == 'X';
    }

    // The residues AhoCorasickAmbiguous matches an ambiguous protein residue with: B = D or N, J = I or L,
    // Z = E or Q, X = any of its unambiguous amino acids (every other letter, O and U included)
    const std::string& residuesMatchedBy(const char ambiguous)
    {
      static const std::string b = "DN", j = "IL", z = "EQ";
      static const std::string x = []
      {
        std::string all;
        for (char c = 'A'; c <= 'Z'; ++c)
        {
          if (!AA(c).isAmbiguous()) all += c;
        }
        return all;
      }();
      switch (ambiguous)
      {
        case 'B': return b;
        case 'J': return j;
        case 'Z': return z;
        default: return x;
      }
    }

    // The first @p length (<= 8) residues of @p residues as a number that sorts like them
    uint64_t residueKey(const std::string_view residues, const Size length)
    {
      uint64_t key = 0;
      for (Size i = 0; i < length; ++i) key = (key << 8) | static_cast<unsigned char>(residues[i]);
      return key;
    }

    using Occurrence = std::pair<UInt32, UInt32>; // {protein index, position}

    /// Sorts @p v, whose elements all differ (large ones in parallel)
    template <typename T>
    void sortDistinct(std::vector<T>& v)
    {
#ifdef VERSE_GNU_PARALLEL
      if (v.size() >= 65536 && omp_get_max_threads() > 1) { __gnu_parallel::sort(v.begin(), v.end()); }
      else
#endif
      { std::sort(v.begin(), v.end()); }
    }

    /**
      @brief The spans of a protein over 1 to aaa_max ambiguous residues that match one of a set of sequences, each
      ambiguous residue standing for one of residuesMatchedBy() (the matches of AhoCorasickAmbiguous).

      The sequences are sorted by their first residues, once read forward and once backward. The search from a position
      narrows the range of the sequences that begin as the protein does there; an ambiguous residue branches into the
      residues it stands for. A span with at least as many residues before its first ambiguous one as behind its last one
      is searched forward, the others backward. So little of the range is left at the first branch, also next to a long
      run of X (the search from within the run would branch into 22^aaa_max prefixes). The positions inside of a
      long run cost next to nothing: no span starts there that is longer than aaa_max.
    */
    class AmbiguousSpans
    {
    public:
      AmbiguousSpans(const std::vector<std::string_view>& sequences, const Size min_length, const Size max_length, const Size aaa_max) :
        sequences_(sequences), min_length_(min_length), max_length_(max_length), aaa_max_(aaa_max)
      {
        for (const bool backward : {false, true})
        {
          std::vector<SortedSequence>& sorted = sorted_[backward];
          sorted.resize(sequences.size());
#pragma omp parallel for schedule(static)
          for (SignedSize i = 0; i < static_cast<SignedSize>(sequences.size()); ++i)
          {
            const std::string_view residues = sequences[i];
            uint64_t key = 0;
            for (Size k = 0; k < std::min(residues.size(), KEY_RESIDUES); ++k)
            {
              key += keyOf_(residues[backward ? residues.size() - 1 - k : k], k);
            }
            sorted[i] = {key, static_cast<UInt32>(i)};
          }
          sortDistinct(sorted);
        }
      }

      /// Appends the spans of @p protein (letters A-Z) as {sequence, position}, some of them twice
      void find(const std::string& protein, std::vector<std::pair<UInt32, UInt32>>& found) const
      {
        for (const bool backward : {false, true})
        {
          const std::string text = backward ? std::string(protein.rbegin(), protein.rend()) : protein;
          std::vector<Size> ambiguous; // the positions of the ambiguous residues, then the end
          for (Size i = 0; i < text.size(); ++i)
          {
            if (isAmbiguousResidue(text[i])) ambiguous.push_back(i);
          }
          ambiguous.push_back(text.size());
          Size next = 0; // of them, the first one from the start on
          for (Size start = 0; start + min_length_ <= text.size(); ++start)
          {
            if (ambiguous[next] < start) ++next;
            const Size before = ambiguous[next] - start;
            if (before >= max_length_) continue;
            // the longest span from here with at most `before` residues behind its last ambiguous one
            Size longest = 0;
            for (Size k = next; k < next + aaa_max_ && k + 1 < ambiguous.size(); ++k)
            {
              longest = std::max(longest, std::min(ambiguous[k] + 1 + before, ambiguous[k + 1]) - start);
            }
            if (longest < min_length_) continue;
            const Size depth = std::min(before, KEY_RESIDUES);
            uint64_t key = 0;
            for (Size k = 0; k < depth; ++k) key += keyOf_(text[start + k], k);
            const auto first = std::lower_bound(sorted_[backward].begin(), sorted_[backward].end(), SortedSequence{key, 0});
            const auto last = std::lower_bound(first, sorted_[backward].end(), SortedSequence{key + keyStep_(depth), 0});
            narrow_({protein, text, start, backward}, first, last, key, depth, 0, found);
          }
        }
      }

    private:
      static constexpr Size KEY_RESIDUES = 12; // (5 bits each)
      using SortedSequence = std::pair<uint64_t, UInt32>; // {key of the first residues (0: behind the end), sequence}
      using Iterator = std::vector<SortedSequence>::const_iterator;
      struct Start
      {
        const std::string& protein;
        const std::string& text; // the protein as it is read
        Size start;              // in text
        bool backward;
      };

      /// The number of keys that share their first @p depth residues
      static uint64_t keyStep_(const Size depth) { return uint64_t(1) << (5 * (KEY_RESIDUES - depth)); }
      static uint64_t keyOf_(const char residue, const Size position) { return static_cast<uint64_t>(residue - 'A' + 1) * keyStep_(position + 1); }

      /// [@p first, @p last): the sequences that match the first @p depth residues from the start with @p ambiguous
      /// ambiguous ones, all of them with @p key
      void narrow_(const Start& at, Iterator first, Iterator last, uint64_t key, Size depth, const Size ambiguous,
                   std::vector<std::pair<UInt32, UInt32>>& found) const
      {
        constexpr SignedSize FEW = 16; // (compared one by one)
        for (; last - first > FEW && depth < KEY_RESIDUES && at.start + depth < at.text.size(); ++depth)
        {
          for (; first != last && first->first == key; ++first) check_(at, first->second, found); // they end here
          const char residue = at.text[at.start + depth];
          if (isAmbiguousResidue(residue))
          {
            if (ambiguous == aaa_max_) return;
            for (const char matched : residuesMatchedBy(residue))
            {
              const uint64_t next = key + keyOf_(matched, depth);
              const Iterator begin = std::lower_bound(first, last, SortedSequence{next, 0});
              narrow_(at, begin, std::lower_bound(begin, last, SortedSequence{next + keyStep_(depth + 1), 0}), next, depth + 1, ambiguous + 1, found);
            }
            return;
          }
          key += keyOf_(residue, depth);
          first = std::lower_bound(first, last, SortedSequence{key, 0});
          last = std::lower_bound(first, last, SortedSequence{key + keyStep_(depth + 1), 0});
        }
        for (; first != last; ++first) check_(at, first->second, found);
      }

      /// Compares the whole sequence
      void check_(const Start& at, const UInt32 sequence, std::vector<std::pair<UInt32, UInt32>>& found) const
      {
        const std::string_view residues = sequences_[sequence];
        if (at.start + residues.size() > at.text.size()) return;
        const Size position = at.backward ? at.text.size() - at.start - residues.size() : at.start;
        Size ambiguous = 0;
        for (Size i = 0; i < residues.size(); ++i)
        {
          const char c = at.protein[position + i];
          if (c == residues[i]) continue;
          if (!isAmbiguousResidue(c) || residuesMatchedBy(c).find(residues[i]) == std::string::npos || ++ambiguous > aaa_max_) return;
        }
        if (ambiguous > 0) found.emplace_back(sequence, static_cast<UInt32>(position));
      }

      const std::vector<std::string_view>& sequences_;
      Size min_length_, max_length_, aaa_max_;
      std::array<std::vector<SortedSequence>, 2> sorted_; // read forward, backward
    };

    /// A span with the residues of a sequence: {sequence entry, protein, position}
    using SequenceSpan = std::tuple<Size, UInt32, UInt32>;

    /// Appends what @p search(i, enzyme, found) adds to `found` for every i < @p n to @p spans, in parallel, in any order.
    /// Every thread has a copy of @p enzyme (as in PeptideIndexing).
    template <typename Search>
    void collectSpans(const Size n, const int chunk, const ProteaseDigestion& enzyme, std::vector<SequenceSpan>& spans, const Search& search)
    {
      // The threads merge what they found under a mutex of this search: an `omp critical` is shared by all files, and that of
      // LLVM's libomp hands over in the order of arrival to threads that spin. With more threads than CPUs (several files at
      // a time), the next one is mostly not running, and every one of thousands of entries costs time slices.
      std::mutex merge;
      FirstError error; // (an allocation failure)
#pragma omp parallel
      {
        const ProteaseDigestion thread_enzyme = enzyme;
        std::vector<SequenceSpan> found;
#pragma omp for schedule(dynamic, chunk) nowait
        for (SignedSize i = 0; i < static_cast<SignedSize>(n); ++i)
        {
          try { search(static_cast<Size>(i), thread_enzyme, found); }
          catch (...) { error.set(i); }
        }
        const std::lock_guard<std::mutex> lock(merge);
        try { spans.insert(spans.end(), found.begin(), found.end()); }
        catch (...) { error.set(static_cast<SignedSize>(n)); }
      }
      error.rethrow();
    }

    /// Per character: 0 an unambiguous letter, 1 an ambiguous letter (B, J, Z, X), 2 anything else
    std::array<uint8_t, 256> residueClasses()
    {
      std::array<uint8_t, 256> residue_class{};
      residue_class.fill(2);
      for (char c = 'A'; c <= 'Z'; ++c) residue_class[static_cast<unsigned char>(c)] = isAmbiguousResidue(c) ? 1 : 0;
      return residue_class;
    }

    /// {key of the residues from the position on, protein, position}: a position 1 or 2 of a protein that starts with M
    using MetStart = std::tuple<uint64_t, UInt32, UInt32>;

    /// The positions 1 and 2 of the proteins of @p db that start with M and have at least @p min_residues (>= @p key_length)
    /// residues from there, keyed by their first @p key_length (<= 8) residues, sorted. Filled in parallel by chunks of
    /// proteins, grouped by the first residue (the highest byte of the key), then each group sorted on its own.
    std::vector<MetStart> metStartTable(const std::vector<FASTAFile::FASTAEntry>& db, const Size key_length, const Size min_residues)
    {
      const auto is_start = [&](const std::string& protein, Size position)
      {
        return position + min_residues <= protein.size() && protein[0] == 'M';
      };
      constexpr Size letters = 26;
      const Size num_chunks = std::max<Size>(1, std::min<Size>(256, db.size() / 1024));
      std::vector<Size> offset(num_chunks * letters + 1, 0); // [letter][chunk]: count, then where the chunk fills it
#pragma omp parallel for schedule(dynamic, 1)
      for (SignedSize chunk = 0; chunk < static_cast<SignedSize>(num_chunks); ++chunk)
      {
        for (Size p = db.size() * chunk / num_chunks; p < db.size() * (chunk + 1) / num_chunks; ++p)
        {
          const std::string& protein = db[p].sequence;
          for (Size position = 1; position <= 2; ++position)
          {
            if (is_start(protein, position)) ++offset[(protein[position] - 'A') * num_chunks + chunk + 1];
          }
        }
      }
      for (Size i = 1; i < offset.size(); ++i) offset[i] += offset[i - 1];
      std::vector<MetStart> starts(offset.back());
#pragma omp parallel for schedule(dynamic, 1)
      for (SignedSize chunk = 0; chunk < static_cast<SignedSize>(num_chunks); ++chunk)
      {
        for (Size p = db.size() * chunk / num_chunks; p < db.size() * (chunk + 1) / num_chunks; ++p)
        {
          const std::string& protein = db[p].sequence;
          for (Size position = 1; position <= 2; ++position)
          {
            if (!is_start(protein, position)) continue;
            starts[offset[(protein[position] - 'A') * num_chunks + chunk]++] =
              MetStart(residueKey(std::string_view(protein).substr(position), key_length), static_cast<UInt32>(p), static_cast<UInt32>(position));
          }
        }
      }
#pragma omp parallel for schedule(dynamic, 1)
      for (SignedSize letter = 0; letter < static_cast<SignedSize>(letters); ++letter)
      {
        // after the fill, offset[letter * num_chunks + num_chunks - 1] is where the letter's group ends
        const Size begin = letter == 0 ? 0 : offset[letter * num_chunks - 1];
        const Size end = offset[(letter + 1) * num_chunks - 1];
        std::sort(starts.begin() + begin, starts.begin() + end);
      }
      return starts;
    }

    /// The residues of the key of a position in siteStartTable(). (Of 38.8 million proteins, most candidates with the first 7 residues of a
    /// peptide are other peptides)
    constexpr Size SITE_KEY_RESIDUES = 12;

    /// The first SITE_KEY_RESIDUES residues of @p residues (letters A-Z only), 5 bits each, as a number that sorts like them; 0 behind the end
    uint64_t siteKey(const std::string_view residues)
    {
      const Size length = std::min(residues.size(), SITE_KEY_RESIDUES);
      uint64_t key = 0;
      for (Size i = 0; i < length; ++i) key = key << 5 | static_cast<uint64_t>(residues[i] - 'A' + 1);
      return key << 5 * (SITE_KEY_RESIDUES - length);
    }

    /// A position of siteStartTable(), as MetStart (a plain struct: the table is not zeroed first)
    struct SiteStart
    {
      uint64_t key;
      UInt32 protein;
      UInt32 position;
      bool operator<(const SiteStart& other) const
      {
        return std::tie(key, protein, position) < std::tie(other.key, other.protein, other.position);
      }
    };

    /// The table of siteStartTable()
    struct SiteStartTable
    {
      std::unique_ptr<SiteStart[]> starts;
      Size size = 0;
      const SiteStart* begin() const { return starts.get(); }
      const SiteStart* end() const { return starts.get() + size; }
    };

    /// The positions of the proteins of @p db (letters A-Z only) at which isValidFullySpecific() with
    /// @p rule may hold for a span of at least @p min_length (> 0) residues (the protein start, positions 1 and 2 of a
    /// protein that starts with M, a site of @p rule) with their siteKey(), sorted.
    /// Filled in parallel by chunks of proteins, grouped by the first three residues (the highest bits of the key), then
    /// each group sorted on its own (as metStartTable(), with the counts of a chunk next to each other, and a radix sort).
    /// Throws std::bad_alloc if the memory for the table is not free.
    SiteStartTable siteStartTable(const std::vector<FASTAFile::FASTAEntry>& db, const Size min_length, const SegmentRule& rule)
    {
      constexpr unsigned sorted_bits = 5 * (SITE_KEY_RESIDUES - 3); // of the key, within a group
      constexpr Size groups = Size(1) << 15;
      const Size num_chunks = std::max<Size>(1, std::min<Size>(64, db.size() / 1024));
      std::vector<Size> next(num_chunks * groups, 0); // [chunk][group]: count, then where the chunk fills the group
#pragma omp parallel for schedule(dynamic, 1)
      for (SignedSize chunk = 0; chunk < static_cast<SignedSize>(num_chunks); ++chunk)
      {
        Size* count = next.data() + chunk * groups;
        for (Size p = db.size() * chunk / num_chunks; p < db.size() * (chunk + 1) / num_chunks; ++p)
        {
          const std::string& protein = db[p].sequence;
          for (Size position = 0; position + min_length <= protein.size(); ++position)
          {
            if (isSpecificStart(rule, protein, position)) ++count[siteKey(std::string_view(protein).substr(position, 3)) >> sorted_bits];
          }
        }
      }
      std::vector<Size> group_start(groups + 1, 0);
      for (Size group = 0, total = 0; group < groups; ++group)
      {
        group_start[group] = total;
        for (Size chunk = 0; chunk < num_chunks; ++chunk)
        {
          const Size count = next[chunk * groups + group];
          next[chunk * groups + group] = total;
          total += count;
        }
        group_start[group + 1] = total;
      }
      SiteStartTable table;
      table.size = group_start[groups];
      // (for 38.8 million proteins an estimated 21 to 24 GiB: Linux grants them also where they are not free, and ends the
      // process while they are filled)
      const size_t memory = VerSEResources::availableMemory(); // (0: unknown)
      if (memory > 0 && table.size * sizeof(SiteStart) > memory) { throw std::bad_alloc(); }
      table.starts.reset(new SiteStart[table.size]); // (not initialised: every element is filled below)
      SiteStart* const starts = table.starts.get();
#pragma omp parallel for schedule(dynamic, 1)
      for (SignedSize chunk = 0; chunk < static_cast<SignedSize>(num_chunks); ++chunk)
      {
        Size* fill = next.data() + chunk * groups;
        for (Size p = db.size() * chunk / num_chunks; p < db.size() * (chunk + 1) / num_chunks; ++p)
        {
          const std::string& protein = db[p].sequence;
          for (Size position = 0; position + min_length <= protein.size(); ++position)
          {
            if (!isSpecificStart(rule, protein, position)) continue;
            const uint64_t key = siteKey(std::string_view(protein).substr(position));
            starts[fill[key >> sorted_bits]++] = SiteStart{key, static_cast<UInt32>(p), static_cast<UInt32>(position)};
          }
        }
      }
      // a group holds its positions in the order of the proteins and positions (the chunks fill it one after the other):
      // sorted by the rest of the key with a stable radix sort, from the lowest digit of 9 bits on, it is in the order of operator<
      FirstError error; // (an allocation failure)
#pragma omp parallel
      {
        std::vector<SiteStart> buffer;
#pragma omp for schedule(dynamic, 64)
        for (SignedSize group = 0; group < static_cast<SignedSize>(groups); ++group)
        {
          const Size n = group_start[group + 1] - group_start[group];
          if (n < 2) continue;
          try
          {
            if (buffer.size() < n) buffer.resize(n);
          }
          catch (...)
          {
            error.set(group);
            continue;
          }
          SiteStart* from = starts + group_start[group];
          SiteStart* to = buffer.data();
          for (unsigned shift = 0; shift < sorted_bits; shift += 9)
          {
            std::array<Size, 513> next_of{};
            for (Size k = 0; k < n; ++k) ++next_of[((from[k].key >> shift) & 0x1FF) + 1];
            for (Size b = 1; b < next_of.size(); ++b) next_of[b] += next_of[b - 1];
            for (Size k = 0; k < n; ++k) to[next_of[(from[k].key >> shift) & 0x1FF]++] = from[k];
            std::swap(from, to);
          }
          if (from != starts + group_start[group]) std::copy(from, from + n, starts + group_start[group]);
        }
      }
      error.rethrow();
      return table;
    }
  }

  /**
    @brief SearchContext::protein_mapping_cache: what buildProteinMapping_() computes from the database alone. Each part
    is computed by the first search that needs it, under a mutex of its own (a concurrent search that needs it waits for
    it), and only read after that (the wait is at most one database pass, once per part and run). is_decoy of
    applyProteinMapping_() is not cached.

    The Met-start table depends on the key length, min(7, the shortest candidate of a file): one per key length, with the
    positions that have at least key_length residues (not min_length) from there. The extra positions cannot match: the
    lookup checks that the sequence (at least min_length residues) fits into the protein.
  */
  struct VerSEAlgorithm::SearchContext::ProteinMappingCache
  {
    /// For sequences of at least @p min_length residues; shorter ones are found by a pass over the database, without the site-start table
    explicit ProteinMappingCache(const Size min_length = 1) : min_length_(std::max<Size>(1, min_length)) {}

    /// The scan of the residues of the database
    struct Scan
    {
      bool letters_only = true;           ///< every protein has the letters A-Z only
      Size longest_x_stretch = 0;         ///< of the proteins with ambiguous residues and letters only
      std::vector<UInt32> ambiguous_proteins; ///< the proteins with ambiguous residues and letters only
    };

    /// Whether it may be used for @p db: the first call binds it to the size of @p db, a later call with another size
    /// gets false (the caller computes the parts itself): a guard against another database, not a proof (the
    /// contents are not compared); a context's db does not change while it holds the cache.
    bool usableFor(const std::vector<FASTAFile::FASTAEntry>& db)
    {
      Size bound = std::numeric_limits<Size>::max(); // not bound yet
      return db_size_.compare_exchange_strong(bound, db.size()) || bound == db.size();
    }

    /// The scan of @p db
    const Scan& scan(const std::vector<FASTAFile::FASTAEntry>& db)
    {
      std::lock_guard<std::mutex> lock(scan_mutex_);
      if (scanned_) return scan_;
      const std::array<uint8_t, 256> residue_class = residueClasses();
      Scan result;
      bool letters_only = true;
      std::mutex merge;
      FirstError error; // (an allocation failure)
#pragma omp parallel
      {
        Size longest = 0;
        std::vector<UInt32> ambiguous;
#pragma omp for schedule(dynamic, 256) reduction(&& : letters_only)
        for (SignedSize p = 0; p < static_cast<SignedSize>(db.size()); ++p)
        {
          const std::string& protein = db[p].sequence;
          uint8_t classes = 0; // OR of its residue classes
          for (const char c : protein) classes |= residue_class[static_cast<unsigned char>(c)];
          letters_only = letters_only && classes < 2;
          if (classes != 1) continue;
          try { ambiguous.push_back(static_cast<UInt32>(p)); }
          catch (...) { error.set(p); }
          Size stretch = 0;
          for (const char c : protein)
          {
            stretch = (c == 'X') ? stretch + 1 : 0;
            longest = std::max(longest, stretch);
          }
        }
        const std::lock_guard<std::mutex> lock(merge);
        result.longest_x_stretch = std::max(result.longest_x_stretch, longest);
        try { result.ambiguous_proteins.insert(result.ambiguous_proteins.end(), ambiguous.begin(), ambiguous.end()); }
        catch (...) { error.set(static_cast<SignedSize>(db.size())); }
      }
      error.rethrow();
      result.letters_only = letters_only;
      scan_ = std::move(result);
      scanned_ = true;
      return scan_;
    }

    /// The Met-start table of @p db for @p key_length (<= 8)
    const std::vector<MetStart>& metStarts(const std::vector<FASTAFile::FASTAEntry>& db, const Size key_length)
    {
      std::lock_guard<std::mutex> lock(starts_mutex_[key_length]);
      if (!starts_built_[key_length])
      {
        starts_[key_length] = metStartTable(db, key_length, key_length);
        starts_built_[key_length] = true;
      }
      return starts_[key_length];
    }

    /// The site-start table (siteStartTable()) of @p db for sequences of at least @p shortest residues and @p rule of the enzyme
    /// @p enzyme_name: one for all searches; nullptr if it is that of another enzyme or of longer sequences, or the memory for it
    /// was not free (then the caller passes over the database)
    const SiteStartTable* siteStarts(const std::vector<FASTAFile::FASTAEntry>& db, const Size shortest,
                                     const std::string& enzyme_name, const SegmentRule& rule)
    {
      if (shortest < min_length_) return nullptr;
      std::lock_guard<std::mutex> lock(sites_mutex_);
      if (!sites_built_)
      {
        sites_built_ = true;
        try
        {
          sites_ = siteStartTable(db, min_length_, rule);
          sites_enzyme_ = enzyme_name;
        }
        catch (const std::bad_alloc&)
        {
          // (no table: every search passes over the database)
          OPENMS_LOG_DEBUG << "[VerSE] No memory for the site-start table; the protein mapping passes over the database "
                           << "per file." << std::endl;
        }
      }
      return sites_enzyme_ == enzyme_name ? &sites_ : nullptr;
    }

    /// What it holds and how many searches used it; empty if none did
    std::string summary()
    {
      if (searches == 0) return std::string();
      Size bytes = 0;
      {
        std::lock_guard<std::mutex> lock(scan_mutex_);
        bytes += scan_.ambiguous_proteins.capacity() * sizeof(UInt32);
      }
      std::string key_lengths;
      for (Size k = 0; k < starts_.size(); ++k)
      {
        std::lock_guard<std::mutex> lock(starts_mutex_[k]);
        if (!starts_built_[k]) continue;
        bytes += starts_[k].capacity() * sizeof(MetStart);
        key_lengths += (key_lengths.empty() ? "" : ", ") + std::to_string(k);
      }
      Size site_starts = 0;
      {
        std::lock_guard<std::mutex> lock(sites_mutex_);
        site_starts = sites_.size;
        bytes += site_starts * sizeof(SiteStart);
      }
      const Size mb10 = (bytes * 10 + (Size(1) << 19)) >> 20; // MB, one decimal
      const Size used = searches.load();
      return "the database scan and the Met-start tables (key lengths " + (key_lengths.empty() ? std::string("none") : key_lengths) + ")"
             + (site_starts > 0 ? " and the site-start table (" + std::to_string(site_starts) + " positions)" : std::string())
             + " computed once and reused by " + std::to_string(used - 1) + " of " + std::to_string(used)
             + (used == 1 ? " search; " : " searches; ") + std::to_string(mb10 / 10) + "." + std::to_string(mb10 % 10) + " MB held"
             + (site_starts > 0 ? "; " + std::to_string(compared.load()) + " positions compared with a sequence" : std::string());
    }

    std::atomic<Size> searches{0}; ///< buildProteinMapping_() calls that used it
    std::atomic<Size> compared{0}; ///< positions of the site-start table whose residues were compared with a sequence

  private:
    std::atomic<Size> db_size_{std::numeric_limits<Size>::max()}; ///< of the database it is bound to (usableFor())
    std::mutex scan_mutex_;
    bool scanned_ = false;
    Scan scan_;
    std::array<std::mutex, 9> starts_mutex_; // per key length 0..8
    std::array<bool, 9> starts_built_{};
    std::array<std::vector<MetStart>, 9> starts_;
    const Size min_length_;
    std::mutex sites_mutex_;
    bool sites_built_ = false;
    std::string sites_enzyme_;
    SiteStartTable sites_;
  };

  std::shared_ptr<VerSEAlgorithm::SearchContext::ProteinMappingCache> VerSEAlgorithm::newProteinMappingCache_(const Size min_length)
  {
    return std::make_shared<SearchContext::ProteinMappingCache>(min_length);
  }

  std::string VerSEAlgorithm::proteinMappingCacheSummary_(SearchContext::ProteinMappingCache& cache)
  {
    return cache.summary();
  }

  VerSEAlgorithm::ProteinMapping_ VerSEAlgorithm::buildProteinMapping_(const FragmentIndex& index,
                                                                      const std::vector<FASTAFile::FASTAEntry>& db,
                                                                      std::vector<UInt32> candidates,
                                                                      const Param& indexer_parameters,
                                                                      SearchContext::ProteinMappingCache* cache)
  {
    ProteinMapping_ mapping;
    const std::string enzyme_name = indexer_parameters.getValue("enzyme:name").toString();
    const std::string specificity = indexer_parameters.getValue("enzyme:specificity").toString();
    const Param index_parameters = index.getParameters();
    // unspecific: isValidProduct() accepts every span (missed cleavages ignored), and the index holds every one of them
    const bool unspecific = specificity == EnzymaticDigestion::NamesOfSpecificity[EnzymaticDigestion::SPEC_NONE]
                            || enzyme_name == EnzymaticDigestion::UnspecificCleavage;
    if ((!unspecific && specificity != EnzymaticDigestion::NamesOfSpecificity[EnzymaticDigestion::SPEC_FULL])
        || enzyme_name == EnzymaticDigestion::NoCleavage
        || index_parameters.getValue("enzyme").toString() != enzyme_name
        || index_parameters.getValue("peptide:enzyme_specificity").toString() != specificity)
    {
      mapping.fallback_reason = "not a fully specific or unspecific digestion with the enzyme of the fragment index";
      return mapping;
    }
    // The spans with the residues of a hit come from the index entries if they list them all; with a protein-terminal
    // modification they do not (the entries of a span depend on its position in its protein), and the spans are found
    // by a pass over the database instead (1. below).
    const bool index_occurrences = index.hasProteinOccurrences(db);
    // (without them, the pass over the database below looks for fully specific spans only)
    if (!index_occurrences && (unspecific || !index.isBuiltFrom(db)))
    {
      mapping.fallback_reason = "the fragment index does not list every protein occurrence of its peptides "
                                "(low_memory, or not built from this database)";
      return mapping;
    }

    // The candidates, once each, with their residues and the spans of the digest
    sortDistinct(candidates); // (equal numbers: in any order)
    candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
    if (candidates.empty()) return mapping; // nothing to map (applyProteinMapping_() decides)
    const std::vector<FragmentIndex::Peptide>& peptides = index.getPeptides();
    if (candidates.back() >= peptides.size())
    {
      mapping.fallback_reason = "a candidate the fragment index does not hold";
      return mapping;
    }
    std::vector<std::string_view> residues(candidates.size());
    std::vector<std::vector<Occurrence>> occurrences(candidates.size());
    FirstError error; // (an allocation failure)
#pragma omp parallel for schedule(dynamic, 64)
    for (SignedSize i = 0; i < static_cast<SignedSize>(candidates.size()); ++i)
    {
      try
      {
        const FragmentIndex::Peptide& peptide = peptides[candidates[i]];
        residues[i] = std::string_view(db[peptide.protein_idx].sequence).substr(peptide.sequence_.first, peptide.sequence_.second);
        if (index_occurrences) index.getProteinOccurrences(candidates[i], db, occurrences[i]);
      }
      catch (...)
      {
        error.set(i);
      }
    }
    error.rethrow();
    mapSequences_(mapping, residues, std::move(occurrences), index_occurrences, db, indexer_parameters, cache);
    return mapping;
  }

  VerSEAlgorithm::ProteinMapping_ VerSEAlgorithm::buildProteinMapping_(std::vector<std::string> sequences,
                                                                      const std::vector<FASTAFile::FASTAEntry>& db,
                                                                      const Param& indexer_parameters,
                                                                      SearchContext::ProteinMappingCache* cache)
  {
    ProteinMapping_ mapping;
    mapping.residues = std::move(sequences);
    const std::vector<std::string_view> residues(mapping.residues.begin(), mapping.residues.end());
    mapSequences_(mapping, residues, std::vector<std::vector<Occurrence>>(residues.size()), false, db, indexer_parameters, cache);
    return mapping;
  }

  void VerSEAlgorithm::appendSequences_(const std::vector<std::vector<AnnotatedHit_>>& hits, std::vector<std::string>& sequences)
  {
    std::vector<Size> first(hits.size() + 1, sequences.size());
    for (Size i = 0; i < hits.size(); ++i) first[i + 1] = first[i] + hits[i].size();
    sequences.resize(first.back());
    FirstError error; // (an allocation failure)
#pragma omp parallel for schedule(dynamic, 256)
    for (SignedSize i = 0; i < static_cast<SignedSize>(hits.size()); ++i)
    {
      try
      {
        for (Size h = 0; h < hits[i].size(); ++h) sequences[first[i] + h] = hits[i][h].sequence.toUnmodifiedString();
      }
      catch (...)
      {
        error.set(i);
      }
    }
    error.rethrow();
  }

  void VerSEAlgorithm::mapSequences_(ProteinMapping_& mapping, const std::vector<std::string_view>& residues,
                                     std::vector<std::vector<Occurrence>> found_in_index, const bool index_occurrences,
                                     const std::vector<FASTAFile::FASTAEntry>& db, const Param& indexer_parameters,
                                     SearchContext::ProteinMappingCache* cache)
  {
    // PeptideIndexing settings the mapping reproduces (see ProteinMapping_)
    if (static_cast<Int>(indexer_parameters.getValue("mismatches_max")) != 0
        || indexer_parameters.getValue("IL_equivalent").toBool()
        || !indexer_parameters.getValue("allow_nterm_protein_cleavage").toBool()
        || indexer_parameters.getValue("write_protein_sequence").toBool()
        || indexer_parameters.getValue("write_protein_description").toBool()
        || indexer_parameters.getValue("keep_unreferenced_proteins").toBool()
        || indexer_parameters.getValue("decoy_string").toString().empty())
    {
      mapping.fallback_reason = "PeptideIndexing settings other than no mismatches, no I/L equivalence, N-terminal methionine "
                                "cleavage, no protein sequences or descriptions, no unreferenced proteins and a given decoy string";
      return;
    }
    const Size aaa_max = static_cast<Size>(static_cast<Int>(indexer_parameters.getValue("aaa_max")));
    const std::string enzyme_name = indexer_parameters.getValue("enzyme:name").toString();
    ProteaseDigestion enzyme;
    enzyme.setEnzyme(enzyme_name);
    enzyme.setSpecificity(ProteaseDigestion::getSpecificityByName(indexer_parameters.getValue("enzyme:specificity").toString()));
    // isValidProduct() accepts every span (missed cleavages ignored)
    const bool unspecific = enzyme.getSpecificity() == EnzymaticDigestion::SPEC_NONE || enzyme_name == EnzymaticDigestion::UnspecificCleavage;

    // The database: letters A-Z only (PeptideIndexing removes '*' and skips other symbols, which shifts positions)
    const bool own_cache = cache == nullptr || !cache->usableFor(db); // (the cache of another database: computed here)
    SearchContext::ProteinMappingCache own;
    if (own_cache) cache = &own;
    ++cache->searches;
    const SearchContext::ProteinMappingCache::Scan& scan = cache->scan(db);
    if (!scan.letters_only)
    {
      mapping.fallback_reason = "the database has symbols other than the letters A-Z";
      return;
    }

    // Sequences left to PeptideIndexing, with all hits of their file (applyProteinMapping_()):
    //  - with an ambiguous residue;
    //  - of more than 127 residues: ACNode keeps the depth in 7 bits, so PeptideIndexing does not find them, or reports
    //    them a multiple of 128 residues too far behind;
    //  - of at most aaa_max residues, if the database has stretches of more than aaa_max X. PeptideIndexing splits the
    //    proteins there into pieces that overlap by aaa_max + 1 X. A span with a residue other than X and at most aaa_max
    //    ambiguous ones reaches at most aaa_max X into a stretch: it lies in exactly one piece, and is found there as in
    //    the whole protein. Only a span of X alone, as such a short sequence may have, may lie in none or in two.
    const Size longest_left = scan.longest_x_stretch > aaa_max ? aaa_max : 0;
    const auto is_left = [longest_left](const std::string_view sequence)
    {
      return sequence.size() <= longest_left || sequence.size() > 127 || std::any_of(sequence.begin(), sequence.end(), isAmbiguousResidue);
    };

    // One entry per sequence (the hits of a sequence differ in their modifications only: they have the same spans).
    // The sequences go to ProteinMapping_::SHARDS hash tables by their hash, filled in parallel; the entries are
    // numbered table by table, in the order of @p residues.
    constexpr Size shards = ProteinMapping_::SHARDS;
    std::vector<Size> shard_of(residues.size());
#pragma omp parallel for schedule(static)
    for (SignedSize i = 0; i < static_cast<SignedSize>(residues.size()); ++i)
    {
      shard_of[i] = is_left(residues[i]) ? shards : std::hash<std::string_view>{}(residues[i]) % shards;
    }
    std::vector<std::vector<Size>> shard_candidates(shards + 1);
    for (Size i = 0; i < residues.size(); ++i) shard_candidates[shard_of[i]].push_back(i);
    mapping.entries.resize(shards);
    std::vector<std::vector<Size>> shard_entries(shards); // per table: the index in @p residues of each of its entries
    FirstError error; // (an allocation failure)
#pragma omp parallel for schedule(dynamic, 1)
    for (SignedSize shard = 0; shard < static_cast<SignedSize>(shards); ++shard)
    {
      try
      {
        auto& table = mapping.entries[shard];
        table.reserve(shard_candidates[shard].size());
        for (const Size i : shard_candidates[shard])
        {
          const auto [entry, added] = table.try_emplace(residues[i], shard_entries[shard].size());
          if (added)
          {
            shard_entries[shard].push_back(i);
          }
          else
          { // another modified form of the same residues: the same spans (merged and made unique below)
            std::vector<Occurrence>& first = found_in_index[shard_entries[shard][entry->second]];
            first.insert(first.end(), found_in_index[i].begin(), found_in_index[i].end());
          }
        }
      }
      catch (...)
      {
        error.set(shard);
      }
    }
    error.rethrow();
    std::vector<Size> shard_start(shards + 1, 0);
    for (Size shard = 0; shard < shards; ++shard) shard_start[shard + 1] = shard_start[shard] + shard_entries[shard].size();
    mapping.sequences.resize(shard_start[shards]);
    mapping.occurrences.resize(shard_start[shards]);
#pragma omp parallel for schedule(dynamic, 1)
    for (SignedSize shard = 0; shard < static_cast<SignedSize>(shards); ++shard)
    {
      for (auto& [sequence, entry] : mapping.entries[shard]) entry += shard_start[shard];
      for (Size k = 0; k < shard_entries[shard].size(); ++k)
      {
        const Size i = shard_entries[shard][k];
        mapping.sequences[shard_start[shard] + k] = residues[i];
        mapping.occurrences[shard_start[shard] + k] = std::move(found_in_index[i]);
      }
    }
    if (mapping.sequences.empty()) return; // nothing to map (applyProteinMapping_() decides)
    const auto [shortest, longest] = std::minmax_element(mapping.sequences.begin(), mapping.sequences.end(),
      [](const std::string_view a, const std::string_view b) { return a.size() < b.size(); });
    const Size min_length = shortest->size(), max_length = longest->size();

    std::vector<SequenceSpan> extra; // spans of 1. (database pass), 2. and 3.

    // 1. without the occurrences of the index: every span of the database with the residues of a sequence that
    //    PeptideIndexing accepts (isValidProduct() as in its search, which matches the residues literally here: the
    //    spans over ambiguous residues are those of 3.). Positions at which a span may start are prefiltered by their
    //    first residues (a bit set over the sequences' first prefix_length residues as a base-26 number), then looked up by
    //    the key of their first key_length residues. The database holds the letters A-Z only (checked above).
    //    With the cache of several searches and a simple rule: instead of the pass, each sequence is looked up by its siteKey()
    //    in the table of the positions at which a span may start (siteStartTable(), built once): every span that the pass
    //    accepts starts at one of them (isValidFullySpecific() requires it) and is checked alike there. The keys that begin with
    //    a sequence shorter than the key are a range of it.
    const Size key_length = std::min<Size>(min_length, 7); // (one Met-start table for all files with peptide:min_size 7, the default, or more)
    // isValidProduct() tokenizes with the regex per call (~20 us); a simple rule is evaluated directly
    SegmentRule rule;
    const bool simple_rule = enzyme.getSpecificity() == EnzymaticDigestion::SPEC_FULL
                             && parseSegmentRule(ProteaseDB::getInstance()->getEnzyme(enzyme_name)->getRegEx(), rule);
    const SiteStartTable* const site_starts = !index_occurrences && !own_cache && simple_rule
                                              ? cache->siteStarts(db, min_length, enzyme_name, rule) : nullptr;
    if (site_starts != nullptr)
    {
      const SiteStartTable& starts = *site_starts;
      constexpr Size block = 256; // (sequences that a thread takes at a time)
      collectSpans((mapping.sequences.size() + block - 1) / block, 1, enzyme, extra, [&](const Size b, const ProteaseDigestion&, std::vector<SequenceSpan>& found)
      {
        Size compared = 0;
        for (Size entry = b * block; entry < std::min((b + 1) * block, mapping.sequences.size()); ++entry)
        {
          const std::string_view sequence = mapping.sequences[entry];
          const uint64_t first = siteKey(sequence);
          const uint64_t last = first + (uint64_t(1) << 5 * (SITE_KEY_RESIDUES - std::min(sequence.size(), SITE_KEY_RESIDUES))) - 1;
          for (const SiteStart* s = std::lower_bound(starts.begin(), starts.end(), SiteStart{first, 0, 0});
               s != starts.end() && s->key <= last; ++s, ++compared)
          {
            const std::string& protein = db[s->protein].sequence;
            if (s->position + sequence.size() <= protein.size() && protein.compare(s->position, sequence.size(), sequence) == 0
                && isValidFullySpecific(rule, protein, s->position, sequence.size()))
            {
              found.emplace_back(entry, s->protein, s->position);
            }
          }
        }
        cache->compared += compared;
      });
    }
    else if (!index_occurrences)
    {
      std::vector<std::pair<uint64_t, Size>> keyed(mapping.sequences.size());
#pragma omp parallel for schedule(static)
      for (SignedSize entry = 0; entry < static_cast<SignedSize>(keyed.size()); ++entry)
      {
        keyed[entry] = {residueKey(mapping.sequences[entry], key_length), static_cast<Size>(entry)};
      }
      sortDistinct(keyed);
      const Size prefix_length = std::min<Size>(key_length, 6); // (39 MB of bits: selective also for 10^7 sequences)
      Size prefix_count = 1;
      for (Size i = 0; i < prefix_length; ++i) prefix_count *= 26;
      const auto prefix_of = [prefix_length](const char* residues)
      {
        Size code = 0;
        for (Size i = 0; i < prefix_length; ++i) code = code * 26 + static_cast<Size>(residues[i] - 'A');
        return code;
      };
      std::vector<uint64_t> prefix_bits((prefix_count + 63) / 64, 0);
      for (const std::string_view sequence : mapping.sequences)
      {
        const Size code = prefix_of(sequence.data());
        prefix_bits[code >> 6] |= uint64_t(1) << (code & 63);
      }
      collectSpans(db.size(), 16, enzyme, extra, [&](const Size p, const ProteaseDigestion& thread_enzyme, std::vector<SequenceSpan>& found)
      {
        const std::string& protein = db[p].sequence;
        for (Size position = 0; position + min_length <= protein.size(); ++position)
        {
          if (simple_rule && !isSpecificStart(rule, protein, position)) continue;
          const Size code = prefix_of(protein.data() + position);
          if (((prefix_bits[code >> 6] >> (code & 63)) & 1) == 0) continue;
          const uint64_t key = residueKey(std::string_view(protein).substr(position), key_length);
          for (auto k = std::lower_bound(keyed.begin(), keyed.end(), std::make_pair(key, Size(0)));
               k != keyed.end() && k->first == key; ++k)
          {
            const std::string_view sequence = mapping.sequences[k->second];
            if (position + sequence.size() <= protein.size() && protein.compare(position, sequence.size(), sequence) == 0
                && (simple_rule ? isValidFullySpecific(rule, protein, position, sequence.size())
                                : thread_enzyme.isValidProduct(protein, static_cast<int>(position), static_cast<int>(sequence.size()), true, true, false)))
            {
              found.emplace_back(k->second, static_cast<UInt32>(p), static_cast<UInt32>(position));
            }
          }
        }
      });
    }

    // 2. positions 1 and 2 of proteins that start with M: found through their first residues (unspecific, or without the
    //    occurrences of the index: spans of 1.)
    else if (!unspecific)
    {
      const std::vector<MetStart>& starts = cache->metStarts(db, key_length);
      collectSpans(mapping.sequences.size(), 256, enzyme, extra, [&](const Size entry, const ProteaseDigestion& thread_enzyme, std::vector<SequenceSpan>& found)
      {
        const std::string_view sequence = mapping.sequences[entry];
        const uint64_t key = residueKey(sequence, key_length);
        for (auto s = std::lower_bound(starts.begin(), starts.end(), std::make_tuple(key, UInt32(0), UInt32(0)));
             s != starts.end() && std::get<0>(*s) == key; ++s)
        {
          const UInt32 protein = std::get<1>(*s), position = std::get<2>(*s);
          const std::string& protein_sequence = db[protein].sequence;
          if (position + sequence.size() <= protein_sequence.size() && protein_sequence.compare(position, sequence.size(), sequence) == 0
              && thread_enzyme.isValidProduct(protein_sequence, static_cast<int>(position), static_cast<int>(sequence.size()), true, true, false))
          {
            found.emplace_back(entry, protein, position);
          }
        }
      });
    }

    // 3. spans over ambiguous residues
    if (!scan.ambiguous_proteins.empty())
    {
      const AmbiguousSpans spans(mapping.sequences, min_length, max_length, aaa_max);
      collectSpans(scan.ambiguous_proteins.size(), 16, enzyme, extra, [&](const Size i, const ProteaseDigestion& thread_enzyme, std::vector<SequenceSpan>& found)
      {
        const UInt32 p = scan.ambiguous_proteins[i];
        std::vector<std::pair<UInt32, UInt32>> matches;
        spans.find(db[p].sequence, matches);
        for (const auto& [entry, position] : matches)
        {
          if (thread_enzyme.isValidProduct(db[p].sequence, static_cast<int>(position), static_cast<int>(mapping.sequences[entry].size()), true, true, false))
          {
            found.emplace_back(static_cast<Size>(entry), p, position);
          }
        }
      });
    }

    // all spans of every sequence, ascending and once (2. may find spans of 1. again, 3. a span twice)
    // (grouped by entry through counts, then appended per entry in parallel: in the order of `extra` within an entry,
    // which the sort below makes irrelevant)
    if (!extra.empty())
    {
      std::vector<Size> first(mapping.occurrences.size() + 1, 0);
      for (const auto& found : extra) ++first[std::get<0>(found) + 1];
      for (Size k = 1; k < first.size(); ++k) first[k] += first[k - 1];
      std::vector<Occurrence> grouped(extra.size());
      {
        std::vector<Size> next(first.begin(), first.end() - 1);
        for (const auto& [entry, protein, position] : extra) grouped[next[entry]++] = Occurrence(protein, position);
      }
      std::vector<SequenceSpan>().swap(extra);
#pragma omp parallel for schedule(dynamic, 256)
      for (SignedSize k = 0; k < static_cast<SignedSize>(mapping.occurrences.size()); ++k)
      {
        if (first[k] == first[k + 1]) continue;
        try
        {
          mapping.occurrences[k].insert(mapping.occurrences[k].end(), grouped.begin() + first[k], grouped.begin() + first[k + 1]);
        }
        catch (...)
        {
          error.set(k);
        }
      }
      error.rethrow();
    }
#pragma omp parallel for schedule(dynamic, 256)
    for (SignedSize k = 0; k < static_cast<SignedSize>(mapping.occurrences.size()); ++k)
    {
      std::vector<Occurrence>& occurrences = mapping.occurrences[k];
      std::sort(occurrences.begin(), occurrences.end());
      occurrences.erase(std::unique(occurrences.begin(), occurrences.end()), occurrences.end());
    }
  }

  bool VerSEAlgorithm::applyProteinMapping_(const ProteinMapping_& mapping,
                                            const std::vector<FASTAFile::FASTAEntry>& db,
                                            const Param& indexer_parameters,
                                            std::vector<ProteinIdentification>& protein_ids,
                                            PeptideIdentificationList& peptide_ids,
                                            std::string& fallback_reason)
  {
    if (!mapping.fallback_reason.empty())
    {
      fallback_reason = mapping.fallback_reason;
      return false;
    }
    if (protein_ids.size() != 1)
    {
      fallback_reason = "not exactly one identification run";
      return false;
    }
    {
      // PeptideIndexing changes its cleavage rules for results of X! Tandem and MS-GF+
      std::string engine = protein_ids[0].getOriginalSearchEngineName();
      StringUtils::toUpper(engine);
      const ProteinIdentification::SearchParameters& search_parameters = protein_ids[0].getSearchParameters();
      if (engine == "XTANDEM" || engine == "MS-GF+" || engine == "MSGFPLUS"
          || search_parameters.metaValueExists("SE:XTandem") || search_parameters.metaValueExists("SE:MS-GF+"))
      {
        fallback_reason = "results of X! Tandem or MS-GF+";
        return false;
      }
    }

    // the sequence entry of every hit (PeptideIndexing maps the unmodified sequence)
    std::vector<Size> first_hit(peptide_ids.size() + 1, 0);
    for (Size i = 0; i < peptide_ids.size(); ++i) first_hit[i + 1] = first_hit[i] + peptide_ids[i].getHits().size();
    if (first_hit.back() == 0)
    {
      fallback_reason = "no peptide hits"; // PeptideIndexing's own handling (PEPTIDE_IDS_EMPTY)
      return false;
    }
    std::vector<Size> hit_entry(first_hit.back());
    bool all_mapped = true;
    FirstError error; // (an allocation failure)
#pragma omp parallel for schedule(dynamic, 64) reduction(&& : all_mapped)
    for (SignedSize i = 0; i < static_cast<SignedSize>(peptide_ids.size()); ++i)
    {
      try
      {
        const std::vector<PeptideHit>& hits = peptide_ids[i].getHits();
        for (Size h = 0; h < hits.size(); ++h)
        {
          const Size entry = mapping.find(hits[h].getSequence().toUnmodifiedString());
          const bool mapped = entry < mapping.sequences.size() && !mapping.occurrences[entry].empty();
          all_mapped = all_mapped && mapped;
          if (mapped) hit_entry[first_hit[i] + h] = entry;
        }
      }
      catch (...)
      {
        error.set(i);
      }
    }
    error.rethrow();
    if (!all_mapped)
    {
      fallback_reason = "a hit whose sequence was not mapped: with an ambiguous residue, longer than 127 residues, or no longer than aaa_max";
      return false;
    }

    const std::string decoy_string = indexer_parameters.getValue("decoy_string").toString();
    const bool decoy_prefix = indexer_parameters.getValue("decoy_string_position").toString() == "prefix";
    // the proteins of the hits
    std::vector<uint8_t> entry_used(mapping.occurrences.size(), 0);
    for (const Size entry : hit_entry) entry_used[entry] = 1;
    std::vector<uint8_t> protein_used(db.size(), 0);
    for (Size entry = 0; entry < entry_used.size(); ++entry)
    {
      if (!entry_used[entry]) continue;
      for (const Occurrence& occurrence : mapping.occurrences[entry]) protein_used[occurrence.first] = 1;
    }
    std::vector<UInt32> proteins; // in database order (PeptideIndexing's std::set of protein indices)
    for (Size p = 0; p < db.size(); ++p)
    {
      if (protein_used[p]) proteins.push_back(static_cast<UInt32>(p));
    }
    std::vector<uint8_t> is_decoy(db.size(), 0); // (of these proteins)
    bool any_decoy = false;
#pragma omp parallel for schedule(static) reduction(|| : any_decoy)
    for (SignedSize k = 0; k < static_cast<SignedSize>(proteins.size()); ++k)
    {
      const std::string& accession = db[proteins[k]].identifier;
      const bool decoy = decoy_prefix ? StringUtils::hasPrefix(accession, decoy_string) : StringUtils::hasSuffix(accession, decoy_string);
      is_decoy[proteins[k]] = decoy;
      any_decoy = any_decoy || decoy;
    }
    if (!any_decoy && indexer_parameters.getValue("missing_decoy_action").toString() != "silent")
    {
      fallback_reason = "no hit maps to a decoy"; // PeptideIndexing's warning or error
      return false;
    }

    // The meta value names in the order in which PeptideIndexing registers them (its first hit is mapped): MetaInfo
    // keeps, and idXML writes, the values of a hit ordered by registry index
    MetaInfoRegistry& registry = MetaInfoInterface::metaRegistry();
    const UInt target_decoy = registry.registerName("target_decoy");
    const UInt protein_references = registry.registerName("protein_references");
    const DataValue target("target"), decoy("decoy"), target_and_decoy("target+decoy"), unique("unique"), non_unique("non-unique");

    // the evidences of every hit, in PeptideIndexing's order (protein, position)
#pragma omp parallel for schedule(dynamic, 64)
    for (SignedSize i = 0; i < static_cast<SignedSize>(peptide_ids.size()); ++i)
    {
      std::vector<PeptideHit>& hits = peptide_ids[i].getHits();
      try
      {
        for (Size h = 0; h < hits.size(); ++h)
        {
          PeptideHit& hit = hits[h];
          const std::vector<Occurrence>& occurrences = mapping.occurrences[hit_entry[first_hit[i] + h]];
          const Size length = hit.getSequence().size();
          std::vector<PeptideEvidence> evidences;
          evidences.reserve(occurrences.size());
          bool in_target = false, in_decoy = false;
          Size protein_count = 0;
          UInt32 last_protein = std::numeric_limits<UInt32>::max();
          for (const auto& [protein, position] : occurrences)
          {
            const std::string& sequence = db[protein].sequence;
            const char before = (position == 0) ? PeptideEvidence::N_TERMINAL_AA : sequence[position - 1];
            const char after = (position + length >= sequence.size()) ? PeptideEvidence::C_TERMINAL_AA : sequence[position + length];
            evidences.emplace_back(db[protein].identifier, static_cast<Int>(position), static_cast<Int>(position + length) - 1, before, after);
            if (protein != last_protein)
            {
              last_protein = protein;
              ++protein_count;
            }
            (is_decoy[protein] ? in_decoy : in_target) = true;
          }
          hit.setPeptideEvidences(std::move(evidences));
          hit.setMetaValue(target_decoy, (in_target && in_decoy) ? target_and_decoy : (in_target ? target : decoy));
          hit.setMetaValue(protein_references, protein_count == 1 ? unique : non_unique);
        }
      }
      catch (...)
      {
        error.set(i);
      }
    }
    error.rethrow();

    // the protein hits: the proteins of the hits (keep_unreferenced_proteins = false), in database order
    std::vector<ProteinHit> protein_hits(proteins.size());
#pragma omp parallel for schedule(static)
    for (SignedSize k = 0; k < static_cast<SignedSize>(proteins.size()); ++k)
    {
      try
      {
        protein_hits[k].setAccession(db[proteins[k]].identifier);
        protein_hits[k].setMetaValue(target_decoy, is_decoy[proteins[k]] ? decoy : target);
      }
      catch (...)
      {
        error.set(k);
      }
    }
    error.rethrow();
    protein_ids[0].getHits() = std::move(protein_hits);

    // PeptideIndexing's settings, as it records them
    ProteaseDigestion enzyme;
    enzyme.setEnzyme(indexer_parameters.getValue("enzyme:name").toString());
    enzyme.setSpecificity(ProteaseDigestion::getSpecificityByName(indexer_parameters.getValue("enzyme:specificity").toString()));
    ProteinIdentification::SearchParameters search_parameters = protein_ids[0].getSearchParameters();
    search_parameters.setMetaValue("PeptideIndexer:decoy_string", decoy_string);
    search_parameters.setMetaValue("PeptideIndexer:decoy_string_position", decoy_prefix ? "prefix" : "suffix");
    search_parameters.setMetaValue("PeptideIndexer:enzyme", enzyme.getEnzymeName());
    search_parameters.setMetaValue("PeptideIndexer:enzyme_specificity", EnzymaticDigestion::NamesOfSpecificity[enzyme.getSpecificity()]);
    search_parameters.setMetaValue("PeptideIndexer:aaa_max", static_cast<Int>(indexer_parameters.getValue("aaa_max")));
    search_parameters.setMetaValue("PeptideIndexer:mismatches_max", static_cast<Int>(indexer_parameters.getValue("mismatches_max")));
    search_parameters.setMetaValue("PeptideIndexer:IL_equivalent", indexer_parameters.getValue("IL_equivalent").toBool() ? "true" : "false");
    search_parameters.setMetaValue("PeptideIndexer:allow_nterm_protein_cleavage",
                                   indexer_parameters.getValue("allow_nterm_protein_cleavage").toBool() ? "true" : "false");
    search_parameters.setMetaValue("PeptideIndexer:unmatched_action", indexer_parameters.getValue("unmatched_action").toString());
    search_parameters.setMetaValue("PeptideIndexer:missing_decoy_action", indexer_parameters.getValue("missing_decoy_action").toString());
    protein_ids[0].setSearchParameters(std::move(search_parameters));
    return true;
  }

  Param VerSEAlgorithm::indexerParameters_(const std::string& decoy_string, const bool decoy_is_prefix) const
  {
    Param param_pi = PeptideIndexing().getParameters();
    // Use the effective decoy marker/position that was searched, avoiding PeptideIndexing's own auto-detection
    // (decoy_prefix_ when target-only; missing_decoy_action=silent keeps it quiet when none match).
    param_pi.setValue("decoy_string", decoy_string.empty() ? decoy_prefix_ : decoy_string);
    param_pi.setValue("decoy_string_position", decoy_is_prefix ? "prefix" : "suffix");
    param_pi.setValue("enzyme:name", enzyme_);
    // The PeptideIndexer drops peptides whose termini do not match the configured specificity, so it must agree with the
    // search-time setting: otherwise semi-specific / non-specific PSMs would be silently filtered out.
    param_pi.setValue("enzyme:specificity",
                      EnzymaticDigestion::NamesOfSpecificity[peptide_enzyme_specificity_]);
    param_pi.setValue("missing_decoy_action", "silent");
    return param_pi;
  }

  VerSEAlgorithm::ExitCodes VerSEAlgorithm::mapProteins_(const ProteinMapping_& mapping,
                                                         std::vector<FASTAFile::FASTAEntry>& db,
                                                         const Param& indexer_parameters,
                                                         std::vector<ProteinIdentification>& protein_ids,
                                                         PeptideIdentificationList& peptide_ids) const
  {
    if (protein_mapping_from_index_)
    {
      std::string fallback_reason;
      if (applyProteinMapping_(mapping, db, indexer_parameters, protein_ids, peptide_ids, fallback_reason))
      {
        OPENMS_LOG_INFO << "[VerSE] Protein mapping from " << (mapping.residues.empty() ? "the fragment index: " : "one pass over the database: ")
                        << mapping.sequences.size() << " sequences, " << protein_ids[0].getHits().size() << " proteins." << std::endl;
        return ExitCodes::EXECUTION_OK;
      }
      OPENMS_LOG_INFO << "[VerSE] Protein mapping with PeptideIndexing (" << fallback_reason << ")." << std::endl;
    }
    PeptideIndexing indexer;
    indexer.setParameters(indexer_parameters);
    switch (indexer.run(db, protein_ids, peptide_ids))
    {
      case PeptideIndexing::ExitCodes::EXECUTION_OK:
      case PeptideIndexing::ExitCodes::PEPTIDE_IDS_EMPTY: return ExitCodes::EXECUTION_OK;
      case PeptideIndexing::ExitCodes::DATABASE_EMPTY: return ExitCodes::INPUT_FILE_EMPTY;
      case PeptideIndexing::ExitCodes::UNEXPECTED_RESULT: return ExitCodes::UNEXPECTED_RESULT;
      default: return ExitCodes::UNKNOWN_ERROR;
    }
  }

  // =====================================================================
  // Shared protein-FDR finalization for a COMPLETE protein set. Single source
  // of truth for both the file-based search() below and the VerSE TOPP tool's
  // single-file path (the two previously held byte-identical copies).
  // =====================================================================
  // static
  std::string VerSEAlgorithm::inferProteins(std::vector<ProteinIdentification>& protein_ids,
                                            const PeptideIdentificationList& peptide_ids,
                                            const PeptideIdentificationList& inference_only_psms)
  {
    if (protein_ids.empty()) { return ""; }
    ProteinIdentification& run = protein_ids[0];

    // Copies of the best hits with what the inference reads (sequence, charge, peptide evidences, target/decoy and
    // the scores), in the run: the inference switches their scores and filters them, while the PSMs stay as they are.
    // PSMs without hits are left out, as the score switch reads the first PSM.
    PeptideIdentificationList psms;
    psms.reserve(peptide_ids.size() + inference_only_psms.size());
    std::vector<std::string> keys;
    const auto add = [&](const PeptideIdentification& id)
    {
      if (id.getHits().empty()) { return; }
      const PeptideHit* best = &id.getHits()[0];
      for (const PeptideHit& hit : id.getHits())
      {
        if (id.isHigherScoreBetter() ? hit.getScore() > best->getScore() : hit.getScore() < best->getScore()) { best = &hit; }
      }
      PeptideHit hit(best->getScore(), best->getRank(), best->getCharge(), best->getSequence());
      hit.setPeptideEvidences(best->getPeptideEvidences());
      best->getKeys(keys);
      for (const std::string& key : keys)
      {
        if (key == Constants::UserParam::TARGET_DECOY || Scores::isKnownScoreType(key)) { hit.setMetaValue(key, best->getMetaValue(key)); }
      }
      PeptideIdentification& copy = psms.emplace_back();
      copy.setIdentifier(run.getIdentifier());
      copy.setScoreType(id.getScoreType());
      copy.setHigherScoreBetter(id.isHigherScoreBetter());
      copy.setHits({std::move(hit)});
    };
    for (const PeptideIdentification& id : peptide_ids)
    {
      if (id.getIdentifier() == run.getIdentifier()) { add(id); } // the PSMs of other runs are not the run's evidence
    }
    for (const PeptideIdentification& id : inference_only_psms) { add(id); }

    // The protein score: the best PEP of its PSMs, if they have one (Percolator's, also when its q-value is the main
    // score), as ProteomicsLFQ scores proteins; otherwise the best search engine score (e.g. 'ln(hyperscore)', also
    // after FDR:PSM made the q-value the main score). The q-values themselves rank the proteins coarsely: many PSMs
    // share the best q-value.
    // Every PSM must have the score: when Percolator rescored only some files of a pooled set, only their PSMs have a
    // PEP, and all of them are then scored by VerSE's own score, which all have ('ln(hyperscore)', the main score, or
    // a meta value after rescoring or FDR:PSM).
    std::string score_type;
    if (!psms.empty())
    {
      const IDScoreSwitcherAlgorithm switcher;
      const auto all_have = [&](IDScoreSwitcherAlgorithm::ScoreType type)
      {
        return std::all_of(psms.begin(), psms.end(), [&](const PeptideIdentification& id)
                           { return !switcher.findScoreType(id, type).score_name.empty(); });
      };
      if (all_have(IDScoreSwitcherAlgorithm::ScoreType::PEP)) { score_type = "PEP"; }
      // (after useSearchEngineScore_(), VerSE's score is the main score of the copies, which "RAW" finds)
      else if (useSearchEngineScore_(psms) || all_have(IDScoreSwitcherAlgorithm::ScoreType::RAW)) { score_type = "RAW"; }
    }
    BasicProteinInferenceAlgorithm bpia;
    Param bpia_param = bpia.getParameters();
    bpia_param.setValue("score_type", score_type);
    bpia.setParameters(bpia_param);
    bpia.run(psms, run);
    return score_type;
  }

  // static
  void VerSEAlgorithm::removeProteinsReferencedByNeither_(std::vector<ProteinIdentification>& protein_ids,
                                                         const PeptideIdentificationList& peptide_ids,
                                                         const PeptideIdentificationList& also_referencing)
  {
    // the accessions each run's PSMs of either list reference (as IDFilter::removeUnreferencedProteins(), by identifier)
    std::map<std::string, std::unordered_set<std::string>> referenced;
    for (const PeptideIdentificationList* list : {&peptide_ids, &also_referencing})
    {
      for (const PeptideIdentification& id : *list)
      {
        std::unordered_set<std::string>& accessions = referenced[id.getIdentifier()];
        for (const PeptideHit& hit : id.getHits())
        {
          for (const PeptideEvidence& evidence : hit.getPeptideEvidences()) { accessions.insert(evidence.getProteinAccession()); }
        }
      }
    }
    for (ProteinIdentification& run : protein_ids)
    {
      const std::unordered_set<std::string>& accessions = referenced[run.getIdentifier()];
      std::vector<ProteinHit>& hits = run.getHits();
      hits.erase(std::remove_if(hits.begin(), hits.end(), [&](const ProteinHit& hit) { return !accessions.contains(hit.getAccession()); }),
                 hits.end());
    }
  }

  // static
  void VerSEAlgorithm::removeUnreportedProteins(std::vector<ProteinIdentification>& protein_ids,
                                                const PeptideIdentificationList& peptide_ids,
                                                const PeptideIdentificationList& also_referencing)
  {
    if (also_referencing.empty()) { IDFilter::removeUnreferencedProteins(protein_ids, peptide_ids); }
    else { removeProteinsReferencedByNeither_(protein_ids, peptide_ids, also_referencing); }
    for (ProteinIdentification& run : protein_ids)
    {
      IDFilter::updateProteinGroups(run.getIndistinguishableProteins(), run.getHits());
      IDFilter::updateProteinGroups(run.getProteinGroups(), run.getHits());
    }
  }

  // static
  bool VerSEAlgorithm::applyCompleteSetProteinFDR(
      std::vector<ProteinIdentification>& protein_ids,
      PeptideIdentificationList& peptide_ids,
      const std::string& decoy_string,
      bool decoy_is_prefix,
      double protein_fdr,
      bool remove_decoys,
      const PeptideIdentificationList& inference_only_psms)
  {
    // Defensive: an empty decoy marker would make every protein match the prefix/suffix guard
    // below (hasPrefix(x, "") is always true) and corrupt picked-protein FDR. Callers gate on
    // have_decoys (so decoy_string is non-empty in practice), but this is a public static helper.
    if (decoy_string.empty())
    {
      OPENMS_LOG_WARN << "[VerSE] applyCompleteSetProteinFDR called with an empty decoy marker; "
                      << "skipping protein FDR (cannot identify decoys)." << std::endl;
      return false;
    }

    // Aggregate the best PSM score (PEP, or the search engine score) per peptide per protein over the reported PSMs and
    // the inference-only ones, then apply picked-protein FDR (Savitski et al. 2015) over the full target+decoy protein
    // set. The inference uses the best hit of each PSM, and so do the reported PSMs from here on.
    IDFilter::keepNBestHits(peptide_ids, 1);
    const std::string score_type = inferProteins(protein_ids, peptide_ids, inference_only_psms);

    const auto is_decoy = [&](const ProteinHit& ph)
    {
      return decoy_is_prefix ? StringUtils::hasPrefix(ph.getAccession(), decoy_string)
                             : StringUtils::hasSuffix(ph.getAccession(), decoy_string);
    };
    const auto& inferred = protein_ids[0].getHits();
    const Size decoy_proteins = static_cast<Size>(std::count_if(inferred.begin(), inferred.end(), is_decoy));
    const auto with_hits = [](const PeptideIdentification& id) { return !id.getHits().empty(); };
    const Size reported = static_cast<Size>(std::count_if(peptide_ids.begin(), peptide_ids.end(), with_hits));
    const Size inference_only = static_cast<Size>(std::count_if(inference_only_psms.begin(), inference_only_psms.end(), with_hits));
    OPENMS_LOG_INFO << "[VerSE] Protein inference on " << reported + inference_only << " PSMs (" << inference_only
                    << " of them up to FDR:protein_inference_PSM, not reported), protein score "
                    << (score_type.empty() ? "the main score" : score_type) << ": " << inferred.size() - decoy_proteins
                    << " target and " << decoy_proteins << " decoy proteins." << std::endl;

    // Picked-protein FDR needs identified decoy PROTEINS, not merely a decoy database: if PSM-level
    // filtering removed all decoy evidence, q-values would be estimated from targets only. The
    // callers gate on a DB-level / pre-inference "decoys present" check, which does not catch this
    // post-inference target-only edge -- guard it here.
    if (decoy_proteins == 0)
    {
      OPENMS_LOG_WARN << "[VerSE] Protein FDR requested but no decoy proteins remain after inference "
                      << "(marker '" << decoy_string << "'); skipping picked-protein FDR to avoid "
                      << "target-only q-values." << std::endl;
      removeUnreportedProteins(protein_ids, peptide_ids); // the proteins only inference-only PSMs support
      return false;
    }

    FalseDiscoveryRate fdr;
    if (!remove_decoys)
    {
      // By default the picked-protein FDR drops the decoy proteins from the run; keep them, with q-values, so that the
      // filter below applies to them as to the targets (as mergeFileResults() does). The targets' q-values are the same.
      Param fdr_param = fdr.getParameters();
      fdr_param.setValue("add_decoy_proteins", "true");
      fdr.setParameters(fdr_param);
    }
    fdr.applyPickedProteinFDR(protein_ids[0], decoy_string, decoy_is_prefix);
    IDFilter::filterHitsByScore(protein_ids, protein_fdr);
    // The indistinguishable groups have q-values of their own (the picked FDR of the groups, which counts a group
    // once, however many targets it holds): a group whose proteins pass can still be above the cutoff. Filter the
    // groups at the cutoff too, and keep only the proteins of the groups that pass, so that every reported protein
    // and group is within it.
    std::vector<ProteinIdentification::ProteinGroup>& groups = protein_ids[0].getIndistinguishableProteins();
    if (!groups.empty())
    {
      IDFilter::filterGroupsByScore(groups, protein_fdr, protein_ids[0].isHigherScoreBetter());
      IDFilter::removeUngroupedProteins(groups, protein_ids[0].getHits());
    }

    // Decoy removal is the finalization step. removeDecoyHits strips decoy PSMs; decoy
    // proteins then fall out as unreferenced. Repair indistinguishable-protein and
    // protein-group references and drop peptide evidence pointing at removed proteins,
    // else idXML storage fails on dangling references.
    if (remove_decoys)
    {
      IDFilter::removeDecoyHits(peptide_ids);
      IDFilter::removeEmptyIdentifications(peptide_ids);
    }
    // Proteins (and groups) without a reported PSM go: the decoys once their PSMs are removed, and the proteins that
    // only inference-only PSMs support.
    removeUnreportedProteins(protein_ids, peptide_ids);
    // A PSM all of whose proteins failed the protein FDR goes too (as in ProteomicsLFQ): it would be reported without
    // any protein (no protein accession, start, end or flanking residues), so every reported PSM maps to a reported
    // protein. The proteins of the PSMs that stay are not affected.
    IDFilter::removeDanglingProteinReferences(peptide_ids, protein_ids, /*remove_peptides_without_reference=*/ true);
    IDFilter::removeEmptyIdentifications(peptide_ids);

    OPENMS_LOG_INFO << "[VerSE] Protein inference + picked-protein FDR: "
                    << protein_ids[0].getHits().size() << " proteins at "
                    << protein_fdr * 100 << "% FDR." << std::endl;
    return true;
  }
} // namespace OpenMS
