// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer:  $
// $Authors: Raphael Förster $
// --------------------------------------------------------------------------

#include <OpenMS/ANALYSIS/ID/VERSE/VerSEAlgorithm.h>
#include <OpenMS/ANALYSIS/ID/VERSE/VerSEResources.h>
#include "VerSEImpl.h"
#include "../GPU/CandidateScorer.h"

#include <OpenMS/ANALYSIS/ID/CoIsolationDetector.h>
#include <OpenMS/ANALYSIS/ID/FragmentIndex.h>
#include <OpenMS/ANALYSIS/ID/HyperScore.h>
#include <OpenMS/CHEMISTRY/DecoyGenerator.h>
#include <OpenMS/CHEMISTRY/ProteaseDB.h>
#include <OpenMS/CHEMISTRY/ProteaseDigestion.h>
#include <OpenMS/CHEMISTRY/Residue.h>
#include <OpenMS/CHEMISTRY/ResidueDB.h>
#include <OpenMS/CHEMISTRY/TheoreticalSpectrumGenerator.h>
#include <OpenMS/CONCEPT/Constants.h>
#include <OpenMS/CONCEPT/HashUtils.h>
#include <OpenMS/DATASTRUCTURES/Param.h>
#include <OpenMS/DATASTRUCTURES/FASTAContainer.h>
#include <OpenMS/FORMAT/FASTAFile.h>
#include <OpenMS/FORMAT/FileHandler.h>
#include <OpenMS/CONCEPT/LogStream.h>
#include <OpenMS/METADATA/PeptideIdentificationList.h>
#include <OpenMS/METADATA/ProteinIdentification.h>
#include <OpenMS/KERNEL/MSExperiment.h>
#include <OpenMS/KERNEL/MSSpectrum.h>
#include <OpenMS/KERNEL/Peak1D.h>
#include <OpenMS/KERNEL/StandardTypes.h>
#include <OpenMS/MATH/MathFunctions.h>
#include <OpenMS/SYSTEM/PathUtils.h>
#include <OpenMS/SYSTEM/StopWatch.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <deque>
#include <exception>
#include <filesystem>
#include <functional>
#include <future>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#ifdef _OPENMP
  #include <omp.h>
#endif
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
  #include <intrin.h> // _mm_prefetch (prefetchForRead)
#endif

using namespace std;

namespace OpenMS
{
  using namespace Internal::VerSEAlgorithmHelpers;

  // =====================================================================
  // Build a SearchContext (decoys + FragmentIndex) from a FASTA database.
  // Hoisted out of the in-memory search() body so callers can build the
  // index once and reuse it across many spectrum files.
  // =====================================================================
  Param VerSEAlgorithm::fragmentIndexParameters_(bool electron_ions) const
  {
    // Only the parameters the FragmentIndex defines, with VerSE's values: VerSE defines every one of them in the
    // same way, except fragmentIndexParametersNotShared(), which are set below (checked in the constructor,
    // FragmentIndex::checkSharedParameters()). VerSE's other parameters (calibration, rescoring, PeptDeep, ...)
    // are its own: passed on, each FragmentIndex::setParameters() warned about every one of them as unknown, for
    // every index built (several per spectrum file).
    static const Param fragment_index_defaults = FragmentIndex().getDefaults();
    Param p = fragment_index_defaults;
    p.updateExisting(getParameters());
    // The parameters of fragmentIndexParametersNotShared():
    // FragmentIndex has its own boolean 'decoys' flag {true,false}; VerSE's enum
    // value (auto/generate/ignore) would fail its validation. VerSE builds the
    // decoy-augmented database itself, so the FragmentIndex must never generate.
    p.setValue("decoys", "false");
    // VerSE's ions:by_activation is resolved by the caller, which knows the spectra. The c and z+1 ions
    // for electron-activated spectra go into a set of their own, which the other spectra are not
    // matched against (see scoreSpectraAgainstIndex_).
    p.setValue("ions:electron_ions", electron_ions ? "true" : "false");
    // VerSE's fragment:min_matched_ions counts the matched ions of the scoring (min_matched_ions_), as Sage's
    // min_matched_peaks does. The index leaves out the ions of fragment:min_ion_index and those outside the fragment
    // m/z range, so the same minimum on the index matches asked for that many matches among fewer ions and dropped
    // sparse spectra before they were scored. The index only ranks the candidates by their matched index ions.
    // With raw retrieval (fragment:query_spectrum), the minimum is not also accepted on the index matches in the raw
    // peaks: on sparse low-input spectra such candidates, which match few scored peaks, are mostly wrong (on a 250 pg
    // Astral run, accepting them as well gave 1,067 PSMs at 1% FDR instead of 1,337).
    p.setValue("fragment:min_matched_ions", 1);
    if (!without_gpu_.empty()) { p.setValue("gpu", "off"); }
    p.setValue("low_memory", lowMemory_() ? "true" : "false"); // (VerSE has 'auto', too)
    return p;
  }

  namespace
  {
    /**
      @brief DecoyHelper::findDecoyString(@p db, quiet = true), with the OpenMP threads for large databases.

      DecoyHelper::countDecoys() sums, over the proteins, the matches of the prefix and the suffix pattern and keeps,
      per match, the spelling of its last occurrence (within a protein the suffix after the prefix). Chunks of
      consecutive proteins counted on their own and joined in their order give the same. The decision is the one of
      findDecoyString() for these statistics; it does not depend on the order in which it looks at the matches,
      since at most one prefix and one suffix can reach 80% of all prefixes or suffixes.

      At most 8 threads, and one more per 100,000 entries: the step (about 60 ms serially for 50,000 entries) gains little
      beyond 4 threads, and a larger team costs CPU time (measured at 64 threads: 2-4 CPU-s per run for no shorter wall time).

      Most accessions cannot match a pattern, and searching for the suffix pattern tries every position: an accession
      is searched only if mayMatchDecoyPattern() says it can match.

      @param[in] db The proteins
      @param[out] marked The accessions that match the prefix pattern and those that match the suffix pattern, together
    */
    DecoyHelper::Result findDecoyStringInParallel(const std::vector<FASTAFile::FASTAEntry>& db, Size& marked)
    {
      // Whether DecoyHelper's prefix (or suffix) pattern can match the lower-case accession: "^(decoy_*|dec_*|...)"
      // matches exactly the accessions that start with an affix, "(_decoy*|_dec*|...)$" exactly those that end with
      // '_', an affix without its last character and this character any number of times. Boost's ^ and $ also match
      // at the line breaks inside a text: such an accession is always searched.
      const auto mayMatchDecoyPattern = [](const std::string& lower, bool suffix)
      {
        if (lower.find_first_of("\n\r\f") != std::string::npos) { return true; }
        for (const std::string& affix : DecoyHelper::affixes)
        {
          if (!suffix)
          {
            if (StringUtils::hasPrefix(lower, affix)) { return true; }
            continue;
          }
          const std::string_view stem(affix.data(), affix.size() - 1);
          for (std::string_view head(lower); ; head.remove_suffix(1))
          {
            if (head.size() > stem.size() && head.substr(head.size() - stem.size()) == stem && head[head.size() - stem.size() - 1] == '_')
            {
              return true;
            }
            if (head.empty() || head.back() != affix.back()) { break; }
          }
        }
        return false;
      };
#ifdef _OPENMP
      const int max_threads = db.size() < 8192 ? 1 : static_cast<int>(8 + std::min<Size>(db.size() / 100'000, 1024));
      const int threads = omp_in_parallel() ? 1 : std::min(omp_get_max_threads(), max_threads);
#else
      const int threads = 1;
#endif
      struct Counts
      {
        std::map<std::string, std::pair<Size, Size>> count; ///< match -> occurrences as prefix, as suffix
        std::map<std::string, std::string> spelling;        ///< match -> spelling of its last occurrence
        Size prefixes = 0, suffixes = 0;
      };
      const SignedSize n = static_cast<SignedSize>(db.size());
      const SignedSize num_chunks = 4 * static_cast<SignedSize>(threads);
      std::vector<Counts> chunks(num_chunks);
      FirstError error; // (an allocation failure)
#pragma omp parallel num_threads(threads)
      {
        std::optional<RegularExpression> prefix_pattern, suffix_pattern;
        try
        {
          prefix_pattern.emplace(DecoyHelper::regexstr_prefix);
          suffix_pattern.emplace(DecoyHelper::regexstr_suffix);
        }
        catch (...) { error.set(-1); }
        std::string lower, match;
#pragma omp for schedule(dynamic, 1)
        for (SignedSize c = 0; c < num_chunks; ++c)
        {
          if (!suffix_pattern) { continue; }
          try
          {
            Counts& chunk = chunks[c];
            for (SignedSize i = n * c / num_chunks; i < n * (c + 1) / num_chunks; ++i)
            {
              const std::string& identifier = db[i].identifier;
              lower = identifier;
              StringUtils::toLower(lower);
              if (mayMatchDecoyPattern(lower, false) && prefix_pattern->search(lower, &match))
              {
                ++chunk.prefixes;
                ++chunk.count[match].first;
                chunk.spelling[match] = StringUtils::prefix(identifier, match.length());
              }
              if (mayMatchDecoyPattern(lower, true) && suffix_pattern->search(lower, &match))
              {
                ++chunk.suffixes;
                ++chunk.count[match].second;
                chunk.spelling[match] = StringUtils::suffix(identifier, match.length());
              }
            }
          }
          catch (...) { error.set(c); }
        }
      }
      error.rethrow();
      Counts all;
      for (const Counts& chunk : chunks) // in order: later chunks hold later proteins
      {
        all.prefixes += chunk.prefixes;
        all.suffixes += chunk.suffixes;
        for (const auto& [match, count] : chunk.count)
        {
          all.count[match].first += count.first;
          all.count[match].second += count.second;
        }
        for (const auto& [match, spelling] : chunk.spelling) all.spelling[match] = spelling;
      }
      marked = all.prefixes + all.suffixes;
      // DecoyHelper::findDecoyString()'s decision
      const double proteins = static_cast<double>(db.size());
      if (static_cast<double>(all.prefixes + all.suffixes) < 0.4 * proteins || all.prefixes == all.suffixes)
      {
        return {false, "?", true};
      }
      for (const auto& [match, count] : all.count)
      {
        if (static_cast<double>(count.first) / static_cast<double>(all.prefixes) >= 0.8 && static_cast<double>(count.first) / proteins >= 0.4)
        {
          return {true, all.spelling[match], true};
        }
      }
      for (const auto& [match, count] : all.count)
      {
        if (static_cast<double>(count.second) / static_cast<double>(all.suffixes) >= 0.8 && static_cast<double>(count.second) / proteins >= 0.4)
        {
          return {true, all.spelling[match], false};
        }
      }
      return {false, "?", true};
    }

    // Whether all entries have different accessions: in parallel, each thread checks those of its share of the hash values
    bool distinctAccessions(const std::vector<FASTAFile::FASTAEntry>& db)
    {
      std::vector<size_t> hashes(db.size());
#pragma omp parallel for schedule(static) if (db.size() >= 4096)
      for (SignedSize i = 0; i < static_cast<SignedSize>(db.size()); ++i)
      {
        hashes[static_cast<size_t>(i)] = std::hash<std::string_view>()(db[static_cast<size_t>(i)].identifier);
      }
      bool distinct = true;
      FirstError error; // (an allocation failure)
#pragma omp parallel if (db.size() >= 4096) reduction(&&: distinct)
      {
#ifdef _OPENMP
        const size_t threads = static_cast<size_t>(omp_get_num_threads()), thread = static_cast<size_t>(omp_get_thread_num());
#else
        const size_t threads = 1, thread = 0;
#endif
        try
        {
          std::unordered_set<std::string_view> seen;
          seen.reserve(db.size() / threads + 16);
          for (size_t i = 0; i < db.size() && distinct; ++i)
          {
            if (hashes[i] % threads == thread && !seen.emplace(db[i].identifier).second) { distinct = false; }
          }
        }
        catch (...) { error.set(static_cast<SignedSize>(thread)); }
      }
      error.rethrow();
      return distinct;
    }

    // The residue letters that AASequence::fromString() reads as an unmodified residue whose one-letter code is the
    // letter itself (every letter of ResidueDB): toString() and toUnmodifiedString() write a sequence of them unchanged.
    std::array<bool, 256> roundTripLetters()
    {
      std::array<bool, 256> letters{};
      for (int c = 'A'; c <= 'Z'; ++c)
      {
        const Residue* r = ResidueDB::getInstance()->getResidue(static_cast<unsigned char>(c));
        letters[c] = r != nullptr && !r->isModified() && r->getOneLetterCode() == std::string(1, static_cast<char>(c));
      }
      return letters;
    }

    // DecoyGenerator::reversePeptides(AASequence::fromString(protein), enzyme).toString() for a @p protein of
    // roundTripLetters(), on the string: the products of @p digestor (the enzyme without missed cleavages, fully specific,
    // as DecoyGenerator digests; digestUnmodified() gives the products of ProteaseDigestion::digest()), each reversed
    // except its last residue (the last product entirely), concatenated. Without @p digestor reverseProtein(): reversed.
    std::string reverseDecoy(std::string_view protein, const ProteaseDigestion* digestor, std::vector<std::pair<Size, Size>>& spans)
    {
      if (digestor == nullptr) { return std::string(protein.rbegin(), protein.rend()); }
      digestor->digestUnmodified(protein, spans, 1, 0);
      if (spans.empty()) { return std::string(protein); }
      std::string decoy;
      decoy.reserve(protein.size());
      for (Size i = 0; i < spans.size(); ++i)
      {
        const Size at = decoy.size();
        decoy.append(protein.substr(spans[i].first, spans[i].second));
        std::reverse(decoy.begin() + at, i + 1 == spans.size() ? decoy.end() : decoy.end() - 1);
      }
      return decoy;
    }
  }

  // static
  Size VerSEAlgorithm::removeDuplicateProteins(std::vector<FASTAFile::FASTAEntry>& db, const std::string& source)
  {
    // (usually every accession is new: then nothing to do)
    if (distinctAccessions(db)) { return 0; }
    // accession -> position of its first entry; the entries are compared by their sequences
    std::unordered_map<std::string_view, Size> first;
    first.reserve(db.size());
    std::vector<bool> repeated(db.size(), false);
    Size n_repeated = 0;
    for (Size i = 0; i < db.size(); ++i)
    {
      const auto [it, inserted] = first.emplace(db[i].identifier, i);
      if (inserted) { continue; }
      if (db[it->second].sequence != db[i].sequence)
      {
        throw Exception::ParseError(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION, source,
          "The protein database '" + source + "' has two entries of the accession '" + db[i].identifier + "' with "
          "different sequences (entries " + StringUtils::toStr(it->second + 1) + " and " + StringUtils::toStr(i + 1)
          + "). An accession must name one protein: rename or remove one of them.");
      }
      repeated[i] = true;
      ++n_repeated;
    }
    if (n_repeated == 0) { return 0; }
    first.clear(); // (views of the identifiers, which are moved below)
    Size kept = 0;
    for (Size i = 0; i < db.size(); ++i)
    {
      if (repeated[i]) { continue; }
      if (kept != i) { db[kept] = std::move(db[i]); }
      ++kept;
    }
    db.resize(kept);
    OPENMS_LOG_WARN << "[VerSE] The protein database '" << source << "' repeats " << n_repeated << " entr"
                    << (n_repeated == 1 ? "y" : "ies") << " (same accession and sequence as an entry before, e.g. the "
                    << "file or the contaminants were added twice); searching each protein once." << std::endl;
    return n_repeated;
  }

  namespace
  {
    /**
      @brief Refuses a database that already holds reversed decoys which their accessions do not show.

      Such decoys would be searched as targets, so their matches would be reported as identifications, and the decoys
      generated from them repeat target peptides: with decoy_method 'reverse' about 40 % of the reported PSMs matched
      both a target and a generated decoy in two test searches, at the cost of correct identifications.

      An entry counts if its sequence is the exact reverse of another entry's (without stop codons at the ends, in
      either case; repeated entries count once). A
      sequence that reads the same both ways does not count, nor does one short enough to meet its reverse by chance:
      the sequences of its length must outnumber the pairs of entries. In a database of targets and their reversed
      decoys every entry counts; half of them suffice, which leaves room for entries added afterwards. Fewer are only
      a warning.

      Decoys made in another way (shuffled, reversed per peptide) are not recognised.

      @param[in] db The protein database
      @param[in] prefix_parameter Name of the parameter that names the decoys, for the message
      @param[in] repeats_targets The decoys generated from the reversed entries would repeat target peptides
                                 (those made with decoy_method 'reverse'), for the message

      @throws Exception::InvalidParameter if at least half of the entries are the reverse of another one
    */
    void refuseReversedEntries(const std::vector<FASTAFile::FASTAEntry>& db, const std::string& prefix_parameter, bool repeats_targets)
    {
      // Most databases have no such entry, so the few that may be one are found first, in parallel and without a copy of the
      // sequences: the first 16 residues of such an entry read backwards are the first 16 of an entry of the same length.
      // Every beginning sets three bits in one word of a table with 32 bits per entry. Entries that only share these bits
      // are sorted out below, where the sequences are compared.
      const auto residuesOf = [&db](SignedSize i) // without stop codons at the ends
      {
        std::string_view v = db[static_cast<size_t>(i)].sequence;
        while (!v.empty() && v.front() == '*') { v.remove_prefix(1); }
        while (!v.empty() && v.back() == '*') { v.remove_suffix(1); }
        return v;
      };
      std::vector<std::atomic<uint64_t>> beginnings(db.size() / 2 + 1);
      const auto wordAndBits = [&beginnings](auto residue, size_t size)
      {
        std::array<char, 16> begin{};
        const size_t n = std::min(size, begin.size());
        for (size_t k = 0; k < n; ++k, ++residue) { begin[k] = static_cast<char>(*residue & ~0x20); } // (either case)
        size_t hash = fnv1a_hash_bytes(begin.data(), n);
        hash_combine(hash, size);
        const uint64_t bits = uint64_t(1) << (hash >> 58) | uint64_t(1) << (hash >> 52 & 63) | uint64_t(1) << (hash >> 46 & 63);
        return std::pair<size_t, uint64_t>(hash % beginnings.size(), bits);
      };
      const SignedSize n_entries = static_cast<SignedSize>(db.size());
#pragma omp parallel for schedule(static) if (n_entries >= 4096)
      for (SignedSize i = 0; i < n_entries; ++i)
      {
        const std::string_view v = residuesOf(i);
        const auto [word, bits] = wordAndBits(v.begin(), v.size());
        beginnings[word].fetch_or(bits, std::memory_order_relaxed);
      }
      std::vector<char> may_be_reversed(db.size());
#pragma omp parallel for schedule(static) if (n_entries >= 4096)
      for (SignedSize i = 0; i < n_entries; ++i)
      {
        const std::string_view v = residuesOf(i);
        const auto [word, bits] = wordAndBits(v.rbegin(), v.size());
        may_be_reversed[static_cast<size_t>(i)] = (beginnings[word].load(std::memory_order_relaxed) & bits) == bits;
      }

      // the residues of these entries, as they are searched: without stop codons at the ends, in uppercase
      std::deque<std::string> uppercase; // (a deque: the views of its strings stay valid)
      std::vector<std::pair<Size, std::string_view>> residues; // with the positions of the entries
      std::unordered_set<std::string_view> sequences; // (the reverse of an entry that counts counts, too: it is among them)
      for (Size i = 0; i < db.size(); ++i)
      {
        if (!may_be_reversed[i]) { continue; }
        std::string_view v = residuesOf(static_cast<SignedSize>(i));
        if (std::any_of(v.begin(), v.end(), [](char c) { return c >= 'a' && c <= 'z'; }))
        {
          uppercase.emplace_back(v);
          v = StringUtils::toUpper(uppercase.back());
        }
        residues.emplace_back(i, v);
        sequences.insert(v);
      }
      std::string reversed;
      std::erase_if(residues, [&](const auto& entry)
      {
        reversed.assign(entry.second.rbegin(), entry.second.rend());
        return reversed == entry.second || !sequences.contains(reversed);
      });
      if (residues.empty()) { return; }

      Size n_accessions = db.size(); // a repeated entry is searched, and counted, once
      if (!distinctAccessions(db))
      {
        std::unordered_set<std::string_view> accessions;
        for (const FASTAFile::FASTAEntry& e : db) { accessions.insert(e.identifier); }
        n_accessions = accessions.size();
      }
      Size min_length = 1;
      const double n_pairs = static_cast<double>(n_accessions) * static_cast<double>(n_accessions);
      for (double n_sequences = 20.0; n_sequences <= n_pairs; n_sequences *= 20.0) { ++min_length; }
      std::unordered_set<std::string_view> reversed_entries; // their accessions
      std::string example; // the last one: decoys mostly follow their targets
      for (const auto& [i, v] : residues)
      {
        if (v.size() < min_length) { continue; }
        reversed_entries.insert(db[i].identifier);
        example = db[i].identifier;
      }
      const Size n_reversed = reversed_entries.size();
      if (n_reversed == 0) { return; }

      const std::string found = StringUtils::toStr(n_reversed) + " of " + StringUtils::toStr(n_accessions)
        + " entries of the protein database are the exact reverse of another entry (e.g. '" + example + "')";
      const std::string remedy = "Set '" + prefix_parameter + "' to the prefix or suffix that marks the decoys, or use a "
        "database without decoys.";
      if (2 * n_reversed >= n_accessions)
      {
        throw Exception::InvalidParameter(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION,
          found + ": it already contains decoys, but not under a name that VerSE knows. They would be searched and reported "
          "as targets" + (repeats_targets ? ", and the decoys generated from them would repeat target peptides. " : ". ") + remedy);
      }
      OPENMS_LOG_WARN << "[VerSE] " << found << ". If these are decoys, they are searched and reported as "
                      << "targets. " << remedy << std::endl;
    }
  }

  bool VerSEAlgorithm::generatesWithKeepTermini_() const
  {
    return decoy_keep_termini_ && peptide_enzyme_specificity_ == EnzymaticDigestion::SPEC_FULL
           && enzyme_ != EnzymaticDigestion::UnspecificCleavage && enzyme_ != EnzymaticDigestion::NoCleavage;
  }

  bool VerSEAlgorithm::DecoyStrategy_::strips(const std::string& accession) const
  {
    return strip_existing && (strip_is_prefix ? StringUtils::hasPrefix(accession, strip_string) : StringUtils::hasSuffix(accession, strip_string));
  }

  VerSEAlgorithm::DecoyStrategy_
  VerSEAlgorithm::resolveDecoyStrategy_(const std::vector<FASTAFile::FASTAEntry>& db) const
  {
    // Detect pre-existing decoys. First the common-marker heuristic
    // (DecoyHelper: "decoy", "rev", "xxx", ... as prefix or suffix), then a
    // literal fall-back to the configured decoy_prefix so custom markers
    // outside the vocabulary are still recognised.
    // quiet=true: a target-only database is a normal case here (auto/generate
    // then synthesise decoys), so suppress DecoyHelper's "unable to determine
    // decoy string" ERROR/WARN noise — we handle the negative result ourselves.
    Size marked = 0; // the accessions with any marker that DecoyHelper knows
    const DecoyHelper::Result det = findDecoyStringInParallel(db, marked);

    bool existing = det.success;
    std::string ext_string = det.success ? det.name : decoy_prefix_;
    bool ext_is_prefix = det.success ? det.is_prefix : true;

    Size n_decoys = 0; // the entries with the marker (as PeptideIndexing finds them: this spelling exactly)
    if (!existing && !decoy_prefix_.empty())
    {
      Size n_prefix = 0, n_suffix = 0;
#pragma omp parallel for schedule(static) reduction(+: n_prefix, n_suffix) if (db.size() >= 4096)
      for (SignedSize i = 0; i < static_cast<SignedSize>(db.size()); ++i)
      {
        n_prefix += StringUtils::hasPrefix(db[i].identifier, decoy_prefix_);
        n_suffix += StringUtils::hasSuffix(db[i].identifier, decoy_prefix_);
      }
      if (n_prefix + n_suffix > 0)
      {
        existing = true;
        ext_string = decoy_prefix_;
        ext_is_prefix = n_prefix > 0; // prefer prefix when both orientations occur
        n_decoys = ext_is_prefix ? n_prefix : n_suffix;
      }
    }
    else if (existing)
    {
      n_decoys = countDecoyEntries_(db, ext_string, ext_is_prefix);
    }

    // Decoys would be generated from all entries: they must not hold decoys under a name that is not known above.
    if (!existing && decoy_mode_ != DecoyMode_::IGNORE) { refuseReversedEntries(db, paramName_("decoy_prefix"), !generatesWithKeepTermini_()); }

    DecoyStrategy_ s;
    switch (decoy_mode_)
    {
      case DecoyMode_::AUTO:
        if (existing)
        {
          // Reuse the decoys already in the database; never double-generate. Target-decoy FDR estimates the false
          // targets by the decoys, one decoy per target: with far fewer (e.g. a few entries of the decoy_prefix found
          // literally, which DecoyHelper's 40 % rule does not detect) or far more decoys, every q-value is off by
          // about that factor. Refuse such a database rather than reporting wrong FDRs.
          const Size n_targets = db.size() - n_decoys;
          if (static_cast<double>(n_decoys) < MIN_DECOYS_PER_TARGET * static_cast<double>(n_targets)
              || static_cast<double>(n_decoys) > MAX_DECOYS_PER_TARGET * static_cast<double>(n_targets))
          {
            throw Exception::InvalidParameter(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION,
              paramName_("decoys") + "=auto: the protein database has " + StringUtils::toStr(n_decoys) + " decoy protein(s) (marker '"
              + ext_string + "', " + (ext_is_prefix ? "prefix" : "suffix") + ") for " + StringUtils::toStr(n_targets)
              + " target protein(s). Target-decoy FDR needs about one decoy per target (VerSE reuses decoys at "
              + StringUtils::toStr(MIN_DECOYS_PER_TARGET) + " to " + StringUtils::toStr(MAX_DECOYS_PER_TARGET)
              + " per target); with these its q-values would be wrong. Set '" + paramName_("decoys") + "' to 'generate' to replace them "
              "with decoys generated from the targets, or use a database with one decoy per target.");
          }
          s.generate = false; s.strip_existing = false; s.have_decoys = true;
          s.decoy_string = ext_string; s.is_prefix = ext_is_prefix;
        }
        else
        {
          // No decoys present: synthesise them so target-decoy FDR is possible.
          s.generate = true; s.strip_existing = false; s.have_decoys = true;
          s.decoy_string = decoy_prefix_; s.is_prefix = true;
        }
        break;

      case DecoyMode_::GENERATE:
        if (existing)
        {
          OPENMS_LOG_WARN << "[VerSE] decoys=generate: removing pre-existing decoys (marker '"
                          << ext_string << "') and regenerating from the target proteins.\n";
        }
        else
        {
          // Nothing detected to strip. If the database still carries some decoy-like accessions
          // with a non-standard or too-sparse marker (below DecoyHelper's threshold, and not the
          // configured decoy_prefix), they are treated as targets and reversed into decoys-of-decoys.
          // Warn so the user can set -Search:decoy_prefix to the real marker or pre-clean the FASTA.
          if (marked > 0)
          {
            OPENMS_LOG_WARN << "[VerSE] decoys=generate: " << marked
                            << " accession(s) carry a decoy-like marker but too few to auto-detect, so "
                            << "they are not stripped and will be treated as targets (risking "
                            << "decoys-of-decoys). Set -Search:decoy_prefix to the actual marker or "
                            << "pre-clean the database.\n";
          }
        }
        s.generate = true; s.strip_existing = existing; s.have_decoys = true;
        s.decoy_string = decoy_prefix_; s.is_prefix = true;
        s.strip_string = ext_string; s.strip_is_prefix = ext_is_prefix;
        break;

      case DecoyMode_::IGNORE:
        if (existing)
        {
          OPENMS_LOG_WARN << "[VerSE] decoys=ignore: removing pre-existing decoys (marker '"
                          << ext_string << "'); searching the target proteins only.\n";
        }
        s.generate = false; s.strip_existing = existing; s.have_decoys = false;
        s.decoy_string.clear(); s.is_prefix = true;
        s.strip_string = ext_string; s.strip_is_prefix = ext_is_prefix;
        break;
    }
    return s;
  }

  namespace
  {
    // The segments {start, length} of @p sequence: digestor.digestUnmodified(sequence, spans, 1, 0) (fully specific, no
    // missed cleavages), with @p rule without the regex (~1 ms per protein with the regex): its tokenize_() yields 0 and
    // every site 0 < p < size, and every segment between consecutive ones (and the last one up to the end) is a product.
    void digestSegments(const ProteaseDigestion& digestor, const SegmentRule* rule, const std::string& sequence,
                        std::vector<std::pair<Size, Size>>& spans)
    {
      if (rule == nullptr)
      {
        digestor.digestUnmodified(sequence, spans, 1, 0);
        return;
      }
      spans.clear();
      if (sequence.empty()) return;
      Size start = 0;
      for (Size p = 1; p < sequence.size(); ++p)
      {
        if (rule->after[static_cast<unsigned char>(sequence[p - 1])] && !rule->not_before[static_cast<unsigned char>(sequence[p])])
        {
          spans.emplace_back(start, p - start);
          start = p;
        }
      }
      spans.emplace_back(start, sequence.size() - start);
    }

    // decoy_method 'keep_termini': the residues that stay in place inside a segment besides its first and last one,
    // derived from the cleavage rule @p regex of the search enzyme: every residue letter it names (the rules of the
    // ProteaseDB name them in lookarounds and character classes, ambiguity codes included) and P. A rule that tells
    // residues apart only by the letters it names then finds the target's sites in the decoy: inside a segment every
    // residue stays or trades places with one the rule treats alike. Trypsin and Trypsin/P: K, R, X and P, so the
    // decoys of DecoyDatabase's -Decoy:non_shuffle_pattern K,P,R except where an X precedes a P (Trypsin only; an X ends
    // a segment otherwise). Chymotrypsin: F, Y, W, L, J, X and P (K, R and P for every enzyme, as before, moved an F,
    // Y, W or L before P, which mostly made a new site).
    std::string keepTerminiFixedResidues(const std::string& regex)
    {
      std::string residues = "P";
      for (const char c : regex)
      {
        if (c >= 'A' && c <= 'Z' && residues.find(c) == std::string::npos) residues += c;
      }
      return residues;
    }

    // decoy_method 'keep_termini': OpenMS DecoyDatabase's construction (method reverse, Decoy:keepPeptideNTerm and
    // keepPeptideCTerm true; Decoy:non_shuffle_pattern @p fixed_residues of keepTerminiFixedResidues(), its default is
    // empty) with @p digestor (the search enzyme, no missed cleavages, full specificity): every segment as
    // by MRMDecoy::reversePeptideLight(segment, keepN, keepC, fixed_residues). Residues not in any segment (none for a
    // digest that tiles the protein) stay in place.
    std::string keepTerminiDecoy(const std::string& protein, const ProteaseDigestion& digestor, const SegmentRule* rule,
                                 const std::string& fixed_residues, std::vector<std::pair<Size, Size>>& spans)
    {
      digestSegments(digestor, rule, protein, spans);
      std::array<bool, 256> fixed {};
      for (const char c : fixed_residues) { fixed[static_cast<unsigned char>(c)] = true; }
      std::string decoy = protein;
      for (const auto& [start, length] : spans)
      {
        // in place: the residues that are not fixed, between the first one and the last one, trade places from the ends on
        for (Size a = start + 1, b = start + length - 1; a < b;)
        {
          if (fixed[static_cast<unsigned char>(decoy[a])]) { ++a; }
          else if (fixed[static_cast<unsigned char>(decoy[b - 1])]) { --b; }
          else { std::swap(decoy[a++], decoy[--b]); }
        }
      }
      return decoy;
    }

    // FNV-1a 64 of the generated decoy sequences, each followed by '\n', in target order (decoy_parity_report)
    void fnv1a(UInt64& h, const std::string& s)
    {
      for (const unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
      h ^= static_cast<unsigned char>('\n'); h *= 1099511628211ULL;
    }

  }

  void VerSEAlgorithm::setNtermOptions_(bool decoys_lack_initial_met) const
  {
    terminal_features_ = param_.getValue("rescoring:terminal_features").toString() == "true";
    stratum_q_values_ = param_.getValue("rescoring:stratum_q_values").toString() == "true";
    const bool disable = decoys_lack_initial_met && (terminal_features_ || stratum_q_values_);
    if (disable)
    {
      // With these decoys the features would tell targets from decoys (the mechanism of OpenMS issue #10726), so the
      // requested options are switched off for this search rather than only warned about. The check is the share of
      // decoys that start with M against the targets' (the asymmetry of whole-protein reversal); it does not prove
      // that other decoys populate every N-terminal class like the targets.
      if (!nterm_options_disabled_) // (not again for every search of a context)
      {
        OPENMS_LOG_WARN << "[VerSE] rescoring:terminal_features / rescoring:stratum_q_values with these decoys: the "
                        << "Met-clipped (and protein N-terminal) peptides have (almost) no decoys, so the features would tell "
                        << "targets from decoys and the stratum q-values would be too low. The requested option(s) are switched "
                        << "off for this search (recorded in the output's search parameters); use '-Search:decoys generate "
                        << "-Search:decoy_method keep_termini' for decoys that support them." << std::endl;
      }
      terminal_features_ = false;
      stratum_q_values_ = false;
    }
    nterm_options_disabled_ = disable;
  }

  // Build the searched database according to @p strategy: optionally strip
  // pre-existing decoys, optionally generate fresh decoys from the targets.
  // Produces FASTA entries only — does not build a FragmentIndex.
  std::vector<FASTAFile::FASTAEntry>
  VerSEAlgorithm::buildDecoyAugmentedDB_(
      const std::vector<FASTAFile::FASTAEntry>& fasta_db,
      const DecoyStrategy_& strategy) const
  {
    return buildDecoyAugmentedDB_(std::vector<FASTAFile::FASTAEntry>(fasta_db), strategy);
  }

  std::vector<FASTAFile::FASTAEntry>
  VerSEAlgorithm::buildDecoyAugmentedDB_(
      std::vector<FASTAFile::FASTAEntry>&& fasta_db,
      const DecoyStrategy_& strategy, const bool distinct) const
  {
    // The entries are filtered in place instead of being copied one by one: the same entries
    // in the same order.
    std::vector<FASTAFile::FASTAEntry> db = std::move(fasta_db);
    // For in-memory databases; one read from a file had its repeats removed by loadFASTA() already (and its conflicts
    // reported with the file name), so this would find none.
    if (!distinct) { removeDuplicateProteins(db, "the protein database"); }

    // decoys=auto reusing pre-existing decoys logs nothing otherwise; surface the auto-detected
    // marker so a rare DecoyHelper misdetection (a target DB whose accessions start with a decoy
    // affix) is diagnosable. Single emission: buildDecoyAugmentedDB_ runs once per search.
    const bool reuses_decoys = decoy_mode_ == DecoyMode_::AUTO && !strategy.generate && strategy.have_decoys;
    if (reuses_decoys)
    {
      OPENMS_LOG_INFO << "[VerSE] decoys=auto: reusing existing decoys detected in the database "
                      << "(marker '" << strategy.decoy_string << "', "
                      << (strategy.is_prefix ? "prefix" : "suffix") << ")." << std::endl;
    }
    // Initial-Met clipping adds N-terminal peptides of every protein that starts with M. Generated decoys keep the
    // initial Met (below); supplied decoys often do not (a reversed protein ends with it), and then the clipped
    // peptides enlarge the target space only. Count both kinds while the entries are filtered.
    const bool check_met_symmetry = reuses_decoys && param_.getValue("peptide:clip_nterm_methionine").toBool();
    Size targets = 0, targets_with_met = 0, decoys = 0, decoys_with_met = 0;

    // 1. Keep targets, dropping pre-existing decoys when requested. A stop codon ('*') that ends
    //    a sequence, as in databases translated from genomes (e.g. SGD), is not a residue: remove
    //    it so the C-terminal peptide stays searchable and decoys are built from the protein
    //    alone. FragmentIndex skips peptides that contain a stop codon inside the sequence.
    //    An entry left without residues has nothing to search, and decoy generation needs
    //    residues: drop it. Lowercase residues are read as uppercase ones, as the FASTA format
    //    defines them (NCBI); they are neither indexed nor reversed otherwise.
    // (this reads every residue: in parallel, 10-20 ms on one thread for a human target-decoy database)
    Size lowercase_entries = 0, dropped = 0;
    std::vector<char> keep(db.size(), 0);
#pragma omp parallel for schedule(dynamic, 256) reduction(+: lowercase_entries, dropped, targets, targets_with_met, decoys, decoys_with_met) if (db.size() >= 1024)
    for (SignedSize i = 0; i < static_cast<SignedSize>(db.size()); ++i)
    {
      const std::string& identifier = db[i].identifier;
      std::string& sequence = db[i].sequence;
      if (!strategy.strips(identifier))
      {
        if (std::any_of(sequence.begin(), sequence.end(), [](char c) { return c >= 'a' && c <= 'z'; }))
        {
          StringUtils::toUpper(sequence);
          ++lowercase_entries;
        }
        while (!sequence.empty() && sequence.back() == '*') { sequence.pop_back(); }
        keep[i] = !sequence.empty();
      }
      if (!keep[i]) { ++dropped; }
      else if (check_met_symmetry)
      {
        const bool is_decoy = strategy.is_prefix ? StringUtils::hasPrefix(identifier, strategy.decoy_string)
                                                 : StringUtils::hasSuffix(identifier, strategy.decoy_string);
        (is_decoy ? decoys : targets) += 1;
        (is_decoy ? decoys_with_met : targets_with_met) += (sequence.size() > 1 && sequence[0] == 'M') ? 1 : 0;
      }
    }
    if (dropped > 0) // (seldom)
    {
      Size kept = 0;
      for (Size i = 0; i < db.size(); ++i)
      {
        if (!keep[i]) { continue; }
        if (kept != i) { db[kept] = std::move(db[i]); }
        ++kept;
      }
      db.resize(kept);
    }
    if (lowercase_entries > 0)
    {
      OPENMS_LOG_INFO << "[VerSE] " << lowercase_entries << " database entries hold lowercase residues; they are searched "
                      << "as uppercase ones." << std::endl;
    }
    // Warn when the share of decoys that start with M is below half the share of targets that do.
    decoys_lack_initial_met_ = check_met_symmetry && targets_with_met > 0 && 2 * decoys_with_met * targets < targets_with_met * decoys;
    if (decoys_lack_initial_met_)
    {
      OPENMS_LOG_WARN << "[VerSE] peptide:clip_nterm_methionine: " << targets_with_met << " of " << targets
                      << " target proteins but only " << decoys_with_met << " of " << decoys << " decoy proteins "
                      << "in the database start with M. Removing the initial Met adds N-terminal peptides to the "
                      << "targets that have no decoy counterpart, which makes target-decoy FDR estimates slightly "
                      << "optimistic. Use '-Search:decoys generate' (generated decoys keep the initial Met) or "
                      << "'-Search:peptide:clip_nterm_methionine false' for a symmetric search space." << std::endl;
    }
    // The options that rely on symmetric decoys, with decoys taken from the database: say so (non-default options only)
    if (reuses_decoys && decoy_keep_termini_)
    {
      OPENMS_LOG_WARN << "[VerSE] decoy_method keep_termini has no effect: the decoys of the database are used "
                      << "(decoys 'auto'). Use '-Search:decoys generate' to replace them." << std::endl;
    }
    // The effective N-terminal rescoring options of the search whose database this builds: those requested, unless
    // the decoys cannot support them. Re-derived at every database build, so a later search of the same object
    // starts from the requested values again. (One search at a time per object, as for the other search state.)
    nterm_options_disabled_ = false; // (warns for every database)
    setNtermOptions_(decoys_lack_initial_met_);

    // 2. Generate decoys by reversing the (remaining) target proteins.
    if (strategy.generate)
    {
      // decoy_string is the prefix prepended to generated accessions; an empty prefix would
      // produce decoys with the same accession as their targets, silently breaking FDR.
      if (strategy.decoy_string.empty())
      {
        throw Exception::InvalidParameter(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION,
          paramName_("decoy_prefix") + " must be non-empty to generate decoys (" + paramName_("decoys") + "=auto without existing "
          "decoys, or " + paramName_("decoys") + "=generate).");
      }
      DecoyGenerator decoy_generator;
      const size_t old_size = db.size();
      // The targets, then the decoys, in the order of a shuffle with a fixed seed (reproducible across runs and files; its draws
      // depend on the length only): the place of each in the result, where it is written right away. For a large database, the
      // shuffle takes seconds: next to the allocation of the result
      std::vector<FASTAFile::FASTAEntry> shuffled;
      std::vector<Size> place;
      {
        std::vector<Size> order;
        resizeWithParallelFaults(order, 2 * old_size);
        resizeWithParallelFaults(place, 2 * old_size);
        std::iota(order.begin(), order.end(), Size(0));
        const auto shuffle = [&order]() { Math::RandomShuffler(42).portable_random_shuffle(order.begin(), order.end()); };
        std::future<void> done = std::async(old_size >= 100'000 ? std::launch::async | std::launch::deferred : std::launch::deferred, shuffle);
        resizeWithParallelFaults(shuffled, 2 * old_size);
        done.get();
#pragma omp parallel for schedule(static) if (old_size >= 4096)
        for (SignedSize k = 0; k < static_cast<SignedSize>(2 * old_size); ++k) { place[order[k]] = static_cast<Size>(k); }
      }
      const bool keep_termini = generatesWithKeepTermini_();
      if (decoy_keep_termini_ && !keep_termini)
      {
        OPENMS_LOG_WARN << "[VerSE] decoy_method keep_termini needs a fully specific digestion with a cleaving enzyme; "
                        << "the decoys are generated with 'reverse'." << std::endl;
      }
      ProteaseDigestion segments;
      Size site_mismatches = 0;
      UInt64 checksum = 14695981039346656037ULL;
      SegmentRule segment_rule;
      bool simple_segments = false;
      std::string fixed_residues;
      if (keep_termini)
      {
        segments.setEnzyme(enzyme_);
        segments.setMissedCleavages(0);
        segments.setSpecificity(EnzymaticDigestion::SPEC_FULL);
        const std::string& regex = ProteaseDB::getInstance()->getEnzyme(enzyme_)->getRegEx();
        simple_segments = parseSegmentRule(regex, segment_rule);
        fixed_residues = keepTerminiFixedResidues(regex);
      }
      const SegmentRule* const segment_rule_ptr = simple_segments ? &segment_rule : nullptr;
      // 'reverse' on the string (reverseDecoy()) for the sequences of roundTripLetters(); the others from AASequence
      const bool string_decoys = !keep_termini && ProteaseDB::getInstance()->hasEnzyme(enzyme_);
      const std::array<bool, 256> round_trip = roundTripLetters();
      ProteaseDigestion reverse_digestion; // as DecoyGenerator::digestForDecoy_()
      const bool reverse_whole = peptide_enzyme_specificity_ == EnzymaticDigestion::SPEC_NONE || enzyme_ == EnzymaticDigestion::UnspecificCleavage;
      if (string_decoys && !reverse_whole)
      {
        reverse_digestion.setMissedCleavages(0);
        reverse_digestion.setEnzyme(enzyme_);
        reverse_digestion.setSpecificity(EnzymaticDigestion::SPEC_FULL);
      }
      // The decoy entries in parallel (each from its target alone; serially 1.2-1.6 s per run for a human database, as
      // AASequence parsing and the digestion per protein dominate).
      const bool clip_nterm_methionine = param_.getValue("peptide:clip_nterm_methionine").toBool();
      FirstError decoy_error; // an exception must not leave the parallel region
      // Only sequences of plain residue letters in parallel: AASequence::fromString() of a sequence with modification
      // syntax may register modifications (shared state) and warn; then serially, stopping at the first error, as before.
      bool plain_letters = true;
#pragma omp parallel for schedule(dynamic, 256) reduction(&&: plain_letters) if (old_size >= 256)
      for (SignedSize si = 0; si < static_cast<SignedSize>(old_size); ++si)
      {
        const std::string& sequence = db[static_cast<size_t>(si)].sequence;
        plain_letters = plain_letters && std::all_of(sequence.begin(), sequence.end(), [](char c) { return c >= 'A' && c <= 'Z'; });
      }
      const bool decoys_in_parallel = plain_letters && old_size >= 256;
      bool serial_stop = false; // (written only without the parallel region)
#pragma omp parallel if (decoys_in_parallel) reduction(+: site_mismatches)
      {
        std::vector<std::pair<Size, Size>> target_spans, decoy_spans;
        // monotonic: without the parallel region (serial fallback) the proteins are processed in order
#if _OPENMP >= 201511
#pragma omp for schedule(monotonic: dynamic, 64)
#else
#pragma omp for schedule(dynamic, 64) // OpenMP 2.0 (MSVC): no modifier, and dynamic is monotonic
#endif
        for (SignedSize si = 0; si < static_cast<SignedSize>(old_size); ++si)
        {
          const size_t i = static_cast<size_t>(si);
          if (serial_stop) { continue; }
          try
          {
            const std::string& sequence = db[i].sequence;
            FASTAFile::FASTAEntry& decoy_entry = shuffled[place[old_size + i]];
            std::string& decoy_sequence = decoy_entry.sequence;
            decoy_entry.identifier = strategy.decoy_string + db[i].identifier; // decoy_string is the prefix to add
            decoy_entry.description = db[i].description;
            if (keep_termini)
            {
              decoy_sequence = keepTerminiDecoy(sequence, segments, segment_rule_ptr, fixed_residues, target_spans);
              // the guarantee holds only if the decoy has the target's cleavage sites (every rule that tells residues
              // apart only by the letters it names, as those of the ProteaseDB; checked)
              digestSegments(segments, segment_rule_ptr, decoy_sequence, decoy_spans);
              site_mismatches += decoy_spans != target_spans;
              shuffled[place[i]] = std::move(db[i]);
              continue;
            }
            // Keep an initial Met on generated decoys as well: otherwise clipping
            // expands the target N-terminal search space without its decoy counterpart.
            const bool preserve_met = clip_nterm_methionine && sequence.size() > 1 && sequence[0] == 'M';
            const std::string_view target = std::string_view(sequence).substr(preserve_met ? 1 : 0);
            std::string decoy;
            if (string_decoys && std::all_of(target.begin(), target.end(), [&round_trip](char c) { return round_trip[static_cast<unsigned char>(c)]; }))
            {
              decoy = reverseDecoy(target, reverse_whole ? nullptr : &reverse_digestion, target_spans);
            }
            else
            {
              decoy = peptide_enzyme_specificity_ == EnzymaticDigestion::SPEC_NONE
                ? decoy_generator.reverseProtein(AASequence::fromString(std::string(target))).toString()
                : decoy_generator.reversePeptides(AASequence::fromString(std::string(target)), enzyme_).toString();
            }
            if (preserve_met) { decoy.insert(decoy.begin(), 'M'); }
            decoy_sequence = std::move(decoy);
            shuffled[place[i]] = std::move(db[i]);
          }
          catch (...)
          {
            decoy_error.set(si);
            if (!decoys_in_parallel) { serial_stop = true; } // (serially: the first error stops, as before)
          }
        }
      }
      decoy_error.rethrow();
      db.swap(shuffled);
      for (size_t i = 0; decoy_parity_report_ && i != old_size; ++i) { fnv1a(checksum, db[place[old_size + i]].sequence); }
      if (keep_termini)
      {
        if (site_mismatches > 0)
        {
          OPENMS_LOG_WARN << "[VerSE] decoy_method keep_termini: " << site_mismatches << " of " << old_size << " decoy "
                          << "proteins do not have the cleavage sites of their target (enzyme '" << enzyme_ << "'); their "
                          << "peptides are not paired with the target's." << std::endl;
        }
      }
      if (decoy_parity_report_)
      {
        OPENMS_LOG_INFO << "[VerSE] decoy parity: " << old_size << " decoys generated (" << (keep_termini ? "keep_termini" : "reverse")
                        << "), cleavage-site mismatches " << (keep_termini ? StringUtils::toStr(site_mismatches) : std::string("not checked"))
                        << ", FNV-1a 64 of the decoy sequences in target order " << std::hex << checksum << std::dec << std::endl;
      }

      // Under the default decoys=auto, decoys are generated whenever the database lacks them —
      // including no-VerSE-FDR runs, because the decoys are typically consumed by a downstream or
      // external FDR step (FalseDiscoveryRate / Percolator) or a merged run. This roughly doubles
      // index build + search; for a genuinely target-only search, use decoys=ignore.
      if (decoy_mode_ == DecoyMode_::AUTO && fdr_psm_ == 0.0 && fdr_protein_ == 0.0)
      {
        OPENMS_LOG_INFO << "[VerSE] decoys=auto generated " << old_size << " decoys (the database had "
                        << "none) for downstream target-decoy FDR. Use '-Search:decoys ignore' for a "
                        << "target-only search if you do not need FDR." << std::endl;
      }
    }
    return db;
  }

  Size VerSEAlgorithm::chooseChunkSize_(const std::vector<FASTAFile::FASTAEntry>& db, const bool generate_decoys, const std::vector<std::string>& files,
                                        const std::function<const PeakMap&()>& first_spectra, size_t& index_memory, size_t* const one_part_by_total,
                                        std::string& reason) const
  {
    if (one_part_by_total != nullptr) { *one_part_by_total = 0; }
    if (chimeric_enabled_ || lowMemory_() || (rescore_ && (reuse_mode_ == "joint" || reuse_mode_ == "static"))) { return 0; }

    StopWatch watch;
    watch.start();
    FragmentIndex index;
    index.shareGPUs(gpus_);
    index.setParameters(fragmentIndexParameters_(false));
    index.setNumFiles(files.size());
    // The size of the largest of n parts. For a single file, more than its index holds (restrictIndexToSpectra_()).
    // Generated decoys are shuffled with their targets (buildDecoyAugmentedDB_()), so that the estimate of the whole tells it: with an even
    // share of the peptides, a GPU of 80 GB did not hold the fragment index of a part of an ocean metagenome, whose parts share many.
    const Size proteins = generate_decoys ? 2 * db.size() : db.size();
    VerSEResources::ProteinShares shares;
    VerSEResources::SearchSize size = index.estimateSize(db, 0, db.size(), nullptr, generate_decoys ? &shares : nullptr);
    if (generate_decoys)
    { // (as many again, of as many proteins)
      size = {2 * size.peptides, 2 * size.fragments, 2 * size.residues, 0.0, 2 * size.repeats};
      for (size_t& peptides : shares.holders) { peptides *= 2; }
      shares.squares *= 2;
      shares.collapsed *= 2;
    }
    // The index of the whole database for a single file is built without the peptides that no spectrum reaches; that of a part is not
    VerSEResources::SearchSize whole = size;
    std::map<Size, VerSEResources::SearchSize> known; // by n
    const auto largest_part = [&](const Size n)
    {
      if (n == 1) { return whole; }
      if (generate_decoys) { return VerSEResources::largestPart(size, shares, n); }
      const auto [most, is_new] = known.try_emplace(n);
      const Size length = (proteins + n - 1) / n;
      for (Size first = 0; is_new && first < proteins; first += length)
      {
        const VerSEResources::SearchSize part = index.estimateSize(db, first, std::min(first + length, proteins));
        most->second.peptides = std::max(most->second.peptides, part.peptides);
        most->second.fragments = std::max(most->second.fragments, part.fragments);
        most->second.residues = std::max(most->second.residues, part.residues);
        most->second.repeats = std::max(most->second.repeats, part.repeats);
      }
      return most->second;
    };

    // The spectra in memory next to the index, at most
    const size_t largest = VerSEResources::spectraBound(files, 1), all = VerSEResources::spectraBound(files, files.size());
    const size_t available = VerSEResources::availableMemory(), reserve = VerSEResources::reserve(available);
    // An unknown memory is no limit
    const auto left = [available](const size_t spectra) { return available == 0 ? std::numeric_limits<size_t>::max() : available - std::min(available, spectra); };
    const PeakMap* first = nullptr; // the spectra of the first file, once they are read for the plan
    const auto read_first = [&]() -> const PeakMap&
    {
      if (first == nullptr) { first = &first_spectra(); }
      return *first;
    };
    // Parts that are smaller than the memory asks for, so that the GPU holds the fragment index of each: with enough spectra
    // (VerSEResources::indexedPartsPay()), Metal without a calibration always. And not where the calibration, and so the result, would
    // depend on the parts. The first file is read to count its spectra (those of the others follow from the sizes) only for a database
    // that would be split (n > 1), where the number of files does not decide and their sizes allow enough. Metal indexes the whole
    // database as well, with the CPU, so few files gain nothing there, however large they are.
    const auto pays = [&](const Size n)
    {
      if (n > 1 && calibration_enabled_ && calibratesOnSample_(n)) { return false; }
      if (VerSEResources::GPU_SHARES_MEMORY && !calibration_enabled_) { return true; }
      const auto with = [&](const Size spectra) { return VerSEResources::indexedPartsPay(files.size(), spectra, calibration_enabled_ ? 2 * n - 1 : n); };
      const Size most = VerSEResources::GPU_SHARES_MEMORY ? 0 : VerSEResources::mostSpectra(all);
      if (n == 1 || with(0) || !with(most)) { return with(most); }
      const std::vector<size_t> bytes = VerSEResources::estimateSpectra(files, read_first());
      return with(Size(double(first->size()) * double(std::accumulate(bytes.begin(), bytes.end(), size_t(0))) / double(std::max<size_t>(1, bytes[0]))));
    };
    // Next to the index of a part, the spectra of all files if they leave half of the memory, else those of a group of files: at least two
    const size_t memory_whole = std::max(left(std::min(all, 2 * largest)), available / 4);
    // (the build of the whole database generates the repeats as well, before it leaves out what no spectrum reaches: 36 bytes for each peptide)
    if (files.size() == 1 && restrictIndexToSpectra_() && size.peptides + size.repeats < std::numeric_limits<uint32_t>::max()
        && 36 * (size.peptides + size.repeats) <= memory_whole)
    {
      whole.repeats = 0;
    }
    bool on_gpu = false; // the search of the parts
    const auto parts_for = [&](const bool for_index, size_t* const by_total, bool* const searches)
    {
      return index.databaseParts(largest_part, memory_whole, std::max(left(all), std::min(memory_whole, available / 2)), index_memory, by_total, reserve, for_index, searches);
    };
    bool for_index = pays(1); // whether they are more than the memory asks for
    Size parts = parts_for(for_index, one_part_by_total, &on_gpu);
    if (parts > 1 && for_index)
    {
      for_index = pays(parts);
      if (for_index) { for_index = parts > parts_for(false, nullptr, nullptr); } // (only compared: on_gpu stays that of the parts)
      else { parts = parts_for(false, one_part_by_total, &on_gpu); }
    }
    OPENMS_LOG_DEBUG << "[VerSE] Estimated in " << watch.getClockTime() << " s: " << size.peptides << " peptides, " << size.fragments
                     << " fragments, " << (all >> 20) << " MiB of spectra; " << (available >> 20) << " MiB available: " << parts << " part(s) of up to "
                     << (parts > 1 ? largest_part(parts).peptides : size.peptides) << " peptides." << std::endl;
    if (parts == 1) { return 0; }
    if (!on_gpu) { index.giveBackGPUs(); } // (that the plan asked)

    // Without enzyme specificity, many cores that hold the index of the whole database search many files in place of a small GPU that other programs
    // fill, if that does not hold the fragment index of each part (coresPay()). A30 with 5 GiB free and 64 cores, HLA files, GPU and cores: class II,
    // 90 files 285 and 118 s (with a calibration 326 and 139 s), 10 files 38 and 25 s, but 3 files 8 and 13 s; class I with phosphorylations, 90
    // files 164 and 110 s, 10 files 16 s each. With these indices (8 GiB) the GPU is faster, 90 files class II 102 and 116 s, and with an enzyme it
    // can be without them (3.5 GiB, 36 tryptic files with phosphorylations, with a calibration: 69 and 85 s). An A100 takes 0.6 times as long as the
    // A30 (class II, 90 files). Not where the calibration, and so the result, depends on the parts.
    const bool unspecific = peptide_enzyme_specificity_ == EnzymaticDigestion::SPEC_NONE || enzyme_ == EnzymaticDigestion::UnspecificCleavage;
    if (on_gpu && param_.getValue("gpu") == "auto" && unspecific && !isOpenSearchMode_() && !(calibration_enabled_ && calibratesOnSample_(parts))
        && whole.peptides + whole.repeats < std::numeric_limits<uint32_t>::max() && VerSEResources::indexMemory(whole, false) <= memory_whole
        && index.coresPay(largest_part(parts), threadsGiven()))
    {
      without_gpu_ = "other programs hold most of the GPU's memory: without a fragment index of each of " + StringUtils::toStr(parts) + " parts there, "
                     + StringUtils::toStr(threadsGiven()) + " threads are faster";
      index_memory = VerSEResources::indexMemory(whole, false); // (that of a GPU, if its free memory changed since the parts were planned)
      index.giveBackGPUs();
      return 0;
    }

    // The parts fit the memory. Without a GPU, a peptide-mass index (up to 8 bytes per peptide, and a mother peptide of 48 bytes per residue) is faster
    // for few spectra (VerSEResources::lowMemoryPays()). Not where the calibration, and so the result, depends on the parts, and not with 'gpu' 'always'
    // (the search ends with an error that says why there is none).
    if (parts > 1 && !on_gpu && param_.getValue("gpu") != "always" && param_.getValue("low_memory") == "auto"
        && peptide_enzyme_specificity_ == EnzymaticDigestion::SPEC_NONE && !isOpenSearchMode_()
        && size.residues < std::numeric_limits<uint32_t>::max() && 8 * size.peptides + 48 * size.residues <= memory_whole
        && index.lowMemoryFindsSame() && !(calibration_enabled_ && calibratesOnSample_(parts)))
    {
      // The candidates of the first file in 1/64 of the proteins stand for all, by the spectra of the files as their sizes tell (0: unknown,
      // as of a remote one)
      const VerSEResources::SearchSize some = index.estimateSize(db, 0, db.size() / 64 + 1, &read_first());
      const std::vector<size_t> spectra = VerSEResources::estimateSpectra(files, *first);
      double first_files = 1.0; // all files, in files like the first one
      for (Size f = 1; f < files.size(); ++f)
      {
        const bool known = VerSEResources::inputBytes(files[0]) > 0 && VerSEResources::inputBytes(files[f]) > 0;
        first_files += known ? static_cast<double>(spectra[f]) / static_cast<double>(VerSEResources::spectraMemory(*first)) : std::numeric_limits<double>::infinity();
      }
      const double per_peptide = first_files * some.candidates / static_cast<double>(some.peptides);
      size.candidates = per_peptide * static_cast<double>(size.peptides);
      OPENMS_LOG_DEBUG << "[VerSE] About " << per_peptide << " candidates per peptide." << std::endl;
      if (VerSEResources::lowMemoryPays(size, calibration_enabled_))
      {
        low_memory_ = "Faster than a search in " + StringUtils::toStr(parts) + " parts, which the memory asks for, for so few spectra.";
        index_memory = 0;
        return 0;
      }
    }

    const std::string needs = "the whole one, about " + StringUtils::toStr(size.peptides / 1000000) + " million peptides, needs about "
                              + gibibytes(VerSEResources::indexMemory(size, false)) + " of memory on the CPU, the spectra up to " + gibibytes(all) + "; "
                              + (available > 0 ? gibibytes(available) + " are available" : "the available memory is unknown");
    if (parts == 0)
    {
      // (all peptides are generated at once then, before any that no spectrum reaches is left out)
      VerSEResources::requireMemory((size.peptides + size.repeats) * sizeof(FragmentIndex::Peptide), "The list of the peptides of the database (about " + StringUtils::toStr(size.peptides / 1000000) + " million)",
                                    "The database does not fit in parts either: search with more memory, a smaller database or fewer modifications, a non-specific search with 'low_memory' 'true'.");
      OPENMS_LOG_WARN << "[VerSE] Even the index of a part of the database does not fit (" << needs << "): it is not split, and the search may run out of memory." << std::endl;
      return 0;
    }
    reason = for_index ? "so that the GPU has the fragment index of each: that of the whole one, about " + StringUtils::toStr(size.peptides / 1000000)
                         + " million peptides, takes about " + gibibytes(VerSEResources::deviceIndexMemory(size)) + " there"
                       : "the fewest whose indices fit the memory, also that of a GPU that searches; " + needs;
    return (proteins + parts - 1) / parts;
  }

  // =====================================================================
  // Strided calibration sample. Used by a search in many parts or with calibration:recalibrate
  // curve (calibratesOnSample_()), so that calibration always sees a representative, suitably-sized subset of the
  // full DB — independent of database_chunk_size_. Prevents the first-chunk
  // starvation mode where small chunk_size values (e.g. 500) produce a
  // calibration pool below calibration_min_psms_ and silently disable
  // calibration. See issue #9182.
  // =====================================================================
  std::vector<FASTAFile::FASTAEntry>
  VerSEAlgorithm::buildCalibrationSample_(
      const std::vector<FASTAFile::FASTAEntry>& full_db) const
  {
    // Calibration FI size is bounded by the user's memory budget — which is
    // exactly what they declared via database_chunk_size_. This keeps peak RSS
    // during calibration identical to peak RSS during the main search
    // (one chunk FI at a time), regardless of digestion mode.
    //
    // Critical for immunopeptidomics (non-specific digestion, MHC-I/II variant
    // databases): a naive fixed-size 5000-protein cal sample can generate
    // 50+ GB of fragment index because each protein produces thousands of
    // candidate peptides — defeating the memory savings chunking is designed
    // to deliver. Tying cal_target to chunk_size keeps the promise that
    // "user's memory budget = one chunk's FI."
    //
    // Strided (not contiguous / random) to give the calibration pool even
    // coverage of the full DB.
    //
    // Residual gap vs non-chunked calibration (none where the calibration takes all parts):
    //   - Trypsin / moderate chunk_size (e.g. 5000): cal sample is adequate;
    //     yield is within ~2% of non-chunked.
    //   - Small chunk_size (e.g. 100 proteins for MHC-II variants): cal pool
    //     can fall below calibration_min_psms_ → runCalibrationPass_ returns
    //     success=false, calibration silently no-ops. The main search uses
    //     user-configured tolerances.
    const Size cal_target = std::min(
        std::max<Size>(database_chunk_size_, Size(1)),
        full_db.size());
    if (cal_target >= full_db.size()) return full_db;

    const Size stride = std::max<Size>(1, full_db.size() / cal_target);
    std::vector<FASTAFile::FASTAEntry> cal_db;
    cal_db.reserve(cal_target);
    for (Size i = 0; i < full_db.size() && cal_db.size() < cal_target; i += stride)
    {
      cal_db.push_back(full_db[i]);
    }
    return cal_db;
  }

  VerSEAlgorithm::SearchContext
  VerSEAlgorithm::prepareContext(
      const std::vector<FASTAFile::FASTAEntry>& fasta_db) const
  {
    return prepareContext(fasta_db, false);
  }

  VerSEAlgorithm::SearchContext
  VerSEAlgorithm::prepareContext(
      const std::vector<FASTAFile::FASTAEntry>& fasta_db, bool electron_ions) const
  {
    return prepareContext_(std::vector<FASTAFile::FASTAEntry>(fasta_db), electron_ions);
  }

  VerSEAlgorithm::SearchContext
  VerSEAlgorithm::prepareContext_(
      std::vector<FASTAFile::FASTAEntry>&& fasta_db, bool electron_ions,
      const std::function<const PeakMap*(Size)>& searched_spectra) const
  {
    SearchContext ctx;
    const Param index_parameters = fragmentIndexParameters_(electron_ions);
    ctx.fragment_index.startGPUContext(index_parameters); // (next to the decoys and peptides)

    startProgress(0, 1, "Generate decoys...");
    const DecoyStrategy_ strategy = resolveDecoyStrategy_(fasta_db);
    ctx.db = buildDecoyAugmentedDB_(std::move(fasta_db), strategy);
    ctx.decoy_string = strategy.decoy_string;
    ctx.decoy_is_prefix = strategy.is_prefix;
    ctx.have_decoys = strategy.have_decoys;
    ctx.decoys_lack_initial_met = decoys_lack_initial_met_;
    endProgress();

    // build fragment index
    startProgress(0, 1, "Building fragment index...");
    buildFragmentIndex_(ctx, index_parameters, searched_spectra);
    ctx.electron_ions = electron_ions;
    endProgress();
    logPlan_(ctx.fragment_index, "the whole database");
    reportDecoyParity_(ctx);

    return ctx;
  }

  double VerSEAlgorithm::measuredError_(double offset, double sigma)
  {
    return std::fabs(offset) + 4.0 * sigma;
  }

  double VerSEAlgorithm::calibrationPassWindow_(double configured, bool ppm)
  {
    // At least 20 ppm, which measures an error of up to about 20 ppm without censoring it. In Da at least twice the
    // configured window, up to 0.5 Da: a fixed 0.5 Da would search high-resolution MS2 configured at 0.02 Da 25 times
    // wider, with more chance matches among the PSMs the error is measured from; ion-trap windows (0.25 Da or more)
    // get 0.5 Da as before. The configured window if wider.
    return std::max(configured, ppm ? 20.0 : std::min(0.5, 2.0 * configured));
  }

  void VerSEAlgorithm::buildFragmentIndex_(SearchContext& ctx, const Param& params,
                                           const std::function<const PeakMap*(Size)>& searched_spectra) const
  {
    if (!searched_spectra || !calibration_enabled_)
    {
      ctx.fragment_index.setParameters(params);
      ctx.fragment_index.build(ctx.db, searched_spectra);
      return;
    }
    // With calibration, the peptides the calibration pass can reach: it searches with the widest precursor windows, and
    // the calibrated windows of the main search never exceed the configured ones. With calibration:recalibrate offset
    // the main search's windows lie around the corrected precursor m/z, moved by a median error of the pass (within its
    // window on each side): the configured window is added. Given to the build as the reach of the spectra, not as the
    // parameters of the index: above a configured 500 ppm or 0.5 Da these windows pass the limit of a closed search,
    // and the index would take the search for an open one (the fragments on the CPU, no GPU search without them).
    const bool ppm = precursor_mass_tolerance_unit_ == "ppm";
    const bool offset = calibration_recalibrate_ == "offset" || calibration_recalibrate_ == "curve"; // (curve: the precursor model is the offset)
    ctx.fragment_index.setParameters(params);
    FragmentIndex::Tolerances reach = ctx.fragment_index.getTolerances();
    reach.precursor_lower = calibrationPassWindow_(precursor_mass_tolerance_lower_, ppm) + (offset ? precursor_mass_tolerance_lower_ : 0.0);
    reach.precursor_upper = calibrationPassWindow_(precursor_mass_tolerance_upper_, ppm) + (offset ? precursor_mass_tolerance_upper_ : 0.0);
    // Windows beyond that limit restrict nothing, as before (when the index took the search for an open one): they hold
    // nearly every peptide. In Da with an offset not all that are searched either: it is a median error in Th, which moves a
    // precursor mass by the charge times that: further than the window of the pass, if the charge is higher than those of the pass.
    if ((offset && !ppm) || FragmentIndex::isOpenSearchMode(reach.precursor_lower, reach.precursor_upper, ppm))
    {
      ctx.fragment_index.build(ctx.db);
      return;
    }
    ctx.fragment_index.build(ctx.db, searched_spectra, &reach);
  }

  void VerSEAlgorithm::logPlan_(const FragmentIndex& index, const std::string& database, const std::string& beside) const
  {
    const Size peptides = index.getPeptides().size();
    OPENMS_LOG_INFO << "[VerSE] Plan: " << database << " (" << peptides << " peptides, an index of about "
                    << gibibytes(VerSEResources::indexMemory({peptides, index.getNumFragments(), 0}, index.isWithoutFragments()))
                    << " on the host) is searched "
                    << (without_gpu_.empty() ? index.plan() : "on the CPU (" + without_gpu_ + ").") << (low_memory_.empty() ? "" : " ")
                    << low_memory_ << beside << std::endl;
  }

  void VerSEAlgorithm::reportDecoyParity_(const SearchContext& ctx) const
  {
    if (!decoy_parity_report_) return;
    const std::vector<FASTAFile::FASTAEntry>& db = ctx.db;
    const bool clip = param_.getValue("peptide:clip_nterm_methionine").toBool();
    std::vector<char> decoy(db.size(), 0);
    if (!ctx.decoy_string.empty())
    {
      for (Size i = 0; i < db.size(); ++i)
      {
        decoy[i] = ctx.decoy_is_prefix ? StringUtils::hasPrefix(db[i].identifier, ctx.decoy_string)
                                       : StringUtils::hasSuffix(db[i].identifier, ctx.decoy_string);
      }
    }
    // subclass of an occurrence: 0 internal, 1 protein N-term starting with M, 2 protein N-term otherwise, 3 Met-clipped
    const auto subclass = [&](UInt32 p, Size start) -> int
    {
      const std::string& q = db[p].sequence;
      if (start == 0) return (!q.empty() && q[0] == 'M') ? 1 : 2;
      if (clip && start == 1 && q[0] == 'M') return 3;
      return 0;
    };
    Size entries[2][4] = {}, occurrences[2][4] = {}, acetyl[2][4] = {};
    // protein N-terminal acetylation (a variable modification such as Acetyl (Protein N-term)) of a kept entry
    std::vector<signed char> acetylated;
    const auto is_acetylated = [&](Size idx) -> bool
    {
      const FragmentIndex::Peptide& pe = ctx.fragment_index.getPeptides()[idx];
      if (pe.mod_bitmask_ == 0) return false;
      if (acetylated.empty()) acetylated.assign(ctx.fragment_index.getPeptides().size(), -1);
      if (acetylated[idx] < 0)
      {
        const AASequence seq = ctx.fragment_index.reconstructModifiedSequence(pe, db);
        acetylated[idx] = (seq.hasNTerminalModification()
                           && seq.getNTerminalModificationName().find("Acetyl") != std::string::npos) ? 1 : 0;
      }
      return acetylated[idx] == 1;
    };
    std::set<std::string_view> distinct[2][4];
    std::set<std::string_view> any_label[2];
    const std::vector<FragmentIndex::Peptide>& peptides = ctx.fragment_index.getPeptides();
    const auto count = [&](UInt32 p, Size start, Size length, bool unmodified)
    {
      const int l = decoy[p] ? 1 : 0, c = subclass(p, start);
      ++occurrences[l][c];
      if (unmodified)
      {
        const std::string_view seq(db[p].sequence.data() + start, length);
        distinct[l][c].insert(seq);
        any_label[l].insert(seq);
      }
    };
    for (Size idx = 0; idx < peptides.size(); ++idx)
    {
      const FragmentIndex::Peptide& pe = peptides[idx];
      const int l = decoy[pe.protein_idx] ? 1 : 0, c = subclass(pe.protein_idx, pe.sequence_.first);
      ++entries[l][c];
      count(pe.protein_idx, pe.sequence_.first, pe.sequence_.second, pe.mod_bitmask_ == 0);
      if (c != 0 && is_acetylated(idx)) ++acetyl[l][c];
    }
    for (const FragmentIndex::RemovedOccurrence& ro : ctx.fragment_index.getRemovedOccurrences())
    {
      const FragmentIndex::Peptide& kept = peptides[ro.peptide_idx];
      count(ro.protein_idx, ro.start, kept.sequence_.second, kept.mod_bitmask_ == 0);
      const int c = subclass(ro.protein_idx, ro.start);
      if (c != 0 && is_acetylated(ro.peptide_idx)) ++acetyl[decoy[ro.protein_idx] ? 1 : 0][c];
    }
    Size shared = 0;
    for (const std::string_view& seq : any_label[0]) shared += any_label[1].count(seq);
    static const char* names[4] = {"internal", "nterm_M", "nterm_other", "metclip"};
    OPENMS_LOG_INFO << "[VerSE] decoy parity (fragment index; target / decoy): subclass, peptidoform entries kept, "
                    << "protein occurrences of peptidoforms, distinct unmodified sequences" << std::endl;
    for (int c = 0; c < 4; ++c)
    {
      OPENMS_LOG_INFO << "[VerSE] decoy parity " << names[c] << ": entries " << entries[0][c] << " / " << entries[1][c]
                      << ", occurrences " << occurrences[0][c] << " / " << occurrences[1][c]
                      << ", sequences " << distinct[0][c].size() << " / " << distinct[1][c].size()
                      << ", N-terminally acetylated occurrences " << acetyl[0][c] << " / " << acetyl[1][c]
                      << (occurrences[0][c] == occurrences[1][c] && acetyl[0][c] == acetyl[1][c] ? " (occurrences equal)" : " (occurrences DIFFER)") << std::endl;
    }
    OPENMS_LOG_INFO << "[VerSE] decoy parity: distinct unmodified sequences target " << any_label[0].size() << ", decoy "
                    << any_label[1].size() << ", in both " << shared << std::endl;
  }

  namespace
  {
    /// The ion series of TheoreticalSpectrumGenerator::getIonSeriesSpectrum() for the configuration of a generator, in its
    /// order (per charge b, y, a, c, x, z, z+1, z+2); not supported where getIonSeriesSpectrum() supports it neither
    struct LeanIonSeries
    {
      struct Series
      {
        bool prefix;
        double offset;
        float intensity;
      };
      bool supported = false;
      bool add_first_prefix_ion = false;
      std::array<Series, 8> series {};
      Size n_series = 0;
    };
    LeanIonSeries leanIonSeries(const TheoreticalSpectrumGenerator& generator)
    {
      // the members that TheoreticalSpectrumGenerator::updateMembers_() sets from these parameters
      const Param& p = generator.getParameters();
      LeanIonSeries lean;
      lean.supported = !(p.getValue("isotope_model") != "none") && !p.getValue("add_losses").toBool()
                       && !p.getValue("add_internal_fragments").toBool() && !p.getValue("add_precursor_peaks").toBool()
                       && !p.getValue("add_abundant_immonium_ions").toBool() && p.getValue("sort_by_position").toBool();
      lean.add_first_prefix_ion = p.getValue("add_first_prefix_ion").toBool();
      const double z_intensity = (double)p.getValue("z_intensity");
      const struct
      {
        const char* add;
        bool prefix;
        double offset;
        double intensity;
      } all[] = {{"add_b_ions", true, Residue::getInternalToBIon().getMonoWeight(), (double)p.getValue("b_intensity")},
                 {"add_y_ions", false, Residue::getInternalToYIon().getMonoWeight(), (double)p.getValue("y_intensity")},
                 {"add_a_ions", true, Residue::getInternalToAIon().getMonoWeight(), (double)p.getValue("a_intensity")},
                 {"add_c_ions", true, Residue::getInternalToCIon().getMonoWeight(), (double)p.getValue("c_intensity")},
                 {"add_x_ions", false, Residue::getInternalToXIon().getMonoWeight(), (double)p.getValue("x_intensity")},
                 {"add_z_ions", false, Residue::getInternalToZIon().getMonoWeight(), z_intensity},
                 {"add_zp1_ions", false, Residue::getInternalToZp1Ion().getMonoWeight(), z_intensity},
                 {"add_zp2_ions", false, Residue::getInternalToZp2Ion().getMonoWeight(), z_intensity}};
      for (const auto& s : all)
      {
        if (p.getValue(s.add).toBool()) lean.series[lean.n_series++] = {s.prefix, s.offset, static_cast<float>(s.intensity)};
      }
      return lean;
    }

    /// Hint that the cache line @p byte_offset bytes from @p address is read soon (as in FragmentIndex.cpp). The line need
    /// not exist: a prefetch never faults.
    inline void prefetchForRead(const void* address, std::ptrdiff_t byte_offset)
    {
      const std::uintptr_t line = reinterpret_cast<std::uintptr_t>(address) + byte_offset;
#if defined(__GNUC__) || defined(__clang__)
      __builtin_prefetch(reinterpret_cast<const void*>(line));
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
      _mm_prefetch(reinterpret_cast<const char*>(line), _MM_HINT_T0);
#else
      (void)line;
#endif
    }

    /// A residue and its getMonoWeight(Residue::Internal)
    struct InternalWeight
    {
      const Residue* residue = nullptr;
      double weight = 0.0;
    };

    /// A theoretical ion on its way through the merge of the chunks
    struct ChunkIon
    {
      double mz;
      uint32_t chunk;
    };

    /// The buffers of leanIonSeriesSpectrum(), per thread
    struct LeanScratch
    {
      // by a hash of the pointer, a collision recomputes; ResidueDB never changes or frees a residue
      std::array<InternalWeight, 256> weight_cache {};
      std::vector<const Residue*> residues;
      std::vector<double> weights;
      std::vector<double> mz;
      std::vector<Size> chunk_end; // per chunk (charge and series), its end in mz
      std::vector<ChunkIon> ions, merged;
      std::vector<uint8_t> chunk_series;
      std::vector<float> chunk_intensity;
    };
    LeanScratch& leanScratch()
    {
      thread_local LeanScratch scratch;
      return scratch;
    }

    /**
      @brief TheoreticalSpectrumGenerator::getIonSeriesSpectrum() for the sequence of @p scratch.residues and the terminal
      modifications: the same peaks (m/z from the same additions in the same order) in the same order, and ion series.

      @return false (outputs unspecified) where getIonSeriesSpectrum() returns false, or a chunk is not finite and
      ascending; getIonSeriesSpectrum() is then the way to generate the spectrum
    */
    bool leanIonSeriesSpectrum(const LeanIonSeries& lean, LeanScratch& scratch, const ResidueModification* n_term_mod,
                               const ResidueModification* c_term_mod, Int min_charge, Int max_charge, PeakSpectrum& spectrum,
                               std::vector<uint8_t>& ion_series)
    {
      const Size n = scratch.residues.size();
      if (!lean.supported || n < 2) return false;
      std::vector<double>& residue_weights = scratch.weights;
      residue_weights.resize(n);
      for (Size i = 0; i < n; ++i)
      {
        const Residue* residue = scratch.residues[i];
        InternalWeight& cached = scratch.weight_cache[(static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(residue)) * 0x9E3779B97F4A7C15ULL) >> 56];
        if (cached.residue != residue) cached = {residue, residue->getMonoWeight(Residue::Internal)};
        residue_weights[i] = cached.weight;
      }
      const double n_term_diff = n_term_mod != nullptr ? n_term_mod->getDiffMonoMass() : 0.0;
      const double c_term_diff = c_term_mod != nullptr ? c_term_mod->getDiffMonoMass() : 0.0;

      // The m/z of the chunks (one per charge and series) as getIonSeriesSpectrum_() computes them
      std::vector<double>& mz = scratch.mz;
      mz.clear();
      scratch.chunk_end.clear();
      scratch.chunk_series.clear();
      scratch.chunk_intensity.clear();
      for (Int charge = min_charge; charge <= max_charge; ++charge)
      {
        for (Size k = 0; k < lean.n_series; ++k)
        {
          const LeanIonSeries::Series& s = lean.series[k];
          const Size begin = mz.size();
          double mono_weight(Constants::PROTON_MASS_U * charge);
          if (s.prefix)
          {
            mono_weight += n_term_diff;
            Size i = Size(!lean.add_first_prefix_ion);
            if (i == 1) mono_weight += residue_weights[0];
            for (; i < n - 1; ++i)
            {
              mono_weight += residue_weights[i];
              mz.push_back((mono_weight + s.offset) / charge);
            }
          }
          else
          {
            mono_weight += c_term_diff;
            for (Size i = n - 1; i > 0; --i)
            {
              mono_weight += residue_weights[i];
              mz.push_back((mono_weight + s.offset) / charge);
            }
          }
          // ascending (getIonSeriesSpectrum_() returns false otherwise) and finite: a non-finite m/z makes every later one
          // of the chunk non-finite, so the last one tells
          if (mz.size() > begin && !std::isfinite(mz.back())) return false;
          for (Size j = begin + 1; j < mz.size(); ++j)
          {
            if (mz[j] < mz[j - 1]) return false;
          }
          scratch.chunk_end.push_back(mz.size());
          scratch.chunk_series.push_back(s.prefix ? 0 : 1);
          scratch.chunk_intensity.push_back(s.intensity);
        }
      }

      // getIonSeriesSpectrum_() merges the chunks stably one by one: the peaks sorted by m/z, on equal m/z by chunk,
      // within a chunk in its order. The same order from one merge of all chunks that takes, on equal m/z, the
      // first chunk.
      // Neighbouring runs are merged in pairs until one is left, the left run first on equal m/z.
      const Size total = mz.size();
      std::vector<ChunkIon>& ions = scratch.ions;
      std::vector<ChunkIon>& merged = scratch.merged;
      ions.resize(total);
      merged.resize(total);
      std::vector<Size>& run_end = scratch.chunk_end; // of the runs, fewer after each round
      for (Size k = 0, j = 0; k < run_end.size(); ++k)
      {
        for (; j < run_end[k]; ++j) ions[j] = {mz[j], static_cast<uint32_t>(k)};
      }
      while (run_end.size() > 1)
      {
        Size begin = 0, n_runs = 0;
        for (Size k = 0; k < run_end.size(); k += 2)
        {
          const Size mid = run_end[k];
          const Size end = k + 1 < run_end.size() ? run_end[k + 1] : mid;
          const ChunkIon* left = ions.data() + begin;
          const ChunkIon* const left_end = ions.data() + mid;
          const ChunkIon* right = left_end;
          const ChunkIon* const right_end = ions.data() + end;
          ChunkIon* to = merged.data() + begin;
          while (left != left_end && right != right_end)
          {
            const bool take_right = right->mz < left->mz;
            *to++ = *(take_right ? right : left);
            right += take_right;
            left += !take_right;
          }
          to = std::copy(left, left_end, to);
          std::copy(right, right_end, to);
          run_end[n_runs++] = end;
          begin = end;
        }
        run_end.resize(n_runs);
        ions.swap(merged);
      }
      spectrum.clear(false);
      spectrum.resize(total);
      ion_series.resize(total);
      for (Size out = 0; out < total; ++out)
      {
        const uint32_t chunk = ions[out].chunk;
        spectrum[out] = Peak1D(ions[out].mz, scratch.chunk_intensity[chunk]);
        ion_series[out] = scratch.chunk_series[chunk];
      }
      return true;
    }
  }

  std::shared_ptr<const Internal::GPU::ScoreModel> VerSEAlgorithm::deviceScoreModel_(const SpectrumGenerators_& generators, double tolerance, bool ppm) const
  {
    using Internal::GPU::ScoreModel;
    auto model = std::make_shared<ScoreModel>();
    const Size keep = std::max(searchTopHits_(), Size(2)); // (as scoreSpectraAgainstIndex_())
    const LeanIonSeries lean[2] = {leanIonSeries(generators.standard), leanIonSeries(generators.electron)};
    if (!mass_accuracy_score_ || !lean[0].supported || !(tolerance > 0.0) || !std::isfinite(tolerance) || keep > ScoreModel::MAX_CANDIDATES
        || static_cast<Size>(static_cast<int>(param_.getValue("scoring:max_candidates_per_spectrum"))) > ScoreModel::MAX_CANDIDATES
        || !param_.getValue("peptide:deduplicate").toBool()) // (repeated peptides: hits that are equal, but for their index)
    {
      return nullptr;
    }
    for (int e = 0; e < 2; ++e)
    {
      model->num_series[e] = lean[e].supported ? static_cast<uint32_t>(lean[e].n_series) : 0; // (0: the CPU scores)
      model->add_first_prefix_ion[e] = lean[e].add_first_prefix_ion;
      for (Size k = 0; k < lean[e].n_series; ++k) model->series[e][k] = {lean[e].series[k].offset, lean[e].series[k].intensity, lean[e].series[k].prefix};
    }
    for (uint32_t charge = 0; charge <= ScoreModel::MAX_ION_CHARGE; ++charge) model->protons[charge] = Constants::PROTON_MASS_U * charge;
    model->mass_error_sd = mass_error_sd_ppm_;
    model->tolerance = ppm ? static_cast<float>(tolerance) / 1e6f : static_cast<float>(tolerance);
    model->ppm = ppm;
    model->min_matched_ions = min_matched_ions_;
    model->keep = static_cast<uint32_t>(keep);
    for (int charge = 0; charge < 256; ++charge) model->max_ion_charge[charge] = static_cast<uint8_t>(std::min(scoringMaxCharge_(charge), 255));
    return model;
  }

  void VerSEAlgorithm::scoreSpectraAgainstIndex_(
      const PeakMap& spectra,
      FragmentIndex& fi,
      std::span<const FASTAFile::FASTAEntry> db,
      const SpectrumGenerators_& generators,
      double effective_fragment_tol,
      bool fragment_mass_tolerance_unit_ppm,
      bool open_search_mode,
      std::vector<std::vector<AnnotatedHit_>>& annotated_hits,
      std::vector<CandidatePoolStats_>& pool_stats,
      const std::string& progress_label,
      const PeakMap* query_spectra,
      const std::vector<FASTAFile::FASTAEntry>* full_db,
      Size offset, const ScanRoute_* route, const FragmentIndex::Tolerances* tolerances, std::optional<bool> last_visit) const
  {
    if (route && (!full_db || db.data() != full_db->data() || db.size() != full_db->size() || offset != 0 || route->order.size() != route->final_visit.size()))
    {
      throw Exception::IllegalArgument(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION, "Invalid mass partition coordinates or scan route");
    }
    if (full_db && !route)
    {
      if (offset > full_db->size() || db.size() > full_db->size() - offset ||
          (!db.empty() && (db.front().identifier != (*full_db)[offset].identifier ||
                           db.back().identifier != (*full_db)[offset + db.size() - 1].identifier)))
      {
        throw Exception::IllegalArgument(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION, "Protein partition does not match the full database");
      }
      if (offset == 0 && !last_visit && std::any_of(pool_stats.begin(), pool_stats.end(), [](const auto& stats) { return !stats.shortlist.empty(); }))
      {
        throw Exception::IllegalArgument(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION, "First protein partition requires empty candidate shortlists");
      }
    }
    if (pool_stats.size() != annotated_hits.size() || pool_stats.size() != spectra.size())
    {
      throw Exception::InvalidSize(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION, pool_stats.size(),
        "Candidate-pool statistics must hold one entry per spectrum.");
    }
    if (query_spectra != nullptr && query_spectra->size() != spectra.size())
    {
      throw Exception::InvalidSize(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION, query_spectra->size(),
        "Candidate-retrieval spectra must hold one entry per scoring spectrum.");
    }
    startProgress(0, spectra.size(), progress_label);
    // incremented by every thread and read by the master thread for the progress display: atomic for both (once per chunk, as all threads
    // have its cache line)
    std::atomic<Size> count_spectra{0};
    std::atomic<int> scoring_threads{0}; // the team of the first region, for the log (see the end)
    const double proton_mass_u = Constants::PROTON_MASS_U;
    const Size keep = std::max(searchTopHits_(), Size(2)); // keep ≥2 for delta score
    std::optional<FragmentIndex::ChunkMerger> merger;
    if (full_db && !fi.isPeptideMassMode()) merger.emplace(fi, *full_db, offset);
    // (the last of the parts in the order in which the spectra are searched against them: by default that at the end of the database)
    const bool last_chunk = last_visit.value_or(full_db && offset + db.size() == full_db->size());
    const bool deduplicate_chunks = full_db && !merger && param_.getValue("peptide:deduplicate").toBool();
    // The candidates (not in peptide-mass mode, which needs the sequence) are scored from their residues (FragmentIndex::reconstructModifiedResidues()) with the peaks of
    // getIonSeriesSpectrum() computed by leanIonSeriesSpectrum(); the AASequence of a candidate is built only for a hit
    // that is kept or beats the runner-up.
    const bool lean = !fi.isPeptideMassMode();
    std::span<const FASTAFile::FASTAEntry> candidate_db = merger ? *full_db : db; // (those of a merged shortlist are of any part)
    const LeanIonSeries lean_standard = lean ? leanIonSeries(generators.standard) : LeanIonSeries {};
    const LeanIonSeries lean_electron = lean ? leanIonSeries(generators.electron) : LeanIonSeries {};

    // An exception on a worker thread (a modification AASequence rejects, a scorer's parameter check, ...) must not
    // leave the parallel region, which would terminate the process. The one of the SMALLEST failing scan index is
    // rethrown after the loop: what the scan-order loop on one thread reports. After a failure only the spectra before
    // it are still scored (to find an earlier failure); every other spectrum is skipped. (Spectra after the failing one
    // that came earlier in the scoring order may have been scored: the results are discarded with the exception.)
    std::exception_ptr scoring_error;
    const SignedSize n_spectra = static_cast<SignedSize>(route ? route->order.size() : spectra.size());
    std::atomic<SignedSize> first_failed{static_cast<SignedSize>(spectra.size())};
    // On a GPU: the candidates in batches; each batch is scored while the device counts the next one (score_batch). The
    // loop queries the index itself for the spectra the GPU did not handle.
    std::vector<FragmentIndex::SpectrumMatchesTopN> gpu_candidates;
    std::vector<char> on_gpu;
    // The device scores the candidates, and this loop only the best ones again: in a search in parts those of the merged list,
    // from the scores that each part's index gave them
    FragmentIndex::CandidateScoring device_scoring;
    // The spectra are scored in the order of their precursor mass (scoringOrder_()): neighbouring iterations then probe
    // the same precursor-window slices of the fragment index, which stay in the caches. Every spectrum is scored on its
    // own and its results go to its scan index: the same results in any order.
    const auto local_order = route ? std::vector<SignedSize>{} : scoringOrder_(spectra, query_spectra);
    const auto& order = route ? route->order : local_order;
    std::mutex scoring_mutex; // scoring_error with first_failed (not an omp critical, which the searches of all files would share)
    // Scores the spectrum @p scan_index (@p position: its place in the order of a route), on any thread
    const auto score_one = [&](const SignedSize scan_index, const SignedSize position = 0)
    {
      if (scan_index >= first_failed.load(std::memory_order_relaxed)) return;
      try
      {
      const MSSpectrum& exp_spectrum = spectra[scan_index];
      const TheoreticalSpectrumGenerator& spectrum_generator = generators.forSpectrum(exp_spectrum);
      ScoringScratch_& scratch = scoringScratch_();
      // The candidates of this spectrum: the query appends to the hits, so the hits of the thread's previous spectrum
      // are cleared first (clear() keeps the capacity)
      FragmentIndex::SpectrumMatchesTopN& top_sms = scratch.top_sms;
      top_sms.clear();
      // ions:by_activation: only electron-activated spectra are matched against the c and z+1 ions,
      // so that these ions do not change which candidates the other spectra keep
      const MSSpectrum& query = query_spectra != nullptr ? (*query_spectra)[scan_index] : exp_spectrum;
      if (!on_gpu.empty() && on_gpu[scan_index]) { std::swap(top_sms, gpu_candidates[scan_index]); }
      else
      {
        if (merger) top_sms.match_floor = merger->floor(pool_stats[scan_index].shortlist);
        fi.querySpectrum(query, db, top_sms, generators.electronIons(exp_spectrum), tolerances);
      }

      std::optional<FragmentIndex::CandidateScoring::Pool> pool; // of all candidates, if only the best ones are scored here
      if (!on_gpu.empty() && on_gpu[scan_index] == FragmentIndex::CandidateScoring::SCORED) { pool = device_scoring.pools[scan_index]; }
      auto& shortlist = pool_stats[scan_index].shortlist;
      if (merger)
      {
        const bool with_scores = !device_scoring.scores.empty();
        if (with_scores) { merger->merge(top_sms, shortlist, device_scoring.scores[scan_index]); }
        else { merger->merge(top_sms, shortlist); }
        if (route ? !route->final_visit[position] : !last_chunk) return;
        // Score only after the final query, with the same ion series, tolerances and pool features
        // as a one-index search. Chunked protein mapping is performed against the full FASTA.
        FragmentIndex::ChunkMerger::toHits(shortlist, top_sms);
        using namespace Internal::GPU;
        if (with_scores && !shortlist.empty() && shortlist.size() <= ScoreModel::MAX_CANDIDATES)
        {
          double scores[ScoreModel::MAX_CANDIDATES];
          uint32_t ions[ScoreModel::MAX_CANDIDATES];
          for (Size k = 0; k < shortlist.size(); ++k)
          {
            scores[k] = shortlist[k].score;
            ions[k] = shortlist[k].ions;
          }
          const SpectrumScores all = summarizeScores(*device_scoring.model, scores, ions, static_cast<uint32_t>(shortlist.size()), true);
          if (all.certain != 0) // (not so with a NaN, e.g. where the CPU searched a part for this spectrum)
          {
            pool = {all.sum, all.sumsq, all.count};
            std::erase_if(top_sms.hits_, [&all](const auto& hit) { return (all.best >> hit.peptide_idx_ & 1) == 0; });
            on_gpu[scan_index] = FragmentIndex::CandidateScoring::SCORED; // (for the log)
          }
        }
      }
      const bool peptide_mass_mode = fi.isPeptideMassMode();
      const auto candidate_peptide = [&](const Size index) -> const FragmentIndex::Peptide&
      {
        return merger ? shortlist[index].peptide : fi.getPeptides()[index];
      };

      // Reused across the candidates of this spectrum and, per thread, across spectra. Avoids per-candidate heap
      // churn of a fresh PeakSpectrum + its DataArrays (TSG's add_metainfo fills
      // StringDataArrays with ion names — these are a notable allocation hot spot
      // when the candidate count per spectrum is in the tens/hundreds). Both generator calls below start by
      // clearing the spectrum, so what the previous candidate or spectrum left in it does not matter.
      PeakSpectrum& theo_spectrum = scratch.theo_spectrum;
      std::vector<uint8_t>& theo_ion_series = scratch.theo_ion_series;
      LeanScratch* lean_scratch = lean ? &leanScratch() : nullptr;
      const LeanIonSeries& lean_series = &spectrum_generator == &generators.electron ? lean_electron : lean_standard;
      if (lean)
      {
        // The peptides of the candidates, their proteins and their residues are rarely in a cache, and each candidate waited
        // for the three in turn (most of the time it took to get its residues): asked for here for all candidates, in three
        // rounds, they arrive together
        for (const auto& sms : top_sms.hits_) prefetchForRead(&candidate_peptide(sms.peptide_idx_), 0);
        for (const auto& sms : top_sms.hits_) prefetchForRead(&candidate_db[candidate_peptide(sms.peptide_idx_).protein_idx].sequence, 0);
        for (const auto& sms : top_sms.hits_)
        {
          const FragmentIndex::Peptide& peptide = candidate_peptide(sms.peptide_idx_);
          prefetchForRead(candidate_db[peptide.protein_idx].sequence.data(), peptide.sequence_.first);
        }
      }

      // (lean, no earlier hits) the hits wait here until the ones that are kept are known; only those (and ties in the
      // score) need their sequence
      const bool late = lean && annotated_hits[scan_index].empty();
      thread_local std::vector<AnnotatedHit_> candidates;
      candidates.clear();
      std::vector<AnnotatedHit_>& scored = late ? candidates : annotated_hits[scan_index];
      const auto set_delta_mass = [&](AnnotatedHit_& ah)
      {
        if (!open_search_mode) return;
        double theo_mh_plus = ah.sequence.getMZ(1);
        double exp_mz = exp_spectrum.getPrecursors()[0].getMZ();
        double exp_mh_plus = exp_mz * ah.applied_charge - ((ah.applied_charge - 1) * proton_mass_u);
        ah.delta_mass = exp_mh_plus - theo_mh_plus;
      };

      for (const auto& sms : top_sms.hits_)
      {
        const FragmentIndex::Peptide& sms_pep = candidate_peptide(sms.peptide_idx_);

        // (lean) the theoretical spectrum from the residues, the sequence only for a hit that may be kept (below)
        const ResidueModification* n_term_mod = nullptr;
        const ResidueModification* c_term_mod = nullptr;
        const bool lean_spectrum = lean && fi.reconstructModifiedResidues(sms_pep, candidate_db, lean_scratch->residues, n_term_mod, c_term_mod)
          && leanIonSeriesSpectrum(lean_series, *lean_scratch, n_term_mod, c_term_mod, 1, scoringMaxCharge_(sms.precursor_charge_),
                                   theo_spectrum, theo_ion_series);

        // Peptide-mass mode: the candidate is the prefix of the mother, with the variable modifications, that the index
        // matched to the precursor
        AASequence mod_candidate = lean_spectrum ? AASequence() : peptide_mass_mode
          ? fi.reconstructRealizedSubSequence(sms_pep, db, sms.realized_length_, sms.subset_bitmask_)
          : fi.reconstructModifiedSequence(sms_pep, candidate_db);

        // Index construction already removes repeated occurrences within a
        // chunk. Across chunks, skip the same hypothesis before updating either
        // scores or pool statistics. Charge and isotope hypotheses stay distinct.
        if (deduplicate_chunks)
        {
          std::string key = mod_candidate.toString();
          key += "\t" + std::to_string(sms.precursor_charge_) + "\t" + std::to_string(sms.isotope_error_);
          if (! pool_stats[scan_index].seen_candidates.insert(std::move(key)).second) { continue; }
        }

        HyperScore::PSMDetail detail;
        double score;
        // The peaks of getSpectrum() with the ion series per peak instead of the ion names (no strings, no data arrays):
        // the same scores
        if (lean_spectrum || spectrum_generator.getIonSeriesSpectrum(theo_spectrum, theo_ion_series, mod_candidate, 1, scoringMaxCharge_(sms.precursor_charge_)))
        {
          score = mass_accuracy_score_
            ? HyperScore::computeMassAccuracy(effective_fragment_tol, fragment_mass_tolerance_unit_ppm, exp_spectrum, theo_spectrum,
                                              theo_ion_series, mass_error_sd_ppm_, detail)
            : HyperScore::computeWithDetail(effective_fragment_tol, fragment_mass_tolerance_unit_ppm, exp_spectrum, theo_spectrum,
                                            theo_ion_series, detail);
        }
        else
        {
          // Clear peaks + data arrays (ion names / charges) before refilling for the
          // next candidate; getSpectrum appends to whatever is there. clear(false) keeps the capacity of the
          // peak vector (clear(true) would shrink it); the data arrays are emptied either way.
          theo_spectrum.clear(false);
          theo_spectrum.getPrecursors().clear(); // (clear(false) keeps the meta data; getSpectrum() appends a precursor per call)
          spectrum_generator.getSpectrum(theo_spectrum, mod_candidate, 1, scoringMaxCharge_(sms.precursor_charge_));
          // Note: TSG emits sorted output when add_metainfo=true (see the
          // sortByPositionPresorted() call at the tail of getSpectrum_); the extra
          // sortByPosition() pass here was a redundant O(N) scan per candidate.
          score = mass_accuracy_score_
            ? HyperScore::computeMassAccuracy(effective_fragment_tol, fragment_mass_tolerance_unit_ppm, exp_spectrum, theo_spectrum,
                                              mass_error_sd_ppm_, detail)
            : HyperScore::computeWithDetail(effective_fragment_tol, fragment_mass_tolerance_unit_ppm, exp_spectrum, theo_spectrum, detail);
        }
        // Summarise the candidate before it can be dropped below or pruned at the
        // end of the loop: the pool-derived PSM features describe the whole search
        // space, so a candidate that scored 0 (no fragment matched) still counts
        // and still belongs in the null distribution the z-score is measured against.
        // Each scan_index is owned by exactly one thread, so this needs no guard.
        // fragment:min_matched_ions over all scored ions (the index matched only some of them; see
        // fragmentIndexParameters_()). A candidate below it stays in the pool's distribution but is not its best or
        // runner-up: it cannot be reported.
        const bool reportable = detail.matched_prefix_ions + detail.matched_suffix_ions >= min_matched_ions_;
        // (lean) add() asks for the peptide of a candidate that beats the runner-up
        if (lean_spectrum && reportable && score > pool_stats[scan_index].second_best) mod_candidate = fi.reconstructModifiedSequence(sms_pep, candidate_db);
        pool_stats[scan_index].add(score, mod_candidate, reportable);

        if (score == 0 || ! reportable) continue;

        AnnotatedHit_ ah;
        if (!mod_candidate.empty()) ah.sequence = std::move(mod_candidate);
        else if (!late) ah.sequence = fi.reconstructModifiedSequence(sms_pep, candidate_db);
        ah.score = score;
        // Account for the additional charge hypotheses in the ion-count fractions.
        double seq_length = static_cast<double>(lean_spectrum ? lean_scratch->residues.size() : ah.sequence.size())
                            * scoringMaxCharge_(sms.precursor_charge_);
        ah.prefix_fraction = static_cast<float>(detail.matched_prefix_ions / seq_length);
        ah.suffix_fraction = static_cast<float>(detail.matched_suffix_ions / seq_length);
        ah.mean_error = static_cast<float>(detail.mean_error);
        ah.matched_prefix_ions = static_cast<UInt32>(detail.matched_prefix_ions);
        ah.matched_suffix_ions = static_cast<UInt32>(detail.matched_suffix_ions);
        ah.isotope_error = sms.isotope_error_;
        ah.applied_charge = sms.precursor_charge_;
        ah.index_peptide = static_cast<UInt32>(sms.peptide_idx_);
        ah.delta_mass = 0.0;
        if (!late) set_delta_mass(ah);

        scored.push_back(std::move(ah));
      }

      if (late)
      {
        auto& hits = annotated_hits[scan_index];
        const auto materialize = [&](AnnotatedHit_& ah)
        {
          if (ah.sequence.empty()) ah.sequence = fi.reconstructModifiedSequence(candidate_peptide(ah.index_peptide), candidate_db);
        };
        const auto take = [&](AnnotatedHit_& ah)
        {
          materialize(ah);
          set_delta_mass(ah);
          hits.push_back(std::move(ah));
        };
        if (candidates.size() > keep)
        {
          // The pruning below on pointers to the candidates: std::partial_sort moves them as it would the hits, so equal
          // hits are kept alike (not so on indices: libc++ builds the heap of an arithmetic type by other comparisons)
          thread_local std::vector<AnnotatedHit_*> ranking;
          ranking.clear();
          for (AnnotatedHit_& ah : candidates) ranking.push_back(&ah);
          std::partial_sort(ranking.begin(), ranking.begin() + keep, ranking.end(), [&](AnnotatedHit_* a, AnnotatedHit_* b)
          {
            if (a->score != b->score) return a->score > b->score; // (as hasBetterScore() does first)
            materialize(*a);
            materialize(*b);
            return AnnotatedHit_::hasBetterScore(*a, *b);
          });
          hits.reserve(keep);
          for (Size r = 0; r < keep; ++r) take(*ranking[r]);
        }
        else
        {
          for (AnnotatedHit_& ah : candidates) take(ah);
        }
        candidates.clear();
      }

      if (merger) std::vector<FragmentIndex::RankedPeptide>().swap(shortlist);
      if (pool)
      {
        // (best and runner-up are those of the candidates above, but the pool has all of them)
        pool_stats[scan_index].sum = pool->sum;
        pool_stats[scan_index].sumsq = pool->sumsq;
        pool_stats[scan_index].count = pool->count;
      }

      // Prune to top-N per spectrum to bound memory: up to
      // scoring:max_candidates_per_spectrum hits (each owning a heap AASequence)
      // would otherwise stay resident until postProcessHits_ truncates them.
      // Correct because all of this spectrum's candidates are appended above and
      // scores are independent of the chunk a candidate came from: a hit outside
      // the top-N here can never re-enter it.
      auto& hits = annotated_hits[scan_index];
#ifdef _OPENMP
      pool_stats[scan_index].scoring_thread = omp_get_thread_num();
#endif
      if (hits.size() > keep)
      {
        std::partial_sort(hits.begin(), hits.begin() + keep, hits.end(), AnnotatedHit_::hasBetterScore);
        hits.resize(keep);
        hits.shrink_to_fit();
      }
      }
      catch (...)
      {
        const std::lock_guard<std::mutex> lock(scoring_mutex);
        if (scan_index < first_failed.load(std::memory_order_relaxed))
        {
          scoring_error = std::current_exception();
          first_failed.store(scan_index, std::memory_order_relaxed);
        }
      }
    };
    // @p share (the batches of the GPU): the team shares the threads with the loops of the other searches (ActiveLoop). It
    // shrinks at once but grows only every 8th loop: libgomp ends the threads a smaller team leaves out and has to start
    // them again. Not a loop over a whole run on the CPU: its team is set once, and would stay small when the others end.
    [[maybe_unused]] int team = 0, threads_before = 0;
    [[maybe_unused]] Size loops = 0;
    // Scores the spectra of @p order (scan indices) in that order (a route's: route->order itself, see final_visit)
    const auto score_in_order = [&](const std::vector<SignedSize>& order, [[maybe_unused]] const bool share = false, [[maybe_unused]] const int most = 64)
    {
    const SignedSize n_order = static_cast<SignedSize>(order.size());
    // While a background read lends threads of this thread, in slices, between which this thread takes them back once
    // the read has ended (see BackgroundSpectra). The slices run over positions in the scoring order.
    const SignedSize slice = readLendsThreads() ? std::max<SignedSize>(1, (n_order + 15) / 16) : std::max<SignedSize>(1, n_order);
    for (SignedSize slice_begin = 0; slice_begin < n_order; slice_begin += slice)
    {
    takeBackThreadsOfEndedRead();
    const SignedSize slice_end = std::min(n_order, slice_begin + slice);
    const ActiveLoop active;
    // Runs of neighbouring masses per core (dynamic chunks of up to 64 spectra), but at least 8 chunks per thread of the
    // slice so that small inputs and slices stay balanced. In peptide-mass mode (low_memory) a spectrum costs milliseconds
    // (every candidate in its precursor windows is realised and its fragments generated), not microseconds, and the cost
    // grows with the mass, so the last chunks of the ascending-mass order left the other threads idle (at 64 threads the
    // last 2 of 10 s ran on 37 -> 12 cores): one spectrum per chunk then, the dispatch costs nothing against such spectra.
#ifdef _OPENMP
    const int threads = omp_get_max_threads(), now = share ? ActiveLoop::team(threads) : threads;
    if (!share || threads != threads_before || now < team || ++loops % 8 == 0) { team = now; } // (threads: a read gave some back)
    threads_before = threads;
    // A small mass slice can hold very different numbers of candidate peptides per scan.
    // Finer scheduling reduces idle threads at the heavy end while preserving contiguous work.
    const bool fine = route && route->scheduled;
    const int chunk = fi.isPeptideMassMode() ? 1 : static_cast<int>(std::clamp<SignedSize>(
      (slice_end - slice_begin) / (SignedSize(fine ? 16 : 8) * team), 1, fine ? 16 : most));
#else
    const int chunk = 1;
#endif
    // (No default(none) in the lambda: GCC then demands 'this' in the list, which Clang rejects.)
#pragma omp parallel for schedule(dynamic, chunk) num_threads(team)
    for (SignedSize position = slice_begin; position < slice_end; ++position)
    {
      IF_MASTERTHREAD
      {
        setProgress(count_spectra.load(std::memory_order_relaxed));
#ifdef _OPENMP
        if (scoring_threads.load(std::memory_order_relaxed) == 0) { scoring_threads.store(omp_get_num_threads(), std::memory_order_relaxed); }
#endif
      }
      score_one(order[position], position);
      const SignedSize in_chunk = (position - slice_begin) % chunk + 1;
      if (in_chunk == chunk || position + 1 == slice_end) { count_spectra.fetch_add(in_chunk, std::memory_order_relaxed); }
    }
    }
    };
    bool in_batches = false; // the GPU gave its spectra in batches, each scored at once (not so: an open search)
    // With a host index beside a device that holds none (FragmentIndex::indexFragmentsOnHost()), or if there may be one before
    // the query ends: the OpenMP threads of the thread of the query search and score spectra while it stages a batch, and it
    // does so with them where it would wait for the device
    std::optional<FragmentIndex::Shared> shared;
    if (!route && fi.searchesOnGPU()) // (mass routing: on the CPU, its final visits by route positions)
    {
      std::vector<char> electron_ions(spectra.size());
      for (Size i = 0; i < spectra.size(); ++i) electron_ions[i] = generators.electronIons(spectra[i]);
      StopWatch sw;
      sw.start();
      // Each batch of the GPU is scored while the device counts the next ones, in the scoring order (below)
      std::vector<SignedSize> position_of(spectra.size());
      for (Size p = 0; p < order.size(); ++p) position_of[order[p]] = static_cast<SignedSize>(p);
      const auto score_range = [&](const Size begin, const Size end) // the spectra from begin up to end that the device handled
      {
        std::vector<SignedSize> batch_order;
        for (Size s = begin; s < end; ++s) { if (on_gpu[s]) batch_order.push_back(static_cast<SignedSize>(s)); } // (the others: below)
        std::sort(batch_order.begin(), batch_order.end(), [&position_of](SignedSize a, SignedSize b) { return position_of[a] < position_of[b]; });
        score_in_order(batch_order, !constant_team_ && end - begin < 65536); // (more in one range would take long, as a run on the CPU)
      };
      // The device is driven in one of two ways:
      // - with a feeder: the query runs on a thread of its own, which only stages, launches and unpacks batches, with few
      //   OpenMP threads (VerSEResources::feederThreads()), and this thread scores them meanwhile, all that are counted in
      //   one loop (they follow each other). (Where this thread fed the device between its scoring loops, 10 tryptic files
      //   took 4 % longer, also if it staged the next batch before it scored: 3.77 instead of 3.61 s on a Mac Studio);
      // - with the cores (shared, below): this thread runs the query, and searches and scores with its OpenMP threads
      //   while it stages a batch and where it would wait for the device.
      struct Feeder
      {
        std::mutex mutex;
        std::condition_variable changed;
        Size begin = 0, end = 0; // the spectra counted and not scored
        bool on_device = false;  // the query has its first batch there
        bool ended = false;      // no more batches
      } feeder;
      const auto score_batch = [&](Size begin, Size end)
      {
        const bool on_device = begin == end; // this search has a device from here on (see querySpectraOnGPU())
        in_batches = in_batches || !on_device;
        if (batch_counted_ && !on_device) { batch_counted_(double(end - begin) / double(spectra.size())); }
        if (shared || !fi.isWithoutFragments()) // (the query runs on this thread)
        {
          if (!on_device) { score_range(begin, end); }
          else if (device_taken_) { device_taken_(); }
          return;
        }
        {
          const std::lock_guard<std::mutex> lock(feeder.mutex);
          feeder.on_device = true;
          if (feeder.begin == feeder.end) { feeder.begin = begin; }
          feeder.end = end;
        }
        feeder.changed.notify_all();
      };
      if (lean)
      {
        device_scoring.every = merger.has_value();
        device_scoring.spectra = &spectra;
        device_scoring.model = deviceScoreModel_(generators, effective_fragment_tol, fragment_mass_tolerance_unit_ppm);
      }
      if (fi.hostBegun() || (batch_counted_ && device_taken_ && fi.hostFragmentsBeside() > 0))
      {
        // (left: what a thread has not looked at of its block when the batch beside it was staged; it goes on there)
        shared.emplace(order, [&, left = std::vector<std::pair<SignedSize, SignedSize>>()](const std::function<void()>& work) mutable
        {
          takeBackThreadsOfEndedRead();
          const ActiveLoop active;
          // The team is the whole one of this thread, as in the other loops of the query (libgomp ends the threads that a
          // smaller team leaves out); of it search: this search's share of the threads of all (a constant team is a third)
          int all = 1, search = 1;
#ifdef _OPENMP
          all = omp_get_max_threads();
          search = std::clamp(ActiveLoop::share(constant_team_ ? 3 * all : all), 1, all);
#endif
          left.resize(std::max<Size>(left.size(), all));
          std::atomic<bool> staged {false};
          std::exception_ptr error; // (of the work, which must not leave the region)
#pragma omp parallel num_threads(all)
          {
            int thread = 0;
#ifdef _OPENMP
            thread = omp_get_thread_num();
#endif
            if (work && thread == 0)
            {
              try { work(); }
              catch (...) { error = std::current_exception(); }
              staged = true;
            }
            else if (thread < search)
            {
              auto& [first, last] = left[thread];
              bool taken = false; // a block
              while (!staged)
              {
                if (first == last)
                {
                  if (taken && thread == 0) break; // (no batch to stage: after a block, the thread of the query asks the device)
                  shared->block(first, last);
                  if (first == last) break; // (none is left)
                  taken = true;
                }
                if (shared->claim(--last))
                {
                  score_one(order[last]);
                  count_spectra.fetch_add(1, std::memory_order_relaxed);
                }
              }
              if (taken && thread == 0) staged = true;
            }
          }
          if (error) std::rethrow_exception(error);
        });
      }
      Size n_gpu = 0, empty_on_host = 0;
      const auto query = [&]()
      {
        n_gpu = fi.querySpectraOnGPU(query_spectra != nullptr ? *query_spectra : spectra, db, electron_ions, gpu_candidates, on_gpu, score_batch,
                                     device_scoring.model ? &device_scoring : nullptr, tolerances, shared ? &*shared : nullptr, &empty_on_host);
      };
      if (shared || !fi.isWithoutFragments()) { query(); } // (an open search on the GPU gives its spectra in one piece)
      else
      {
        std::exception_ptr query_error;
        OmpRootThread thread = feederThread([&]()
        {
          const OnScopeExit ended([&feeder]() // (also after an exception)
          {
            {
              const std::lock_guard<std::mutex> lock(feeder.mutex);
              feeder.ended = true;
            }
            feeder.changed.notify_all();
          });
          query();
        }, query_error);
        {
          const OnScopeExit join([&thread]() { thread.join(); }); // (also after an exception here)
          std::unique_lock<std::mutex> lock(feeder.mutex);
          feeder.changed.wait(lock, [&feeder]() { return feeder.on_device || feeder.ended; });
          if (feeder.on_device && device_taken_) // (on this thread, whose OpenMP threads it sets)
          {
            lock.unlock();
            device_taken_();
            lock.lock();
          }
          while (true)
          {
            feeder.changed.wait(lock, [&feeder]() { return feeder.begin < feeder.end || feeder.ended; });
            if (feeder.begin == feeder.end) { break; }
            const Size begin = std::exchange(feeder.begin, feeder.end), end = feeder.end;
            lock.unlock();
            score_range(begin, end);
            lock.lock();
          }
        }
        if (query_error) { std::rethrow_exception(query_error); }
      }
      sw.stop();
      const Size submitted = n_gpu - empty_on_host;
      if (n_gpu > 0)
      {
        const std::string empty = empty_on_host == 0 ? "" : ", empty precursor ranges on host: " + std::to_string(empty_on_host);
        OPENMS_LOG_INFO << "[VerSE] Candidates of " << submitted << " of " << spectra.size() << " spectra searched on the GPU in "
                        << sw.getClockTime() << " s, those of "
                        << std::count(on_gpu.begin(), on_gpu.end(), FragmentIndex::CandidateScoring::SCORED) << " scored there" << empty << std::endl;
      }
      if (shared)
      {
        Size n_cores = 0;
        for (Size s = 0; s < spectra.size(); ++s) { n_cores += shared->taken[s] == FragmentIndex::Shared::CORES; }
        if (n_cores > 0) { OPENMS_LOG_INFO << "[VerSE] Beside the GPU, the cores searched the candidates of " << n_cores << " of " << spectra.size() << " spectra." << std::endl; }
      }
    }
    if (!in_batches && !shared)
    {
      // The threads are to be at different masses. In a run with many chunks (of 64 spectra) per thread, neighbouring chunks
      // have nearly the same candidates: the threads then read the same cache lines of the index at the same time and wait
      // for each other (314,085 spectra, 5.5 billion fragments, 64 threads: 73 s, and 39 s in this way). The chunks are
      // therefore taken step chunks apart, so that the team covers as much of the mass range as with 8 chunks per thread.
      std::vector<SignedSize> spread;
#ifdef _OPENMP
      const SignedSize n = static_cast<SignedSize>(order.size()), step = n / (64 * 8 * omp_get_max_threads());
      if (step > 1 && !route && !open_search_mode && !fi.isPeptideMassMode())
      {
        spread.reserve(order.size());
        for (SignedSize first = 0; first < step; ++first)
        {
          for (SignedSize begin = first * 64; begin < n; begin += step * 64)
          {
            spread.insert(spread.end(), order.begin() + begin, order.begin() + std::min(n, begin + 64));
          }
        }
      }
#endif
      score_in_order(spread.empty() ? order : spread);
    }
    else
    {
      // Left to the CPU: by a failure of the GPU, or too many peaks for it. One of them can take as long as many batches, which
      // held up the loop of each batch that had one: together here, handed out one by one. (Not those the cores searched.)
      std::vector<SignedSize> rest;
      for (const SignedSize s : order)
      {
        if (!on_gpu[s] && !(shared && shared->taken[s] == FragmentIndex::Shared::CORES)) { rest.push_back(s); }
      }
      score_in_order(rest, false, 1);
    }
    OPENMS_LOG_DEBUG << "[VerSE] Scored " << n_spectra << " spectra with " << std::max(1, scoring_threads.load(std::memory_order_relaxed)) << " OpenMP threads" << std::endl;
    endProgress();
    if (scoring_error) std::rethrow_exception(scoring_error);
  }

  std::vector<SignedSize> VerSEAlgorithm::scoringOrder_(const PeakMap& spectra, const PeakMap* query_spectra)
  {
    // Key: the neutral precursor mass of the first precursor of the candidate-retrieval spectrum (an unknown or
    // non-positive charge counts as 1; only the order depends on it). Spectra without a finite key (no precursor, a
    // non-finite m/z) go to the end in scan order. (key, scan index) is a total order: any sort gives the same order.
    const SignedSize n = static_cast<SignedSize>(spectra.size());
    std::vector<SignedSize> order(n);
    if (n < 2)
    {
      for (SignedSize i = 0; i < n; ++i) order[i] = i;
      return order;
    }
    std::vector<std::pair<double, SignedSize>> keyed(n);
    std::vector<unsigned char> valid(n);
#pragma omp parallel for schedule(static) if (n >= 16384)
    for (SignedSize i = 0; i < n; ++i)
    {
      const MSSpectrum& s = query_spectra != nullptr ? (*query_spectra)[i] : spectra[i];
      double key = std::numeric_limits<double>::quiet_NaN();
      if (!s.getPrecursors().empty())
      {
        const Precursor& precursor = s.getPrecursors()[0];
        const int charge = precursor.getCharge() > 0 ? precursor.getCharge() : 1;
        key = (precursor.getMZ() - Constants::PROTON_MASS_U) * charge;
      }
      valid[i] = std::isfinite(key) ? 1 : 0;
      keyed[i] = {valid[i] ? key : 0.0, i};
    }
    // the spectra with a key first (in scan order), then the others (in scan order)
    SignedSize n_valid = 0;
    for (SignedSize i = 0; i < n; ++i) { if (valid[i]) keyed[n_valid++] = keyed[i]; }
    SignedSize next_invalid = n_valid;
    for (SignedSize i = 0; i < n; ++i) { if (!valid[i]) order[next_invalid++] = i; }
    const auto by_key = [](const std::pair<double, SignedSize>& a, const std::pair<double, SignedSize>& b)
    {
      return a.first < b.first || (!(b.first < a.first) && a.second < b.second);
    };
#ifdef VERSE_GNU_PARALLEL
    if (n_valid >= 65536 && omp_get_max_threads() > 1) { __gnu_parallel::sort(keyed.begin(), keyed.begin() + n_valid, by_key); }
    else
#endif
    { std::sort(keyed.begin(), keyed.begin() + n_valid, by_key); }
    for (SignedSize p = 0; p < n_valid; ++p) order[p] = keyed[p].second;
    return order;
  }

  namespace
  {
    // chimeric:enabled: the peaks of @p spectrum that the theoretical ions of @p sequence (fragment charges up to
    // @p max_charge) claim: every peak within the fragment tolerance of an ion. Merged into the ascending peak indices
    // @p claimed.
    void claimPeaks(const MSSpectrum& spectrum, const AASequence& sequence, const TheoreticalSpectrumGenerator& generator,
                    int max_charge, double fragment_tol, bool fragment_tol_ppm, PeakSpectrum& theo, std::vector<UInt32>& claimed)
    {
      theo.clear(true);
      generator.getSpectrum(theo, sequence, 1, max_charge);
      for (const Peak1D& ion : theo)
      {
        const double tol = fragment_tol_ppm ? ion.getMZ() * fragment_tol * 1e-6 : fragment_tol;
        for (auto it = spectrum.MZBegin(ion.getMZ() - tol); it != spectrum.end() && it->getMZ() <= ion.getMZ() + tol; ++it)
        {
          claimed.push_back(static_cast<UInt32>(it - spectrum.begin()));
        }
      }
      std::sort(claimed.begin(), claimed.end());
      claimed.erase(std::unique(claimed.begin(), claimed.end()), claimed.end());
    }
  }

  MSSpectrum VerSEAlgorithm::residualSpectrum_(const MSSpectrum& spectrum, const std::vector<UInt32>& removed, const Precursor& precursor)
  {
    std::vector<Size> kept;
    kept.reserve(spectrum.size());
    auto next_removed = removed.begin();
    for (Size p = 0; p < spectrum.size(); ++p)
    {
      if (next_removed != removed.end() && *next_removed == p)
      {
        ++next_removed;
        continue;
      }
      kept.push_back(p);
    }
    MSSpectrum residual = spectrum;
    residual.select(kept);
    residual.removeMetaValue(CoIsolationDetector::META_MZ);
    residual.removeMetaValue(CoIsolationDetector::META_CHARGE);
    residual.removeMetaValue(OBSERVED_COISOLATED_MZ);
    residual.setPrecursors({precursor});
    return residual;
  }

  void VerSEAlgorithm::searchCoIsolated_(const PeakMap& spectra,
                                         const std::vector<std::vector<AnnotatedHit_>>& annotated_hits,
                                         FragmentIndex& fi,
                                         const std::vector<FASTAFile::FASTAEntry>& db,
                                         const SpectrumGenerators_& generators,
                                         double fragment_tol,
                                         bool fragment_tol_ppm,
                                         bool open_search_mode,
                                         const FragmentIndex::Tolerances& tolerances,
                                         std::vector<CoIsolatedPSM_>& psms,
                                         std::vector<std::vector<AnnotatedHit_>>& hits,
                                         std::vector<CandidatePoolStats_>& pool_stats) const
  {
    psms.clear();
    hits.clear();
    pool_stats.clear();
    const Size max_n = static_cast<Size>(static_cast<int>(param_.getValue("chimeric:max_coisolated")));
    const Size max_hits = std::min(report_top_hits_, static_cast<Size>(static_cast<int>(param_.getValue("chimeric:top_hits"))));

    // The spectra with co-isolated precursors and at least one hit: their best hit, the peaks claimed so far and
    // the winners found so far (indices into the round results below)
    struct Scan
    {
      Size spectrum = 0;
      DoubleList mzs;
      DoubleList observed_mzs; // the mzs as observed (OBSERVED_COISOLATED_MZ), if calibration:recalibrate corrected them
      IntList charges;
      const AnnotatedHit_* primary = nullptr;
      std::vector<UInt32> claimed;
      std::vector<std::pair<Size, Size>> winners; // (round, position in that round's results)
    };
    std::vector<Scan> scans;
    for (Size i = 0; i < spectra.size() && i < annotated_hits.size(); ++i)
    {
      const MSSpectrum& spectrum = spectra[i];
      if (annotated_hits[i].empty() || spectrum.empty() || spectrum.getPrecursors().empty()
          || !spectrum.metaValueExists(CoIsolationDetector::META_MZ) || !spectrum.metaValueExists(CoIsolationDetector::META_CHARGE))
      {
        continue;
      }
      Scan scan;
      scan.spectrum = i;
      scan.mzs = spectrum.getMetaValue(CoIsolationDetector::META_MZ);
      if (spectrum.metaValueExists(OBSERVED_COISOLATED_MZ)) { scan.observed_mzs = spectrum.getMetaValue(OBSERVED_COISOLATED_MZ); }
      scan.charges = spectrum.getMetaValue(CoIsolationDetector::META_CHARGE);
      const Size n = std::min({scan.mzs.size(), scan.charges.size(), max_n});
      scan.mzs.resize(n);
      scan.charges.resize(n);
      if (n == 0) continue;
      scan.primary = &*std::min_element(annotated_hits[i].begin(), annotated_hits[i].end(), AnnotatedHit_::hasBetterScore);
      scans.push_back(std::move(scan));
    }
    if (scans.empty()) return;

    FirstError error; // (an allocation failure)
#pragma omp parallel for schedule(dynamic, 64) default(none) shared(scans, spectra, generators, fragment_tol, fragment_tol_ppm, error)
    for (SignedSize s = 0; s < static_cast<SignedSize>(scans.size()); ++s)
    {
      try
      {
        Scan& scan = scans[s];
        const MSSpectrum& spectrum = spectra[scan.spectrum];
        PeakSpectrum theo;
        claimPeaks(spectrum, scan.primary->sequence, generators.forSpectrum(spectrum), scoringMaxCharge_(scan.primary->applied_charge),
                   fragment_tol, fragment_tol_ppm, theo, scan.claimed);
      }
      catch (...)
      {
        error.set(s);
      }
    }
    error.rethrow();

    // One round per co-isolated precursor rank; a round's residual spectra are scored in batches
    constexpr Size batch_size = 8192;
    struct Result
    {
      Size scan = 0;
      CoIsolatedPSM_ psm;
      std::vector<AnnotatedHit_> hits; // the winner first
      CandidatePoolStats_ stats;
      bool emitted = false;
    };
    std::vector<std::vector<Result>> rounds;
    Size n_searched = 0, n_dropped = 0;
    PeakSpectrum theo;
    for (Size k = 0; k < max_n; ++k)
    {
      std::vector<Size> in_round;
      for (Size s = 0; s < scans.size(); ++s)
      {
        if (k < scans[s].mzs.size() && scans[s].charges[k] > 0) in_round.push_back(s);
      }
      if (in_round.empty()) break;
      std::vector<Result>& results = rounds.emplace_back();
      for (Size begin = 0; begin < in_round.size(); begin += batch_size)
      {
        const Size end = std::min(begin + batch_size, in_round.size());
        PeakMap residuals;
        std::vector<CoIsolatedPSM_> batch_psms;
        for (Size b = begin; b < end; ++b)
        {
          const Scan& scan = scans[in_round[b]];
          const MSSpectrum& spectrum = spectra[scan.spectrum];
          CoIsolatedPSM_ psm;
          psm.parent = scan.spectrum;
          psm.precursor = spectrum.getPrecursors()[0];
          psm.precursor.setMZ(scan.mzs[k]);
          // the m/z as observed, which postProcessHits_() reports (not the parent's; none if it was not corrected)
          if (k < scan.observed_mzs.size()) { psm.precursor.setMetaValue(OBSERVED_PRECURSOR_MZ, scan.observed_mzs[k]); }
          else { psm.precursor.removeMetaValue(OBSERVED_PRECURSOR_MZ); }
          psm.precursor.setCharge(scan.charges[k]);
          psm.removed = scan.claimed;
          residuals.addSpectrum(residualSpectrum_(spectrum, psm.removed, psm.precursor));
          batch_psms.push_back(std::move(psm));
        }
        std::vector<std::vector<AnnotatedHit_>> batch_hits(residuals.size());
        std::vector<CandidatePoolStats_> batch_stats(residuals.size());
        scoreSpectraAgainstIndex_(residuals, fi, db, generators, fragment_tol, fragment_tol_ppm, open_search_mode,
                                  batch_hits, batch_stats, "Scoring co-isolated precursors...", nullptr, nullptr, 0, nullptr, &tolerances);
        n_searched += residuals.size();
        residuals.clear(true);
        for (Size b = begin; b < end; ++b)
        {
          Scan& scan = scans[in_round[b]];
          // the hits that are not the spectrum's best peptide, the best (the winner) first
          std::vector<AnnotatedHit_>& candidates = batch_hits[b - begin];
          candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
                                          [&scan](const AnnotatedHit_& h) { return h.sequence == scan.primary->sequence; }),
                           candidates.end());
          if (candidates.empty()) continue;
          std::sort(candidates.begin(), candidates.end(), AnnotatedHit_::hasBetterScore);
          if (candidates.size() > max_hits) candidates.resize(max_hits);
          const auto winner = candidates.begin();
          const MSSpectrum& spectrum = spectra[scan.spectrum];
          claimPeaks(spectrum, winner->sequence, generators.forSpectrum(spectrum), scoringMaxCharge_(winner->applied_charge),
                     fragment_tol, fragment_tol_ppm, theo, scan.claimed);
          // dropped if the spectrum already reports this peptide at this charge: its distinct precursor m/z would
          // make it a precursor of its own in Percolator's target-decoy competition and count it twice
          auto same = [&winner](const AnnotatedHit_& h) { return h.applied_charge == winner->applied_charge && h.sequence == winner->sequence; };
          bool repeated = std::any_of(annotated_hits[scan.spectrum].begin(), annotated_hits[scan.spectrum].end(), same);
          for (const auto& [round, position] : scan.winners)
          {
            repeated = repeated || same(rounds[round][position].hits.front());
          }
          Result result;
          result.scan = in_round[b];
          result.psm = std::move(batch_psms[b - begin]);
          result.hits = std::move(candidates);
          result.stats = std::move(batch_stats[b - begin]);
          result.emitted = !repeated;
          if (repeated) ++n_dropped;
          scan.winners.emplace_back(k, results.size());
          results.push_back(std::move(result));
        }
      }
    }

    // In spectrum order, within a spectrum in detection order
    for (const Scan& scan : scans)
    {
      for (const auto& [round, position] : scan.winners)
      {
        Result& result = rounds[round][position];
        if (!result.emitted) continue;
        psms.push_back(std::move(result.psm));
        hits.push_back(std::move(result.hits));
        pool_stats.push_back(std::move(result.stats));
      }
    }
    OPENMS_LOG_INFO << "[VerSE] Chimeric search: " << n_searched << " co-isolated precursors searched, " << psms.size()
                    << " with a PSM (" << n_dropped << " more repeat a PSM of their spectrum and are dropped)." << std::endl;
  }
} // namespace OpenMS
