// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer:  $
// $Authors:  $
// --------------------------------------------------------------------------

#pragma once

#include <OpenMS/ANALYSIS/ID/VERSE/VerSEResources.h>
#include <OpenMS/CHEMISTRY/AASequence.h>
#include <OpenMS/CHEMISTRY/EnzymaticDigestion.h>
#include <OpenMS/CHEMISTRY/ResidueModification.h>
#include <OpenMS/CONCEPT/Exception.h>
#include <OpenMS/DATASTRUCTURES/DefaultParamHandler.h>
#include <OpenMS/DATASTRUCTURES/RegularExpression.h>
#include <OpenMS/FORMAT/FASTAFile.h>
#include <OpenMS/KERNEL/MSExperiment.h>
#include <OpenMS/KERNEL/Peak1D.h>


#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <span>
#include <vector>
#include <functional>
#include <initializer_list>
#include <limits>
#include <algorithm>   // std::max (used by inline static isOpenSearchMode)

namespace OpenMS::Internal::GPU
{
  class DeviceClaim;
  class Devices;
  struct ScoreModel;
}

namespace OpenMS
{
  /** @brief Generates from a set of Fasta files a 2D-datastructure which stores all theoretical masses of all
   * b and y ions from all peptides generated from the Fasta file. The datastructure is build such that on one axis
   * the fragments are sorted by their own mass and the axis by the mass of their precursor/protein.
   * The FI has two options: Bottom-up and Top Down. In later digestion is skiped and the fragments have a direct
   * reference to the mass of the proteins instead of digested peptides.
   */
  class OPENMS_DLLAPI FragmentIndex : public DefaultParamHandler
  {
  public:


    /** @brief Compact descriptor of a peptide instance held by the FragmentIndex.
     *
     * Field semantics and how they relate to the braced initializer lists used in tests {a, b, {c, d}, e}:
     *  - protein_idx .......... 'a' Index into the FASTA entries vector passed to build(); identifies the source protein.
     *  - mod_bitmask_ ......... 'b' Bitmask encoding which variable modification slots are active.
     *                             Each bit corresponds to a (position, mod_type) pair found by scanning
     *                             the sequence left-to-right against the variable modification config.
     *                             0 = unmodified (or fixed-only). Supports up to 32 variable mod slots.
     *  - sequence_ ............ '{c, d}' 0-based start offset and length (in residues) of the peptide subsequence within the protein.
     *                             Note: length (d) is used like std::string::substr(start, length).
     *  - precursor_mz_ ........ 'e' Mono-isotopic m/z at charge 1 (M+H)+; used for ordering/slicing in the index.
     *                             Many tests use a dummy value here since only ordering invariants are asserted.
     */
    struct Peptide {

      /// Leaves the members uninitialised: resizing a vector of peptides then writes nothing (see generatePeptides())
      Peptide() {}
      // We need a constructor in order to emplace back
      Peptide(UInt32 protein_idx, uint32_t mod_bitmask, std::pair<uint16_t , uint16_t> sequence, float precursor_mz):
          protein_idx(protein_idx),
        mod_bitmask_(mod_bitmask),
        sequence_(sequence),
        precursor_mz_(precursor_mz)
        {}

        /// {first, second} like std::pair<uint16_t, uint16_t>, and convertible from and to it, but trivially copyable
        /// (std::pair's assignment is not), as is Peptide then: sorting and copying peptides moves plain bytes. Its
        /// default constructor writes nothing either (std::pair's zeroes the members).
        struct Span
        {
          Span() = default;
          Span(std::pair<uint16_t, uint16_t> span) : first(span.first), second(span.second) {}
          operator std::pair<uint16_t, uint16_t>() const { return {first, second}; }
          bool operator==(const Span&) const = default;
          uint16_t first;
          uint16_t second;
        };

        UInt32 protein_idx;            ///< 0-based index into FASTA entries provided to build(); identifies the source protein
        uint32_t mod_bitmask_;         ///< Bitmask of active variable mod slots (0 = unmodified/fixed-only; up to 32 slots)
        Span sequence_;                ///< {start, length} within the source protein sequence (start is 0-based; length in residues)
        float precursor_mz_;           ///< Mono-isotopic m/z at charge 1 (M+H)+ of this peptide; used for sorting/filtering
    };

    /**
     * @brief Match between a query peak and an entry in the DB
     */
    struct SpectrumMatch
    {
      uint32_t num_matched_{};       ///< Number of peaks-fragment hits
      uint32_t subset_bitmask_{};    ///< Peptide-mass mode: active slots in the slot list returned by buildModSlots_ for the realized sub-peptide. 0 = unmodified. Ignored without low_memory.
      float    sigma_delta_{};       ///< Peptide-mass mode: Σ of the variable-mod deltas of subset_bitmask_. 0 without low_memory or unmodified.
      uint16_t precursor_charge_{};  ///< The precursor_charge used for the performed search
      int16_t  isotope_error_{};     ///< The isotope_error used for the performed search
      uint16_t realized_length_{};   ///< Peptide-mass mode: length of the realized sub-peptide, a prefix of the mother peptide_idx_. 0 without low_memory.
      size_t   peptide_idx_{};       ///< The idx this struct belongs to
    };


    /**
     * @brief container for SpectrumMatch. Also keeps count of total number of candidates and total number of matches.
     */
    struct SpectrumMatchesTopN
    {
      std::vector<SpectrumMatch> hits_;     ///< The preliminary candidates

      UInt32 match_floor = 0; ///< Safe lower bound from a full global shortlist, inclusive of ties.
      SpectrumMatchesTopN() = default;

      void clear()
      {
        match_floor = 0;
        hits_.clear();
      }
    };

    /// The mass tolerances of a query, in the units of the parameters. Searches that share an index can query it with
    /// different ones at the same time, e.g. each with those calibrated for its spectra.
    struct Tolerances
    {
      double precursor_lower; ///< precursor:mass_tolerance_lower
      double precursor_upper; ///< precursor:mass_tolerance_upper
      float fragment;         ///< fragment:mass_tolerance
    };
    /// Those of the parameters
    Tolerances getTolerances() const { return {precursor_mass_tolerance_lower_, precursor_mass_tolerance_upper_, fragment_mz_tolerance_}; }

    /**
     * @brief Default constructor.
     *
     * Initializes an empty FragmentIndex. Call build() before using any query
     * functions. After clear(), the index returns to this unbuilt state.
     *
     * Thread-safety: constructing the object is thread-safe as long as the instance
     * is not shared across threads before initialization completes.
     */
    FragmentIndex();

    /**
     * @brief Default destructor.
     *
     * Releases owned memory. If the index was built, all internal buffers and
     * fragment buckets are freed. No exceptions are thrown.
     */
    ~FragmentIndex() override = default;

    /**
     * @brief Copy and move operations.
     *
     * Declared explicitly because the user-declared destructor above suppresses the implicit move
     * operations: without them, every move of a FragmentIndex (and of a VerSEAlgorithm::SearchContext
     * that holds one) copies the whole index.
     */
    FragmentIndex(const FragmentIndex&) = default;
    FragmentIndex& operator=(const FragmentIndex&) = default;
    FragmentIndex(FragmentIndex&&) = default;
    FragmentIndex& operator=(FragmentIndex&&) = default;

    /**
     * @brief Indicates whether the fragment index has been built.
     *
     * @return true if build() has completed successfully and the index is ready
     *         for queries; false otherwise (e.g., after construction or after clear()).
     *
     * Thread-safety: read-only and can be called concurrently with other
     * read-only methods. Must not race with build()/clear() on the same instance.
     */
    bool isBuild() const;

    /**
     * @brief Returns a reference to the internal peptide container.
     *
     * Provides read-only access to all peptides currently held by the index,
     * typically populated during build().
     * With peptide:deduplicate=true, fragment-index entries retain one representative
     * protein coordinate per exact peptidoform, not every protein occurrence
     * (getProteinOccurrences() lists them all).
     *
     * @return const reference to the internal std::vector of Peptide.
     *
     * Preconditions: The vector may be empty if build() has not been called yet.
     * Thread-safety: read-only view; safe to access concurrently as long as no
     * thread mutates the index (e.g., build()/clear()).
     */
    const std::vector<Peptide>& getPeptides() const;

    /**
     * @brief A protein occurrence of an indexed peptidoform that peptide:deduplicate removed from the index.
     *
     * The removed entry had the same peptidoform (reconstructModifiedSequence(...).toString()) as the kept entry
     * getPeptides()[peptide_idx], hence the same length; it started at @p start in protein @p protein_idx.
     */
    struct RemovedOccurrence
    {
      UInt32 peptide_idx;   ///< index into getPeptides() of the kept entry of the same peptidoform
      UInt32 protein_idx;   ///< protein of the removed entry (index into the FASTA entries passed to build())
      uint16_t start;       ///< 0-based start of the removed entry in that protein
    };

    /**
     * @brief The protein occurrences that peptide:deduplicate removed, ordered by RemovedOccurrence::peptide_idx and,
     * for one kept entry, in the order of the entries before deduplication (sortPeptides_() order).
     *
     * A kept entry's protein occurrences are its own coordinate plus its removed occurrences, so a caller can map
     * the indexed peptides to proteins without searching the database again. Empty without deduplication (and for
     * peptide-mass indices, which are not deduplicated); released by clear(). In chunked searches every chunk has its own
     * index, and a peptidoform that occurs in several chunks is listed in each of them. A copy, with the occurrences of
     * the repeated spans (which generatePeptides() gave no entries).
     */
    std::vector<RemovedOccurrence> getRemovedOccurrences() const;

    /**
     * @brief Whether getProteinOccurrences() lists every span of the digest that has the residues of an index peptide.
     *
     * build() gives every span of its digest one entry per combination of variable modification slots
     * (mod_bitmask_). If the slots and masses of a span depend on its residues only, every span with the residues of
     * an entry holds an entry with the same mod_bitmask_ and the same precursor_mz_ (the masses are added in the same
     * order), i.e. one in the same run of equal precursor_mz_. That holds unless the index is in peptide-mass mode (its
     * entries are mother peptides) or a protein-terminal modification is configured (its sites depend on where a span
     * lies in its protein).
     *
     * @param[in] fasta_entries The FASTA entries the index was built from (checked: their number and lengths).
     * @return false before build(), after clear(), in the cases above and for other FASTA entries.
     */
    bool hasProteinOccurrences(std::span<const FASTAFile::FASTAEntry> fasta_entries) const;

    /**
     * @brief Whether the index was built from @p fasta_entries in peptide mode: every entry of getPeptides() is a span
     * {protein_idx, sequence_} of these entries with the residues of its peptide (hasProteinOccurrences() without the
     * condition on protein-terminal modifications).
     *
     * @param[in] fasta_entries The FASTA entries the index was built from (checked: their number and lengths only, not
     *            their residues).
     * @return false before build(), after clear(), in peptide-mass mode and for FASTA entries of another number or
     *         other lengths.
     */
    bool isBuiltFrom(std::span<const FASTAFile::FASTAEntry> fasta_entries) const;

    /**
     * @brief Appends the protein occurrences {protein index, start} of the residues of getPeptides()[@p peptide_idx].
     *
     * These are the spans of the digest of build() with the same residues, including those of the entries that
     * peptide:deduplicate removed from getPeptides() (getRemovedOccurrences()); each span once, in no particular order. They are complete only
     * if hasProteinOccurrences(). Spans the digest did not produce (with ambiguous residues, outside of enzymatic
     * cleavage sites, ...) are not listed.
     *
     * With peptide:deduplicate, the other entries of getPeptides() are not looked at: if hasProteinOccurrences(), an
     * entry with the same residues, modification slots and mass would be the same peptidoform, of which build() kept
     * this entry only. Without hasProteinOccurrences() (a protein-terminal modification) such an entry can be another
     * peptidoform, and its span is then not listed here (without peptide:deduplicate it is).
     *
     * @param[in] peptide_idx Index into getPeptides()
     * @param[in] fasta_entries The FASTA entries the index was built from
     * @param[out] occurrences Receives the occurrences (appended)
     *
     * Thread-safety: read-only; may be called concurrently.
     */
    void getProteinOccurrences(Size peptide_idx, std::span<const FASTAFile::FASTAEntry> fasta_entries,
                               std::vector<std::pair<UInt32, UInt32>>& occurrences) const;

    /// Number of theoretical fragments stored in the index (0 before build()), including the c and
    /// z+1 ions of ions:electron_ions. In peptide-mass mode: the number of prefix masses (one per unmodified sub-peptide),
    /// whether they are held as Fragment or in the packed form (entry_words_).
    Size getNumFragments() const noexcept { return fi_fragments_.size() + electron_fragments_.size() + entry_words_.size(); }

    /// If build() left out the fragments (isWithoutFragments()): the fragments of the fragment index the GPU built of the
    /// peptides, once the device is set up (by build()). Else 0.
    Size getNumGPUFragments() const;

#ifdef DEBUG_FRAGMENT_INDEX
    /**
     * @brief Manually adds a peptide to the internal peptide list (debug builds only).
     *
     * Allows injecting a custom peptide sequence into the index prior to building,
     * e.g., for targeted testing. This function modifies the internal state and
     * must be used with care.
     *
     * @param[in,out] peptide AASequence of the peptide to add. The sequence may be modified
     *                internally (e.g., normalization/annotation steps).
     * @param[in] source_idx Index of the originating FASTA entry (or synthetic source)
     *                   to maintain provenance in downstream processing.
     *
     * Preconditions:
     *  - Must be called after peptides have been generated (e.g., generatePeptides())
     *    and before build(). Calling it after build() leads to undefined behavior.
     *
     * Thread-safety:
     *  - Not thread-safe. Do not call concurrently with build(), clear(), or any
     *    read operations. Restrict usage to single-threaded setup in debug builds.
     *
     * Exceptions:
     *  - Strong exception guarantee: either the peptide is added or the index remains unchanged.
     */
    void addSpecialPeptide(AASequence& peptide, Size source_idx);
#endif

    /** @brief Given a set of Fasta files, builds the Fragment Index datastructure (FID). First all fragments are sorted
     * by their own mass. Next they are placed in buckets. The min-fragment mass is stored for each bucket, whereupon
     * the fragments are sorted within the buckets by their originating precursor mass.
     * Replaces any previously built index; a failed build leaves isBuild() false.
     *
     * @param[in] fasta_entries The FASTA entries used to build the index.
     * @exception Exception::InvalidParameter if parameter gpu is 'always' and no GPU device has the free memory to search
     *            the peptides without their fragments, or the device fails to take them
     */
    void build(std::span<const FASTAFile::FASTAEntry> fasta_entries);

    /// The same for proteins listed in the call (not a view of them)
    void build(std::initializer_list<FASTAFile::FASTAEntry> fasta_entries) { build(std::span(fasta_entries.begin(), fasta_entries.size())); }

    /** @brief Builds the index like build(fasta_entries), but only with the peptides that the spectra to be searched can reach.
     *
     * Once the peptides are generated and sorted, @p searched_spectra is called with their number (to judge whether waiting
     * for spectra that are still being read pays off); it may block. If it returns spectra, every peptide whose precursor mass
     * lies in none of their precursor windows (each charge and isotope error querySpectrum() tries, widened by a margin) is
     * removed before the fragments are generated (after peptide:deduplicate has chosen the kept entry of every peptidoform
     * among all of its entries). The others keep their order, so querySpectrum() returns the same candidates for these
     * spectra as with the full index, from an index that is built faster and takes less memory. Search the index only with
     * these spectra and the current parameters.
     * In peptide-mass mode the mothers all stay (the index entries refer to them) and the prefix entries that
     * querySpectrumPeptideMasses_() looks up for none of the spectra (no charge, isotope error and modification shift of any
     * of them) are not generated instead; the others keep their order.
     * The full index is built if @p searched_spectra is empty or returns nullptr, and in open search mode.
     * If queries will pass wider precursor tolerances than the parameters (querySpectrum()), or search precursors moved
     * within some window, @p reach gives the windows that hold them all. Only the restriction uses it: whether the search
     * is open, and with it where the index is built and searched (parameter gpu), depends on the parameters alone.
     *
     * @param[in] fasta_entries The FASTA entries used to build the index.
     * @param[in] searched_spectra Called with the number of peptides; returns the spectra the index will be searched with, or nullptr.
     * @param[in] reach The precursor tolerances of the windows the peptides are kept in (nullptr: getTolerances())
     */
    void build(std::span<const FASTAFile::FASTAEntry> fasta_entries,
               const std::function<const MSExperiment*(Size)>& searched_spectra, const Tolerances* reach = nullptr);

    /// The most fragments that indexFragmentsOnHost() would index beside the device; 0 if the host is not to have an index:
    /// no device searches (isWithoutFragments()), one holds a fragment index, 'gpu' is not 'auto', or abandonHost() was
    /// called. Whether a device could hold one does not matter.
    Size hostFragmentsBeside() const;

    /**
      @brief Indexes the fragments on the host as well, beside a device that searches the peptides without a fragment index
      (nothing if hostFragmentsBeside() is 0 or hostBegun())

      querySpectrum() takes its hits from that index once it is ready (hostReady()): the cores of a caller can then search
      spectra while the device searches others (Shared). Meanwhile other threads may query the index: the peptides are only
      read. If the build is given up (abandonHost(), @p fits) or throws, what it holds is freed and the device searches alone.

      @param[in] fasta_entries The entries the index was built from
      @param[in] fits Asked with the number of fragments, once they are counted, whether the memory holds them
    */
    void indexFragmentsOnHost(std::span<const FASTAFile::FASTAEntry> fasta_entries, const std::function<bool(Size)>& fits);

  protected:
    friend class VerSEAlgorithm;
    /// Temporary, process-local partitions of the closed-search peptide index.
    struct MassBins
    {
      std::string directory;
      std::vector<Size> counts;
      float width = 64;
      bool compact = false;
      bool scheduled = false;
      Size bin(float mass) const { return static_cast<Size>(std::max(0.0f, mass) / width); }
      std::string path(Size i) const { return directory + "/peptides-" + std::to_string(i); }
    };

    /// Validate mass-routing constraints before reading the spectra.
    void validatePartition(std::span<const FASTAFile::FASTAEntry> db, Size batch, float width);
    /// Generate globally owned peptide variants and spool them by precursor mass.
    void partition(std::span<const FASTAFile::FASTAEntry> db, Size batch, MassBins& bins);
    /// Return all mass bins intersected by the configured precursor hypotheses.
    std::vector<Size> routes(const MSSpectrum& spectrum, const MassBins& bins) const;
    /// Build a fragment index over a single partition with full database coordinates.
    void buildBin(std::span<const FASTAFile::FASTAEntry> db, const MassBins& bins, Size bin);

    /// The peptides of an index that is built again later (of a part of a database: VerSEAlgorithm::DatabaseParts_)
    struct KeptPeptides
    {
      std::vector<Peptide> peptides; ///< in the order of the index, each peptidoform once (empty: none)
      size_t fragment_bound = 0;     ///< of the peptides before the deduplication: build() decides by it where the index is searched
    };
    /// clear(), but hands the peptides over (none in peptide-mass mode, or without an index)
    KeptPeptides keepPeptides();
    /// build(@p db) for a part of a database: the occurrences that peptide:deduplicate removes are not recorded (hasProteinOccurrences()
    /// is false), which saves their memory
    void buildPart(std::span<const FASTAFile::FASTAEntry> db);
    /// The peptides of buildPart(@p db) alone (not in peptide-mass mode), for buildAgain() of another index whose device searches
    /// meanwhile: this one asks for no device. An enumeration exceeding @p max_peptides declines and returns no peptides.
    KeptPeptides partPeptides(std::span<const FASTAFile::FASTAEntry> db, size_t max_peptides = std::numeric_limits<size_t>::max());
    /// The index that build(@p db) gives, from the peptides @p kept of an earlier one of the same proteins and parameters (only
    /// ions:electron_ions may differ), which are neither generated nor sorted again. The occurrences that peptide:deduplicate
    /// removed are not known: hasProteinOccurrences() is false.
    void buildAgain(std::span<const FASTAFile::FASTAEntry> db, KeptPeptides&& kept);

  public:
    /** @brief Delete fragment index. Sets is_build=false*/
    void clear();


    /** Return the [begin_idx, end_idx) peptide index range such that
     * `fi_peptides_[i].precursor_mz_ ∈ [precursor_mass + window.first, precursor_mass + window.second]`
     * for all i in the returned range.
     *
     * @param[in] precursor_mass The mono-charged precursor mass (M+H).
     * @param[in] window Signed absolute offsets around the precursor mass. By convention
     *                   `window.first` is <= 0 and `window.second` is >= 0 (produced by
     *                   `computeMassWindow_`). A reversed window trivially returns an empty
     *                   range; no diagnostic is emitted. No hidden tolerance is added.
     * @return [begin_idx, end_idx) half-open index range into `fi_peptides_`.
     */
    std::pair<size_t, size_t> getPeptidesInMassWindow(float precursor_mass,
                                                      const std::pair<float, float>& window) const;

    /// Shared auto-detection: open-search iff max(lower, upper) > threshold (1000 ppm or 1 Da).
    /// Strict `>`: exactly 1000 ppm stays closed.
    /// This is the single source of truth for the open-search auto-detection rule and is
    /// reused by VerSEAlgorithm and the TOPP tool.
    static bool isOpenSearchMode(double lower_magnitude,
                                 double upper_magnitude,
                                 bool unit_ppm) noexcept
    {
      const double threshold = unit_ppm ? 1000.0 : 1.0;
      return std::max(lower_magnitude, upper_magnitude) > threshold;
    }

    /**
     * @brief Sets the restrictions of the search parameters that FragmentIndex and VerSEAlgorithm share, and the
     * description of peptide:motif, on the entries of @p param that exist.
     *
     * Each charge and isotope error of a spectrum is a separate query, and the variable modifications of a peptide
     * are enumerated as all combinations of at most modifications:variable_max_per_peptide of them, so these are
     * bounded: precursor:min_charge/max_charge [1, 20], precursor:isotope_error_min/max [-5, 5], fragment:max_charge
     * [1, 10], modifications:variable_max_per_peptide [0, 5], fragment:min_matched_ions [0, 1000], report:top_hits
     * [1, 100]; scoring:max_candidates_per_spectrum at least 1; the other counts, masses and m/z at least 0.
     *
     * @param[in,out] param Defaults of FragmentIndex or VerSEAlgorithm
     */
    static void restrictSearchParameters(Param& param);

    /**
     * @brief Checks that a class which passes its own parameters on to a FragmentIndex (e.g. VerSEAlgorithm) defines
     * every FragmentIndex parameter in the same way.
     *
     * Such a class defines the parameters it shares with the FragmentIndex itself, under the same names (it reads most
     * of them, too), and passes its values on (see Param::updateExisting()). A FragmentIndex parameter that the class
     * lacks or defines differently would be set to the FragmentIndex default without notice, e.g. after a parameter
     * was renamed in one of the two classes. Call this on the defaults of the class, once its parameters are defined
     * (after restrictSearchParameters()): it depends on the code only, so a test that constructs the class finds
     * every mismatch.
     *
     * Every FragmentIndex parameter except those in @p not_shared must exist in @p defaults with the same value type,
     * the same valid strings (in any order) and the same bounds. Every name in @p not_shared must be a FragmentIndex
     * parameter (so that the list does not outlive a parameter that was renamed or removed).
     *
     * @param[in] defaults Defaults of the class
     * @param[in] not_shared FragmentIndex parameters that the class sets itself when it passes its parameters on
     *                       (e.g. VerSEAlgorithm's own 'decoys', which differs from the FragmentIndex one)
     * @throws Exception::IllegalArgument naming every parameter that does not match
     */
    static void checkSharedParameters(const Param& defaults, const std::vector<std::string>& not_shared);

    /**
     * @brief Rejects search parameters whose combination searches nothing or cannot be searched.
     *
     * The single values are checked against the restrictions of the parameters (Param::checkDefaults()); this checks
     * how they combine: precursor:min_charge <= precursor:max_charge, precursor:isotope_error_min <=
     * precursor:isotope_error_max, peptide:min_size <= peptide:max_size (unless max_size is 0, i.e. unlimited),
     * peptide:min_mass <= peptide:max_mass, fragment:min_mz <= fragment:max_mz, a finite precursor window of positive
     * width (precursor:mass_tolerance_lower + precursor:mass_tolerance_upper > 0), and that peptide:motif is a valid
     * regular expression. Parameters that @p param does not hold are not checked.
     *
     * @param[in] param Parameters of FragmentIndex or VerSEAlgorithm
     * @param[in] name_prefix Prepended to the parameter names in the messages: the prefix under which the user sets
     *                        them (e.g. 'Search:' in the VerSE tool)
     * @throws Exception::InvalidParameter naming the parameters that do not fit
     */
    static void checkSearchParameters(const Param& param, const std::string& name_prefix = "");

    /**
     * @brief The precursor charges a spectrum is searched with.
     *
     * Those of [@p min_charge, @p max_charge] if @p precursor has no charge (0 or negative), otherwise its charge if it
     * lies in the range, and none if not: the range bounds the charges of the reported PSMs. With
     * @p search_outside_range (precursor:recorded_charge_outside_range 'search'), a recorded charge outside of the range
     * is searched as well (as OpenMS 3.5 and ProSE int15 did).
     *
     * @param[in] precursor The precursor of the spectrum
     * @param[in] min_charge precursor:min_charge
     * @param[in] max_charge precursor:max_charge
     * @param[out] charges The charges, ascending (cleared first)
     * @param[in] search_outside_range Search a recorded charge outside of the range, too
     */
    static void precursorCharges(const Precursor& precursor, int min_charge, int max_charge, std::vector<uint16_t>& charges,
                                 bool search_outside_range = false);

    /**
     * @brief Rejects fixed terminal modifications that the index cannot restrict to the peptides they apply to.
     *
     * A fixed terminal modification adds one N- or C-terminal mass to every peptide of the index. A protein-terminal
     * fixed modification (e.g. 'Acetyl (Protein N-term)') or a residue-specific terminal one (e.g.
     * 'Gln->pyro-Glu (N-term Q)') applies to some peptides only, and a terminus carries one modification. As variable
     * modifications (modifications:variable) they are applied to the eligible peptides only.
     *
     * @param[in] fixed_modifications Names of the fixed modifications (as in modifications:fixed)
     * @param[in] name_prefix Prepended to the parameter names in the messages (see checkSearchParameters())
     * @throws Exception::InvalidParameter for a protein-terminal or residue-specific terminal fixed modification, or
     *         for a second fixed modification on the same terminus
     */
    static void checkFixedModifications(const StringList& fixed_modifications, const std::string& name_prefix = "");

    /**
     * @brief Variable terminal modifications that a fixed terminal modification excludes.
     *
     * A terminus carries one modification. A variable peptide- or protein-terminal modification (e.g. 'Acetyl
     * (Protein N-term)') is therefore not searched where a fixed one (e.g. 'TMT6plex (N-term)') sits on that terminus.
     * This also applies to terminal modifications with a residue preference (e.g. 'Gln->pyro-Glu (N-term Q)'), which
     * AASequence stores on the terminus as well.
     *
     * @param[in] fixed_modifications Names of the fixed modifications (as in modifications:fixed)
     * @param[in] variable_modifications Names of the variable modifications (as in modifications:variable)
     * @return Full ids of the variable terminal modifications that the index does not apply, in the given order
     */
    static StringList shadowedVariableTerminalModifications(const StringList& fixed_modifications,
                                                            const StringList& variable_modifications);

    /**
     * @brief Variable residue modifications that a fixed modification of the same residue excludes.
     *
     * A residue carries one modification. A variable modification of a residue anywhere in the peptide (e.g.
     * 'Glutathione (C)', or 'Carbamidomethyl (C)' configured as fixed and variable) is therefore not searched where a
     * fixed one (e.g. 'Carbamidomethyl (C)') sits, as in ModifiedPeptideGenerator. Terminal modifications with a
     * residue preference (e.g. 'Ammonia-loss (N-term C)') sit on the terminus and are searched next to it.
     *
     * @param[in] fixed_modifications Names of the fixed modifications (as in modifications:fixed)
     * @param[in] variable_modifications Names of the variable modifications (as in modifications:variable)
     * @return Full ids of the variable residue modifications that the index does not apply, in the given order
     */
    static StringList shadowedVariableResidueModifications(const StringList& fixed_modifications,
                                                           const StringList& variable_modifications);

    /// @name Peptide-mass mode (low_memory)
    ///
    /// When the index is built in peptide-mass mode (@ref isPeptideMassMode), a @ref Peptide entry
    /// represents a *mother peptide*: the longest peptide (at most peptide:max_size residues)
    /// that starts at a position of a protein. Every sub-peptide of the non-specific digest is a
    /// prefix of the mother at its start, so the mothers hold the digest in one entry per protein
    /// position instead of one per (start, length, variable modifications) as the fragment index.
    /// @c mod_bitmask_ of a mother is 0, @c precursor_mz_ its own (M+H)+.
    ///
    /// The index holds no fragments of the mothers. Instead, its entries are the (M+H)+ of every
    /// unmodified prefix of a mother with a length in [peptide:min_size, peptide:max_size], sorted
    /// by mass. A query looks up the prefixes whose mass, shifted by any sum of variable
    /// modification deltas, lies in a precursor window, generates the fragments of each such
    /// peptidoform as the fragment index would (same ion series, fragment:min_ion_index and m/z
    /// range) and counts the peaks they match. The candidates and their numbers of matched
    /// fragments are therefore those of the fragment index, which needs far more memory for a
    /// non-specific digest. Only which of equally ranked candidates of one protein survive the cut to
    /// scoring:max_candidates_per_spectrum can differ (see querySpectrumPeptideMasses_()).

    /// @return true if the index was built in peptide-mass mode, i.e. with low_memory and
    /// peptide:enzyme_specificity none (low_memory is ignored for specific and semi-specific searches).
    bool isPeptideMassMode() const noexcept { return is_peptide_mass_mode_; }


    /**
     * A match between a single query peak and a database fragment
     */
    struct Hit
    {
      Hit(UInt32 peptide_idx, float fragment_mz) :
        peptide_idx(peptide_idx),
        fragment_mz(fragment_mz)
      {}
      UInt32 peptide_idx; // index in database
      float fragment_mz;
    };

    /**@brief Queries one peak (against the ion series of the ions:add_*_ions parameters, not the
     * c and z+1 ions of ions:electron_ions)
     * @param[in] peak The queried peak
     * @param[in] peptide_idx_range The range of precursors/peptides the peptide could potentially belongs to
     * @param[in] peak_charge The charge of the peak. Is used to calculate the mass from the mz
     * @return a vector of Hits(matching peptide_idx_range and matching fragment_mz_) containing the idx of the hitted peptide and the mass of the hit
     * @throw Exception::MissingInformation if the index holds no fragments on the host: isPeptideMassMode(), or
     *        isWithoutFragments() before indexFragmentsOnHost()
     */
    std::vector<Hit> query(const Peak1D& peak,
                           const std::pair<size_t,size_t>& peptide_idx_range,
                           uint16_t peak_charge);

    /**
     * @brief: queries one complete experimental spectra against the Database. Loops over all precursor charges
     * Starts at min_precursor_charge and iteratively goes to max_precursor_charge. We query all peaks multiple times with all the
     * different precursor charges and corresponding precursor masses. Returns no matches in peptide-mass mode or where build()
     * left the fragments to the GPU ('gpu'), which need the FASTA entries (see the overload that takes them).
     * @param[in] spectrum experimental spectrum
     * @param[out] sms The n best Spectrum matches
     */
    void querySpectrum(const MSSpectrum& spectrum,
                       SpectrumMatchesTopN& sms);

    /**
     * @brief Query a spectrum against the fragment index with FASTA context.
     *
     * Required in peptide-mass mode: the FASTA is needed to realize the sub-peptides of the mothers. The caller must pass
     * the entries passed to build(), in the same order: the index holds only prefix masses and reads the residues,
     * termini and modification sites of the candidates from @p fasta_entries. Only a different number of entries is
     * detected (no matches are returned then); different entries of the same number give candidates that do not
     * belong to the index. Required as well where build() left the fragments to the GPU ('gpu'): the CPU then generates those of
     * the peptides in the precursor window. The fragment-index path ignores the @p fasta_entries argument.
     *
     * @param[in]  spectrum      Experimental spectrum with a single precursor.
     * @param[in]  fasta_entries The FASTA entries passed to build(), in the same order.
     * @param[out] sms           Accumulated candidate matches.
     */
    void querySpectrum(const MSSpectrum& spectrum,
                       std::span<const FASTAFile::FASTAEntry> fasta_entries,
                       SpectrumMatchesTopN& sms);

    /**
     * @brief Query a spectrum, optionally also against the c and z+1 ions of ions:electron_ions.
     *
     * As querySpectrum(spectrum, fasta_entries, sms). Candidates are ranked by their number of
     * matched fragments before scoring:max_candidates_per_spectrum cuts them. With
     * @p with_electron_ions, matches to the c and z+1 ions indexed by ions:electron_ions count as
     * well, as if the ion series above held them; without, the candidates are those of an index
     * without these ions. Use it for electron-activated spectra, so that the c and z+1 ions do not
     * change the candidates of other spectra.
     *
     * @param[in]  spectrum           Experimental spectrum with a single precursor.
     * @param[in]  fasta_entries      The FASTA database passed to build().
     * @param[out] sms                Accumulated candidate matches.
     * @param[in]  with_electron_ions Also match the c and z+1 ions of ions:electron_ions.
     * @param[in]  tolerances         Those of this query (nullptr: getTolerances()); whether the search is open depends on the parameters alone
     */
    void querySpectrum(const MSSpectrum& spectrum,
                       std::span<const FASTAFile::FASTAEntry> fasta_entries,
                       SpectrumMatchesTopN& sms,
                       bool with_electron_ions,
                       const Tolerances* tolerances = nullptr);

    /// Lets querySpectraOnGPU() score the candidates on the device as well (CUDA), so that the caller has to score
    /// only those that can be among the best. For VerSEAlgorithm: the type of @p model is defined in a private header.
    struct CandidateScoring
    {
      const MSExperiment* spectra = nullptr;                    ///< the scored spectra, aligned with the queried ones
      std::shared_ptr<const Internal::GPU::ScoreModel> model;   ///< (source/ANALYSIS/ID/GPU/CandidateScorer.h)
      /// The scores of all candidates of a spectrum
      struct Pool
      {
        double sum = 0.0, sumsq = 0.0; ///< that differ from the caller's in the last digits, but give the same float z-scores
        UInt32 count = 0;
      };
      std::vector<Pool> pools; ///< [out] of the spectra with SCORED in @p done
      static constexpr char SCORED = 2;
      /// The score of a candidate (NaN: only the caller tells) and its matched ions
      struct Score
      {
        double score;
        UInt32 ions;
      };
      bool every = false; ///< for a part of the database: give all candidates (no spectrum is SCORED) and their scores (ChunkMerger::merge())
      std::vector<std::vector<Score>> scores; ///< [out] with @p every, per spectrum: one for each of its hits, or none
    };

    /// Lets the cores of the caller search spectra of a query of querySpectraOnGPU() as well, once hostReady(): the device
    /// takes its batches from the front of the spectra, the threads of the cores blocks of 64 from the end of @p order,
    /// while the thread of the query stages a batch and whenever it would wait for the device. Each spectrum is taken
    /// once, by the side that changes its entry of taken first.
    struct OPENMS_DLLAPI Shared
    {
      enum : uint8_t { FREE, DEVICE, CORES };
      /// @p order: the spectra, the heaviest last. @p team: runs the work it is given on the calling thread, while the
      /// other OpenMP threads of that thread search the spectra they get from block() and claim() with querySpectrum(),
      /// and returns when the work has ended; without work, the calling thread searches a block instead.
      Shared(const std::vector<SignedSize>& order, std::function<void(const std::function<void()>&)> team);
      /// The cores search: beside @p work of the calling thread (which is run in any case), or while it searches a block
      /// itself. False if they took no spectrum (without work: none is left for them).
      bool cores(const std::function<void()>& work = {});
      /// For a thread of the cores: the positions [first, last) of the order that it looks at next, up to 64 from the heavy
      /// end of those not given out yet (none: first == last)
      void block(SignedSize& first, SignedSize& last);
      /// Whether the cores take the spectrum at @p position of the order: the calling thread searches it then
      bool claim(SignedSize position);
      std::unique_ptr<std::atomic<uint8_t>[]> taken; ///< per spectrum; the spectra the device left to the caller stay DEVICE
    private:
      const std::vector<SignedSize>& order_;
      std::function<void(const std::function<void()>&)> team_;
      std::atomic<SignedSize> left_;  ///< the positions of order_ before this one are not given to a thread yet
      std::atomic<Size> claimed_ {0}; ///< spectra the cores took
      bool dry_ = false;              ///< the cores took nothing when no block was left: they are not asked again
    };

    /**
     * @brief Queries many spectra on the GPU (CUDA or Metal), if that pays off: in an open search, or if isWithoutFragments().
     *
     * For every spectrum it handles, @p sms receives exactly the hits of querySpectrum() and @p done is set to 1. The caller
     * searches the others with querySpectrum(): all of them without a GPU backend (WITH_CUDA or WITH_METAL), without a device with the memory (a warning
     * is logged if there are devices), in other closed searches or in peptide-mass mode (nothing is done then), those that
     * @p with_electron_ions marks in an open search, and those of a batch the device fails twice (a warning is logged; after
     * three such batches in a row, the device is given up for this and every later query). Without fragments, the query that
     * finds every device given up indexes them on the host before it returns, unless the memory does not hold them
     * (replanIfGPULost()): querySpectrum() takes its hits from that index from then on. The index is kept on the device
     * until clear() or the next build().
     *
     * @param[in]  spectra             Experimental spectra
     * @param[in]  fasta_entries       The entries the index was built from
     * @param[in]  with_electron_ions  Per spectrum: it is also matched against the ions of ions:electron_ions
     * @param[out] sms                 Candidates, one entry per spectrum
     * @param[out] done                Per spectrum: 1 if its candidates are in @p sms, CandidateScoring::SCORED if only the
     *                                 best of them are, ties included, and @p scoring has the pool of all of them
     * @param[in]  batch_done          If set: called with [begin, end) once the spectra in it are final in @p sms and
     *                                 @p done (the batches of the query: consecutive ranges from 0), while the device
     *                                 counts the next batches. On this thread, between the batches it prepares from
     *                                 @p spectra and @p with_electron_ions. The function may work
     *                                 on these spectra (only on them), and must not change @p spectra or
     *                                 @p with_electron_ions; the caller searches those not done after the query. Not called
     *                                 for the spectra after the device is given up, nor by every path. Called first, on
     *                                 this thread, with the empty range [0, 0) once the query has its first batch on a
     *                                 device, which the queries of other threads may hold until then (a caller may start
     *                                 other work then). An open search makes that call alone.
     * @param[in,out] scoring          If set: the candidates are scored on the device where it can
     * @param[in]  tolerances          Those of this query (nullptr: getTolerances()); not used in an open search
     * @param[in,out] shared           If set (without fragments only): the cores search spectra of the query as well. The
     *                                 caller searches the spectra that are neither done nor CORES after the query.
     * @param[out] empty_on_host       If set: handled spectra whose empty precursor ranges required no device submission
     * @return Number of spectra handled
     * @exception Exception::InvalidParameter if parameter gpu is 'always' and no GPU device has the free memory for the
     *            index of an open search, or the peptides of a search without fragments cannot be put on one
     * @exception GPUMemoryTaken after replanIfGPULost(), if every device was given up and the host does not hold the index
     */
    Size querySpectraOnGPU(const MSExperiment& spectra, std::span<const FASTAFile::FASTAEntry> fasta_entries,
                           const std::vector<char>& with_electron_ions, std::vector<SpectrumMatchesTopN>& sms, std::vector<char>& done,
                           const std::function<void(Size, Size)>& batch_done, CandidateScoring* scoring,
                           const Tolerances* tolerances, Shared* shared, Size* empty_on_host);

    /// Same query without the optional host-only count. Preserve the existing exported entry point.
    Size querySpectraOnGPU(const MSExperiment& spectra, std::span<const FASTAFile::FASTAEntry> fasta_entries,
                           const std::vector<char>& with_electron_ions, std::vector<SpectrumMatchesTopN>& sms, std::vector<char>& done,
                           const std::function<void(Size, Size)>& batch_done = {}, CandidateScoring* scoring = nullptr,
                           const Tolerances* tolerances = nullptr, Shared* shared = nullptr);

    /// Where the last build() decided that the index is searched, with the reason, for the log
    const std::string& plan() const noexcept { return plan_; }

    /// Whether build() left out the fragments (parameter gpu): the candidates' fragments are then generated for every
    /// query, on the device by querySpectraOnGPU(), or by querySpectrum(), which is slow and needs the FASTA entries. The hits
    /// are the same. query() throws.
    bool isWithoutFragments() const noexcept { return without_fragments_; }

    /// Whether querySpectraOnGPU() may search on a device with this index. False without a GPU backend, for an index that
    /// build() made for the CPU, without a device, and once every device was given up and the host has the fragments in its place.
    bool searchesOnGPU() const;

    /// Whether the fragments are indexed on the host as well, beside a device that searches the peptides without a fragment
    /// index, or in place of the devices given up (indexFragmentsOnHost(); isWithoutFragments() stays true): querySpectrum()
    /// then takes its hits from that index.
    bool hostReady() const noexcept { return host_ready_.on; }

    /// Whether that index is being built, or ready (not if its build was given up)
    bool hostBegun() const noexcept { return host_begun_.on; }

    /// The host index beside the device is not needed (the last file has left the search), or is not to be built (the memory
    /// does not hold it): its build ends at the next portion of its passes or m/z bin of its sort, and frees what it holds,
    /// and none begins until the next build(). Any thread; an index that is ready stays.
    void abandonHost() noexcept { abandon_host_.on = true; }

    /// Whether OpenMS was built with a GPU backend (WITH_CUDA or WITH_METAL)
    static bool hasGPUBackend() noexcept;

    /// The GPU devices of this machine that the backend sees, whether they can search or not (0 without a backend)
    static int numGPUs();

    /// Those that an open search has now (0 before its first query, and once none is left)
    int openSearchGPUs() const noexcept { return open_search_gpus_.on; }

    /// Those that a search may take together: several only if CUDA_VISIBLE_DEVICES is set, by the user
    /// or a scheduler, which gives them to this process (on a shared machine, others may need an idle device at any time); else 0
    static int numSearchGPUs();

    /// Destroys the GPU contexts of this process (nothing if it did not use the GPU). Only after the last use of the GPU, at
    /// the end of a program: a context left to the end of the process is released by the driver in the last thread of the
    /// process as that ends, together with the process's memory, which can take seconds.
    static void releaseGPUs();

    /// Starts the GPU driver on a thread of its own, for a search that will ask for the devices (nothing without a GPU backend)
    /// Open searches limit claims per search and preserve the process's device visibility.
    static void startGPUDriver(bool open_search);

    /// The GPU devices for one search, which its indexes use together (shareGPUs()): chosen once, with their contexts kept to its end.
    /// nullptr without a backend. @p only: of these devices (none given: of all)
    static std::shared_ptr<Internal::GPU::DeviceClaim> claimGPUs(std::vector<int> only = {});

    /// The devices that this process uses alone and that hold the fragment index of a closed search of this size each, if a search may take several
    /// (numSearchGPUs()); else none. (Without that index a search waits for the GPU, and is as fast with all devices on one part after the other.)
    std::vector<int> gpusFor(const VerSEResources::SearchSize& part) const;

    /// Uses the devices of @p claim, before the first use of the GPU (nullptr, or without this call: a claim of its own)
    void shareGPUs(std::shared_ptr<Internal::GPU::DeviceClaim> claim)
    {
      if (claim) gpus_ = std::move(claim);
    }

    /// The search builds an index of each part of a database: one with too few fragments for a device leaves the claimed devices to the others
    void keepGPUs() { keep_gpus_ = true; }

    /// The search stays on the CPU: destroys the GPU contexts made for it that no other search uses
    void giveBackGPUs();

    /// As giveBackGPUs(), on a thread of its own: after the last use of the devices by the only search of a process, which goes on
    /// meanwhile (0.1 s and more), with those of the search (@p of_search) and of the indices of its @p others. What is still used remains for releaseGPUs()
    void giveBackGPUsBeside(const std::shared_ptr<Internal::GPU::DeviceClaim>& of_search, const std::vector<FragmentIndex>& others);

    /**
      @brief Sets the parameters @p params and claims the GPU devices of the GPU search on a
      thread of its own, which creates their GPU contexts (about 1 s on some nodes) while the caller prepares the database for
      build(). build() waits for the thread where it needs a device; build() and querySpectraOnGPU() then take those
      claimed there, also after clear(). A build that stays on the CPU does not wait for the thread, which then gives the
      contexts up; the thread makes its first GPU call only 50 ms after it starts, and none if build() decided for the CPU
      by then. Does nothing with parameter gpu 'off', without a GPU backend, in peptide-mass mode or for an open search.

      @p one_part_by_total: databaseParts() decided from the total memory of the GPU that the database is searched in
      one part (its @p by_total, the memory in bytes that this counts on; 0: it did not). The first build() then throws GPUMemoryTaken
      if the device has less free memory, instead of indexing the fragments on the CPU, failing with 'gpu' 'always' or searching
      without a fragment index on the device.
    */
    void startGPUContext(const Param& params, size_t one_part_by_total = 0);

    /// The caller decided the parts of the database for a device and can decide them again: where the memory of the device
    /// is taken or the device is lost, and the host does not hold the fragments either, build() and querySpectraOnGPU()
    /// throw GPUMemoryTaken with 'gpu' 'auto'. Else the search goes on on the CPU: with a fragment index if the device had no
    /// room for the search, without one, which is slow, if it failed.
    /// @p split_for_gpu: the caller split the database for the device. Then build() also throws if the set-up of the device
    /// fails and the host holds the fragments.
    void replanIfGPULost(const bool split_for_gpu = false)
    {
      replan_ = true;
      replan_parts_ = split_for_gpu;
    }

    /// The first index is built (of a part of the database, or of the sample for the calibration): a set-up of the device that
    /// fails for a later one costs that part, not the search so far (ends @p split_for_gpu of replanIfGPULost())
    void keepParts() { replan_parts_ = false; }

    /// 'gpu' 'auto': this many files are searched with the index, which pay for the set-up of a device together
    /// (VerSEResources::gpuMinFragments())
    void setNumFiles(const Size files) { num_files_ = files; }

    /// build() after startGPUContext() with one_part_by_total: other processes hold so much of the GPU that its free
    /// memory does not hold the index. Nothing is indexed: the caller decides the parts of the database again, from the
    /// free memory (databaseParts() without by_total), and searches those. Also after replanIfGPULost().
    class OPENMS_DLLAPI GPUMemoryTaken : public Exception::BaseException
    {
    public:
      GPUMemoryTaken(const char* file, int line, const char* function, const std::string& message, bool device_lost = false) noexcept :
        Exception::BaseException(file, line, function, "GPUMemoryTaken", message), lost(device_lost) {}
      bool lost; ///< the device failed, rather than having too little free memory: the parts are to be decided for the CPU
    };

    /// Estimates the size of the search of the proteins [@p first, @p last) of @p db with the parameters set: digests them all, but
    /// generates the peptidoforms of a sample of the sequences only (every n-th by its hash, so that repeats count once). Not in
    /// peptide-mass mode. Replaces the index. With @p spectra, counts the candidates of a closed search of them as well (infinitely
    /// many if a precursor window is not known, or no spectrum is searched). With @p shares, how the peptides of the sample
    /// spread over the proteins (VerSEResources::largestPart()).
    VerSEResources::SearchSize estimateSize(std::span<const FASTAFile::FASTAEntry> db, Size first = 0, Size last = std::numeric_limits<Size>::max(),
                                            const MSExperiment* spectra = nullptr, VerSEResources::ProteinShares* shares = nullptr);

    /// VerSEResources::databaseParts() with the parameters set and the GPU with the most free memory (Metal, whose memory is
    /// that of the host: with the fragment index that the device builds)
    /// @param[in] largest_part The size of the search of the largest of n parts (VerSEResources::databaseParts())
    /// @param[in] memory_whole Main memory left for the index of the whole database
    /// @param[in] memory_parts Main memory left for the index of a part
    /// @param[out] index_memory VerSEResources::indexMemory() of the whole database, on the GPU if that holds it
    /// @param[out] by_total If given: a closed search that needs at most a quarter of the total memory of the largest GPU
    ///             is decided to be one part without asking for the free memory, which takes a GPU context (0.15 to 1 s),
    ///             and this is set to the memory that it counts on, with the fragment index on a device that is to have one (0: it was
    ///             not). The caller then has the free memory checked by the build (startGPUContext()). A database that is split is
    ///             always split by the free memory.
    /// @param[in] reserve Memory that parts with the fragment index of such a device leave unused (VerSEResources::databaseParts())
    /// @param[in] parts_for_index Whether to take more parts than the memory asks for, so that the device has a fragment index of
    ///            each (Metal: so that the GPU builds it; its index counts as main memory in any case)
    /// @param[out] on_gpu If given: whether a GPU would search several parts (else the CPU, or the database is not split)
    Size databaseParts(const std::function<VerSEResources::SearchSize(Size)>& largest_part, size_t memory_whole, size_t memory_parts, size_t& index_memory,
                       size_t* by_total = nullptr, size_t reserve = 0, bool parts_for_index = true, bool* on_gpu = nullptr) const;

    /// VerSEResources::coresPay() for @p threads threads, at most one per physical core, beside the GPU with the most free memory (false without a GPU)
    bool coresPay(const VerSEResources::SearchSize& part, Size threads) const;

    /// Whether an index of peptide masses (low_memory) finds the candidates of a fragment index with these parameters: not with modifications
    /// that render alike, e.g. Acetyl (N-term) and Acetyl (Protein N-term), of which peptide:deduplicate keeps other ones there
    bool lowMemoryFindsSame() const;

    /// The main memory that the index of a part of a database takes, by the size of the search of it, with the parameters set: without
    /// the fragments where a GPU has the memory for a closed search (@p on_gpu); on Metal with the fragment index that the device builds
    size_t partMemory(const VerSEResources::SearchSize& part, bool& on_gpu) const;

    /** @brief Reconstruct a fully modified AASequence from a Peptide's bitmask.
     *
     * Used for result output - only called for final hits (not in the build hot path).
     * Applies fixed modifications, then uses the bitmask to determine which variable
     * modifications are active at which positions.
     *
     * @param[in] peptide   The Peptide descriptor with mod_bitmask_
     * @param[in] fasta_entries The FASTA database used during build()
     * @return The fully modified AASequence
     */
    AASequence reconstructModifiedSequence(const Peptide& peptide,
                                           std::span<const FASTAFile::FASTAEntry> fasta_entries) const;

    /** @brief The residues and terminal modifications of reconstructModifiedSequence(), without the AASequence
     *
     * The same Residue and ResidueModification pointers as the sequence reconstructModifiedSequence() returns (its
     * operator[] and get*TerminalModification()), for scoring a candidate without allocating its sequence.
     *
     * @param[in] peptide   The Peptide descriptor with mod_bitmask_
     * @param[in] fasta_entries The FASTA database used during build()
     * @param[out] residues The residues of the modified sequence (replaced)
     * @param[out] n_term_mod The N-terminal modification (nullptr if none)
     * @param[out] c_term_mod The C-terminal modification (nullptr if none)
     * @return false (outputs unspecified) where reconstructModifiedSequence() would parse the sequence or look up a
     *         modified residue in ResidueDB; reconstructModifiedSequence() is then the way to get them
     */
    bool reconstructModifiedResidues(const Peptide& peptide, std::span<const FASTAFile::FASTAEntry> fasta_entries,
                                     std::vector<const Residue*>& residues, const ResidueModification*& n_term_mod,
                                     const ResidueModification*& c_term_mod) const;

    /** @brief Find the realized sub-peptide length of a mother that best matches
     * the observed precursor mass.
     *
     * Scans realizable lengths k in [peptide_min_length_, mother.sequence_.second] from the
     * start of the mother, computing the cumulative residue mass plus fixed modifications.
     * Returns the length whose realized (M+H)+ mass is closest to @p target_mh_plus
     * within the given tolerance, or -1 if no length satisfies the tolerance.
     *
     * Must only be called in peptide-mass mode; returns -1 immediately otherwise.
     *
     * @param[in] mother A mother peptide.
     * @param[in] fasta_entries Source database (same one passed to build()).
     * @param[in] target_mh_plus Observed (M+H)+ mass after isotope-error correction.
     * @param[in] tolerance_lower_magnitude Positive tolerance magnitude on the low side
     *            (realized_mass - target >= -tolerance_lower_magnitude).
     * @param[in] tolerance_upper_magnitude Positive tolerance magnitude on the high side
     *            (realized_mass - target <= +tolerance_upper_magnitude).
     * @param[in] tolerance_ppm True if the magnitudes are in ppm.
     * @return Realized length, or -1 on failure.
     */
    int realizePrefixLength(const Peptide& mother,
                            std::span<const FASTAFile::FASTAEntry> fasta_entries,
                            double target_mh_plus,
                            double tolerance_lower_magnitude,
                            double tolerance_upper_magnitude,
                            bool tolerance_ppm) const;

    /// Reconstruct a realized sub-peptide (the first @p realized_length residues of the mother) as an AASequence.
    /// @param[in] mother the mother Peptide entry
    /// @param[in] fasta_entries the FASTA entries used to build the index
    /// @param[in] realized_length the length of the realized sub-peptide (SpectrumMatch::realized_length_)
    /// @param[in] subset_bitmask active slots from buildModSlots_(seq_ptr, realized_length, ...)
    ///        to apply as variable modifications (SpectrumMatch::subset_bitmask_). 0 = unmodified.
    /// @return AASequence representing the realized sub-peptide with any variable mods from subset_bitmask applied
    AASequence reconstructRealizedSubSequence(const Peptide& mother,
                                              std::span<const FASTAFile::FASTAEntry> fasta_entries,
                                              size_t realized_length,
                                              uint32_t subset_bitmask = 0) const;

protected:


  /**@brief One entry in the fragment index
   */
  struct Fragment
  {
      /// Leaves the members uninitialised on purpose: std::vector<Fragment>::resize() then writes nothing,
      /// so build() can fill the index in parallel instead of zeroing it serially first.
      Fragment() {}
      Fragment(UInt32 peptide_idx, float fragment_mz):
          peptide_idx_(peptide_idx),
          fragment_mz_(fragment_mz)
      {}
      UInt32 peptide_idx_; // 32 bit in sage
      float fragment_mz_;
  };

  /**@brief Peptide-mass mode: the two halves of a packed prefix entry, held in the parallel arrays entry_words_ and
   * entry_lengths_ (5 bytes per entry; see the design note at entry_words_). Both leave their member uninitialised
   * on purpose, as Fragment does: build() resizes the arrays and writes every element in parallel.
   */
  struct EntryWord
  {
      EntryWord() {}
      UInt32 word_; ///< bit for bit the peptide_idx_ of the Fragment the entry replaces: mother index, and the site bound above ENTRY_SITES_SHIFT_
  };
  struct EntryLength
  {
      EntryLength() {}
      uint8_t length_; ///< the prefix length in residues (1..255); the entry's mass is that of the mother's first length_ residues
  };

    bool is_build_{false};              ///< true, if the database has been populated with fragments

    void updateMembers_() override;

     /**@brief Generates all peptides from given fasta entries. If Bottom-up is set to false
     * skips digestion. If set to true the Digestion enzyme can be set in the parameters.
     * Additionally introduces fixed and variable modifications for restrictive PSM search.
     *
     * @param[in] fasta_entries
     */
    void generatePeptides(std::span<const FASTAFile::FASTAEntry> fasta_entries);
    using DigestBatch = std::vector<std::vector<std::pair<size_t, size_t>>>;
    /// @p unsorted: if given, the peptides may be left in buckets of ascending mass that are not sorted: receives where each starts, and the end
    /// (empty: the peptides are sorted)
    void enumerate_(std::span<const FASTAFile::FASTAEntry> fasta_entries, Size first, Size last, const DigestBatch* owners, std::vector<size_t>* unsorted = nullptr,
                    size_t max_peptides = std::numeric_limits<size_t>::max());
    void sortGenerated_();
    enum class BuildOf_ { DATABASE, PART, PART_PEPTIDES }; ///< build(), buildPart(), partPeptides()
    void buildImpl_(std::span<const FASTAFile::FASTAEntry> db, const std::function<const MSExperiment*(Size)>& spectra,
                    const MassBins* bins, Size bin, const Tolerances* reach = nullptr, KeptPeptides* kept = nullptr,
                    BuildOf_ of = BuildOf_::DATABASE, size_t max_peptides = std::numeric_limits<size_t>::max());

    /**@brief Peptide-mass mode peptide enumeration: emit the mother peptides.
     *
     * Called instead of the usual enzymatic-digestion path when @c is_peptide_mass_mode_ is
     * true. For each span of indexable residues [s, e) of a protein (split at X/B/Z, stop
     * codons and other symbols), emits one mother at every position i in [s, e - min_length],
     * spanning residues [i, i + min(max_length, e - i)). Every sub-peptide of the span with a
     * length of at least min_length is a prefix of one of them. Mothers too light to reach
     * peptide:min_mass with any variable modifications are skipped. The mothers are sorted by mass.
     *
     * @param[in] fasta_entries  Protein database (same semantics as generatePeptides).
     */
    void generateMothers_(std::span<const FASTAFile::FASTAEntry> fasta_entries);

    /**@brief Sorts @p peptides by (precursor_mz_, protein_idx), exactly as std::sort does with that comparator.
     *
     * "Exactly" includes the order of peptides with equal keys: the comparator covers neither mod_bitmask_ nor
     * sequence_, std::sort is not stable, and the resulting order defines the peptide indices and thereby the
     * search results. With libstdc++ and OpenMP, inputs of more than @p min_task_size peptides are sorted by a
     * multi-threaded reproduction of libstdc++'s std::sort; everything else calls std::sort.
     *
     * @param[in,out] peptides               Peptides to sort
     * @param[in]     min_task_size          Parts of at most this many peptides are sorted by the thread that created them
     * @param[in]     min_parallel_partition Parts of more than this many peptides are partitioned by all threads
     */
    static void sortPeptides_(std::vector<Peptide>& peptides, size_t min_task_size = 8192,
                              size_t min_parallel_partition = size_t(1) << 18);

    /// Rendering classes of the configured modifications, for samePeptidoform_() (peptide:deduplicate)
    struct PeptidoformRendering_
    {
      /// Modification -> class of its toString(); classes start at 256, above the residue bytes
      std::vector<std::pair<const ResidueModification*, uint32_t>> mod_class;
      /// Alike rendered modifications have the same mass and residue, and none is configured both fixed and variable:
      /// equal peptidoforms then have equal residues and bitwise equal precursor_mz_, i.e. lie in one run of
      /// equal precursor_mz_ after sortPeptides_().
      bool runs_hold_peptidoforms{true};
      /// No two variable modifications render alike
      bool unique_variable_renderings{true};
      /// A variable modification is protein-terminal: buildModSlots_() depends on where a peptide lies in its protein
      bool slots_depend_on_context{false};

      /// Class of @p mod (0 for nullptr or a modification not configured)
      uint32_t classOf(const ResidueModification* mod) const
      {
        for (const auto& [ptr, cls] : mod_class)
        {
          if (ptr == mod) return cls;
        }
        return 0;
      }
    };

    /// Rendering classes of the configured modifications. Requires the modification tables (generatePeptides()).
    PeptidoformRendering_ peptidoformRendering_() const;

    /// Token sequence of reconstructModifiedSequence(@p peptide).toString(): [N-term, residue 0, ..., residue len-1,
    /// C-term]; a residue byte or modification class each, 0 for no terminal modification.
    void renderPeptidoform_(const Peptide& peptide, std::span<const FASTAFile::FASTAEntry> fasta_entries,
                            const PeptidoformRendering_& rendering, std::vector<uint32_t>& tokens) const;

    /**@brief Whether reconstructModifiedSequence() renders @p a and @p b to the same AASequence::toString().
     *
     * Compares residues and the rendering of the modification at each position instead of building the strings.
     * Requires @p rendering.runs_hold_peptidoforms. @p tokens_a and @p tokens_b are scratch buffers.
     */
    bool samePeptidoform_(const Peptide& a, const Peptide& b, std::span<const FASTAFile::FASTAEntry> fasta_entries,
                          const PeptidoformRendering_& rendering, std::vector<uint32_t>& tokens_a,
                          std::vector<uint32_t>& tokens_b) const;

  public:
    /// A fragment-index match that survives destruction of its index. Protein positions refer to the full database.
    struct RankedPeptide
    {
      Peptide peptide;
      uint32_t matches : 20; ///< (2^20 - 1 also for more)
      uint32_t ions : 12;    ///< matched by the score
      uint16_t charge;
      int16_t isotope;
      double score = std::numeric_limits<double>::quiet_NaN(); ///< of the GPU (CandidateScoring::Score); NaN: not known
    };

    /** Merge the sorted local shortlists of a fragment-index search, in any order of the chunks.
        The index and database must outlive the merger. All chunks must use identical digestion and modifications.
        The merger owns no per-spectrum state and can be shared by threads working on different spectra. */
    class OPENMS_DLLAPI ChunkMerger
    {
    public:
      ChunkMerger(const FragmentIndex& index, std::span<const FASTAFile::FASTAEntry> database, size_t offset);
      /// A strictly lower match count cannot enter an already full global shortlist.
      UInt32 floor(const std::vector<RankedPeptide>& retained) const
      {
        return index_.unique_keys_ && !retained.empty() && retained.size() == index_.max_processed_hits_
          ? retained.back().matches : 0;
      }
      /// Keep at most scoring:max_candidates_per_spectrum distinct hypotheses, in retrieval order. @p scores: of the @p local ones
      void merge(const SpectrumMatchesTopN& local, std::vector<RankedPeptide>& retained,
                 const std::vector<CandidateScoring::Score>& scores = {}) const;
      /// The @p retained matches as @p hits of a query, whose peptide index is the position in @p retained
      static void toHits(const std::vector<RankedPeptide>& retained, SpectrumMatchesTopN& hits);

    private:
      const FragmentIndex& index_;
      std::span<const FASTAFile::FASTAEntry> database_;
      size_t offset_;
      PeptidoformRendering_ rendering_;
    };

  protected:
    /**@brief Keeps the first entry of fi_peptides_ of every reconstructModifiedSequence(...).toString() and mass, in order.
     *
     * peptide:deduplicate for configurations in which equal peptidoforms need not lie in one run of equal
     * precursor_mz_ (see PeptidoformRendering_::runs_hold_peptidoforms); build() handles the others while it
     * generates the fragments. Records the removed entries in removed_occurrences_.
     * @return Number of entries removed
     */
    Size deduplicateByString_(std::span<const FASTAFile::FASTAEntry> fasta_entries);

    /** @brief Entry in the per-AA variable modification lookup table. */
    struct VarModEntry
    {
      double delta_mass;                    ///< mass delta from this modification
      const ResidueModification* mod_ptr;   ///< pointer to the modification (for AASequence reconstruction)
      ResidueModification::TermSpecificity term_spec; ///< where this mod can be applied
      const Residue* residue{nullptr};      ///< ANYWHERE mods: the modified residue (ResidueDB), nullptr if not resolved
    };

    /** @brief A candidate modification slot for a specific peptide.
     *
     * Slots are built by scanning a peptide sequence left-to-right against the variable mod config.
     * The slot index determines its bit position in mod_bitmask_.
     */
    struct ModSlot
    {
      uint16_t position;                    ///< residue index, or NTERM_SLOT/CTERM_SLOT
      double delta_mass;                    ///< mass delta
      const ResidueModification* mod_ptr;   ///< for AASequence reconstruction
      const Residue* residue{nullptr};      ///< residue slots: the modified residue (VarModEntry::residue)

      static constexpr uint16_t NTERM_SLOT = UINT16_MAX - 1; ///< sentinel for an N-terminal mod slot (pure or residue-specific)
      static constexpr uint16_t CTERM_SLOT = UINT16_MAX;      ///< sentinel for a C-terminal mod slot (pure or residue-specific)
    };

    static constexpr size_t MAX_MOD_SLOTS = 32; ///< max variable mod slots per peptide (uint32_t bitmask)

    /// Build per-AA modification lookup tables from modifications_fixed_ and modifications_variable_.
    /// Called once at the start of generatePeptides().
    void initModificationTables_();

    /// Scan a peptide sequence to find all variable modification slots.
    /// Returns the number of slots written to out_slots (at most MAX_MOD_SLOTS).
    /// Deterministic ordering: N-term pure-terminal mods, then left-to-right residue mods
    /// (ANYWHERE as residue slots; residue-specific terminal ones, e.g. Gln->pyro-Glu (N-term Q), as
    /// NTERM_SLOT/CTERM_SLOT, which AASequence holds as terminal modifications), then C-term pure-terminal
    /// mods. As in ModifiedPeptideGenerator, residues with a fixed modification get no variable residue slot
    /// (a residue-specific terminal modification still gets its terminal slot), and a terminus with a fixed
    /// terminal modification no terminal one.
    /// @param[in] sequence raw amino acid character array
    /// @param[in] seq_len length of the sequence
    /// @param[out] out_slots output array for modification slots (must have space for MAX_MOD_SLOTS entries)
    /// @param[in] is_protein_nterm true if this peptide starts at protein position 0
    /// @param[in] is_protein_cterm true if this peptide ends at the last protein residue
    size_t buildModSlots_(const char* sequence, size_t seq_len, ModSlot* out_slots,
                          bool is_protein_nterm = false, bool is_protein_cterm = false) const;

    /// Enumerate distinct Σ values achievable by any subset of configured
    /// variable mods with popcount ≤ max_variable_mods_per_peptide_.
    /// Configuration-global; does not consider per-peptide residue inventory.
    /// Per-peptide applicability is enforced at query-time subset enumeration.
    ///
    /// @param[in] include_prot_nterm_mods include mods with PROTEIN_N_TERM specificity
    /// @param[in] include_prot_cterm_mods include mods with PROTEIN_C_TERM specificity
    /// @return sorted ascending distinct Σ values; always includes 0.0
    std::vector<double> computeSigmaDeltaSet_(bool include_prot_nterm_mods,
                                              bool include_prot_cterm_mods) const;

    /// The sums of exactly m deltas of the configured variable mods (with repetition), distinct within 1e-6 Da, for
    /// m = 0..max_variable_mods_per_peptide_ (level 0: {0}; only level 0 without variable mods). Flags as in
    /// computeSigmaDeltaSet_().
    std::vector<std::vector<double>> modShiftLevels_(bool include_prot_nterm_mods,
                                                     bool include_prot_cterm_mods) const;

    /// Whether a nonempty subset of at most max_variable_mods_per_peptide_ variable modifications has Σ = 0 (zero_sigma_subsets_)
    bool nonemptyZeroSigmaSubsetExists_() const;

    /**@brief Generates the fragments of a peptidoform, as the index holds them.
     *
     * The one implementation of the fragments of an index entry: build() uses it for the fragment-index entries, the peptide-mass
     * query for the peptidoforms it realizes, so that both count the same fragments.
     *
     * @param[out] fragments  Receives the fragments of the ion series of ions:add_*_ions (see generateFragmentsLightweight_)
     * @param[out] electron_fragments  Receives the c and z+1 ions of ions:electron_ions that these lack
     * @param[in] sequence  Residues of the peptide
     * @param[in] seq_len  Number of residues
     * @param[in] peptide_idx  Passed on to the sinks
     * @param[in] slot_bits  Active variable modification slots (0: unmodified)
     * @param[in] slots  The slots of the peptide (buildModSlots_()); only read if @p slot_bits is not 0
     * @param[in] n_slots  Number of @p slots
     * @param[out] mod_masses  Scratch buffer
     */
    template <typename FragmentSink>
    void generatePeptidoformFragments_(FragmentSink& fragments, FragmentSink& electron_fragments, const char* sequence,
                                       size_t seq_len, UInt32 peptide_idx, uint32_t slot_bits, const ModSlot* slots,
                                       size_t n_slots, std::vector<double>& mod_masses) const;

    /// The same for the entry @p peptide_idx of the index
    template <typename FragmentSink>
    void generatePeptidoformFragments_(FragmentSink& fragments, FragmentSink& electron_fragments, std::span<const FASTAFile::FASTAEntry> fasta_entries,
                                       size_t peptide_idx, std::vector<double>& mod_masses) const;

    /// Calls @p f(k, mass) for k = 1 .. @p len with the (M+H)+ of the first k residues of @p sequence, with fixed
    /// modifications, computed as generatePeptides() computes that of a peptide (so that their float roundings agree).
    /// Stops early once @p f returns false.
    template <typename F>
    void forEachPrefixMass_(const char* sequence, size_t len, F&& f) const;

    /// Per-AA fixed modification delta mass (0.0 if no fixed mod applies)
    std::array<double, 128> fixed_mod_deltas_{};
    /// Per-AA fixed modification pointer (nullptr if none)
    std::array<const ResidueModification*, 128> fixed_mod_ptrs_{};
    /// Per-AA residue with its fixed modification, as AASequence::setModification() resolves it in ResidueDB (nullptr if
    /// none or not resolved). Resolved once here, so that reconstructing a candidate takes no ResidueDB lock.
    std::array<const Residue*, 128> fixed_mod_residues_{};
    double fixed_nterm_delta_{0.0};   ///< Fixed N-terminal mod delta (0 if none)
    double fixed_cterm_delta_{0.0};   ///< Fixed C-terminal mod delta (0 if none)
    const ResidueModification* fixed_nterm_mod_ptr_{nullptr};
    const ResidueModification* fixed_cterm_mod_ptr_{nullptr};

    /// Per-AA variable modification table: for each ASCII char, list of possible variable mods
    std::array<std::vector<VarModEntry>, 128> variable_mod_table_{};
    /// Pure N-terminal variable mods (not residue-specific)
    std::vector<VarModEntry> variable_nterm_mods_;
    /// Pure C-terminal variable mods (not residue-specific)
    std::vector<VarModEntry> variable_cterm_mods_;

    bool mod_tables_initialized_{false};

    /// Residue masses with the deltas of the fixed residue modifications added (set by build()). The fragments of
    /// an entry without variable modifications are computed from them.
    std::array<double, 128> fixed_residue_masses_{};
    void initFixedResidueMasses_();

    /// Peptide-mass mode state. Set in @c updateMembers_ from low_memory and peptide:enzyme_specificity.
    /// When true, @ref generatePeptides dispatches to @ref generateMothers_, build() indexes
    /// the prefix masses of the mothers and querySpectrum() runs querySpectrumPeptideMasses_(). When false,
    /// no peptide-mass code path is active.
    bool is_peptide_mass_mode_{false};

    /// Peptide-mass mode: distinct sums Σ of the deltas of at most variable_max_per_peptide variable modifications, i.e. the
    /// shifts between the mass of a peptidoform and that of its unmodified peptide; always includes 0.
    /// Excludes protein-terminal variable modifications.
    std::vector<double> sigma_delta_set_;
    /// Peptide-mass mode: as sigma_delta_set_, with the PROTEIN_N_TERM variable modifications
    std::vector<double> sigma_delta_set_with_prot_nterm_;
    /// Peptide-mass mode: as sigma_delta_set_, with the PROTEIN_C_TERM variable modifications
    std::vector<double> sigma_delta_set_with_prot_cterm_;
    /// A nonempty subset of at most max_variable_mods_per_peptide_ variable modifications sums to Σ = 0 (within
    /// the Σ tolerance of the subset enumeration), so the prefixes found at Σ = 0 are expanded into subsets too
    bool zero_sigma_subsets_{false};

    /// Peptide-mass mode: a shift Σ at which querySpectrumPeptideMasses_() looks up prefixes. A peptidoform belongs to the shift
    /// closest to the sum of its modification deltas.
    struct ModShift_
    {
      double sigma;            ///< the shift
      bool protein_terminal;   ///< only reached with a protein-terminal modification: the prefix must start or end a protein
      size_t min_mods;         ///< the fewest variable modifications that sum to it (within the matching tolerance)
    };
    /// Peptide-mass mode: the sums of at most variable_max_per_peptide variable modification deltas (with protein-terminal
    /// ones), ascending, with 0 (set by updateMembers_())
    std::vector<ModShift_> mod_shifts_;
    /// Peptide-mass mode: smallest and largest shift (0 if no variable modification is configured)
    double min_mod_shift_{0.0};
    double max_mod_shift_{0.0};

    /// Peptide-mass mode: the index entries carry an upper bound of the variable modification sites of their prefix in the
    /// bits above ENTRY_SITES_SHIFT_ of Fragment::peptide_idx_ (if the mothers leave them free, see build())
    static constexpr uint32_t ENTRY_SITES_SHIFT_ = 28;
    static constexpr uint32_t ENTRY_MOTHER_MASK_ = (1u << ENTRY_SITES_SHIFT_) - 1;
    static constexpr uint32_t ENTRY_MAX_SITES_ = (1u << (32 - ENTRY_SITES_SHIFT_)) - 1;
    bool entry_sites_{false}; ///< whether the entries carry the bound
    size_t entry_sites_most_{size_t(ENTRY_MOTHER_MASK_) + 1}; ///< they do for at most so many mothers

    /// Precomputed residue mass lookup table: ASCII char -> internal monoisotopic mass (Da).
    /// Indexed by single-letter amino acid code (e.g., 'A'=65). Entries for non-AA chars are 0.
    static std::array<double, 128> residue_mass_table_;
    static std::once_flag mass_table_once_flag_;
    static void initResidueMassTable_();

    /// Precomputed ion-type mass offsets (from Residue::getInternalTo*Ion formulas)
    struct IonOffsets
    {
      double b_offset{0.0};
      double y_offset{0.0};
      double a_offset{0.0};
      double c_offset{0.0};
      double x_offset{0.0};
      double z_offset{0.0};
      double zp1_offset{0.0}; ///< z+1 (z-dot) ions, the main C-terminal fragments of ETD-type spectra
    };
    static IonOffsets ion_offsets_;

    /// Lightweight fragment generation: compute b/y ion m/z directly from amino acid chars.
    /// Bypasses AASequence::fromString and TheoreticalSpectrumGenerator.
    /// Uses the class-level @c add_b_ions_ / @c add_y_ions_ / ... flags for the ion
    /// series selection. See @ref generateFragmentsForSeries_ for the explicit-flag
    /// variant.
    /// @param[out] fragments  Receives the fragments through emplace_back(peptide_idx, mz): a vector of
    ///             Fragment, or one of the counting / placing sinks of build()
    /// @param[out] electron_fragments  The same for the c and z+1 ions of ions:electron_ions
    ///             that the series above lack (untouched if ions:electron_ions is off)
    /// @param[in]  sequence   Raw amino acid string (no modifications)
    /// @param[in]  seq_len    Length of sequence
    /// @param[in]  peptide_idx Index of this peptide in fi_peptides_
    /// @param[in]  n_term_mod_mass  Mass delta from N-terminal modification (0 if none)
    /// @param[in]  c_term_mod_mass  Mass delta from C-terminal modification (0 if none)
    /// @param[in]  residue_masses  Mass of a residue by its character (128 doubles): residue_mass_table_,
    ///             or that with the deltas of the fixed modifications added
    /// @param[in]  residue_mod_masses  Per-residue modification mass deltas (nullptr if none; array of seq_len doubles)
    template <typename FragmentSink>
    void generateFragmentsLightweight_(
      FragmentSink& fragments,
      FragmentSink& electron_fragments,
      const char* sequence,
      size_t seq_len,
      UInt32 peptide_idx,
      double n_term_mod_mass,
      double c_term_mod_mass,
      const double* residue_masses,
      const double* residue_mod_masses) const;

    /// Fragment generation with explicit per-call ion-series selection.
    ///
    /// @c generateFragmentsLightweight_ forwards to this function after packing the
    /// class flags; both share a single implementation.
    ///
    /// @param[out] fragments Receives the fragments through emplace_back(peptide_idx, mz)
    /// @param[in] sequence Raw amino acid string (no modifications)
    /// @param[in] seq_len Length of sequence
    /// @param[in] peptide_idx Index of this peptide in fi_peptides_
    /// @param[in] n_term_mod_mass Mass delta from N-terminal modification (0 if none)
    /// @param[in] c_term_mod_mass Mass delta from C-terminal modification (0 if none)
    /// @param[in] residue_masses Mass of a residue by its character (128 doubles)
    /// @param[in] residue_mod_masses Per-residue modification mass deltas (nullptr if none; array of seq_len doubles)
    /// @param[in] add_b Emit b-ions (prefix).
    /// @param[in] add_a Emit a-ions (prefix).
    /// @param[in] add_c Emit c-ions (prefix).
    /// @param[in] add_y Emit y-ions (suffix).
    /// @param[in] add_x Emit x-ions (suffix).
    /// @param[in] add_z Emit z-ions (suffix).
    /// @param[in] add_zp1 Emit z+1 ions (z-dot, suffix).
    template <typename FragmentSink>
    void generateFragmentsForSeries_(
      FragmentSink& fragments,
      const char* sequence,
      size_t seq_len,
      UInt32 peptide_idx,
      double n_term_mod_mass,
      double c_term_mod_mass,
      const double* residue_masses,
      const double* residue_mod_masses,
      bool add_b,
      bool add_a,
      bool add_c,
      bool add_y,
      bool add_x,
      bool add_z,
      bool add_zp1) const;

    size_t estimate_stride_ = 0; ///< estimateSize() generates the peptides: of every n-th sequence, without the log lines of a build
    VerSEResources::ProteinShares* estimate_shares_ = nullptr; ///< estimateSize(): enumerate_() counts the holders and collapsed of it
    bool unique_keys_ = false; ///< The digest and per-site options uniquely encode each modified peptide.
    std::vector<Peptide> fi_peptides_;   ///< vector of all (digested) peptides
    /// Bins of precursor_mz_ per Da in mass_bins_ (a power of two: a bin border is exact as float)
    static constexpr float MASS_BINS_PER_DA_ = 1024.0f;
    /// mass_bins_[b]: the first entry of fi_peptides_ with a precursor_mz_ of at least (first_mass_bin_ + b) /
    /// MASS_BINS_PER_DA_, for the bins from that of the lightest entry to that of the heaviest one and two more (both the
    /// number of entries). getPeptidesInMassWindow() searches the entries of one bin with it instead of all of them.
    /// Empty before build(), without peptides, with more than 2^32 - 1 of them, with a negative mass or with one of
    /// 16000 Da or more (16000 * 1024 bins are the most whose number is exact as float).
    std::vector<uint32_t> mass_bins_;
    size_t first_mass_bin_ = 0; ///< The bin of the lightest entry, the first one of mass_bins_
    /// Fills mass_bins_ from fi_peptides_ (sorted by precursor_mz_), or leaves it empty (see there)
    void fillMassBins_();
    std::vector<RemovedOccurrence> removed_occurrences_; ///< occurrences removed by peptide:deduplicate (getRemovedOccurrences())
    bool occurrences_lost_{false}; ///< they and the repeated spans are not recorded (buildPart(), buildAgain())
    /// peptide:deduplicate: a span that generatePeptides() gave no entries since an earlier span (the kept one, smallest
    /// protein and start) has the same residues and protein-terminal context, i.e. the same entries
    struct SpanRepeat_
    {
      UInt32 kept_protein;
      UInt32 protein;
      uint16_t kept_start;
      uint16_t start;
      uint16_t length;
    };
    std::vector<SpanRepeat_> span_repeats_; ///< ordered by (kept_protein, kept_start, length, protein, start)
    size_t span_repeat_entries_{0}; ///< the entries the spans in span_repeats_ would have had (build() reports the peptides to searched_spectra as without span dedup)
    /// peptide:deduplicate: generatePeptides() collapses the repeated spans with at least this many subsets of
    /// modification slots. Collapsing a span costs about as much as generating one or two entries and removing them in
    /// build(); a canonical proteome repeats 6 % of its spans, a redundant database most of them. With 4, the spans that
    /// are not collapsed have at most 3 entries each. (Tests set it.)
    size_t span_collapse_min_subsets_{4};
    /// Appends the spans that repeat the span {@p protein, @p start, @p length} (span_repeats_) to @p occurrences
    void appendSpanRepeats_(UInt32 protein, uint16_t start, uint16_t length, std::vector<std::pair<UInt32, UInt32>>& occurrences) const;
    std::vector<Fragment> fi_fragments_; ///< vector of all theoretical fragments (b- and y- ions); in peptide-mass mode the prefix entries, unless packed_entries_
    /** Peptide-mass mode, packed prefix entries (design note).
     *
     * A non-specific search holds one entry per (mother, prefix length) - hundreds of millions, 54 % of the peak memory as
     * 8-byte Fragments (UInt32 mother index with the site bound in its top bits + float (M+H)+ of the unmodified prefix).
     * The mass is a function of the mother and the length, so with packed_entries_ the entries are two parallel arrays of
     * 5 bytes per entry: entry_words_[e].word_, bit for bit the peptide_idx_ the Fragment would hold, and
     * entry_lengths_[e].length_, the prefix length. Two arrays of naturally aligned elements instead of a 5-byte record,
     * so that no read is unaligned. fi_fragments_ stays empty then.
     *
     * The mass of an entry is recomputed where it is needed: packedEntryMz_() sums the mother's first length_ residues
     * with forEachPrefixMass_(), the summation build() used to make the entry, and casts to float as build() did, so
     * the float is bit-identical to the one a Fragment would have stored. Consumers: the per-bin sort of build()
     * (sortPackedEntries_(), on a key array of one bin at a time), the bucket_min_mz_ table, and the binary searches of
     * querySpectrumPeptideMasses_() (about 30 probes per bound, each a mother and a protein-string load plus at most
     * peptide:max_size additions). realize() takes the length from the entry instead of walking the mother's prefixes
     * until the float matches; the double prefix mass it needs is still accumulated with forEachPrefixMass_() in the
     * same order, so the candidate masses do not change.
     *
     * The entry order is today's: the two-pass binning of build() partitions the entries into ascending m/z bins, within a
     * bin in the order of their arrival (ascending mother index, then length), and the sort is a stable counting sort by
     * the m/z bits below MZ_BIN_SHIFT within each bin - exactly what sortBinnedFragmentsByMz() does with stored masses.
     * Scratch: per thread, 9 bytes per entry of the bin it sorts (key, word, length) plus a 64 KiB cell table, i.e. at most
     * threads x largest bin x 9 bytes at a time, never a second copy of all entries.
     *
     * The packed form is used when every prefix length fits in a byte (peptide:max_size in [1, 255]; 0 = unlimited is
     * excluded) and the m/z range of the entries fits in MAX_MZ_BINS true bins (otherwise the last bin would merge several
     * bins and the counting sort could not order them; build() then sorts the Fragments as a whole). Both are decided per
     * build before the counting pass; otherwise the entries are 8-byte Fragments in fi_fragments_ as before, and
     * querySpectrumPeptideMasses_() reads whichever form the build left. The normal fragment-index path never uses the
     * packed form. clear() releases both arrays like fi_fragments_; getNumFragments() counts them.
     */
    std::vector<EntryWord> entry_words_;     ///< packed_entries_: the 32-bit words of the prefix entries, sorted by (recomputed) mass
    std::vector<EntryLength> entry_lengths_; ///< packed_entries_: the prefix lengths, parallel to entry_words_
    bool packed_entries_{false};             ///< whether build() stored the prefix entries packed (peptide-mass mode only)
    /// The c and z+1 ions of ions:electron_ions that fi_fragments_ lacks. They are bucketed on their
    /// own (electron_bucket_min_mz_) and matched only when a query asks for them.
    std::vector<Fragment> electron_fragments_;
    std::vector<float> electron_bucket_min_mz_; ///< smallest fragment m/z of each bucket of electron_fragments_

    /// Protein lengths indexed by protein_idx, populated at build() time.
    std::vector<uint32_t> protein_lengths_;

    float fragment_min_mz_;  ///< smallest fragment mz
    float fragment_max_mz_;  ///< largest fragment mz
    size_t min_ion_index_{0}; ///< skip ions below this index (0=all, 2=skip b1/b2/y1/y2)
    size_t bucketsize_;       ///< number of fragments per outer node (build() chooses it)
    std::vector<float> bucket_min_mz_;  ///< vector of the smalles fragment mz of each bucket
    double precursor_mass_tolerance_lower_{20.0};   ///< positive magnitude, effective lower bound is -lower
    double precursor_mass_tolerance_upper_{20.0};   ///< positive magnitude, effective upper bound is +upper
    bool precursor_mass_tolerance_unit_ppm_{true};
    float fragment_mz_tolerance_;
    bool fragment_mz_tolerance_unit_ppm_{true};    

    /// The size of the buckets for the fragments in fi_fragments_
    void setBucketSize_();
    /// Sorts @p fragments by m/z, cuts them into buckets of bucketsize_ and sorts each bucket by
    /// peptide index; @p bucket_min_mz receives the smallest m/z of each bucket. Once @p stop is set (abandonHost()), no
    /// further m/z bin of fragments that build() generated is begun: they are left in no order, to be dropped.
    void sortAndBucketFragments_(std::vector<Fragment>& fragments,
                                 std::vector<float>& bucket_min_mz,
                                 int num_threads, const std::atomic<bool>* stop = nullptr);
private:


    /**
     * @brief Peptide-mass mode spectrum query: the candidates and matched-fragment counts of the fragment index.
     *
     * For each precursor charge and isotope error, and each shift Σ of mod_shifts_, the index entries
     * (unmodified prefixes of the mothers, sorted by (M+H)+) whose mass plus Σ can lie in the precursor
     * window are looked up and realized: their peptidoforms that belong to Σ (the unmodified one at Σ = 0,
     * combinations of at most variable_max_per_peptide variable modifications) and whose (M+H)+ lies in the
     * precursor window and in [peptide:min_mass, peptide:max_mass] are the candidates, exactly those that the
     * fragment index holds in the window. The fragments of each candidate are generated as the fragment index
     * generates them and matched against the peaks with the windows of queryPeaks(); candidates with at least
     * fragment:min_matched_ions matches are kept (with peptide:deduplicate, one per peptidoform) and cut to
     * scoring:max_candidates_per_spectrum in the order of trimHits(). Ties are broken by (precursor m/z, protein,
     * start, length, modification subset). The fragment index orders its peptides by precursor m/z and protein
     * only and leaves the order within a protein to the sort algorithm, so a cut through equally ranked candidates
     * of one protein can keep other candidates than the fragment index.
     *
     * Only called when @ref isPeptideMassMode is true.
     *
     * @param[in]  spectrum Experimental spectrum with a single precursor.
     * @param[in]  fasta_entries Source database passed to build().
     * @param[out] sms Accumulated candidate matches; SpectrumMatch::realized_length_ and subset_bitmask_
     *             name the realized peptidoform.
     * @param[in]  with_electron_ions Also count matches to the c and z+1 ions of ions:electron_ions
     * @param[in]  tolerances The precursor and fragment tolerances of the query
     */
    void querySpectrumPeptideMasses_(const MSSpectrum& spectrum,
                                     std::span<const FASTAFile::FASTAEntry> fasta_entries,
                                     SpectrumMatchesTopN& sms,
                                     bool with_electron_ions,
                                     const Tolerances& tolerances);

    /// The (M+H)+ of the first @p length residues of @p sequence with fixed modifications, as forEachPrefixMass_() sums it
    /// (the double a Fragment's mass is cast from, and the base of the peptidoform masses of realize())
    double prefixMass_(const char* sequence, size_t length) const;

    /// Peptide-mass mode, packed entries: the mass of entry @p e, bit-identical to the float a Fragment would have stored
    /// (the mother's first entry_lengths_[e] residues summed as build() summed them)
    float packedEntryMz_(size_t e, std::span<const FASTAFile::FASTAEntry> fasta_entries) const;

    /** Peptide-mass mode, packed entries: sorts the entries of every m/z bin by mass, keeping the order of arrival among
     * equal masses - the order sortBinnedFragmentsByMz() gives Fragments. @p bin_start holds the first entry of each bin
     * and, last, the number of entries; bin b holds the masses whose bits above MZ_BIN_SHIFT equal @p first_bin + b.
     * Throws if a recomputed mass lies outside its bin (it cannot: build() placed it by the same mass).
     */
    void sortPackedEntries_(std::span<const FASTAFile::FASTAEntry> fasta_entries, const std::vector<size_t>& bin_start,
                            uint32_t first_bin);

    /// One (precursor charge, isotope error) block of a queryPeaks() call
    struct CandidateBlock_
    {
      size_t first;           ///< half-open range [first, second) of peptides the precursor could belong to
      size_t second;
      size_t cell_offset;     ///< sum of the range sizes of the preceding blocks of the call
      int16_t isotope_error;  ///< the applied isotope error
    };

    /**
     * @brief Counts fragment matches for the (isotope error) blocks of ONE precursor charge and
     * appends the surviving candidates to @p candidates.
     *
     * Every peak of @p spectrum is walked against the fragment buckets at fragment charges
     * 1..min(@p precursor_charge, @c fragment:max_charge) — once for all blocks — and the hits are
     * counted per block and peptide of its range. Only candidates reaching
     * @c fragment:min_matched_ions — clamped to at least one matched peak, so a candidate that
     * matched nothing is never a candidate — are emitted, block after block and in ascending
     * peptide index within a block. Candidates that could not survive trimHits are therefore
     * never materialized.
     *
     * @param[in,out] candidates Accumulator the blocks' matches are APPENDED to. Must NOT be
     *                pre-sized — entries are appended, never indexed into. Pre-existing entries
     *                are preserved, so one container can accumulate several calls.
     * @param[in] spectrum The queried experimental spectrum
     * @param[in] blocks The candidate ranges and their isotope errors; non-empty ranges, disjoint
     *            and ascending (first of a block >= second of its predecessor)
     * @param[in] precursor_charge The applied precursor charge
     * @param[in] with_electron_ions Also count matches to the c and z+1 ions of ions:electron_ions
     * @param[in] tolerances Those of the query
     */
    void queryPeaks(SpectrumMatchesTopN& candidates,
                   const MSSpectrum& spectrum,
                   const std::vector<CandidateBlock_>& blocks,
                   const uint16_t precursor_charge,
                   const bool with_electron_ions,
                   const Tolerances& tolerances);

    /// Where queryPeaks() finds the fragments of a peptide range in the buckets of fi_fragments_ or electron_fragments_
    struct BucketDirectory_
    {
      struct BucketOffset
      {
        BucketOffset() {} ///< writes nothing, as Fragment(): buildDirectories_() touches the pages of the table, each by one thread
        UInt32 offset;
      };
      /// start[cell * number of buckets + b]: the first fragment in bucket b with a peptide >= cell << directory_shift_.
      /// The peptides of a query lie in the same few cells for all of its peaks: their rows stay in the cache.
      std::vector<BucketOffset> start;
      std::vector<UInt32> first_bucket; ///< by the upper bits of an m/z (from those of the smallest m/z on): the first bucket whose smallest m/z has at least these
    };
    BucketDirectory_ directory_;
    BucketDirectory_ electron_directory_;
    int directory_shift_{0}; ///< a cell of the directories covers 2^directory_shift_ peptides
    /// Fills the directories; called by build() once the buckets are sorted. Once @p stop is set, it leaves them unfinished.
    void buildDirectories_(const std::atomic<bool>* stop = nullptr);

    /**
     * @brief If closed search collects the candidate ranges of all isotope errors and loops over all peaks once for them with queryPeaks.
     * @brief If open search applies a precursor-mass window
     * @param[in] spectrum experimental query-spectrum
     * @param[in] precursor_mass The mass of the precursor (mz * charge)
     * @param[out] sms The Top m SpectrumMatches
     * @param[in] charge Applied charge
     * @param[in] with_electron_ions Also count matches to the c and z+1 ions of ions:electron_ions
     * @param[in] tolerances Those of the query
     */
    void searchDifferentPrecursorRanges(const MSSpectrum& spectrum,
                                        float precursor_mass,
                                        SpectrumMatchesTopN& sms,
                                        uint16_t charge,
                                        bool with_electron_ions,
                                        const Tolerances& tolerances);

    /** @brief places the k-largest elements in the front of the input array. Inside of the k-largest elements and outside the elements are not sorted
     *
     */
    void trimHits(SpectrumMatchesTopN& init_hits) const;

    //since we work with TheoreticalSpectrumGenerator, we must transfer some of those member variables
    bool add_b_ions_;
    bool add_y_ions_;
    bool add_a_ions_;
    bool add_c_ions_;
    bool add_x_ions_;
    bool add_z_ions_;
    bool add_zp1_ions_;
    bool electron_ions_{false}; ///< ions:electron_ions: also index c and z+1 ions, in electron_fragments_

    // SpectrumGenerator independend member variables
    std::string digestion_enzyme_;
    EnzymaticDigestion::Specificity enzyme_specificity_{EnzymaticDigestion::SPEC_FULL}; ///< 'full' (default), 'semi' (semi-tryptic), or 'none' (e.g. immunopeptidomics)

    /// Whether a position is the original or, with Met clipping enabled, mature protein N-terminus.
    bool isProteinNTerminal_(const std::string& protein, Size start) const;

    bool clip_nterm_methionine_ {false}; ///< Include initial Met loss (enabled by VerSE).
    size_t missed_cleavages_; ///< number of missed cleavages
    float peptide_min_mass_;
    float peptide_max_mass_;
    size_t peptide_min_length_;
    size_t peptide_max_length_;
  
    StringList modifications_fixed_;    ///< Modification that are one all peptides
    StringList modifications_variable_; ///< Variable Modification -> all possible comibnations are created
    size_t max_variable_mods_per_peptide_;

    // Search Related member variables

    uint16_t min_matched_peaks_;  ///< PSM with less hits are discarded
    int16_t min_isotope_error_;   ///< Minimal possible isotope error
    int16_t max_isotope_error_;   ///< Maximal possible isotope error (both only used for closed search)
    uint16_t min_precursor_charge_; ///< minimal possible precursor charge (usually always 1)
    uint16_t max_precursor_charge_; ///< maximal possible precursor charge
    bool search_outside_charges_ = false; ///< precursor:recorded_charge_outside_range 'search'
    uint16_t max_fragment_charge_;  ///< The maximal possible charge of the fragments
    uint32_t max_processed_hits_;   ///< The amount of PSM that will be used. the rest is filtered out
    bool deduplicate_{false};       ///< peptide:deduplicate
    RegularExpression peptide_motif_; ///< peptide:motif (empty(): none, every peptide is searched)

    /// Whether the unmodified peptide @p sequence of @p length residues passes peptide:motif
    bool matchesMotif_(const char* sequence, size_t length) const;
    
    /// Instance delegate — same rule, reads the member bounds.
    bool isOpenSearchMode_() const noexcept
    {
      return isOpenSearchMode(precursor_mass_tolerance_lower_,
                              precursor_mass_tolerance_upper_,
                              precursor_mass_tolerance_unit_ppm_);
    }

    /** Compute the signed mass window {lo, hi} around a precursor_mass, converting ppm → Da
     * if the unit is ppm. `lo` is negative (or zero), `hi` is positive (or zero). This is the
     * only place where positive magnitudes become signed offsets.
     */
    std::pair<float, float> computeMassWindow_(float precursor_mass, const Tolerances& tolerances) const;

    /// The precursor windows of querySpectrum() with @p tolerances for the MS2 spectra of @p spectra: of every searched spectrum, charge and
    /// isotope error the window [lo, hi] in which a peptide's precursor_mz_ makes it a candidate, in the float arithmetic of
    /// searchDifferentPrecursorRanges() / querySpectrumPeptideMasses_(), widened by a margin for a different rounding of the
    /// same expressions if @p with_margin. Appended to @p windows and sorted ascending (with overlaps). Returns false if the
    /// windows are not known - a bound that is not finite, or no spectrum is searched - in which case nothing may be left out
    /// of the index.
    bool precursorWindows_(const MSExperiment& spectra, bool with_margin, std::vector<std::pair<float, float>>& windows,
                           const Tolerances& tolerances) const;

    /// Removes the peptides (sorted by precursor_mz_) whose precursor mass lies in no precursor window of the MS2 spectra
    /// of @p spectra with @p tolerances, keeping the order of the others (see build(fasta_entries, searched_spectra)). Removed occurrences
    /// recorded before (removed_occurrences_) follow their kept entries to their new indices or are dropped with them.
    void keepPeptidesInPrecursorWindows_(const MSExperiment& spectra, const Tolerances& tolerances);

    /// querySpectrum() without fragments (isWithoutFragments())
    void querySpectrumWithoutFragments_(const MSSpectrum& spectrum, std::span<const FASTAFile::FASTAEntry> fasta_entries,
                                        SpectrumMatchesTopN& sms, bool with_electron_ions, const Tolerances& tolerances) const;

    /// Why no device can hold a fragment index for this closed search: its ions, its fragment m/z range or its fragment
    /// tolerance (empty: a device with the memory can). The one place that decides it, for the parts of the database, the
    /// set-up of the devices and the fragments on the host.
    std::string unsuitedForGPUIndex_() const;

    /// Whether build() should leave out an index of @p num_fragments fragments for the device (parameter gpu). Decided
    /// before it waits for the context thread of startGPUContext(): a search that stays on the CPU leaves it to give the
    /// contexts up. With @p one_part_by_total (startGPUContext()), it throws GPUMemoryTaken where it would stay on the CPU
    /// for the free memory of the device; after replanIfGPULost(), only if the host does not hold the fragments.
    /// @p later: if given and a device is to be asked, this is left to a second call: true, and @p later is set
    bool leaveOutFragments_(size_t num_fragments, size_t num_peptides, size_t one_part_by_total, bool* later = nullptr);

    /// The question to VerSEResources::gpusForCores() for a closed search with these parameters, by the memory of the index and the total one of a
    /// GPU. All GPUs if they hold no fragment index.
    std::function<size_t(size_t, size_t)> gpusNeeded_() const;

    /// Whether the GPU with the most free memory holds a search, by its size; empty if the search of size @p size stays on the CPU.
    /// With @p by_total, a closed search of size @p size that needs at most a quarter of the total memory of the largest GPU
    /// is measured against that quarter instead, which is known without a GPU context (Devices::mostMemory());
    /// @p by_total is set to the memory that this counts on (unchanged if it was not). @p index_fits (if given) is set to whether
    /// the device holds the fragment index of a search as well (Metal: whether the GPU builds it), and has to hold that of @p size for a decision by the total memory.
    std::function<bool(const VerSEResources::SearchSize&)> gpuHolds_(const VerSEResources::SearchSize& size, size_t* by_total,
                                                                     std::function<bool(const VerSEResources::SearchSize&)>* index_fits) const;

    /// What the set-up of a device needs to know of fi_peptides_
    struct PeptidesToCome_
    {
      size_t number = 0;  ///< of the peptides, at most
      size_t longest = 0; ///< the residues of the longest one
      size_t bonds = 0;   ///< the sum of (length - 1), at most
      std::function<size_t(size_t)> made; ///< Internal::GPU::IndexRequest::made (empty: all are there, and number is exact)
    };

    /// The device of querySpectraWithoutFragmentsOnGPU_() for the peptides (gpu_index_, without a counter if the device
    /// fails): the error then, else empty. Throws Exception::InvalidParameter instead if parameter gpu is 'always'.
    std::string setUpWithoutFragments_(std::span<const FASTAFile::FASTAEntry> fasta_entries, const PeptidesToCome_& peptides);

    /// What the devices take of the peptides beside fi_peptides_: for a search without fragments, and for the scoring of an open search
    struct DevicePeptides_;
    std::unique_ptr<DevicePeptides_> devicePeptides_(std::span<const FASTAFile::FASTAEntry> fasta_entries) const;

    /// build() without fragments: setUpWithoutFragments_().
    /// False if the device failed with parameter gpu 'auto' and the host holds the @p num_fragments (the bound, or the
    /// count): build() indexes the fragments on the CPU then. If it does not, GPUMemoryTaken after replanIfGPULost(), else
    /// the queries search without an index on the CPU.
    bool setUpDeviceInBuild_(std::span<const FASTAFile::FASTAEntry> fasta_entries, size_t num_fragments, const PeptidesToCome_& peptides);

    bool cpu_index_{false}; ///< build() after setUpDeviceInBuild_() failed: the fragments are indexed (leaveOutFragments_())
    size_t one_part_by_total_{0}; ///< startGPUContext(): until the next build() takes it (for leaveOutFragments_())
    bool replan_{false}; ///< replanIfGPULost()
    bool replan_parts_{false}; ///< replanIfGPULost() with split_for_gpu
    bool keep_gpus_{false}; ///< keepGPUs()
    Size num_files_{1}; ///< setNumFiles()

    /// Whether the memory available now holds an index of @p num_fragments fragments on the host (also if it is unknown): to
    /// search without one there takes hours
    static bool hostHolds_(size_t num_fragments);

    /// querySpectraOnGPU() without fragments: once every device was given up, indexes the fragments on the host, or waits
    /// for the host index that is being built. Any number of queries at a time. If the host does not hold them, it throws
    /// GPUMemoryTaken after replanIfGPULost(), else it logs a warning.
    void replaceLostGPU_(std::span<const FASTAFile::FASTAEntry> fasta_entries);

    /// querySpectraOnGPU() without fragments
    Size querySpectraWithoutFragmentsOnGPU_(const MSExperiment& spectra, const std::vector<char>& with_electron_ions,
                                            std::vector<SpectrumMatchesTopN>& sms, std::vector<char>& done,
                                            const std::function<void(Size, Size)>& batch_done,
                                            CandidateScoring* scoring, const Tolerances& tolerances, Shared* shared, Size* empty_on_host);

    bool without_fragments_{false}; ///< isWithoutFragments()

    Size fragment_bound_{0}; ///< an upper bound of the number of fragments (0 in peptide-mass mode)
    std::string plan_;       ///< plan()

    /// indexFragmentsOnHost() once hostBegun() is set, by the thread that set it. @p beside: a device searches, so that
    /// abandonHost() ends the build (else every query waits for the index)
    void buildHostIndex_(std::span<const FASTAFile::FASTAEntry> fasta_entries, const std::function<bool(Size)>& fits, bool beside);

    /// At the end of the build for an open search, 'gpu' 'auto': whether a device has the memory for the index, so that the search
    /// knows from the start whether the CPU does it (searchesOnGPU())
    void planOpenSearch_();

    /// The build of the host index ended: sets hostReady(), or takes hostBegun() back, and wakes the queries that wait
    void hostBuildEnded_(bool ready);

    /// A value that one thread sets while others read it, copied by value (the copies of an index)
    template <typename T>
    struct Atomic_
    {
      std::atomic<T> on{};
      Atomic_() = default;
      Atomic_(const Atomic_& other) : on(other.on.load()) {}
      Atomic_& operator=(const Atomic_& other) { on = other.on.load(); return *this; }
    };
    using Flag_ = Atomic_<bool>;
    Flag_ host_ready_;   ///< hostReady()
    Flag_ host_begun_;   ///< hostBegun()
    Flag_ abandon_host_; ///< abandonHost(), until the next build()
    Atomic_<int> open_search_gpus_; ///< openSearchGPUs()
    Flag_ open_search_on_cpu_; ///< planOpenSearch_() or querySpectraOnGPU() found no device for the open search, or the device was given up

    struct GPUIndex_;
    std::shared_ptr<GPUIndex_> gpu_index_; ///< the index on the device (querySpectraOnGPU()); copies of this index share it

    struct EarlyContext_;
    std::shared_ptr<EarlyContext_> early_context_; ///< startGPUContext(); kept by clear()

    std::shared_ptr<Internal::GPU::DeviceClaim> gpus_; ///< claimGPUs(), or shareGPUs(); kept by clear(), so that the devices are chosen once

  protected:
    /// Unit tests only: failures injected into the GPU search (a derived test class sets them; the defaults change
    /// nothing)
    struct GPUTestHooks_
    {
      Size batch_fault_every = 0; ///< the first attempt of every n-th batch fails, the second one of every second of those too (1: all)
      bool setup_fault = false;   ///< the setup of the device fails (in an open search: that of device 0)
      Internal::GPU::Devices* gpus = nullptr; ///< the devices of another driver, for a FragmentIndex constructed after this: each searches on device 0
      bool small_auto = false;    ///< 'gpu' 'auto' leaves out the fragments of an index of any size (not from VerSEResources::gpuMinFragments()); the peptides of the next part are made ahead for a database of any size
      bool no_host_index = false; ///< the host cannot hold the fragment index (as VerSEResources::hostIndexFits() false)
      bool host_without_fragments = false; ///< an index without fragments and without a device: querySpectrum() is the CPU reference of the search on the GPU
      bool host_pays = false;     ///< the host index beside the device pays from the first batch on (as VerSEResources::hostIndexPays() true), which waits for it (not with host_hold)
      int host_abandon = 0;       ///< n > 0: abandonHost() during the n-th step of that build (1: counting, 2: writing, 3: sorting, 4: bucket directories; 5: after them, which leaves the index ready)
      int host_hold = 0;          ///< that build waits up to this many seconds for abandonHost() before its first step (a search that ends first)
      int device_index = -1;      ///< -1: as VerSEResources decides; 0: no fragment index on the device; 1: one, built on the GPU; 2: one, built on the CPU (Metal, else as 1)
      int devices = 0;            ///< a closed search with this many devices, all of them the one chosen (0: with those there are)
      int cpu_block_every = -1;   ///< Shared, n >= 0: no timing decides. Before the device takes a spectrum, the cores search every n-th of their blocks of 64 (0: none, 1: all)
      size_t* prepared = nullptr; ///< set to the most bytes of queries and windows that a query without fragments made ahead of its batches at a time
      int batch_delay = 0;        ///< a batch is not finished before this many milliseconds after its launch (a slow device)
      int device_fault = -1;      ///< n >= 0: every attempt of every batch on the n-th device of the search fails
      Size open_batch = 8192;     ///< the most spectra of a batch of an open search
      size_t index_keep_free = 0; ///< n > 0: IndexRequest::keep_free
      std::string metal_limits;   ///< "indexKernel=256 memory=10000": the GPU takes at most so many threads per threadgroup of this kernel, and so many bytes of threadgroup memory (Metal)
      uint32_t lanes = std::numeric_limits<uint32_t>::max(); ///< a device gives the queries at most this many of its lanes (two slots each)
      std::string index_fault;    ///< IndexRequest::fault
      bool index_streamed = false; ///< IndexRequest::streamed
      Size open_buffer_fault = 0; ///< n > 0: command buffer n of the first attempt of every batch of an open search fails (Metal)
      Size open_upload_fault = 0; ///< n > 0: both attempts of batch n of a CUDA open search fail after uploading
      size_t open_key_limit = 0; ///< n > 0: at most n GPU candidate keys per batch (CUDA sliced open search)
      Size open_drain_fault = 0; ///< 1: fail confirmation before retry; 2: fail confirmation before releasing the slot (CUDA, with open_upload_fault)
      size_t total_memory = std::numeric_limits<size_t>::max();  ///< the total memory of the largest device that databaseParts() is told (max: the device's)
      Size card_cores = 0;        ///< n > 0: databaseParts() asks the devices for a search of any size with 'gpu' 'auto', and coresPay() takes them for cards with memory of their own (Metal) beside n physical cores
      size_t free_peptides = std::numeric_limits<size_t>::max(); ///< the device has free memory for a search of at most this many peptides, without residues (as if other processes held the rest)
    };
    static GPUTestHooks_& gpuTestHooks_();

    static Internal::GPU::Devices& gpuDevices_(); ///< those of the backend (or of a test)
  };

}
