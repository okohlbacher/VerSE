// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer:  $
// $Authors: Raphael Förster $
// --------------------------------------------------------------------------

#include <OpenMS/ANALYSIS/ID/FragmentIndex.h>
#include <OpenMS/ANALYSIS/ID/VERSE/VerSEResources.h>
#include "VERSE/OmpRootThread.h"
#include "../../DATASTRUCTURES/RegularExpressionInternal.h"
#include <OpenMS/CHEMISTRY/AAIndex.h>
#include <OpenMS/CHEMISTRY/AASequence.h>
#include <OpenMS/CHEMISTRY/DigestionEnzyme.h>
#include <OpenMS/CHEMISTRY/ModificationsDB.h>
#include <OpenMS/CHEMISTRY/ModifiedPeptideGenerator.h>
#include <OpenMS/CHEMISTRY/ProteaseDB.h>
#include <OpenMS/CHEMISTRY/ProteaseDigestion.h>
#include <OpenMS/CHEMISTRY/TheoreticalSpectrumGenerator.h>
#include <OpenMS/CHEMISTRY/SimpleTSGXLMS.h>

#include <OpenMS/CHEMISTRY/Residue.h>
#include <OpenMS/CHEMISTRY/ResidueDB.h>
#include <OpenMS/CONCEPT/Constants.h>
#include <OpenMS/CONCEPT/LogStream.h>
#include <OpenMS/CONCEPT/Macros.h>
#include <OpenMS/DATASTRUCTURES/DefaultParamHandler.h>
#include <OpenMS/DATASTRUCTURES/ListUtils.h>

#include <OpenMS/DATASTRUCTURES/Param.h>
#include <OpenMS/FORMAT/FASTAFile.h>

#include <OpenMS/KERNEL/MSExperiment.h>
#include <OpenMS/KERNEL/Peak1D.h>
#include <OpenMS/MATH/MathFunctions.h>
#include <OpenMS/QC/QCBase.h>
#include <OpenMS/SYSTEM/PathUtils.h>
#include <OpenMS/SYSTEM/SysInfo.h>
#ifdef _OPENMP
  #include <omp.h>
#endif
#include <algorithm>
#include <fstream>
#include <unordered_set>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <boost/sort/sort.hpp>
#include <future>
#include <shared_mutex>
#if defined(WITH_CUDA) || defined(WITH_METAL)
  #include "GPU/DeviceClaim.h"
  #include "GPU/DeviceLayouts.h"
  #include "GPU/DevicePlan.h"
  #include "GPU/FragmentCounter.h"
  #include "GPU/FragmentCounterCommon.h"
  #include "GPU/FragmentWindows.h"
#endif
#if defined(WITH_METAL)
  #define OPENMS_GPU_BACKEND "Metal"
#elif defined(WITH_CUDA)
  #define OPENMS_GPU_BACKEND "CUDA"
#else
  #define OPENMS_GPU_BACKEND ""
#endif
#ifdef OPENMS_WITH_IPS4O // thirdparty/ips4o (src/openms/CMakeLists.txt)
  #include <ips4o.hpp>
#endif
#if defined(__linux__)
  #include <cstdint>
  #include <type_traits>
  #include <sys/mman.h> // madvise (releasePagesInParallel, adviseHugePages)
  #include <unistd.h>
#endif
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
  #include <intrin.h> // _mm_prefetch (queryPeaks)
#endif

using namespace std;



namespace OpenMS
{

  // Static member definitions
  std::array<double, 128> FragmentIndex::residue_mass_table_{};
  std::once_flag FragmentIndex::mass_table_once_flag_;
  FragmentIndex::IonOffsets FragmentIndex::ion_offsets_{};

  namespace
  {
    // Characters a peptide in the index may contain: one-letter codes of residues with a known
    // elemental formula. Excludes the ambiguous codes B, X and Z, stop codons ('*') and any other
    // symbol. AASequence parses '*' as a weightless X, so a peptide containing one could be
    // indexed but never scored.
    const std::array<bool, 256>& indexableResidues()
    {
      static const std::array<bool, 256> table = []
      {
        std::array<bool, 256> indexable{};
        const ResidueDB* rdb = ResidueDB::getInstance();
        for (char c = 'A'; c <= 'Z'; ++c)
        {
          const Residue* r = rdb->getResidue(static_cast<unsigned char>(c));
          indexable[static_cast<unsigned char>(c)] = (r != nullptr && !r->getFormula().isEmpty());
        }
        return indexable;
      }();
      return table;
    }
  }

  void FragmentIndex::initResidueMassTable_()
  {
    std::call_once(mass_table_once_flag_, []() {
      residue_mass_table_.fill(0.0);
      const ResidueDB* rdb = ResidueDB::getInstance();
      for (char c = 'A'; c <= 'Z'; ++c)
      {
        const Residue* r = rdb->getResidue(static_cast<unsigned char>(c));
        if (r != nullptr)
        {
          residue_mass_table_[static_cast<size_t>(c)] = r->getMonoWeight(Residue::Internal);
        }
      }

      // Precompute ion-type offsets
      ion_offsets_.b_offset = Residue::getInternalToBIon().getMonoWeight();
      ion_offsets_.y_offset = Residue::getInternalToYIon().getMonoWeight();
      ion_offsets_.a_offset = Residue::getInternalToAIon().getMonoWeight();
      ion_offsets_.c_offset = Residue::getInternalToCIon().getMonoWeight();
      ion_offsets_.x_offset = Residue::getInternalToXIon().getMonoWeight();
      ion_offsets_.z_offset = Residue::getInternalToZIon().getMonoWeight();
      ion_offsets_.zp1_offset = Residue::getInternalToZp1Ion().getMonoWeight();
    });
  }

  namespace
  {
    // The bounds of restrictSearchParameters() (documented there)
    constexpr int MAX_PRECURSOR_CHARGE = 20;
    constexpr int MAX_FRAGMENT_CHARGE = 10;
    constexpr int MAX_ABS_ISOTOPE_ERROR = 5;
    constexpr int MAX_VARIABLE_MODS_PER_PEPTIDE = 5;
    constexpr int MAX_MIN_MATCHED_IONS = 1000;
    constexpr int MAX_REPORTED_HITS = 100;

    // checkSearchParameters() without peptide:motif (the messages name the parameters with name_prefix)
    void checkSearchRanges(const Param& param, const std::string& name_prefix = "")
    {
      const auto check_range = [&](const std::string& min_name, const std::string& max_name, bool zero_max_unlimited)
      {
        if (!param.exists(min_name) || !param.exists(max_name)) return;
        const double min_value = param.getValue(min_name);
        const double max_value = param.getValue(max_name);
        if (zero_max_unlimited && max_value == 0.0) return;
        if (min_value > max_value)
        {
          throw Exception::InvalidParameter(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION,
            name_prefix + min_name + " (" + param.getValue(min_name).toString() + ") is larger than " + name_prefix
            + max_name + " (" + param.getValue(max_name).toString() + "): nothing would be searched. Swap the values or "
            "adjust the range.");
        }
      };
      check_range("precursor:min_charge", "precursor:max_charge", false);
      check_range("precursor:isotope_error_min", "precursor:isotope_error_max", false);
      check_range("peptide:min_size", "peptide:max_size", true);
      check_range("peptide:min_mass", "peptide:max_mass", false);
      check_range("fragment:min_mz", "fragment:max_mz", false);

      // The precursor window: restrictions reject negative tolerances, but NaN and infinity pass them (NaN < 0 is false;
      // NaN would break the strict weak ordering of lower_bound).
      const std::string lower = "precursor:mass_tolerance_lower", upper = "precursor:mass_tolerance_upper";
      if (!param.exists(lower) || !param.exists(upper)) return;
      const double lower_value = param.getValue(lower);
      const double upper_value = param.getValue(upper);
      if (!std::isfinite(lower_value) || !std::isfinite(upper_value))
      {
        throw Exception::InvalidParameter(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION,
          name_prefix + lower + " and " + name_prefix + upper + " must be finite");
      }
      if (lower_value + upper_value <= 0.0)
      {
        throw Exception::InvalidParameter(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION,
          "The precursor window has zero width: " + name_prefix + lower + " + " + name_prefix + upper + " must be > 0.");
      }
    }

    // The compiled peptide:motif (none if empty), or InvalidParameter
    RegularExpression compileMotif(const std::string& motif, const std::string& name_prefix = "")
    {
      if (motif.empty()) return RegularExpression();
      try
      {
        return RegularExpression(motif);
      }
      catch (const std::exception& e)
      {
        throw Exception::InvalidParameter(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION,
          name_prefix + "peptide:motif '" + motif + "' is not a valid regular expression (" + e.what() + ").");
      }
    }
  } // namespace

  void FragmentIndex::restrictSearchParameters(Param& param)
  {
    const auto restrict = [&param](const std::string& name, int min, std::optional<int> max = std::nullopt)
    {
      if (!param.exists(name)) return;
      param.setMinInt(name, min);
      if (max) param.setMaxInt(name, *max);
    };
    restrict("precursor:min_charge", 1, MAX_PRECURSOR_CHARGE);
    restrict("precursor:max_charge", 1, MAX_PRECURSOR_CHARGE);
    restrict("precursor:isotope_error_min", -MAX_ABS_ISOTOPE_ERROR, MAX_ABS_ISOTOPE_ERROR);
    restrict("precursor:isotope_error_max", -MAX_ABS_ISOTOPE_ERROR, MAX_ABS_ISOTOPE_ERROR);
    restrict("fragment:max_charge", 1, MAX_FRAGMENT_CHARGE);
    restrict("modifications:variable_max_per_peptide", 0, MAX_VARIABLE_MODS_PER_PEPTIDE);
    restrict("fragment:min_matched_ions", 0, MAX_MIN_MATCHED_IONS);
    restrict("report:top_hits", 1, MAX_REPORTED_HITS);
    restrict("scoring:max_candidates_per_spectrum", 1);
    for (const char* name : {"peptide:missed_cleavages", "peptide:min_size", "peptide:max_size", "peptide:min_mass",
                             "peptide:max_mass", "fragment:min_mz", "fragment:max_mz"})
    {
      restrict(name, 0);
    }
    if (param.exists("peptide:motif"))
    {
      param.setValue("peptide:motif", param.getValue("peptide:motif"),
        "If set, only peptides whose unmodified sequence (one-letter codes) contains a match of this regular expression "
        "are searched, target and decoy peptides alike, e.g. 'N[^P][ST]' for N-glycosylation sequons or 'C' for "
        "cysteine-containing peptides; '^' and '$' anchor it to the peptide termini.",
        param.getTags("peptide:motif"));
    }
  }

  void FragmentIndex::checkSharedParameters(const Param& defaults, const std::vector<std::string>& not_shared)
  {
    const Param own = FragmentIndex().getDefaults();
    const std::set<std::string> skipped(not_shared.begin(), not_shared.end());
    std::vector<std::string> mismatches;
    for (const std::string& name : skipped)
    {
      if (!own.exists(name))
      {
        mismatches.push_back("'" + name + "' is listed as not shared, but is no FragmentIndex parameter");
      }
    }
    for (Param::ParamIterator it = own.begin(); it != own.end(); ++it)
    {
      const std::string name = it.getName();
      if (skipped.count(name) > 0)
      {
        continue;
      }
      if (!defaults.exists(name))
      {
        mismatches.push_back("'" + name + "' is missing");
        continue;
      }
      const Param::ParamEntry& entry = defaults.getEntry(name);
      if (entry.value.valueType() != it->value.valueType())
      {
        mismatches.push_back("'" + name + "' has another value type");
        continue;
      }
      if (std::set<std::string>(entry.valid_strings.begin(), entry.valid_strings.end())
          != std::set<std::string>(it->valid_strings.begin(), it->valid_strings.end()))
      {
        mismatches.push_back("'" + name + "' has other valid strings");
      }
      if (entry.min_int != it->min_int || entry.max_int != it->max_int
          || entry.min_float != it->min_float || entry.max_float != it->max_float)
      {
        mismatches.push_back("'" + name + "' has other bounds");
      }
    }
    if (!mismatches.empty())
    {
      throw Exception::IllegalArgument(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION,
        "The parameters shared with the FragmentIndex differ from its own: " + ListUtils::concatenate(mismatches, "; ")
        + ". Define them as the FragmentIndex does, or list them as not shared.");
    }
  }

  void FragmentIndex::checkSearchParameters(const Param& param, const std::string& name_prefix)
  {
    checkSearchRanges(param, name_prefix);
    if (param.exists("peptide:motif")) { compileMotif(param.getValue("peptide:motif").toString(), name_prefix); }
  }

  void FragmentIndex::precursorCharges(const Precursor& precursor, int min_charge, int max_charge, std::vector<uint16_t>& charges,
                                       bool search_outside_range)
  {
    charges.clear();
    const int charge = precursor.getCharge();
    if (charge > 0)
    {
      // 'search' searches a recorded charge outside of the range, but not beyond the parameters' bound (a corrupt
      // charge of thousands would yield precursor masses no peptide has, and fragment charges no table holds)
      if ((search_outside_range && charge <= MAX_PRECURSOR_CHARGE) || (charge >= min_charge && charge <= max_charge))
      {
        charges.push_back(static_cast<uint16_t>(charge));
      }
      return;
    }
    // int, not uint16_t: a loop variable of the type of the bound never passes a bound of 65535
    for (int z = std::max(min_charge, 1); z <= max_charge; ++z) charges.push_back(static_cast<uint16_t>(z));
  }

  bool FragmentIndex::matchesMotif_(const char* sequence, size_t length) const
  {
    return peptide_motif_.empty()
           || boost::regex_search(sequence, sequence + length, Internal::RegularExpressionAccess::get(peptide_motif_));
  }

  void FragmentIndex::checkFixedModifications(const StringList& fixed_modifications, const std::string& name_prefix)
  {
    if (fixed_modifications.empty()) return;
    // The index has one N- and one C-terminal fixed mass for all peptides (fixed_nterm_delta_ / fixed_cterm_delta_,
    // used for the precursor mass, the fragments and the reconstructed sequence alike).
    const ResidueModification* fixed_terminal[2] = {nullptr, nullptr}; // N-, C-terminus
    for (const auto& [mod_ptr, residue_ptr] : ModifiedPeptideGenerator::getModifications(fixed_modifications).val)
    {
      const ResidueModification::TermSpecificity term_spec = mod_ptr->getTermSpecificity();
      if (term_spec == ResidueModification::ANYWHERE) continue;
      const bool n_term = term_spec == ResidueModification::N_TERM || term_spec == ResidueModification::PROTEIN_N_TERM;
      const std::string terminus = n_term ? "N-terminus" : "C-terminus";
      const std::string use_variable = ", but a fixed terminal modification is applied to every peptide. "
                                       "Specify it as a variable modification (" + name_prefix + "modifications:variable) instead.";
      if (term_spec == ResidueModification::PROTEIN_N_TERM || term_spec == ResidueModification::PROTEIN_C_TERM)
      {
        throw Exception::InvalidParameter(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION,
          "Fixed modification '" + mod_ptr->getFullId() + "' applies to the protein " + terminus + " only" + use_variable);
      }
      const char origin = mod_ptr->getOrigin();
      if (origin != 'X' && origin != '.')
      {
        throw Exception::InvalidParameter(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION,
          "Fixed modification '" + mod_ptr->getFullId() + "' applies only to peptides with " + std::string(1, origin)
          + " at the " + terminus + use_variable);
      }
      const ResidueModification*& previous = fixed_terminal[n_term ? 0 : 1];
      if (previous != nullptr)
      {
        throw Exception::InvalidParameter(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION,
          "Fixed modifications '" + previous->getFullId() + "' and '" + mod_ptr->getFullId() + "' both modify the peptide "
          + terminus + ", which carries one modification. Keep one of them as a fixed modification.");
      }
      previous = mod_ptr;
    }
  }

  namespace
  {
    /// 0 (N) or 1 (C) for a peptide- or protein-terminal modification, also one with a residue preference (AASequence
    /// stores it on the terminus), else -1
    int modifiedTerminus(const ResidueModification& mod)
    {
      switch (mod.getTermSpecificity())
      {
        case ResidueModification::N_TERM:
        case ResidueModification::PROTEIN_N_TERM:
          return 0;
        case ResidueModification::C_TERM:
        case ResidueModification::PROTEIN_C_TERM:
          return 1;
        default:
          return -1;
      }
    }

    /// The modifications of @p names by full id (then origin and term specificity). getModifications() returns a hash map
    /// keyed by pointer, whose order follows the heap addresses of the run; the order of the variable modifications is
    /// their slot order (buildModSlots_()), which decides the slots past the 31st and the order of equal-mass peptidoforms.
    std::vector<const ResidueModification*> sortedModifications(const StringList& names)
    {
      std::vector<const ResidueModification*> mods;
      for (const auto& mod_residue : ModifiedPeptideGenerator::getModifications(names).val) mods.push_back(mod_residue.first);
      std::sort(mods.begin(), mods.end(), [](const ResidueModification* a, const ResidueModification* b)
      {
        if (a->getFullId() != b->getFullId()) return a->getFullId() < b->getFullId();
        if (a->getOrigin() != b->getOrigin()) return a->getOrigin() < b->getOrigin();
        return a->getTermSpecificity() < b->getTermSpecificity();
      });
      return mods;
    }
  } // namespace

  StringList FragmentIndex::shadowedVariableTerminalModifications(const StringList& fixed_modifications,
                                                                  const StringList& variable_modifications)
  {
    StringList shadowed;
    if (fixed_modifications.empty() || variable_modifications.empty()) return shadowed;
    bool fixed_terminus[2] = {false, false}; // N-, C-terminus
    for (const auto& [mod_ptr, residue_ptr] : ModifiedPeptideGenerator::getModifications(fixed_modifications).val)
    {
      if (const int t = modifiedTerminus(*mod_ptr); t >= 0) fixed_terminus[t] = true;
    }
    for (const std::string& name : variable_modifications) // in the given order (getModifications() returns a hash map)
    {
      for (const auto& [mod_ptr, residue_ptr] : ModifiedPeptideGenerator::getModifications({name}).val)
      {
        if (const int t = modifiedTerminus(*mod_ptr); t >= 0 && fixed_terminus[t]) shadowed.push_back(name);
      }
    }
    return shadowed;
  }

  StringList FragmentIndex::shadowedVariableResidueModifications(const StringList& fixed_modifications,
                                                                 const StringList& variable_modifications)
  {
    StringList shadowed;
    if (fixed_modifications.empty() || variable_modifications.empty()) return shadowed;
    std::array<bool, 128> fixed_residue{}; // as fixed_mod_ptrs_
    const auto residue = [](const ResidueModification& mod)
    {
      const char origin = mod.getOrigin();
      return (origin == 'X' || origin == '.' || mod.getTermSpecificity() != ResidueModification::ANYWHERE) ? -1
             : static_cast<int>(static_cast<unsigned char>(origin) & 127);
    };
    for (const auto& [mod_ptr, residue_ptr] : ModifiedPeptideGenerator::getModifications(fixed_modifications).val)
    {
      if (const int r = residue(*mod_ptr); r >= 0) fixed_residue[r] = true;
    }
    for (const std::string& name : variable_modifications) // in the given order (getModifications() returns a hash map)
    {
      for (const auto& [mod_ptr, residue_ptr] : ModifiedPeptideGenerator::getModifications({name}).val)
      {
        if (const int r = residue(*mod_ptr); r >= 0 && fixed_residue[r])
        {
          shadowed.push_back(name);
          break;
        }
      }
    }
    return shadowed;
  }

  void FragmentIndex::initModificationTables_()
  {
    if (mod_tables_initialized_) return;
    checkFixedModifications(modifications_fixed_);

    fixed_mod_deltas_.fill(0.0);
    fixed_mod_ptrs_.fill(nullptr);
    fixed_mod_residues_.fill(nullptr);
    for (auto& v : variable_mod_table_) v.clear();
    variable_nterm_mods_.clear();
    variable_cterm_mods_.clear();
    fixed_nterm_delta_ = 0.0;
    fixed_cterm_delta_ = 0.0;
    fixed_nterm_mod_ptr_ = nullptr;
    fixed_cterm_mod_ptr_ = nullptr;

    // The residue that AASequence::setModification(index, mod) puts at an unmodified residue @p origin of a sequence made by
    // AASequence::fromString(): looked up once, here. nullptr where that fails; reconstruction then calls setModification().
    auto modified_residue = [](char origin, const ResidueModification* mod) -> const Residue*
    {
      try
      {
        const AASequence residue = AASequence::fromString(std::string(1, origin));
        if (residue.size() != 1 || residue[0].isModified()) return nullptr;
        return ResidueDB::getInstance()->getModifiedResidue(&residue[0], mod);
      }
      catch (const Exception::BaseException&)
      {
        return nullptr;
      }
    };

    // Build fixed modification lookup
    if (!modifications_fixed_.empty())
    {
      for (const ResidueModification* mod_ptr : sortedModifications(modifications_fixed_))
      {
        auto term_spec = mod_ptr->getTermSpecificity();
        double delta = mod_ptr->getDiffMonoMass();
        char origin = mod_ptr->getOrigin();

        if (origin == 'X' || origin == '.') // terminal-only, no specific AA
        {
          if (term_spec == ResidueModification::N_TERM || term_spec == ResidueModification::PROTEIN_N_TERM)
          {
            fixed_nterm_delta_ = delta;
            fixed_nterm_mod_ptr_ = mod_ptr;
          }
          else if (term_spec == ResidueModification::C_TERM || term_spec == ResidueModification::PROTEIN_C_TERM)
          {
            fixed_cterm_delta_ = delta;
            fixed_cterm_mod_ptr_ = mod_ptr;
          }
        }
        else
        {
          // Residue-specific fixed mod (e.g., Carbamidomethyl on C): applies at all matching positions.
          // Residue-specific terminal ones are rejected by checkFixedModifications() above (they would need a
          // per-peptide terminal mass); the branches below are kept for completeness.
          if (term_spec == ResidueModification::ANYWHERE)
          {
            fixed_mod_deltas_[static_cast<unsigned char>(origin)] = delta;
            fixed_mod_ptrs_[static_cast<unsigned char>(origin)] = mod_ptr;
            fixed_mod_residues_[static_cast<unsigned char>(origin)] = modified_residue(origin, mod_ptr);
          }
          else if (term_spec == ResidueModification::N_TERM || term_spec == ResidueModification::PROTEIN_N_TERM)
          {
            fixed_nterm_delta_ = delta;
            fixed_nterm_mod_ptr_ = mod_ptr;
          }
          else if (term_spec == ResidueModification::C_TERM || term_spec == ResidueModification::PROTEIN_C_TERM)
          {
            fixed_cterm_delta_ = delta;
            fixed_cterm_mod_ptr_ = mod_ptr;
          }
        }
      }
    }

    // Build variable modification lookup
    if (!modifications_variable_.empty())
    {
      for (const ResidueModification* mod_ptr : sortedModifications(modifications_variable_))
      {
        auto term_spec = mod_ptr->getTermSpecificity();
        double delta = mod_ptr->getDiffMonoMass();
        char origin = mod_ptr->getOrigin();
        VarModEntry entry{delta, mod_ptr, term_spec};

        if (origin == 'X' || origin == '.')
        {
          // Pure terminal mod (no specific AA). A terminus carries one modification, so it is not applied where a
          // fixed terminal modification sits (as in ModifiedPeptideGenerator; shadowedVariableTerminalModifications()).
          // Applying both would give the index the sum of both masses, while the reconstructed sequence keeps one.
          if (term_spec == ResidueModification::N_TERM || term_spec == ResidueModification::PROTEIN_N_TERM)
          {
            if (fixed_nterm_mod_ptr_ == nullptr) variable_nterm_mods_.push_back(entry);
          }
          else if (term_spec == ResidueModification::C_TERM || term_spec == ResidueModification::PROTEIN_C_TERM)
          {
            if (fixed_cterm_mod_ptr_ == nullptr) variable_cterm_mods_.push_back(entry);
          }
        }
        else
        {
          // Residue-specific variable mod — add to the table for this AA
          if (term_spec == ResidueModification::ANYWHERE) entry.residue = modified_residue(origin, mod_ptr);
          variable_mod_table_[static_cast<unsigned char>(origin)].push_back(entry);
        }
      }
    }

    // The slot number also encodes a modification in the peptide mask. Pointer hash
    // order must never decide which options survive the 31-slot limit.
    const auto by_id = [](const VarModEntry& a, const VarModEntry& b)
    {
      return a.mod_ptr->getFullId() < b.mod_ptr->getFullId();
    };
    for (auto& slots : variable_mod_table_) std::sort(slots.begin(), slots.end(), by_id);
    std::sort(variable_nterm_mods_.begin(), variable_nterm_mods_.end(), by_id);
    std::sort(variable_cterm_mods_.begin(), variable_cterm_mods_.end(), by_id);

    mod_tables_initialized_ = true;
  }

  std::vector<std::vector<double>> FragmentIndex::modShiftLevels_(bool include_prot_nterm_mods,
                                                                  bool include_prot_cterm_mods) const
  {
    // Precondition: initModificationTables_() has been called.
    // updateMembers_() guarantees this: it resets mod_tables_initialized_ and
    // calls initModificationTables_() at the end, so any setParameters() call
    // will have populated the tables before this helper is invoked.

    // Collect all per-mod deltas that should participate in the enumeration.
    // Respect term-specificity flags: PROTEIN_N_TERM and PROTEIN_C_TERM mods
    // are gated by the caller.
    std::vector<double> eligible_deltas;
    auto collect = [&](const std::vector<VarModEntry>& entries)
    {
      for (const auto& e : entries)
      {
        if (e.term_spec == ResidueModification::PROTEIN_N_TERM && !include_prot_nterm_mods) continue;
        if (e.term_spec == ResidueModification::PROTEIN_C_TERM && !include_prot_cterm_mods) continue;
        eligible_deltas.push_back(e.delta_mass);
      }
    };
    collect(variable_nterm_mods_);
    collect(variable_cterm_mods_);
    for (const auto& per_aa : variable_mod_table_)
    {
      collect(per_aa);
    }

    // Dedup eligible_deltas: multiple mods sharing the same mass shift (e.g.
    // Deamidated(N) and Deamidated(Q), both +0.984016 Da) produce identical
    // BFS paths. Collapsing them to a single representative halves BFS work.
    std::sort(eligible_deltas.begin(), eligible_deltas.end());
    eligible_deltas.erase(
        std::unique(eligible_deltas.begin(), eligible_deltas.end(),
                    [](double a, double b) { return std::abs(a - b) < 1e-6; }),
        eligible_deltas.end());

    // BFS: level m holds the sums of exactly m deltas (multisets, with replacement), distinct within 1e-6 Da
    // (absorbs FP error across ~16 summed deltas in double precision).
    std::vector<std::vector<double>> levels{{0.0}};
    if (eligible_deltas.empty()) return levels;
    for (size_t m = 1; m <= max_variable_mods_per_peptide_; ++m)
    {
      std::vector<double> next_level;
      next_level.reserve(levels.back().size() * eligible_deltas.size());
      for (double prev : levels.back())
      {
        for (double d : eligible_deltas)
        {
          next_level.push_back(prev + d);
        }
      }
      std::sort(next_level.begin(), next_level.end());
      next_level.erase(
          std::unique(next_level.begin(), next_level.end(),
                      [](double a, double b) { return std::abs(a - b) < 1e-6; }),
          next_level.end());
      levels.push_back(std::move(next_level));
    }
    return levels;
  }

  std::vector<double> FragmentIndex::computeSigmaDeltaSet_(bool include_prot_nterm_mods,
                                                           bool include_prot_cterm_mods) const
  {
    // The distinct sums of 0..max_per_peptide deltas: the levels, merged in order. Store unique Σ values within a
    // 1e-6 Da tolerance.
    std::vector<double> result;
    for (const std::vector<double>& level : modShiftLevels_(include_prot_nterm_mods, include_prot_cterm_mods))
    {
      for (double v : level)
      {
        // Insert into result if not already present (within tolerance).
        auto it = std::lower_bound(result.begin(), result.end(), v - 1e-6);
        if (it == result.end() || std::abs(*it - v) >= 1e-6)
        {
          result.insert(it, v);
        }
      }
    }
    return result;
  }

  bool FragmentIndex::nonemptyZeroSigmaSubsetExists_() const
  {
    // The shifts of all variable modifications, any protein-terminal context
    std::vector<double> deltas;
    for (const auto& e : variable_nterm_mods_) deltas.push_back(e.delta_mass);
    for (const auto& e : variable_cterm_mods_) deltas.push_back(e.delta_mass);
    for (const auto& per_aa : variable_mod_table_)
    {
      for (const auto& e : per_aa) deltas.push_back(e.delta_mass);
    }
    std::sort(deltas.begin(), deltas.end());
    deltas.erase(std::unique(deltas.begin(), deltas.end(), [](double a, double b) { return std::abs(a - b) < 1e-6; }), deltas.end());
    if (deltas.empty()) return false;
    // As computeSigmaDeltaSet_(): the sums of 1..max_variable_mods_per_peptide_ shifts, level by level. A sum
    // within the Σ matching tolerance of querySpectrumPeptideMasses_() (1e-4 Da) of zero is a cancelling subset.
    std::vector<double> level{0.0};
    for (size_t m = 1; m <= max_variable_mods_per_peptide_; ++m)
    {
      std::vector<double> next;
      next.reserve(level.size() * deltas.size());
      for (double prev : level)
      {
        for (double d : deltas)
        {
          if (std::abs(prev + d) < 1e-4) return true;
          next.push_back(prev + d);
        }
      }
      std::sort(next.begin(), next.end());
      next.erase(std::unique(next.begin(), next.end(), [](double a, double b) { return std::abs(a - b) < 1e-6; }), next.end());
      level = std::move(next);
    }
    return false;
  }

  size_t FragmentIndex::buildModSlots_(const char* sequence, size_t seq_len, ModSlot* out_slots,
                                       bool is_protein_nterm, bool is_protein_cterm) const
  {
    size_t n_slots = 0;

    // 1. Pure N-terminal variable mods (not residue-specific, origin='X')
    for (const auto& entry : variable_nterm_mods_)
    {
      // PROTEIN_N_TERM: only for peptides at protein start
      // N_TERM: for any peptide's N-terminus
      if (entry.term_spec == ResidueModification::PROTEIN_N_TERM && !is_protein_nterm) continue;
      if (n_slots >= MAX_MOD_SLOTS) break;
      out_slots[n_slots++] = {ModSlot::NTERM_SLOT, entry.delta_mass, entry.mod_ptr};
    }

    // 2. Per-residue variable mods, left-to-right. As in ModifiedPeptideGenerator, a residue that carries a fixed
    //    modification takes no variable residue modification: reconstructModifiedSequence() would replace the fixed
    //    modification while the index holds the sum of both masses. A residue-specific terminal modification (e.g.
    //    Gln->pyro-Glu (N-term Q)) is a terminal slot: AASequence holds it as the terminal modification, next to a
    //    residue modification and one per terminus, so it is not applied where a fixed terminal modification sits,
    //    but it is applied next to a fixed modification of the residue (e.g. Ammonia-loss (N-term C) with
    //    Carbamidomethyl (C) fixed, as in ModifiedPeptideGenerator).
    //    Its mass is the same wherever it is added: an N-terminal mass shifts the same fragments as one on the
    //    first residue, and a C-terminal one the same as one on the last.
    for (size_t i = 0; i < seq_len; ++i)
    {
      unsigned char aa = static_cast<unsigned char>(sequence[i]);
      const bool fixed_residue = fixed_mod_ptrs_[aa] != nullptr;
      const auto& var_mods = variable_mod_table_[aa];
      for (const auto& entry : var_mods)
      {
        if (n_slots >= MAX_MOD_SLOTS) break;
        // ANYWHERE: any position
        // N_TERM: peptide N-term (position 0)
        // PROTEIN_N_TERM: only position 0 AND peptide is at protein start
        // C_TERM: peptide C-term (last position)
        // PROTEIN_C_TERM: only last position AND peptide is at protein end
        if (entry.term_spec == ResidueModification::ANYWHERE)
        {
          if (!fixed_residue) out_slots[n_slots++] = {static_cast<uint16_t>(i), entry.delta_mass, entry.mod_ptr, entry.residue};
        }
        else if ((entry.term_spec == ResidueModification::N_TERM && i == 0)
                 || (entry.term_spec == ResidueModification::PROTEIN_N_TERM && i == 0 && is_protein_nterm))
        {
          if (fixed_nterm_mod_ptr_ == nullptr) out_slots[n_slots++] = {ModSlot::NTERM_SLOT, entry.delta_mass, entry.mod_ptr};
        }
        else if ((entry.term_spec == ResidueModification::C_TERM && i == seq_len - 1)
                 || (entry.term_spec == ResidueModification::PROTEIN_C_TERM && i == seq_len - 1 && is_protein_cterm))
        {
          if (fixed_cterm_mod_ptr_ == nullptr) out_slots[n_slots++] = {ModSlot::CTERM_SLOT, entry.delta_mass, entry.mod_ptr};
        }
      }
    }

    // 3. Pure C-terminal variable mods (not residue-specific, origin='X')
    for (const auto& entry : variable_cterm_mods_)
    {
      if (entry.term_spec == ResidueModification::PROTEIN_C_TERM && !is_protein_cterm) continue;
      if (n_slots >= MAX_MOD_SLOTS) break;
      out_slots[n_slots++] = {ModSlot::CTERM_SLOT, entry.delta_mass, entry.mod_ptr};
    }

    return n_slots;
  }

  template <typename FragmentSink>
  void FragmentIndex::generateFragmentsLightweight_(
    FragmentSink& fragments,
    FragmentSink& electron_fragments,
    const char* sequence,
    size_t seq_len,
    UInt32 peptide_idx,
    double n_term_mod_mass,
    double c_term_mod_mass,
    const double* residue_masses,
    const double* residue_mod_masses) const
  {
    // Thin wrapper: forward class flags to the series-explicit implementation.
    generateFragmentsForSeries_(fragments, sequence, seq_len, peptide_idx,
                                n_term_mod_mass, c_term_mod_mass, residue_masses, residue_mod_masses,
                                add_b_ions_, add_a_ions_, add_c_ions_,
                                add_y_ions_, add_x_ions_, add_z_ions_, add_zp1_ions_);
    // ions:electron_ions: the c and z+1 ions that the series above lack, in a set of their own
    if (electron_ions_ && !(add_c_ions_ && add_zp1_ions_))
    {
      generateFragmentsForSeries_(electron_fragments, sequence, seq_len, peptide_idx,
                                  n_term_mod_mass, c_term_mod_mass, residue_masses, residue_mod_masses,
                                  /*add_b=*/false, /*add_a=*/false, /*add_c=*/!add_c_ions_,
                                  /*add_y=*/false, /*add_x=*/false, /*add_z=*/false,
                                  /*add_zp1=*/!add_zp1_ions_);
    }
  }

  template <typename FragmentSink>
  void FragmentIndex::generateFragmentsForSeries_(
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
    bool add_zp1) const
  {
    const double proton = Constants::PROTON_MASS_U;
    const float min_mz = fragment_min_mz_;
    const float max_mz = fragment_max_mz_;
    const size_t min_ion_index = min_ion_index_;
    const IonOffsets offsets = ion_offsets_;
    const auto add = [&](double mass)
    {
      const float mz = static_cast<float>(mass);
      if (mz >= min_mz && mz <= max_mz) fragments.emplace_back(peptide_idx, mz);
    };

    // Prefix ions (b, a, c) sum up the residues from the left, suffix ions (y, x, z, z+1) from the right:
    // two independent sums, advanced together. Step i yields ion number i + 1 of both (i = 0: b1 / y1).
    // Fragment charge is always 1 for the index (matching original TSG call)
    double prefix = proton + n_term_mod_mass;
    double suffix = proton + c_term_mod_mass;
    for (size_t i = 0; i + 1 < seq_len; ++i)
    {
      const size_t j = seq_len - 1 - i;
      double prefix_residue = residue_masses[static_cast<unsigned char>(sequence[i])];
      double suffix_residue = residue_masses[static_cast<unsigned char>(sequence[j])];
      if (residue_mod_masses)
      {
        prefix_residue += residue_mod_masses[i];
        suffix_residue += residue_mod_masses[j];
      }
      prefix += prefix_residue;
      suffix += suffix_residue;

      if (i + 1 <= min_ion_index) continue; // skip ions below min_ion_index

      if (add_b) add(prefix + offsets.b_offset);
      if (add_a) add(prefix + offsets.a_offset);
      if (add_c) add(prefix + offsets.c_offset);
      if (add_y) add(suffix + offsets.y_offset);
      if (add_x) add(suffix + offsets.x_offset);
      if (add_z) add(suffix + offsets.z_offset);
      if (add_zp1) add(suffix + offsets.zp1_offset);
    }
  }

  template <typename FragmentSink>
  void FragmentIndex::generatePeptidoformFragments_(FragmentSink& fragments, FragmentSink& electron_fragments,
                                                    const char* sequence, size_t seq_len, UInt32 peptide_idx,
                                                    uint32_t slot_bits, const ModSlot* slots, size_t n_slots,
                                                    std::vector<double>& mod_masses) const
  {
    if (modifications_fixed_.empty() && modifications_variable_.empty())
    {
      generateFragmentsLightweight_(fragments, electron_fragments, sequence, seq_len, peptide_idx, 0.0, 0.0,
                                    residue_mass_table_.data(), nullptr);
      return;
    }
    if (slot_bits == 0)
    {
      // Fixed mods only — their deltas are part of fixed_residue_masses_
      generateFragmentsLightweight_(fragments, electron_fragments, sequence, seq_len, peptide_idx, fixed_nterm_delta_,
                                    fixed_cterm_delta_, fixed_residue_masses_.data(), nullptr);
      return;
    }

    // Variable modifications active: per-residue deltas of the fixed modifications and of the active slots
    mod_masses.assign(seq_len, 0.0);
    bool has_residue_mods = false;
    double n_term_mod = fixed_nterm_delta_;
    double c_term_mod = fixed_cterm_delta_;
    for (size_t i = 0; i < seq_len; ++i)
    {
      const double delta = fixed_mod_deltas_[static_cast<unsigned char>(sequence[i])];
      if (delta != 0.0)
      {
        mod_masses[i] = delta;
        has_residue_mods = true;
      }
    }
    for (size_t s = 0; s < n_slots; ++s)
    {
      if (!(slot_bits & (1u << s))) continue;
      if (slots[s].position == ModSlot::NTERM_SLOT)
      {
        n_term_mod += slots[s].delta_mass;
      }
      else if (slots[s].position == ModSlot::CTERM_SLOT)
      {
        c_term_mod += slots[s].delta_mass;
      }
      else
      {
        mod_masses[slots[s].position] += slots[s].delta_mass;
        has_residue_mods = true;
      }
    }
    generateFragmentsLightweight_(fragments, electron_fragments, sequence, seq_len, peptide_idx, n_term_mod, c_term_mod,
                                  residue_mass_table_.data(), has_residue_mods ? mod_masses.data() : nullptr);
  }

  template <typename FragmentSink>
  void FragmentIndex::generatePeptidoformFragments_(FragmentSink& fragments, FragmentSink& electron_fragments, std::span<const FASTAFile::FASTAEntry> fasta_entries,
                                                    const size_t peptide_idx, std::vector<double>& mod_masses) const
  {
    const Peptide& peptide = fi_peptides_[peptide_idx];
    const std::string& protein = fasta_entries[peptide.protein_idx].sequence;
    const auto [start, length] = peptide.sequence_;
    ModSlot slots[MAX_MOD_SLOTS]; // of the bitmask (unmodified: only the fixed modifications, if any)
    const size_t n_slots = peptide.mod_bitmask_ == 0 ? 0 : buildModSlots_(protein.data() + start, length, slots, isProteinNTerminal_(protein, start),
                                                                          size_t(start) + length == protein.size());
    generatePeptidoformFragments_(fragments, electron_fragments, protein.data() + start, length, static_cast<UInt32>(peptide_idx),
                                  peptide.mod_bitmask_, slots, n_slots, mod_masses);
  }

  template <typename F>
  void FragmentIndex::forEachPrefixMass_(const char* sequence, size_t len, F&& f) const
  {
    // The order of the additions is that of the precursor mass in generatePeptides()
    static const double water = Residue::getInternalToFull().getMonoWeight();
    double mass = water + Constants::PROTON_MASS_U + fixed_nterm_delta_ + fixed_cterm_delta_;
    for (size_t k = 0; k < len; ++k)
    {
      const unsigned char aa = static_cast<unsigned char>(sequence[k]);
      mass += residue_mass_table_[aa] + fixed_mod_deltas_[aa];
      if (!f(k + 1, mass)) return;
    }
  }

  double FragmentIndex::prefixMass_(const char* sequence, size_t length) const
  {
    // The sum after `length` residues does not depend on the residues behind them, so stopping there gives the
    // double forEachPrefixMass_() hands out for that length when it walks the whole mother
    double mass = 0.0;
    forEachPrefixMass_(sequence, length, [&](size_t k, double prefix_mass)
    {
      mass = prefix_mass;
      return k < length;
    });
    return mass;
  }

  float FragmentIndex::packedEntryMz_(size_t e, std::span<const FASTAFile::FASTAEntry> fasta_entries) const
  {
    const UInt32 mother_mask = entry_sites_ ? ENTRY_MOTHER_MASK_ : ~UInt32{0};
    const Peptide& mother = fi_peptides_[entry_words_[e].word_ & mother_mask];
    const char* sequence = fasta_entries[mother.protein_idx].sequence.data() + mother.sequence_.first;
    return static_cast<float>(prefixMass_(sequence, entry_lengths_[e].length_));
  }

#ifdef DEBUG_FRAGMENT_INDEX
    static void print_slice(const std::vector<FragmentIndex::Fragment>& slice, size_t low, size_t high)
    {
      cout << "Slice: ";
      for(size_t i = low; i <= high; i++)
      {
        cout << slice[i].fragment_mz_ << " ";
      }
      cout << endl;
    }


  void FragmentIndex::addSpecialPeptide( OpenMS::AASequence& peptide, Size source_idx)
  {
    float temp_mono = peptide.getMonoWeight();
    fi_peptides_.push_back({AASequence(std::move(peptide)), source_idx,temp_mono});
  }
#endif

  namespace
  {
    // The first exception of the threads of an OpenMP region (std::bad_alloc of their buffers): one that leaves the region
    // ends the program, so it is caught in the region, kept here and rethrown after the region
    struct RegionError
    {
      std::atomic_flag taken = ATOMIC_FLAG_INIT; // (no omp critical: that of libomp is shared by all indices built at a time)
      std::exception_ptr error;
      void keep() noexcept
      {
        if (!taken.test_and_set()) error = std::current_exception();
      }
      void rethrow() const
      {
        if (error) std::rethrow_exception(error);
      }
    };

    // How many of the peptides of a build are at their final place, for a device that takes the first ones while the last ones are
    // still being compared (IndexRequest::made)
    class PeptidesMade
    {
    public:
      void ready(const size_t n) { set_(ready_, n); }
      void end(const size_t all) { set_(all_, all); }
      void giveUp() { set_(given_up_, true); } ///< (nothing after end())

      /// Waits until the first @p n of them are there, or all: their number if it is known, else SIZE_MAX
      size_t await(const size_t n)
      {
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait(lock, [&]() { return ready_ >= n || all_ != SIZE_MAX || given_up_; });
        if (all_ == SIZE_MAX && ready_ < n) throw std::runtime_error("the peptides were not made");
        return all_;
      }

    private:
      template <typename T>
      void set_(T& what, const T value)
      {
        {
          const std::lock_guard<std::mutex> lock(mutex_);
          what = value;
        }
        changed_.notify_all();
      }
      std::mutex mutex_;
      std::condition_variable changed_;
      size_t ready_ = 0, all_ = SIZE_MAX;
      bool given_up_ = false;
    };

    // Gives the memory pages of a large buffer back to the operating system with the OpenMP
    // threads, so that the deallocation that follows has no pages left to unmap. Unmapping the
    // ~2 GB of a proteome-wide index is otherwise a serial step of 0.2 - 0.4 s per search.
    // The content of the buffer is lost: the caller deallocates it right away and does not read
    // it before, so no result depends on this. Failing calls leave the pages to the deallocation.
    // Returns whether it released them (in a parallel region of its own).
    template <typename T>
    bool releasePagesInParallel(std::vector<T>& buffer)
    {
#if defined(__linux__) && defined(_OPENMP)
      static_assert(std::is_trivially_destructible<T>::value, "destructors would read the released pages");
      const std::uintptr_t page = static_cast<std::uintptr_t>(sysconf(_SC_PAGESIZE));
      const std::uintptr_t slice = (std::uintptr_t(32) << 20) / page * page;
      // whole pages inside the buffer only: its first and last page may hold other data
      const std::uintptr_t begin = (reinterpret_cast<std::uintptr_t>(buffer.data()) + page - 1) / page * page;
      const std::uintptr_t end = (reinterpret_cast<std::uintptr_t>(buffer.data()) + buffer.capacity() * sizeof(T)) / page * page;
      if (omp_get_max_threads() < 2 || omp_in_parallel() || end < begin + 2 * slice) { return false; }
      const SignedSize slices = static_cast<SignedSize>((end - begin + slice - 1) / slice);
      #pragma omp parallel for schedule(dynamic)
      for (SignedSize i = 0; i < slices; ++i)
      {
        const std::uintptr_t from = begin + static_cast<std::uintptr_t>(i) * slice;
        madvise(reinterpret_cast<void*>(from), std::min(slice, end - from), MADV_DONTNEED);
      }
      return true;
#else
      (void) buffer;
      return false;
#endif
    }

    // splitmix64's finalizer
    inline uint64_t mix64(uint64_t x)
    {
      x ^= x >> 30;
      x *= 0xBF58476D1CE4E5B9ull;
      x ^= x >> 27;
      x *= 0x94D049BB133111EBull;
      return x ^ (x >> 31);
    }

    // Asks Linux to back a large buffer with transparent huge pages (with THP in "madvise" mode, only buffers advised so
    // get them): writing it then takes a 512th of the page faults, and releasing it a fraction of the time. Only the
    // 2 MB pages inside the first @p count elements are advised (default: the size), and the caller writes them in order
    // from the start, so this backs at most one 2 MB page the buffer would not take anyway.
    template <typename T>
    void adviseHugePages(std::vector<T>& buffer, size_t count)
    {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
      constexpr std::uintptr_t huge_page = std::uintptr_t(2) << 20;
      const std::uintptr_t begin = (reinterpret_cast<std::uintptr_t>(buffer.data()) + huge_page - 1) / huge_page * huge_page;
      const std::uintptr_t end = (reinterpret_cast<std::uintptr_t>(buffer.data()) + count * sizeof(T)) / huge_page * huge_page;
      if (end > begin) { madvise(reinterpret_cast<void*>(begin), end - begin, MADV_HUGEPAGE); }
#else
      (void) buffer;
      (void) count;
#endif
    }

    template <typename T>
    void adviseHugePages(std::vector<T>& buffer)
    {
      adviseHugePages(buffer, buffer.size());
    }
  }

  void FragmentIndex::clear()
  {
    unique_keys_ = false;
    gpu_index_.reset();
    releasePagesInParallel(fi_fragments_);
    releasePagesInParallel(electron_fragments_);
    releasePagesInParallel(entry_words_);
    releasePagesInParallel(entry_lengths_);
    releasePagesInParallel(fi_peptides_);
    // swap-to-empty ensures the underlying heap capacity is actually released.
    // std::vector::clear() alone only resets size; capacity stays resident, which
    // defeats the M1 optimization of freeing the fragment index before downstream
    // PeptideIndexing / Aho-Corasick peaks (fi_fragments_ alone is hundreds of MB
    // on human-proteome builds). The swap idiom is the only portable way to force
    // deallocation across libstdc++/libc++/MSVC.
    std::vector<Fragment>().swap(fi_fragments_);
    std::vector<Fragment>().swap(electron_fragments_);
    std::vector<EntryWord>().swap(entry_words_);
    std::vector<EntryLength>().swap(entry_lengths_);
    std::vector<Peptide>().swap(fi_peptides_);
    std::vector<uint32_t>().swap(mass_bins_);
    std::vector<RemovedOccurrence>().swap(removed_occurrences_);
    occurrences_lost_ = false;
    std::vector<SpanRepeat_>().swap(span_repeats_);
    span_repeat_entries_ = 0;
    std::vector<float>().swap(bucket_min_mz_);
    std::vector<float>().swap(electron_bucket_min_mz_);
    directory_ = BucketDirectory_();
    electron_directory_ = BucketDirectory_();
    std::vector<uint32_t>().swap(protein_lengths_);
    is_build_ = false;
    without_fragments_ = false;
    fragment_bound_ = 0;
    host_ready_.on = false;
    host_begun_.on = false;
    abandon_host_.on = false;
    open_search_on_cpu_.on = false;
    open_search_gpus_.on = 0;
    entry_sites_ = false;
    packed_entries_ = false;
    mod_tables_initialized_ = false;
  }

  bool FragmentIndex::isProteinNTerminal_(const std::string& protein, Size start) const
  {
    return start == 0 || (clip_nterm_methionine_ && start == 1 && ! protein.empty() && protein[0] == 'M');
  }

  namespace
  {
    // AASequence::fromString(StringUtils::substr(protein, first, length)) without the string and its parsing when every
    // letter is an upper-case residue letter of ResidueDB (fromString maps those one by one to ResidueDB's residues:
    // nothing to trim, no 'n'/'c' terminus, no modification)
    AASequence unmodifiedSequence(const std::string& protein, size_t first, size_t length)
    {
      static const ResidueDB* rdb = ResidueDB::getInstance();
      if (first < protein.size())
      {
        const size_t n = std::min(length, protein.size() - first);
        std::vector<const Residue*> residues;
        residues.reserve(n);
        for (size_t i = 0; i < n; ++i)
        {
          const char c = protein[first + i];
          const Residue* r = (c >= 'A' && c <= 'Z') ? rdb->getResidue(c) : nullptr;
          if (r == nullptr) break;
          residues.push_back(r);
        }
        if (residues.size() == n && n > 0) return AASequence::fromResidues(std::move(residues));
      }
      return AASequence::fromString(StringUtils::substr(protein, first, length));
    }
  }

  AASequence FragmentIndex::reconstructModifiedSequence(
    const Peptide& peptide,
    std::span<const FASTAFile::FASTAEntry> fasta_entries) const
  {
    const string& protein_seq = fasta_entries[peptide.protein_idx].sequence;
    AASequence seq = unmodifiedSequence(protein_seq, peptide.sequence_.first, peptide.sequence_.second);

    const bool has_modifications = !(modifications_fixed_.empty() && modifications_variable_.empty());
    if (!has_modifications) return seq;

    // Apply fixed modifications at each residue
    for (size_t i = 0; i < seq.size(); ++i)
    {
      unsigned char aa = static_cast<unsigned char>(protein_seq[peptide.sequence_.first + i]);
      if (fixed_mod_residues_[aa] != nullptr)
      {
        seq.setModification(i, fixed_mod_residues_[aa]);
      }
      else if (fixed_mod_ptrs_[aa] != nullptr)
      {
        seq.setModification(i, fixed_mod_ptrs_[aa]);
      }
    }
    // Apply fixed terminal modifications
    if (fixed_nterm_mod_ptr_ != nullptr)
    {
      seq.setNTerminalModification(fixed_nterm_mod_ptr_);
    }
    if (fixed_cterm_mod_ptr_ != nullptr)
    {
      seq.setCTerminalModification(fixed_cterm_mod_ptr_);
    }

    // Apply variable modifications from bitmask.
    const uint32_t slot_bits = peptide.mod_bitmask_;
    if (slot_bits != 0)
    {
      const char* seq_ptr = protein_seq.c_str() + peptide.sequence_.first;
      size_t seq_len = peptide.sequence_.second;
      bool is_prot_nterm = isProteinNTerminal_(protein_seq, peptide.sequence_.first);
      bool is_prot_cterm = (peptide.sequence_.first + seq_len == protein_seq.size());
      ModSlot slots[MAX_MOD_SLOTS];
      size_t n_slots = buildModSlots_(seq_ptr, seq_len, slots, is_prot_nterm, is_prot_cterm);

      for (size_t s = 0; s < n_slots; ++s)
      {
        if (!(slot_bits & (1u << s))) continue;

        if (slots[s].position == ModSlot::NTERM_SLOT)
        {
          seq.setNTerminalModification(slots[s].mod_ptr);
        }
        else if (slots[s].position == ModSlot::CTERM_SLOT)
        {
          seq.setCTerminalModification(slots[s].mod_ptr);
        }
        else if (slots[s].residue != nullptr)
        {
          seq.setModification(slots[s].position, slots[s].residue);
        }
        else
        {
          seq.setModification(slots[s].position, slots[s].mod_ptr);
        }
      }
    }

    return seq;
  }

  bool FragmentIndex::reconstructModifiedResidues(const Peptide& peptide, std::span<const FASTAFile::FASTAEntry> fasta_entries,
                                                  std::vector<const Residue*>& residues, const ResidueModification*& n_term_mod,
                                                  const ResidueModification*& c_term_mod) const
  {
    // reconstructModifiedSequence() step by step, where it neither parses (unmodifiedSequence()) nor looks up a residue
    static const ResidueDB* rdb = ResidueDB::getInstance();
    const string& protein_seq = fasta_entries[peptide.protein_idx].sequence;
    const size_t first = peptide.sequence_.first;
    const size_t length = peptide.sequence_.second;
    if (length == 0 || first >= protein_seq.size() || length > protein_seq.size() - first) return false;
    residues.resize(length);
    for (size_t i = 0; i < length; ++i)
    {
      const char c = protein_seq[first + i];
      const Residue* r = (c >= 'A' && c <= 'Z') ? rdb->getResidue(c) : nullptr;
      if (r == nullptr) return false;
      residues[i] = r;
    }
    n_term_mod = nullptr;
    c_term_mod = nullptr;
    if (modifications_fixed_.empty() && modifications_variable_.empty()) return true;

    for (size_t i = 0; i < length; ++i)
    {
      const unsigned char aa = static_cast<unsigned char>(protein_seq[first + i]);
      if (fixed_mod_residues_[aa] != nullptr) residues[i] = fixed_mod_residues_[aa];
      else if (fixed_mod_ptrs_[aa] != nullptr) return false; // (a ResidueDB lookup)
    }
    if (fixed_nterm_mod_ptr_ != nullptr) n_term_mod = fixed_nterm_mod_ptr_;
    if (fixed_cterm_mod_ptr_ != nullptr) c_term_mod = fixed_cterm_mod_ptr_;

    const uint32_t slot_bits = peptide.mod_bitmask_;
    if (slot_bits != 0)
    {
      ModSlot slots[MAX_MOD_SLOTS];
      const size_t n_slots = buildModSlots_(protein_seq.c_str() + first, length, slots, isProteinNTerminal_(protein_seq, first),
                                            first + length == protein_seq.size());
      for (size_t s = 0; s < n_slots; ++s)
      {
        if (!(slot_bits & (1u << s))) continue;
        if (slots[s].position == ModSlot::NTERM_SLOT) n_term_mod = slots[s].mod_ptr;
        else if (slots[s].position == ModSlot::CTERM_SLOT) c_term_mod = slots[s].mod_ptr;
        else if (slots[s].residue != nullptr) residues[slots[s].position] = slots[s].residue;
        else return false; // (a ResidueDB lookup)
      }
    }
    return true;
  }

  int FragmentIndex::realizePrefixLength(const Peptide& mother,
                                         std::span<const FASTAFile::FASTAEntry> fasta_entries,
                                         double target_mh_plus,
                                         double tolerance_lower_magnitude,
                                         double tolerance_upper_magnitude,
                                         bool tolerance_ppm) const
  {
    if (!is_peptide_mass_mode_) return -1;

    const double tol_lo_da = tolerance_ppm
      ? (tolerance_lower_magnitude * std::max(target_mh_plus, 0.0) * 1e-6)
      : tolerance_lower_magnitude;
    const double tol_hi_da = tolerance_ppm
      ? (tolerance_upper_magnitude * std::max(target_mh_plus, 0.0) * 1e-6)
      : tolerance_upper_magnitude;

    // The prefixes of the mother of length k in [peptide_min_length_, mother length]: pick the length whose signed
    // delta (realized_mass - target) falls in [-tol_lo_da, +tol_hi_da] and is closest to the target in magnitude.
    // Asymmetric bounds preserve calibrated windows (e.g. [100 ppm, 5 ppm] after bias correction).
    double best_abs_delta = std::numeric_limits<double>::max();
    int best_length = -1;
    const char* sequence = fasta_entries[mother.protein_idx].sequence.c_str() + mother.sequence_.first;
    forEachPrefixMass_(sequence, mother.sequence_.second, [&](size_t length, double realized_mass)
    {
      if (length < peptide_min_length_) return true;
      const double delta = realized_mass - target_mh_plus;        // signed
      if (delta < -tol_lo_da || delta > tol_hi_da) return true;
      const double abs_delta = std::abs(delta);
      if (abs_delta < best_abs_delta)
      {
        best_abs_delta = abs_delta;
        best_length = static_cast<int>(length);
      }
      return true;
    });
    return best_length;
  }

  AASequence FragmentIndex::reconstructRealizedSubSequence(
      const Peptide& mother,
      std::span<const FASTAFile::FASTAEntry> fasta_entries,
      size_t realized_length,
      uint32_t subset_bitmask) const
  {
    const std::string& protein_seq = fasta_entries[mother.protein_idx].sequence;
    // the realized sub-peptide is the prefix [mother start, mother start + realized_length)
    const size_t realized_start = mother.sequence_.first;

    AASequence seq = unmodifiedSequence(protein_seq, realized_start, realized_length);

    const bool has_mods = !(modifications_fixed_.empty() && modifications_variable_.empty());
    if (!has_mods && subset_bitmask == 0) return seq;

    // Fixed residue mods — applied to every residue of the realized sub-peptide.
    for (size_t i = 0; i < seq.size(); ++i)
    {
      const unsigned char aa = static_cast<unsigned char>(protein_seq[realized_start + i]);
      if (fixed_mod_residues_[aa] != nullptr)
      {
        seq.setModification(i, fixed_mod_residues_[aa]);
      }
      else if (fixed_mod_ptrs_[aa] != nullptr)
      {
        seq.setModification(i, fixed_mod_ptrs_[aa]);
      }
    }
    if (fixed_nterm_mod_ptr_ != nullptr) seq.setNTerminalModification(fixed_nterm_mod_ptr_);
    if (fixed_cterm_mod_ptr_ != nullptr) seq.setCTerminalModification(fixed_cterm_mod_ptr_);

    // Variable modifications: the active slots of the realized sub-peptide
    if (subset_bitmask != 0)
    {
      const char* seq_ptr = protein_seq.c_str() + realized_start;
      const bool is_prot_nterm = isProteinNTerminal_(protein_seq, realized_start);
      const bool is_prot_cterm = (realized_start + realized_length == protein_seq.size());
      ModSlot slots[MAX_MOD_SLOTS];
      size_t n_slots = buildModSlots_(seq_ptr, realized_length, slots, is_prot_nterm, is_prot_cterm);

      for (size_t s = 0; s < n_slots; ++s)
      {
        if (!(subset_bitmask & (1u << s))) continue;
        if (slots[s].position == ModSlot::NTERM_SLOT)
        {
          seq.setNTerminalModification(slots[s].mod_ptr);
        }
        else if (slots[s].position == ModSlot::CTERM_SLOT)
        {
          seq.setCTerminalModification(slots[s].mod_ptr);
        }
        else if (slots[s].residue != nullptr)
        {
          seq.setModification(slots[s].position, slots[s].residue);
        }
        else
        {
          seq.setModification(slots[s].position, slots[s].mod_ptr);
        }
      }
    }

    return seq;
  }


#if defined(__GLIBCXX__) && defined(_OPENMP)
  namespace
  {
    // libstdc++'s std::sort (bits/stl_algo.h, std::__sort) is an introsort: __introsort_loop partitions a range
    // around the median of three elements, recurses into the right part, loops on the left part and stops at
    // ranges of at most _S_threshold = 16 elements (heap sort once 2 * floor(log2(n)) partitionings are nested);
    // one insertion sort over the whole range (__final_insertion_sort) finishes the job. The functions below make
    // the same comparisons and swaps, so they leave the same permutation - also among elements that compare
    // equal - but hand the right parts to OpenMP tasks:
    //  - a partitioning step reads and writes only its own range (the scans of __unguarded_partition are stopped
    //    by elements of the range), and the two parts are disjoint, so the order in which they are processed
    //    does not matter;
    //  - after the partitioning the ranges of <= 16 elements ("leaves") are in ascending order relative to each
    //    other, so the final insertion sort never moves an element across a leaf boundary: it is an insertion
    //    sort of each leaf, which can be done as soon as the leaf is known. (__insertion_sort, used for the first
    //    16 elements, and __unguarded_linear_insert differ in their comparisons, not in where an element ends up.)
    // Both points need what std::sort needs anyway: a comparison that is a strict weak ordering and has no state.
    constexpr std::ptrdiff_t STD_SORT_LEAF_SIZE = 16; // _S_threshold

    // std::__unguarded_partition(first + 1, last, first) on one thread, with the same swaps: as long as BLOCK elements
    // are left between the scans, the scans take BLOCK elements at a time from either end and note those they stop at,
    // without a branch per element; the k-th noted on the left is swapped with the k-th noted on the right, which
    // lies beyond it (see partitionLikeStdSortInParallel below). The scans then go on from the last swap, element by
    // element.
    template <typename T, typename Less>
    T* partitionLikeStdSortInBlocks(T* first, T* last, Less less)
    {
      constexpr int BLOCK = 64;
      const T& pivot = *first;
      T* lo = first + 1; // [lo, hi): not looked at yet
      T* hi = last;
      T* left_base = lo;
      T* right_base = hi;
      uint8_t left_stops[BLOCK], right_stops[BLOCK]; // offsets from left_base, and back from right_base
      int left_n = 0, left_i = 0, right_n = 0, right_i = 0;
      T* cut = first + 1; // where the scans go on after the blocks
      T* top = last;
      while (true)
      {
        if (left_i == left_n)
        {
          if (hi - lo < BLOCK) break;
          left_base = lo;
          left_n = left_i = 0;
          for (int i = 0; i < BLOCK; ++i)
          {
            left_stops[left_n] = static_cast<uint8_t>(i);
            left_n += !less(lo[i], pivot);
          }
          lo += BLOCK;
        }
        if (right_i == right_n)
        {
          if (hi - lo < BLOCK) break;
          right_base = hi - 1;
          right_n = right_i = 0;
          for (int i = 0; i < BLOCK; ++i)
          {
            right_stops[right_n] = static_cast<uint8_t>(i);
            right_n += !less(pivot, *(right_base - i));
          }
          hi -= BLOCK;
        }
        const int swaps = std::min(left_n - left_i, right_n - right_i);
        for (int t = 0; t < swaps; ++t) std::iter_swap(left_base + left_stops[left_i + t], right_base - right_stops[right_i + t]);
        if (swaps > 0)
        {
          cut = left_base + left_stops[left_i + swaps - 1] + 1;
          top = right_base - right_stops[right_i + swaps - 1];
        }
        left_i += swaps;
        right_i += swaps;
      }
      while (true)
      {
        while (less(*cut, pivot)) ++cut;
        --top;
        while (less(pivot, *top)) --top;
        if (!(cut < top)) return cut;
        std::iter_swap(cut, top);
        ++cut;
      }
    }

    // std::__unguarded_partition(first + 1, last, first) with the tasks of the OpenMP team, for large ranges, where its
    // sequential scans are the critical path of the sort. The scans swap the k-th element from the left that is not
    // less than the pivot (a_k) with the k-th element from the right that the pivot is not less than (b_k), for
    // k = 0, 1, ... while a_k < b_k, and stop at K, the first k with a_k >= b_k: the scan from the left stops at a_K or,
    // if that lies beyond, at b_{K-1}, which holds a_{K-1}'s element by then. (Each scan only passes elements it would
    // not stop at, which no swap has touched, up to the place of the last swap.) So the same swaps are found from the
    // counts of both kinds of elements: K is the largest k for which some position m has at least k of the first kind
    // left of it and k of the second kind from m on. Both kinds are marked in bit sets by one pass over the elements;
    // K, the a_k and b_k are then found in the bit sets. Returns where the scan from the left stops.
    template <typename T, typename Less>
    T* partitionLikeStdSortInParallel(T* first, T* last, Less less)
    {
      const T& pivot = *first; // not moved: the scans cover [first + 1, last)
      T* const begin = first + 1;
      constexpr std::ptrdiff_t chunk = std::ptrdiff_t(1) << 14; // elements; a multiple of 64
      constexpr std::ptrdiff_t chunk_words = chunk / 64;
      const std::ptrdiff_t n = last - begin;
      const std::ptrdiff_t num_chunks = (n + chunk - 1) / chunk;
      const std::ptrdiff_t num_words = (n + 63) / 64;
      // bit i of word w: the element begin[64 * w + i] stops the scan from the left / from the right; all written below.
      // left[c]: elements of the first kind in chunks [0, c); right[c]: of the second kind in chunks [c, num_chunks).
      // Without the memory (n / 4 bytes and more), on one thread: an exception must not leave the tasks.
      const std::unique_ptr<uint64_t[]> stops_left(new (std::nothrow) uint64_t[num_words]);
      const std::unique_ptr<uint64_t[]> stops_right(new (std::nothrow) uint64_t[num_words]);
      const std::unique_ptr<std::ptrdiff_t[]> left(new (std::nothrow) std::ptrdiff_t[num_chunks + 1]());
      const std::unique_ptr<std::ptrdiff_t[]> right(new (std::nothrow) std::ptrdiff_t[num_chunks + 1]());
      if (!stops_left || !stops_right || !left || !right) return partitionLikeStdSortInBlocks(first, last, less);
      #pragma omp taskloop grainsize(1) default(none) shared(left, right, stops_left, stops_right, pivot, less) firstprivate(begin, n, num_chunks, num_words, chunk_words)
      for (std::ptrdiff_t c = 0; c < num_chunks; ++c)
      {
        std::ptrdiff_t l = 0, r = 0;
        for (std::ptrdiff_t w = c * chunk_words; w < std::min(num_words, (c + 1) * chunk_words); ++w)
        {
          const T* const x = begin + 64 * w;
          const int bits = static_cast<int>(std::min<std::ptrdiff_t>(64, n - 64 * w));
          uint64_t lw = 0, rw = 0;
          for (int i = 0; i < bits; ++i)
          {
            lw |= uint64_t(!less(x[i], pivot)) << i;
            rw |= uint64_t(!less(pivot, x[i])) << i;
          }
          stops_left[w] = lw;
          stops_right[w] = rw;
          l += std::popcount(lw);
          r += std::popcount(rw);
        }
        left[c + 1] = l;
        right[c] = r;
      }
      for (std::ptrdiff_t c = 0; c < num_chunks; ++c) left[c + 1] += left[c];
      for (std::ptrdiff_t c = num_chunks; c-- > 0;) right[c] += right[c + 1];
      const auto bit = [](const std::unique_ptr<uint64_t[]>& set, std::ptrdiff_t i) { return std::ptrdiff_t((set[i >> 6] >> (i & 63)) & 1); };

      // K = max over m of min(#first kind in [begin, m), #second kind in [m, last)); the first count grows with m, the
      // second shrinks, so the maximum lies where they cross: in the chunk where the first passes the second, or at
      // one of its ends
      std::ptrdiff_t cross = 0; // first chunk boundary with left >= right
      while (cross < num_chunks && left[cross] < right[cross]) ++cross;
      std::ptrdiff_t K = std::min(left[cross], right[cross]);
      if (cross > 0)
      {
        std::ptrdiff_t l = left[cross - 1], r = right[cross - 1];
        K = std::max(K, std::min(l, r));
        for (std::ptrdiff_t i = (cross - 1) * chunk; i < std::min(n, cross * chunk); ++i)
        {
          l += bit(stops_left, i);
          r -= bit(stops_right, i);
          K = std::max(K, std::min(l, r));
        }
      }

      // a_k and b_k, as offsets from begin, found from the chunk counts and the bit sets (k < number of such elements;
      // otherwise n, and -1: no such element)
      const auto select = [](uint64_t word, std::ptrdiff_t r) // the r-th (from 0) set bit of word
      {
        for (; r > 0; --r) word &= word - 1;
        return std::countr_zero(word);
      };
      const auto a_at = [&](std::ptrdiff_t k) -> std::ptrdiff_t
      {
        if (k >= left[num_chunks]) return n;
        const std::ptrdiff_t c = std::upper_bound(left.get(), left.get() + num_chunks + 1, k) - left.get() - 1;
        std::ptrdiff_t seen = left[c];
        for (std::ptrdiff_t w = c * chunk_words;; ++w)
        {
          const std::ptrdiff_t count = std::popcount(stops_left[w]);
          if (seen + count > k) return 64 * w + select(stops_left[w], k - seen);
          seen += count;
        }
      };
      const auto b_at = [&](std::ptrdiff_t k) -> std::ptrdiff_t
      {
        if (k >= right[0]) return -1;
        // the chunk c with right[c + 1] <= k < right[c]
        const std::ptrdiff_t c = std::lower_bound(right.get(), right.get() + num_chunks + 1, k, std::greater<std::ptrdiff_t>()) - right.get() - 1;
        std::ptrdiff_t seen = right[c + 1];
        for (std::ptrdiff_t w = std::min(num_words, (c + 1) * chunk_words) - 1;; --w)
        {
          const std::ptrdiff_t count = std::popcount(stops_right[w]);
          if (seen + count > k) return 64 * w + select(stops_right[w], count - 1 - (k - seen));
          seen += count;
        }
      };
      T* const cut = begin + ((K == 0) ? a_at(0) : std::min(a_at(K), b_at(K - 1)));

      // the swaps, in blocks of consecutive k, each from its a_k and b_k on to the next set bits
      const std::ptrdiff_t block = std::max<std::ptrdiff_t>(chunk, (K + 255) / 256);
      const std::ptrdiff_t num_blocks = (K + block - 1) / block;
      #pragma omp taskloop grainsize(1) default(none) shared(stops_left, stops_right, a_at, b_at) firstprivate(begin, num_blocks, block, K)
      for (std::ptrdiff_t j = 0; j < num_blocks; ++j)
      {
        std::ptrdiff_t a = a_at(j * block);
        std::ptrdiff_t b = b_at(j * block);
        for (std::ptrdiff_t k = j * block;;)
        {
          std::iter_swap(begin + a, begin + b);
          if (++k == std::min(K, (j + 1) * block)) break;
          std::ptrdiff_t w = (a + 1) >> 6;
          uint64_t word = stops_left[w] & (~uint64_t(0) << ((a + 1) & 63));
          while (word == 0) word = stops_left[++w];
          a = 64 * w + std::countr_zero(word);
          w = (b - 1) >> 6;
          word = stops_right[w] & (~uint64_t(0) >> (63 - ((b - 1) & 63)));
          while (word == 0) word = stops_right[--w];
          b = 64 * w + 63 - std::countl_zero(word);
        }
      }
      return cut;
    }

    template <typename T, typename Less>
    void introsortLoopLikeStdSort(T* first, T* last, int depth_limit, Less less, std::ptrdiff_t min_task_size,
                                  std::ptrdiff_t min_parallel_partition)
    {
      while (last - first > STD_SORT_LEAF_SIZE)
      {
        if (depth_limit == 0)
        {
          // std::__partial_sort(first, last, last, comp) == __make_heap + __sort_heap; the range is sorted afterwards
          std::make_heap(first, last, less);
          std::sort_heap(first, last, less);
          return;
        }
        --depth_limit;
        // std::__unguarded_partition_pivot: __move_median_to_first(first, first + 1, mid, last - 1) ...
        T* const a = first + 1;
        T* const b = first + (last - first) / 2;
        T* const c = last - 1;
        if (less(*a, *b))
        {
          if (less(*b, *c)) std::iter_swap(first, b);
          else if (less(*a, *c)) std::iter_swap(first, c);
          else std::iter_swap(first, a);
        }
        else if (less(*a, *c)) std::iter_swap(first, a);
        else if (less(*b, *c)) std::iter_swap(first, c);
        else std::iter_swap(first, b);
        // ... and __unguarded_partition(first + 1, last, pivot = first)
        T* const cut = (last - first > min_parallel_partition) ? partitionLikeStdSortInParallel(first, last, less)
                                                               : partitionLikeStdSortInBlocks(first, last, less);
        // right part [cut, last): recursion in std::sort, a task here if it is large enough to be worth one
        if (last - cut > min_task_size)
        {
          #pragma omp task default(none) firstprivate(cut, last, depth_limit, less, min_task_size, min_parallel_partition)
          introsortLoopLikeStdSort(cut, last, depth_limit, less, min_task_size, min_parallel_partition);
        }
        else
        {
          introsortLoopLikeStdSort(cut, last, depth_limit, less, min_task_size, min_parallel_partition);
        }
        last = cut; // left part [first, cut): next iteration
      }
      // leaf: the part of __final_insertion_sort that concerns [first, last)
      for (T* i = first + 1; i < last; ++i)
      {
        T value = std::move(*i);
        T* pos = i;
        for (; pos != first && less(value, *(pos - 1)); --pos) *pos = std::move(*(pos - 1));
        *pos = std::move(value);
      }
    }
  } // namespace
#endif

  void FragmentIndex::sortPeptides_(std::vector<Peptide>& peptides, size_t min_task_size, size_t min_parallel_partition)
  {
    const auto by_mz_then_protein = [](const Peptide& a, const Peptide& b)
    {
      return std::tie(a.precursor_mz_, a.protein_idx) < std::tie(b.precursor_mz_, b.protein_idx);
    };
#if defined(__GLIBCXX__) && defined(_OPENMP)
    // Relies on libstdc++'s std::sort algorithm (see introsortLoopLikeStdSort); FragmentIndex_test compares the two.
    // Any other standard library, and a small input, gets the plain std::sort call.
    if (peptides.size() > min_task_size)
    {
      Peptide* const first = peptides.data();
      Peptide* const last = first + peptides.size();
      const int depth_limit = 2 * (static_cast<int>(std::bit_width(peptides.size())) - 1); // std::__lg(n) * 2
      const std::ptrdiff_t min_size = static_cast<std::ptrdiff_t>(min_task_size);
      const std::ptrdiff_t min_parallel = static_cast<std::ptrdiff_t>(std::min<size_t>(min_parallel_partition, PTRDIFF_MAX));
      // The bits of a float without sign bit that is not NaN (every precursor_mz_ that generatePeptides() computes) order
      // like its value, so its bits and protein_idx in one unsigned integer compare as the pair does: the same
      // comparisons, the same swaps, with one integer comparison each.
      uint32_t max_mz_bits = 0;
      #pragma omp parallel for reduction(max : max_mz_bits)
      for (SignedSize i = 0; i < static_cast<SignedSize>(peptides.size()); ++i)
      {
        max_mz_bits = std::max(max_mz_bits, std::bit_cast<uint32_t>(peptides[i].precursor_mz_));
      }
      const auto by_key = [](const Peptide& a, const Peptide& b)
      {
        return ((uint64_t(std::bit_cast<uint32_t>(a.precursor_mz_)) << 32) | a.protein_idx)
               < ((uint64_t(std::bit_cast<uint32_t>(b.precursor_mz_)) << 32) | b.protein_idx);
      };
      constexpr uint32_t infinity_bits = 0x7F800000; // larger: NaN, or the sign bit set
      #pragma omp parallel
      #pragma omp single nowait
      {
        if (max_mz_bits <= infinity_bits) { introsortLoopLikeStdSort(first, last, depth_limit, by_key, min_size, min_parallel); }
        else { introsortLoopLikeStdSort(first, last, depth_limit, by_mz_then_protein, min_size, min_parallel); }
      }
      return;
    }
#else
    (void)min_task_size;
    (void)min_parallel_partition;
#endif
    std::sort(peptides.begin(), peptides.end(), by_mz_then_protein);
  }

  void FragmentIndex::generateMothers_(std::span<const FASTAFile::FASTAEntry> fasta_entries)
  {
    // Residue-mass table already initialized by the caller (generatePeptides).
    // Still need the modification tables for fixed-mod deltas.
    if (!(modifications_fixed_.empty() && modifications_variable_.empty()))
    {
      initModificationTables_();
    }

    std::atomic<size_t> skipped_peptides{0};

    OPENMS_LOG_INFO << "Generating mother peptides..." << std::endl;

#ifdef _OPENMP
    const int num_threads = omp_get_max_threads();
#else
    const int num_threads = 1;
#endif
    vector<vector<Peptide>> thread_peptides(num_threads);

    // Mother mass = water + proton + sum(residue_masses + fixed residue-mod deltas)
    //             + fixed_nterm_delta + fixed_cterm_delta
    //
    // The heaviest prefix of a mother is the mother itself: a mother lighter than peptide:min_mass even with the
    // largest sum of variable modification deltas holds no sub-peptide of the searched mass range.
    static const double water = Residue::getInternalToFull().getMonoWeight();
    const double base_sum_constants = water + Constants::PROTON_MASS_U
                                      + fixed_nterm_delta_ + fixed_cterm_delta_;
    const std::array<bool, 256>& indexable = indexableResidues();

    // The proteins in contiguous parts, one per thread, cut as the static schedule of an omp for cuts them (the first
    // num_proteins % num_threads parts get one protein more). The buffer of a part holds one mother per residue of its
    // proteins, which no protein exceeds (one mother per start position at most), so it never grows and is written in
    // order from the start. It is reserved here, before the parallel region: an allocation that fails then throws out
    // of build() as before, whereas an exception inside a parallel region ends the process. reserve() does not touch
    // the pages, so the thread that fills a buffer still first-touches it. The order of the mothers before the sort
    // below does not matter for the output: it differs between thread counts already, which give identical results.
    const SignedSize num_proteins = static_cast<SignedSize>(fasta_entries.size());
    const SignedSize quotient = num_proteins / num_threads;
    const SignedSize remainder = num_proteins % num_threads;
    std::vector<SignedSize> part_begin(num_threads + 1); // part_begin[num_threads] == num_proteins
    for (int part = 0; part <= num_threads; ++part) part_begin[part] = part * quotient + std::min<SignedSize>(part, remainder);
    for (int part = 0; part < num_threads; ++part)
    {
      size_t residues = 0;
      for (SignedSize protein_idx = part_begin[part]; protein_idx < part_begin[part + 1]; ++protein_idx) residues += fasta_entries[protein_idx].sequence.size();
      thread_peptides[part].reserve(residues);
      adviseHugePages(thread_peptides[part], thread_peptides[part].capacity()); // filled from the start by emplace_back()
    }

    // Nothing in the region allocates (every emplace_back() stays within the reserved capacity), so nothing in it throws.
    #pragma omp parallel for schedule(static, 1)
    for (int part = 0; part < num_threads; ++part)
    {
      for (SignedSize protein_idx = part_begin[part]; protein_idx < part_begin[part + 1]; ++protein_idx)
      {
        const FASTAFile::FASTAEntry& protein = fasta_entries[protein_idx];
        const std::string& seq = protein.sequence;
        const size_t L = seq.size();
        if (L < peptide_min_length_) continue;

        // Position of the first residue at or after `from` that cannot be indexed
        // (X/B/Z, a stop codon or any other symbol), or npos.
        auto findUnindexable = [&seq, &indexable](size_t from)
        {
          for (size_t i = from; i < seq.size(); ++i)
          {
            if (!indexable[static_cast<unsigned char>(seq[i])]) return i;
          }
          return std::string::npos;
        };

        // Honor peptide:max_size=0 as "no maximum" (the documented semantics of
        // the fragment-index path). Using raw peptide_max_length_ in std::min would give
        // length 0 and an empty peptide-mass index.
        const size_t effective_max_length = (peptide_max_length_ == 0) ? L : peptide_max_length_;

        // Mass-compute + filter + emit. No residue check here: the dispatch below
        // either calls sweepSpan(0, L) on a protein that can be indexed as a whole
        // or splits at X/B/Z, stop codons and other symbols, so span boundaries
        // structurally prevent any such residue from reaching this lambda.
        auto emitMother = [&](size_t start, size_t length)
        {
          if (length == 0 || length < peptide_min_length_) return;
          const char* seq_ptr = seq.c_str() + start;

          double mass = base_sum_constants;
          for (size_t k = 0; k < length; ++k)
          {
            const unsigned char aa = static_cast<unsigned char>(seq_ptr[k]);
            mass += residue_mass_table_[aa] + fixed_mod_deltas_[aa];
          }
          if (mass + max_mod_shift_ < peptide_min_mass_ - 1.0) return;

          thread_peptides[part].emplace_back(
              static_cast<UInt32>(protein_idx),
              0u,
              std::make_pair(static_cast<uint16_t>(start), static_cast<uint16_t>(length)),
              static_cast<float>(mass));
        };

        // One mother at every position i in [s, e - min_length], length capped at
        // effective_max_length and at the span end: every sub-peptide of the span is a prefix of the mother at its start.
        auto sweepSpan = [&](size_t s, size_t e)
        {
          if (e <= s || e - s < peptide_min_length_)
          {
            if (e > s) skipped_peptides.fetch_add(1);
            return;
          }
          for (size_t i = s; i + peptide_min_length_ <= e; ++i)
          {
            emitMother(i, std::min<size_t>(effective_max_length, e - i));
          }
        };

        // No X/B/Z (or stop codon, or other symbol) anywhere: sweep the whole
        // protein as a single span. Otherwise: split into contiguous unambiguous
        // spans and sweep each, so that a mother ends before such a residue (issue #9192 item 2).
        const size_t first_bad = findUnindexable(0);
        if (first_bad == std::string::npos)
        {
          sweepSpan(0, L);
        }
        else
        {
          size_t p = 0;
          size_t bad = first_bad;
          while (true)
          {
            sweepSpan(p, bad);
            p = bad + 1;
            if (p >= L) break;  // protein ended with X/B/Z — no tail span
            bad = findUnindexable(p);
            if (bad == std::string::npos) { sweepSpan(p, L); break; }  // last span — no more X/B/Z
          }
        }
      }
    } // parallel for over the parts

    // Merge the per-thread buffers in thread order, as generatePeptides() does: Peptide() writes nothing, so the resize
    // only allocates, and each thread copies (and first touches) the part that it generated, instead of one thread
    // inserting all of them (half a GB of mothers for a 30 M-residue database).
    std::vector<size_t> merge_offsets(num_threads + 1, fi_peptides_.size());
    for (int t = 0; t < num_threads; ++t) merge_offsets[t + 1] = merge_offsets[t] + thread_peptides[t].size();
    fi_peptides_.resize(merge_offsets[num_threads]);
    adviseHugePages(fi_peptides_);
    #pragma omp parallel for schedule(static, 1)
    for (int t = 0; t < num_threads; ++t)
    {
      std::copy(thread_peptides[t].begin(), thread_peptides[t].end(), fi_peptides_.begin() + merge_offsets[t]);
      vector<Peptide>().swap(thread_peptides[t]);
    }

    // By mass, which makes the order independent of the threads (and the mothers of the prefixes of one precursor
    // window lie closer together than in protein order)
    OPENMS_LOG_INFO << "Sorting mother peptides..." << std::endl;
    sortPeptides_(fi_peptides_);

    OPENMS_LOG_INFO << "Generated " << fi_peptides_.size() << " mothers ("
                    << skipped_peptides.load() << " spans skipped — shorter than peptide:min_size)." << std::endl;
  }

  namespace
  {
    // Fully specific digest of a non-empty @p seq with an EnzymaticDigestion::SimpleCleavageRule, without regex, substr
    // copy or std::set.
    // Appends to @p out exactly the (start, length) spans, in the same order, that generatePeptides() otherwise gets
    // from EnzymaticDigestion::digestUnmodified() followed by its initial-Met-loss block:
    //  - tokenize_() yields 0 and every position 0 < p < size matched by the (zero-width) regex,
    //  - digestAfterTokenize_() emits the products with 0, then 1, 2, ... missed cleavages, each from N- to C-terminus,
    //  - the Met-loss block appends the N-terminal products of seq.substr(1) not yet present as (1, length).
    // @p sites is scratch space (kept by the caller to avoid an allocation per protein).
    void digestSimpleCleavage(const EnzymaticDigestion::SimpleCleavageRule& rule, const std::string& seq, size_t missed_cleavages,
                              size_t min_length, size_t max_length, bool clip_nterm_methionine,
                              std::vector<size_t>& sites, std::vector<std::pair<size_t, size_t>>& out)
    {
      const size_t n = seq.size();
      sites.clear();
      sites.push_back(0);
      for (size_t p = 1; p < n; ++p)
      {
        if (rule.cleavesBetween(seq[p - 1], seq[p])) sites.push_back(p);
      }
      const size_t count = sites.size();
      sites.push_back(n); // sentinel: the last product of every missed-cleavage level ends at the sequence end

      // digestUnmodified(): a maximum of 0 or beyond the sequence length means "no upper limit"
      const auto upper_limit = [max_length](size_t length) { return (max_length == 0 || max_length > length) ? length : max_length; };
      if (n >= min_length)
      {
        const size_t max_len = upper_limit(n);
        for (size_t mc = 0; mc <= missed_cleavages && mc < count; ++mc)
        {
          for (size_t j = 1; j + mc <= count; ++j)
          {
            const size_t l = sites[j + mc] - sites[j - 1];
            if (l >= min_length && l <= max_len) out.emplace_back(sites[j - 1], l);
          }
        }
      }

      // Initial-Met loss. Removing the first residue moves every cleavage site p >= 2 to p - 1 (the rule only looks
      // at the residues next to a site) and turns a site at 1 into the new start, so the N-terminal products of
      // seq.substr(1) end at the sites behind position 1 (or at the sequence end).
      if (clip_nterm_methionine && n > 1 && seq[0] == 'M' && n - 1 >= min_length)
      {
        const size_t n_spans = out.size();
        const size_t first = (sites[1] == 1) ? 2 : 1;     // index of the first site (or the end) behind position 1
        const size_t clipped_count = count - (first - 1); // number of sites of seq.substr(1), including its start
        const size_t max_len = upper_limit(n - 1);
        for (size_t mc = 0; mc <= missed_cleavages && mc < clipped_count; ++mc)
        {
          const size_t l = sites[first + mc] - 1;
          if (l < min_length || l > max_len) continue;
          // spans starting at 1 exist already only if 1 is a cleavage site (enzyme cleaving after M)
          const auto spans_end = out.begin() + n_spans;
          if (first == 2 && std::find(out.begin(), spans_end, std::make_pair(size_t(1), l)) != spans_end) continue;
          out.emplace_back(1, l);
        }
      }
    }

    // Variable-modification slots of a peptide that are enumerated (bits 0..30 of mod_bitmask_); the peptide-mass query
    // enumerates the same ones.
    constexpr size_t MAX_ENUMERATED_SLOTS = 31;

    // Which sequences estimateSize() samples: std::hash as libstdc++ has it (MurmurHash64A), written out, as other standard
    // libraries have others. The sample, and with it the number of parts planned, is then the same on every platform.
    uint64_t sampleHash(const std::string_view sequence)
    {
      constexpr uint64_t factor = 0xc6a4a7935bd1e995ull;
      const size_t whole = sequence.size() / 8 * 8;
      uint64_t hash = 0xc70f6907ull ^ (sequence.size() * factor);
      for (size_t i = 0; i < whole; i += 8)
      {
        uint64_t word;
        std::memcpy(&word, sequence.data() + i, 8);
        word *= factor;
        hash = (hash ^ ((word ^ (word >> 47)) * factor)) * factor;
      }
      if (whole < sequence.size())
      {
        uint64_t word = 0;
        for (size_t i = sequence.size(); i-- > whole;) word = word << 8 | static_cast<unsigned char>(sequence[i]);
        hash = (hash ^ word) * factor;
      }
      hash = (hash ^ (hash >> 47)) * factor;
      return hash ^ (hash >> 47);
    }

    // The smallest x' >= x with at most max_set_bits bits set, or a value >= end if there is none below end
    // (end <= 2^32). Every number in [x, x + lowest set bit of x) keeps all bits of x and has at least as many set;
    // so while x has too many, the next candidate is x plus its lowest set bit.
    uint64_t nextSubsetWithin(uint64_t x, size_t max_set_bits, uint64_t end)
    {
      while (x < end && static_cast<size_t>(std::popcount(x)) > max_set_bits) x += x & (~x + 1);
      return x;
    }

    // Orders every run of peptides with equal (precursor_mz_, protein_idx) in @p peptides (sorted by that key) by
    // (start, length, mod_bitmask_), which no two peptides of one protein share. The runs are independent: the
    // @p num_chunks chunks, each moved to the start of a run, are ordered in parallel, and a thread that is done with
    // a chunk takes the next one (schedule(dynamic)), so that the threads share the work when chunks differ in cost.
    void orderRunsByPosition(std::vector<FragmentIndex::Peptide>& peptides, size_t num_chunks)
    {
      using Peptide = FragmentIndex::Peptide;
      const auto same_run = [](const Peptide& a, const Peptide& b)
      {
        return a.precursor_mz_ == b.precursor_mz_ && a.protein_idx == b.protein_idx;
      };
      const auto by_position = [](const Peptide& a, const Peptide& b)
      {
        return std::tie(a.sequence_.first, a.sequence_.second, a.mod_bitmask_)
               < std::tie(b.sequence_.first, b.sequence_.second, b.mod_bitmask_);
      };
      const size_t n = peptides.size();
      num_chunks = std::max<size_t>(1, std::min(num_chunks, n));
      // Chunk c starts at the first run that starts at or after n * c / num_chunks (a run longer than a chunk leaves
      // the chunks it covers empty), so that no run is split between two chunks
      std::vector<size_t> chunk_start(num_chunks + 1, n);
      for (size_t c = 0; c < num_chunks; ++c)
      {
        size_t s = n * c / num_chunks;
        while (s > 0 && s < n && same_run(peptides[s - 1], peptides[s])) ++s;
        chunk_start[c] = s;
      }
      #pragma omp parallel for schedule(dynamic)
      for (SignedSize c = 0; c < static_cast<SignedSize>(num_chunks); ++c)
      {
        const size_t end = chunk_start[c + 1];
        for (size_t b = chunk_start[c]; b < end;)
        {
          size_t e = b + 1;
          while (e < end && same_run(peptides[b], peptides[e])) ++e;
          if (e - b > 1) std::sort(peptides.begin() + b, peptides.begin() + e, by_position);
          b = e;
        }
      }
    }

    // The peptides of a build, each written straight to its place by mass. They are made twice, unit by unit (a range of proteins):
    // first counted in narrow bins of the mass, then written into buckets of neighbouring bins, where each unit has a place of its
    // own. A bucket then holds its peptides by unit, in the order in which the units made them, and fits the cache of the thread
    // that sorts it. Equal masses share a bucket. So the peptides are in memory once, and no pass goes over all of them together.
    class MassBuckets
    {
    public:
      using Peptide = FragmentIndex::Peptide;
      static constexpr size_t BINS = size_t(1) << 16;

      /// Masses from @p lowest (not negative) to @p highest
      MassBuckets(const size_t units, const float lowest, const float highest, const size_t limit) :
        lowest_(lowest), per_mass_(static_cast<float>(BINS) / std::max(highest - lowest, 1.0f)),
        counts_(units), remaining_(units, limit), limit_(limit) {}

      /// The bin of @p mz: grows with it
      size_t bin(const float mz) const { return std::min(static_cast<size_t>((mz - lowest_) * per_mass_), BINS - 1); }

      struct LimitExceeded {};

      class Counter
      {
      public:
        Counter(uint32_t* bins, size_t& budget) : bins_(bins), budget_(budget), remaining_(budget) {}
        Counter(const Counter&) = delete;
        Counter& operator=(const Counter&) = delete;
        ~Counter() { budget_ = remaining_; }

        void add(const size_t bin)
        {
          if (remaining_ == 0) throw LimitExceeded{};
          --remaining_;
          ++bins_[bin]; // (a unit's total cannot exceed UINT32_MAX)
        }

        void remove(const size_t bin)
        {
          if (bins_[bin] == 0)
          {
            throw std::logic_error("FragmentIndex: repeated peptide was not counted in its mass bin.");
          }
          --bins_[bin];
          ++remaining_;
        }

      private:
        uint32_t* bins_;
        size_t& budget_;
        size_t remaining_; ///< kept local to the worker until it completes this unit
      };

      /// The peptides of @p unit in each bin, counted in two passes by one worker at a time.
      Counter count(const size_t unit, bool first_pass = false)
      {
        if (first_pass) counts_[unit].assign(BINS, 0);
        return {counts_[unit].data(), remaining_[unit]};
      }

      /// After the count: assigns each unit its places. No places if the total exceeds the limit.
      std::optional<size_t> place()
      {
        size_t all = 0;
        for (const size_t remaining : remaining_)
        {
          const size_t counted = limit_ - remaining;
          if (counted > limit_ - all) return std::nullopt;
          all += counted;
        }
        std::vector<size_t> total(BINS, 0);
        const SignedSize units = static_cast<SignedSize>(counts_.size());
        constexpr SignedSize BLOCK = 1024; // of bins
        #pragma omp parallel for schedule(static)
        for (SignedSize b = 0; b < static_cast<SignedSize>(BINS) / BLOCK; ++b)
        {
          for (SignedSize u = 0; u < units; ++u)
          {
            for (SignedSize i = b * BLOCK; i < (b + 1) * BLOCK; ++i) total[i] += counts_[u][i];
          }
        }
        const size_t most = std::max<size_t>(size_t(1) << 16, all / 8192); // of a bucket of several bins: 1 MB
        bucket_of_.assign(BINS, 0);
        start_.assign(1, 0);
        size_t position = 0;
        for (size_t i = 0; i < BINS; ++i)
        {
          if (position > start_.back() && position + total[i] - start_.back() > most) start_.push_back(position);
          bucket_of_[i] = static_cast<uint32_t>(start_.size() - 1);
          position += total[i];
        }
        start_.push_back(position);
        places_.resize(counts_.size() * buckets());
        #pragma omp parallel for schedule(static)
        for (SignedSize u = 0; u < units; ++u)
        {
          size_t* const places = places_.data() + u * buckets();
          std::fill(places, places + buckets(), 0);
          for (size_t i = 0; i < BINS; ++i) places[bucket_of_[i]] += counts_[u][i];
          std::vector<uint32_t>().swap(counts_[u]);
        }
        #pragma omp parallel for schedule(static)
        for (SignedSize b = 0; b < static_cast<SignedSize>(buckets()); ++b)
        {
          size_t next = start_[b];
          for (SignedSize u = 0; u < units; ++u) next += std::exchange(places_[u * buckets() + b], next);
        }
        return all;
      }

      size_t buckets() const { return start_.size() - 1; }
      /// Where each starts, and the end
      const std::vector<size_t>& starts() const { return start_; }

      /// Writes the peptides of a unit, a few of each bucket at a time (a write per peptide would cost a cache miss each)
      class Writer
      {
      public:
        Writer(const MassBuckets& buckets, Peptide* const peptides) :
          to_(buckets), peptides_(peptides), few_(FEW * buckets.buckets()), kept_(buckets.buckets(), 0), next_(buckets.buckets()) {}
        void start(const size_t unit)
        {
          const size_t bins = to_.buckets();
          const size_t* const begin = to_.places_.data() + unit * bins;
          std::copy_n(begin, bins, next_.begin());
          ends_ = unit + 1 == to_.counts_.size() ? to_.start_.data() + 1 : begin + bins;
        }
        void add(const Peptide& peptide)
        {
          const size_t bucket = to_.bucket_of_[to_.bin(peptide.precursor_mz_)];
          few_[bucket * FEW + kept_[bucket]] = peptide;
          if (++kept_[bucket] == FEW) flush(bucket);
        }
        void finish()
        {
          for (size_t bucket = 0; bucket < kept_.size(); ++bucket)
          {
            if (kept_[bucket] > 0) flush(bucket);
            if (next_[bucket] != ends_[bucket]) throw std::logic_error("FragmentIndex: fewer peptides written than counted for a mass bucket.");
          }
        }

      private:
        static constexpr size_t FEW = 4;
        void flush(const size_t bucket)
        {
          if (kept_[bucket] > ends_[bucket] - next_[bucket])
          {
            throw std::logic_error("FragmentIndex: more peptides written than counted for a mass bucket.");
          }
          std::copy_n(few_.data() + bucket * FEW, kept_[bucket], peptides_ + next_[bucket]);
          next_[bucket] += kept_[bucket];
          kept_[bucket] = 0;
        }
        const MassBuckets& to_;
        Peptide* const peptides_;
        std::vector<Peptide> few_;
        std::vector<uint8_t> kept_;
        std::vector<size_t> next_;
        const size_t* ends_ = nullptr; ///< exclusive end of the unit's writes in each bucket
      };

      /// Sorts the @p n peptides from @p first by (precursor_mz_, protein_idx, start, length, mod_bitmask_)
      struct Sorter
      {
        std::vector<Peptide> sorted;
        std::vector<uint32_t> next;

        void operator()(Peptide* const first, const size_t n)
        {
          const auto bits = [](const Peptide& p) { return std::bit_cast<uint32_t>(p.precursor_mz_); }; // (they order like the masses, none of which is negative)
          const auto by_position = [](const Peptide& a, const Peptide& b)
          {
            return std::tie(a.protein_idx, a.sequence_.first, a.sequence_.second, a.mod_bitmask_) < std::tie(b.protein_idx, b.sequence_.first, b.sequence_.second, b.mod_bitmask_);
          };
          uint32_t lowest = UINT32_MAX, highest = 0;
          for (size_t i = 0; i < n; ++i)
          {
            lowest = std::min(lowest, bits(first[i]));
            highest = std::max(highest, bits(first[i]));
          }
          if (n < 2) return;
          if (highest - lowest > 4 * n)
          {
            std::sort(first, first + n, [&](const Peptide& a, const Peptide& b) { return bits(a) != bits(b) ? bits(a) < bits(b) : by_position(a, b); });
            return;
          }
          // A bucket spans few different masses: a stable counting sort by them. The peptides of one mass then mostly have their order.
          next.assign(size_t(highest - lowest) + 2, 0);
          for (size_t i = 0; i < n; ++i) ++next[bits(first[i]) - lowest + 1];
          std::partial_sum(next.begin(), next.end(), next.begin());
          if (sorted.size() < n) sorted.resize(n);
          for (size_t i = 0; i < n; ++i) sorted[next[bits(first[i]) - lowest]++] = first[i];
          for (size_t begin = 0; begin < n;)
          {
            const size_t end = next[bits(sorted[begin]) - lowest]; // (moved on to that of the next mass)
            if (!std::is_sorted(sorted.begin() + begin, sorted.begin() + end, by_position)) std::sort(sorted.begin() + begin, sorted.begin() + end, by_position);
            begin = end;
          }
          std::copy_n(sorted.begin(), n, first);
        }
      };

    private:
      const float lowest_, per_mass_;
      std::vector<std::vector<uint32_t>> counts_; ///< [unit][bin]
      std::vector<size_t> remaining_; ///< per-unit count budget, shared by its two passes
      size_t limit_; ///< maximum possible number of entries for the whole list
      std::vector<uint32_t> bucket_of_; ///< [bin]
      std::vector<size_t> start_;       ///< [bucket], and the end
      std::vector<size_t> places_;      ///< [unit * buckets + bucket]: of the next peptide
    };

    void sortBuckets(std::vector<FragmentIndex::Peptide>& peptides, const std::vector<size_t>& starts)
    {
      const SignedSize buckets = static_cast<SignedSize>(starts.size()) - 1;
      RegionError error;
      #pragma omp parallel
      {
        MassBuckets::Sorter sort;
        #pragma omp for schedule(dynamic)
        for (SignedSize bucket = 0; bucket < buckets; ++bucket)
        try
        {
          sort(peptides.data() + starts[bucket], starts[bucket + 1] - starts[bucket]);
        }
        catch (...)
        {
          error.keep();
        }
      }
      error.rethrow();
    }

    size_t countResidues(std::span<const FASTAFile::FASTAEntry> db, const Size first, const Size last)
    {
      size_t residues = 0;
#pragma omp parallel for schedule(static) reduction(+: residues) if (last - first >= 4096)
      for (SignedSize i = static_cast<SignedSize>(first); i < static_cast<SignedSize>(last); ++i) { residues += db[i].sequence.size(); }
      return residues;
    }
  } // namespace

  void FragmentIndex::generatePeptides(std::span<const FASTAFile::FASTAEntry> fasta_entries)
  {
    enumerate_(fasta_entries, 0, fasta_entries.size(), nullptr);
  }

  void FragmentIndex::initFixedResidueMasses_()
  {
    fixed_residue_masses_ = residue_mass_table_;
    for (size_t aa = 0; aa < fixed_residue_masses_.size(); ++aa)
    {
      if (fixed_mod_deltas_[aa] != 0.0) fixed_residue_masses_[aa] += fixed_mod_deltas_[aa];
    }
  }

  VerSEResources::SearchSize FragmentIndex::estimateSize(std::span<const FASTAFile::FASTAEntry> db, const Size first, Size last, const MSExperiment* const spectra,
                                                         VerSEResources::ProteinShares* const shares)
  {
    constexpr size_t SAMPLED_RESIDUES = 250'000; // the peptides of about so many are generated
    constexpr size_t SAMPLED_PEPTIDES = 100'000; // the fragments of about so many of these are counted
    clear();
    VerSEResources::SearchSize size;
    last = std::min(last, db.size());
    size.residues = countResidues(db, first, last);
    if (shares != nullptr) { *shares = {}; }
    estimate_stride_ = std::max<size_t>(1, size.residues / SAMPLED_RESIDUES);
    {
      struct Reset { size_t& stride; VerSEResources::ProteinShares*& shares; ~Reset() { stride = 0; shares = nullptr; } } reset{estimate_stride_, estimate_shares_}; // (also if it throws)
      estimate_shares_ = shares;
      enumerate_(db, first, last, nullptr);
      size.peptides = fi_peptides_.size() * estimate_stride_;
      size.repeats = span_repeat_entries_ * estimate_stride_;
      if (shares != nullptr)
      {
        shares->holders.resize(std::max<size_t>(2, shares->holders.size()));
        shares->holders[1] += fi_peptides_.size(); // (enumerate_() took those of several proteins from it)
        // A repeated sequence counts for the first of its proteins. (Of a large database, proteins 2^20 apart are counted together,
        // which hardly matters for a sample.)
        std::vector<uint32_t> of_protein(std::bit_ceil(std::min(last - first, size_t(1) << 20)));
        for (const Peptide& peptide : fi_peptides_)
        {
          const size_t count = ++of_protein[peptide.protein_idx & (of_protein.size() - 1)];
          shares->most = std::max(shares->most, count);
          shares->squares += 2 * count - 1;
        }
      }
      std::vector<std::pair<float, float>> windows;
      if (spectra != nullptr && !precursorWindows_(*spectra, false, windows, getTolerances())) { size.candidates = std::numeric_limits<double>::infinity(); }
      for (const auto& [lo, hi] : windows)
      {
        const auto from = std::lower_bound(fi_peptides_.begin(), fi_peptides_.end(), lo, [](const Peptide& a, float b) { return a.precursor_mz_ < b; });
        const auto to = std::upper_bound(from, fi_peptides_.end(), hi, [](float b, const Peptide& a) { return b < a.precursor_mz_; });
        size.candidates += double(to - from) * double(estimate_stride_);
      }
    }

    struct Counter
    {
      size_t fragments = 0;
      void emplace_back(UInt32, float) { ++fragments; }
    } counter;
    initFixedResidueMasses_();
    std::vector<double> mod_masses;
    const size_t step = fi_peptides_.size() / SAMPLED_PEPTIDES + 1;
    size_t counted = 0;
    for (size_t i = 0; i < fi_peptides_.size(); i += step, ++counted) generatePeptidoformFragments_(counter, counter, db, i, mod_masses);
    if (counted > 0) size.fragments = static_cast<size_t>(double(size.peptides) * double(counter.fragments) / double(counted));
    clear();
    return size;
  }

  namespace
  {
    /// Whether the main memory holds the fragment index of the device (Metal). Where the GPU may take less than is to stay free
    /// beside that index (Macs with 8 GB), it gets none, and no parts are made for it.
    bool deviceIndexInMemory([[maybe_unused]] const size_t test_memory)
    {
#if defined(WITH_CUDA) || defined(WITH_METAL)
      if constexpr (VerSEResources::GPU_SHARES_MEMORY)
      {
        const size_t memory = test_memory != std::numeric_limits<size_t>::max() ? test_memory : Internal::GPU::FragmentCounter::freeMemory(0);
        return memory > VerSEResources::GPU_INDEX_KEEP_FREE;
      }
#endif
      return false;
    }
  }

  Size FragmentIndex::databaseParts(const std::function<VerSEResources::SearchSize(Size)>& largest_part, const size_t memory_whole, const size_t memory_parts,
                                    size_t& index_memory, size_t* by_total, const size_t reserve, const bool parts_for_index, bool* const on_gpu) const
  {
    if (by_total != nullptr) *by_total = 0;
    // A small index fits the CPU at least: decided without a GPU call (startGPUContext() makes the context meanwhile)
    const VerSEResources::SearchSize size = largest_part(1);
    const bool always = param_.getValue("gpu") == "always";
    const size_t host_memory = VerSEResources::indexMemory(size, false);
    index_memory = host_memory;
    if (!always && gpuTestHooks_().card_cores == 0 && index_memory <= std::min(memory_whole, size_t(8) << 30)) return 1;
    const auto parts = [&](size_t* const total)
    {
      const bool device_index = !isOpenSearchMode_() && gpuTestHooks_().device_index != 0 && unsuitedForGPUIndex_().empty();
      // More parts than the memory asks for only where each then has a fragment index on the device
      const bool for_index = parts_for_index && device_index;
      std::function<bool(const VerSEResources::SearchSize&)> index_fits;
      const std::function<bool(const VerSEResources::SearchSize&)> gpu_holds = gpuHolds_(size, total, for_index ? &index_fits : nullptr);
      index_memory = !isOpenSearchMode_() && gpu_holds && gpu_holds(size) ? VerSEResources::indexMemory(size, true) : host_memory;
      const Size n = VerSEResources::databaseParts(largest_part, memory_whole, memory_parts, !isOpenSearchMode_(), gpu_holds, always,
                                                   device_index && deviceIndexInMemory(gpuTestHooks_().total_memory), reserve, index_fits); // (the main memory holds it in any case)
      if (on_gpu != nullptr) *on_gpu = n > 1 && gpu_holds && gpu_holds(largest_part(n));
      return n;
    };
    // (what the main memory holds in parts only is not asked for the devices that one index needs: the search in parts takes all)
    if (by_total != nullptr && !isOpenSearchMode_() && VerSEResources::indexMemory(size, true) > memory_whole) return parts(nullptr);
    const Size by_quarter = parts(by_total);
    if (by_total == nullptr || *by_total == 0 || by_quarter == 1) return by_quarter;
    // The quarter of the device holds the search, but the memory of the host does not hold its index in one part: the
    // parts have to fit the free memory of the device as well, which the build of a part does not ask again for
    *by_total = 0;
    return parts(nullptr);
  }

  bool FragmentIndex::lowMemoryFindsSame() const
  {
    const PeptidoformRendering_ rendering = peptidoformRendering_();
    return rendering.runs_hold_peptidoforms && rendering.unique_variable_renderings;
  }

  size_t FragmentIndex::partMemory(const VerSEResources::SearchSize& part, bool& on_gpu) const
  {
    const std::function<bool(const VerSEResources::SearchSize&)> gpu_holds = gpuHolds_(part, nullptr, nullptr);
    on_gpu = !isOpenSearchMode_() && gpu_holds && gpu_holds(part);
    if (!on_gpu) return VerSEResources::indexMemory(part, false);
    const bool device_index = gpuTestHooks_().device_index != 0 && unsuitedForGPUIndex_().empty() && deviceIndexInMemory(gpuTestHooks_().total_memory); // (as in databaseParts())
    return VerSEResources::indexMemory(part, true) + (device_index ? VerSEResources::deviceIndexMemory(part) : 0);
  }

  void FragmentIndex::enumerate_(std::span<const FASTAFile::FASTAEntry> fasta_entries,
                                 Size first, Size last, const DigestBatch* owners, vector<size_t>* const unsorted,
                                 const size_t max_peptides)
  {
      mass_bins_.clear(); // (of the peptides before; build() fills it again)
      initResidueMassTable_();

      // Peptide-mass mode dispatch: for non-specific searches with low_memory, switch to
      // mother-peptide indexing instead of the O(L^2) sub-peptide enumeration below.
      // The peptide-mass path has its own mod-table init; everything else (fragment emission,
      // query layer, build-level bucketing) reads the populated fi_peptides_ uniformly.
      if (is_peptide_mass_mode_)
      {
        generateMothers_(fasta_entries);
        return;
      }

      const bool has_modifications = !(modifications_fixed_.empty() && modifications_variable_.empty());
      const bool has_variable_mods = !modifications_variable_.empty();

      if (has_modifications)
      {
        initModificationTables_();
      }

      size_t skipped_peptides = 0;
      size_t capped_peptides = 0; // peptides with more variable-modification slots than MAX_ENUMERATED_SLOTS

      ProteaseDigestion digestor;
      digestor.setEnzyme(digestion_enzyme_);
      digestor.setMissedCleavages(missed_cleavages_);
      digestor.setSpecificity(enzyme_specificity_);

      // Regex-free digest for fully specific searches with a simple cleavage rule (same spans, same order);
      // every other enzyme / specificity keeps using the library digest.
      const std::optional<EnzymaticDigestion::SimpleCleavageRule> cleavage_rule =
        (enzyme_specificity_ == EnzymaticDigestion::SPEC_FULL && digestor.getEnzymeName() != EnzymaticDigestion::UnspecificCleavage)
          ? EnzymaticDigestion::SimpleCleavageRule::parse(ProteaseDB::getInstance()->getEnzyme(digestion_enzyme_)->getRegEx())
          : std::nullopt;

      if (estimate_stride_ == 0) OPENMS_LOG_INFO << "Generating peptides..." << std::endl;

      // Per-thread peptide vectors to avoid omp critical
#ifdef _OPENMP
      const int num_threads = omp_get_max_threads();
#else
      const int num_threads = 1;
#endif
      // One cache line per thread: emplace_back() rewrites the vector's end pointer for every peptide, and adjacent
      // std::vector objects (24 bytes each) would make the threads bounce the same line back and forth.
      struct alignas(64) PaddedPeptides : vector<Peptide> {};
      vector<PaddedPeptides> thread_peptides(num_threads);
      // A build writes the entries straight to their place by mass (MassBuckets). The samples of estimateSize(), the parts of a mass
      // partition and peptides added to others go through thread_peptides.
      const bool direct = owners == nullptr && estimate_stride_ == 0 && fi_peptides_.empty() && peptide_min_mass_ >= 0.0f
                          && peptide_max_mass_ < std::numeric_limits<float>::infinity();
      // A tryptic digest with two missed cleavages yields about one peptide per three residues. Reserving one per two
      // spares the per-thread vectors their reallocation copies in the common case; untouched pages cost nothing.
      const size_t total_residues = countResidues(fasta_entries, first, last);
      const size_t est_per_thread = std::max((last - first) * 5, total_residues / 2) / num_threads + 1;
      for (int t = 0; t < num_threads && !direct; ++t)
      {
        thread_peptides[t].reserve(est_per_thread);
        adviseHugePages(thread_peptides[t], thread_peptides[t].capacity()); // filled from the start by emplace_back()
      }

      const std::array<bool, 256>& indexable = indexableResidues();
      const auto is_unindexable = [&indexable](char c) { return !indexable[static_cast<unsigned char>(c)]; };

      // Compute base precursor mass from lookup table (includes fixed mod deltas)
      const auto base_mass_of = [&](const char* seq_ptr, const size_t seq_len)
      {
        static const double water = Residue::getInternalToFull().getMonoWeight();
        double base_mass = water + Constants::PROTON_MASS_U + fixed_nterm_delta_ + fixed_cterm_delta_;
        for (size_t i = 0; i < seq_len; ++i)
        {
          base_mass += residue_mass_table_[static_cast<unsigned char>(seq_ptr[i])]
                     + fixed_mod_deltas_[static_cast<unsigned char>(seq_ptr[i])];
        }
        return base_mass;
      };

      // peptide:deduplicate: spans with the same residues and protein-terminal context get the same entries (their masses
      // and buildModSlots_() depend on nothing else). Collapsed, only the first of them in (protein, start) order, whose
      // entries build() would keep, gets entries; the others are recorded in span_repeats_ (getProteinOccurrences()).
      // Only the spans with at least span_collapse_min_subsets_ subsets of modification slots are collapsed: finding the
      // repeats of the other spans takes longer than generating their few entries and having build() remove the
      // repeats. build() also removes the repeats of a peptidoform among spans of different context.
      const bool dedup_spans = deduplicate_ && peptidoformRendering_().runs_hold_peptidoforms;
      struct Span
      {
        uint64_t key; // hash of the residues and the context
        UInt32 protein;
        uint16_t start, length;
      };
      vector<vector<Span>> thread_spans(dedup_spans ? num_threads : 0); // the spans to collapse
      span_repeats_.clear();
      span_repeat_entries_ = 0;
      // num_subsets[n]: the subsets of n modification slots with at most max_variable_mods_per_peptide_ slots. A span
      // with n slots has that many entries unless slots exclude each other or masses are out of range.
      std::array<uint64_t, MAX_ENUMERATED_SLOTS + 1> num_subsets;
      for (size_t n = 0; n <= MAX_ENUMERATED_SLOTS; ++n)
      {
        num_subsets[n] = 0;
        uint64_t choices = 1; // of k slots out of n
        for (size_t k = 0; k <= std::min(n, max_variable_mods_per_peptide_); ++k)
        {
          num_subsets[n] += choices;
          choices = choices * (n - k) / (k + 1);
        }
      }
      // The variable modifications shift the mass of a span by at least min_shift and at most max_shift: a span outside
      // of the peptide mass range by more has no entries. (The masses of the entries are compared as float, and summed
      // up in another order: 0.01.)
      double min_shift = 0.0, max_shift = 0.0;
      const auto widen = [&](const vector<VarModEntry>& entries)
      {
        for (const VarModEntry& entry : entries)
        {
          min_shift = std::min(min_shift, entry.delta_mass * max_variable_mods_per_peptide_);
          max_shift = std::max(max_shift, entry.delta_mass * max_variable_mods_per_peptide_);
        }
      };
      widen(variable_nterm_mods_);
      widen(variable_cterm_mods_);
      for (const vector<VarModEntry>& entries : variable_mod_table_) widen(entries);
      const auto out_of_mass_range = [&](const double base_mass)
      {
        return static_cast<float>(base_mass + max_shift + 0.01) < peptide_min_mass_ || static_cast<float>(base_mass + min_shift - 0.01) > peptide_max_mass_;
      };

      // The entries of a span of mass @p base_mass with @p n_slots modification slots, to add(bit mask, m/z)
      const auto for_each_entry = [&](const double base_mass, const ModSlot* const slots, size_t n_slots, const auto& add)
      {
          // Bitmask-based variable modification enumeration
          n_slots = std::min(n_slots, MAX_ENUMERATED_SLOTS); // buildModSlots_() stops at MAX_MOD_SLOTS; the first 31 slots keep their bits
          if (n_slots > 0)
          {
            // Pre-compute which slots share a position (conflict groups)
            // Build position-to-slot mapping for conflict detection
            // Two slots conflict if they map to the same residue position
            // (mutually exclusive: at most one variable mod per position)
            uint32_t conflict_mask[MAX_MOD_SLOTS] = {};
            for (size_t a = 0; a < n_slots; ++a)
            {
              for (size_t b = a + 1; b < n_slots; ++b)
              {
                if (slots[a].position == slots[b].position)
                {
                  conflict_mask[a] |= (1u << b);
                  conflict_mask[b] |= (1u << a);
                }
              }
            }

            // Enumerate the slot subsets with at most max_variable_mods_per_peptide_ slots, in increasing bitmask
            // order (the emission order fixes the order of equal-mass variants in the index). nextSubsetWithin()
            // skips the subsets with more slots instead of visiting all 2^n_slots of them.
            const uint64_t end_bitmask = uint64_t{1} << n_slots;
            for (uint64_t subset = 0; subset < end_bitmask; subset = nextSubsetWithin(subset + 1, max_variable_mods_per_peptide_, end_bitmask))
            {
              const uint32_t bitmask = static_cast<uint32_t>(subset);

              // Check position conflicts: no two set bits can map to the same position
              bool conflict = false;
              for (uint32_t set = bitmask; set != 0 && !conflict; set &= set - 1) // (conflict_mask[s] holds no bit s)
              {
                conflict = (bitmask & conflict_mask[std::countr_zero(set)]) != 0;
              }
              if (conflict) continue;

              // Compute variant precursor mass
              double variant_mass = base_mass;
              for (uint32_t set = bitmask; set != 0; set &= set - 1) variant_mass += slots[std::countr_zero(set)].delta_mass;

              float mz = static_cast<float>(variant_mass);
              if (peptide_min_mass_ <= mz && mz <= peptide_max_mass_) add(bitmask, mz);
            }
            return;
          }
          // No variable mod sites on this peptide: just the fixed-mod (or unmodified) version
          float mz = static_cast<float>(base_mass);
          if (peptide_min_mass_ <= mz && mz <= peptide_max_mass_) add(uint32_t(0), mz);
      };
      const auto span_key = [&](const std::string& protein, const size_t start, const size_t seq_len)
      {
        return std::hash<std::string_view>{}(std::string_view(protein.data() + start, seq_len))
               ^ ((uint64_t(isProteinNTerminal_(protein, start)) << 1 | uint64_t(start + seq_len == protein.size())) * 0x9E3779B97F4A7C15ull);
      };

      // The entries of the span [start, start + seq_len) of protein protein_idx, appended to thread_peptides[tid]. A span
      // to collapse (collapsible, with at least span_collapse_min_subsets_ subsets) is appended to thread_spans[tid] instead.
      const auto emit_entries = [&](const int tid, const SignedSize protein_idx, const size_t start, const size_t seq_len, const bool collapsible)
      {
        const FASTAFile::FASTAEntry& protein = fasta_entries[protein_idx];
        const char* seq_ptr = protein.sequence.c_str() + start;
        const double base_mass = base_mass_of(seq_ptr, seq_len);
        if (out_of_mass_range(base_mass)) return;

        ModSlot slots[MAX_MOD_SLOTS];
        const size_t n_slots = !has_variable_mods ? 0 : buildModSlots_(seq_ptr, seq_len, slots, isProteinNTerminal_(protein.sequence, start), start + seq_len == protein.sequence.size());
        if (collapsible && (estimate_stride_ > 0 || num_subsets[std::min(n_slots, MAX_ENUMERATED_SLOTS)] >= span_collapse_min_subsets_))
        {
          thread_spans[tid].push_back({span_key(protein.sequence, start, seq_len), static_cast<UInt32>(protein_idx), static_cast<uint16_t>(start), static_cast<uint16_t>(seq_len)});
          return;
        }
        if (n_slots > MAX_ENUMERATED_SLOTS)
        {
          #pragma omp atomic
          capped_peptides++;
        }
        for_each_entry(base_mass, slots, n_slots, [&](const uint32_t bitmask, const float mz)
        {
          thread_peptides[tid].emplace_back(static_cast<UInt32>(protein_idx), bitmask, std::make_pair(static_cast<uint16_t>(start), static_cast<uint16_t>(seq_len)), mz);
        });
      };

      // Every span within the limits of the length is a peptide
      const bool nonspecific = !cleavage_rule && (enzyme_specificity_ == EnzymaticDigestion::SPEC_NONE || digestor.getEnzymeName() == EnzymaticDigestion::UnspecificCleavage);
      const auto longest_at = [&](const std::string& sequence, const size_t start)
      {
        return std::min(peptide_max_length_ == 0 ? sequence.size() : peptide_max_length_, sequence.size() - start);
      };
      // estimateSize(): the sample is one of start positions then, all or none of those with the same first residues (and so all repeats of
      // each sequence), which takes a small part of the time of hashing every span
      const bool sample_starts = nonspecific && owners == nullptr && estimate_stride_ > 1 && peptide_min_length_ >= 6;

      const auto digest = [&](const SignedSize protein_idx, vector<pair<size_t, size_t>>& digested_peptides, vector<size_t>& cleavage_sites)
      {
        digested_peptides.clear();
        const FASTAFile::FASTAEntry& protein = fasta_entries[protein_idx];
        if (owners) digested_peptides = (*owners)[protein_idx - first];
        else if (sample_starts)
        {
          for (size_t start = 0; start + peptide_min_length_ <= protein.sequence.size(); ++start)
          {
            if (sampleHash(std::string_view(protein.sequence.data() + start, peptide_min_length_)) % estimate_stride_ != 0) continue;
            for (size_t length = peptide_min_length_; length <= longest_at(protein.sequence, start); ++length) digested_peptides.emplace_back(start, length);
          }
        }
        else if (cleavage_rule && !protein.sequence.empty())
        {
          digestSimpleCleavage(*cleavage_rule, protein.sequence, missed_cleavages_, peptide_min_length_, peptide_max_length_,
                               clip_nterm_methionine_, cleavage_sites, digested_peptides);
        }
        else
        {
          digestor.digestUnmodified(protein.sequence, digested_peptides, peptide_min_length_, peptide_max_length_);
          if (clip_nterm_methionine_ && protein.sequence.size() > 1 && protein.sequence[0] == 'M'
              && enzyme_specificity_ != EnzymaticDigestion::SPEC_NONE)
          {
            // Digest the mature sequence separately so length and missed-cleavage limits
            // apply AFTER loss of the initial Met. Keep only its N-terminal spans:
            // internal peptides already exist in the ordinary digest.
            vector<pair<size_t, size_t>> clipped_peptides;
            digestor.digestUnmodified(protein.sequence.substr(1), clipped_peptides, peptide_min_length_, peptide_max_length_);
            std::set<size_t> existing_lengths;
            for (const auto& span : digested_peptides)
            {
              if (span.first == 1) { existing_lengths.insert(span.second); }
            }
            for (const auto& span : clipped_peptides)
            {
              if (span.first == 0 && existing_lengths.insert(span.second).second) { digested_peptides.emplace_back(1, span.second); }
            }
          }
        }
      };

      // Without a cleavage rule, the spans of a start position are prefixes of each other: their masses are partial sums, and their
      // slots, unless a C-terminal one can be among them, the first ones of the longest
      const bool prefixes = direct && nonspecific && peptide_min_length_ > 0
                            && variable_cterm_mods_.empty()
                            && std::all_of(variable_mod_table_.begin(), variable_mod_table_.end(), [](const vector<VarModEntry>& entries)
                               {
                                 return std::none_of(entries.begin(), entries.end(), [](const VarModEntry& entry)
                                 { return entry.term_spec == ResidueModification::C_TERM || entry.term_spec == ResidueModification::PROTEIN_C_TERM; });
                               });
      // The spans of protein protein_idx that can have entries, to visit(start, length, mass, slots, their number); counts those that
      // hold a symbol which cannot be indexed. The same spans as the loop over thread_peptides takes.
      struct Digest
      {
        vector<pair<size_t, size_t>> peptides;
        vector<size_t> cleavage_sites;
        size_t skipped = 0;
      };
      const auto for_each_span = [&](const SignedSize protein_idx, Digest& scratch, const auto& visit)
      {
        const std::string& sequence = fasta_entries[protein_idx].sequence;
        ModSlot slots[MAX_MOD_SLOTS];
        if (!prefixes)
        {
          digest(protein_idx, scratch.peptides, scratch.cleavage_sites);
          for (const auto& [start, length] : scratch.peptides)
          {
            const std::string_view sub(sequence.data() + start, length);
            if (std::any_of(sub.begin(), sub.end(), is_unindexable))
            {
              ++scratch.skipped;
              continue;
            }
            if (!matchesMotif_(sub.data(), sub.size())) continue; // peptide:motif
            const double base_mass = base_mass_of(sub.data(), length);
            if (out_of_mass_range(base_mass)) continue;
            const size_t n_slots = !has_variable_mods ? 0 : buildModSlots_(sub.data(), length, slots, isProteinNTerminal_(sequence, start), start + length == sequence.size());
            visit(start, length, base_mass, slots, n_slots);
          }
          return;
        }
        size_t bad = 0; // the first position from start on that cannot be indexed
        for (size_t start = 0; start + peptide_min_length_ <= sequence.size(); ++start)
        {
          const char* const residues = sequence.data() + start;
          const size_t most = longest_at(sequence, start);
          if (most < peptide_min_length_) break;
          for (bad = std::max(bad, start); bad < sequence.size() && !is_unindexable(sequence[bad]);) ++bad;
          const size_t indexable_length = std::min(most, bad - start);
          scratch.skipped += most - std::max(indexable_length, peptide_min_length_ - 1);
          if (indexable_length < peptide_min_length_) continue;
          const size_t all_slots = has_variable_mods ? buildModSlots_(residues, indexable_length, slots, isProteinNTerminal_(sequence, start), false) : 0;
          size_t n_slots = 0;
          double mass = base_mass_of(residues, 0);
          for (size_t length = 1; length <= indexable_length; ++length)
          {
            const unsigned char aa = static_cast<unsigned char>(residues[length - 1]);
            mass += residue_mass_table_[aa] + fixed_mod_deltas_[aa]; // (as base_mass_of())
            while (n_slots < all_slots && (slots[n_slots].position == ModSlot::NTERM_SLOT || slots[n_slots].position < length)) ++n_slots;
            if (length < peptide_min_length_ || !matchesMotif_(residues, length) || out_of_mass_range(mass)) continue;
            visit(start, length, mass, slots, n_slots);
          }
        }
      };
      const auto collapsible = [&](const size_t n_slots)
      {
        return dedup_spans && num_subsets[std::min(n_slots, MAX_ENUMERATED_SLOTS)] >= span_collapse_min_subsets_;
      };
      const SignedSize num_units = direct ? static_cast<SignedSize>(std::max<size_t>(1, std::min<size_t>(last - first, 3 * static_cast<size_t>(num_threads)))) : 0;
      const auto unit_begin = [&](const SignedSize unit) { return static_cast<SignedSize>(first + (last - first) * unit / std::max<SignedSize>(1, num_units)); };
      std::optional<MassBuckets> buckets;
      RegionError digest_error;
      std::atomic<bool> over_limit {false};
      const auto reject_count = [&]()
      {
        if (max_peptides == std::numeric_limits<size_t>::max())
        {
          throw Exception::InvalidParameter(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION,
            "The database has more peptides than one fragment index holds (2^32). Search it in parts ('database:chunk_size').");
        }
      };
      // For an unrestricted build, count a span while its mass and slots are available, then
      // revisit only the duplicates. With an explicit limit, count only the retained spans.
      bool defer_collapsible = max_peptides != std::numeric_limits<size_t>::max();
      const auto count_direct = [&]()
      {
        const size_t limit = std::min<size_t>(max_peptides, UINT32_MAX);
        buckets.emplace(static_cast<size_t>(num_units), peptide_min_mass_, peptide_max_mass_, limit);
        #pragma omp parallel
        {
#ifdef _OPENMP
          const int tid = omp_get_thread_num();
#else
          const int tid = 0;
#endif
          Digest scratch;
          size_t capped = 0;
          #pragma omp for schedule(dynamic)
          for (SignedSize unit = 0; unit < num_units; ++unit)
          try
          {
            if (over_limit.load(std::memory_order_relaxed)) continue;
            auto count = buckets->count(static_cast<size_t>(unit), true);
            for (SignedSize protein_idx = unit_begin(unit); protein_idx < unit_begin(unit + 1); ++protein_idx)
            {
              for_each_span(protein_idx, scratch, [&](const size_t start, const size_t length, const double mass, const ModSlot* const slots, const size_t n_slots)
              {
                if (collapsible(n_slots))
                {
                  thread_spans[tid].push_back({span_key(fasta_entries[protein_idx].sequence, start, length), static_cast<UInt32>(protein_idx), static_cast<uint16_t>(start), static_cast<uint16_t>(length)});
                  if (defer_collapsible) return;
                }
                for_each_entry(mass, slots, n_slots, [&](uint32_t, const float mz) { count.add(buckets->bin(mz)); });
                if (n_slots > MAX_ENUMERATED_SLOTS) ++capped;
              });
            }
          }
          catch (const MassBuckets::LimitExceeded&)
          {
            over_limit.store(true, std::memory_order_relaxed);
          }
          catch (...)
          {
            digest_error.keep();
          }
          #pragma omp atomic
          skipped_peptides += scratch.skipped;
          #pragma omp atomic
          capped_peptides += capped;
        }
      };
      if (direct)
      {
        count_direct();
        digest_error.rethrow();
        if (over_limit && !defer_collapsible && dedup_spans)
        {
          // A raw unit may overflow even though its collapsed count fits. Start again with
          // retained-only counting so that repeated spans never cause a false rejection.
          defer_collapsible = true;
          for (auto& spans : thread_spans) spans.clear();
          skipped_peptides = capped_peptides = 0;
          over_limit.store(false, std::memory_order_relaxed);
          count_direct();
        }
      }
      vector<pair<size_t, size_t>> digested_peptides;
      vector<size_t> cleavage_sites;
      #pragma omp parallel for private(digested_peptides, cleavage_sites)
      for (SignedSize protein_idx = first; protein_idx < (direct ? static_cast<SignedSize>(first) : (SignedSize)last); ++protein_idx)
      try
      {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        digest(protein_idx, digested_peptides, cleavage_sites);
        const FASTAFile::FASTAEntry& protein = fasta_entries[protein_idx];

        // getProteinOccurrences() relies on this loop treating spans with equal residues alike: whether a span is
        // skipped and which entries it gets depend on its residues only (and, for protein-terminal modifications,
        // which hasProteinOccurrences() excludes, on its position in the protein).
        for (const pair<size_t, size_t>& digested_peptide : digested_peptides)
        {
          // skip peptides containing unknown or ambiguous AA codes (X, B, Z), stop codons ('*')
          // or other symbols
          {
            const std::string_view sub(protein.sequence.data() + digested_peptide.first, digested_peptide.second);
            // estimateSize(): a sample of the sequences, all repeats of each
            if (estimate_stride_ > 1 && !sample_starts && sampleHash(sub) % estimate_stride_ != 0) continue;
            if (std::any_of(sub.begin(), sub.end(), is_unindexable))
            {
              #pragma omp atomic
              skipped_peptides++;
              continue;
            }
            if (!matchesMotif_(sub.data(), sub.size())) continue; // peptide:motif
          }

          emit_entries(tid, protein_idx, digested_peptide.first, digested_peptide.second, dedup_spans);
        }
      }
      catch (...)
      {
        digest_error.keep();
      }
      digest_error.rethrow();
      if (over_limit)
      {
        reject_count();
        return;
      }
      vector<SpanRepeat_> dropped; // direct: the repeated spans, by unit
      // direct: the spans kept of the collapsible ones, with the number of their repeats, by thread and unit: their entries
      // are counted after this
      struct KeptSpan
      {
        UInt32 protein, repeats;
        uint16_t start, length;
      };
      vector<vector<vector<KeptSpan>>> thread_kept(direct && dedup_spans && defer_collapsible ? num_threads : 0, vector<vector<KeptSpan>>(num_units));
      if (dedup_spans)
      {
        size_t num_spans = 0;
        for (const vector<Span>& part : thread_spans) num_spans += part.size();
        // Chunks of whole keys, by the first bits of the key: each is sorted and searched for repeats by one thread. Not one
        // parallel sort of all spans (boost's block_indirect_sort): next to the reads and searches of other files that took
        // several times as long, and a different time in every run.
        const int chunk_bits = std::max(1, static_cast<int>(std::bit_width(std::min<size_t>(num_spans, 64 * static_cast<size_t>(num_threads)))));
        const size_t num_chunks = size_t(1) << chunk_bits;
        const auto chunk_of = [chunk_bits](const Span& span) { return static_cast<size_t>(span.key >> (64 - chunk_bits)); };
        vector<size_t> positions(static_cast<size_t>(num_threads) * num_chunks, 0); // of each thread's next span in each chunk; first their numbers
        #pragma omp parallel for schedule(static, 1)
        for (int t = 0; t < num_threads; ++t)
        {
          for (const Span& span : thread_spans[t]) ++positions[t * num_chunks + chunk_of(span)];
        }
        vector<size_t> chunk_start(num_chunks + 1, num_spans);
        size_t position = 0;
        for (size_t c = 0; c < num_chunks; ++c)
        {
          chunk_start[c] = position;
          for (int t = 0; t < num_threads; ++t)
          {
            size_t& next = positions[t * num_chunks + c];
            const size_t count = next;
            next = position;
            position += count;
          }
        }
        auto spans = std::make_unique_for_overwrite<Span[]>(num_spans);
        #pragma omp parallel for schedule(static, 1)
        for (int t = 0; t < num_threads; ++t)
        {
          for (const Span& span : thread_spans[t]) spans[positions[t * num_chunks + chunk_of(span)]++] = span;
          vector<Span>().swap(thread_spans[t]);
        }
        vector<vector<SpanRepeat_>> chunk_repeats(num_chunks);
        vector<vector<size_t>> thread_holders(num_threads); // estimateSize(): [m]: the entries of the spans that m proteins hold
        size_t num_repeats = 0, num_collapsed = 0;
        RegionError span_error;
        #pragma omp parallel
        {
#ifdef _OPENMP
          const int tid = omp_get_thread_num();
#else
          const int tid = 0;
#endif
          struct Kept
          {
            size_t position, entries; // in spans; the number of its entries
            UInt32 protein;           // the last one that holds it, of so many
            size_t holders;
            size_t unit, index;       // direct: its place in thread_kept[tid]
          };
          vector<Kept> kept; // the distinct spans of the current key
          vector<size_t> holders; // of the thread
          size_t suppressed = 0; // entries the repeated spans would have had (estimateSize(): those that a build generates)
          size_t collapsed = 0;  // entries of the spans whose repeats get none in a build
          size_t repeats = 0;
          #pragma omp for schedule(dynamic)
          for (SignedSize c = 0; c < static_cast<SignedSize>(num_chunks); ++c)
          try
          {
            // The spans of a key together, each key's in (protein, start) order: the first of every group of equal spans is kept
            std::sort(spans.get() + chunk_start[c], spans.get() + chunk_start[c + 1], [](const Span& a, const Span& b)
              { return std::tie(a.key, a.protein, a.start) < std::tie(b.key, b.protein, b.start); });
            for (size_t i = chunk_start[c]; i < chunk_start[c + 1]; ++i)
            {
              const Span& span = spans[i];
              if (i == chunk_start[c] || span.key != spans[i - 1].key) { kept.clear(); }
              const std::string& protein = fasta_entries[span.protein].sequence;
              const bool nterm = isProteinNTerminal_(protein, span.start);
              const bool cterm = span.start + span.length == protein.size();
              bool repeated = false;
              for (Kept& same : kept)
              {
                const Span& first = spans[same.position];
                const std::string& first_protein = fasta_entries[first.protein].sequence;
                if (first.length == span.length && std::memcmp(first_protein.data() + first.start, protein.data() + span.start, span.length) == 0
                    && isProteinNTerminal_(first_protein, first.start) == nterm && (first.start + first.length == first_protein.size()) == cterm)
                {
                  if (!occurrences_lost_ || direct) chunk_repeats[c].push_back({first.protein, span.protein, first.start, span.start, span.length});
                  ++repeats;
                  if (!thread_kept.empty()) ++thread_kept[tid][same.unit][same.index].repeats;
                  if (estimate_stride_ == 0 || same.entries < span_collapse_min_subsets_) { suppressed += same.entries; }
                  if (estimate_shares_ != nullptr && span.protein != same.protein)
                  {
                    if (holders.size() < same.holders + 2) { holders.resize(same.holders + 2); }
                    holders[same.holders] -= same.entries; // (not counted as those of one protein: modulo 2^64)
                    holders[++same.holders] += same.entries;
                    same.protein = span.protein;
                  }
                  repeated = true;
                  break;
                }
              }
              if (repeated) continue;
              const size_t before = thread_peptides[tid].size();
              if (!direct) emit_entries(tid, span.protein, span.start, span.length, false);
              kept.push_back({i, thread_peptides[tid].size() - before, span.protein, 1, 0, 0});
              if (!thread_kept.empty())
              {
                // the unit with unit_begin(unit) <= span.protein < unit_begin(unit + 1)
                kept.back().unit = (static_cast<size_t>(span.protein - first + 1) * num_units - 1) / (last - first);
                kept.back().index = thread_kept[tid][kept.back().unit].size();
                thread_kept[tid][kept.back().unit].push_back({span.protein, 0, span.start, span.length});
              }
              if (kept.back().entries >= span_collapse_min_subsets_) { collapsed += kept.back().entries; }
            }
          }
          catch (...)
          {
            span_error.keep();
          }
          thread_holders[tid].swap(holders);
          #pragma omp atomic
          span_repeat_entries_ += suppressed;
          #pragma omp atomic
          num_repeats += repeats;
          #pragma omp atomic
          num_collapsed += collapsed;
        }
        span_error.rethrow();
        spans.reset();
        for (const vector<size_t>& part : thread_holders) // (empty in a build)
        {
          if (!part.empty()) { estimate_shares_->holders.resize(std::max(estimate_shares_->holders.size(), part.size())); }
          for (size_t m = 0; m < part.size(); ++m) { estimate_shares_->holders[m] += part[m]; }
        }
        if (estimate_shares_ != nullptr) { estimate_shares_->collapsed = num_collapsed; }
        if (!occurrences_lost_ || direct) span_repeats_.reserve(num_repeats);
        for (vector<SpanRepeat_>& part : chunk_repeats)
        {
          span_repeats_.insert(span_repeats_.end(), part.begin(), part.end());
          vector<SpanRepeat_>().swap(part);
        }
        if (direct)
        {
          if (occurrences_lost_) dropped.swap(span_repeats_);
          else dropped = span_repeats_;
          boost::sort::block_indirect_sort(dropped.begin(), dropped.end(), [](const SpanRepeat_& a, const SpanRepeat_& b)
            { return std::tie(a.protein, a.start, a.length) < std::tie(b.protein, b.start, b.length); }, static_cast<uint32_t>(num_threads));
        }
        boost::sort::block_indirect_sort(span_repeats_.begin(), span_repeats_.end(), [](const SpanRepeat_& a, const SpanRepeat_& b)
          { return std::tie(a.kept_protein, a.kept_start, a.length, a.protein, a.start) < std::tie(b.kept_protein, b.kept_start, b.length, b.protein, b.start); },
          static_cast<uint32_t>(num_threads));
        if (num_spans > 0 && estimate_stride_ == 0)
        {
          OPENMS_LOG_INFO << "Collapsed " << num_repeats << " repeated spans of " << num_spans << " before their peptidoforms were generated." << std::endl;
        }
      }
      // direct: the repeated spans of proteins from protein_idx on
      const auto first_dropped = [&](const SignedSize protein_idx)
      {
        return std::lower_bound(dropped.begin(), dropped.end(), protein_idx, [](const SpanRepeat_& repeat, const SignedSize protein) { return repeat.protein < protein; });
      };
      if (!defer_collapsible && !dropped.empty())
      {
        // The raw pass counted these entries. Deduct them before checking the whole-list limit.
        #pragma omp parallel
        {
          size_t entries = 0, capped = 0;
          ModSlot slots[MAX_MOD_SLOTS];
          #pragma omp for schedule(dynamic)
          for (SignedSize unit = 0; unit < num_units; ++unit)
          try
          {
            auto count = buckets->count(static_cast<size_t>(unit));
            const auto end = first_dropped(unit_begin(unit + 1));
            for (auto repeat = first_dropped(unit_begin(unit)); repeat != end; ++repeat)
            {
              const std::string& sequence = fasta_entries[repeat->protein].sequence;
              const char* const residues = sequence.data() + repeat->start;
              const size_t n_slots = buildModSlots_(residues, repeat->length, slots, isProteinNTerminal_(sequence, repeat->start), size_t(repeat->start) + repeat->length == sequence.size());
              for_each_entry(base_mass_of(residues, repeat->length), slots, n_slots, [&](uint32_t, const float mz)
              {
                count.remove(buckets->bin(mz));
                ++entries;
              });
              if (n_slots > MAX_ENUMERATED_SLOTS) ++capped;
            }
          }
          catch (...)
          {
            digest_error.keep();
          }
          #pragma omp atomic
          span_repeat_entries_ += entries;
          #pragma omp atomic
          capped_peptides -= capped;
        }
        digest_error.rethrow();
      }
      else if (!thread_kept.empty())
      {
        // Their entries, and the number of those their repeats would have had
        #pragma omp parallel
        {
          size_t entries = 0, capped = 0;
          ModSlot slots[MAX_MOD_SLOTS];
          #pragma omp for schedule(dynamic)
          for (SignedSize unit = 0; unit < num_units; ++unit)
          try
          {
            if (over_limit.load(std::memory_order_relaxed)) continue;
            auto count = buckets->count(static_cast<size_t>(unit));
            for (const vector<vector<KeptSpan>>& part : thread_kept)
            {
              for (const KeptSpan& span : part[unit])
              {
                const std::string& sequence = fasta_entries[span.protein].sequence;
                const char* const residues = sequence.data() + span.start;
                const size_t n_slots = buildModSlots_(residues, span.length, slots, isProteinNTerminal_(sequence, span.start), size_t(span.start) + span.length == sequence.size());
                for_each_entry(base_mass_of(residues, span.length), slots, n_slots, [&](uint32_t, const float mz)
                {
                  count.add(buckets->bin(mz));
                  entries += span.repeats;
                });
                if (n_slots > MAX_ENUMERATED_SLOTS) ++capped;
              }
            }
          }
          catch (const MassBuckets::LimitExceeded&)
          {
            over_limit.store(true, std::memory_order_relaxed);
          }
          catch (...)
          {
            digest_error.keep();
          }
          #pragma omp atomic
          span_repeat_entries_ += entries;
          #pragma omp atomic
          capped_peptides += capped;
        }
        vector<vector<vector<KeptSpan>>>().swap(thread_kept);
        digest_error.rethrow();
        if (over_limit)
        {
          reject_count();
          return;
        }
      }
      if (skipped_peptides > 0 && estimate_stride_ == 0)
      {
        OPENMS_LOG_WARN << skipped_peptides << " peptides skipped due to unknown or ambiguous AA (X/B/Z), stop codons or other symbols\n";
      }
      if (capped_peptides > 0 && estimate_stride_ == 0)
      {
        OPENMS_LOG_WARN << capped_peptides << " peptide(s) have more than " << MAX_ENUMERATED_SLOTS
                        << " sites for variable modifications; only the first " << MAX_ENUMERATED_SLOTS
                        << " sites are considered for them (see modifications:variable)." << std::endl;
      }

      if (direct)
      {
        OPENMS_LOG_INFO << "Sorting peptides..." << std::endl;
        const auto placed = buckets->place();
        if (!placed)
        {
          reject_count();
          return;
        }
        const size_t total = *placed;
        fi_peptides_.resize(total);
        adviseHugePages(fi_peptides_);
        // The pages first, each by one thread: all threads write to all buckets
        constexpr size_t PIECE = (size_t(2) << 20) / sizeof(Peptide);
        #pragma omp parallel for schedule(static)
        for (SignedSize piece = 0; piece < static_cast<SignedSize>((total + PIECE - 1) / PIECE); ++piece)
        {
          for (size_t i = piece * PIECE; i < std::min(total, (piece + 1) * PIECE); i += 4096 / sizeof(Peptide)) fi_peptides_[i].protein_idx = 0;
        }
        #pragma omp parallel
        {
          Digest scratch;
          std::optional<MassBuckets::Writer> writer;
          #pragma omp for schedule(dynamic)
          for (SignedSize unit = 0; unit < num_units; ++unit)
          try
          {
            if (!writer) writer.emplace(*buckets, fi_peptides_.data());
            writer->start(static_cast<size_t>(unit));
            auto repeat = first_dropped(unit_begin(unit));
            for (SignedSize protein_idx = unit_begin(unit); protein_idx < unit_begin(unit + 1); ++protein_idx)
            {
              const auto from = repeat;
              while (repeat != dropped.end() && static_cast<SignedSize>(repeat->protein) == protein_idx) ++repeat;
              for_each_span(protein_idx, scratch, [&](const size_t start, const size_t length, const double mass, const ModSlot* const slots, const size_t n_slots)
              {
                if (from != repeat && collapsible(n_slots)
                    && std::binary_search(from, repeat, SpanRepeat_{0, 0, 0, static_cast<uint16_t>(start), static_cast<uint16_t>(length)},
                                          [](const SpanRepeat_& a, const SpanRepeat_& b) { return std::tie(a.start, a.length) < std::tie(b.start, b.length); })) return;
                for_each_entry(mass, slots, n_slots, [&](const uint32_t bitmask, const float mz)
                {
                  writer->add({static_cast<UInt32>(protein_idx), bitmask, std::make_pair(static_cast<uint16_t>(start), static_cast<uint16_t>(length)), mz});
                });
              });
            }
            writer->finish();
          }
          catch (...)
          {
            digest_error.keep();
          }
        }
        digest_error.rethrow();
        if (unsorted != nullptr) *unsorted = buckets->starts();
        else sortBuckets(fi_peptides_, buckets->starts());
        OPENMS_LOG_INFO << "done." << std::endl;
        return;
      }

      // Merge per-thread peptide vectors, in thread order (the sort below orders equal-key peptides
      // afterwards, so their order does not depend on this concatenation). Peptide() writes nothing,
      // so the resize only allocates. The per-thread vectors are given back as they are copied: the merged vector's
      // pages are touched as those of the per-thread vectors are released, so the merge holds the peptides about
      // once, not twice (1.2e9 phospho peptides: 19 GiB).
      const size_t first_merged = fi_peptides_.size();
      size_t total = first_merged;
      for (const vector<Peptide>& part : thread_peptides)
      {
        if (part.size() > max_peptides - total)
        {
          reject_count();
          return;
        }
        total += part.size();
      }
      const auto merge_start = std::chrono::steady_clock::now();
      fi_peptides_.resize(total);
      adviseHugePages(fi_peptides_);
      {
        // All vectors in one parallel region, in pieces handed out one by one; each piece is copied and its pages
        // given back right away (as releasePagesInParallel() gives back a whole vector, under its thread conditions).
        // A piece ends at an 8 MB boundary of the vector's addresses, so that each page lies in one piece.
        struct Piece
        {
          size_t part, offset, count;
        };
        vector<Piece> pieces;
        constexpr std::uintptr_t piece_bytes = std::uintptr_t(8) << 20;
        for (size_t k = 0; k < thread_peptides.size(); ++k)
        {
          const std::uintptr_t data = reinterpret_cast<std::uintptr_t>(thread_peptides[k].data());
          for (size_t offset = 0; offset < thread_peptides[k].size();)
          {
            const std::uintptr_t address = data + offset * sizeof(Peptide);
            const size_t count = std::min(thread_peptides[k].size() - offset,
                                          ((address / piece_bytes + 1) * piece_bytes - address + sizeof(Peptide) - 1) / sizeof(Peptide));
            pieces.push_back({k, offset, count});
            offset += count;
          }
        }
        vector<size_t> part_start(thread_peptides.size() + 1, first_merged); // in fi_peptides_
        for (size_t k = 0; k < thread_peptides.size(); ++k) part_start[k + 1] = part_start[k] + thread_peptides[k].size();
#if defined(__linux__) && defined(_OPENMP)
        // whole pages inside each buffer. Unlike releasePagesInParallel(), there is no minimum size: the region is
        // open anyway, so a small vector's pages also go as they are copied instead of after the region.
        const std::uintptr_t page = static_cast<std::uintptr_t>(sysconf(_SC_PAGESIZE));
        vector<std::pair<std::uintptr_t, std::uintptr_t>> pages(thread_peptides.size(), {0, 0});
        for (size_t k = 0; k < thread_peptides.size() && omp_get_max_threads() >= 2 && !omp_in_parallel(); ++k)
        {
          const std::uintptr_t data = reinterpret_cast<std::uintptr_t>(thread_peptides[k].data());
          const std::uintptr_t begin = (data + page - 1) / page * page;
          const std::uintptr_t end = (data + thread_peptides[k].capacity() * sizeof(Peptide)) / page * page;
          if (end > begin) pages[k] = {begin, end};
        }
#endif
        #pragma omp parallel for schedule(dynamic)
        for (SignedSize n = 0; n < static_cast<SignedSize>(pieces.size()); ++n)
        {
          const Piece& piece = pieces[n];
          const vector<Peptide>& part = thread_peptides[piece.part];
          std::copy(part.begin() + piece.offset, part.begin() + piece.offset + piece.count, fi_peptides_.begin() + part_start[piece.part] + piece.offset);
#if defined(__linux__) && defined(_OPENMP)
          const auto [begin, end] = pages[piece.part];
          if (end > begin)
          {
            const std::uintptr_t from = std::max(begin, (reinterpret_cast<std::uintptr_t>(part.data() + piece.offset) + page - 1) / page * page);
            const std::uintptr_t to = (piece.offset + piece.count == part.size()) ? end
                                      : std::min(end, reinterpret_cast<std::uintptr_t>(part.data() + piece.offset + piece.count) / page * page);
            if (to > from) madvise(reinterpret_cast<void*>(from), to - from, MADV_DONTNEED);
          }
#endif
        }
        for (vector<Peptide>& part : thread_peptides) vector<Peptide>().swap(part);
      }
      OPENMS_LOG_DEBUG << "[FragmentIndex] Merged " << thread_peptides.size() << " per-thread peptide vectors in "
                      << std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - merge_start).count()
                      << " ms." << std::endl;

      if (!owners) sortGenerated_();
  }

  void FragmentIndex::sortGenerated_()
  {
#ifdef _OPENMP
      const int num_threads = omp_get_max_threads();
#else
      const int num_threads = 1;
#endif
      if (estimate_stride_ == 0) OPENMS_LOG_INFO << "Sorting peptides..." << std::endl;
#if defined(OPENMS_WITH_IPS4O) || defined(_MSC_VER)
      // (precursor_mz_, protein_idx, start, length, mod_bitmask_) is a total order (see below): any sort gives the order
      // of sortPeptides_() + orderRunsByPosition(). ips4o sorts in place on all threads, in one pass. Only with finite
      // non-negative masses, whose bits order like their values (else the two steps below). On threads of its own: its
      // OpenMP pool waits forever for a team smaller than asked for (a thread limit, a nested or dynamic team).
      // The vendored pool starts behind a gate and allocates local sort data before dispatch. MSVC lacks the 16-byte
      // atomics of ips4o: Boost's sort, also in place.
      uint32_t max_mz_bits = 0;
      #pragma omp parallel
      { // (no reduction(max), which the OpenMP 2.0 of MSVC lacks)
        uint32_t max_here = 0;
        #pragma omp for schedule(static) nowait
        for (SignedSize i = 0; i < static_cast<SignedSize>(fi_peptides_.size()); ++i)
        {
          max_here = std::max(max_here, std::bit_cast<uint32_t>(fi_peptides_[i].precursor_mz_));
        }
        #pragma omp critical (FragmentIndex_max_mz)
        max_mz_bits = std::max(max_mz_bits, max_here);
      }
      // std::thread workers inherit the calling thread's affinity mask.
#if defined(_OPENMP) && _OPENMP >= 201307
      const bool bound = omp_get_proc_bind() != omp_proc_bind_false;
#else
      const bool bound = false;
#endif
      if (!bound && max_mz_bits <= 0x7F800000 && fi_peptides_.size() > 65536 && num_threads > 1)
      {
        const auto less = [](const Peptide& a, const Peptide& b)
        {
          const uint64_t ka = (uint64_t(std::bit_cast<uint32_t>(a.precursor_mz_)) << 32) | a.protein_idx;
          const uint64_t kb = (uint64_t(std::bit_cast<uint32_t>(b.precursor_mz_)) << 32) | b.protein_idx;
          if (ka != kb) return ka < kb;
          return std::tie(a.sequence_.first, a.sequence_.second, a.mod_bitmask_) < std::tie(b.sequence_.first, b.sequence_.second, b.mod_bitmask_);
        };
#ifdef OPENMS_WITH_IPS4O
        ips4o::parallel::sort(fi_peptides_.begin(), fi_peptides_.end(), less, ips4o::StdThreadPool(static_cast<int>(num_threads)));
#else
        boost::sort::block_indirect_sort(fi_peptides_.begin(), fi_peptides_.end(), less, static_cast<uint32_t>(num_threads));
#endif
        if (estimate_stride_ == 0) OPENMS_LOG_INFO << "done." << std::endl;
        return;
      }
#endif
      sortPeptides_(fi_peptides_);
      // sortPeptides_() orders by (precursor_mz_, protein_idx) only and leaves the peptides of one protein with equal
      // precursor_mz_ (site isomers of a variable modification, windows of equal composition) in the order its unstable
      // sort happens to produce. That order is the order of their peptide indices, by which trimHits() breaks ties at the
      // scoring:max_candidates_per_spectrum cut, while the peptide-mass mode (low_memory) breaks them by (precursor m/z,
      // protein, start, length, modification subset) (querySpectrumPeptideMasses_()). Ordered by start, length and
      // mod_bitmask_ (buildModSlots_() gives the peptide-mass mode the same slots), both modes keep the same candidates
      // at the cut, and the deduplication in build(), which keeps the first entry of a peptidoform, keeps the one with
      // the smallest (protein, start), as the peptide-mass mode does. Not covered: the configurations that build()
      // deduplicates by rendered strings (deduplicateByString_()), and two variable modifications that render alike
      // (see the deduplication in querySpectrumPeptideMasses_()). The mothers of generateMothers_() keep the order
      // of sortPeptides_(): the peptide-mass query does not break ties by the index of a mother.
      orderRunsByPosition(fi_peptides_, 16 * static_cast<size_t>(num_threads));
      if (estimate_stride_ == 0) OPENMS_LOG_INFO << "done." << std::endl;
  }

  FragmentIndex::PeptidoformRendering_ FragmentIndex::peptidoformRendering_() const
  {
    // AASequence::toString() writes the N-terminal modification, one token per residue (its one-letter code, or its
    // modification's toString()) and the C-terminal modification. Modifications are compared by that rendering:
    // different ResidueModification objects may render alike (Acetyl (N-term) and Acetyl (Protein N-term) are both
    // ".(Acetyl)"). Classes start at 256, above the residue bytes; 0 is "no terminal modification".
    PeptidoformRendering_ rendering;
    if (modifications_fixed_.empty() && modifications_variable_.empty()) return rendering;
    struct Member
    {
      const ResidueModification* mod;
      bool variable;
    };
    std::map<std::string, std::vector<Member>> members; // rendering -> modifications
    const auto add = [&](const ResidueModification* mod, const bool variable)
    {
      if (mod == nullptr) return;
      auto& list = members[mod->toString()];
      if (std::none_of(list.begin(), list.end(), [&](const Member& m) { return m.mod == mod && m.variable == variable; }))
      {
        list.push_back({mod, variable});
      }
    };
    for (const ResidueModification* mod : fixed_mod_ptrs_) add(mod, false);
    add(fixed_nterm_mod_ptr_, false);
    add(fixed_cterm_mod_ptr_, false);
    const auto add_variable = [&](const VarModEntry& entry)
    {
      add(entry.mod_ptr, true);
      rendering.slots_depend_on_context |= (entry.term_spec == ResidueModification::PROTEIN_N_TERM
                                            || entry.term_spec == ResidueModification::PROTEIN_C_TERM);
    };
    for (const auto& entries : variable_mod_table_)
    {
      for (const VarModEntry& entry : entries) add_variable(entry);
    }
    for (const VarModEntry& entry : variable_nterm_mods_) add_variable(entry);
    for (const VarModEntry& entry : variable_cterm_mods_) add_variable(entry);

    uint32_t cls = 256;
    for (const auto& [text, list] : members)
    {
      const auto& first = list.front();
      size_t variable_count = 0;
      for (const Member& m : list)
      {
        if (std::none_of(rendering.mod_class.begin(), rendering.mod_class.end(), [&](const auto& c) { return c.first == m.mod; }))
        {
          rendering.mod_class.emplace_back(m.mod, cls);
        }
        variable_count += m.variable ? 1 : 0;
        // Alike rendered modifications that differ in mass or residue, or a fixed one that a variable one renders
        // like (its mass is added on top), can give equal peptidoforms different precursor m/z or residues.
        rendering.runs_hold_peptidoforms &= (m.mod->getDiffMonoMass() == first.mod->getDiffMonoMass()
                                             && m.mod->getOrigin() == first.mod->getOrigin()
                                             && m.variable == first.variable);
      }
      rendering.unique_variable_renderings &= (variable_count <= 1);
      ++cls;
    }
    return rendering;
  }

  void FragmentIndex::renderPeptidoform_(const Peptide& peptide,
                                         std::span<const FASTAFile::FASTAEntry> fasta_entries,
                                         const PeptidoformRendering_& rendering,
                                         std::vector<uint32_t>& tokens) const
  {
    // [N-term, residue 0, ..., residue len-1, C-term], with the modifications reconstructModifiedSequence() sets
    const std::string& protein = fasta_entries[peptide.protein_idx].sequence;
    const size_t start = peptide.sequence_.first;
    const size_t len = peptide.sequence_.second;
    const char* seq = protein.data() + start;
    tokens.assign(len + 2, 0);
    for (size_t i = 0; i < len; ++i) tokens[i + 1] = static_cast<unsigned char>(seq[i]);
    if (modifications_fixed_.empty() && modifications_variable_.empty()) return;
    tokens[0] = rendering.classOf(fixed_nterm_mod_ptr_);
    tokens[len + 1] = rendering.classOf(fixed_cterm_mod_ptr_);
    for (size_t i = 0; i < len; ++i)
    {
      const ResidueModification* fixed = fixed_mod_ptrs_[static_cast<unsigned char>(seq[i])];
      if (fixed != nullptr) tokens[i + 1] = rendering.classOf(fixed);
    }
    const uint32_t slot_bits = peptide.mod_bitmask_;
    if (slot_bits == 0) return;
    ModSlot slots[MAX_MOD_SLOTS];
    const size_t n_slots = buildModSlots_(seq, len, slots, isProteinNTerminal_(protein, start), start + len == protein.size());
    for (size_t s = 0; s < n_slots; ++s)
    {
      if (!(slot_bits & (1u << s))) continue;
      const uint32_t cls = rendering.classOf(slots[s].mod_ptr); // replaces a fixed modification at the same place
      if (slots[s].position == ModSlot::NTERM_SLOT) tokens[0] = cls;
      else if (slots[s].position == ModSlot::CTERM_SLOT) tokens[len + 1] = cls;
      else tokens[slots[s].position + 1] = cls;
    }
  }

  bool FragmentIndex::samePeptidoform_(const Peptide& a, const Peptide& b,
                                       std::span<const FASTAFile::FASTAEntry> fasta_entries,
                                       const PeptidoformRendering_& rendering,
                                       std::vector<uint32_t>& tokens_a, std::vector<uint32_t>& tokens_b) const
  {
    // With rendering.runs_hold_peptidoforms, equal renderings imply equal residues (every rendered modification
    // names one residue).
    const size_t len = a.sequence_.second;
    if (b.sequence_.second != len) return false;
    const std::string& protein_a = fasta_entries[a.protein_idx].sequence;
    const std::string& protein_b = fasta_entries[b.protein_idx].sequence;
    const size_t start_a = a.sequence_.first;
    const size_t start_b = b.sequence_.first;
    if (std::memcmp(protein_a.data() + start_a, protein_b.data() + start_b, len) != 0) return false;
    // No variable modification: the fixed modifications depend on the residues only.
    if (a.mod_bitmask_ == 0 && b.mod_bitmask_ == 0) return true;
    // The same slots (buildModSlots_() sees the same residues and protein-terminal context): the same active slots
    // set the same modifications; different ones set differently rendered ones, unless two variable modifications
    // render alike.
    if (!rendering.slots_depend_on_context
        || (isProteinNTerminal_(protein_a, start_a) == isProteinNTerminal_(protein_b, start_b)
            && (start_a + len == protein_a.size()) == (start_b + len == protein_b.size())))
    {
      if (a.mod_bitmask_ == b.mod_bitmask_) return true;
      if (rendering.unique_variable_renderings) return false;
    }
    renderPeptidoform_(a, fasta_entries, rendering, tokens_a);
    renderPeptidoform_(b, fasta_entries, rendering, tokens_b);
    return tokens_a == tokens_b;
  }

  FragmentIndex::ChunkMerger::ChunkMerger(const FragmentIndex& index,
                                           std::span<const FASTAFile::FASTAEntry> database, size_t offset)
    : index_(index), database_(database), offset_(offset), rendering_(index.peptidoformRendering_())
  {
    if (index.isPeptideMassMode() || database.size() > std::numeric_limits<UInt32>::max() || offset > database.size())
    {
      throw Exception::IllegalArgument(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION, "Invalid database for fragment-index merging");
    }
  }

  void FragmentIndex::ChunkMerger::merge(const SpectrumMatchesTopN& local, std::vector<RankedPeptide>& retained,
                                         const std::vector<CandidateScoring::Score>& scores) const
  {
    // trimHits() breaks ties by peptide index. Expand that index into the sort key used by
    // sortPeptides_() and orderRunsByPosition() so ties are comparable across partitions.
    // This also preserves the single-index preference for earlier FASTA entries
    // (usually targets in an appended-decoy database) in otherwise exact ties.
    const auto better = [](const RankedPeptide& a, const RankedPeptide& b)
    {
      if (a.matches != b.matches) return a.matches > b.matches;
      if (std::abs(a.isotope) != std::abs(b.isotope)) return std::abs(a.isotope) < std::abs(b.isotope);
      const auto& x = a.peptide;
      const auto& y = b.peptide;
      return std::tie(a.isotope, a.charge, x.precursor_mz_, x.protein_idx, x.sequence_.first, x.sequence_.second, x.mod_bitmask_)
           < std::tie(b.isotope, b.charge, y.precursor_mz_, y.protein_idx, y.sequence_.first, y.sequence_.second, y.mod_bitmask_);
    };

    const Size limit = index_.max_processed_hits_;
    if (limit == 0) return;
    std::vector<uint32_t> lhs, rhs;
    for (Size k = 0; k < local.hits_.size(); ++k)
    {
      const SpectrumMatch& hit = local.hits_[k];
      RankedPeptide c{index_.fi_peptides_[hit.peptide_idx_], std::min(hit.num_matched_, (1u << 20) - 1), 0, hit.precursor_charge_, hit.isotope_error_};
      if (k < scores.size() && scores[k].ions < 1u << 12)
      {
        c.score = scores[k].score;
        c.ions = scores[k].ions;
      }
      c.peptide.protein_idx += static_cast<UInt32>(offset_);
      // Local hits are ranked and the worst retained rank only improves. As in build(), entries of different mass are
      // different peptidoforms, also if they render alike.
      if (retained.size() == limit && !better(c, retained.back())) break;
      if (index_.deduplicate_ && !index_.unique_keys_)
      {
        const auto duplicate = [&](const RankedPeptide& old)
        {
          if (c.charge != old.charge || c.isotope != old.isotope || c.peptide.precursor_mz_ != old.peptide.precursor_mz_) return false;
          if (!rendering_.runs_hold_peptidoforms)
          {
            return index_.reconstructModifiedSequence(c.peptide, database_).toString()
                == index_.reconstructModifiedSequence(old.peptide, database_).toString();
          }
          return index_.samePeptidoform_(c.peptide, old.peptide, database_, rendering_, lhs, rhs);
        };
        const auto old = std::find_if(retained.begin(), retained.end(), duplicate);
        if (old != retained.end())
        {
          if (!better(c, *old)) continue;
          retained.erase(old); // (c is of an earlier chunk: one index keeps the first occurrence in the database)
        }
      }
      if (retained.size() == limit) retained.pop_back();
      if (retained.capacity() < limit && retained.size() == retained.capacity())
      {
        retained.reserve(std::min(limit, std::max(Size(8), 2 * retained.size())));
      }
      retained.insert(std::lower_bound(retained.begin(), retained.end(), c, better), c);
    }
  }

  void FragmentIndex::ChunkMerger::toHits(const std::vector<RankedPeptide>& retained, SpectrumMatchesTopN& hits)
  {
    hits.clear();
    for (const RankedPeptide& candidate : retained)
    {
      auto& hit = hits.hits_.emplace_back();
      hit.peptide_idx_ = hits.hits_.size() - 1;
      hit.precursor_charge_ = candidate.charge;
      hit.isotope_error_ = candidate.isotope;
      hit.num_matched_ = candidate.matches;
    }
  }

  Size FragmentIndex::deduplicateByString_(std::span<const FASTAFile::FASTAEntry> fasta_entries)
  {
    // The definition of peptide:deduplicate, literally (OpenMS #10394): group by a hash of the rendered sequence,
    // compare the strings within a group, keep the first entry of every string and mass. (Two modifications can have one
    // name and two masses. Without the mass, a part of the database would keep the heavier entry if the lighter one is in
    // another part only.) build() uses it only for configurations in which equal renderings need not have equal precursor
    // m/z (see PeptidoformRendering_).
    std::vector<std::pair<size_t, Size>> fingerprints(fi_peptides_.size());
    RegionError rendering_error;
#pragma omp parallel for default(none) shared(fingerprints, fasta_entries, rendering_error)
    for (SignedSize i = 0; i < static_cast<SignedSize>(fi_peptides_.size()); ++i)
    try
    {
      fingerprints[i] = {std::hash<std::string> {}(reconstructModifiedSequence(fi_peptides_[i], fasta_entries).toString()), static_cast<Size>(i)};
    }
    catch (...)
    {
      rendering_error.keep();
    }
    rendering_error.rethrow();
    // Original index breaks hash ties so the first representative is stable.
    std::sort(fingerprints.begin(), fingerprints.end());
    std::vector<uint8_t> duplicate(fi_peptides_.size(), 0);
    // Removed entries as (index of their kept entry, index of the removed entry), both before compaction
    std::vector<std::pair<Size, Size>> removed_entries;
    for (Size begin = 0; begin < fingerprints.size();)
    {
      Size end = begin + 1;
      while (end < fingerprints.size() && fingerprints[end].first == fingerprints[begin].first)
      {
        ++end;
      }
      if (end - begin > 1)
      {
        std::map<std::pair<std::string, float>, Size> first_of; // rendered peptidoform, mass -> its first (kept) entry
        for (Size i = begin; i < end; ++i)
        {
          const Size index = fingerprints[i].second;
          const auto [it, inserted] = first_of.emplace(
            std::pair(reconstructModifiedSequence(fi_peptides_[index], fasta_entries).toString(), fi_peptides_[index].precursor_mz_), index);
          duplicate[index] = ! inserted;
          if (! inserted) removed_entries.emplace_back(it->second, index);
        }
      }
      begin = end;
    }
    // Ordered by kept entry, then by the position of the removed entry: getRemovedOccurrences()
    std::sort(removed_entries.begin(), removed_entries.end());
    removed_occurrences_.clear();
    removed_occurrences_.reserve(removed_entries.size());
    auto next_removed = removed_entries.begin();
    Size retained = 0;
    for (Size i = 0; i < fi_peptides_.size(); ++i)
    {
      if (duplicate[i]) continue;
      // removed entries come after their kept entry, which is therefore still in place here
      for (; next_removed != removed_entries.end() && next_removed->first == i; ++next_removed)
      {
        const Peptide& occurrence = fi_peptides_[next_removed->second];
        removed_occurrences_.push_back({static_cast<UInt32>(retained), occurrence.protein_idx, occurrence.sequence_.first});
      }
      fi_peptides_[retained++] = fi_peptides_[i];
    }
    const Size removed = fi_peptides_.size() - retained;
    fi_peptides_.erase(fi_peptides_.begin() + retained, fi_peptides_.end());
    return removed;
  }

  namespace
  {
    // build() generates the fragments partitioned into m/z bins and sortAndBucketFragments_() finishes the
    // bins independently of each other. A bin holds the fragments whose m/z bit patterns agree
    // in all but the lowest MZ_BIN_SHIFT bits (1 Th wide at m/z 512-1024, 2 Th at 1024-2048, ...). For floats
    // that are neither negative nor NaN the IEEE-754 bit pattern orders like the value, so the bins ascend
    // in m/z and the low bits ("cell") order the m/z values inside a bin.
    constexpr int MZ_BIN_SHIFT = 14;
    constexpr uint32_t MZ_BIN_END = 0x7F800000u >> MZ_BIN_SHIFT; // first bin of infinity, NaN and negative m/z
    constexpr size_t MAX_MZ_BINS = 8192;

    template <typename FragmentT>
    inline uint32_t mzBin(const FragmentT& fragment)
    {
      return std::bit_cast<uint32_t>(fragment.fragment_mz_) >> MZ_BIN_SHIFT;
    }

    // Bin of an m/z, counted from first_bin; whatever lies outside of [first_bin, first_bin + last] goes
    // to bin last.
    inline uint32_t mzBinFrom(float mz, uint32_t first_bin, uint32_t last)
    {
      return std::min((std::bit_cast<uint32_t>(mz) >> MZ_BIN_SHIFT) - first_bin, last);
    }

    /// The bins of the fragments between @p lowest_mz and @p highest_mz, for mzBinFrom(): the first one, and the last one
    /// counted from it. They do not start below 1 Th (no singly charged ion is lighter), and end after MAX_MZ_BINS bins.
    std::pair<uint32_t, uint32_t> mzBins(float lowest_mz, const float highest_mz)
    {
      lowest_mz = std::max(lowest_mz, 1.0f);
      if (!(lowest_mz <= highest_mz)) return {0, 0};
      const uint32_t first_bin = mzBinFrom(lowest_mz, 0, MZ_BIN_END);
      return {first_bin, mzBinFrom(highest_mz, first_bin, MAX_MZ_BINS - 1)};
    }

    /// The peptides that a thread takes at a time in the passes over all of them: the tables of the bins take 2 bytes per peptide
    size_t portionSize(const size_t num_bins) { return std::max<size_t>(4 * num_bins, 1024); }

    // What the first pass over the peptides writes the fragments to: the number in each bin.
    // The 3-argument emplace_back() takes a prefix entry of the peptide-mass mode (word, mass, prefix length); only the
    // packed writer keeps the length.
    struct BinCounter
    {
      size_t* count;
      uint32_t first_bin, last;
      void emplace_back(UInt32 /*peptide_idx*/, float mz) { ++count[mzBinFrom(mz, first_bin, last)]; }
      void emplace_back(UInt32 /*word*/, float mz, size_t /*length*/) { ++count[mzBinFrom(mz, first_bin, last)]; }
      void flush() {}
    };

    // and the second pass: the fragments, each to its bin
    template <typename FragmentT>
    struct BinWriter
    {
      BinWriter(FragmentT* destination_, size_t* next_, uint32_t first_bin_, uint32_t last_) :
        destination(destination_), next(next_), first_bin(first_bin_), last(last_) {}
      FragmentT* destination;
      size_t* next;
      uint32_t first_bin, last;
      // The fragments are collected here and placed a buffer at a time, in the order of their arrival
      // (the scattered writes are faster in a loop of their own than mixed into the generation)
      enum : size_t { capacity = 1024 };
      size_t size = 0;
      FragmentT buffer[capacity];
      void emplace_back(UInt32 peptide_idx, float mz)
      {
        buffer[size++] = FragmentT(peptide_idx, mz);
        if (size == capacity) flush();
      }
      void emplace_back(UInt32 word, float mz, size_t /*length*/) { emplace_back(word, mz); }
      void flush()
      {
        for (size_t k = 0; k < size; ++k) destination[next[mzBinFrom(buffer[k].fragment_mz_, first_bin, last)]++] = buffer[k];
        size = 0;
      }
    };

    /// Memory of zeros from the system (calloc()): a large block costs nothing until the threads that count write to it
    template <typename T>
    struct ZeroedAllocator
    {
      using value_type = T;
      ZeroedAllocator() = default;
      template <typename U> ZeroedAllocator(const ZeroedAllocator<U>&) {}
      T* allocate(const size_t n)
      {
        if (void* const memory = std::calloc(n, sizeof(T))) return static_cast<T*>(memory);
        throw std::bad_alloc();
      }
      void deallocate(T* memory, size_t) { std::free(memory); }
      template <typename U> void construct(U*) {} // (it is zero)
      template <typename U> bool operator==(const ZeroedAllocator<U>&) const { return true; }
    };
    /// Per portion of the peptides and bin of the fragments: a number (gigabytes for a large database)
    using CountTable = std::vector<size_t, ZeroedAllocator<size_t>>;

    // Turns the counts of the first pass (a row of num_bins per portion) into the position at which each portion fills each
    // bin; returns the number of fragments
    size_t countsToPositions(CountTable& table, const size_t num_bins)
    {
      std::vector<size_t> bin_position(num_bins, 0);
      constexpr size_t width = 512; // the bins that a thread takes at a time, down all rows
      const SignedSize blocks = static_cast<SignedSize>((num_bins + width - 1) / width);
      #pragma omp parallel for schedule(static)
      for (SignedSize block = 0; block < blocks; ++block)
      {
        const size_t first = block * width, end = std::min(first + width, num_bins);
        for (size_t row = 0; row < table.size(); row += num_bins)
        {
          for (size_t bin = first; bin < end; ++bin) bin_position[bin] += table[row + bin];
        }
      }
      size_t total = 0;
      for (size_t& position : bin_position)
      {
        const size_t count = position;
        position = total;
        total += count;
      }
      #pragma omp parallel for schedule(static)
      for (SignedSize block = 0; block < blocks; ++block)
      {
        const size_t first = block * width, end = std::min(first + width, num_bins);
        for (size_t row = 0; row < table.size(); row += num_bins)
        {
          for (size_t bin = first; bin < end; ++bin)
          {
            const size_t count = table[row + bin];
            table[row + bin] = bin_position[bin];
            bin_position[bin] += count;
          }
        }
      }
      return total;
    }

    inline void prefetchForRead(const void* address, std::ptrdiff_t byte_offset); // defined below, with queryPeaks()

    // Sorts fragments that arrive partitioned into ascending m/z bins (see build()) by m/z, keeping the order of their
    // arrival among equal m/z: a counting sort of each bin by the m/z bits within it (linear time).
    // Returns false if the fragments are not partitioned like that; it may have reordered them by then.
    template <typename FragmentT>
    bool sortBinnedFragmentsByMz(std::vector<FragmentT>& fragments)
    {
      const size_t size = fragments.size();
      FragmentT* const data = fragments.data();
      std::vector<std::pair<uint32_t, size_t>> bins; // {bin id, first fragment}
      for (size_t i = 0; i < size;)
      {
        const uint32_t id = mzBin(data[i]);
        if (id >= MZ_BIN_END || (!bins.empty() && id <= bins.back().first)) return false;
        bins.emplace_back(id, i);
        i = std::partition_point(data + i + 1, data + size, [id](const FragmentT& f) { return mzBin(f) <= id; }) - data;
      }
      const SignedSize num_bins = static_cast<SignedSize>(bins.size());
      bins.emplace_back(MZ_BIN_END, size);

      constexpr size_t num_cells = size_t(1) << MZ_BIN_SHIFT; // distinct m/z values of a bin
      bool binned = true;
      RegionError error;
      #pragma omp parallel
      {
        std::vector<FragmentT> scratch;
        std::vector<uint32_t> cell_next; // (allocated in the loop, where an exception is caught)
        #pragma omp for schedule(dynamic)
        for (SignedSize b = 0; b < num_bins; ++b)
        try
        {
          const uint32_t id = bins[b].first;
          FragmentT* const bin = data + bins[b].second;
          const size_t n = bins[b + 1].second - bins[b].second;
          cell_next.assign(num_cells, 0u);
          bool in_bin = (n < std::numeric_limits<uint32_t>::max());
          for (size_t k = 0; k < n && in_bin; ++k)
          {
            const uint32_t bits = std::bit_cast<uint32_t>(bin[k].fragment_mz_);
            in_bin = ((bits >> MZ_BIN_SHIFT) == id);
            ++cell_next[bits & (num_cells - 1)];
          }
          if (!in_bin)
          {
            #pragma omp critical (FragmentIndex_sortBinnedFragmentsByMz)
            binned = false;
            continue;
          }
          uint32_t position = 0;
          for (uint32_t& next : cell_next)
          {
            const uint32_t count = next;
            next = position;
            position += count;
          }
          scratch.resize(n);
          for (size_t k = 0; k < n; ++k) scratch[cell_next[std::bit_cast<uint32_t>(bin[k].fragment_mz_) & (num_cells - 1)]++] = bin[k];
          std::copy(scratch.begin(), scratch.begin() + n, bin);
        }
        catch (...)
        {
          error.keep();
        }
      }
      error.rethrow();
      return binned;
    }
  }

  void FragmentIndex::build(std::span<const FASTAFile::FASTAEntry> fasta_entries)
  {
    build(fasta_entries, {});
  }

  namespace
  {
    // Peptide-mass mode: the m/z ranges in which querySpectrumPeptideMasses_() looks entries up for the spectra the index
    // is built for (every charge, isotope error and modification shift of every searched spectrum), merged. An entry in
    // none of them is never looked up, so build() leaves it out: the index returns the same entries, in the same order,
    // for these spectra. Most entries lie in no range: a bit per m/z bin, set where a range overlaps the bin, rejects them
    // without a search, and a second bit, set where the bin lies inside a range, accepts most of the others; only the
    // entries of the bins at the ends of the ranges are looked up by binary search.
    struct EntryReach_
    {
      std::vector<std::pair<float, float>> ranges; ///< {lower bound, upper bound}, ascending, disjoint
      std::vector<uint64_t> touched;  ///< a bit per m/z bin: a range overlaps the bin
      std::vector<uint64_t> covered;  ///< a bit per m/z bin: the bin lies within a range
      double first_mz{0.0};           ///< lower end of bin 0
      double bins_per_da{0.0};
      size_t num_bins{0};
      bool active{false};             ///< whether entries are filtered at all

      // (mz - first_mz) * bins_per_da; the conversion to the bin number truncates, which is the floor for x >= 0. In double:
      // monotonic in mz, and exact to far below a bin for any float mz, so that an mz in a range gets a bin of the range.
      double positionOf(float mz) const { return (static_cast<double>(mz) - first_mz) * bins_per_da; }

      /// Merges the ranges collected so far and fills the bins; no range: nothing is reached, and no entry is kept.
      /// A range with a non-finite or reversed bound has no bin position: the filter stays inactive, every entry is kept.
      void finish()
      {
        for (const std::pair<float, float>& range : ranges)
        {
          if (!std::isfinite(range.first) || !std::isfinite(range.second) || !(range.first <= range.second))
          {
            active = false;
            ranges.clear();
            return;
          }
        }
        active = true;
        std::sort(ranges.begin(), ranges.end());
        size_t merged = 0;
        for (const std::pair<float, float>& range : ranges)
        {
          if (merged > 0 && range.first <= ranges[merged - 1].second) { ranges[merged - 1].second = std::max(ranges[merged - 1].second, range.second); }
          else { ranges[merged++] = range; }
        }
        ranges.resize(merged);
        num_bins = 0;
        if (ranges.empty()) return;
        first_mz = ranges.front().first;
        const double last_mz = ranges.back().second;
        // bins of 0.1 mDa, or wider so that there are at most 2^23 of them (1 MB per bit set; ~0.5 mDa over 4,500 Da): a
        // precursor window is tens to hundreds of them wide
        bins_per_da = std::min(10000.0, static_cast<double>(size_t{1} << 23) / std::max(last_mz - first_mz, 1.0));
        num_bins = static_cast<size_t>(positionOf(ranges.back().second)) + 1;
        touched.assign((num_bins + 63) / 64, 0);
        covered.assign((num_bins + 63) / 64, 0);
        for (const std::pair<float, float>& range : ranges)
        {
          const size_t first_bin = static_cast<size_t>(positionOf(range.first));
          const size_t last_bin = static_cast<size_t>(positionOf(range.second));
          for (size_t b = first_bin; b <= last_bin; ++b) touched[b >> 6] |= uint64_t{1} << (b & 63);
          // The bins from the second after the first to the second before the last lie within the range: the first bin
          // starts at or before the lower bound, so the second starts more than a bin's width after it, which covers
          // the rounding of positionOf() (far below a bin) with a whole bin to spare; likewise at the upper bound.
          for (size_t b = first_bin + 2; b + 2 <= last_bin; ++b) covered[b >> 6] |= uint64_t{1} << (b & 63);
        }
      }

      /// Whether @p mz lies in one of the ranges
      bool reaches(float mz) const
      {
        const double x = positionOf(mz);
        if (!(x >= 0.0) || x >= static_cast<double>(num_bins)) return false; // before the first range or after the last one
        const size_t bin = static_cast<size_t>(x);
        if (!((touched[bin >> 6] >> (bin & 63)) & 1)) return false;
        if ((covered[bin >> 6] >> (bin & 63)) & 1) return true;
        // the range that contains mz, if any, is the last one that starts at or before it (they are disjoint)
        auto it = std::upper_bound(ranges.begin(), ranges.end(), mz,
                                   [](float value, const std::pair<float, float>& range) { return value < range.first; });
        if (it == ranges.begin()) return false;
        --it;
        return mz <= it->second;
      }
    };
  } // namespace

  void FragmentIndex::build(std::span<const FASTAFile::FASTAEntry> fasta_entries,
                            const std::function<const MSExperiment*(Size)>& searched_spectra, const Tolerances* reach)
  {
      buildImpl_(fasta_entries, searched_spectra, nullptr, 0, reach);
  }

  void FragmentIndex::validatePartition(std::span<const FASTAFile::FASTAEntry> db, Size batch, float width)
  {
    const auto require = [](bool condition, const char* message)
    {
      if (!condition) throw Exception::InvalidParameter(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION, message);
    };
    require(batch > 0, "Mass routing requires a positive database:chunk_size");
    require(width >= 1, "Mass routing requires a positive mass bin width");
    require(deduplicate_, "Mass routing requires peptide:deduplicate=true");
    require(!is_peptide_mass_mode_, "Mass routing requires a fragment index");
    require(!isOpenSearchMode_(), "Mass routing requires a closed search");
    require(enzyme_specificity_ == EnzymaticDigestion::SPEC_FULL, "Mass routing requires full enzyme specificity");
    require(peptide_max_mass_ <= 10000, "Mass routing requires peptide:max_mass <= 10000");
    require(bool(EnzymaticDigestion::SimpleCleavageRule::parse(ProteaseDB::getInstance()->getEnzyme(digestion_enzyme_)->getRegEx())),
            "Mass routing requires a simple cleavage rule");
    for (const auto& entry : db) require(entry.sequence.size() <= 65535, "Protein exceeds peptide offset range");
    initModificationTables_();
    // Protein-terminal options require context-dependent ownership. Keep that search on the conventional path.
    auto check = [](const auto& slots)
    {
      for (const auto& slot : slots)
        if (slot.term_spec == ResidueModification::PROTEIN_N_TERM || slot.term_spec == ResidueModification::PROTEIN_C_TERM)
          throw Exception::InvalidParameter(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION, "Protein-terminal variable modifications require conventional partitioning");
    };
    check(variable_nterm_mods_);
    check(variable_cterm_mods_);
    for (const auto& slots : variable_mod_table_) check(slots);
  }

  void FragmentIndex::partition(std::span<const FASTAFile::FASTAEntry> db, Size batch, MassBins& bins)
  {
    validatePartition(db, batch, bins.width);
    const auto rule = EnzymaticDigestion::SimpleCleavageRule::parse(ProteaseDB::getInstance()->getEnzyme(digestion_enzyme_)->getRegEx());
    bins.counts.assign(bins.bin(peptide_max_mass_) + 1, 0);
    std::vector<std::vector<Peptide>> buffers(bins.counts.size());
    // Hold one descriptor at a time, independent of the precursor mass range.
    const auto flush = [&](Size i)
    {
      auto& buffer = buffers[i];
      if (buffer.empty()) return;
      std::ofstream out;
      out.exceptions(std::ios::badbit | std::ios::failbit);
      out.open(to_path(bins.path(i)), std::ios::binary | (bins.counts[i] ? std::ios::app : std::ios::trunc));
      out.write(reinterpret_cast<const char*>(buffer.data()), buffer.size() * sizeof(Peptide));
      out.close();
      bins.counts[i] += buffer.size();
      buffer.clear();
    };
    // FASTA storage remains immutable. Full string equality resolves hash collisions.
    std::unordered_set<std::string_view> seen;
    std::vector<Size> sites;
    for (Size first = 0; first < db.size(); first += batch)
    {
      const Size last = std::min(first + batch, db.size());
      DigestBatch owners(last - first);
      for (Size p = first; p < last; ++p)
      {
        const auto& seq = db[p].sequence;
        if (seq.empty()) continue;
        auto& spans = owners[p - first];
        sites.clear();
        digestSimpleCleavage(*rule, seq, missed_cleavages_, peptide_min_length_, peptide_max_length_,
                             clip_nterm_methionine_, sites, spans);
        std::sort(spans.begin(), spans.end());
        spans.erase(std::remove_if(spans.begin(), spans.end(), [&](const auto& span)
        {
          return !seen.emplace(seq.data() + span.first, span.second).second;
        }), spans.end());
      }
      fi_peptides_.clear();
      enumerate_(db, first, last, &owners);
      for (const auto& peptide : fi_peptides_)
      {
        const auto i = bins.bin(peptide.precursor_mz_);
        auto& buffer = buffers.at(i);
        buffer.push_back(peptide);
        if (buffer.size() == 8192) flush(i);
      }
    }
    for (Size i = 0; i < buffers.size(); ++i) flush(i);
    std::vector<Peptide>().swap(fi_peptides_);
  }

  std::vector<Size> FragmentIndex::routes(const MSSpectrum& spectrum, const MassBins& bins) const
  {
    std::vector<Size> result;
    if (spectrum.getPrecursors().size() != 1 || spectrum.empty()) return result;
    const auto& precursor = spectrum.getPrecursors().front();
    std::vector<uint16_t> charges;
    precursorCharges(precursor, min_precursor_charge_, max_precursor_charge_, charges, search_outside_charges_);
    for (auto z : charges)
    {
      const float mass = static_cast<float>(precursor.getMZ()) * z - ((z - 1) * Constants::PROTON_MASS_U);
      for (int iso = min_isotope_error_; iso <= max_isotope_error_; ++iso)
      {
        const float m = mass + static_cast<float>(iso) * static_cast<float>(Constants::C13C12_MASSDIFF_U);
        const auto bounds = computeMassWindow_(m, getTolerances());
        const float lo = std::max<float>(m + bounds.first - 0.002f, peptide_min_mass_);
        const float hi = std::min<float>(m + bounds.second + 0.002f, peptide_max_mass_);
        if (!(lo <= hi)) continue;
        for (Size b = bins.bin(lo); b <= bins.bin(hi); ++b) if (bins.counts.at(b)) result.push_back(b);
      }
    }
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
  }

  void FragmentIndex::buildBin(std::span<const FASTAFile::FASTAEntry> db, const MassBins& bins, Size bin)
  {
    buildImpl_(db, {}, &bins, bin);
    // This subset has no record of duplicate occurrences in the global FASTA.
    // Always use full PeptideIndexing for protein provenance.
    protein_lengths_.clear();
  }

  FragmentIndex::KeptPeptides FragmentIndex::keepPeptides()
  {
    KeptPeptides kept;
    if (is_build_ && !is_peptide_mass_mode_) { kept = {std::move(fi_peptides_), fragment_bound_}; }
    clear();
    return kept;
  }

  void FragmentIndex::buildPart(std::span<const FASTAFile::FASTAEntry> db)
  {
    buildImpl_(db, {}, nullptr, 0, nullptr, nullptr, BuildOf_::PART);
  }

  FragmentIndex::KeptPeptides FragmentIndex::partPeptides(std::span<const FASTAFile::FASTAEntry> db, const size_t max_peptides)
  {
    buildImpl_(db, {}, nullptr, 0, nullptr, nullptr, BuildOf_::PART_PEPTIDES, max_peptides);
    KeptPeptides kept {std::move(fi_peptides_), fragment_bound_};
    clear();
    return kept;
  }

  void FragmentIndex::buildAgain(std::span<const FASTAFile::FASTAEntry> db, KeptPeptides&& kept)
  {
    buildImpl_(db, {}, nullptr, 0, nullptr, &kept);
  }

  void FragmentIndex::buildImpl_(std::span<const FASTAFile::FASTAEntry> fasta_entries,
                                 const std::function<const MSExperiment*(Size)>& searched_spectra,
                                 const MassBins* bins, Size bin, const Tolerances* reach, KeptPeptides* kept, const BuildOf_ of,
                                 const size_t max_peptides)
  {
      // A rebuild replaces the previous database. generatePeptides() appends, so stale
      // peptides would otherwise be kept and their coordinates interpreted against the
      // new FASTA. Also leaves isBuild() false if this build throws.
      clear();
      vector<size_t> buckets; // of the peptides, while these are not sorted (enumerate_())
      const auto sort_now = [&]()
      {
        if (!buckets.empty()) sortBuckets(fi_peptides_, buckets);
        buckets.clear();
      };
      const bool has_backend = hasGPUBackend();
      if (param_.getValue("gpu") == "always" && (!has_backend || bins != nullptr || is_peptide_mass_mode_))
      {
        throw Exception::InvalidParameter(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION, std::string("'gpu' is 'always', but ")
          + (!has_backend ? "OpenMS was built without a GPU backend" : bins != nullptr ? "a database partitioned by mass is searched on the CPU"
                                                                                                 : "'low_memory' searches on the CPU") + ".");
      }
      occurrences_lost_ = kept != nullptr || of != BuildOf_::DATABASE;
      protein_lengths_.resize(fasta_entries.size());
      bool too_long = false;
#pragma omp parallel for schedule(static) reduction(||: too_long) if (fasta_entries.size() >= 4096)
      for (SignedSize i = 0; i < static_cast<SignedSize>(fasta_entries.size()); ++i)
      {
        const Size length = fasta_entries[i].sequence.size();
        protein_lengths_[i] = static_cast<uint32_t>(length);
        too_long = too_long || length > std::numeric_limits<uint16_t>::max();
      }
      for (Size i = 0; too_long && i < fasta_entries.size(); ++i) // (the first one)
      {
        const FASTAFile::FASTAEntry& e = fasta_entries[i];
        // Peptide coordinates (start offset, length) are stored as 16-bit values in
        // Peptide::sequence_, so a FASTA entry must not exceed 65535 residues. Beyond that,
        // the start-offset cast to uint16_t in generatePeptides()/generateMothers_ would
        // wrap modulo 65536 and silently index fragments from the wrong subsequence. Fail loud
        // instead: long metaproteomic contigs / six-frame-translated frames must be split first.
        if (e.sequence.size() > std::numeric_limits<uint16_t>::max())
        {
          throw Exception::InvalidParameter(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION,
            "FragmentIndex: FASTA entry '" + e.identifier + "' has " + std::to_string(e.sequence.size())
            + " residues, exceeding the supported maximum of 65535 (peptide offsets are stored as 16-bit). "
            "Split long contigs / six-frame-translated frames into windows of at most 65535 residues "
            "(with overlap >= peptide:max_size so no peptide is lost across a split) before building the index.");
        }
      }

      if (bins)
      {
        static_assert(std::is_trivially_copyable_v<Peptide>);
        initResidueMassTable_();
        initModificationTables_();
        // Every base sequence has one global owner. Within it a mask is an exact
        // key if each site's alternatives have different renderings. No formatted
        // string comparisons are then needed at index construction or merge time.
        auto injective = [](const auto& slots, const ResidueModification* fixed)
        {
          std::set<std::string> tokens;
          if (fixed) tokens.insert(fixed->toString());
          for (const auto& slot : slots)
            if (!tokens.insert(slot.mod_ptr->toString()).second) return false;
          return true;
        };
        unique_keys_ = bins->compact && injective(variable_nterm_mods_, fixed_nterm_mod_ptr_)
          && injective(variable_cterm_mods_, fixed_cterm_mod_ptr_);
        for (Size i = 0; unique_keys_ && i < variable_mod_table_.size(); ++i)
        {
          // A residue-specific terminal slot can render like a generic terminal
          // slot. Keep exact deduplication whenever those tables can overlap.
          const auto& slots = variable_mod_table_[i];
          unique_keys_ = injective(slots, fixed_mod_ptrs_[i]) &&
            std::none_of(slots.begin(), slots.end(), [](const auto& slot)
            {
              return slot.term_spec != ResidueModification::ANYWHERE;
            });
        }
        fi_peptides_.resize(bins->counts.at(bin));
        if (!fi_peptides_.empty())
        {
          std::ifstream input;
          input.exceptions(std::ios::badbit | std::ios::failbit);
          input.open(to_path(bins->path(bin)), std::ios::binary);
          input.read(reinterpret_cast<char*>(fi_peptides_.data()), fi_peptides_.size() * sizeof(Peptide));
        }
        sortGenerated_();
      }
      else if (kept != nullptr)
      {
        initResidueMassTable_();
        initModificationTables_();
        fi_peptides_ = std::move(kept->peptides);
      }
      else enumerate_(fasta_entries, 0, fasta_entries.size(), nullptr, &buckets, max_peptides);
      // Peptide-mass mode: the entries carry the modification sites of their prefix in the bits the mother indices leave free
      entry_sites_ = is_peptide_mass_mode_ && fi_peptides_.size() <= entry_sites_most_;

      OPENMS_LOG_INFO << "Generating fragments..." << std::endl;

      // The fragments are generated twice: the first pass counts them per m/z bin, the second writes each
      // one straight to its place in fi_fragments_ / electron_fragments_, which end up partitioned into
      // ascending m/z bins as sortAndBucketFragments_() wants them - no intermediate copy of the fragments.
      // Both passes work on the same portions of the peptides (fixed, independent of the number of
      // threads); in every bin a portion writes behind the portions before it, so that a bin is filled
      // in ascending peptide order.
      // The bins start at fragment_min_mz_, but not below 1 Th (no singly charged ion is lighter), and end
      // at fragment_max_mz_ or after MAX_MZ_BINS bins. A fragment outside of them would be put into the last
      // bin and leave the order to the general way of sortAndBucketFragments_(), as does the single bin
      // used if the limits allow for no fragment in any bin.
      // Peptide-mass mode: the entries are the (M+H)+ of the prefixes of the mothers that, shifted by a sum of variable
      // modification deltas (mod_shifts_), can lie in [peptide:min_mass, peptide:max_mass]. querySpectrumPeptideMasses_()
      // checks the mass of every peptidoform; the margin only covers float rounding.
      const float entry_min_mz = static_cast<float>(static_cast<double>(peptide_min_mass_) - max_mod_shift_ - 0.01);
      const float entry_max_mz = static_cast<float>(static_cast<double>(peptide_max_mass_) - min_mod_shift_ + 0.01);
      const float lowest_mz = std::max(is_peptide_mass_mode_ ? entry_min_mz : fragment_min_mz_, 1.0f);
      const float highest_mz = is_peptide_mass_mode_ ? entry_max_mz : fragment_max_mz_;
      const bool binnable = (lowest_mz <= highest_mz);
      const auto [first_mz_bin, last_mz_bin] = mzBins(lowest_mz, highest_mz);
      const uint32_t first_bin = first_mz_bin, last = last_mz_bin; // (which the lambdas below capture)
      const size_t num_bins = size_t(last) + 1;
      const size_t portion_size = portionSize(num_bins);

      // Peptide-mass mode: the prefix entries are stored packed (entry_words_ + entry_lengths_, 5 bytes per entry; see the
      // design note in FragmentIndex.h) when every prefix length fits in a byte and no bin merges several true bins (then
      // sortPackedEntries_() reproduces the order sortBinnedFragmentsByMz() gives Fragments, bin by bin, from recomputed
      // masses). Decided here, before the passes: otherwise the entries are 8-byte Fragments as before.
      const uint32_t highest_bin = binnable ? (std::bit_cast<uint32_t>(highest_mz) >> MZ_BIN_SHIFT) : 0; // not clamped to MAX_MZ_BINS
      packed_entries_ = is_peptide_mass_mode_ && binnable && peptide_max_length_ >= 1 && peptide_max_length_ <= 255
                        && highest_bin < MZ_BIN_END && highest_bin - first_bin < MAX_MZ_BINS;
      if (is_peptide_mass_mode_)
      {
        OPENMS_LOG_INFO << "[FragmentIndex] Prefix entries: " << (packed_entries_ ? "packed, 5 bytes each (mother index + prefix length)"
                                                                                  : "8 bytes each (mother index + float mass)") << std::endl;
      }

      // peptide:deduplicate - protein occurrences are not distinct peptide hypotheses: of every peptidoform
      // (reconstructModifiedSequence(...).toString()) only the first entry is kept. The protein occurrences of the others
      // are recorded (getRemovedOccurrences()), so that getProteinOccurrences() still lists every protein occurrence,
      // including target/decoy shared sequences. Peptide-mass entries are mother peptides with different anchors, not scored
      // forms.
      // The entries of a peptidoform normally have equal residues and bitwise equal precursor_mz_ (generatePeptides()
      // adds the same masses in the same order), so they lie in one run of equal precursor_mz_. The first pass meets
      // them one after the other, their sequences in the cache, and keeps the first entry of every peptidoform
      // (samePeptidoform_()): its portions start at runs, and each moves its kept entries to its front, in place
      // (fresh memory would cost more page faults than the comparisons cost time). The portions are then closed up,
      // and the second pass works on what is left of each. Otherwise (a modification configured fixed and variable,
      // or alike rendered ones of different mass or residue) the rendered strings are compared beforehand.
      const bool deduplicate_requested = deduplicate_ && !unique_keys_ && !is_peptide_mass_mode_ && kept == nullptr; // (kept: done)
      const PeptidoformRendering_ rendering = deduplicate_requested ? peptidoformRendering_() : PeptidoformRendering_{};
      const bool deduplicate_by_string = deduplicate_requested && !rendering.runs_hold_peptidoforms;
      if (deduplicate_by_string)
      {
        sort_now();
        const Size removed = deduplicateByString_(fasta_entries);
        OPENMS_LOG_INFO << "Collapsed " << removed << " repeated peptidoform occurrences." << std::endl;
      }

      // Peptides that no spectrum can reach need no fragments (the open search windows reach nearly all peptides).
      // Before or after a deduplication makes no difference: a window keeps or drops a run of equal precursor m/z as a whole.
      // Peptide-mass mode: the mothers all stay (the entries refer to them by index); the entries no spectrum can reach
      // are left out instead (entry_reach below).
      // The windows are those of @p reach if given: the search is open or not by the parameters, also where the reach is
      // wider than the limit of a closed search (a calibration pass and the shift it finds, VerSEAlgorithm).
      const MSExperiment* spectra = nullptr;
      const Tolerances reach_tolerances = reach != nullptr ? *reach : getTolerances();
      if (searched_spectra && !isOpenSearchMode_()) { spectra = searched_spectra(fi_peptides_.size() + span_repeat_entries_); }
      if (spectra && !is_peptide_mass_mode_)
      {
        sort_now();
        keepPeptidesInPrecursorWindows_(*spectra, reach_tolerances);
      }
      // After searched_spectra(), which may change the threads of this thread (VerSE gives back the threads of a spectra
      // reader that it waited for)
#ifdef _OPENMP
      const int num_threads = omp_get_max_threads();
#else
      const int num_threads = 1;
#endif

      // Peptide-mass mode: the m/z ranges of the entries that querySpectrumPeptideMasses_() looks up for the spectra. For
      // every precursor window [lo, hi] of a spectrum (in the query's float arithmetic; a NaN or infinite bound or no searched
      // spectrum leaves every entry in) and every shift s of mod_shifts_, the query looks the entries in [lo - s - margin, hi - s + margin]
      // up; widened here by a margin of its own for a different rounding of the same expressions (an entry kept needlessly
      // costs memory only, an entry left out wrongly would change the results). The windows are merged first: the charges
      // and isotope errors of neighbouring precursors overlap, and the margin of a merged window, computed from its wider
      // bounds, is at least that of each window in it (the expressions are monotonic in their operands).
      EntryReach_ entry_reach;
      if (spectra && is_peptide_mass_mode_)
      {
        std::vector<std::pair<float, float>> windows;
        if (precursorWindows_(*spectra, false, windows, reach_tolerances))
        {
          size_t merged = 0;
          for (const std::pair<float, float>& window : windows)
          {
            if (merged > 0 && window.first <= windows[merged - 1].second) { windows[merged - 1].second = std::max(windows[merged - 1].second, window.second); }
            else { windows[merged++] = window; }
          }
          windows.resize(merged);
          entry_reach.ranges.reserve(windows.size() * mod_shifts_.size());
          for (const auto& [lo, hi] : windows)
          {
            // the look-up bounds of querySpectrumPeptideMasses_()
            const float margin = 8.0f * std::numeric_limits<float>::epsilon() * std::max(std::abs(lo), std::abs(hi)) + 1.5e-4f;
            for (const ModShift_& shift : mod_shifts_)
            {
              const float s = static_cast<float>(shift.sigma);
              const float range_lo = lo - s - margin;
              const float range_hi = hi - s + margin;
              entry_reach.ranges.emplace_back(range_lo - (1e-3f + 1e-6f * std::fabs(range_lo)), range_hi + (1e-3f + 1e-6f * std::fabs(range_hi)));
            }
          }
          entry_reach.finish();
        }
      }
      size_t unreachable_entries = 0; // left out in the counting pass
      const bool deduplicate = deduplicate_requested && !deduplicate_by_string;
      const size_t num_peptides = fi_peptides_.size();
      if (num_peptides > std::numeric_limits<UInt32>::max()) // (the fragments name their peptides with 32 bits)
      {
        throw Exception::InvalidParameter(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION, "The database has " + std::to_string(num_peptides)
                                          + " peptides, more than one fragment index holds (2^32). Search it in parts ('database:chunk_size').");
      }

      // What generateFragments...() write to in the first and in the second pass: BinCounter and BinWriter (above), and for
      // packed_entries_ one that writes the word and the length of a prefix entry to entry_words_ / entry_lengths_ at the place
      // its mass has in the bins; the mass itself is not stored (sortPackedEntries_() recomputes it)
      struct PackedBinWriter
      {
        PackedBinWriter(EntryWord* words_, EntryLength* lengths_, size_t* next_, uint32_t first_bin_, uint32_t last_) :
          words(words_), lengths(lengths_), next(next_), first_bin(first_bin_), last(last_) {}
        EntryWord* words;
        EntryLength* lengths;
        size_t* next;
        uint32_t first_bin, last;
        enum : size_t { capacity = 1024 };
        size_t size = 0;
        UInt32 buffer_word[capacity];
        float buffer_mz[capacity];
        uint8_t buffer_length[capacity];
        // Fragments of the normal path: never generated in peptide-mass mode (the sink exists there only)
        void emplace_back(UInt32 /*peptide_idx*/, float /*mz*/) {}
        void emplace_back(UInt32 word, float mz, size_t length)
        {
          buffer_word[size] = word;
          buffer_mz[size] = mz;
          buffer_length[size] = static_cast<uint8_t>(length); // <= peptide:max_size <= 255 (the condition of packed_entries_)
          if (++size == capacity) flush();
        }
        void flush()
        {
          for (size_t k = 0; k < size; ++k)
          {
            const size_t position = next[mzBinFrom(buffer_mz[k], first_bin, last)]++;
            words[position].word_ = buffer_word[k];
            lengths[position].length_ = buffer_length[k];
          }
          size = 0;
        }
      };

      // Whether the GPU searches the peptides without their fragments (leaveOutFragments_()) is decided before the
      // counting pass, from an upper bound of the fragments ((length - 1) ions of each series per peptide): the count would
      // take the generation of all fragments, which the GPU never uses. The pass then only deduplicates. (Near the
      // threshold, the bound may decide for the GPU where the count would not.)
      size_t fragment_bound = kept != nullptr ? kept->fragment_bound : 0;
      PeptidesToCome_ to_come;
      to_come.number = num_peptides;
      if (!is_peptide_mass_mode_)
      {
        const size_t series = size_t(add_b_ions_) + add_a_ions_ + (add_c_ions_ || electron_ions_) + add_y_ions_
                              + add_x_ions_ + add_z_ions_ + (add_zp1_ions_ || electron_ions_);
        size_t longest = 0, bonds = 0;
        #pragma omp parallel reduction(+ : bonds)
        { // (no reduction(max), which the OpenMP 2.0 of MSVC lacks)
          size_t longest_here = 0;
          #pragma omp for schedule(static) nowait
          for (SignedSize i = 0; i < static_cast<SignedSize>(num_peptides); ++i)
          {
            const size_t length = fi_peptides_[i].sequence_.second;
            longest_here = std::max(longest_here, length);
            bonds += length - (length > 0);
          }
          #pragma omp critical (FragmentIndex_longest)
          longest = std::max(longest, longest_here);
        }
        to_come.longest = longest;
        to_come.bonds = bonds;
        fragment_bound = std::max(fragment_bound, bonds * series);
      }
      fragment_bound_ = fragment_bound;
      // (a mass partition is searched on the CPU, by its route)
      // (startGPUContext()'s one_part_by_total counts once: a later build of this index, e.g. with other ions, takes the device as it is)
      const size_t by_total = std::exchange(one_part_by_total_, 0);
      plan_ = bins != nullptr ? "on the CPU (a database partitioned by mass)." : "on the CPU ('low_memory')."; // (else leaveOutFragments_())
      const bool reference = gpuTestHooks_().host_without_fragments && bins == nullptr && !is_peptide_mass_mode_; // (test)
      // The device is set up next to the first pass, if that only deduplicates. Where the plan counts on it (by_total), it is asked for its
      // free memory there as well: the pass does not wait for its context
      const bool may_beside = deduplicate && !reference && of != BuildOf_::PART_PEPTIDES && num_threads > 1 && !VerSEResources::GPU_SHARES_MEMORY;
      bool ask_beside = false;
      const bool without_fragments = reference || of == BuildOf_::PART_PEPTIDES
                                     || (bins == nullptr && !is_peptide_mass_mode_
                                         && leaveOutFragments_(fragment_bound, num_peptides, by_total, may_beside && by_total > 0 ? &ask_beside : nullptr));

      // The first pass sorts the peptides as well where it is the only one: its portions are their buckets then
      if (!without_fragments || !deduplicate) sort_now();
      const SignedSize num_portions = static_cast<SignedSize>(!buckets.empty() ? buckets.size() - 1 : (num_peptides + portion_size - 1) / portion_size);

      // Per portion and bin: the number of fragments (first pass), then the position of the next one (second pass).
      // Not without fragments, which counts none (2 bytes per peptide: 2.4 GB for 1.2e9 phospho peptides).
      const size_t table_size = without_fragments ? 0 : num_portions * num_bins;
      CountTable positions(table_size);
      CountTable electron_positions(electron_ions_ ? table_size : 0); // ions:electron_ions

      // Residue masses with the fixed modifications included, for peptides without variable modifications.
      // They yield the same fragment masses as the array of per-residue deltas used otherwise: with that,
      // the generator adds the delta to the residue mass (the sum stored here) or, for a residue without
      // fixed modification, +0.0, which leaves the mass as it is (no mass in the table is -0.0).
      initFixedResidueMasses_();

      // Unified fragment generation path for all cases.
      // For modified peptides: reconstruct per-residue deltas from bitmask + mod tables.
      // No AASequence construction, no ModifiedPeptideGenerator.
      // mod_masses: buffer for the per-residue mass deltas, kept by the caller (no allocation per peptide)
      // unreachable: counts the entries left out because no spectrum reaches them (peptide-mass mode)
      const auto generate_fragments_of = [&](const size_t peptide_idx, vector<double>& mod_masses, auto& fragment_sink, auto& electron_sink,
                                             size_t& unreachable)
      {
        if (without_fragments) return;
        if (is_peptide_mass_mode_)
        {
          const Peptide& pep = fi_peptides_[peptide_idx];
          const char* seq_ptr = fasta_entries[pep.protein_idx].sequence.c_str() + pep.sequence_.first;
          const size_t seq_len = pep.sequence_.second;
          // mother: one entry per prefix that the query can realize (that passes peptide:motif) and that a searched
          // spectrum reaches (entry_reach), holding its (M+H)+ with fixed modifications (the mass generatePeptides() would
          // give the unmodified peptide) and, with entry_sites_, an upper bound of its variable modification sites
          // (buildModSlots_() makes at most one slot per terminal modification and per modification of each residue)
          uint32_t sites = static_cast<uint32_t>(variable_nterm_mods_.size() + variable_cterm_mods_.size());
          forEachPrefixMass_(seq_ptr, seq_len, [&](size_t length, double mass)
          {
            sites += static_cast<uint32_t>(variable_mod_table_[static_cast<unsigned char>(seq_ptr[length - 1])].size());
            const float mz = static_cast<float>(mass);
            if (length >= peptide_min_length_ && mz >= entry_min_mz && mz <= entry_max_mz && matchesMotif_(seq_ptr, length))
            {
              // the same test in both passes: a function of the mass alone
              if (entry_reach.active && !entry_reach.reaches(mz))
              {
                ++unreachable;
                return true;
              }
              const UInt32 entry = entry_sites_
                ? (static_cast<UInt32>(peptide_idx) | (std::min(sites, ENTRY_MAX_SITES_) << ENTRY_SITES_SHIFT_))
                : static_cast<UInt32>(peptide_idx);
              fragment_sink.emplace_back(entry, mz, length);
            }
            return true;
          });
        }
        else generatePeptidoformFragments_(fragment_sink, electron_sink, fasta_entries, peptide_idx, mod_masses);
      };

      // Portion p takes the peptides [portion_start[p], portion_start[p + 1]). With deduplication, the first pass's
      // portions start at the first run of equal precursor_mz_ that begins at or after their nominal start.
      vector<size_t> portion_start(num_portions + 1, num_peptides);
      // (in parallel: the runs hold thousands of peptides in a large database)
      #pragma omp parallel for schedule(static)
      for (SignedSize portion = 0; portion < num_portions; ++portion)
      {
        size_t start = buckets.empty() ? static_cast<size_t>(portion) * portion_size : buckets[portion]; // (equal masses share a bucket)
        while (deduplicate && buckets.empty() && start > 0 && start < num_peptides && fi_peptides_[start].precursor_mz_ == fi_peptides_[start - 1].precursor_mz_) ++start;
        portion_start[portion] = start;
      }
      vector<size_t> kept_count(deduplicate ? num_portions : 0); // first pass: entries kept of each portion
      // First pass, too: closes up the portions. The kept entries of each are numbered on from those of the portions before. Once
      // these are compared, a portion moves to the left, onto kept entries of earlier portions only, after these have moved. Each
      // thread that has compared a portion moves those that can, in order, and waits only for the portions whose kept entries it
      // covers (moved[q]: 1 once q has moved). A portion waits only for portions handed out before it: none waits forever.
      struct
      {
        std::mutex m;
        SignedSize compared = 0, next = 0, closed = 0; // all portions before are compared, are moving or have moved, have moved
      } closing;
      vector<char> compared(kept_count.size(), 0);
      vector<size_t> closed_start(deduplicate ? num_portions + 1 : 0, 0); // of the closed portions
      vector<std::atomic<int>> moved(kept_count.size());
      PeptidesMade made;
      const auto closeUp = [&](const SignedSize finished)
      {
        const auto moves = [&](const SignedSize portion) { return kept_count[portion] != 0 && closed_start[portion] != portion_start[portion]; };
        std::unique_lock<std::mutex> lock(closing.m);
        compared[finished] = 1;
        for (; closing.compared < num_portions && compared[closing.compared]; ++closing.compared)
        {
          closed_start[closing.compared + 1] = closed_start[closing.compared] + kept_count[closing.compared];
        }
        while (closing.next < closing.compared)
        {
          const SignedSize portion = closing.next++;
          lock.unlock();
          if (moves(portion))
          {
            const size_t to = closed_start[portion];
            for (SignedSize q = portion - 1; q >= 0 && portion_start[q] + kept_count[q] > to; --q)
            {
              if (portion_start[q] >= to + kept_count[portion]) continue;
              int done = moved[q].load(std::memory_order_acquire);
              if (done == 0)
              {
                // A portion moves in microseconds: spin that long, then sleep. A yield would hand the CPU to another
                // job's thread for its whole time slice; a thread that slept is scheduled again at once. A longer spin
                // is faster on idle CPUs but slower on CPUs shared with other jobs. Windows sleeps for a tick of its
                // timer (up to 16 ms), so its threads yield. No std::atomic::wait(): the notify_all() of libstdc++ 13
                // after a release store can miss a thread that is about to sleep, and the build stands still.
                const auto spin_end = std::chrono::steady_clock::now() + std::chrono::microseconds(50);
                for (unsigned spins = 1; done == 0; done = moved[q].load(std::memory_order_acquire), ++spins)
                {
                  if (spins % 256 != 0 || std::chrono::steady_clock::now() <= spin_end) continue;
#ifdef _MSC_VER
                  std::this_thread::yield();
#else
                  std::this_thread::sleep_for(std::chrono::microseconds(10));
#endif
                }
              }
            }
            const auto from = fi_peptides_.begin() + portion_start[portion];
            std::copy(from, from + kept_count[portion], fi_peptides_.begin() + to);
          }
          moved[portion].store(1, std::memory_order_release);
          lock.lock();
          const SignedSize before = closing.closed;
          while (closing.closed < closing.next && moved[closing.closed].load(std::memory_order_relaxed) != 0) ++closing.closed;
          if (closing.closed != before) made.ready(closed_start[closing.closed]);
        }
      };
      // First pass: the entries each portion removed, with the position of their kept entry within the portion,
      // in the order met (getRemovedOccurrences())
      vector<vector<RemovedOccurrence>> removed_of_portion(deduplicate ? num_portions : 0);
      // Key of a peptide within its run: a hash of its length and of up to 8 residues after the first and before the
      // last one, and of its active modification slots where these name the peptidoform (the same residues give the
      // same slots, and no two variable modifications render alike). Equal peptidoforms agree in them, the peptides
      // of a run mostly differ in them (distinct ones of one composition, or the sites of a modification). 32 bits,
      // so that the comparison with all keys of a run vectorises; equal keys are only candidates.
      const bool key_has_slots = !rendering.slots_depend_on_context && rendering.unique_variable_renderings;
      // Otherwise (a protein-terminal variable modification, e.g. Acetyl (Protein N-term), gives a peptide other slots
      // at a protein terminus), the key hashes the peptide's rendering (renderPeptidoform_()): samePeptidoform_() holds
      // only for equal renderings, so equal peptidoforms keep equal keys, while the site isomers of a run get different
      // ones. Without it they shared one key, and each was compared with all kept isomers of its run: quadratic in the
      // isomers (hundreds per run with Phospho (STY) and TMT6plex (S)). Keys are compared within a run only: the short
      // runs keep the cheaper key. Unmodified peptides keep slots 0: with runs_hold_peptidoforms, a variable
      // modification renders unlike any residue or fixed modification.
      // Rendering is slow, and not needed if the only slots that depend on the context are those of protein-N-terminal
      // modifications of the terminus itself (Acetyl (Protein N-term)): they are the first slots, and without their bits
      // the masks of equal peptidoforms agree (active ones, set apart in the upper half, are on both or on neither).
      const bool key_has_rendering = !key_has_slots;
      const auto protein_terminal = [](const VarModEntry& entry)
      { return entry.term_spec == ResidueModification::PROTEIN_N_TERM || entry.term_spec == ResidueModification::PROTEIN_C_TERM; };
      const bool key_drops_slots = key_has_rendering && rendering.unique_variable_renderings
                                   && std::none_of(variable_cterm_mods_.begin(), variable_cterm_mods_.end(), protein_terminal)
                                   && std::all_of(variable_mod_table_.begin(), variable_mod_table_.end(), [&](const vector<VarModEntry>& entries)
                                      { return std::none_of(entries.begin(), entries.end(), protein_terminal); });
      uint32_t protein_nterm_slots = 0; // their bits in the masks of a peptide at a protein N-terminus
      for (size_t i = 0; i < std::min(variable_nterm_mods_.size(), MAX_ENUMERATED_SLOTS); ++i)
      {
        if (protein_terminal(variable_nterm_mods_[i])) protein_nterm_slots |= 1u << i;
      }
      const auto runKey = [&](const Peptide& peptide, const bool long_run, vector<uint32_t>& tokens)
      {
        uint64_t residues = 0;
        const size_t length = peptide.sequence_.second;
        const char* sequence = fasta_entries[peptide.protein_idx].sequence.data() + peptide.sequence_.first;
        if (length >= sizeof(residues) + 2) std::memcpy(&residues, sequence + 1, sizeof(residues));
        else if (length > 2) std::memcpy(&residues, sequence + 1, length - 2);
        uint64_t slots = key_has_slots ? peptide.mod_bitmask_ : 0;
        if (key_drops_slots && long_run)
        {
          uint32_t mask = peptide.mod_bitmask_;
          if (mask != 0 && isProteinNTerminal_(fasta_entries[peptide.protein_idx].sequence, peptide.sequence_.first))
          {
            slots = uint64_t(mask & protein_nterm_slots) << 32;
            for (uint32_t drop = protein_nterm_slots; drop != 0; drop ^= std::bit_floor(drop)) // from the highest bit
            {
              const uint32_t below = std::bit_floor(drop) - 1;
              mask = (mask & below) | ((mask >> 1) & ~below);
            }
          }
          slots |= mask;
        }
        else if (key_has_rendering && long_run && peptide.mod_bitmask_ != 0)
        {
          renderPeptidoform_(peptide, fasta_entries, rendering, tokens);
          for (const uint32_t token : tokens) slots = mix64(slots ^ token);
        }
        const uint64_t mixed = (residues ^ (static_cast<uint64_t>(length) << 48)) * 0x9E3779B97F4A7C15ull + slots * 0xC2B2AE3D27D4EB4Full;
        return static_cast<uint32_t>(mixed >> 32);
      };

      // One pass over all peptides (first_pass: the counting one); make_sink(electron ions?, table row of the portion)
      // returns what a set of fragments is written to. The peptides are sorted by mass and heavier ones have more
      // fragments: the portions are handed out one by one so that all threads stay busy.
      const auto generate_fragments = [&](const auto make_sink, const bool first_pass)
      {
        RegionError error;
        #pragma omp parallel
        {
          vector<double> mod_masses;
          vector<uint32_t> run_keys;           // keys of the kept entries of the current run
          vector<Peptide> run_entries;         // the kept entries of the current run
          vector<UInt32> run_positions;        // their positions within the portion's kept entries
          vector<uint32_t> tokens_a, tokens_b; // samePeptidoform_()
          vector<uint32_t> key_tokens;         // runKey()
          // the kept entries of a long run by key: a chained table sized from the run's length (head per slot, next per entry)
          vector<uint32_t> run_heads, run_next;
          int run_shift = 0;
          size_t run_length = 0;
          constexpr size_t long_run = 64;
          MassBuckets::Sorter sort;
          size_t unreachable = 0;
          const size_t size = fi_peptides_.size();
          #pragma omp for schedule(dynamic)
          for (SignedSize portion = 0; portion < num_portions; ++portion)
          try
          {
            auto fragment_sink = make_sink(false, positions.empty() ? nullptr : positions.data() + portion * num_bins);
            auto electron_sink = make_sink(true, electron_positions.empty() ? nullptr : electron_positions.data() + portion * num_bins);
            const size_t begin = portion_start[portion];
            const size_t end = portion_start[portion + 1];
            const bool deduplicating = deduplicate && first_pass;
            if (!buckets.empty()) sort(fi_peptides_.data() + begin, end - begin);
            // Deduplicating portions rewrite their entries: look ahead only within the own portion then.
            const size_t ahead_end = deduplicating ? end : size;
            size_t kept = 0;
            for (size_t peptide_idx = begin; peptide_idx < end; ++peptide_idx)
            {
              // Sorted by mass, the peptides come from the proteins in no order: fetch the sequences of the
              // next ones (first the string object, then its characters) while this one is worked on
              if (peptide_idx + 16 < ahead_end)
              {
                prefetchForRead(&fasta_entries[fi_peptides_[peptide_idx + 16].protein_idx].sequence, 0);
                const Peptide& ahead = fi_peptides_[peptide_idx + 8];
                prefetchForRead(fasta_entries[ahead.protein_idx].sequence.data(), ahead.sequence_.first);
              }
              if (!deduplicating)
              {
                generate_fragments_of(peptide_idx, mod_masses, fragment_sink, electron_sink, unreachable);
                continue;
              }
              const Peptide peptide = fi_peptides_[peptide_idx];
              if (peptide_idx == begin || peptide.precursor_mz_ != run_entries.front().precursor_mz_)
              {
                run_keys.clear();
                run_entries.clear();
                run_positions.clear();
                // the run's length (a sequential look at the masses; a run lies in one portion) sizes its table
                size_t run_end = peptide_idx + 1;
                while (run_end < end && fi_peptides_[run_end].precursor_mz_ == peptide.precursor_mz_) ++run_end;
                run_length = run_end - peptide_idx;
                if (run_length > long_run)
                {
                  run_shift = 64 - static_cast<int>(std::bit_width(2 * run_length));
                  run_heads.assign(size_t(1) << (64 - run_shift), UINT32_MAX);
                  run_next.clear();
                }
              }
              const uint32_t key = runKey(peptide, run_length > long_run, key_tokens);
              // Long runs are mostly distinct peptides of one composition: test all keys at once, without branches,
              // and compare entries only where a key matches.
              bool candidate = false;
              if (run_length <= long_run) { for (const uint32_t earlier : run_keys) candidate |= (earlier == key); }
              size_t repeated = run_keys.size(); // the kept entry this one repeats, if any
              for (size_t k = 0; candidate && k < run_keys.size(); ++k)
              {
                if (run_keys[k] == key && samePeptidoform_(run_entries[k], peptide, fasta_entries, rendering, tokens_a, tokens_b))
                {
                  repeated = k;
                  break;
                }
              }
              if (run_length > long_run)
              {
                // the site isomers of a phosphopeptide make runs of hundreds: the keys of a long run in a hash table
                // (all pairs would cost quadratic time; at most one kept entry can be the one this entry repeats)
                const size_t slot = static_cast<size_t>((uint64_t(key) * 0x9E3779B97F4A7C15ull) >> run_shift);
                for (uint32_t k = run_heads[slot]; k != UINT32_MAX; k = run_next[k])
                {
                  if (run_keys[k] == key && samePeptidoform_(run_entries[k], peptide, fasta_entries, rendering, tokens_a, tokens_b))
                  {
                    repeated = k;
                    break;
                  }
                }
                if (repeated == run_keys.size())
                {
                  run_next.push_back(run_heads[slot]);
                  run_heads[slot] = static_cast<uint32_t>(run_keys.size());
                }
              }
              if (repeated < run_keys.size())
              {
                if (!occurrences_lost_) removed_of_portion[portion].push_back({run_positions[repeated], peptide.protein_idx, peptide.sequence_.first});
                continue;
              }
              run_keys.push_back(key);
              run_entries.push_back(peptide);
              run_positions.push_back(static_cast<UInt32>(kept));
              fi_peptides_[begin + kept] = peptide; // at or before peptide_idx
              generate_fragments_of(begin + kept, mod_masses, fragment_sink, electron_sink, unreachable); // the counter ignores the index
              ++kept;
            }
            fragment_sink.flush();
            electron_sink.flush();
            if (deduplicating)
            {
              kept_count[portion] = kept;
              closeUp(portion);
            }
          }
          catch (...)
          {
            error.keep();
          }
          if (first_pass)
          {
            #pragma omp atomic
            unreachable_entries += unreachable;
          }
        }
        error.rethrow();
      };

      // The device is set up meanwhile, and takes the peptides that have moved
      const bool beside = may_beside && without_fragments;
      struct Device
      {
        PeptidesMade& made;
        Internal::VerSEAlgorithmHelpers::OmpRootThread thread;
        bool ready = false;
        RegionError error;
        void join() { if (thread.joinable()) thread.join(); }
        ~Device()
        {
          made.giveUp();
          join();
        }
      } device {made, {}, false, {}};
      if (beside)
      {
        to_come.made = [&made](const size_t n) { return made.await(n); };
        device.thread = Internal::VerSEAlgorithmHelpers::OmpRootThread([&, to_come]()
        {
          Internal::VerSEAlgorithmHelpers::setThreadsOfHelper(num_threads);
          try
          {
            device.ready = (!ask_beside || leaveOutFragments_(fragment_bound, num_peptides, by_total)) && setUpDeviceInBuild_(fasta_entries, fragment_bound, to_come);
          }
          catch (...) { device.error.keep(); }
        }, num_threads);
      }

      // First pass: count
      if (deduplicate || !without_fragments)
      {
        generate_fragments([&](bool /*electron*/, size_t* count) { return BinCounter{count, first_bin, last}; }, true);
      }

      if (deduplicate)
      {
        portion_start.swap(closed_start);
        const size_t kept_total = portion_start[num_portions];
        made.end(kept_total);
        to_come.number = kept_total;
        OPENMS_LOG_INFO << "Collapsed " << (num_peptides - kept_total) << " repeated peptidoform occurrences." << std::endl;
        if (num_peptides - kept_total > num_peptides / 4) device.join(); // (it reads what moves below)
        fi_peptides_.erase(fi_peptides_.begin() + kept_total, fi_peptides_.end());
        // The storage of the removed entries back if they were many (a redundant database: the repeated spans that
        // generatePeptides() did not collapse). The kept entries are copied as generatePeptides() merges them.
        if (num_peptides - kept_total > num_peptides / 4)
        {
          vector<Peptide> kept(kept_total); // (Peptide() writes nothing)
          adviseHugePages(kept);
          #pragma omp parallel for schedule(static, 1)
          for (int t = 0; t < num_threads; ++t)
          {
            const size_t from = kept_total * t / num_threads, to = kept_total * (t + 1) / num_threads;
            std::copy(fi_peptides_.begin() + from, fi_peptides_.begin() + to, kept.begin() + from);
          }
          releasePagesInParallel(fi_peptides_);
          fi_peptides_.swap(kept);
        }

        // The removed occurrences under the final index of their kept entry, in index order; stable, so that the
        // occurrences of an entry stay in the order met. A run, and so every kept entry with its repeats, lies in one
        // portion, and the portions hold ascending ranges of the index: they are sorted each on its own.
        vector<size_t> removed_start(num_portions + 1, 0);
        for (SignedSize portion = 0; portion < num_portions; ++portion)
        {
          removed_start[portion + 1] = removed_start[portion] + removed_of_portion[portion].size();
        }
        removed_occurrences_.clear();
        removed_occurrences_.resize(removed_start[num_portions]);
        #pragma omp parallel for schedule(dynamic)
        for (SignedSize portion = 0; portion < num_portions; ++portion)
        {
          vector<RemovedOccurrence>& removed = removed_of_portion[portion];
          for (RemovedOccurrence& occurrence : removed) occurrence.peptide_idx += static_cast<UInt32>(portion_start[portion]);
          std::stable_sort(removed.begin(), removed.end(),
                           [](const RemovedOccurrence& a, const RemovedOccurrence& b) { return a.peptide_idx < b.peptide_idx; });
          std::copy(removed.begin(), removed.end(), removed_occurrences_.begin() + removed_start[portion]);
          vector<RemovedOccurrence>().swap(removed);
        }
      }
      if (of == BuildOf_::PART_PEPTIDES) return;
      if (without_fragments)
      {
        device.join();
        device.error.rethrow();
        if (!reference && !(beside ? device.ready : setUpDeviceInBuild_(fasta_entries, fragment_bound, to_come)))
        {
          // 'auto' and the device failed: the fragments on the CPU, not the search without them there (hours)
          CountTable().swap(positions); // (not kept through the rebuild)
          CountTable().swap(electron_positions);
          cpu_index_ = true;
          try
          {
            if (kept != nullptr) kept->peptides = std::move(fi_peptides_);
            buildImpl_(fasta_entries, searched_spectra, bins, bin, reach, kept, of);
          }
          catch (...) { cpu_index_ = false; throw; }
          cpu_index_ = false;
          return;
        }
        without_fragments_ = true;
        fillMassBins_();
        is_build_ = true;
        return;
      }
      // Fragment's default constructor leaves the new elements uninitialised: the second pass writes them first
      // (so do EntryWord's and EntryLength's)
      const size_t num_entries = countsToPositions(positions, num_bins), num_electron = countsToPositions(electron_positions, num_bins);
      VerSEResources::requireMemory(num_entries * (packed_entries_ ? sizeof(EntryWord) + sizeof(EntryLength) : sizeof(Fragment)) + num_electron * sizeof(Fragment),
                                    "The fragment index", "Search with more memory, or the database in smaller parts ('database:chunk_size', 0: as the memory asks for).");
      // packed_entries_: where each bin starts (the positions of the first portion, before the second pass advances
      // them), for the sort by bin
      vector<size_t> bin_start;
      if (packed_entries_)
      {
        bin_start.assign(num_bins, 0); // (no table without peptides: every bin starts at 0 and is empty)
        if (!positions.empty()) std::copy(positions.begin(), positions.begin() + num_bins, bin_start.begin());
        bin_start.push_back(num_entries);
        entry_words_.resize(num_entries);
        entry_lengths_.resize(num_entries);
        adviseHugePages(entry_words_);
        adviseHugePages(entry_lengths_);
      }
      else
      {
        fi_fragments_.resize(num_entries);
        adviseHugePages(fi_fragments_);
      }
      electron_fragments_.resize(num_electron);
      adviseHugePages(electron_fragments_);
      if (entry_reach.active)
      {
        // num_entries counts the kept prefix entries in either representation (packed or Fragment)
        OPENMS_LOG_INFO << "The precursor windows of the spectra reach " << num_entries << " of "
                        << (num_entries + unreachable_entries) << " prefix entries." << std::endl;
      }

      // Second pass: write
      if (packed_entries_)
      {
        generate_fragments([&](bool /*electron*/, size_t* next)
        {
          // the electron sink receives nothing in peptide-mass mode (it gets no table row either)
          return PackedBinWriter(entry_words_.data(), entry_lengths_.data(), next, first_bin, last);
        }, false);
      }
      else
      {
        generate_fragments([&](bool electron, size_t* next)
        {
          return BinWriter<Fragment>((electron ? electron_fragments_ : fi_fragments_).data(), next, first_bin, last);
        }, false);
      }

      OPENMS_LOG_INFO << "Sorting fragments..." << std::endl;

      // Empty database (no peptide passed length / mass / motif filters): nothing to bucket.
      // Mark as built and return — guards against the OMP loop below dividing by zero
      // when bucketsize_ becomes 0. This is a real risk for immunopeptidomics FASTAs that
      // contain entries shorter than peptide:min_size.
      if (fi_fragments_.empty() && electron_fragments_.empty() && entry_words_.empty())
      {
        bucketsize_ = 1; // keep non-zero to preserve bucket-walking loop invariants
        OPENMS_LOG_INFO << "[FragmentIndex] No fragments generated — index is empty." << std::endl;
        fillMassBins_();
        is_build_ = true;
        return;
      }

      setBucketSize_();
      OPENMS_LOG_INFO << "Creating DB with bucket_size " << bucketsize_ << endl;

      if (is_peptide_mass_mode_ && packed_entries_)
      {
        // As below, for the packed entries: sorted within their bins from recomputed masses (no bin merges several true
        // bins, see the condition of packed_entries_, so the bins are the sorted order's partition)
        sortPackedEntries_(fasta_entries, bin_start, first_bin);
        bucket_min_mz_.resize((entry_words_.size() + bucketsize_ - 1) / bucketsize_);
        const SignedSize num_buckets = static_cast<SignedSize>(bucket_min_mz_.size());
        #pragma omp parallel for schedule(static)
        for (SignedSize b = 0; b < num_buckets; ++b) { bucket_min_mz_[b] = packedEntryMz_(static_cast<size_t>(b) * bucketsize_, fasta_entries); } // (MSVC 19.44 crashes without the braces)
      }
      else if (is_peptide_mass_mode_)
      {
        // querySpectrumPeptideMasses_() looks the prefix masses up by binary search in the whole index, sorted by m/z (the
        // buckets are not ordered by peptide). Only queryPeaks() reads the directories, which are not built.
        if (!sortBinnedFragmentsByMz(fi_fragments_))
        {
          boost::sort::block_indirect_sort(fi_fragments_.begin(), fi_fragments_.end(), [](const Fragment& a, const Fragment& b)
          {
            return std::tie(a.fragment_mz_, a.peptide_idx_) < std::tie(b.fragment_mz_, b.peptide_idx_);
          }, static_cast<uint32_t>(num_threads));
        }
        bucket_min_mz_.resize((fi_fragments_.size() + bucketsize_ - 1) / bucketsize_);
        for (size_t b = 0; b < bucket_min_mz_.size(); ++b) bucket_min_mz_[b] = fi_fragments_[b * bucketsize_].fragment_mz_;
      }
      else
      {
        sortAndBucketFragments_(fi_fragments_, bucket_min_mz_, num_threads);
        // ions:electron_ions: the c and z+1 ions get buckets of their own, walked only on request
        sortAndBucketFragments_(electron_fragments_, electron_bucket_min_mz_, num_threads);
        buildDirectories_();
      }

      fillMassBins_();
      planOpenSearch_();
      is_build_ = true;
      OPENMS_LOG_INFO << "Fragment index built!" << endl;
  }

  void FragmentIndex::setBucketSize_()
  {
    /// A closed search reads, in every bucket that the tolerance window of a peak reaches, the few fragments of the
    /// peptides in its precursor windows. Small buckets cost it a cache miss each: a window of 0.03 Da held 100 buckets
    /// of 4096 fragments in an index of 13 billion. Large ones hold many fragments outside of the tolerance window. The
    /// sum of both is smallest at a size that grows with the square root of the index: about 4 * sqrt(fragments), with
    /// a flat optimum. An open search reads a large part of every bucket and keeps small ones (as its GPU search needs).
    bucketsize_ = 4096;
    if (!is_peptide_mass_mode_ && !isOpenSearchMode_())
    {
      while (bucketsize_ * bucketsize_ / 16 < fi_fragments_.size()) bucketsize_ *= 2;
    }
  }

  void FragmentIndex::indexFragmentsOnHost(std::span<const FASTAFile::FASTAEntry> fasta_entries, const std::function<bool(Size)>& fits)
  {
    if (hostFragmentsBeside() > 0 && !host_begun_.on.exchange(true)) buildHostIndex_(fasta_entries, fits, true);
  }

  void FragmentIndex::buildHostIndex_(std::span<const FASTAFile::FASTAEntry> fasta_entries, const std::function<bool(Size)>& fits, const bool beside)
  {
    const auto begin = std::chrono::steady_clock::now();
    struct Unfinished // however this ends without a ready index, what it holds is freed
    {
      FragmentIndex& index;
      ~Unfinished()
      {
        if (index.host_ready_.on) return;
        releasePagesInParallel(index.fi_fragments_);
        std::vector<Fragment>().swap(index.fi_fragments_);
        std::vector<Fragment>().swap(index.electron_fragments_);
        std::vector<float>().swap(index.bucket_min_mz_);
        std::vector<float>().swap(index.electron_bucket_min_mz_);
        index.directory_ = BucketDirectory_();
        index.electron_directory_ = BucketDirectory_();
        index.hostBuildEnded_(false);
      }
    } unfinished {*this};
    // Beside a device, the index is not needed once the last file has left the search (abandonHost()): its build then ends at
    // the next portion of a pass, the next m/z bin of the sort or the next of its steps
    const std::atomic<bool>* const stop = beside ? &abandon_host_.on : nullptr;
    int step = 0;
    const auto abandoned = [&]()
    {
      if (!beside) return false;
      if (abandon_host_.on)
      {
        OPENMS_LOG_INFO << "[FragmentIndex] The search has ended: the fragments are not indexed on the host." << std::endl;
        return true;
      }
      if (++step == gpuTestHooks_().host_abandon) abandonHost(); // (test: during the step that follows)
      return false;
    };
    for (int ms = 0; beside && ms < 1000 * gpuTestHooks_().host_hold && !abandon_host_.on; ++ms) std::this_thread::sleep_for(std::chrono::milliseconds(1)); // (test)
    if (abandoned()) return;

    // The fragments are counted, written, sorted and bucketed as by buildImpl_(), in the same portions of the peptides. Only
    // these members change, which no query reads before hostReady().
    const auto [first_mz_bin, last_mz_bin] = mzBins(fragment_min_mz_, fragment_max_mz_);
    const uint32_t first_bin = first_mz_bin, last = last_mz_bin;
    const size_t num_bins = size_t(last) + 1, portion_size = portionSize(num_bins), num_peptides = fi_peptides_.size();
    const SignedSize num_portions = static_cast<SignedSize>((num_peptides + portion_size - 1) / portion_size);
    CountTable positions(num_portions * num_bins), electron_positions(electron_ions_ ? num_portions * num_bins : 0);
    const auto generate_fragments = [&](const auto make_sink) // (as in buildImpl_())
    {
      RegionError error;
      #pragma omp parallel
      {
        std::vector<double> mod_masses;
        #pragma omp for schedule(dynamic)
        for (SignedSize portion = 0; portion < num_portions; ++portion)
        try
        {
          if (stop != nullptr && stop->load(std::memory_order_relaxed)) continue;
          auto fragment_sink = make_sink(false, positions.data() + portion * num_bins);
          auto electron_sink = make_sink(true, electron_positions.empty() ? nullptr : electron_positions.data() + portion * num_bins);
          const size_t end = std::min(num_peptides, (portion + 1) * portion_size);
          for (size_t i = portion * portion_size; i < end; ++i)
          {
            if (i + 16 < num_peptides)
            {
              prefetchForRead(&fasta_entries[fi_peptides_[i + 16].protein_idx].sequence, 0);
              const Peptide& ahead = fi_peptides_[i + 8];
              prefetchForRead(fasta_entries[ahead.protein_idx].sequence.data(), ahead.sequence_.first);
            }
            generatePeptidoformFragments_(fragment_sink, electron_sink, fasta_entries, i, mod_masses);
          }
          fragment_sink.flush();
          electron_sink.flush();
        }
        catch (...)
        {
          error.keep();
        }
      }
      error.rethrow();
    };
    generate_fragments([&](bool /*electron*/, size_t* count) { return BinCounter{count, first_bin, last}; });
    if (abandoned()) return;
    const size_t num_fragments = countsToPositions(positions, num_bins), num_electron = countsToPositions(electron_positions, num_bins);
    if (num_fragments == 0) return; // (nothing to search with)
    if (!fits(num_fragments + num_electron))
    {
      OPENMS_LOG_INFO << "[FragmentIndex] The memory left does not hold the " << num_fragments + num_electron
                      << " fragments: they are not indexed on the host." << std::endl;
      return;
    }
    fi_fragments_.resize(num_fragments);
    adviseHugePages(fi_fragments_);
    electron_fragments_.resize(num_electron);
    adviseHugePages(electron_fragments_);
    generate_fragments([&](bool electron, size_t* next)
    {
      return BinWriter<Fragment>((electron ? electron_fragments_ : fi_fragments_).data(), next, first_bin, last);
    });
    if (abandoned()) return;
#ifdef _OPENMP
    const int num_threads = omp_get_max_threads();
#else
    const int num_threads = 1;
#endif
    setBucketSize_();
    sortAndBucketFragments_(fi_fragments_, bucket_min_mz_, num_threads, stop);
    sortAndBucketFragments_(electron_fragments_, electron_bucket_min_mz_, num_threads, stop);
    if (abandoned()) return;
    buildDirectories_(stop);
    if (abandoned()) return;
    hostBuildEnded_(true);
    OPENMS_LOG_INFO << "[FragmentIndex] Host index " << (beside ? "beside" : "in place of") << " the GPU: " << num_fragments + num_electron << " fragments in "
                    << std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - begin).count() / 1000.0
                    << " s." << std::endl;
  }

  void FragmentIndex::sortPackedEntries_(std::span<const FASTAFile::FASTAEntry> fasta_entries,
                                         const std::vector<size_t>& bin_start, uint32_t first_bin)
  {
    // sortBinnedFragmentsByMz() for the packed entries: a stable counting sort of each bin by the m/z bits within the bin
    // (the "cell"), with the masses recomputed into a key array of the bin. The order among equal masses stays that of
    // the arrival (ascending mother, then length), as with Fragments. The mothers of a bin's entries lie anywhere in
    // fi_peptides_ and the FASTA: fetched ahead as querySpectrumPeptideMasses_() fetches them.
    const SignedSize num_bins = static_cast<SignedSize>(bin_start.size()) - 1;
    constexpr size_t num_cells = size_t(1) << MZ_BIN_SHIFT;
    const UInt32 mother_mask = entry_sites_ ? ENTRY_MOTHER_MASK_ : ~UInt32{0};
    const EntryWord* const words = entry_words_.data();
    size_t largest_bin = 0;
    for (SignedSize b = 0; b < num_bins; ++b) largest_bin = std::max(largest_bin, bin_start[b + 1] - bin_start[b]);
    // The scratch of the sort: 9 bytes (key, word, length) per entry of the bin a thread sorts, plus the cell table
    OPENMS_LOG_INFO << "[FragmentIndex] Sorting " << entry_words_.size() << " packed prefix entries in " << num_bins
                    << " m/z bins (largest bin " << largest_bin << " entries; sort scratch 9 bytes per entry of a bin per thread)."
                    << std::endl;

    bool consistent = true;
    std::exception_ptr error; // an exception (std::bad_alloc of the scratch) must not leave the parallel region
    #pragma omp parallel
    {
      // The scratch is allocated inside the loop (lazily, and grown to the bin), under the try: a thread whose
      // allocation fails records the exception, skips its remaining bins and still takes part in the work sharing and
      // in the barrier at the end of the loop, which a thread that threw past the loop would miss.
      std::vector<float> keys;
      std::vector<EntryWord> scratch_words;
      std::vector<EntryLength> scratch_lengths;
      std::vector<uint32_t> cell_next;
      bool failed = false;
      #pragma omp for schedule(dynamic)
      for (SignedSize b = 0; b < num_bins; ++b)
      try
      {
        if (failed) continue;
        const size_t begin = bin_start[b];
        const size_t n = bin_start[b + 1] - begin;
        if (n == 0) continue;
        const uint32_t id = first_bin + static_cast<uint32_t>(b);
        if (cell_next.empty()) cell_next.resize(num_cells);
        keys.resize(n);
        std::fill(cell_next.begin(), cell_next.end(), 0u);
        bool in_bin = (n < std::numeric_limits<uint32_t>::max());
        for (size_t k = 0; k < n; ++k)
        {
          const size_t e = begin + k;
          if (k + 16 < n) prefetchForRead(&fi_peptides_[words[e + 16].word_ & mother_mask], 0);
          if (k + 8 < n) prefetchForRead(&fasta_entries[fi_peptides_[words[e + 8].word_ & mother_mask].protein_idx].sequence, 0);
          if (k + 4 < n)
          {
            const Peptide& ahead = fi_peptides_[words[e + 4].word_ & mother_mask];
            prefetchForRead(fasta_entries[ahead.protein_idx].sequence.data(), ahead.sequence_.first);
          }
          const float mz = packedEntryMz_(e, fasta_entries);
          keys[k] = mz;
          const uint32_t bits = std::bit_cast<uint32_t>(mz);
          if ((bits >> MZ_BIN_SHIFT) != id) in_bin = false;
          ++cell_next[bits & (num_cells - 1)];
        }
        if (!in_bin)
        {
          #pragma omp critical (FragmentIndex_sortPackedEntries)
          consistent = false;
          continue;
        }
        uint32_t position = 0;
        for (uint32_t& next : cell_next)
        {
          const uint32_t count = next;
          next = position;
          position += count;
        }
        scratch_words.resize(n);
        scratch_lengths.resize(n);
        EntryWord* const bin_words = entry_words_.data() + begin;
        EntryLength* const bin_lengths = entry_lengths_.data() + begin;
        for (size_t k = 0; k < n; ++k)
        {
          const uint32_t to = cell_next[std::bit_cast<uint32_t>(keys[k]) & (num_cells - 1)]++;
          scratch_words[to] = bin_words[k];
          scratch_lengths[to] = bin_lengths[k];
        }
        std::copy(scratch_words.begin(), scratch_words.begin() + n, bin_words);
        std::copy(scratch_lengths.begin(), scratch_lengths.begin() + n, bin_lengths);
      }
      catch (...)
      {
        failed = true;
        #pragma omp critical (FragmentIndex_sortPackedEntries)
        if (!error) error = std::current_exception();
      }
    }
    if (error) std::rethrow_exception(error);
    if (!consistent)
    {
      // build() placed every entry into the bin of this very mass; a mismatch means the recomputation differs from the
      // generation, which would also break the binary search of the query: fail instead of searching a misordered index
      throw Exception::Postcondition(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION,
                                     "FragmentIndex: the recomputed mass of a packed prefix entry lies outside its m/z bin");
    }
  }

  namespace
  {
    // Does the work of sortAndBucketFragments_() for fragments that arrive partitioned into ascending m/z
    // bins (see build()): identical result, linear time, each bin handled in the cache.
    // Returns false if the fragments are not partitioned like that; it may have reordered them by then.
    //
    // The result is fixed by the fragments alone: bucket k holds those of rank [k * bucketsize,
    // (k + 1) * bucketsize) in the order (m/z, peptide index), sorted by (peptide index, m/z), and
    // bucket_min_mz[k] is the m/z of rank k * bucketsize. Fragments that agree in both are bitwise
    // identical, so it does not matter how these are computed. Here, a bin is first brought into peptide
    // order; walking it in that order, the number of fragments with a smaller m/z plus the number of those
    // with this m/z seen so far is the rank of a fragment, which names its bucket, and the fragments of a
    // bucket are met in peptide order.
    // Once @p stop is set, no further bin is begun: the fragments are then in no order, for a caller that drops them.
    template <typename FragmentT>
    bool sortAndBucketBinnedFragments(std::vector<FragmentT>& fragments, std::vector<float>& bucket_min_mz, const size_t bucketsize,
                                      const std::atomic<bool>* const stop)
    {
      const auto stopped = [stop]() { return stop != nullptr && stop->load(std::memory_order_relaxed); };
      const size_t size = fragments.size();
      FragmentT* const data = fragments.data();
      const auto by_mz_then_peptide = [](const FragmentT& a, const FragmentT& b)
      {
        return std::tie(a.fragment_mz_, a.peptide_idx_) < std::tie(b.fragment_mz_, b.peptide_idx_);
      };
      const auto by_peptide_then_mz = [](const FragmentT& a, const FragmentT& b)
      {
        return std::tie(a.peptide_idx_, a.fragment_mz_) < std::tie(b.peptide_idx_, b.fragment_mz_);
      };
      const int bucket_shift = std::has_single_bit(bucketsize) ? std::countr_zero(bucketsize) : -1;
      const auto bucket_of = [bucketsize, bucket_shift](size_t rank) { return bucket_shift >= 0 ? rank >> bucket_shift : rank / bucketsize; };

      // Locate the bins. Whether every fragment lies in its bin is checked when the bin is processed.
      struct Bin
      {
        uint32_t id;
        size_t begin;
      };
      std::vector<Bin> bins;
      for (size_t i = 0; i < size;)
      {
        const uint32_t id = mzBin(data[i]);
        if (id >= MZ_BIN_END || bins.size() == MAX_MZ_BINS || (!bins.empty() && id <= bins.back().id)) return false;
        bins.push_back({id, i});
        i = std::partition_point(data + i + 1, data + size, [id](const FragmentT& f) { return mzBin(f) <= id; }) - data;
      }
      const SignedSize num_bins = static_cast<SignedSize>(bins.size());
      bins.push_back({MZ_BIN_END, size});

      bucket_min_mz.resize((size + bucketsize - 1) / bucketsize);

      constexpr size_t num_cells = size_t(1) << MZ_BIN_SHIFT; // distinct m/z values of a bin
      constexpr int radix_bits = 12;
      constexpr size_t radix_size = size_t(1) << radix_bits;
      constexpr int radix_passes = 3; // 12 + 12 + 8 bits of the peptide index
      bool binned = true;
      RegionError error;
      #pragma omp parallel
      {
        // (allocated in the loop, where an exception is caught)
        std::vector<FragmentT> scratch;
        std::vector<uint32_t> cell_rank;
        std::vector<uint32_t> digit_count;
        std::vector<size_t> bucket_next;

        #pragma omp for schedule(dynamic)
        for (SignedSize b = 0; b < num_bins; ++b)
        try
        {
          if (stopped()) continue;
          const uint32_t id = bins[b].id;
          const size_t begin = bins[b].begin;
          const size_t n = bins[b + 1].begin - begin;
          FragmentT* const bin = data + begin;
          // The bin starts in bucket first_bucket, lead fragments after the start of that bucket. Ranks are
          // counted from the start of that bucket.
          const size_t first_bucket = bucket_of(begin);
          const size_t lead = begin - first_bucket * bucketsize;

          // (a bin too large for 32-bit ranks is treated like fragments outside their bin: the general way)
          bool in_bin = (n < std::numeric_limits<uint32_t>::max() - bucketsize);
          if (in_bin && n < num_cells / 4)
          {
            // Few fragments: not worth the tables below, sort by comparison
            for (size_t k = 0; k < n; ++k) in_bin &= (mzBin(bin[k]) == id);
            if (in_bin)
            {
              std::sort(bin, bin + n, by_mz_then_peptide);
              for (size_t piece = 0; piece < n;)
              {
                const size_t piece_end = std::min(n, (bucket_of(lead + piece) + 1) * bucketsize - lead);
                if (bucket_of(lead + piece) * bucketsize == lead + piece) bucket_min_mz[bucket_of(lead + piece) + first_bucket] = bin[piece].fragment_mz_;
                std::sort(bin + piece, bin + piece_end, by_peptide_then_mz);
                piece = piece_end;
              }
              continue;
            }
          }

          // Fragments per m/z value; is the bin in peptide order already?
          bool peptide_order = true;
          if (in_bin)
          {
            cell_rank.assign(num_cells, 0u);
            uint32_t previous = 0;
            for (size_t k = 0; k < n; ++k)
            {
              const uint32_t bits = std::bit_cast<uint32_t>(bin[k].fragment_mz_);
              in_bin &= ((bits >> MZ_BIN_SHIFT) == id);
              ++cell_rank[bits & (num_cells - 1)];
              peptide_order &= (bin[k].peptide_idx_ >= previous);
              previous = bin[k].peptide_idx_;
            }
          }
          if (!in_bin)
          {
            #pragma omp critical (FragmentIndex_sortAndBucketBinnedFragments)
            binned = false;
            continue;
          }

          if (scratch.size() < n) scratch.resize(n);
          FragmentT* from = bin;
          FragmentT* to = scratch.data();
          if (!peptide_order)
          {
            // LSD radix sort by peptide index; a digit in which all indices agree needs no pass
            digit_count.assign(radix_passes * radix_size, 0u);
            for (size_t k = 0; k < n; ++k)
            {
              const uint32_t peptide = from[k].peptide_idx_;
              for (int pass = 0; pass < radix_passes; ++pass) ++digit_count[pass * radix_size + ((peptide >> (pass * radix_bits)) & (radix_size - 1))];
            }
            for (int pass = 0; pass < radix_passes; ++pass)
            {
              uint32_t* next = &digit_count[pass * radix_size];
              const int shift = pass * radix_bits;
              if (next[(from[0].peptide_idx_ >> shift) & (radix_size - 1)] == n) continue;
              uint32_t sum = 0;
              for (size_t digit = 0; digit < radix_size; ++digit)
              {
                const uint32_t count = next[digit];
                next[digit] = sum;
                sum += count;
              }
              for (size_t k = 0; k < n; ++k) to[next[(from[k].peptide_idx_ >> shift) & (radix_size - 1)]++] = from[k];
              std::swap(from, to);
            }
          }

          // Turn the counts into the rank of the first fragment of each m/z value. The m/z value that covers
          // the first rank of a bucket is the smallest of that bucket.
          uint32_t rank = static_cast<uint32_t>(lead);
          size_t bucket = (lead == 0) ? 0 : 1; // next bucket to start, relative to first_bucket
          for (size_t cell = 0; cell < num_cells; ++cell)
          {
            const uint32_t count = cell_rank[cell];
            cell_rank[cell] = rank;
            rank += count;
            for (; bucket * bucketsize < rank; ++bucket)
            {
              bucket_min_mz[first_bucket + bucket] = std::bit_cast<float>(static_cast<uint32_t>((id << MZ_BIN_SHIFT) | cell));
            }
          }

          // Place the fragments, in peptide order, into the next free slot of their bucket
          bucket_next.resize(bucket_of(lead + n - 1) + 1);
          bucket_next[0] = 0;
          for (size_t k = 1; k < bucket_next.size(); ++k) bucket_next[k] = k * bucketsize - lead;
          for (size_t k = 0; k < n; ++k)
          {
            const uint32_t fragment_rank = cell_rank[std::bit_cast<uint32_t>(from[k].fragment_mz_) & (num_cells - 1)]++;
            to[bucket_next[bucket_of(fragment_rank)]++] = from[k];
          }
          if (to != bin) std::copy(to, to + n, bin);

          // Several fragments of one peptide in a bucket are next to each other now: order them by m/z
          for (size_t k = 1; k < n; ++k)
          {
            for (size_t i = k; i > 0 && bin[i - 1].peptide_idx_ == bin[i].peptide_idx_ && bin[i].fragment_mz_ < bin[i - 1].fragment_mz_; --i)
            {
              std::swap(bin[i - 1], bin[i]);
            }
          }
        }
        catch (...)
        {
          error.keep();
        }
      }
      error.rethrow();
      if (!binned) return false;

      // A bucket that extends over several bins consists of one sorted piece per bin: merge them
      #pragma omp parallel for schedule(dynamic)
      for (SignedSize b = 1; b < num_bins; ++b)
      {
        const size_t bucket_begin = bucket_of(bins[b].begin) * bucketsize;
        if (stopped() || bins[b].begin == bucket_begin || bins[b - 1].begin > bucket_begin) continue; // not cut, or done with an earlier bin
        const size_t bucket_end = std::min(bucket_begin + bucketsize, size);
        for (SignedSize piece = b; piece < num_bins && bins[piece].begin < bucket_end; ++piece)
        {
          std::inplace_merge(data + bucket_begin, data + bins[piece].begin, data + std::min(bins[piece + 1].begin, bucket_end), by_peptide_then_mz);
        }
      }
      return true;
    }
  }

  void FragmentIndex::sortAndBucketFragments_(std::vector<Fragment>& fragments,
                                              std::vector<float>& bucket_min_mz,
                                              int num_threads, const std::atomic<bool>* stop)
  {
      if (fragments.empty()) return;

      // build() delivers the fragments partitioned into m/z bins, which are finished without a global sort.
      // The general way below remains for fragments in any other order and defines the result.
      if (sortAndBucketBinnedFragments(fragments, bucket_min_mz, bucketsize_, stop)) return;

      /// 1.) First all Fragments are sorted by their own mass (parallel via Boost.Sort).
      /// Boost defaults to std::thread::hardware_concurrency() threads, which ignores both
      /// the tool's -threads option and the process CPU affinity: on a 384-core node a
      /// single-threaded run spawned 384 sort threads. Use the same budget as the OpenMP
      /// regions around it.
      boost::sort::block_indirect_sort(fragments.begin(), fragments.end(), [](const Fragment& a, const Fragment& b)
      {
        return std::tie(a.fragment_mz_, a.peptide_idx_) < std::tie(b.fragment_mz_, b.peptide_idx_);
      }, static_cast<uint32_t>(num_threads));

      /// 2.) Within each fragment-m/z bucket, re-sort the fragments by their originating peptide
      /// index so that query() can binary-search a candidate peptide range inside a bucket.
      ///
      /// bucket_min_mz[k] is the smallest fragment m/z in bucket k. Because fragments is
      /// already globally sorted by fragment_mz_, these per-bucket minima are monotonically
      /// non-decreasing, so we write them directly by bucket index — no omp critical and no
      /// trailing re-sort of bucket_min_mz is required.
      const size_t num_buckets = (fragments.size() + bucketsize_ - 1) / bucketsize_;
      bucket_min_mz.resize(num_buckets);

      // Per-thread scratch buffers reused as the LSD-radix ping-pong destination across buckets.
      vector<vector<Fragment>> radix_scratch(num_threads);
      for (auto& s : radix_scratch) s.reserve(bucketsize_);

      #pragma omp parallel for
      for (SignedSize b = 0; b < (SignedSize)num_buckets; ++b)
      {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        const size_t i = static_cast<size_t>(b) * bucketsize_;
        bucket_min_mz[b] = fragments[i].fragment_mz_;

        Fragment* base = fragments.data() + i;
        const size_t n = std::min<size_t>(bucketsize_, fragments.size() - i);

        // LSD radix sort of the bucket by peptide_idx_ (uint32). peptide_idx_ spans the full
        // peptide range, so a value-range counting sort is not applicable; instead we do a few
        // 8-bit passes — only as many bytes as the largest index in the bucket needs (3 for a
        // ~2M-peptide database). Stable, branch-free, and ~3-4x faster than std::sort on these
        // dense 4096-element buckets. (Replaces the per-bucket std::sort.)
        vector<Fragment>& scratch = radix_scratch[tid];
        scratch.resize(n);

        uint32_t max_idx = 0;
        for (size_t k = 0; k < n; ++k) max_idx = std::max(max_idx, base[k].peptide_idx_);
        int num_passes = 1;
        for (uint32_t m = max_idx; m >>= 8; ) ++num_passes;

        Fragment* src = base;
        Fragment* dst = scratch.data();
        for (int p = 0; p < num_passes; ++p)
        {
          const int shift = p * 8;
          uint32_t count[256] = {0};
          for (size_t k = 0; k < n; ++k) ++count[(src[k].peptide_idx_ >> shift) & 0xFFu];
          uint32_t sum = 0;
          for (int c = 0; c < 256; ++c) { uint32_t t = count[c]; count[c] = sum; sum += t; }
          for (size_t k = 0; k < n; ++k)
          {
            const uint32_t radix = (src[k].peptide_idx_ >> shift) & 0xFFu;
            dst[count[radix]++] = src[k];
          }
          std::swap(src, dst);
        }
        // After an odd number of passes the sorted data lives in scratch — copy it back in place.
        if (src != base) std::copy(src, src + n, base);
      }
  }

  namespace
  {
    /// The bits of an m/z that BucketDirectory_::first_bucket does not tell apart (0.06 Th at m/z 512 to 1024)
    constexpr int DIRECTORY_MZ_SHIFT = 10;
    inline UInt32 directoryMz(const float mz) { return std::bit_cast<UInt32>(mz) >> DIRECTORY_MZ_SHIFT; }
  }

  void FragmentIndex::buildDirectories_(const std::atomic<bool>* const stop)
  {
    // 8 to 16 fragments of a full bucket per cell: 4 bytes per 8 to 16 fragments (3 to 6 % of the index)
    directory_shift_ = 0;
    while ((fi_peptides_.size() >> directory_shift_) > bucketsize_ / 8) ++directory_shift_;
    const size_t num_cells = (fi_peptides_.size() >> directory_shift_) + 1;
    const auto fill = [&](const std::vector<Fragment>& fragments, const std::vector<float>& bucket_min_mz, BucketDirectory_& directory)
    {
      const size_t num_buckets = bucket_min_mz.size();
      if (num_buckets == 0) return;
      directory.start.resize((num_cells + 1) * num_buckets);
      adviseHugePages(directory.start);
      // Its pages first, each by one thread: below, every thread writes to all of them, and all would meet at each new page
      constexpr size_t page = 4096 / sizeof(BucketDirectory_::BucketOffset);
      #pragma omp parallel for schedule(static)
      for (SignedSize i = 0; i < static_cast<SignedSize>((directory.start.size() + page - 1) / page); ++i) directory.start[i * page].offset = 0;
      // The rows are filled in cache lines, 16 buckets at a time: written bucket by bucket, every entry of a large index
      // would be a cache miss of its own.
      constexpr size_t group = 16;
      RegionError error;
      #pragma omp parallel
      {
        std::vector<BucketDirectory_::BucketOffset> starts; // (allocated in the loop, where an exception is caught)
        #pragma omp for schedule(dynamic)
        for (SignedSize g = 0; g < (SignedSize)((num_buckets + group - 1) / group); ++g)
        try
        {
          if (stop != nullptr && stop->load(std::memory_order_relaxed)) continue;
          starts.resize(group * (num_cells + 1));
          const size_t first = static_cast<size_t>(g) * group;
          const size_t count = std::min(group, num_buckets - first);
          for (size_t k = 0; k < count; ++k)
          {
            const size_t begin = (first + k) * bucketsize_;
            const Fragment* const bucket = fragments.data() + begin;
            const UInt32 size = static_cast<UInt32>(std::min(bucketsize_, fragments.size() - begin));
            UInt32 i = 0;
            for (size_t cell = 0; cell <= num_cells; ++cell)
            {
              while (i < size && (bucket[i].peptide_idx_ >> directory_shift_) < cell) ++i;
              starts[cell * group + k].offset = i;
            }
          }
          for (size_t cell = 0; cell <= num_cells; ++cell)
          {
            std::copy_n(&starts[cell * group], count, &directory.start[cell * num_buckets + first]);
          }
        }
        catch (...)
        {
          error.keep();
        }
      }
      error.rethrow();
      const UInt32 lowest = directoryMz(bucket_min_mz.front());
      directory.first_bucket.resize(directoryMz(bucket_min_mz.back()) - lowest + 2);
      UInt32 bucket = 0;
      for (size_t k = 0; k < directory.first_bucket.size(); ++k)
      {
        while (bucket < num_buckets && directoryMz(bucket_min_mz[bucket]) - lowest < k) ++bucket;
        directory.first_bucket[k] = bucket;
      }
    };
    fill(fi_fragments_, bucket_min_mz_, directory_);
    fill(electron_fragments_, electron_bucket_min_mz_, electron_directory_);
  }

  void FragmentIndex::fillMassBins_()
  {
    mass_bins_.clear();
    if (fi_peptides_.empty() || fi_peptides_.size() > std::numeric_limits<uint32_t>::max()) return;
    const float lightest = fi_peptides_.front().precursor_mz_, heaviest = fi_peptides_.back().precursor_mz_;
    if (!(lightest >= 0.0f && heaviest >= lightest && heaviest < 16000.0f)) return;
    // From the bin of the lightest entry (the index of a part of a database partitioned by mass holds a narrow range) to
    // that of the heaviest one, and the two bins after it, which start above it: at the end of the entries.
    first_mass_bin_ = static_cast<size_t>(lightest * MASS_BINS_PER_DA_);
    mass_bins_.resize(static_cast<size_t>(heaviest * MASS_BINS_PER_DA_) - first_mass_bin_ + 3);
#pragma omp parallel for schedule(static)
    for (SignedSize b = 0; b < static_cast<SignedSize>(mass_bins_.size()); ++b)
    {
      const float border = static_cast<float>(first_mass_bin_ + static_cast<size_t>(b)) / MASS_BINS_PER_DA_;
      mass_bins_[b] = static_cast<uint32_t>(std::lower_bound(fi_peptides_.begin(), fi_peptides_.end(), border,
                                                             [](const Peptide& a, float mass) { return a.precursor_mz_ < mass; })
                                            - fi_peptides_.begin());
    }
  }

  std::pair<size_t, size_t> FragmentIndex::getPeptidesInMassWindow(float precursor_mass,
                                                                   const std::pair<float, float>& window) const
  {
    // Defensive: a reversed window (first > second) yields an empty half-open range.
    // Under normal computeMassWindow_() usage this never happens (lower is always <= 0,
    // upper is always >= 0), but if a caller builds a window by hand, we must not let
    // (second - first) underflow size_t downstream in searchDifferentPrecursorRanges.
    if (window.first > window.second)
    {
      return {0u, 0u};
    }

    const float lowest = precursor_mass + window.first;
    const float highest = precursor_mass + window.second;
    if (!(lowest <= highest)) return {0u, 0u}; // (a bound is NaN: no peptide lies in the window)
    // Where a bound can lie: among all entries, or with mass_bins_ among those of its bin (the entries before a bin
    // are lighter than the bound, those after it heavier), which saves most of the cache misses of the search.
    // Not for a negative bound, which has no bin.
    auto left_begin = fi_peptides_.begin(), left_end = fi_peptides_.end(), right_begin = left_begin, right_end = left_end;
    if (!mass_bins_.empty() && lowest >= 0.0f && highest >= lowest)
    {
      // The bin of a bound. One above the heaviest entry: the bin after its bin, which is empty; one below the lightest
      // entry: the first bin, whose entries are all above it.
      const float last_bin = static_cast<float>(first_mass_bin_ + mass_bins_.size() - 2);
      const auto bin = [&](const float mass)
      {
        const size_t b = static_cast<size_t>(std::min(mass * MASS_BINS_PER_DA_, last_bin));
        return b > first_mass_bin_ ? b - first_mass_bin_ : 0;
      };
      const size_t left_bin = bin(lowest), right_bin = bin(highest);
      left_begin = fi_peptides_.begin() + mass_bins_[left_bin];
      left_end = fi_peptides_.begin() + mass_bins_[left_bin + 1];
      right_begin = fi_peptides_.begin() + mass_bins_[right_bin];
      right_end = fi_peptides_.begin() + mass_bins_[right_bin + 1];
    }
    auto left_it = std::lower_bound(left_begin, left_end, lowest,
                                    [](const Peptide& a, float b) { return a.precursor_mz_ < b; });
    auto right_it = std::upper_bound(right_begin, right_end, highest,
                                     [](float b, const Peptide& a) { return b < a.precursor_mz_; });
    return std::make_pair(std::distance(fi_peptides_.begin(), left_it),
                          std::distance(fi_peptides_.begin(), right_it));
  }

  std::pair<float, float> FragmentIndex::computeMassWindow_(float precursor_mass, const Tolerances& tolerances) const
  {
    if (precursor_mass_tolerance_unit_ppm_)
    {
      const float lo = -Math::ppmToMass<float>(static_cast<float>(tolerances.precursor_lower),
                                               precursor_mass);
      const float hi =  Math::ppmToMass<float>(static_cast<float>(tolerances.precursor_upper),
                                               precursor_mass);
      return {lo, hi};
    }
    return {-static_cast<float>(tolerances.precursor_lower),
             static_cast<float>(tolerances.precursor_upper)};
  }

  bool FragmentIndex::precursorWindows_(const MSExperiment& spectra, const bool with_margin,
                                        std::vector<std::pair<float, float>>& windows, const Tolerances& tolerances) const
  {
    // The windows of querySpectrum(), with its charges and isotope errors and the float arithmetic of
    // searchDifferentPrecursorRanges() and getPeptidesInMassWindow() (querySpectrumPeptideMasses_() computes the same
    // expressions). The margin only covers a different rounding of the same expressions (e.g. fused multiply-adds in one
    // place only); it is far smaller than a window.
    // The windows of the spectra in parallel, each thread those of a contiguous range of the spectra, joined in spectrum
    // order, and sorted in parallel (pairs of floats without NaN: equal ones are alike but for the sign of a zero, which no
    // comparison below tells apart). On one thread the 250,000 spectra of a timsTOF run took 0.12 s, mostly in the sort.
    const SignedSize num_spectra = static_cast<SignedSize>(spectra.size());
    int num_parts = 1;
#ifdef _OPENMP
    num_parts = static_cast<int>(std::clamp<SignedSize>(num_spectra / 4096, 1, omp_get_max_threads()));
#endif
    std::vector<std::vector<std::pair<float, float>>> part_windows(num_parts);
    std::vector<char> part_nan(num_parts, 0); // the range has a NaN or infinite bound, its ranges after it were not looked at
    std::vector<std::exception_ptr> part_errors(num_parts); // an exception must not leave the parallel region
#pragma omp parallel for schedule(static, 1)
    for (int part = 0; part < num_parts; ++part)
    try
    {
      std::vector<std::pair<float, float>>& windows = part_windows[part];
      std::vector<uint16_t> charges;
      for (SignedSize s = num_spectra * part / num_parts; s < num_spectra * (part + 1) / num_parts; ++s)
      {
        const MSSpectrum& spectrum = spectra[s];
        if (spectrum.empty() || spectrum.getMSLevel() != 2 || spectrum.getPrecursors().size() != 1) { continue; } // not searched
        const Precursor& precursor = spectrum.getPrecursors()[0];
        precursorCharges(precursor, min_precursor_charge_, max_precursor_charge_, charges, search_outside_charges_);
        for (const uint16_t charge : charges)
        {
          const float precursor_mass = (float)precursor.getMZ() * charge - ((charge - 1) * Constants::PROTON_MASS_U);
          for (int isotope_error = min_isotope_error_; isotope_error <= max_isotope_error_; ++isotope_error)
          {
            const float shifted_mass = precursor_mass
              + static_cast<float>(isotope_error) * static_cast<float>(Constants::C13C12_MASSDIFF_U);
            const auto window = computeMassWindow_(shifted_mass, tolerances);
            float lo = shifted_mass + window.first;
            float hi = shifted_mass + window.second;
            // A NaN or infinite bound has no bin position in EntryReach_: keep them all. A reversed window (lo > hi, e.g. a
            // precursor m/z of 0 with a negative isotope error) finds no candidate in either query path
            // (querySpectrumPeptideMasses_() skips it, getPeptidesInMassWindow() yields an empty range): left out, before the
            // margin, as the query leaves it out.
            if (!std::isfinite(lo) || !std::isfinite(hi)) { part_nan[part] = 1; break; }
            if (!(lo <= hi)) { continue; }
            if (with_margin)
            {
              const float margin = 1e-3f + 1e-6f * std::fabs(shifted_mass);
              lo -= margin;
              hi += margin;
            }
            windows.emplace_back(lo, hi);
          }
          if (part_nan[part]) { break; }
        }
        if (part_nan[part]) { break; }
      }
    }
    catch (...)
    {
      part_errors[part] = std::current_exception();
    }
    // what the first range in spectrum order with a NaN or infinite bound or an error had stopped at, on one thread
    Size num_windows = 0;
    for (int part = 0; part < num_parts; ++part)
    {
      if (part_errors[part]) { std::rethrow_exception(part_errors[part]); }
      if (part_nan[part]) { return false; }
      num_windows += part_windows[part].size();
    }
    if (num_windows == 0) { return false; } // nothing will be searched
    windows.clear();
    windows.reserve(num_windows);
    for (std::vector<std::pair<float, float>>& w : part_windows)
    {
      windows.insert(windows.end(), w.begin(), w.end());
      std::vector<std::pair<float, float>>().swap(w);
    }
#ifdef _OPENMP
    boost::sort::block_indirect_sort(windows.begin(), windows.end(), static_cast<uint32_t>(std::max(1, omp_get_max_threads())));
#else
    std::sort(windows.begin(), windows.end());
#endif
    return true;
  }

  void FragmentIndex::keepPeptidesInPrecursorWindows_(const MSExperiment& spectra, const Tolerances& tolerances)
  {
    std::vector<std::pair<float, float>> windows;
    if (!precursorWindows_(spectra, true, windows, tolerances)) { return; } // unknown windows: keep every peptide

    // Moves the peptides of the merged windows to the front, in their order (the windows ascend).
    const size_t num_peptides = fi_peptides_.size();
    struct KeptRange { size_t begin, end, new_begin; }; // [begin, end) moved to new_begin
    std::vector<KeptRange> kept_ranges;
    auto kept_end = fi_peptides_.begin();
    auto from = fi_peptides_.begin();
    for (size_t w = 0; w < windows.size();)
    {
      const float lo = windows[w].first;
      float hi = windows[w].second;
      for (++w; w < windows.size() && windows[w].first <= hi; ++w) { hi = std::max(hi, windows[w].second); }
      const auto first = std::lower_bound(from, fi_peptides_.end(), lo, [](const Peptide& a, float b) { return a.precursor_mz_ < b; });
      from = std::upper_bound(first, fi_peptides_.end(), hi, [](float b, const Peptide& a) { return b < a.precursor_mz_; });
      if (first == from) { continue; }
      kept_ranges.push_back({static_cast<size_t>(first - fi_peptides_.begin()), static_cast<size_t>(from - fi_peptides_.begin()),
                             static_cast<size_t>(kept_end - fi_peptides_.begin())});
      kept_end = (kept_end == first) ? from : std::copy(first, from, kept_end);
    }
    fi_peptides_.erase(kept_end, fi_peptides_.end());

    // Occurrences removed by a deduplication before (ordered by their kept entry): those of the kept entries follow
    // them to their new index, the others go with them.
    if (!removed_occurrences_.empty())
    {
      size_t num_kept = 0;
      auto range = kept_ranges.cbegin();
      for (const RemovedOccurrence& occurrence : removed_occurrences_)
      {
        while (range != kept_ranges.cend() && range->end <= occurrence.peptide_idx) { ++range; }
        if (range == kept_ranges.cend()) { break; }
        if (occurrence.peptide_idx < range->begin) { continue; }
        RemovedOccurrence moved = occurrence;
        moved.peptide_idx = static_cast<UInt32>(range->new_begin + (occurrence.peptide_idx - range->begin));
        removed_occurrences_[num_kept++] = moved;
      }
      removed_occurrences_.resize(num_kept);
    }
    OPENMS_LOG_INFO << "The precursor windows of the spectra reach " << fi_peptides_.size() << " of " << num_peptides << " peptides." << std::endl;
  }

  vector<FragmentIndex::Hit> FragmentIndex::query(const OpenMS::Peak1D& peak,
                                                  const pair<size_t, size_t>& peptide_idx_range,
                                                  uint16_t peak_charge)
  {
      if (is_peptide_mass_mode_ || (without_fragments_ && !host_ready_.on))
      {
        throw Exception::MissingInformation(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION,
          "The index holds no fragments: build() left them out for a search on the GPU (parameter gpu), or low_memory is on.");
      }
      float adjusted_mass = peak.getMZ() * (float)peak_charge -((peak_charge-1) * Constants::PROTON_MASS_U);

      float frag_tol = fragment_mz_tolerance_unit_ppm_ ? Math::ppmToMass(fragment_mz_tolerance_, adjusted_mass) : fragment_mz_tolerance_;

      // The fragments are matched against the same bounds that select the buckets: a test written
      // differently (adjusted_mass - frag_tol <= fragment_mz_ is not the same in float arithmetic as
      // adjusted_mass >= fragment_mz_ - frag_tol) would let a fragment within an ulp of a bound count
      // only if its bucket happens to be visited, i.e. depend on the bucket layout.
      const float mz_lo = adjusted_mass - frag_tol;
      const float mz_hi = adjusted_mass + frag_tol;
      auto left_it = std::lower_bound(bucket_min_mz_.begin(), bucket_min_mz_.end(), mz_lo);
      auto right_it = std::upper_bound(bucket_min_mz_.begin(), bucket_min_mz_.end(), mz_hi);

      if (left_it != bucket_min_mz_.begin()) --left_it;

      auto in_range_buckets = make_pair(std::distance(bucket_min_mz_.begin(), left_it), std::distance(bucket_min_mz_.begin(), right_it));

      // Public API entry point; the internal search path (queryPeaks) counts matches
      // inline instead of materializing one Hit vector per (peak, fragment charge).
      // Sizing the reservation from the candidate range is not viable: the range is
      // O(index) in open search (millions of peptides) while the number of fragments
      // inside one tolerance window is at most a few thousand.
      vector<FragmentIndex::Hit> hits;


      for (UInt32 j = in_range_buckets.first; j < in_range_buckets.second; j++)
      {
        auto slice_begin = fi_fragments_.begin() + (j*bucketsize_);
        auto slice_end = ((j+1) * bucketsize_) >= fi_fragments_.size() ? fi_fragments_.end() : (fi_fragments_.begin() + ((j+1) * bucketsize_)) ;

        auto left_iter = std::lower_bound(slice_begin, slice_end, peptide_idx_range.first, [](Fragment a, UInt32 b) { return a.peptide_idx_ < b;} );

        while (left_iter != slice_end) // sequential scan
        {
          // peptide_idx_range is half-open [first, second) — stop BEFORE index second.
          if (left_iter->peptide_idx_ >= peptide_idx_range.second) break;

          if (left_iter->fragment_mz_ >= mz_lo && left_iter->fragment_mz_ <= mz_hi)
          {

            hits.emplace_back(left_iter->peptide_idx_, left_iter->fragment_mz_);
            #ifdef DEBUG_FRAGMENT_INDEX
            if (left_iter->peptide_idx_ < peptide_idx_range.first || left_iter->peptide_idx_ >= peptide_idx_range.second)
              OPENMS_LOG_WARN << "idx out of range" << endl;
            #endif
          }
          ++left_iter;
        }
      }

      return hits;
  }

  namespace
  {
    /// Hint that the cache line @p byte_offset bytes from @p address is read soon (build).
    /// The line need not exist: a prefetch never faults.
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

    /// As prefetchForRead(), into the L2 cache only: the L1 cache is left to the counters of queryPeaks().
    inline void prefetchForReadL2(const void* address, std::ptrdiff_t byte_offset)
    {
      const std::uintptr_t line = reinterpret_cast<std::uintptr_t>(address) + byte_offset;
#if defined(__GNUC__) || defined(__clang__)
      __builtin_prefetch(reinterpret_cast<const void*>(line), 0, 2);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
      _mm_prefetch(reinterpret_cast<const char*>(line), _MM_HINT_T1);
#else
      (void)line;
#endif
    }

    /// Whether one of the 8 counters from @p counts on may reach @p threshold (never false if one does)
    inline bool mayReach(const uint8_t* counts, const uint32_t threshold)
    {
      constexpr uint64_t ones = 0x0101010101010101ull, high_bits = ones << 7;
      uint64_t cells;
      std::memcpy(&cells, counts, sizeof(cells));
      return ((((cells & ~high_bits) + (128 - std::min(threshold, 128u)) * ones) | cells) & high_bits) != 0;
    }
    inline bool mayReach(const uint32_t* /*counts*/, const uint32_t /*threshold*/) { return true; }
  }

  void FragmentIndex::queryPeaks(SpectrumMatchesTopN& candidates, const MSSpectrum& spectrum,
                                const std::vector<CandidateBlock_>& blocks,
                                const uint16_t precursor_charge,
                                const bool with_electron_ions,
                                const Tolerances& tolerances)
  {
      // One call == all (isotope error) blocks of one precursor charge: count matched fragments
      // per candidate peptide and APPEND, block by block, only the candidates that clear the
      // emit threshold below. Materializing the dense [first, second) ranges instead would cost
      // one 24-byte zero entry per peptide in the precursor window (millions of them per spectrum
      // in open search) that trimHits drops again right afterwards.
      //
      // The blocks share ONE walk over the fragment buckets: which buckets a peak reaches and
      // which fragments it matches depends on the peak and the fragment charge only, not on the
      // isotope error. A block-by-block walk would visit every bucket once per block.
      if (blocks.empty()) return;

      // blocks are disjoint and ascending (see searchDifferentPrecursorRanges): their cells lie back to back in the
      // count table.
      const size_t window = blocks.back().cell_offset + (blocks.back().second - blocks.back().first);

      // The matched peaks per cell are counted in a table that is BLOCK-RELATIVE (cell = cell_offset + peptide_idx - first)
      // and longer than the window by the cells looked at together below.
      constexpr size_t sweep = 8;

      // Loop-invariant: same cap as the previous per-peak std::min(). A precursor charge of
      // 0 yields an empty fragment-charge loop, hence no candidates — as before.
      const uint16_t actual_max = std::min(precursor_charge, max_fragment_charge_);

      // The fragments of one bucket that lie in the directory cells of one block, and the m/z window of the peak they are
      // matched against (the bounds that selected the bucket).
      struct Visit
      {
        const Fragment* begin;
        const Fragment* end;
        const CandidateBlock_* block;
        UInt32 mz_lo;    // the bits of the bounds: positive floats are ordered as their bits
        UInt32 mz_width;
      };

      // Tolerance window and half-open peptide-range test are identical to FragmentIndex::query(): each fragment whose
      // peptide lies in the block and whose m/z matches is counted once — exactly the (peak, fragment) pairs a walk over
      // all buckets counts. No branch depends on a fragment: about half of them match, in no order.
      // Returns whether a counter wrapped (its value is 0 after an increment).
      const auto scan = [](const Visit& v, auto* const counts)
      {
        using Counter = std::remove_pointer_t<decltype(counts)>;
        Counter* const block_counts = counts + v.block->cell_offset;
        bool wrapped = false;
        const UInt32 first = static_cast<UInt32>(v.block->first);
        const UInt32 size = static_cast<UInt32>(v.block->second - v.block->first);
        const UInt32 mz_lo = v.mz_lo, mz_width = v.mz_width;
        for (const Fragment* it = v.begin; it != v.end; ++it)
        {
          const UInt32 cell = it->peptide_idx_ - first; // (wraps for a peptide before the block)
          const bool in_block = cell < size;
          const bool matches = std::bit_cast<UInt32>(it->fragment_mz_) - mz_lo <= mz_width;
          const bool hit = in_block & matches;
          Counter& count = block_counts[in_block ? cell : cell % 8]; // (adds 0 to any cell of the table otherwise)
          count = static_cast<Counter>(count + hit);
          wrapped |= hit & (count == 0);
        }
        return wrapped;
      };

      // The counts are integers, so the order in which the bucket visits are scanned does not matter. A visit is queued
      // (and its fragments are prefetched) and scanned only after the next pipeline_depth visits were located: the cache
      // misses of that many visits overlap instead of being taken one after the other.
      constexpr size_t pipeline_depth = 16;
      constexpr std::ptrdiff_t prefetch_bytes = 1024; // (the hardware follows a longer visit)
      // Counts the matches in the zeroed table @p counts; false if a counter wrapped
      const auto count_all = [&](auto* const counts)
      {
        bool wrapped = false;
        Visit pipeline[pipeline_depth];
        size_t num_queued = 0;
        size_t num_scanned = 0;

        // Bucket range of a peak as in FragmentIndex::query() — same buckets visited.
        const auto count_matches = [&](const std::vector<Fragment>& fragments, const std::vector<float>& bucket_min_mz,
                                       const BucketDirectory_& directory, const float adjusted_mass, const float frag_tol)
        {
          const float mz_lo = adjusted_mass - frag_tol;
          const float mz_hi = adjusted_mass + frag_tol;
          const size_t num_buckets = bucket_min_mz.size();
          if (num_buckets == 0 || !(mz_lo <= mz_hi) || mz_hi < bucket_min_mz.front()) return;
          // std::lower_bound(mz_lo) over the ascending bucket minima, from the first bucket the directory names
          const float* const minima = bucket_min_mz.data();
          size_t bucket = 0;
          if (mz_lo > minima[0])
          {
            bucket = directory.first_bucket[std::min<size_t>(directoryMz(mz_lo) - directoryMz(minima[0]), directory.first_bucket.size() - 1)];
            while (bucket < num_buckets && minima[bucket] < mz_lo) ++bucket;
            --bucket; // (minima[0] < mz_lo)
          }
          const UInt32 lo_bits = std::bit_cast<UInt32>(std::max(0.0f, mz_lo)); // (no fragment has a negative m/z; 0.0f, never -0.0f)
          const UInt32 mz_width = std::bit_cast<UInt32>(mz_hi) - lo_bits;
          for (; bucket < num_buckets && minima[bucket] <= mz_hi; ++bucket)
          {
            const Fragment* const slice = fragments.data() + bucket * bucketsize_;
            for (const CandidateBlock_& block : blocks)
            {
              const Fragment* const begin = slice + directory.start[(block.first >> directory_shift_) * num_buckets + bucket].offset;
              const Fragment* const end = slice + directory.start[(((block.second - 1) >> directory_shift_) + 1) * num_buckets + bucket].offset;
              if (begin == end) continue;
              const std::ptrdiff_t bytes = std::min((end - begin) * static_cast<std::ptrdiff_t>(sizeof(Fragment)), prefetch_bytes);
              for (std::ptrdiff_t offset = 0; offset < bytes; offset += 64) prefetchForReadL2(begin, offset);
              prefetchForReadL2(begin, bytes - 1);

              if (num_queued - num_scanned == pipeline_depth) wrapped |= scan(pipeline[num_scanned++ % pipeline_depth], counts);
              pipeline[num_queued++ % pipeline_depth] = Visit{begin, end, &block, lo_bits, mz_width};
            }
          }
        };

        for (uint16_t fragment_charge = 1; fragment_charge <= actual_max; fragment_charge++)
        {
          for (const Peak1D& peak : spectrum)
          {
            float adjusted_mass = peak.getMZ() * (float)fragment_charge -((fragment_charge-1) * Constants::PROTON_MASS_U);

            float frag_tol = fragment_mz_tolerance_unit_ppm_ ? Math::ppmToMass(tolerances.fragment, adjusted_mass) : tolerances.fragment;

            count_matches(fi_fragments_, bucket_min_mz_, directory_, adjusted_mass, frag_tol);
            // ions:electron_ions: the c and z+1 ions count only when the caller asks for them
            if (with_electron_ions) count_matches(electron_fragments_, electron_bucket_min_mz_, electron_directory_, adjusted_mass, frag_tol);
          }
        }
        while (num_scanned < num_queued) wrapped |= scan(pipeline[num_scanned++ % pipeline_depth], counts);
        return !wrapped;
      };

      // trimHits sorts by num_matched_ descending first and then drops everything below
      // min_matched_peaks_, so a below-threshold candidate can neither displace an
      // above-threshold one from the top-N nor survive the trim: thresholding here leaves
      // the surviving set unchanged. The threshold is clamped to 1 because a candidate that
      // matched no peak at all carries no information — with min_matched_peaks_ == 0 the
      // unclamped filter would emit the entire precursor window.
      const uint32_t emit_min = std::max<uint32_t>({min_matched_peaks_, 1u, candidates.match_floor});

      // Appends the candidates of a table of count_all() to @p candidates
      const auto emit = [&](const auto* const counts)
      {
        // How many cells have each count (the last one: 255 and more). No branch depends on a cell: a third of them reaches
        // the threshold, in no order. Four tables, as neighbours often have the same count.
        std::array<std::array<UInt32, 256>, 4> with_count{};
        for (size_t from = 0; from < window; from += sweep) // (the cells behind the window are 0)
        {
          if (!mayReach(counts + from, emit_min)) continue;
          for (size_t cell = from; cell < from + sweep; ++cell) ++with_count[cell % 4][std::min<uint32_t>(counts[cell], 255)];
        }
        // trimHits keeps the best max_processed_hits_ with the count as its first key: a candidate with fewer matches than
        // that many others of this call is not one of them.
        uint32_t cut = 256;
        for (size_t better = 0; cut > emit_min && better < max_processed_hits_; )
        {
          --cut;
          for (const auto& table : with_count) better += table[cut];
        }
        cut = std::min(cut, 255u); // (more matches than 255 are not told apart)
        const uint32_t threshold = std::max(cut, emit_min);

        // Blocks are emitted in the order given (ascending isotope error) and ascending peptide index within a block. That
        // keeps the fi_peptides_ / fasta_entries accesses of the downstream scoring pass sequential; correctness does not
        // ride on it, because trimHits' comparator ends in peptide_idx_ and therefore admits no equal-key candidates at all
        // on this path — the top-N cut is the same whatever order the blocks appended in. Cells ascend with the block and,
        // inside a block, with the peptide index, so ascending cells are that order.
        const CandidateBlock_* block = blocks.data();
        for (size_t from = 0; from < window; from += sweep)
        {
          if (!mayReach(counts + from, threshold)) continue;
          for (size_t cell = from; cell < from + sweep; ++cell)
          {
            if (counts[cell] < threshold) continue;
            while (cell >= block->cell_offset + (block->second - block->first)) ++block;
            SpectrumMatch& sm = candidates.hits_.emplace_back();
            sm.num_matched_ = counts[cell];
            sm.precursor_charge_ = precursor_charge;
            sm.isotope_error_ = block->isotope_error;
            sm.peptide_idx_ = block->first + (cell - block->cell_offset);
          }
        }
      };

      // Counters of one byte: a seventh less time than with four, which miss the L1 cache at almost every fragment. One table
      // per thread, whose capacity is the largest window seen. Zeroed for every call: that costs less than keeping a list of
      // the cells written.
      thread_local std::vector<uint8_t> match_counts;
      // Release the table once this thread enters genuinely-small-window territory (a closed search following an open
      // search): the open-search table is O(index) per thread and would otherwise stay resident for the thread's lifetime.
      // Gated on closed-search mode AND the current window being small: high-mass precursors in the thin tail of the index
      // can produce sub-threshold windows MID-open-search.
      constexpr size_t small_window = 32768;       // closed-search windows are ~1e3-1e5
      constexpr size_t release_cells = 1u << 20;   // keep tables below ~1 MB regardless
      if (!isOpenSearchMode_() && window < small_window && match_counts.capacity() > release_cells)
      {
        std::vector<uint8_t>().swap(match_counts);
      }
      match_counts.assign(window + sweep, 0);
      if (count_all(match_counts.data())) { emit(match_counts.data()); return; }
      // a candidate with more matches than such a counter holds: once more with 32 bits
      std::vector<uint32_t> wide_counts(window + sweep, 0);
      count_all(wide_counts.data());
      emit(wide_counts.data());
  }

  void FragmentIndex::trimHits(OpenMS::FragmentIndex::SpectrumMatchesTopN& init_hits) const
  {
      // Single ranking predicate for both branches below (they used to carry two copies of it,
      // which is exactly how they would drift apart). Keys, most significant first:
      //   1. num_matched_      descending — more matched fragments wins
      //   2. |isotope_error_|  ascending  — prefer the assignment closest to monoisotopic
      //   3. isotope_error_    ascending  — resolve -k vs +k by sign instead of by luck
      //   4. precursor_charge_ ascending
      //   5. peptide_idx_      ascending  — added so that neither std::sort nor
      //      std::partial_sort (both unstable) can let the arrangement of the input decide
      //      which of several equally scored candidates survives the top-N cut. On the
      //      fragment-index path this makes the comparator a strict total order: two hits sharing
      //      all five keys would have to be the same peptide at the same isotope error and
      //      charge, i.e. the same (charge, iso) block, and queryPeaks emits each peptide at
      //      most once per block.
      //   6. realized_length_, subset_bitmask_ ascending — peptide-mass mode only (0 otherwise): the peptidoforms of
      //      one mother, of which querySpectrumPeptideMasses_ emits each at most once per (charge, iso).
      auto by_rank = [](const SpectrumMatch& a, const SpectrumMatch& b)
      {
        if (a.num_matched_ != b.num_matched_)
        {
          return a.num_matched_ > b.num_matched_;
        }
        // Prefer isotope_error close to 0: abs(isotope_error), then isotope_error, then precursor_charge
        const auto abs_iso_a = a.isotope_error_ < 0 ? -a.isotope_error_ : a.isotope_error_;
        const auto abs_iso_b = b.isotope_error_ < 0 ? -b.isotope_error_ : b.isotope_error_;
        if (abs_iso_a != abs_iso_b) return abs_iso_a < abs_iso_b;
        if (a.isotope_error_ != b.isotope_error_) return a.isotope_error_ < b.isotope_error_;
        if (a.precursor_charge_ != b.precursor_charge_) return a.precursor_charge_ < b.precursor_charge_;
        if (a.peptide_idx_ != b.peptide_idx_) return a.peptide_idx_ < b.peptide_idx_;
        if (a.realized_length_ != b.realized_length_) return a.realized_length_ < b.realized_length_;
        return a.subset_bitmask_ < b.subset_bitmask_;
      };

      if (init_hits.hits_.size() > max_processed_hits_)
      {
        std::partial_sort(init_hits.hits_.begin(), init_hits.hits_.begin() + max_processed_hits_,
                          init_hits.hits_.end(), by_rank);

        init_hits.hits_.resize(max_processed_hits_);
      }
      else
      {
        std::sort(init_hits.hits_.begin(), init_hits.hits_.end(), by_rank);
      }
      if (init_hits.hits_.size() > 0  )
      {
        if (init_hits.hits_[0].num_matched_ < min_matched_peaks_)
          init_hits.hits_.resize(0);
      }


      for (auto hit_iter = init_hits.hits_.rbegin(); hit_iter != init_hits.hits_.rend(); ++hit_iter)
      {
        if (hit_iter->num_matched_ >= min_matched_peaks_)           // search for the first element that should be included
        {
          init_hits.hits_.resize(init_hits.hits_.size() - (distance(init_hits.hits_.rbegin(), hit_iter)));
          break;
        }
      }
      /* alternative code
       * auto it_zero = std::lower_bound(init_hits.hits_.begin(), init_hits.hits_.end(), min_matched_peaks_ , [](const SpectrumMatch& sm, uint32_t b){
return sm.num_matched_ > b;
});

if (it_zero != init_hits.hits_.end() && it_zero->num_matched_ == 0)
{
init_hits.hits_.erase(it_zero, init_hits.hits_.end());
}
       * */

  }

  void FragmentIndex::searchDifferentPrecursorRanges(const MSSpectrum& spectrum,
                                                     float precursor_mass,
                                                     SpectrumMatchesTopN& sms,
                                                     uint16_t charge,
                                                     bool with_electron_ions,
                                                     const Tolerances& tolerances)
  {
    // Open mode absorbs isotope shifts into the wide window — no per-isotope iteration.
    const bool open_mode = isOpenSearchMode_();
    const int16_t iso_lo = open_mode ? 0 : min_isotope_error_;
    const int16_t iso_hi = open_mode ? 0 : max_isotope_error_;

    // The peptide-mass mode uses querySpectrumPeptideMasses_ directly (dispatched in querySpectrum);
    // this function is only reached for fragment-index searches.
    //
    // The isotope-error blocks of this charge are collected and handed to queryPeaks together,
    // which walks the fragment buckets once for all of them and appends its (already compacted
    // and threshold-filtered) matches block by block, in ascending isotope error, directly to
    // the caller's accumulator.
    thread_local std::vector<CandidateBlock_> blocks;
    blocks.clear();
    // int, not int16_t: a loop variable of the type of the bound never passes a bound of 32767
    for (int isotope_error = iso_lo; isotope_error <= iso_hi; ++isotope_error)
    {
      const float shifted_mass = precursor_mass
        + static_cast<float>(isotope_error) * static_cast<float>(Constants::C13C12_MASSDIFF_U);

      const auto window = computeMassWindow_(shifted_mass, tolerances);

      // candidates_range is half-open [first, second) — the scan in queryPeaks stops
      // strictly before peptide_idx == second.
      auto candidates_range = getPeptidesInMassWindow(shifted_mass, window);
      if (candidates_range.first >= candidates_range.second) continue;   // empty block: no candidates

      // queryPeaks serves all blocks in one forward pass per bucket, which needs them disjoint
      // and ascending. The windows of consecutive isotope errors are (they are ~1 Da apart);
      // with a precursor tolerance wide enough to make them overlap, the blocks collected so
      // far are searched first — the appended blocks stay in ascending isotope error.
      if (!blocks.empty() && candidates_range.first < blocks.back().second)
      {
        queryPeaks(sms, spectrum, blocks, charge, with_electron_ions, tolerances);
        blocks.clear();
      }
      const size_t cell_offset = blocks.empty() ? 0 : blocks.back().cell_offset + (blocks.back().second - blocks.back().first);
      blocks.push_back({candidates_range.first, candidates_range.second, cell_offset, static_cast<int16_t>(isotope_error)});
    }
    queryPeaks(sms, spectrum, blocks, charge, with_electron_ions, tolerances);
  }

  namespace
  {
    // The m/z windows in which queryPeaks() counts a fragment for the peaks of one spectrum: [m - tol, m + tol]
    // around the singly charged mass m of each peak at each fragment charge, with the float arithmetic of
    // queryPeaks(). Sorted by their lower bound.
    struct PeakWindows_
    {
      std::vector<std::pair<float, float>> windows; ///< {lower bound, upper bound}
      float max_width{0.0f};
      // Most fragments match no window: a bit per m/z bin, set where a window overlaps the bin, rejects them
      // without a search. A window [lo, hi] sets the bins of lo to hi; a fragment in it lies in one of them, as
      // the bin of an m/z is monotonic in the m/z.
      std::vector<uint64_t> bins;
      float first_mz{0.0f};    ///< lower end of bin 0
      float bins_per_th{0.0f};
      size_t num_bins{0};

      int64_t binOf(float mz) const { return static_cast<int64_t>(std::floor((mz - first_mz) * bins_per_th)); }

      /// Sorts the windows and fills the bins
      void finish()
      {
        std::sort(windows.begin(), windows.end());
        num_bins = 0;
        if (windows.empty()) return;
        first_mz = windows.front().first;
        float last_mz = first_mz;
        for (const auto& w : windows) last_mz = std::max(last_mz, w.second);
        // bins of 0.01 Th (narrower than a window of 20 ppm at m/z 250), at most 2^22 of them (512 kB)
        const float range = last_mz - first_mz;
        bins_per_th = std::min(100.0f, static_cast<float>(1 << 22) / std::max(range, 1.0f));
        num_bins = static_cast<size_t>(binOf(last_mz)) + 1;
        bins.assign((num_bins + 63) / 64, 0);
        for (const auto& w : windows)
        {
          const int64_t last_bin = binOf(w.second);
          for (int64_t b = binOf(w.first); b <= last_bin; ++b) bins[b >> 6] |= uint64_t{1} << (b & 63);
        }
      }

      /// The number of windows that contain @p mz: the matches that queryPeaks() counts for a fragment at @p mz
      uint32_t count(float mz) const
      {
        // binOf(mz) without std::floor: the conversion truncates, which is the floor for x >= 0
        const float x = (mz - first_mz) * bins_per_th;
        if (!(x >= 0.0f) || x >= static_cast<float>(num_bins)) return 0;
        const size_t bin = static_cast<size_t>(x);
        if (bin >= num_bins || !((bins[bin >> 6] >> (bin & 63)) & 1)) return 0;
        auto it = std::upper_bound(windows.begin(), windows.end(), mz,
                                   [](float value, const std::pair<float, float>& w) { return value < w.first; });
        // a window that contains mz starts at mz - max_width or later (twice that covers its rounding)
        const float lowest_start = mz - 2.0f * max_width;
        uint32_t n = 0;
        while (it != windows.begin())
        {
          --it;
          if (it->first < lowest_start) break;
          n += (it->second >= mz);
        }
        return n;
      }
    };

    // Sink of generatePeptidoformFragments_() that counts the matches of the fragments it receives
    struct MatchCounter_
    {
      const PeakWindows_* windows;
      bool active;
      uint32_t matched = 0;
      void emplace_back(UInt32 /*peptide_idx*/, float mz) { if (active) matched += windows->count(mz); }
    };
  } // namespace

  void FragmentIndex::querySpectrumPeptideMasses_(const MSSpectrum& spectrum,
                                                  std::span<const FASTAFile::FASTAEntry> fasta_entries,
                                                  SpectrumMatchesTopN& sms,
                                                  bool with_electron_ions,
                                                  const Tolerances& tolerances)
  {
    // Preconditions checked by the public entry point querySpectrum.
    const Precursor& precursor = spectrum.getPrecursors()[0];
    std::vector<uint16_t> charges;
    // Precursor::getCharge() returns signed Int; non-positive (0 = unset, rare negative-mode encodings) is "unknown"
    precursorCharges(precursor, min_precursor_charge_, max_precursor_charge_, charges, search_outside_charges_);

    // The windows of the peaks; peak_windows[f - 1] holds those of the fragment charges 1..f, as queryPeaks()
    // matches a precursor of charge z with the fragment charges 1..min(z, fragment:max_charge). Only the levels f
    // that a charge of this spectrum uses are built (one level for a spectrum with a known charge; the levels of the
    // other spectra stay in the thread-local vector with stale contents, which the charge loop below never reads):
    // every level costs a sort of its windows and a bitset of up to 512 kB per thread.
    uint16_t max_fragment_charge = 0;
    for (uint16_t z : charges) max_fragment_charge = std::max(max_fragment_charge, std::min(z, max_fragment_charge_));
    thread_local std::vector<char> level_used; // level_used[f - 1]: a charge of this spectrum uses level f
    level_used.assign(max_fragment_charge, 0);
    for (uint16_t z : charges)
    {
      const uint16_t f = std::min(z, max_fragment_charge_);
      if (f >= 1) level_used[f - 1] = 1;
    }
    thread_local std::vector<PeakWindows_> peak_windows;
    if (peak_windows.size() < max_fragment_charge) peak_windows.resize(max_fragment_charge);
    for (uint16_t f = 1; f <= max_fragment_charge; ++f)
    {
      if (!level_used[f - 1]) continue;
      PeakWindows_& w = peak_windows[f - 1];
      w.windows.clear();
      w.max_width = 0.0f;
      for (uint16_t fragment_charge = 1; fragment_charge <= f; ++fragment_charge)
      {
        for (const Peak1D& peak : spectrum)
        {
          // the expressions of queryPeaks()
          float adjusted_mass = peak.getMZ() * (float)fragment_charge - ((fragment_charge - 1) * Constants::PROTON_MASS_U);
          float frag_tol = fragment_mz_tolerance_unit_ppm_ ? Math::ppmToMass(tolerances.fragment, adjusted_mass) : tolerances.fragment;
          const float mz_lo = adjusted_mass - frag_tol;
          const float mz_hi = adjusted_mass + frag_tol;
          if (!(mz_hi > 0.0f && std::isfinite(mz_hi))) continue; // (NaN, too: they match nothing, and PeakWindows_ has no bins for an infinite range)
          w.windows.emplace_back(mz_lo, mz_hi);
          w.max_width = std::max(w.max_width, mz_hi - mz_lo);
        }
      }
      w.finish();
    }

    const bool open_mode = isOpenSearchMode_();
    const int16_t iso_lo = open_mode ? 0 : min_isotope_error_;
    const int16_t iso_hi = open_mode ? 0 : max_isotope_error_;
    // As in queryPeaks(): a candidate that matched no peak is never one
    const uint32_t emit_min = std::max<uint32_t>(min_matched_peaks_, 1u);

    thread_local std::vector<double> mod_masses;

    const size_t first_hit = sms.hits_.size();
    // Per emitted hit: what orders it among equally ranked candidates (see the cut at the end)
    struct TieKey
    {
      float precursor_mz;
      UInt32 protein_idx;
      uint16_t start;
    };
    thread_local std::vector<TieKey> tie_keys;
    tie_keys.clear();
    // The entries in the form build() left them: 8-byte Fragments with their mass, or packed (entry_words_ + entry_lengths_,
    // see FragmentIndex.h), whose mass is recomputed from the mother's residues where it is needed - the same float
    const bool packed = packed_entries_;
    const Fragment* const entries = fi_fragments_.data();
    const EntryWord* const words = entry_words_.data();
    const EntryLength* const lengths = entry_lengths_.data();
    const size_t num_entries = packed ? entry_words_.size() : fi_fragments_.size();
    const auto entryWord = [&](size_t e) { return packed ? words[e].word_ : entries[e].peptide_idx_; };
    const auto by_mz = [](const Fragment& entry, float mz) { return entry.fragment_mz_ < mz; };
    const auto mz_by = [](float mz, const Fragment& entry) { return mz < entry.fragment_mz_; };
    const uint32_t mother_mask = entry_sites_ ? ENTRY_MOTHER_MASK_ : ~uint32_t{0};
    const bool has_variable_mods = mod_shifts_.size() > 1 || zero_sigma_subsets_;

    // The bounds of a look-up range: std::lower_bound / std::upper_bound over the entries by mass; for the packed
    // entries over their indices, with the mass recomputed at every probe (each a mother and a protein-string load and at
    // most peptide:max_size additions - a few hundred per spectrum, against tens of thousands of realizations).
    // The entries are sorted by m/z, and bucket_min_mz_[b] is the m/z of entry b * bucketsize_ (build(), in both
    // representations): a bound is located among the bucket minima first (a few kB per million entries), then among the
    // entries of one bucket and the one before it. The first entry with m/z >= v (lower_bound) comes after the first entry
    // of the last bucket whose minimum is < v (that entry is < v, and so is every entry before it) and at or before the
    // first entry of the next bucket (>= v): the search in [(b - 1) * bucketsize_, b * bucketsize_), b the first bucket
    // with minimum >= v, finds it, as the first entry of bucket b if none in the range is >= v. Likewise the first entry
    // > v (upper_bound), with b the first bucket whose minimum is > v. The result is that of the search in the whole index,
    // with about 12 probes (of which 2 are in the entries) instead of 29 for 450 M entries.
    const auto lowerBoundIn = [&](size_t from, size_t to, float bound) // the first entry in [from, to) with mass >= bound, or to
    {
      if (!packed) return static_cast<size_t>(std::lower_bound(entries + from, entries + to, bound, by_mz) - entries);
      size_t first = from, count = to - from;
      while (count > 0)
      {
        const size_t half = count / 2;
        if (packedEntryMz_(first + half, fasta_entries) < bound) { first += half + 1; count -= half + 1; }
        else count = half;
      }
      return first;
    };
    const auto upperBoundIn = [&](size_t from, size_t to, float bound) // the first entry in [from, to) with mass > bound, or to
    {
      if (!packed) return static_cast<size_t>(std::upper_bound(entries + from, entries + to, bound, mz_by) - entries);
      size_t first = from, count = to - from;
      while (count > 0)
      {
        const size_t half = count / 2;
        if (!(bound < packedEntryMz_(first + half, fasta_entries))) { first += half + 1; count -= half + 1; }
        else count = half;
      }
      return first;
    };
    const float* const bucket_mins = bucket_min_mz_.data();
    const size_t num_buckets = bucket_min_mz_.size();
    const auto bucketRange = [&](size_t bucket) -> std::pair<size_t, size_t>
    {
      if (num_buckets == 0) return {0, num_entries}; // no bucket minima: the whole index
      return {bucket == 0 ? 0 : (bucket - 1) * bucketsize_, std::min(bucket * bucketsize_, num_entries)};
    };
    const auto lowerBoundMz = [&](float v)
    {
      const auto [from, to] = bucketRange(static_cast<size_t>(std::lower_bound(bucket_mins, bucket_mins + num_buckets, v) - bucket_mins));
      const size_t e = lowerBoundIn(from, to, v);
      OPENMS_POSTCONDITION(e == lowerBoundIn(0, num_entries, v), "the bucket-seeded lower_bound differs from the search in the whole index");
      return e;
    };
    const auto upperBoundMz = [&](float v)
    {
      const auto [from, to] = bucketRange(static_cast<size_t>(std::upper_bound(bucket_mins, bucket_mins + num_buckets, v) - bucket_mins));
      const size_t e = upperBoundIn(from, to, v);
      OPENMS_POSTCONDITION(e == upperBoundIn(0, num_entries, v), "the bucket-seeded upper_bound differs from the search in the whole index");
      return e;
    };

    // The shift a sum of modification deltas belongs to: the closest one (mod_shifts_ is ascending)
    const auto shiftOf = [this](double sigma)
    {
      const auto it = std::lower_bound(mod_shifts_.begin(), mod_shifts_.end(), sigma,
                                       [](const ModShift_& shift, double v) { return shift.sigma < v; });
      if (it == mod_shifts_.end()) return mod_shifts_.size() - 1;
      const size_t i = static_cast<size_t>(it - mod_shifts_.begin());
      return (i > 0 && sigma - mod_shifts_[i - 1].sigma <= it->sigma - sigma) ? i - 1 : i;
    };

    for (const uint16_t charge : charges)
    {
      const uint16_t fragment_charges = std::min(charge, max_fragment_charge_);
      if (fragment_charges == 0) continue; // as in queryPeaks(): no fragment charge, no matches
      const PeakWindows_& windows = peak_windows[fragment_charges - 1];

      // the precursor (M+H)+ of searchDifferentPrecursorRanges() for this charge
      const float mz = (float)precursor.getMZ() * charge - ((charge - 1) * Constants::PROTON_MASS_U);
      for (int isotope_error = iso_lo; isotope_error <= iso_hi; ++isotope_error)
      {
        // The window of the fragment index (searchDifferentPrecursorRanges(), getPeptidesInMassWindow()): a
        // peptidoform is a candidate if its precursor_mz_ lies in [lo, hi]
        const float shifted_mass = mz + static_cast<float>(isotope_error) * static_cast<float>(Constants::C13C12_MASSDIFF_U);
        const auto window = computeMassWindow_(shifted_mass, tolerances);
        const float lo = shifted_mass + window.first;
        const float hi = shifted_mass + window.second;
        if (!(lo <= hi)) continue;
        // The entries are the float masses of the unmodified prefixes, the window bounds those of the
        // peptidoforms: a few float roundings and up to the Σ matching tolerance (1e-4 Da) apart from the entry
        // mass plus the shift
        const float margin = 8.0f * std::numeric_limits<float>::epsilon() * std::max(std::abs(lo), std::abs(hi)) + 1.5e-4f;

        // Realizes the entry e at shift j: the peptidoforms of its prefix that belong to the shift and lie in [lo, hi]
        // are candidates. A peptidoform lies in the range of entries of the shift it belongs to, and is emitted there
        // only, once.
        const auto realize = [&](size_t e, size_t j)
        {
          const ModShift_& shift = mod_shifts_[j];
          const UInt32 mother_idx = entryWord(e) & mother_mask;
          const Peptide& mother = fi_peptides_[mother_idx];
          const std::string& protein = fasta_entries[mother.protein_idx].sequence;
          const size_t start = mother.sequence_.first;
          const char* sequence = protein.data() + start;

          // The prefix the entry was made from, and its double mass summed as build() summed it (the base of the
          // peptidoform masses below): the packed entry names the length; a Fragment holds the mass, and the prefix is
          // the one with that mass (the masses increase with the length)
          size_t length = 0;
          double mass = 0.0;
          if (packed)
          {
            length = lengths[e].length_;
            mass = prefixMass_(sequence, length);
          }
          else
          {
            const float entry_mz = entries[e].fragment_mz_;
            forEachPrefixMass_(sequence, mother.sequence_.second, [&](size_t k, double prefix_mass)
            {
              const float prefix_mz = static_cast<float>(prefix_mass);
              if (prefix_mz < entry_mz) return true;
              if (prefix_mz == entry_mz && k >= peptide_min_length_)
              {
                length = k;
                mass = prefix_mass;
              }
              return false;
            });
            if (length == 0) return;
          }

          const bool is_prot_nterm = isProteinNTerminal_(protein, start);
          const bool is_prot_cterm = (start + length == protein.size());
          // A shift that only protein-terminal modifications sum to
          if (shift.protein_terminal && !is_prot_nterm && !is_prot_cterm) return;

          ModSlot slots[MAX_MOD_SLOTS];
          size_t n_slots = 0;
          const auto consider = [&](uint32_t subset, double peptidoform_mass)
          {
            // the precursor window and the mass range of the fragment index (generatePeptides())
            const float precursor_mz = static_cast<float>(peptidoform_mass);
            if (precursor_mz < lo || precursor_mz > hi) return;
            if (precursor_mz < peptide_min_mass_ || precursor_mz > peptide_max_mass_) return;
            MatchCounter_ counter{&windows, true};
            MatchCounter_ electron_counter{&windows, with_electron_ions};
            generatePeptidoformFragments_(counter, electron_counter, sequence, length, mother_idx, subset,
                                          slots, n_slots, mod_masses);
            const uint32_t matched = counter.matched + electron_counter.matched;
            if (matched < emit_min) return;
            SpectrumMatch& sm = sms.hits_.emplace_back();
            sm.num_matched_ = matched;
            sm.subset_bitmask_ = subset;
            sm.sigma_delta_ = static_cast<float>(peptidoform_mass - mass);
            sm.precursor_charge_ = charge;
            sm.isotope_error_ = static_cast<int16_t>(isotope_error);
            sm.realized_length_ = static_cast<uint16_t>(length);
            sm.peptide_idx_ = mother_idx;
            tie_keys.push_back({precursor_mz, mother.protein_idx, static_cast<uint16_t>(start)});
          };

          if (shift.sigma == 0.0) consider(0, mass); // the unmodified peptide belongs to shift 0
          if (!has_variable_mods || (shift.sigma == 0.0 && !zero_sigma_subsets_)) return;

          // The modified peptidoforms, enumerated as generatePeptides() does
          n_slots = std::min(buildModSlots_(sequence, length, slots, is_prot_nterm, is_prot_cterm), MAX_ENUMERATED_SLOTS);
          if (n_slots < shift.min_mods) return;
          uint32_t conflict_mask[MAX_MOD_SLOTS] = {};
          for (size_t a = 0; a < n_slots; ++a)
          {
            for (size_t b = a + 1; b < n_slots; ++b)
            {
              if (slots[a].position == slots[b].position)
              {
                conflict_mask[a] |= (1u << b);
                conflict_mask[b] |= (1u << a);
              }
            }
          }
          const uint64_t end_bitmask = uint64_t{1} << n_slots;
          for (uint64_t subset = nextSubsetWithin(1, max_variable_mods_per_peptide_, end_bitmask); subset < end_bitmask;
               subset = nextSubsetWithin(subset + 1, max_variable_mods_per_peptide_, end_bitmask))
          {
            const uint32_t bitmask = static_cast<uint32_t>(subset);
            bool conflict = false;
            for (size_t s = 0; s < n_slots && !conflict; ++s)
            {
              conflict = (bitmask & (1u << s)) && (bitmask & conflict_mask[s]);
            }
            if (conflict) continue;
            double sigma = 0.0;
            for (size_t s = 0; s < n_slots; ++s)
            {
              if (bitmask & (1u << s)) sigma += slots[s].delta_mass;
            }
            if (std::abs(sigma - shift.sigma) > 1e-4 || shiftOf(sigma) != j) continue;
            // the mass as generatePeptides() adds it up
            double peptidoform_mass = mass;
            for (size_t s = 0; s < n_slots; ++s)
            {
              if (bitmask & (1u << s)) peptidoform_mass += slots[s].delta_mass;
            }
            consider(bitmask, peptidoform_mass);
          }
        };

        for (size_t j = 0; j < mod_shifts_.size(); ++j)
        {
          const ModShift_& shift = mod_shifts_[j];
          const float s = static_cast<float>(shift.sigma);
          const size_t first = lowerBoundMz(lo - s - margin);
          const size_t last = upperBoundMz(hi - s + margin);
          // The entries whose prefix may have enough modification sites for the shift
          const uint32_t min_sites = static_cast<uint32_t>(std::min<size_t>(shift.min_mods, ENTRY_MAX_SITES_));
          const bool filter_sites = entry_sites_ && min_sites > 0;
          for (size_t e = first; e < last; ++e)
          {
            if (filter_sites && (entryWord(e) >> ENTRY_SITES_SHIFT_) < min_sites) continue;
            // the entries are sorted by mass, their mothers and proteins come in no order: fetch ahead
            if (e + 16 < last) prefetchForRead(&fi_peptides_[entryWord(e + 16) & mother_mask], 0);
            if (e + 8 < last) prefetchForRead(&fasta_entries[fi_peptides_[entryWord(e + 8) & mother_mask].protein_idx].sequence, 0);
            if (e + 4 < last)
            {
              const Peptide& ahead = fi_peptides_[entryWord(e + 4) & mother_mask];
              prefetchForRead(fasta_entries[ahead.protein_idx].sequence.data(), ahead.sequence_.first);
            }
            realize(e, j);
          }
        }
      }
    }

    // peptide:deduplicate: as the fragment index holds every peptidoform once (the first of its entries, i.e. of
    // its occurrences the one in the protein that comes first), keep one candidate per peptidoform, charge and
    // isotope error (its occurrences in other proteins or positions have the same matched fragments)
    if (deduplicate_ && sms.hits_.size() > first_hit + 1)
    {
      // The key of a hit: its residues, charge, isotope error and active modification slots by position and
      // modification (the same slot index can name a different site when the occurrences differ in their protein
      // termini). Hits with equal keys are occurrences of one peptidoform. The key compares the modification objects,
      // not their rendering: two variable modifications that render alike (Acetyl (N-term) and Acetyl (Protein N-term)
      // both render ".(Acetyl)") stay two candidates here, while build() keeps one entry of the two in the fragment
      // index (samePeptidoform_()). Instead of hashing a string per hit (an allocation per hit), the hits are sorted
      // by key in thread-local buffers, which puts equal keys side by side; the group of a key is written to the
      // position of its first hit and represented, as before, by the first of its hits with the smallest (protein,
      // start). The residues are compared in the FASTA entries, not copied.
      // The hit offsets and slot offsets are size_t: a spectrum can admit more than 2^32 hits or active slots (a
      // database of many copies of one protein with several variable modifications), which 32-bit offsets would wrap.
      struct DedupKey_
      {
        UInt32 protein_idx;
        uint32_t start;
        size_t slots_begin;    ///< first of its n_slots entries in active_slots
        uint16_t length;
        uint16_t n_slots;
        uint16_t charge;
        int16_t isotope_error;
      };
      struct ActiveSlot_
      {
        uint16_t position;
        const ResidueModification* mod;
      };
      constexpr size_t NONE = std::numeric_limits<size_t>::max();
      thread_local std::vector<DedupKey_> keys;            // per hit offset i - first_hit
      thread_local std::vector<ActiveSlot_> active_slots;  // the active slots of all hits, consecutively
      thread_local std::vector<size_t> by_key;             // the hit offsets by count (the highest first), those of a grouped count sorted by key
      thread_local std::vector<size_t> representative;     // per hit offset: the representative of its group if the hit is the group's first, else NONE
      const size_t n = sms.hits_.size() - first_hit;
      // The occurrences of a peptidoform match the same fragments (within this query): the hits of a key have one
      // num_matched_, by which the cut below ranks first. So the hits are grouped count by count, from the highest, and
      // only until the groups fill the cut: the hits of the lower counts are dropped here, as the cut would drop them.
      // (A non-specific search emits tens of thousands of hits per spectrum with min_matched_peaks 1; sorting them all
      // by their residues took as long as generating them.)
      thread_local std::vector<size_t> count_begin; // per count, from the highest: where its hits start in by_key
      uint32_t max_count = 0;
      for (size_t i = first_hit; i < sms.hits_.size(); ++i) max_count = std::max(max_count, sms.hits_[i].num_matched_);
      count_begin.assign(size_t(max_count) + 2, 0);
      for (size_t i = first_hit; i < sms.hits_.size(); ++i) ++count_begin[max_count - sms.hits_[i].num_matched_ + 1];
      for (size_t c = 1; c < count_begin.size(); ++c) count_begin[c] += count_begin[c - 1];
      by_key.resize(n);
      for (size_t o = 0; o < n; ++o) by_key[count_begin[max_count - sms.hits_[first_hit + o].num_matched_]++] = o;
      keys.resize(n);
      active_slots.clear();
      representative.assign(n, NONE);
      ModSlot slots[MAX_MOD_SLOTS];
      // Any strict weak order whose equivalence is the key equality does; the cheap fields first
      const auto key_less = [&](size_t a, size_t b)
      {
        const DedupKey_& x = keys[a];
        const DedupKey_& y = keys[b];
        if (x.length != y.length) return x.length < y.length;
        if (x.charge != y.charge) return x.charge < y.charge;
        if (x.isotope_error != y.isotope_error) return x.isotope_error < y.isotope_error;
        if (x.n_slots != y.n_slots) return x.n_slots < y.n_slots;
        const int residues = std::memcmp(fasta_entries[x.protein_idx].sequence.data() + x.start,
                                         fasta_entries[y.protein_idx].sequence.data() + y.start, x.length);
        if (residues != 0) return residues < 0;
        for (uint16_t s = 0; s < x.n_slots; ++s)
        {
          const ActiveSlot_& p = active_slots[x.slots_begin + s];
          const ActiveSlot_& q = active_slots[y.slots_begin + s];
          if (p.position != q.position) return p.position < q.position;
          if (p.mod != q.mod) return std::less<const ResidueModification*>{}(p.mod, q.mod);
        }
        return false;
      };
      // hits of earlier queries are cut together with these (trimHits() below): all counts then
      size_t num_groups = 0;
      for (size_t begin = 0, end = 0; begin < n && (first_hit > 0 || num_groups < max_processed_hits_); begin = end)
      {
        // by_key[begin, end): the hits of the next count
        const uint32_t count = sms.hits_[first_hit + by_key[begin]].num_matched_;
        for (end = begin; end < n && sms.hits_[first_hit + by_key[end]].num_matched_ == count; ++end)
        {
          const size_t o = by_key[end];
          const SpectrumMatch& hit = sms.hits_[first_hit + o];
          const Peptide& mother = fi_peptides_[hit.peptide_idx_];
          const std::string& protein = fasta_entries[mother.protein_idx].sequence;
          const size_t start = mother.sequence_.first;
          DedupKey_& key = keys[o];
          key.protein_idx = mother.protein_idx;
          key.start = static_cast<uint32_t>(start);
          key.slots_begin = active_slots.size();
          key.length = hit.realized_length_;
          key.n_slots = 0;
          key.charge = hit.precursor_charge_;
          key.isotope_error = hit.isotope_error_;
          if (hit.subset_bitmask_ != 0)
          {
            const size_t n_slots = buildModSlots_(protein.data() + start, hit.realized_length_, slots,
                                                  isProteinNTerminal_(protein, start),
                                                  start + hit.realized_length_ == protein.size());
            for (size_t s = 0; s < n_slots; ++s)
            {
              if (!(hit.subset_bitmask_ & (1u << s))) continue;
              active_slots.push_back({slots[s].position, slots[s].mod_ptr});
              ++key.n_slots;
            }
          }
        }
        std::sort(by_key.begin() + begin, by_key.begin() + end, key_less);
        for (size_t g = begin; g < end; ++num_groups)
        {
          size_t h = g + 1;
          while (h < end && !key_less(by_key[g], by_key[h])) ++h; // sorted: not less means equal
          // the group by_key[g, h): its first hit and the hit that represents it
          size_t first = by_key[g];
          size_t rep = by_key[g];
          for (size_t k = g + 1; k < h; ++k)
          {
            const size_t o = by_key[k];
            first = std::min(first, o);
            const DedupKey_& c = keys[o];
            const DedupKey_& r = keys[rep];
            // the occurrence that comes first in the fragment index represents the peptidoform; among equal ones the
            // first emitted
            if (std::tie(c.protein_idx, c.start, o) < std::tie(r.protein_idx, r.start, rep)) rep = o;
          }
          representative[first] = rep;
          g = h;
        }
      }
      size_t kept = first_hit;
      for (size_t i = first_hit; i < sms.hits_.size(); ++i)
      {
        const size_t rep = representative[i - first_hit];
        if (rep == NONE) continue;
        // rep >= i - first_hit >= kept - first_hit: the representative has not been overwritten
        sms.hits_[kept] = sms.hits_[first_hit + rep];
        tie_keys[kept - first_hit] = tie_keys[rep];
        ++kept;
      }
      sms.hits_.resize(kept);
      tie_keys.resize(kept - first_hit);
    }

    // Cap the candidate set at `max_processed_hits_`, ranked by the number of matched fragments (same policy as
    // the fragment-index path via queryPeaks→trimHits). trimHits() breaks ties by the index of the peptide, which in peptide-mass mode
    // hits is that of the mother. Order them by precursor m/z, protein, start, length and modification subset instead:
    // the order of the peptides of the fragment index (generatePeptides()), so that a cut through equally ranked
    // candidates (e.g. site isomers of one protein) keeps the same candidates as the fragment index.
    if (first_hit > 0)
    {
      trimHits(sms); // hits of earlier queries: no keys for them
      return;
    }
    thread_local std::vector<size_t> order;
    order.resize(sms.hits_.size());
    std::iota(order.begin(), order.end(), size_t(0));
    const auto by_rank = [&](size_t a, size_t b)
    {
      const SpectrumMatch& x = sms.hits_[a];
      const SpectrumMatch& y = sms.hits_[b];
      if (x.num_matched_ != y.num_matched_) return x.num_matched_ > y.num_matched_;
      const auto abs_iso_x = x.isotope_error_ < 0 ? -x.isotope_error_ : x.isotope_error_;
      const auto abs_iso_y = y.isotope_error_ < 0 ? -y.isotope_error_ : y.isotope_error_;
      if (abs_iso_x != abs_iso_y) return abs_iso_x < abs_iso_y;
      if (x.isotope_error_ != y.isotope_error_) return x.isotope_error_ < y.isotope_error_;
      if (x.precursor_charge_ != y.precursor_charge_) return x.precursor_charge_ < y.precursor_charge_;
      const TieKey& kx = tie_keys[a];
      const TieKey& ky = tie_keys[b];
      return std::tie(kx.precursor_mz, kx.protein_idx, kx.start, x.realized_length_, x.subset_bitmask_)
           < std::tie(ky.precursor_mz, ky.protein_idx, ky.start, y.realized_length_, y.subset_bitmask_);
    };
    const size_t keep = std::min<size_t>(order.size(), max_processed_hits_);
    std::partial_sort(order.begin(), order.begin() + keep, order.end(), by_rank);
    thread_local std::vector<SpectrumMatch> trimmed;
    trimmed.clear();
    for (size_t i = 0; i < keep; ++i) trimmed.push_back(sms.hits_[order[i]]);
    // into the storage the hits have (its capacity holds them all): no allocation, and a caller that keeps sms per
    // thread keeps the capacity for its next spectrum
    sms.hits_.assign(trimmed.begin(), trimmed.end());
  }

  void FragmentIndex::querySpectrum(const OpenMS::MSSpectrum& spectrum,
                                    OpenMS::FragmentIndex::SpectrumMatchesTopN& sms)
  {
    // Backward-compatible 2-arg overload. Delegates to the 3-arg overload
    // with an empty FASTA, which only the fragment-index query ignores: querySpectrumPeptideMasses_()
    // reads the residues of every candidate from the FASTA entries.
    if (is_peptide_mass_mode_)
    {
      OPENMS_LOG_ERROR << "[FragmentIndex] querySpectrum called without FASTA in peptide-mass mode; "
                          "the peptide-mass query needs the FASTA entries the index was built from. "
                          "Use querySpectrum(spectrum, fasta_entries, sms) instead.\n";
      return;
    }
    static const std::vector<FASTAFile::FASTAEntry> empty_fasta;
    querySpectrum(spectrum, empty_fasta, sms);
  }

  void FragmentIndex::querySpectrum(const OpenMS::MSSpectrum& spectrum,
                                    std::span<const FASTAFile::FASTAEntry> fasta_entries,
                                    OpenMS::FragmentIndex::SpectrumMatchesTopN& sms)
  {
    querySpectrum(spectrum, fasta_entries, sms, false);
  }

  void FragmentIndex::querySpectrum(const OpenMS::MSSpectrum& spectrum,
                                    std::span<const FASTAFile::FASTAEntry> fasta_entries,
                                    OpenMS::FragmentIndex::SpectrumMatchesTopN& sms,
                                    bool with_electron_ions, const Tolerances* tolerances)
  {
      if (!isBuild())
      {
        OPENMS_LOG_WARN << "FragmentIndex not yet build \n";
        return;
      }

      if (spectrum.empty() || (spectrum.getMSLevel() != 2))
      {
        return;
      }

      const auto& precursor = spectrum.getPrecursors();
      if (precursor.size() != 1)
      {
        OPENMS_LOG_WARN << "Number of precursors is not equal 1 \n";
        return;
      }
      const Tolerances own = tolerances != nullptr ? *tolerances : getTolerances();

      if (is_peptide_mass_mode_)
      {
        // querySpectrumPeptideMasses_() reads the residues of the mothers from the entries build() was given
        if (fasta_entries.size() != protein_lengths_.size())
        {
          OPENMS_LOG_ERROR << "[FragmentIndex] The peptide-mass query needs the FASTA entries the index was built from ("
                           << protein_lengths_.size() << " entries, got " << fasta_entries.size() << ").\n";
          return;
        }
        querySpectrumPeptideMasses_(spectrum, fasta_entries, sms, with_electron_ions, own);
        return;
      }

      if (without_fragments_ && !host_ready_.on) // (with a host index beside the device, or in its place: its hits, below)
      {
        if (fasta_entries.size() != protein_lengths_.size())
        {
          OPENMS_LOG_ERROR << "[FragmentIndex] The query without fragments needs the FASTA entries the index was built from ("
                           << protein_lengths_.size() << " entries, got " << fasta_entries.size() << ").\n";
          return;
        }
        querySpectrumWithoutFragments_(spectrum, fasta_entries, sms, with_electron_ions, own);
        return;
      }

      // Fragment-index path: fasta_entries not needed.
      // The precursor's charge if it has one (none if it lies outside of the charge range), else every charge of the range
      std::vector<uint16_t> charges;
      precursorCharges(precursor[0], min_precursor_charge_, max_precursor_charge_, charges, search_outside_charges_);

      // Charge outer, isotope error inner (inside searchDifferentPrecursorRanges); each
      // block appends to sms in ascending peptide index. A per-charge staging container
      // would only add a second full copy of every candidate before the same tail insert.
      for (uint16_t charge : charges)
      {
        float mz;
        mz = (float)precursor[0].getMZ() * charge - ((charge-1) * Constants::PROTON_MASS_U);
        searchDifferentPrecursorRanges(spectrum, mz, sms, charge, with_electron_ions, own);
      }
      trimHits(sms);
  }




  void FragmentIndex::querySpectrumWithoutFragments_(const MSSpectrum& spectrum, std::span<const FASTAFile::FASTAEntry> fasta_entries,
                                                     SpectrumMatchesTopN& sms, const bool with_electron_ions, const Tolerances& tolerances) const
  {
    // The hits of searchDifferentPrecursorRanges() and queryPeaks(): the same windows and counts, only that the fragments
    // are generated and looked up among the peaks, as in querySpectrumPeptideMasses_()
    const Precursor& precursor = spectrum.getPrecursors()[0];
    std::vector<uint16_t> charges;
    precursorCharges(precursor, min_precursor_charge_, max_precursor_charge_, charges, search_outside_charges_);
    const bool open_mode = isOpenSearchMode_();
    const uint32_t emit_min = std::max<uint32_t>(min_matched_peaks_, 1u);
    thread_local PeakWindows_ windows;
    thread_local std::vector<double> mod_masses;
    for (const uint16_t charge : charges)
    {
      windows.windows.clear();
      windows.max_width = 0.0f;
      for (uint16_t fragment_charge = 1; fragment_charge <= std::min(charge, max_fragment_charge_); ++fragment_charge)
      {
        for (const Peak1D& peak : spectrum)
        {
          // the expressions of queryPeaks()
          const float adjusted_mass = peak.getMZ() * (float)fragment_charge - ((fragment_charge - 1) * Constants::PROTON_MASS_U);
          const float frag_tol = fragment_mz_tolerance_unit_ppm_ ? Math::ppmToMass(tolerances.fragment, adjusted_mass) : tolerances.fragment;
          const float mz_lo = adjusted_mass - frag_tol;
          const float mz_hi = adjusted_mass + frag_tol;
          if (!(mz_hi > 0.0f && std::isfinite(mz_hi))) continue; // (as in querySpectrumPeptideMasses_())
          windows.windows.emplace_back(mz_lo, mz_hi);
          windows.max_width = std::max(windows.max_width, mz_hi - mz_lo);
        }
      }
      windows.finish();
      const float mass = (float)precursor.getMZ() * charge - ((charge - 1) * Constants::PROTON_MASS_U);
      for (int isotope_error = open_mode ? 0 : min_isotope_error_; isotope_error <= (open_mode ? 0 : max_isotope_error_); ++isotope_error)
      {
        const float shifted_mass = mass + static_cast<float>(isotope_error) * static_cast<float>(Constants::C13C12_MASSDIFF_U);
        const auto range = getPeptidesInMassWindow(shifted_mass, computeMassWindow_(shifted_mass, tolerances));
        for (size_t peptide_idx = range.first; peptide_idx < range.second; ++peptide_idx)
        {
          MatchCounter_ counter{&windows, true};
          MatchCounter_ electron_counter{&windows, with_electron_ions};
          generatePeptidoformFragments_(counter, electron_counter, fasta_entries, peptide_idx, mod_masses);
          const uint32_t matched = counter.matched + electron_counter.matched;
          if (matched < emit_min) continue;
          SpectrumMatch& match = sms.hits_.emplace_back();
          match.num_matched_ = matched;
          match.precursor_charge_ = charge;
          match.isotope_error_ = static_cast<int16_t>(isotope_error);
          match.peptide_idx_ = peptide_idx;
        }
      }
    }
    trimHits(sms);
  }

  int FragmentIndex::numSearchGPUs()
  {
    const int by_test = gpuTestHooks_().devices;
    return by_test > 0 ? by_test : std::getenv("CUDA_VISIBLE_DEVICES") != nullptr ? numGPUs() : 0;
  }

  FragmentIndex::GPUTestHooks_& FragmentIndex::gpuTestHooks_()
  {
    static GPUTestHooks_ hooks;
    return hooks;
  }

  FragmentIndex::Shared::Shared(const std::vector<SignedSize>& order, std::function<void(const std::function<void()>&)> team)
    : taken(std::make_unique<std::atomic<uint8_t>[]>(order.size())), order_(order), team_(std::move(team)),
      left_(static_cast<SignedSize>(order.size()))
  {
    for (Size i = 0; i < order.size(); ++i) taken[i] = FREE; // (C++20 would do it; not every standard library does yet)
  }

  bool FragmentIndex::Shared::cores(const std::function<void()>& work)
  {
    if (dry_)
    {
      if (work) work();
      return false;
    }
    const Size before = claimed_;
    do { team_(work); } while (!work && claimed_ == before && left_ > 0); // (more: the blocks a test leaves to the device)
    dry_ = claimed_ == before && left_ <= 0;
    return claimed_ != before;
  }

  void FragmentIndex::Shared::block(SignedSize& first, SignedSize& last)
  {
    last = std::max<SignedSize>(0, left_.fetch_sub(64));
    first = std::max<SignedSize>(0, last - 64);
  }

  bool FragmentIndex::Shared::claim(const SignedSize position)
  {
    const int every = gpuTestHooks_().cpu_block_every;
    if (every >= 0 && (every == 0 || (static_cast<SignedSize>(order_.size()) - 1 - position) / 64 % every != 0)) return false; // (test)
    uint8_t was = FREE;
    if (!taken[order_[position]].compare_exchange_strong(was, CORES)) return false;
    ++claimed_;
    return true;
  }

#if defined(WITH_CUDA) || defined(WITH_METAL)
  namespace
  {
    constexpr const char* GPU_BACKEND = OPENMS_GPU_BACKEND; ///< (log text)

    [[maybe_unused]] const bool log_set = (Internal::GPU::log_sink = [](const std::string& message)
                                           { OPENMS_LOG_WARN << "[FragmentIndex] " << message << std::endl; }, true);
  }

  namespace
  {
    /// The peaks of a spectrum for the scoring on the device; false: they are not in order
    bool stagePeaks(const MSSpectrum& spectrum, double* mz, float* intensity)
    {
      bool ascending = true;
      double before = -std::numeric_limits<double>::infinity();
      for (const Peak1D& peak : spectrum)
      {
        *mz = peak.getMZ();
        *intensity++ = peak.getIntensity();
        ascending &= before <= *mz; // (false with a NaN)
        before = *mz++;
      }
      return ascending;
    }

    /// The candidates of a spectrum that the device ranked and scored: the best ones only (its entry of done is then SCORED), or all if the
    /// scores do not tell or the caller wants every one. @p origins: of its queries, with their charge and isotope_error
    template <typename Origin>
    char takeScored(const Internal::GPU::SpectrumScores& pool, const Internal::GPU::RankedCandidate* const ranked,
                    const Internal::GPU::CandidateScore* const every, const Origin* const origins, FragmentIndex::CandidateScoring& scoring,
                    const Size scan, std::vector<FragmentIndex::SpectrumMatch>& hits)
    {
      const bool summed = pool.certain != 0 && every == nullptr;
      const uint64_t taken = summed ? pool.best : pool.count < 64 ? (uint64_t(1) << pool.count) - 1 : ~uint64_t(0);
      hits.reserve(std::popcount(taken));
      if (every != nullptr)
      {
        scoring.scores[scan].reserve(pool.count);
        for (uint32_t k = 0; k < pool.count; ++k) scoring.scores[scan].push_back({every[k].score, every[k].matched});
      }
      for (uint64_t left = taken; left != 0; left &= left - 1)
      {
        const Internal::GPU::RankedCandidate& candidate = ranked[std::countr_zero(left)];
        const Origin& origin = origins[candidate.query];
        FragmentIndex::SpectrumMatch& match = hits.emplace_back();
        match.num_matched_ = candidate.count;
        match.precursor_charge_ = origin.charge;
        match.isotope_error_ = origin.isotope_error;
        match.peptide_idx_ = candidate.peptide;
      }
      if (summed) scoring.pools[scan] = {pool.sum, pool.sumsq, pool.count};
      return summed ? FragmentIndex::CandidateScoring::SCORED : 1;
    }
  }

  struct FragmentIndex::GPUIndex_
  {
    size_t max_fragments = 0; ///< upper bound of the fragments of a peptide
    // A batch a device fails twice is searched on the CPU; after this many in a row, the device is given up
    static constexpr Size MAX_FAILED_BATCHES = 3;

    /// Without fragments: a device with the peptides (and their fragment index); in an open search: with the fragment index of the host
    struct Device
    {
      std::shared_ptr<void> use; ///< DeviceClaim::use(), longer than the counters
      std::unique_ptr<Internal::GPU::PeptideCounter> counter;
      std::unique_ptr<Internal::GPU::FragmentCounter> open; ///< of an open search, instead of counter (no fragment index there)
      bool open_search = false; ///< of an open search: one batch at a time with open, two with counter (in two of its lanes)
      int number = 0;
      std::shared_mutex mutex; ///< shared: an upload() or a launch(); alone: the second attempt of a batch, which needs an idle device
      std::atomic<Size> failed_batches {0}; ///< in a row
      // (Slots::m)
      uint32_t busy = 0;       ///< a bit per slot that holds a batch
      Size batches = 0;        ///< given to it
      bool given_up = false;   ///< takes no more batches; counter goes with the last one
      uint32_t slots() const
      {
        if (given_up) return 0;
        if (open_search) return counter ? std::min({counter->lanes(), gpuTestHooks_().lanes, 2u}) : 1;
        return 2 * std::min(counter->lanes(), gpuTestHooks_().lanes);
      }
    };
    std::vector<std::unique_ptr<Device>> devices; ///< (unchanged after the setup; an open search adds further ones: Slots::m)
    size_t max_windows = 0;        ///< PeptideCounter::maxWindows() of all devices
    std::atomic<Size> batches {0}; ///< of all queries (GPUTestHooks_::batch_fault_every)

    /// The slots of all devices, counted: every batch of spectra of every query takes one and gives it back
    struct Slots
    {
      struct Lease
      {
        Device* device = nullptr; ///< nullptr: none
        uint32_t number = 0;
        explicit operator bool() const { return device != nullptr; }
      };
      using Use = std::pair<const void*, bool>; ///< the peptides on the devices; the tolerance suits the fragment index there (PeptideCounter::setTolerance())
      explicit Slots(const std::vector<std::unique_ptr<Device>>& of) : devices(of) {}

      /// A query enters before its first batch and leaves when its last one is unpacked: at most one per two slots at a
      /// time, in the order they ask. A search of several files starts its next file when a query has its first slot:
      /// without this bound a query got one as soon as any was free, and twice as many files waited for the device with
      /// their spectra (90 files: 9.6 instead of 8.0 on average, 18 instead of 11 at most). An open search: one at a time.
      /// False, without entering, if it is not the turn of the query once @p other holds (the host index is ready: its
      /// cores search meanwhile, and it asks again)
      bool enter(const std::function<bool()>& other = {})
      {
        std::unique_lock<std::mutex> lock(m);
        const Size ticket = asked++;
        bool turn = false;
        changed.wait(lock, [&]()
        {
          Size slots = 0;
          for (const auto& d : devices) slots += d->open_search ? 0 : d->slots();
          turn = entered == ticket && (queries == 0 || 2 * queries < slots);
          return turn || (other && other());
        });
        if (turn)
        {
          ++entered;
          ++queries;
        }
        else withdrawn.push_back(ticket);
        while (std::erase(withdrawn, entered) > 0) ++entered;
        changed.notify_all(); // (the next one may enter)
        return turn;
      }
      void leave()
      {
        {
          const std::lock_guard<std::mutex> lock(m);
          --queries;
        }
        changed.notify_all();
      }

      /// A slot for a batch of a query that holds @p held slots, on the device with the smallest share of busy ones (in an
      /// open search, whose devices have one slot each: on the free one that had the fewest batches).
      /// @p wait: waits until one is free; else none if none is free now, or if the query holds two and another one
      /// waits. A batch for another use than that of the devices waits until no slot is busy: then @p set_up prepares
      /// each device for it (false: it cannot, and the device is given up). None as well if every device is given up, or
      /// once @p other holds (as enter()).
      Lease take(const Size held, const Use& use, const std::function<bool(Device&)>& set_up, const bool wait,
                 const std::function<bool()>& other = {})
      {
        std::unique_lock<std::mutex> lock(m);
        Lease lease;
        const auto find = [&]() // true: lease has the device, or no device is left
        {
          bool any = false, idle = true;
          double least = 1;
          lease.device = nullptr;
          for (const auto& d : devices)
          {
            idle = idle && d->busy == 0;
            if (d->given_up) continue;
            any = true;
            const double load = double(std::popcount(d->busy)) / d->slots();
            const size_t best_batches = lease.device == nullptr ? 0 : lease.device->batches;
            if (d->open_search ? Internal::GPU::preferOpenSlot(load, least, d->batches, best_batches) : load < least)
            {
              least = load;
              lease.device = d.get();
            }
          }
          if (used_for != use && !idle) lease.device = nullptr;
          return lease.device != nullptr || !any;
        };
        if (wait)
        {
          ++waiting;
          changed.wait(lock, [&]() { return find() || (other && other()); });
          --waiting;
        }
        else if (held < 2 || waiting == 0) find();
        if (lease.device != nullptr && used_for != use) // (no slot is busy)
        {
          used_for = use;
          for (const auto& d : devices)
          {
            if (d->given_up || set_up(*d)) continue;
            d->given_up = true;
            d->counter.reset();
          }
          find();
        }
        if (lease.device == nullptr) return lease;
        lease.number = static_cast<uint32_t>(std::countr_one(lease.device->busy));
        lease.device->busy |= 1u << lease.number;
        ++lease.device->batches;
        return lease;
      }
      void free(const Lease lease) ///< nothing of it is on the device any more, nor are its candidates needed
      {
        {
          const std::lock_guard<std::mutex> lock(m);
          lease.device->busy &= ~(1u << lease.number);
          if (lease.device->given_up && lease.device->busy == 0)
          {
            lease.device->counter.reset();
            lease.device->open.reset();
          }
        }
        changed.notify_all();
      }

      const std::vector<std::unique_ptr<Device>>& devices;
      std::mutex m;
      std::condition_variable changed;
      Size waiting = 0; ///< queries that wait for a slot
      Size asked = 0, entered = 0; ///< queries that called enter(), and those of them that went on or gave way
      std::vector<Size> withdrawn; ///< those that gave way before their turn
      Size queries = 0; ///< entered and not left
      Use used_for;
    } slots {devices};

    int numDevices() ///< that are not given up
    {
      const std::lock_guard<std::mutex> lock(slots.m);
      return static_cast<int>(std::count_if(devices.begin(), devices.end(), [](const auto& d) { return !d->given_up; }));
    }
    bool anyDevice() { return numDevices() > 0; }
    bool gaveUp(const Device& device) ///< it takes no more batches
    {
      const std::lock_guard<std::mutex> lock(slots.m);
      return device.given_up;
    }

    /// @p device takes no more batches (true the first time); @p others: devices are left
    bool giveUp(Device& device, bool& others)
    {
      const std::lock_guard<std::mutex> lock(slots.m);
      const bool first = !device.given_up;
      device.given_up = true;
      if (device.busy == 0) device.counter.reset(); // (else with its last batch)
      others = std::any_of(devices.begin(), devices.end(), [](const auto& d) { return !d->given_up; });
      slots.changed.notify_all();
      return first;
    }

    ~GPUIndex_()
    {
      for (const auto& d : devices)
      try
      {
        const std::string index = d->counter ? d->counter->indexSummary() : d->given_up ? "given up" : "";
        OPENMS_LOG_DEBUG << "[FragmentIndex] GPU device " << d->number << ": " << d->batches << " batches. " << index << std::endl;
      }
      catch (...) {} // (only log lines)
    }
  };

  namespace
  {
    /// @p device if it is a GPU device chosen for the @p required bytes, given the free memory @p free of every device
    /// (empty without a device); else -1. If devices exist but none fits, 'gpu' = 'always' is an error and 'auto' warns
    /// (once per run). Without any device, 'always' is an error too and 'auto' stays quiet (a machine without a GPU
    /// searches on the CPU, as without a GPU backend).
    int takeGPU(const std::string& gpu, const size_t required, const int device, const std::vector<size_t>& free)
    {
      const auto mib = [](size_t bytes) { return std::to_string(bytes >> 20) + " MiB"; }; // (of small parts, free and needed are close to each other)
      if (device >= 0)
      {
        OPENMS_LOG_DEBUG << "[FragmentIndex] GPU search on " << GPU_BACKEND << " device " << device << " of " << free.size() << ": " << mib(free[device])
                         << " free, " << mib(required) << " needed." << std::endl;
        static std::atomic<bool> told{false}; // (once per run)
        const std::string not_used = FragmentIndex::numSearchGPUs() > 0 ? std::string() : Internal::GPU::devicesNotUsed(free.size(), device);
        if (!not_used.empty() && !told.exchange(true)) OPENMS_LOG_INFO << "[FragmentIndex] " << not_used << std::endl;
        return device;
      }
      std::string message = std::string("No ") + GPU_BACKEND + " device";
      if (!free.empty())
      {
        message += " has the " + mib(required) + " of free memory the GPU search needs (";
        for (size_t d = 0; d < free.size(); ++d) message += std::string(d == 0 ? "" : ", ") + "device " + std::to_string(d) + ": " + mib(free[d]) + " free at most"; // (its total memory, if that is too small: then it is not asked)
        message += ")";
      }
      if (gpu == "always")
      {
        throw Exception::InvalidParameter(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION,
                                          message + ", but 'gpu' is 'always'. Set it to 'auto' to search on the CPU then.");
      }
      static std::atomic<bool> warned{false};
      if (!free.empty() && !warned.exchange(true)) OPENMS_LOG_WARN << "[FragmentIndex] " << message << ": searching on the CPU." << std::endl;
      return -1;
    }

    /// The search stays on the CPU: the contexts of its devices go
    void giveBack(Internal::GPU::DeviceClaim& gpus)
    {
      for (const int device : gpus.giveBack())
      {
        OPENMS_LOG_DEBUG << "[FragmentIndex] The search stays on the CPU: GPU context of device " << device << " released." << std::endl;
      }
    }

    /// Where 'auto' goes on on the CPU after the device failed, 'always' is an error
    void failIfAlways(const Param& param, const std::string& what)
    {
      if (param.getValue("gpu") != "always") return;
      throw Exception::InvalidParameter(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION, "The GPU search failed, but 'gpu' is 'always'. "
                                        "Set it to 'auto' to go on on the CPU then: " + what);
    }

    /// GPUTestHooks_::free_peptides as bytes of free device memory (no limit by default)
    size_t testFreeMemory(const size_t free_peptides)
    {
      const size_t no_limit = std::numeric_limits<size_t>::max();
      return free_peptides == no_limit ? no_limit : Internal::GPU::PeptideCounter::requiredMemory(free_peptides, 0);
    }

    /// For the log: rounded to milliseconds
    double secondsSince(const std::chrono::steady_clock::time_point since)
    {
      return std::round(std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count() * 1000.0) / 1000.0;
    }
  }

  struct FragmentIndex::EarlyContext_
  {
    /// build()'s decision (leaveOutFragments_()): the thread may outlive the index
    struct Shared
    {
      enum Use { OPEN, NEEDED, NOT_NEEDED };
      std::mutex mutex;
      std::condition_variable changed;
      Use use = OPEN;
      bool finished = false; ///< the thread is about to end
    };
    std::shared_ptr<Shared> shared = std::make_shared<Shared>();
    std::thread thread;       ///< claims the devices, then waits for build(): gives them back if the search stays on the CPU

    /// From OPEN to @p use (false if decided otherwise before)
    bool decide(const Shared::Use use)
    {
      {
        const std::lock_guard<std::mutex> lock(shared->mutex);
        if (shared->use != Shared::OPEN) return shared->use == use;
        shared->use = use;
      }
      shared->changed.notify_all();
      return true;
    }

    /// The build needs the devices: waits for the thread (the first time), which waits for the driver up to a time limit (Internal::GPU::Devices)
    void need()
    {
      decide(Shared::NEEDED);
      if (!thread.joinable()) return;
      const auto begin = std::chrono::steady_clock::now();
      thread.join();
      OPENMS_LOG_DEBUG << "[FragmentIndex] The build needs the GPU: waited " << secondsSince(begin) << " s for the context thread." << std::endl;
    }

    /// The search stays on the CPU: the thread gives the devices back, and is not waited for. False after need(): there is no thread then
    bool giveUp() { return thread.joinable() && decide(Shared::NOT_NEEDED); }

    ~EarlyContext_()
    {
      if (!thread.joinable()) return;
      giveUp(); // (no build decided)
      // The thread ends at once unless it waits for the GPU driver: left to the end of the process then
      std::unique_lock<std::mutex> lock(shared->mutex);
      const bool ended = shared->changed.wait_for(lock, std::chrono::seconds(10), [this]() { return shared->finished; });
      lock.unlock();
      if (ended)
      {
        thread.join();
        return;
      }
      thread.detach();
      try { OPENMS_LOG_WARN << "[FragmentIndex] The GPU context thread did not end within 10 s (a hung driver?): left to the end of the process." << std::endl; }
      catch (...) {} // (a log line)
    }
  };

  void FragmentIndex::startGPUContext(const Param& params, const size_t one_part_by_total)
  {
    one_part_by_total_ = one_part_by_total;
    if (early_context_) return;
    setParameters(params);
    if (param_.getValue("gpu") == "off" || is_peptide_mass_mode_ || isOpenSearchMode_()) return;
    gpus_->limit(one_part_by_total > 0 ? gpusNeeded_()(one_part_by_total, gpuDevices_().mostMemory()) : std::numeric_limits<size_t>::max());
    auto early = std::make_shared<EarlyContext_>();
    try
    {
      early->thread = std::thread([shared = early->shared, gpus = gpus_]()
      {
        using Shared_ = EarlyContext_::Shared;
        Shared_& e = *shared;
        try
        {
          const auto begin = std::chrono::steady_clock::now();
          // A build that stays on the CPU within 50 ms (a small database, e.g. of the class tests) leaves the thread
          // without any GPU call, as without the thread; a build that needs the device waits at most 50 ms longer for it.
          // A search that stays on the CPU but decides later (e.g. a tryptic one of a whole proteome) still makes the
          // context, which the thread then gives up.
          std::unique_lock<std::mutex> lock(e.mutex);
          const bool cpu = e.changed.wait_for(lock, std::chrono::milliseconds(50), [&e]() { return e.use != Shared_::OPEN; })
                           && e.use == Shared_::NOT_NEEDED;
          lock.unlock();
          if (!cpu)
          {
            try
            {
              std::vector<size_t> free;
              const int device = gpus->choose(0, free, numSearchGPUs() > 1);
              OPENMS_LOG_DEBUG << "[FragmentIndex] GPU context thread done in " << secondsSince(begin) << " s: "
                              << (device >= 0 ? "device " + std::to_string(device) : std::string("no device")) << " of " << free.size() << "." << std::endl;
            }
            catch (const std::exception& error)
            {
              OPENMS_LOG_DEBUG << "[FragmentIndex] GPU context thread failed (the device is chosen where it is needed): " << error.what() << std::endl;
            }
            // build() decides whether the search needs the device (leaveOutFragments_()): if not, the context goes
            lock.lock();
            e.changed.wait(lock, [&e]() { return e.use != Shared_::OPEN; });
            const bool release = e.use == Shared_::NOT_NEEDED;
            lock.unlock();
            if (release) giveBack(*gpus);
          }
        }
        catch (...) {} // (a log line)
        {
          const std::lock_guard<std::mutex> lock(e.mutex);
          e.finished = true;
        }
        e.changed.notify_all();
      });
    }
    catch (const std::exception&)
    {
      return; // no thread: the device is chosen where it is needed
    }
    early_context_ = std::move(early);
  }

  std::function<size_t(size_t, size_t)> FragmentIndex::gpusNeeded_() const
  {
    if (!VerSEResources::indexOnGPU() || !unsuitedForGPUIndex_().empty()) return [](size_t, size_t) { return std::numeric_limits<size_t>::max(); };
    Size cores = SysInfo::getAvailablePhysicalCores();
#ifdef _OPENMP
    cores = std::min<Size>(cores, omp_get_max_threads());
#endif
    const std::pair<float, float> bounds = computeMassWindow_(1000.0f, getTolerances());
    const double window = (bounds.second - bounds.first) * (max_isotope_error_ - min_isotope_error_ + 1);
    return [cores, window](const size_t index, const size_t total) { return VerSEResources::gpusForCores(index, total, window, cores); };
  }

  std::function<bool(const VerSEResources::SearchSize&)> FragmentIndex::gpuHolds_(const VerSEResources::SearchSize& size, size_t* const by_total,
                                                                                  std::function<bool(const VerSEResources::SearchSize&)>* const index_fits) const
  {
    using SearchSize = VerSEResources::SearchSize;
    const std::string gpu = param_.getValue("gpu").toString();
    const bool open = isOpenSearchMode_();
    const size_t least = gpu == "auto" && !open && gpuTestHooks_().card_cores == 0 ? VerSEResources::gpuMinFragments(num_files_) : 0; // (a smaller part is searched on the CPU)
    if (gpu == "off" || is_peptide_mass_mode_ || size.fragments < least) return {};
    const auto holds = [open, least, bucketsize = size_t(4096)](const size_t memory)
    {
      return std::function<bool(const SearchSize&)>([=](const SearchSize& s)
      {
        // (as leaveOutFragments_(), which is asked before the repeats of the peptides are removed)
        const size_t required = open ? Internal::GPU::FragmentCounter::requiredMemory(s.fragments, s.fragments / bucketsize + 1, s.peptides)
                                     : Internal::GPU::PeptideCounter::requiredMemory(s.peptides + s.repeats, s.residues);
        return s.fragments >= least && required <= memory && s.residues < std::numeric_limits<uint32_t>::max() - 16;
      });
    };
    const GPUTestHooks_& hooks = gpuTestHooks_();
    // The fragment index: within the memory of the device (CUDA), or by whom Metal builds it, whose main memory holds it
    // (VerSEResources::databaseParts()): by the CPU, it took three times the CPU time and was no faster than two parts
    const auto holds_index = [](const size_t memory)
    {
      return std::function<bool(const SearchSize&)>([memory](const SearchSize& s)
      {
        if (!VerSEResources::GPU_SHARES_MEMORY) return VerSEResources::deviceIndexBuildMemory(s) + VerSEResources::GPU_INDEX_KEEP_FREE <= memory;
        return !VerSEResources::indexOnGPU() || Internal::GPU::MetalPlan::gpuBuilds(s.peptides);
      });
    };
    if (!open && by_total != nullptr)
    {
      // A closed search that needs at most a quarter of the largest device is decided by the total memory. The free memory
      // can only be asked with a CUDA context, which takes 0.15 to 1 s to create and which everything would wait for
      // here: the context thread (startGPUContext()) creates it next to the preparation of the database instead, and
      // leaveOutFragments_() checks the free memory then. If other processes hold so much of the device that this
      // does not fit, it throws GPUMemoryTaken, and the caller asks again without by_total. With its fragment index, if the
      // parts are to have one, it needs at most three quarters.
      const size_t counted_on = index_fits != nullptr && !VerSEResources::GPU_SHARES_MEMORY ? VerSEResources::deviceIndexBuildMemory(size) + VerSEResources::GPU_INDEX_KEEP_FREE
                                                                                             : Internal::GPU::PeptideCounter::requiredMemory(size.peptides + size.repeats, size.residues);
      const auto by_total_holds = [=, for_index = index_fits != nullptr](const size_t memory) { return holds(memory / 4)(size) && (!for_index || holds_index(memory / 4 * 3)(size)); };
      const auto needed = [=, gpus = gpusNeeded_()](const size_t memory) { return by_total_holds(memory) ? gpus(counted_on, memory) : std::numeric_limits<size_t>::max(); };
      const size_t total = hooks.total_memory != std::numeric_limits<size_t>::max() ? hooks.total_memory : gpuDevices_().mostMemory(needed);
      if (by_total_holds(total))
      {
        if (index_fits != nullptr) *index_fits = holds_index(total / 4 * 3);
        OPENMS_LOG_DEBUG << "[FragmentIndex] The search fits a quarter of the GPU's " << (total >> 20) << " MiB: its parts are decided without a GPU context." << std::endl;
        // (what this counts on, for leaveOutFragments_())
        *by_total = counted_on;
        return holds(total / 4);
      }
    }
    std::vector<size_t> free;
    const int device = open && numSearchGPUs() > 1 ? gpus_->chooseAhead(free, Internal::GPU::openSearchClaim(num_files_, numSearchGPUs(), gpuDevices_().mostMemory()))
                                                   : gpus_->choose(0, free, numSearchGPUs() > 1);
    if (device < 0 || (open && !Internal::GPU::FragmentCounter::countsOn(device))) return {};
    const size_t memory = std::min(free[device], testFreeMemory(hooks.free_peptides));
    if (index_fits != nullptr) *index_fits = holds_index(memory);
    if (open || num_files_ < 2) return holds(memory);
    // The estimate of a whole database can be 3 % too small, for which the build would find too little memory. (databaseParts() adds more to
    // the parts, and a single file reaches fewer peptides.)
    return [fits = holds(memory), whole = size](SearchSize s)
    {
      if (s.peptides == whole.peptides) s.repeats += (whole.peptides + whole.repeats) / 32;
      return fits(s);
    };
  }

  bool FragmentIndex::coresPay(const VerSEResources::SearchSize& part, const Size threads) const
  {
    VerSEResources::Platform platform = VerSEResources::HERE;
    const Size card_cores = gpuTestHooks_().card_cores;
    if (card_cores > 0) platform.gpu_shares_memory = false;
    const Size cores = std::min<Size>(threads, card_cores > 0 ? card_cores : SysInfo::getAvailablePhysicalCores());
    std::vector<size_t> free;
    const int device = gpus_->choose(0, free, numSearchGPUs() > 1);
    return device >= 0 && VerSEResources::coresPay(part, free[device], gpuDevices_().totalMemory(device), cores, num_files_, platform);
  }

  std::string FragmentIndex::unsuitedForGPUIndex_() const
  {
    using namespace Internal::GPU;
    std::ostringstream why;
    if (add_c_ions_ || add_z_ions_ || add_zp1_ions_) why << "c, z or z+1 ions"; // (an index on the device holds one set of ion series)
    else if (electron_ions_) why << "ions of electron-activated spectra";
    else if (!(fragment_min_mz_ >= 1.0f && fragment_max_mz_ >= fragment_min_mz_))
    {
      why << "fragment m/z range " << fragment_min_mz_ << " to " << fragment_max_mz_ << " (the index needs 1 <= min_mz <= max_mz)";
    }
    // An entry's 6-bit bin within its group names the bin only among fewer than 64
    else if (!indexTakesWindows(fragment_mz_tolerance_, fragment_mz_tolerance_unit_ppm_, fragment_min_mz_))
    {
      why << "fragment:mass_tolerance " << fragment_mz_tolerance_ << (fragment_mz_tolerance_unit_ppm_ ? " ppm" : " Da") << ": a window can span 64 m/z bins (at most "
          << MAX_WINDOW_BINS / (2.0 * 1e-6 * 32768.0) << " ppm or " << MAX_WINDOW_BINS / 2 * std::ldexp(1.0, std::ilogb(fragment_min_mz_) - 14) << " Da)";
    }
    return why.str();
  }

  bool FragmentIndex::leaveOutFragments_(const size_t num_fragments, const size_t num_peptides, const size_t one_part_by_total, bool* const later)
  {
    const std::string gpu = param_.getValue("gpu").toString();
    const auto on_cpu = [this](const std::string& why) { plan_ = "on the CPU (" + why + ")."; };
    // gpu 'auto': a closed search from an upper bound of its fragments, which counts (length - 1) ions per series and
    // peptide, more than an index holds. The number of spectra is not asked, only that of the files: a single one gains nothing.
    const size_t least = VerSEResources::gpuMinFragments(num_files_);
    const bool too_few = gpu == "auto" && !is_peptide_mass_mode_ && !isOpenSearchMode_() && num_fragments < least
                         && !gpuTestHooks_().small_auto;
    size_t num_residues = 0;
    for (const uint32_t length : protein_lengths_) num_residues += length;
    // Decided before the context thread is waited for: a search that stays on the CPU makes no GPU call of its own
    if (cpu_index_ || gpu == "off" || is_peptide_mass_mode_ || isOpenSearchMode_() || num_fragments == 0 || too_few
        || num_peptides >= std::numeric_limits<uint32_t>::max() || num_residues >= std::numeric_limits<uint32_t>::max() - 16)
    {
      if (num_fragments > 0 && !isOpenSearchMode_()) failIfAlways(param_, "more peptides or residues than the device can index");
      const bool open = gpu != "off" && isOpenSearchMode_(); // (planOpenSearch_() or the first query takes the device)
      if (open) plan_ = "on the GPU, if its free memory holds the index (an open search).";
      else on_cpu(cpu_index_ ? "the GPU failed" : gpu == "off" ? "'gpu' is 'off'" : num_fragments == 0 ? "no fragments"
                  : too_few ? "at most " + std::to_string(num_fragments) + " fragments: 'gpu' 'auto' takes a GPU from " + std::to_string(least) + " on for " + std::to_string(num_files_) + " file(s)"
                  : "more peptides or residues than a GPU can index");
      if (!(early_context_ && early_context_->giveUp()) && (gpu == "off" || !(open || keep_gpus_))) giveBack(*gpus_);
      return false;
    }
    if (later != nullptr)
    {
      *later = true;
      return true;
    }
    const size_t required = Internal::GPU::PeptideCounter::requiredMemory(num_peptides, num_residues);
    if (early_context_) early_context_->need(); // (the devices that it claimed)
    std::vector<size_t> free;
    const int device = gpus_->choose(required, free, numSearchGPUs() > 1);
    if (device >= 0) free[device] = std::min(free[device], testFreeMemory(gpuTestHooks_().free_peptides));
    const bool fits = device >= 0 && free[device] >= std::max(required, one_part_by_total);
    const bool hangs = device < 0 && gpuDevices_().allHang();
    if (hangs) failIfAlways(param_, "its driver does not answer");
    if (!fits) giveBack(*gpus_);
    if (!fits && (one_part_by_total > 0 || (replan_ && gpu == "auto" && (!free.empty() || hangs) && !hostHolds_(num_fragments))))
    {
      // The one part was decided from the total memory of the device (databaseParts()), with its fragment index if the search is
      // to have one: with its free memory the parts are others, so nothing is indexed here, neither on the CPU ('auto') nor is
      // 'always' an error yet. The same where the free memory has changed since, and the host does not hold what the plan had for
      // the device.
      throw GPUMemoryTaken(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION, "The free memory of the GPU does not hold the index ("
                           + std::to_string(std::max(required, one_part_by_total) >> 20) + " MiB): the parts of the database are decided again.", hangs);
    }
    on_cpu(hangs ? std::string("the GPU driver does not answer") : free.empty() ? std::string("no ") + GPU_BACKEND + " device" : "no GPU has the " + std::to_string(required >> 20) + " MiB of free memory that the search needs");
    return takeGPU(gpu, required, fits ? device : -1, free) >= 0;
  }

  Size FragmentIndex::hostFragmentsBeside() const
  {
    if (!without_fragments_ || !gpu_index_ || gpu_index_->devices.empty() || param_.getValue("gpu") != "auto" || abandon_host_.on) return 0;
    const std::lock_guard<std::mutex> lock(gpu_index_->slots.m);
    const auto holds_index = [](const auto& d) { return d->counter && d->counter->indexedFragments() > 0; };
    return std::any_of(gpu_index_->devices.begin(), gpu_index_->devices.end(), holds_index) ? 0 : fragment_bound_;
  }

  void FragmentIndex::hostBuildEnded_(const bool ready)
  {
    {
      const std::lock_guard<std::mutex> lock(gpu_index_->slots.m);
      (ready ? host_ready_ : host_begun_).on = ready;
    }
    // (the queries that wait for the device: their cores search from here on; those that lost it: replaceLostGPU_())
    gpu_index_->slots.changed.notify_all();
  }

  bool FragmentIndex::searchesOnGPU() const
  {
    if (!without_fragments_)
    {
      return isOpenSearchMode_() && !is_peptide_mass_mode_ && param_.getValue("gpu") != "off" && !open_search_on_cpu_.on;
    }
    return gpu_index_ && (!host_ready_.on || gpu_index_->anyDevice()); // (without either, querySpectraOnGPU() sees to the host index)
  }

  void FragmentIndex::planOpenSearch_()
  {
    // ('always': an error at the first query, which sets the device up)
    if (!isOpenSearchMode_() || is_peptide_mass_mode_ || param_.getValue("gpu") != "auto" || fi_fragments_.empty()) return;
    using Internal::GPU::FragmentCounter;
    const size_t required = FragmentCounter::requiredMemory(fi_fragments_.size(), bucket_min_mz_.size(), fi_peptides_.size());
    std::vector<size_t> free;
    const int device = takeGPU("auto", required, gpus_->choose(required, free, numSearchGPUs() > 1), free);
    // (Metal: the main memory holds the index a second time, beside that of the CPU)
    const size_t memory = VerSEResources::GPU_SHARES_MEMORY ? VerSEResources::availableMemory() : 0;
    const bool held = memory == 0 || required <= memory - VerSEResources::reserve(memory);
    if (device >= 0 && held && FragmentCounter::countsOn(device)) return;
    open_search_on_cpu_.on = true;
    giveBack(*gpus_);
    const std::string needs = " the " + std::to_string(required >> 20) + " MiB of free memory that the index of the open search needs";
    plan_ = "on the CPU (" + (free.empty() ? std::string("no ") + GPU_BACKEND + " device" : device < 0 ? "no GPU has" + needs
                              : !held ? "the main memory does not have" + needs + " on the GPU" : "the GPU has too little shared memory for open searches") + ").";
  }

  /// The peptides as the devices take them beside fi_peptides_: the residues of the proteins (each at protein_start) and the masses
  struct FragmentIndex::DevicePeptides_
  {
    Internal::GPU::PeptideModel model;
    Internal::GPU::ResidueWeights weights;
    std::vector<char> residues;
    std::vector<uint32_t> protein_start;
  };

  std::unique_ptr<FragmentIndex::DevicePeptides_> FragmentIndex::devicePeptides_(std::span<const FASTAFile::FASTAEntry> fasta_entries) const
  {
    using namespace Internal::GPU;
    auto of = std::make_unique<DevicePeptides_>();
    PeptideModel& m = of->model;
    std::copy(residue_mass_table_.begin(), residue_mass_table_.end(), m.residue_mass);
    std::copy_n(fixed_mod_deltas_.begin(), 128, m.fixed_delta);
    m.fixed_nterm = fixed_nterm_delta_;
    m.fixed_cterm = fixed_cterm_delta_;
    m.proton = Constants::PROTON_MASS_U;
    m.clip_nterm_methionine = clip_nterm_methionine_;
    m.min_ion_index = static_cast<uint32_t>(min_ion_index_);
    m.min_mz = fragment_min_mz_;
    m.max_mz = fragment_max_mz_;
    ResidueWeights& weights = of->weights; // (what reconstructModifiedResidues() gives the scoring; NaN where it fails)
    const double unknown = std::numeric_limits<double>::quiet_NaN();
    std::fill(std::begin(weights.residue), std::end(weights.residue), unknown);
    std::fill(std::begin(weights.modification), std::end(weights.modification), unknown);
    for (char aa = 'A'; aa <= 'Z'; ++aa)
    {
      const size_t i = static_cast<unsigned char>(aa);
      const Residue* residue = fixed_mod_ptrs_[i] != nullptr ? fixed_mod_residues_[i] : ResidueDB::getInstance()->getResidue(aa);
      if (residue != nullptr) weights.residue[i] = residue->getMonoWeight(Residue::Internal);
    }
    weights.n_term = fixed_nterm_mod_ptr_ != nullptr ? fixed_nterm_mod_ptr_->getDiffMonoMass() : 0.0;
    weights.c_term = fixed_cterm_mod_ptr_ != nullptr ? fixed_cterm_mod_ptr_->getDiffMonoMass() : 0.0;
    static_assert(std::extent_v<decltype(ResidueWeights::modification)> == PeptideModel::MAX_MODIFICATIONS);
    uint32_t n = 0;
    const auto add_offset = [&n](double* offsets, bool add, double offset) { if (add) offsets[n++] = offset; };
    add_offset(m.prefix_offsets, add_b_ions_, ion_offsets_.b_offset);
    add_offset(m.prefix_offsets, add_a_ions_, ion_offsets_.a_offset);
    add_offset(m.prefix_offsets, add_c_ions_, ion_offsets_.c_offset);
    m.num_prefix = n;
    add_offset(m.prefix_offsets, electron_ions_ && !add_c_ions_, ion_offsets_.c_offset);
    m.num_prefix_electron = n;
    n = 0;
    add_offset(m.suffix_offsets, add_y_ions_, ion_offsets_.y_offset);
    add_offset(m.suffix_offsets, add_x_ions_, ion_offsets_.x_offset);
    add_offset(m.suffix_offsets, add_z_ions_, ion_offsets_.z_offset);
    add_offset(m.suffix_offsets, add_zp1_ions_, ion_offsets_.zp1_offset);
    m.num_suffix = n;
    add_offset(m.suffix_offsets, electron_ions_ && !add_zp1_ions_, ion_offsets_.zp1_offset);
    m.num_suffix_electron = n;
    // the modifications that buildModSlots_() gives slots, in its order
    n = 0;
    const auto add_modification = [&](const VarModEntry& entry, PeptideModel::Site site)
    {
      if (n == PeptideModel::MAX_MODIFICATIONS) throw std::runtime_error("too many variable modifications");
      if (site != PeptideModel::ANYWHERE) weights.modification[n] = entry.mod_ptr->getDiffMonoMass();
      else if (entry.residue != nullptr) weights.modification[n] = entry.residue->getMonoWeight(Residue::Internal);
      m.modifications[n++] = {entry.delta_mass, site};
    };
    for (size_t aa = 0; aa < 128; ++aa)
    {
      m.residue_mods[aa] = n;
      for (const VarModEntry& entry : variable_mod_table_[aa])
      {
        switch (entry.term_spec)
        {
          case ResidueModification::ANYWHERE: if (fixed_mod_ptrs_[aa] == nullptr) add_modification(entry, PeptideModel::ANYWHERE); break;
          case ResidueModification::N_TERM: if (fixed_nterm_mod_ptr_ == nullptr) add_modification(entry, PeptideModel::N_TERM); break;
          case ResidueModification::PROTEIN_N_TERM: if (fixed_nterm_mod_ptr_ == nullptr) add_modification(entry, PeptideModel::PROTEIN_N_TERM); break;
          case ResidueModification::C_TERM: if (fixed_cterm_mod_ptr_ == nullptr) add_modification(entry, PeptideModel::C_TERM); break;
          case ResidueModification::PROTEIN_C_TERM: if (fixed_cterm_mod_ptr_ == nullptr) add_modification(entry, PeptideModel::PROTEIN_C_TERM); break;
          default: break;
        }
      }
    }
    m.residue_mods[128] = n;
    m.nterm_mods = n;
    for (const VarModEntry& entry : variable_nterm_mods_)
    {
      add_modification(entry, entry.term_spec == ResidueModification::PROTEIN_N_TERM ? PeptideModel::PROTEIN_N_TERM : PeptideModel::N_TERM);
    }
    m.cterm_mods = n;
    for (const VarModEntry& entry : variable_cterm_mods_)
    {
      add_modification(entry, entry.term_spec == ResidueModification::PROTEIN_C_TERM ? PeptideModel::PROTEIN_C_TERM : PeptideModel::C_TERM);
    }
    m.end_mods = n;

    std::vector<uint32_t>& protein_start = of->protein_start;
    protein_start.assign(fasta_entries.size() + 1, 0);
    for (size_t p = 0; p < fasta_entries.size(); ++p) protein_start[p + 1] = protein_start[p] + static_cast<uint32_t>(fasta_entries[p].sequence.size());
    std::vector<char>& residues = of->residues;
    residues.resize(protein_start.back());
#pragma omp parallel for schedule(static)
    for (SignedSize p = 0; p < (SignedSize)fasta_entries.size(); ++p)
    {
      std::copy(fasta_entries[p].sequence.begin(), fasta_entries[p].sequence.end(), residues.begin() + protein_start[p]);
    }
    return of;
  }

  bool FragmentIndex::hostHolds_(const size_t num_fragments)
  {
    const size_t memory = VerSEResources::availableMemory();
    return !gpuTestHooks_().no_host_index && (memory == 0 || VerSEResources::hostIndexFits(num_fragments, 0, 0, memory));
  }

  void FragmentIndex::replaceLostGPU_(std::span<const FASTAFile::FASTAEntry> fasta_entries)
  {
    if (gpu_index_->anyDevice()) return;
    failIfAlways(param_, "the device was given up");
    {
      std::unique_lock<std::mutex> lock(gpu_index_->slots.m);
      // (a build that has begun: beside the device, or by another query that lost it)
      gpu_index_->slots.changed.wait(lock, [this]() { return host_ready_.on || !host_begun_.on.exchange(true); });
      if (host_ready_.on) return;
    }
    buildHostIndex_(fasta_entries, hostHolds_, false);
    if (host_ready_.on) return;
    if (replan_)
    {
      throw GPUMemoryTaken(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION, "The GPU was given up, and the memory does not hold the fragment index "
                           "on the CPU: the parts of the database are decided again, for the CPU.", true);
    }
    OPENMS_LOG_WARN << "[FragmentIndex] The memory does not hold the fragment index: searching on the CPU without one, which is slow "
                       "(avoid it with 'gpu' = 'off')." << std::endl;
  }

  std::string FragmentIndex::setUpWithoutFragments_(std::span<const FASTAFile::FASTAEntry> fasta_entries, const PeptidesToCome_& peptides)
  {
    using namespace Internal::GPU;
    // (the device reads the entries as they are: DeviceLayouts.h has the offsets on its side)
    static_assert(sizeof(FragmentIndex::Peptide) == 16 && offsetof(FragmentIndex::Peptide, protein_idx) == 0 && offsetof(FragmentIndex::Peptide, mod_bitmask_) == 4
                  && offsetof(FragmentIndex::Peptide, sequence_) == 8 && offsetof(FragmentIndex::Peptide::Span, second) == 2 && offsetof(FragmentIndex::Peptide, precursor_mz_) == 12);
    std::string error;
    {
      gpu_index_ = std::make_shared<GPUIndex_>();
      try
      {
        const std::unique_ptr<DevicePeptides_> on_device = devicePeptides_(fasta_entries);
        const PeptideModel& m = on_device->model;
        const std::vector<char>& residues = on_device->residues;
        const std::vector<uint32_t>& protein_start = on_device->protein_start;
        const ResidueWeights& weights = on_device->weights;
        gpu_index_->max_fragments = peptides.longest * (m.num_prefix_electron + m.num_suffix_electron);
        // A fragment index on the device holds one set of ion series
        const GPUTestHooks_& hooks = gpuTestHooks_();
        IndexRequest request;
        request.build = hooks.device_index == 0 ? IndexRequest::NONE
                        : hooks.device_index == 1 || (hooks.device_index != 2 && VerSEResources::indexOnGPU()) ? IndexRequest::DEVICE : IndexRequest::HOST;
        request.top_n = static_cast<uint32_t>(max_processed_hits_);
        int max_threads = 1;
#ifdef _OPENMP
        max_threads = omp_get_max_threads();
#endif
        request.threads = static_cast<uint32_t>(max_threads);
        request.keep_free = hooks.index_keep_free > 0 ? hooks.index_keep_free : VerSEResources::GPU_INDEX_KEEP_FREE;
        request.made = peptides.made;
        request.most_fragments = peptides.bonds * (m.num_prefix_electron + m.num_suffix_electron);
        request.unsuited = unsuitedForGPUIndex_();
        request.fault = hooks.index_fault;
        request.streamed = hooks.index_streamed;
        // The device with the most free memory now: since build() found one with enough (leaveOutFragments_()), another
        // process may have taken some of it
        std::vector<size_t> free;
        const int num_devices = int(std::min<size_t>(numSearchGPUs(), gpus_->limit()));
        const int device = gpus_->choose(0, free, num_devices > 1);
        if (device < 0) throw std::runtime_error(std::string("no ") + GPU_BACKEND + " device");
        OPENMS_LOG_DEBUG << "[FragmentIndex] GPU search without fragments on " << GPU_BACKEND << " device " << device << " ("
                         << (free[device] >> 20) << " MiB free), fragment index " << (request.build == IndexRequest::NONE ? "none" : !request.unsuited.empty() ? "unsuited (" + request.unsuited + ")"
                                                     : request.build == IndexRequest::DEVICE ? "built on the GPU" : "built on the CPU") << "." << std::endl;
        if (metal_limits != hooks.metal_limits) metal_limits = hooks.metal_limits;
        const auto set_up = [&](const int number)
        {
          if (hooks.setup_fault) throw std::runtime_error("failure injected (test)");
          auto d = std::make_unique<GPUIndex_::Device>();
          d->number = number;
          d->use = gpus_->use(number);
          d->counter = std::make_unique<PeptideCounter>(hooks.gpus == nullptr ? number : 0, reinterpret_cast<const Internal::GPU::Peptide*>(fi_peptides_.data()),
                                                        peptides.number, residues, protein_start, m, weights, request);
          return d;
        };
        // The other devices meanwhile, those that nobody else uses
        std::vector<std::pair<int, std::future<std::unique_ptr<GPUIndex_::Device>>>> others; // (its end waits for them)
        const size_t required = PeptideCounter::requiredMemory(peptides.number, residues.size());
        const int share = std::max(1, max_threads / std::max(1, num_devices)); // (the threads of each set-up: together those of the search)
        for (const int i : hooks.devices > 0 ? std::vector<int>(hooks.devices - 1, device) /* (test: more counters on one device) */ : gpus_->others(device, required))
        {
          others.emplace_back(i, std::async(std::launch::async, [&, i, share]()
          {
#ifdef _OPENMP
            if (!SysInfo::ompThreadCountIsGlobal()) omp_set_num_threads(share); // (a new thread has all cores otherwise)
#endif
            return set_up(i);
          }));
        }
        try { gpu_index_->devices.push_back(set_up(device)); }
        catch (...)
        {
          gpus_->lose(device);
          throw;
        }
        const PeptideCounter& counter = *gpu_index_->devices[0]->counter;
        const std::string state = counter.indexState();
        const size_t indexed = counter.indexedFragments();
        plan_ = std::string("on the GPU (") + GPU_BACKEND + " device " + std::to_string(device) + ")"
                + (indexed > 0 ? ", with a fragment index of " + std::to_string(indexed) + " fragments there." : state.empty() ? ". It builds no fragment index." : ". " + state);
        if (indexed > 0) { OPENMS_LOG_DEBUG << "[FragmentIndex] " << state << std::endl; }
        gpu_index_->max_windows = counter.maxWindows();
        for (auto& [number, other] : others)
        try
        {
          std::unique_ptr<GPUIndex_::Device> d = other.get();
          // (one with a much smaller part of the index would hold up the batches of the others)
          if (d->counter->indexedFragments() < counter.indexedFragments() / 10 * 9) continue;
          gpu_index_->max_windows = std::min(gpu_index_->max_windows, d->counter->maxWindows());
          plan_ += " Device " + std::to_string(d->number) + " searches as well.";
          gpu_index_->devices.push_back(std::move(d));
        }
        catch (const std::exception& e)
        {
          gpus_->lose(number);
          OPENMS_LOG_WARN << "[FragmentIndex] Another GPU device is not used: " << e.what() << std::endl;
        }
        if (num_devices < numSearchGPUs()) plan_ += " More devices would wait for the " + std::to_string(max_threads) + " threads.";
      }
      catch (const std::exception& e)
      {
        if (param_.getValue("gpu") == "always")
        {
          gpu_index_.reset();
          giveBack(*gpus_);
          throw Exception::InvalidParameter(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION, std::string("The GPU search is not available, "
                                            "but 'gpu' is 'always'. Set it to 'auto' to search on the CPU then: ") + e.what());
        }
        error = e.what();
      }
    }
    return error;
  }

  bool FragmentIndex::setUpDeviceInBuild_(std::span<const FASTAFile::FASTAEntry> fasta_entries, const size_t num_fragments, const PeptidesToCome_& peptides)
  {
    // A device that fails now (e.g. its memory taken since leaveOutFragments_()) is noticed before the files are searched
    // (one that fails later: replaceLostGPU_()).
    const std::string error = setUpWithoutFragments_(fasta_entries, peptides);
    if (error.empty()) return true;
    // the host index of so many fragments may not fit the memory: the caller plans again, or it is searched without on the CPU.
    // So does the caller that split the database for the device: the cores search the whole, or fewer parts, faster.
    const bool held = hostHolds_(num_fragments);
    if (!held || replan_parts_)
    {
      giveBack(*gpus_); // (no query uses them any more: gpu_index_ has none. A rebuild tries a device again)
      if (replan_)
      {
        throw GPUMemoryTaken(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION, std::string("GPU search not available")
                             + (held ? "" : ", and the memory does not hold the fragment index on the CPU")
                             + ": the parts of the database are decided again, for the CPU: " + error, true);
      }
      OPENMS_LOG_WARN << "[FragmentIndex] GPU search not available, searching on the CPU without a fragment index, which is slow "
                         "(avoid it with 'gpu' = 'off'): " << error << std::endl;
      plan_ = "on the CPU without a fragment index, which the memory does not hold (the GPU failed).";
      return true;
    }
    OPENMS_LOG_WARN << "[FragmentIndex] GPU search not available, indexing the fragments on the CPU: " << error << std::endl;
    gpu_index_.reset();
    giveBack(*gpus_);
    return false;
  }

  Size FragmentIndex::querySpectraWithoutFragmentsOnGPU_(const MSExperiment& spectra, const std::vector<char>& with_electron_ions,
                                                         std::vector<SpectrumMatchesTopN>& sms, std::vector<char>& done,
                                                         const std::function<void(Size, Size)>& batch_done, CandidateScoring* scoring,
                                                         const Tolerances& tolerances, Shared* shared, Size* empty_on_host)
  {
    using namespace Internal::GPU;
    // The spectra stream to the devices in batches: the queries and windows of one are made and staged while the devices
    // count those before, of this query and of others. Each batch goes to the device that has the most room.
    GPUIndex_& gpu = *gpu_index_;
    if (gpu.devices.empty()) return 0;
    const auto given_up = [this](const int device, const std::string& why, const bool others)
    {
      gpus_->lose(device); // (the next part of the database leaves it out as well)
      OPENMS_LOG_WARN << "[FragmentIndex] GPU device " << device << " failed" << why << ", searching "
                      << "on the " << (others ? "others" : "CPU") << " from here on." << std::endl;
    };
    const auto give_up = [&](GPUIndex_::Device& device, const std::string& why)
    {
      bool others = false;
      if (gpu.giveUp(device, others)) given_up(device.number, why, others);
    };
    // What the devices are set up for when a batch of this query takes a slot of theirs (Slots::take(), which gives up
    // a device that cannot be set up; failed: for the warning, once the slots are not locked)
    std::vector<std::pair<int, std::string>> failed;
    const bool suits_index = indexTakesWindows(tolerances.fragment, fragment_mz_tolerance_unit_ppm_, fragment_min_mz_); // (this query's)
    const GPUIndex_::Slots::Use use {fi_peptides_.data(), suits_index};
    const auto set_up = [&](GPUIndex_::Device& d)
    {
      try
      {
        // (copies of this index share the devices, each with its peptides: a drop of the index uploads those of the one
        // that queries, which outlives the query)
        d.counter->setPeptides(reinterpret_cast<const Internal::GPU::Peptide*>(fi_peptides_.data()), fi_peptides_.size());
        d.counter->setTolerance(tolerances.fragment, fragment_mz_tolerance_unit_ppm_);
        return true;
      }
      catch (const std::exception& e) { failed.emplace_back(d.number, e.what()); }
      return false;
    };

    struct QueryOrigin { uint16_t charge; int16_t isotope_error; };
    struct alignas(128) Part // of the spectra of a thread: their queries and windows one after the other
    {
      std::vector<PeptideCounter::ElectronQuery> queries; ///< window_begin and window_end from the first window of the spectrum on
      std::vector<QueryOrigin> origins;
      std::vector<float> masses; ///< (PeptideCounter::Staged)
    };
    struct Prepared // where those of a spectrum are
    {
      uint32_t part = 0;
      uint32_t num_queries = 0;
      size_t query = 0, window = 0, num_windows = 0;
    };
    enum class Fault { none, upload, launch, finish }; // (GPUTestHooks_::batch_fault_every, below)
    const Size num_spectra = spectra.size();
    const size_t few = PeptideCounter::MAX_COUNT / std::max<size_t>(gpu.max_fragments, 1); // windows, too few to pass MAX_COUNT
    std::vector<Prepared> prepared(num_spectra);
    std::vector<Part> parts(1);
    std::mutex error_mutex; // the first exception of a loop below (not an omp critical, which all queries of the process would share)
    // The OpenMP threads of the three loops of a batch. They are short: few threads (one file with calibration at 64
    // threads: 0.03 instead of 0.07 s for that query). Shared, this thread searches and scores between them with all its
    // threads, and a team that changes its size from loop to loop costs more than it saves (90 files: 23.5 to 25.4 instead
    // of 21.2 to 22.1 s).
    const auto loop_threads = [&]()
    {
#ifdef _OPENMP
      const int all = omp_get_max_threads();
      return shared != nullptr ? all : VerSEResources::feederThreads(all);
#else
      return 1;
#endif
    };
    Size handled = 0;
    // The queries and windows of the spectra from @p first up to @p last, in place of those made before
    const auto make_queries = [&](const Size first, const Size last)
    {
#ifdef _OPENMP
      parts.resize(std::max<Size>(parts.size(), omp_get_max_threads())); // (batch_done(0, 0) may have raised the number)
#endif
      for (Part& p : parts)
      {
        p.queries.clear();
        p.origins.clear();
        p.masses.clear();
      }
      std::exception_ptr prepare_error; // (an exception must not leave the OpenMP region)
      std::atomic<bool> prepare_failed {false}; // (the buffers of the thread are not consistent then: nothing more is added to them)
      Size without_candidates = 0;
      // The values querySpectrum(), searchDifferentPrecursorRanges() and queryPeaks() compute
      [[maybe_unused]] const int team = loop_threads(); // (MSVC does not capture what only a directive names)
#pragma omp parallel for schedule(dynamic, 16) reduction(+ : without_candidates) num_threads(team)
      for (SignedSize scan = first; scan < (SignedSize)last; ++scan)
      try
      {
        if (prepare_failed || (shared != nullptr && shared->taken[scan] != Shared::DEVICE)) continue; // (not of this batch: no queries)
        Prepared& at = prepared[scan];
#ifdef _OPENMP
        at.part = static_cast<uint32_t>(omp_get_thread_num());
#endif
        Part& p = parts[at.part];
        at.query = p.queries.size();
        at.window = p.masses.size();
        const MSSpectrum& spectrum = spectra[scan];
        if (spectrum.empty() || spectrum.getMSLevel() != 2 || spectrum.getPrecursors().size() != 1) continue;
        const Precursor& precursor = spectrum.getPrecursors()[0];
        thread_local std::vector<uint16_t> charges;
        precursorCharges(precursor, min_precursor_charge_, max_precursor_charge_, charges, search_outside_charges_);
        if (charges.empty()) continue;
        // The windows of every fragment charge once: a query at precursor charge z has those of the first min(z, max_fragment_charge_)
        // series. Windows that cannot hold a fragment the device counts, a float m/z in [fragment_min_mz_, fragment_max_mz_]
        // (generateFragmentsForSeries_(), at the fragment charge 1 of the adjusted masses), are left out.
        const uint32_t most_charges = std::min(*std::max_element(charges.begin(), charges.end()), max_fragment_charge_);
        const size_t most_overlap = appendWindows(spectrum, most_charges, tolerances.fragment, fragment_mz_tolerance_unit_ppm_,
                                                  fragment_min_mz_, fragment_max_mz_, few, p.masses);
        const size_t most_windows = p.masses.size() - at.window - most_charges;
        for (const uint16_t charge : charges)
        {
          const uint32_t series = std::min(charge, max_fragment_charge_);
          const float mass = (float)precursor.getMZ() * charge - ((charge - 1) * Constants::PROTON_MASS_U);
          for (int isotope_error = min_isotope_error_; isotope_error <= max_isotope_error_; ++isotope_error)
          {
            const float shifted_mass = mass + static_cast<float>(isotope_error) * static_cast<float>(Constants::C13C12_MASSDIFF_U);
            const auto range = getPeptidesInMassWindow(shifted_mass, computeMassWindow_(shifted_mass, tolerances));
            PeptideCounter::ElectronQuery query;
            query.first = static_cast<uint32_t>(range.first);
            query.last = static_cast<uint32_t>(std::max(range.first, range.second));
            query.window_begin = most_charges;
            query.window_end = most_charges + (series == 0 ? 0 : std::bit_cast<uint32_t>(p.masses[at.window + most_charges - series]));
            query.electron = with_electron_ions[scan] ? 1 : 0;
            query.series = series;
            query.sorted = 0;
            p.queries.push_back(query);
            p.origins.push_back({charge, static_cast<int16_t>(isotope_error)});
          }
        }
        // the match count of a peptide and the number of windows must fit the 16 bits of the device (else: the CPU)
        if (!Internal::GPU::deviceCounts(most_overlap, gpu.max_fragments, most_windows, gpu.max_windows))
        {
          p.queries.resize(at.query);
          p.origins.resize(at.query);
          p.masses.resize(at.window);
        }
        // A spectrum without a peptide in any precursor window (in a part of a database by peptide mass: most) has no candidates:
        // nothing of it goes to the device (one without queries here is left to the CPU)
        if (shared == nullptr && p.queries.size() > at.query && std::all_of(p.queries.begin() + at.query, p.queries.end(), [](const auto& q) { return q.first >= q.last; }))
        {
          p.queries.resize(at.query);
          p.origins.resize(at.query);
          p.masses.resize(at.window);
          without_candidates += done[scan] == 0; // (not again, where the batch before ended ahead of it)
          done[scan] = 1;
        }
        at.num_queries = static_cast<uint32_t>(p.queries.size() - at.query);
        at.num_windows = p.masses.size() - at.window;
      }
      catch (...)
      {
        prepare_failed = true;
        const std::lock_guard<std::mutex> lock(error_mutex);
        if (!prepare_error) prepare_error = std::current_exception();
      }
      if (prepare_error) std::rethrow_exception(prepare_error);
      handled += without_candidates;
      if (empty_on_host != nullptr) *empty_on_host += without_candidates;
      if (size_t* const most = gpuTestHooks_().prepared)
      {
        size_t bytes = 0;
        for (const Part& p : parts) bytes += p.queries.size() * sizeof(PeptideCounter::ElectronQuery) + p.masses.size() * sizeof(float);
        *most = std::max(*most, bytes);
      }
    };

    // A batch of spectra on its way: staged while the devices count those before, then counted while those before are
    // unpacked and scored and the next ones staged. Its queries and windows go straight to the pinned memory of its slot
    // (stage()).
    struct Batch
    {
      /// Free: nothing of it is in its slot. Staged: in the pinned memory of its slot, from where a second attempt uploads
      /// it. Launched: on the device, finish() gives its candidates. Counted: its candidates are those of the device.
      /// LeftToCpu: no attempt gave them, its spectra are left to the CPU.
      enum class At { Free, Staged, Launched, Counted, LeftToCpu } at = At::Free;
      GPUIndex_::Slots::Lease slot;
      Size begin = 0, end = 0;
      Size number = 0;               // of all queries (GPUTestHooks_::batch_fault_every)
      std::vector<QueryOrigin> origins;
      std::vector<Size> first_query, first_window; // of each spectrum of the batch (and one more)
      std::vector<Size> first_peak;  // likewise of the scored spectra (CandidateScoring)
      const Candidate* candidates = nullptr; // finish(): valid until the slot of the batch is launched again
      PeptideCounter::Scored scored; // likewise, instead of them
      Fault fault = Fault::none;     // where its first attempt fails,
      bool fault_again = false;      // and whether its second one does
      std::chrono::steady_clock::time_point ready; // (GPUTestHooks_::batch_delay) not finished before
    };
    const uint32_t top_n = static_cast<uint32_t>(max_processed_hits_);
    const uint32_t min_count = static_cast<uint32_t>(std::max<size_t>(min_matched_peaks_, 1));
    constexpr Size batch_size = 2048; // spectra, with at most PeptideCounter::MAX_QUERIES queries
    // Tests: the first attempt of every n-th batch fails (at its upload, launch or download, in turn), and the second
    // attempt of every second one of them as well. With n = 1, every attempt fails.
    const Size fault_every = gpuTestHooks_().batch_fault_every;
    const auto warn = [](const Batch& b, const char* then, const std::exception& e)
    {
      OPENMS_LOG_WARN << "[FragmentIndex] GPU search of the spectra " << b.begin << " to " << b.end - 1 << " failed, " << then << ": "
                      << e.what() << std::endl;
    };
    const auto inject = [](bool fault)
    {
      if (fault) throw std::runtime_error("failure injected (test)");
    };
    // Batch @p b of the spectra from @p first on: which of them, and where their queries and windows go. Shared: of the
    // spectra from there on that the cores have not taken, which the device takes here (those between them have no queries).
    const auto prepare = [&](Batch& b, const Size first)
    {
      Size last = std::min(num_spectra, first + batch_size);
      if (shared != nullptr)
      {
        Size n = 0;
        for (last = first; last < num_spectra && n < batch_size; ++last)
        {
          uint8_t was = Shared::FREE;
          n += shared->taken[last].compare_exchange_strong(was, Shared::DEVICE) || was == Shared::DEVICE; // (or left of the batch before)
        }
      }
      make_queries(first, last);
      // Where the queries and windows of each spectrum go in the batch. The device counts at most MAX_QUERIES queries at a
      // time (88 of a spectrum without a charge at charges 1 to 8 and 11 isotope errors): the next batch begins with the
      // spectrum that would pass them then.
      b.begin = first;
      b.first_query.assign(1, 0);
      b.first_window.assign(1, 0);
      b.first_peak.assign(1, 0);
      Size end = first;
      for (; end < last; ++end)
      {
        const Prepared& p = prepared[end];
        if (Internal::GPU::batchEnds(end - first, b.first_query.back(), p.num_queries)) break;
        b.first_query.push_back(b.first_query.back() + p.num_queries);
        b.first_window.push_back(b.first_window.back() + p.num_windows);
        b.first_peak.push_back(b.first_peak.back() + (scoring != nullptr && p.num_queries > 0 ? (*scoring->spectra)[end].size() : 0));
      }
      b.end = end;
      b.origins.resize(b.first_query.back());
      b.at = Batch::At::Free;
      b.number = ++gpu.batches;
      const Size number = b.number;
      const bool fault = fault_every == 1 || (fault_every > 1 && number % fault_every == 0);
      b.fault = fault ? static_cast<Fault>(1 + number / fault_every % 3) : Fault::none;
      b.fault_again = fault && (fault_every == 1 || number / fault_every % 2 == 0);
    };
    // The batch prepare() made last to its slot: the queries and windows of its spectra one after the
    // other (the windows numbered on), copied in parallel straight into the pinned memory of the slot, then uploaded.
    // False if that fails (count() tries once more if the batch got into the pinned memory).
    const auto stage = [&](Batch& b)
    {
      PeptideCounter& counter = *b.slot.device->counter;
      const int faulty = gpuTestHooks_().device_fault;
      if (faulty >= 0 && faulty < int(gpu.devices.size()) && b.slot.device == gpu.devices[faulty].get())
      {
        b.fault = Fault::upload;
        b.fault_again = true;
      }
      try
      {
        const Size n = b.end - b.begin;
        const PeptideCounter::Staged staged = counter.stage(b.slot.number, b.first_query[n], b.first_window[n], tolerances.fragment, fragment_mz_tolerance_unit_ppm_);
        PeptideCounter::StagedScoring to_score;
        if (scoring != nullptr)
        {
          const std::shared_lock<std::shared_mutex> with_others(b.slot.device->mutex);
          to_score = counter.stageScoring(b.slot.number, n, b.first_peak[n], scoring->every);
        }
        if (to_score.model != nullptr) *to_score.model = *scoring->model;
        std::atomic<bool> scorable {true};
        [[maybe_unused]] const int team = loop_threads(); // (MSVC does not capture what only a directive names)
#pragma omp parallel for schedule(dynamic, 16) num_threads(team)
        for (SignedSize i = 0; i < SignedSize(n); ++i)
        {
          const Prepared& at = prepared[b.begin + i];
          const Part& p = parts[at.part];
          const uint32_t window_offset = static_cast<uint32_t>(b.first_window[i]);
          PeptideCounter::ElectronQuery* to = staged.queries + b.first_query[i];
          for (size_t q = at.query; q < at.query + at.num_queries; ++q)
          {
            PeptideCounter::ElectronQuery query = p.queries[q];
            query.window_begin += window_offset;
            query.window_end += window_offset;
            *to++ = query;
          }
          std::copy_n(p.origins.begin() + at.query, at.num_queries, b.origins.begin() + b.first_query[i]);
          std::copy_n(p.masses.begin() + at.window, at.num_windows, staged.masses + b.first_window[i]);
          if (to_score.model == nullptr) continue;
          // For the scoring: the ranks of the queries and the peaks of the scored spectrum
          for (size_t q = 0; q < at.num_queries; ++q)
          {
            const QueryOrigin& origin = p.origins[at.query + q];
            if (!deviceRanks(origin.isotope_error, origin.charge, at.num_queries)) scorable = false;
            to_score.ranks[b.first_query[i] + q] = queryRank(origin.isotope_error, origin.charge);
          }
          ScoredSpectrum& s = to_score.spectra[i];
          s = {static_cast<uint32_t>(b.first_query[i]), at.num_queries, static_cast<uint32_t>(b.first_peak[i]),
               static_cast<uint32_t>(b.first_peak[i + 1] - b.first_peak[i]), with_electron_ions[b.begin + i] ? 1u : 0u};
          if (s.num_peaks > 0 && !stagePeaks((*scoring->spectra)[b.begin + i], to_score.mz + s.first_peak, to_score.intensity + s.first_peak))
          {
            s.num_peaks = ScoredSpectrum::UNSORTED;
          }
        }
        if (!scorable) counter.stageScoring(b.slot.number, 0, 0, false);
        b.at = Batch::At::Staged;
        inject(b.fault == Fault::upload);
        const std::shared_lock<std::shared_mutex> with_others(b.slot.device->mutex);
        counter.upload(b.slot.number, top_n, min_count);
        return true;
      }
      catch (const std::exception& e) { warn(b, b.at == Batch::At::Staged ? "trying once more" : "searching its spectra on the CPU", e); }
      return false;
    };

    // The candidates of a batch to its spectra, in parallel over the spectra (each spectrum's queries are consecutive)
    const auto unpack = [&](const Batch& b)
    {
      Size unpacked = 0;
      std::exception_ptr error;
      [[maybe_unused]] const int team = loop_threads(); // (MSVC does not capture what only a directive names)
#pragma omp parallel for schedule(dynamic, 16) reduction(+ : unpacked) num_threads(team)
      for (SignedSize i = 0; i < SignedSize(b.end - b.begin); ++i)
      try
      {
        if (b.first_query[i] == b.first_query[i + 1]) continue;
        const Size scan = b.begin + i;
        std::vector<SpectrumMatch>& hits = sms[scan].hits_;
        if (b.scored.spectra != nullptr) // ranked and scored: the best ones only, or all if the scores do not tell or the caller wants every one
        {
          done[scan] = takeScored(b.scored.spectra[i], b.scored.candidates + i * top_n, b.scored.every != nullptr ? b.scored.every + i * top_n : nullptr,
                                  b.origins.data() + b.first_query[i], *scoring, scan, hits);
          ++unpacked;
          continue;
        }
        for (Size q = b.first_query[i]; q < b.first_query[i + 1]; ++q)
        {
          for (Size k = q * top_n; k < (q + 1) * top_n && b.candidates[k].count > 0; ++k)
          {
            SpectrumMatch& match = hits.emplace_back();
            match.num_matched_ = b.candidates[k].count;
            match.precursor_charge_ = b.origins[q].charge;
            match.isotope_error_ = b.origins[q].isotope_error;
            match.peptide_idx_ = b.candidates[k].peptide;
          }
        }
        done[scan] = 1;
        trimHits(sms[scan]);
        ++unpacked;
      }
      catch (...)
      {
        const std::lock_guard<std::mutex> lock(error_mutex);
        if (!error) error = std::current_exception();
      }
      if (error) std::rethrow_exception(error);
      handled += unpacked;
    };
    // A batch whose upload, launch or finish() fails is counted once more on its own (in its slot; the others keep their
    // batches). If that fails too, its spectra are left to the CPU: batch_done() gets them not done, and the caller searches
    // them. Only after MAX_FAILED_BATCHES such batches in a row is the device given up.
    const auto launch = [&](Batch& b)
    {
      try
      {
        inject(b.fault == Fault::launch);
        const std::shared_lock<std::shared_mutex> with_others(b.slot.device->mutex);
        b.slot.device->counter->launch(b.slot.number);
        b.at = Batch::At::Launched;
        b.ready = std::chrono::steady_clock::now() + std::chrono::milliseconds(gpuTestHooks_().batch_delay);
      }
      catch (const std::exception& e) { warn(b, "trying once more", e); }
    };
    const auto count = [&](Batch& b) // its candidates: of its launch, or else of a second attempt
    {
      PeptideCounter& counter = *b.slot.device->counter;
      const uint32_t slot = b.slot.number;
      if (b.at == Batch::At::Launched)
      {
        try
        {
          if (gpuTestHooks_().batch_delay > 0) std::this_thread::sleep_until(b.ready);
          b.candidates = counter.finish(slot);
          b.scored = counter.scored(slot);
          inject(b.fault == Fault::finish);
          return true;
        }
        catch (const std::exception& e) { warn(b, "trying once more", e); }
      }
      if (b.at == Batch::At::Free) // (nothing to upload again; stage() has warned)
      {
        failIfAlways(param_, "the spectra " + std::to_string(b.begin) + " to " + std::to_string(b.end - 1) + " could not be staged");
        return false;
      }
      const std::unique_lock<std::shared_mutex> alone(b.slot.device->mutex);
      try
      {
        counter.wait(); // (the first attempt and the other batches have ended)
        inject(b.fault_again);
        counter.upload(slot, top_n, min_count, true); // (the counter takes the path from how the first attempt failed)
        counter.launch(slot);
        b.candidates = counter.finish(slot);
        b.scored = counter.scored(slot);
        return true;
      }
      catch (const std::exception& e)
      {
        counter.wait(); // (its slot is staged again)
        failIfAlways(param_, e.what());
        warn(b, "searching its spectra on the CPU", e);
      }
      return false;
    };
    // This thread drives the batches of its query itself, next to the threads of other queries: it stages and launches
    // batches as long as it gets slots (two per device, so that a device has the next batch when it is done with one),
    // then waits for the oldest and unpacks it (ponytail: in this order, so a slower device holds up a query on unequal ones)
    // and gives it to batch_done.
    std::vector<Batch> batches(2 * gpu.devices.size()); // batch k in batches[k % size]
    Size launched = 0, counted = 0;
    // Shared, once the host index is ready: the other threads of this thread's cores search spectra of the query from the
    // heavy end while it stages a batch, and wherever it would wait for the devices it searches a block with them instead
    // and asks the devices again (Shared::cores()). Without a spectrum left for the cores it waits as before.
    const bool forced = shared != nullptr && gpuTestHooks_().cpu_block_every >= 0; // (test: the cores take theirs first)
    const std::function<bool()> host_ready = [&]() { return shared != nullptr && !forced && host_ready_.on; };
    const auto cores = [&]() { return host_ready() && shared->cores(); };
    while (forced && host_ready_.on && shared->cores()) {}
    while (!gpu.slots.enter(host_ready))
    {
      if (!cores()) return handled; // (the cores took the rest while the query waited for the devices)
    }
    struct InFlight // the query on the devices (after an exception, batches may still be there)
    {
      GPUIndex_::Slots& slots;
      const std::vector<Batch>& batches;
      Size& launched;
      Size& counted;
      bool entered = true;
      void leave() { if (std::exchange(entered, false)) slots.leave(); }
      ~InFlight()
      {
        for (; counted < launched; ++counted)
        {
          const GPUIndex_::Slots::Lease slot = batches[counted % batches.size()].slot;
          {
            const std::unique_lock<std::shared_mutex> alone(slot.device->mutex);
            slot.device->counter->wait();
          }
          slots.free(slot);
        }
        leave();
      }
    } in_flight {gpu.slots, batches, launched, counted};
    for (Size next = 0; ;) // the first spectrum not in a batch
    {
      while (next < num_spectra && launched - counted < batches.size())
      {
        const GPUIndex_::Slots::Lease slot = gpu.slots.take(launched - counted, use, set_up, launched == counted, host_ready);
        if (slot) batches[launched++ % batches.size()].slot = slot; // (in flight before anything throws)
        for (; !failed.empty(); failed.pop_back())
        {
          failIfAlways(param_, failed.back().second);
          given_up(failed.back().first, ": " + failed.back().second, static_cast<bool>(slot));
        }
        if (!slot) break; // (none is free, or no device is left: those spectra stay with the CPU)
        if (batch_done && launched == 1) batch_done(0, 0); // this query has a device now (see the header)
        Batch& b = batches[(launched - 1) % batches.size()];
        prepare(b, next);
        next = b.end;
        const auto fill = [&]() { if (stage(b)) launch(b); };
        if (host_ready()) shared->cores(fill);
        else fill();
      }
      if (launched == counted)
      {
        if (cores()) continue; // (no slot is free, or no device is left)
        break;
      }
      Batch& b = batches[counted % batches.size()];
      if (b.at == Batch::At::Launched && host_ready()
          && (std::chrono::steady_clock::now() < b.ready || !b.slot.device->counter->finished(b.slot.number)) && cores())
      {
        continue; // (the devices count: a round of the cores, then another batch if a slot is free)
      }
      b.at = count(b) ? Batch::At::Counted : Batch::At::LeftToCpu;
      if (b.at == Batch::At::Counted)
      {
        b.slot.device->failed_batches = 0;
        unpack(b);
      }
      else if (++b.slot.device->failed_batches >= GPUIndex_::MAX_FAILED_BATCHES)
      {
        give_up(*b.slot.device, " on " + std::to_string(GPUIndex_::MAX_FAILED_BATCHES) + " batches in a row");
      }
      gpu.slots.free(b.slot);
      ++counted;
      if (next == num_spectra && launched == counted) in_flight.leave(); // (the next query need not wait for the batch_done below)
      // the CPU works on its spectra while the devices count the next
      if (batch_done) batch_done(b.begin, b.end);
    }
    return handled;
  }

  Size FragmentIndex::querySpectraOnGPU(const MSExperiment& spectra, std::span<const FASTAFile::FASTAEntry> fasta_entries,
                                        const std::vector<char>& with_electron_ions, std::vector<SpectrumMatchesTopN>& sms, std::vector<char>& done,
                                        const std::function<void(Size, Size)>& batch_done, CandidateScoring* scoring, const Tolerances* tolerances,
                                        Shared* shared, Size* empty_on_host)
  {
    using namespace Internal::GPU;
    using Internal::VerSEAlgorithmHelpers::OmpRootThread;
    using Internal::VerSEAlgorithmHelpers::setThreadsOfHelper;
    static_assert(sizeof(FragmentIndex::Fragment) == 8 && offsetof(FragmentIndex::Fragment, peptide_idx_) == 0 && offsetof(FragmentIndex::Fragment, fragment_mz_) == 4);
    const Size num_spectra = spectra.size();
    sms.assign(num_spectra, SpectrumMatchesTopN());
    done.assign(num_spectra, 0);
    if (empty_on_host != nullptr) *empty_on_host = 0;
    const auto begin_scoring = [&]()
    {
      if (scoring == nullptr) return;
      if (scoring->spectra == nullptr || scoring->spectra->size() != num_spectra || !scoring->model)
      {
        throw Exception::InvalidParameter(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION, "The scoring of candidates needs a model and as many scored as queried spectra.");
      }
      scoring->pools.assign(num_spectra, {});
      scoring->scores.assign(scoring->every ? num_spectra : 0, {});
    };
    if (is_build_ && without_fragments_ && gpu_index_ && !isOpenSearchMode_() && with_electron_ions.size() == num_spectra
        && fasta_entries.size() == protein_lengths_.size())
    {
      begin_scoring();
      const Size handled = querySpectraWithoutFragmentsOnGPU_(spectra, with_electron_ions, sms, done, batch_done, scoring,
                                                              tolerances != nullptr ? *tolerances : getTolerances(), shared, empty_on_host);
      replaceLostGPU_(fasta_entries); // (the caller searches the spectra that are left, and those of later queries, with the host index)
      return handled;
    }
    if (param_.getValue("gpu") == "off" || !is_build_ || is_peptide_mass_mode_ || !isOpenSearchMode_() || fi_fragments_.empty()
        || with_electron_ions.size() != num_spectra)
    {
      return 0;
    }
    begin_scoring();
    const GPUTestHooks_& hooks = gpuTestHooks_();
    // Fewer spectra where the most queries of a batch or a large index ask for it (a batch takes memory for each of its queries and tiles)
    const Size charges = std::max(1, int(max_precursor_charge_) - int(min_precursor_charge_) + 1);
    // (and for each candidate of a query in each tile; a spectrum without a recorded charge has a query for every charge)
    const bool without_charge = std::any_of(spectra.begin(), spectra.end(), [](const MSSpectrum& s) { return !s.getPrecursors().empty() && s.getPrecursors()[0].getCharge() <= 0; });
    const Size slots = std::max<Size>(1, fi_peptides_.size()) * std::max<Size>(1, chunksOf(max_processed_hits_, 50)) * (without_charge ? charges : 1);
    // CUDA: with a fragment index on the device where it takes the ions and the tolerance, as the search without fragments counts
    // (PeptideCounter's indexKernel: the same candidates); else the counting kernel of FragmentCounter
    const uint32_t top_n = static_cast<uint32_t>(max_processed_hits_);
    // (the keys of a query grow with the candidates it asks for: at most as many as the device scores)
    const bool slices = std::string_view(GPU_BACKEND) == "CUDA" && unsuitedForGPUIndex_().empty() && hooks.device_index != 0
                        && top_n <= ScoreModel::MAX_CANDIDATES
                        && fasta_entries.size() == protein_lengths_.size()
                        && std::accumulate(protein_lengths_.begin(), protein_lengths_.end(), size_t(0)) < std::numeric_limits<uint32_t>::max() - 16;
    const Size max_keys = hooks.open_key_limit > 0 ? std::min(hooks.open_key_limit, CudaPlan::OPEN_SEARCH_KEYS) : CudaPlan::OPEN_SEARCH_KEYS;
    const Size batch_size = std::min({hooks.open_batch, FragmentCounter::MAX_QUERIES / charges, std::max<Size>(2048, (Size(1) << 36) / slots)});
    const Size num_batches = chunksOf(num_spectra, batch_size);
    static std::mutex set_up; // two queries may be the first at once, or both want another device
    std::unique_lock<std::mutex> set_up_lock(set_up);
    const size_t required = FragmentCounter::requiredMemory(fi_fragments_.size(), bucket_min_mz_.size(), fi_peptides_.size());
    std::vector<int> numbers; // of the devices to set up
    if (!gpu_index_)
    {
      // (an error with 'always' before gpu_index_ is set: a later query asks again)
      std::vector<size_t> free;
      const int device = takeGPU(param_.getValue("gpu").toString(), required, gpus_->choose(required, free, numSearchGPUs() > 1), free);
      gpu_index_ = std::make_shared<GPUIndex_>(); // (without a device if there is none for it: not asked again)
      if (device < 0)
      {
        open_search_on_cpu_.on = true;
        return 0;
      }
      size_t longest = 0;
      for (const Peptide& peptide : fi_peptides_) longest = std::max<size_t>(longest, peptide.sequence_.second);
      gpu_index_->max_fragments = longest * 7; // retain the open search's conservative 16-bit counting guard
      if (metal_limits != hooks.metal_limits) metal_limits = hooks.metal_limits;
      numbers.push_back(device);
    }
    GPUIndex_& gpu = *gpu_index_;
    if (numbers.empty() && !gpu.anyDevice()) return 0;
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    // Sets up the claimed devices that nobody else uses until @p most search: @p to_add, then others, also in place of one whose set-up
    // fails. Returns the last error. (set_up is locked)
    const auto add_devices = [&](std::vector<int> to_add, const Size most)
    {
      std::string failed;
      // (for the scoring; CUDA alone has a kernel for it)
      const bool peptides = scoring != nullptr && std::string_view(GPU_BACKEND) == "CUDA" && fasta_entries.size() == protein_lengths_.size()
                            && std::accumulate(protein_lengths_.begin(), protein_lengths_.end(), size_t(0)) < std::numeric_limits<uint32_t>::max() - 16;
      std::unique_ptr<DevicePeptides_> on_device;
      std::once_flag made;
      for (bool more = true; more; to_add.clear())
      {
        const Size there = gpu.numDevices();
        if (there + to_add.size() < most)
        {
          for (const int device : gpus_->others(to_add.empty() ? -1 : to_add[0], required))
          {
            const bool taken = std::any_of(gpu.devices.begin(), gpu.devices.end(), [device](const auto& d) { return d->number == device; });
            if (!taken && there + to_add.size() < most) to_add.push_back(device);
          }
        }
        std::vector<std::pair<int, std::future<std::unique_ptr<GPUIndex_::Device>>>> to_come; // (its end waits for them)
        try
        {
          for (const int number : to_add)
          {
            const bool here = to_come.empty(); // (the first one on this thread, the others meanwhile)
            to_come.emplace_back(number, std::async(here ? std::launch::deferred : std::launch::async, [&, number, here]()
            {
              if (!here) setThreadsOfHelper(std::max(1, threads / static_cast<int>(to_add.size())));
              if (hooks.setup_fault && number == 0) throw std::runtime_error("failure injected (test)");
              auto d = std::make_unique<GPUIndex_::Device>();
              d->number = number;
              d->use = gpus_->use(number);
              d->open_search = true;
              if (slices || peptides)
              {
                std::call_once(made, [&]()
                {
                  try { on_device = devicePeptides_(fasta_entries); }
                  catch (const std::exception&) {} // (e.g. too many modifications: the caller scores)
                });
              }
              if (slices && on_device)
              {
                try
                {
                  IndexRequest request;
                  request.build = IndexRequest::DEVICE;
                  request.top_n = top_n;
                  request.threads = static_cast<uint32_t>(threads);
                  request.keep_free = hooks.index_keep_free > 0 ? hooks.index_keep_free : VerSEResources::GPU_INDEX_KEEP_FREE;
                  request.max_keys = max_keys;
                  request.most_fragments = fi_fragments_.size();
                  request.fault = hooks.index_fault;
                  d->counter = std::make_unique<PeptideCounter>(hooks.gpus == nullptr ? number : 0,
                    reinterpret_cast<const Internal::GPU::Peptide*>(fi_peptides_.data()), fi_peptides_.size(), on_device->residues,
                    on_device->protein_start, on_device->model, on_device->weights, request);
                  if (d->counter->indexedFragments() > 0) return d;
                }
                catch (const std::exception&) {} // (e.g. no memory for it: the counting kernel of FragmentCounter)
                d->counter.reset();
              }
              d->open = std::make_unique<FragmentCounter>(hooks.gpus == nullptr ? number : 0,
                reinterpret_cast<const Internal::GPU::Fragment*>(fi_fragments_.data()), fi_fragments_.size(),
                bucket_min_mz_.data(), bucket_min_mz_.size(), bucketsize_, fi_peptides_.size());
              if (peptides && on_device)
              {
                d->open->holdPeptides(reinterpret_cast<const Internal::GPU::Peptide*>(fi_peptides_.data()), fi_peptides_.size(),
                                      on_device->residues, on_device->protein_start, on_device->model, on_device->weights);
              }
              return d;
            }));
          }
        }
        catch (const std::exception& e) { failed = e.what(); } // (no more threads: fewer devices)
        more = false;
        for (auto& [number, device] : to_come)
        try
        {
          std::unique_ptr<GPUIndex_::Device> d = device.get();
          const std::lock_guard<std::mutex> lock(gpu.slots.m); // (other queries search on those before)
          gpu.devices.push_back(std::move(d));
        }
        catch (const std::exception& e)
        {
          gpus_->lose(number);
          failed = e.what();
          more = true;
        }
      }
      open_search_gpus_.on = gpu.numDevices();
      return failed;
    };
    // As many as a search of files like this one is worth (a small file may be the first)
    const int first = numbers.empty() ? gpu.devices[0]->number : numbers[0];
    const size_t speed = hooks.gpus != nullptr || hooks.devices > 0 ? 0 : FragmentCounter::speed(first); // (test: its devices are not real ones)
    const std::string failed = add_devices(numbers, openSearchDevices(chunksOf(num_spectra * num_files_, std::min<Size>(batch_size, 2048)), numSearchGPUs(), speed));
    if (gpu.devices.empty())
    {
      if (param_.getValue("gpu") == "always") gpu_index_.reset();
      failIfAlways(param_, failed);
      OPENMS_LOG_WARN << "[FragmentIndex] GPU search not available, searching on the CPU: " << failed << std::endl;
      open_search_on_cpu_.on = true;
      return 0;
    }
    if (!failed.empty()) { OPENMS_LOG_WARN << "[FragmentIndex] Another GPU device is not used: " << failed << std::endl; }
    const GPUIndex_::Device* const faulty = hooks.device_fault >= 0 && hooks.device_fault < int(gpu.devices.size()) ? gpu.devices[hooks.device_fault].get() : nullptr;
    set_up_lock.unlock();

    // The queries hand out their batches one after the other, each batch to a free device: the next query begins once the last
    // batch of this one is taken. Two threads per device prepare batches, wait while they are counted and unpack them, so that a
    // device has the next batch when it is done with one: this thread, and helpers.
    struct Turn
    {
      explicit Turn(GPUIndex_::Slots& of) : slots(of) { slots.enter(); }
      ~Turn() { end(); }
      void end() { if (!ended.exchange(true)) slots.leave(); }
      GPUIndex_::Slots& slots;
      std::atomic<bool> ended {false};
    } turn(gpu.slots);
    const int devices = gpu.numDevices();
    if (batch_done) batch_done(0, 0); // this query has the devices now (see the header)
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    const int drivers = std::max(1, static_cast<int>(std::min<Size>(2 * devices, num_batches)));
    const int share = std::max(1, threads / std::min(drivers, std::max(1, devices))); // the OpenMP threads of each (half of them wait for a device)

    struct QueryOrigin { Size scan; uint16_t charge; int16_t isotope_error; };
    // (masses: the windows as a PeptideCounter takes them, appendWindows())
    struct Prepared
    {
      std::vector<Query> queries;
      std::vector<uint16_t> charges;
      std::vector<MzWindow> windows;
      std::vector<float> masses;
      CudaPlan::OpenSearchKeys keys;
    };
    const uint32_t min_count = static_cast<uint32_t>(std::max<size_t>(min_matched_peaks_, 1));
    std::atomic<Size> next {0}, handled {0};
    bool score = false; // (a device without the peptides leaves the scores of its batches to the caller)
    if (scoring != nullptr)
    {
      const std::lock_guard<std::mutex> lock(gpu.slots.m);
      score = std::any_of(gpu.devices.begin(), gpu.devices.end(), [](const auto& d) { return d->counter || (d->open && d->open->holdsPeptides()); });
    }
    // (copies of this index share the devices, each with its peptides: a dropped fragment index uploads those of the one that queries)
    const GPUIndex_::Slots::Use use {fi_peptides_.data(), true};
    const auto set_up_device = [&](GPUIndex_::Device& d)
    {
      try
      {
        if (d.counter) d.counter->setPeptides(reinterpret_cast<const Internal::GPU::Peptide*>(fi_peptides_.data()), fi_peptides_.size());
        return true;
      }
      catch (const std::exception&) { return false; }
    };
    const auto drive = [&]()
    {
    [[maybe_unused]] const int team = share; // (MSVC does not capture what only a directive names)
    std::vector<Query> queries;
    std::vector<QueryOrigin> origins;
    std::vector<MzWindow> windows;
    std::vector<Candidate> candidates;
    std::vector<Prepared> prepared(batch_size);
    FragmentCounter::Scoring to_score; // (its arrays stay for the next batch)
    std::vector<PeptideCounter::ElectronQuery> slice_queries;
    std::vector<float> masses;
    // The windows and queries of every spectrum: the values querySpectrum(), searchDifferentPrecursorRanges() and
    // queryPeaks() compute. (An open search has no isotope errors.)
    const auto prepare_chunk = [&](const Size chunk, const Size chunk_end)
    {
      [[maybe_unused]] const int chunk_team = team; // MSVC needs a C++ use of the enclosing variable for capture.
      RegionError error;
#pragma omp parallel for schedule(dynamic, 16) num_threads(chunk_team)
      for (SignedSize scan = chunk; scan < (SignedSize)chunk_end; ++scan)
      try
      {
        Prepared& p = prepared[scan - chunk];
        p.queries.clear();
        p.charges.clear();
        p.windows.clear();
        p.masses.clear();
        p.keys = {};
        const MSSpectrum& spectrum = spectra[scan];
        if (with_electron_ions[scan] || spectrum.empty() || spectrum.getMSLevel() != 2 || spectrum.getPrecursors().size() != 1
            || !spectrum.isSorted()) continue;
        const Precursor& precursor = spectrum.getPrecursors()[0];
        precursorCharges(precursor, min_precursor_charge_, max_precursor_charge_, p.charges, search_outside_charges_);
        if (p.charges.empty()) continue;
        // ascending fragment charge: a smaller precursor charge uses the first of them
        const uint16_t max_fragment_charge = std::min(p.charges.back(), max_fragment_charge_);
        size_t max_overlap = 0; // windows that can hold one m/z, over all fragment charges
        for (uint16_t fragment_charge = 1; fragment_charge <= max_fragment_charge; ++fragment_charge)
        {
          for (const Peak1D& peak : spectrum)
          {
            const float adjusted_mass = peak.getMZ() * (float)fragment_charge - ((fragment_charge - 1) * Constants::PROTON_MASS_U);
            const float frag_tol = fragment_mz_tolerance_unit_ppm_ ? Math::ppmToMass(fragment_mz_tolerance_, adjusted_mass) : fragment_mz_tolerance_;
            p.windows.push_back({adjusted_mass - frag_tol, adjusted_mass + frag_tol});
          }
          size_t overlap = 0;
          const MzWindow* const of_charge = p.windows.data() + p.windows.size() - spectrum.size();
          for (size_t i = 0, j = 0; i < spectrum.size(); ++i) // (the peaks ascend in m/z; j < i ends the walk also at a window with hi < lo)
          {
            while (j < i && of_charge[j].hi < of_charge[i].lo) ++j;
            overlap = std::max(overlap, i - j + 1);
          }
          max_overlap += overlap;
        }
        // the match count of a peptide must fit the 16 bits of the device
        const size_t max_count = max_overlap * gpu_index_->max_fragments;
        if (max_count > FragmentCounter::MAX_COUNT
            || (slices && spectrum.size() * max_fragment_charge > std::numeric_limits<uint16_t>::max())) // (PeptideCounter::maxWindows())
        {
          p.charges.clear();
          p.windows.clear();
          continue;
        }
        for (const uint16_t charge : p.charges)
        {
          const float mass = (float)precursor.getMZ() * charge - ((charge - 1) * Constants::PROTON_MASS_U);
          const auto range = getPeptidesInMassWindow(mass, computeMassWindow_(mass, getTolerances()));
          p.queries.push_back({static_cast<uint32_t>(range.first), static_cast<uint32_t>(std::max(range.first, range.second)), 0,
                               static_cast<uint32_t>(spectrum.size() * std::min(charge, max_fragment_charge_))});
        }
        if (slices)
        {
          for (const Query& query : p.queries) p.keys.addQuery(query.first, query.last, top_n);
          appendWindows(spectrum, max_fragment_charge, fragment_mz_tolerance_, fragment_mz_tolerance_unit_ppm_, fragment_min_mz_,
                        fragment_max_mz_, std::numeric_limits<size_t>::max(), p.masses);
        }
      }
      catch (...)
      {
        error.keep();
      }
      error.rethrow();
    };
    Size chunk = 0, chunk_end = 0, retry_end = 0;
    for (Size batch = 0, batch_end = 0;; batch = batch_end)
    {
      if (batch == chunk_end)
      {
        chunk = next.fetch_add(batch_size);
        if (chunk >= num_spectra) break;
        batch = chunk;
        chunk_end = std::min(num_spectra, chunk + batch_size);
        if (chunk_end == num_spectra) turn.end();
        prepare_chunk(chunk, chunk_end);
      }
      batch_end = chunk_end;
      CudaPlan::OpenSearchKeys keys;
      if (slices)
      {
        const bool retry_sized = batch < retry_end;
        const Size end = retry_sized ? retry_end : chunk_end;
        for (batch_end = batch; batch_end < end; ++batch_end)
        {
          if (!keys.addSpectrum(prepared[batch_end - chunk].keys, max_keys, retry_sized)) break;
        }
        if (batch_end == batch)
        {
          ++batch_end; // a single spectrum whose candidate keys do not fit stays with the CPU
          continue;
        }
      }
      queries.clear();
      origins.clear();
      windows.clear();
      slice_queries.clear();
      masses.clear();
      for (Size scan = batch; scan < batch_end; ++scan)
      {
        const Prepared& p = prepared[scan - chunk];
        if (slices && !p.queries.empty())
        {
          // The series ends of the spectrum's fragment charges, then its masses: a query takes the first min(charge, ...) series
          const uint32_t most = std::min(p.charges.back(), max_fragment_charge_), begin = static_cast<uint32_t>(masses.size()) + most;
          for (Size q = 0; q < p.queries.size(); ++q)
          {
            PeptideCounter::ElectronQuery query;
            query.first = p.queries[q].first;
            query.last = p.queries[q].last;
            query.series = std::min(p.charges[q], max_fragment_charge_);
            query.window_begin = begin;
            query.window_end = begin + (query.series == 0 ? 0 : std::bit_cast<uint32_t>(p.masses[most - query.series]));
            query.electron = 0;
            query.sorted = 0;
            slice_queries.push_back(query);
          }
          masses.insert(masses.end(), p.masses.begin(), p.masses.end());
        }
        const uint32_t offset = static_cast<uint32_t>(windows.size());
        for (Size q = 0; q < p.queries.size(); ++q)
        {
          Query query = p.queries[q];
          query.window_begin += offset;
          query.window_end += offset;
          queries.push_back(query);
          origins.push_back({scan, p.charges[q], 0});
        }
        windows.insert(windows.end(), p.windows.begin(), p.windows.end());
      }
      if (score)
      {
        // As stage() of the search without fragments: the ranks of the queries and the peaks of the scored spectra
        to_score.scored = false;
        to_score.model = scoring->model.get();
        to_score.give_every = scoring->every;
        to_score.spectra.resize(batch_end - batch);
        to_score.ranks.resize(queries.size());
        uint32_t num_queries = 0, num_peaks = 0;
        for (Size scan = batch; scan < batch_end; ++scan)
        {
          const uint32_t n = static_cast<uint32_t>(prepared[scan - chunk].queries.size());
          to_score.spectra[scan - batch] = {num_queries, n, num_peaks, n > 0 ? static_cast<uint32_t>((*scoring->spectra)[scan].size()) : 0, 0};
          num_queries += n;
          num_peaks += to_score.spectra[scan - batch].num_peaks;
        }
        to_score.mz.resize(num_peaks);
        to_score.intensity.resize(num_peaks);
        std::atomic<bool> scorable {true};
#pragma omp parallel for schedule(dynamic, 16) num_threads(team)
        for (SignedSize scan = batch; scan < (SignedSize)batch_end; ++scan)
        {
          ScoredSpectrum& s = to_score.spectra[scan - batch];
          for (uint32_t q = s.first_query; q < s.first_query + s.num_queries; ++q)
          {
            if (!deviceRanks(0, origins[q].charge, s.num_queries)) scorable = false;
            to_score.ranks[q] = queryRank(0, origins[q].charge);
          }
          if (s.num_peaks > 0 && !stagePeaks((*scoring->spectra)[scan], to_score.mz.data() + s.first_peak, to_score.intensity.data() + s.first_peak))
          {
            s.num_peaks = ScoredSpectrum::UNSORTED;
          }
        }
        if (!scorable) to_score.spectra.clear(); // (count() does not score then)
      }
      const Size number = batch / batch_size + 1, every = hooks.batch_fault_every, fault = every > 0 && number % every == 0 ? number / every : 0;
      bool counted = false, split_retry = false;
      // On another device if one is given up (for other batches) while it counts this one
      for (bool again = true; std::exchange(again, false);)
      {
        to_score.scored = false;
        struct Held
        {
          GPUIndex_& gpu;
          GPUIndex_::Slots::Lease lease;
          bool fail_final_confirmation;
          bool pending = false;
          bool quarantined = false;
          // Called with this device's mutex held exclusively, while this lease still owns its buffers.
          bool wait(bool fail_confirmation)
          {
#ifdef WITH_CUDA
            // The test simulates an unconfirmed wait at the caller without leaving real work pending.
            const auto& device = *lease.device;
            const bool idle = device.counter ? device.counter->waitForIdle() : device.open->waitForIdle();
            quarantined = !idle || fail_confirmation;
#else
            (void)fail_confirmation;
            lease.device->counter->wait();
#endif
            pending = false;
            return !quarantined;
          }
          void finishPending()
          {
            if (!pending) return;
            const std::unique_lock<std::shared_mutex> alone(lease.device->mutex);
            wait(fail_final_confirmation);
          }
          void free()
          {
            if (!lease) return;
            // An exception can leave a transfer reading pinned storage. Disable the device before returning its lease
            // if there is no confirmation that it has finished.
            finishPending();
            if (quarantined)
            {
              bool others = false;
              gpu.giveUp(*lease.device, others);
            }
            gpu.slots.free(std::exchange(lease, {}));
          }
          ~Held() { free(); }
        } held {gpu, gpu.slots.take(0, use, set_up_device, true), hooks.open_upload_fault == number && hooks.open_drain_fault == 2};
        if (!held.lease) return; // (no device is left: these spectra and the rest stay with the CPU)
        GPUIndex_::Device& device = *held.lease.device;
        // A failed batch is counted once more; if that fails too, its spectra are left to the CPU (not done). After
        // MAX_FAILED_BATCHES such batches in a row the device is given up, and with the last device the rest of the run is
        bool staged = false;
        // The batch on a device with a fragment index, in the first slot of a lane: staged once, and a second attempt uploads it again
        const uint32_t in_lane = 2 * held.lease.number;
        const auto stage_slices = [&]()
        {
          PeptideCounter& counter = *device.counter;
          const PeptideCounter::Staged to = counter.stage(in_lane, slice_queries.size(), masses.size(), fragment_mz_tolerance_, fragment_mz_tolerance_unit_ppm_);
          std::copy(slice_queries.begin(), slice_queries.end(), to.queries);
          std::copy(masses.begin(), masses.end(), to.masses);
          if (!score || to_score.spectra.empty()) return;
          const std::shared_lock<std::shared_mutex> with_others(device.mutex);
          const PeptideCounter::StagedScoring of = counter.stageScoring(in_lane, to_score.spectra.size(), to_score.mz.size(), to_score.give_every);
          if (of.model == nullptr) return;
          *of.model = *to_score.model;
          std::copy(to_score.spectra.begin(), to_score.spectra.end(), of.spectra);
          std::copy(to_score.ranks.begin(), to_score.ranks.end(), of.ranks);
          std::copy(to_score.mz.begin(), to_score.mz.end(), of.mz);
          std::copy(to_score.intensity.begin(), to_score.intensity.end(), of.intensity);
        };
        const auto count_slices = [&](const bool retry)
        {
          PeptideCounter& counter = *device.counter;
          const auto start = [&]()
          {
            held.pending = true;
            counter.upload(in_lane, top_n, min_count, retry);
            if (hooks.open_upload_fault == number) throw std::runtime_error("failure injected after upload (test)");
            counter.launch(in_lane);
          };
          std::unique_lock<std::shared_mutex> alone(device.mutex, std::defer_lock);
          if (retry) // (not next to the batches of the other lane: they end first)
          {
            alone.lock();
            if (!held.wait(hooks.open_upload_fault == number && hooks.open_drain_fault == 1))
            {
              throw std::runtime_error("CUDA stream completion could not be confirmed before retry");
            }
            start();
          }
          else
          {
            const std::shared_lock<std::shared_mutex> with_others(device.mutex);
            start();
          }
          const Candidate* const found = counter.finish(in_lane);
          held.pending = false;
          const PeptideCounter::Scored scored_there = counter.scored(in_lane);
          if (scored_there.spectra == nullptr)
          {
            candidates.assign(found, found + slice_queries.size() * top_n);
            return;
          }
          const size_t num = to_score.spectra.size(), places = num * top_n;
          to_score.scores.assign(scored_there.spectra, scored_there.spectra + num);
          to_score.ranked.assign(scored_there.candidates, scored_there.candidates + places);
          if (scored_there.every != nullptr) to_score.every.assign(scored_there.every, scored_there.every + places);
          to_score.scored = true;
        };
        const auto report_failure = [&](int attempt, const std::exception& e)
        {
          if (attempt > 0) failIfAlways(param_, e.what());
          OPENMS_LOG_WARN << "[FragmentIndex] GPU search of the spectra " << batch << " to " << batch_end - 1 << " failed, "
                          << (attempt == 0 ? "trying once more: " : "searching them on the CPU: ") << e.what() << std::endl;
        };
        for (int attempt = 0; attempt < 2 && !counted; ++attempt)
        {
          try
          {
            if (device.counter)
            {
              if (!staged)
              {
                stage_slices();
                staged = true;
              }
            }
            if ((fault > 0 && (attempt == 0 || every == 1 || fault % 2 == 0)) || &device == faulty) throw std::runtime_error("failure injected (test)");
            if (device.counter) count_slices(attempt > 0);
            else
            {
#ifdef WITH_CUDA
              if (held.pending)
              {
                const std::unique_lock<std::shared_mutex> alone(device.mutex);
                if (!held.wait(hooks.open_upload_fault == number && hooks.open_drain_fault == 1))
                {
                  throw std::runtime_error("CUDA stream completion could not be confirmed before retry");
                }
              }
              held.pending = true;
              const Size failing = hooks.open_upload_fault == number ? 1 : 0;
#else
              const Size failing = attempt == 0 ? hooks.open_buffer_fault : 0;
#endif
              device.open->count(queries, windows, top_n, min_count, candidates,
                                 failing, score && attempt == 0 ? &to_score : nullptr);
              held.pending = false;
            }
            counted = true;
          }
          catch (const PeptideCounter::KeyOverflow& e)
          {
            if (attempt == 0 && keys.all > max_keys)
            {
              // No results were published. Revisit this range using full retry bounds before any
              // further upload. The slot must finish before we return it to the device.
              held.finishPending();
              if (!held.quarantined)
              {
                OPENMS_LOG_WARN << "[FragmentIndex] Splitting an open-search batch after " << e.what() << " Spectra "
                                << batch << " to " << batch_end - 1 << " need up to " << keys.all
                                << " candidate keys on retry, above the lane limit of " << max_keys << "." << std::endl;
                split_retry = true;
                break;
              }
            }
            report_failure(attempt, e);
          }
          catch (const std::exception& e) { report_failure(attempt, e); }
        }
        held.finishPending();
        if (split_retry)
        {
          held.free();
          retry_end = batch_end;
          batch_end = batch;
          break;
        }
        if (counted)
        {
          device.failed_batches = 0;
          if (hooks.open_upload_fault != 0)
          {
            OPENMS_LOG_DEBUG << "[FragmentIndex] Open fault test: completed batch " << number << " on lane " << in_lane / 2 << std::endl;
          }
        }
        else
        {
          const std::lock_guard<std::mutex> lock(set_up);
          if (gpu.gaveUp(device)) again = true; // (with two batches on it, it was given up for those before)
          else if (held.quarantined || ++device.failed_batches >= GPUIndex_::MAX_FAILED_BATCHES)
          {
            gpus_->lose(device.number); // (the next part of the database leaves it out as well)
            // Another one takes its place, if one is left: before it goes, so that no query finds none meanwhile
            const std::string why = add_devices({}, gpu.numDevices() + 1);
            if (!why.empty()) { OPENMS_LOG_WARN << "[FragmentIndex] Another GPU device is not used: " << why << std::endl; }
            bool others = false;
            gpu.giveUp(device, others);
            open_search_gpus_.on = gpu.numDevices();
            OPENMS_LOG_WARN << "[FragmentIndex] "
                            << (held.quarantined ? "CUDA stream completion could not be confirmed; giving up the device"
                                                 : "GPU search failed on " + std::to_string(GPUIndex_::MAX_FAILED_BATCHES) + " batches in a row") << ", continuing on "
                            << (others ? "the devices other than " + std::to_string(device.number) : std::string("the CPU")) << "." << std::endl;
            if (!others) open_search_on_cpu_.on = true;
          }
        }
        if (hooks.open_upload_fault == number && !held.quarantined)
        {
          OPENMS_LOG_DEBUG << "[FragmentIndex] Open fault test: releasing batch " << number << " on lane " << in_lane / 2 << std::endl;
        }
        held.free();
      }
      if (!counted) continue;
      const bool scored = score && to_score.scored;
      for (Size q = 0; q < queries.size() && !scored; ++q)
      {
        done[origins[q].scan] = 1;
        for (Size k = q * top_n; k < (q + 1) * top_n && candidates[k].count > 0; ++k)
        {
          SpectrumMatch& match = sms[origins[q].scan].hits_.emplace_back();
          match.num_matched_ = candidates[k].count;
          match.precursor_charge_ = origins[q].charge;
          match.peptide_idx_ = candidates[k].peptide;
        }
      }
      Size of_batch = 0;
#pragma omp parallel for schedule(static) reduction(+ : of_batch) num_threads(team)
      for (SignedSize scan = batch; scan < (SignedSize)batch_end; ++scan)
      {
        if (scored)
        {
          const ScoredSpectrum& s = to_score.spectra[scan - batch];
          if (s.num_queries == 0) continue;
          const Size first = (scan - batch) * Size(top_n);
          done[scan] = takeScored(to_score.scores[scan - batch], to_score.ranked.data() + first, scoring->every ? to_score.every.data() + first : nullptr,
                                  origins.data() + s.first_query, *scoring, scan, sms[scan].hits_);
          ++of_batch;
          continue;
        }
        if (!done[scan]) continue;
        trimHits(sms[scan]);
        ++of_batch;
      }
      handled += of_batch;
    }
    };
    RegionError stopped; // the first exception of a thread: the others end with the batches they have
    const auto run = [&]()
    {
      try { drive(); }
      catch (...)
      {
        stopped.keep();
        next = num_spectra;
      }
    };
    std::vector<OmpRootThread> helpers;
    helpers.reserve(drivers);
    try
    {
      for (int d = 1; d < drivers; ++d)
      {
        helpers.emplace_back([&]()
        {
          setThreadsOfHelper(share);
          run();
        }, share);
      }
    }
    catch (const std::exception&) {} // (no more threads: fewer batches at a time)
    run();
    for (OmpRootThread& helper : helpers) helper.join();
    stopped.rethrow();
    return handled;
  }

  void FragmentIndex::releaseGPUs() { gpuDevices_().releaseAll(); }

  void FragmentIndex::startGPUDriver(const bool open_search)
  {
    // CUDA visibility is process-wide. An open search limits its own claim in
    // chooseAhead(), so the next search can still use the full allocation.
    const char* const visible = std::getenv("CUDA_VISIBLE_DEVICES");
    if (open_search) { gpuDevices_().start(); }
    else if (visible == nullptr || std::strchr(visible, ',') == nullptr)
    {
      gpuDevices_().start([](size_t) { return std::numeric_limits<size_t>::max(); });
    }
  }

  int FragmentIndex::numGPUs() { return gpuDevices_().number(); }

  Internal::GPU::Devices& FragmentIndex::gpuDevices_()
  {
    Internal::GPU::Devices* const by_test = gpuTestHooks_().gpus;
    return by_test != nullptr ? *by_test : Internal::GPU::FragmentCounter::devices();
  }

  std::shared_ptr<Internal::GPU::DeviceClaim> FragmentIndex::claimGPUs(std::vector<int> only)
  {
    return std::make_shared<Internal::GPU::DeviceClaim>(gpuDevices_(), std::move(only));
  }

  std::vector<int> FragmentIndex::gpusFor(const VerSEResources::SearchSize& part) const
  {
    if (numSearchGPUs() < 2 || gpuTestHooks_().devices > 0 /* (test: more counters on one device) */ || !unsuitedForGPUIndex_().empty()) return {};
    const size_t required = VerSEResources::deviceIndexBuildMemory(part) + VerSEResources::GPU_INDEX_KEEP_FREE;
    std::vector<size_t> free;
    gpus_->choose(required, free, true);
    return gpus_->others(-1, required);
  }

  void FragmentIndex::giveBackGPUs() { giveBack(*gpus_); }

  void FragmentIndex::giveBackGPUsBeside(const std::shared_ptr<Internal::GPU::DeviceClaim>& of_search, const std::vector<FragmentIndex>& others)
  {
    std::vector<std::shared_ptr<Internal::GPU::DeviceClaim>> claims {gpus_, of_search};
    for (const FragmentIndex& other : others) claims.push_back(other.gpus_);
    gpuDevices_().beside([claims = std::move(claims)]()
    {
      for (const auto& claim : claims) { if (claim) claim->giveBack(); }
    });
  }

  Size FragmentIndex::getNumGPUFragments() const
  {
    if (!without_fragments_ || !gpu_index_ || gpu_index_->devices.empty()) return 0;
    const std::lock_guard<std::mutex> lock(gpu_index_->slots.m);
    Size fragments = 0; // (every device holds the same ones; one that was given up, or that built no index: none)
    for (const auto& device : gpu_index_->devices)
    {
      if (device->counter) { fragments = std::max(fragments, Size(device->counter->indexedFragments())); }
    }
    return fragments;
  }
#else
  struct FragmentIndex::GPUIndex_ {};
  struct FragmentIndex::EarlyContext_ {};

  void FragmentIndex::releaseGPUs() {}

  void FragmentIndex::startGPUDriver(bool /*open_search*/) {}

  int FragmentIndex::numGPUs() { return 0; }

  std::shared_ptr<Internal::GPU::DeviceClaim> FragmentIndex::claimGPUs(std::vector<int> /*only*/) { return nullptr; }

  std::vector<int> FragmentIndex::gpusFor(const VerSEResources::SearchSize& /*part*/) const { return {}; }

  void FragmentIndex::giveBackGPUs() {}

  void FragmentIndex::giveBackGPUsBeside(const std::shared_ptr<Internal::GPU::DeviceClaim>& /*of_search*/, const std::vector<FragmentIndex>& /*others*/) {}

  Size FragmentIndex::getNumGPUFragments() const { return 0; }

  void FragmentIndex::startGPUContext(const Param& /*params*/, size_t /*one_part_by_total*/) {}

  std::function<size_t(size_t, size_t)> FragmentIndex::gpusNeeded_() const { return {}; }

  bool FragmentIndex::coresPay(const VerSEResources::SearchSize& /*part*/, Size /*threads*/) const { return false; }

  std::string FragmentIndex::unsuitedForGPUIndex_() const { return ""; }

  bool FragmentIndex::leaveOutFragments_(size_t /*num_fragments*/, size_t /*num_peptides*/, size_t /*one_part_by_total*/, bool* /*later*/)
  {
    plan_ = std::string("on the CPU (") + (param_.getValue("gpu") == "off" ? "'gpu' is 'off'" : "OpenMS was built without a GPU backend") + ").";
    return false;
  }

  Size FragmentIndex::hostFragmentsBeside() const { return 0; }

  void FragmentIndex::hostBuildEnded_(bool /*ready*/) {}

  bool FragmentIndex::searchesOnGPU() const { return false; }

  void FragmentIndex::planOpenSearch_() {}

  std::function<bool(const VerSEResources::SearchSize&)> FragmentIndex::gpuHolds_(const VerSEResources::SearchSize& /*size*/, size_t* /*by_total*/,
                                                                                  std::function<bool(const VerSEResources::SearchSize&)>* /*index_fits*/) const { return {}; }

  bool FragmentIndex::setUpDeviceInBuild_(std::span<const FASTAFile::FASTAEntry> /*fasta_entries*/, size_t /*num_fragments*/, const PeptidesToCome_& /*peptides*/) { return true; }

  Size FragmentIndex::querySpectraOnGPU(const MSExperiment& spectra, std::span<const FASTAFile::FASTAEntry> /*fasta_entries*/,
                                        const std::vector<char>& /*with_electron_ions*/, std::vector<SpectrumMatchesTopN>& sms, std::vector<char>& done,
                                        const std::function<void(Size, Size)>& /*batch_done*/, CandidateScoring* /*scoring*/, const Tolerances* /*tolerances*/,
                                        Shared* /*shared*/, Size* empty_on_host)
  {
    sms.assign(spectra.size(), SpectrumMatchesTopN());
    done.assign(spectra.size(), 0);
    if (empty_on_host != nullptr) *empty_on_host = 0;
    return 0;
  }
#endif

  Size FragmentIndex::querySpectraOnGPU(const MSExperiment& spectra, std::span<const FASTAFile::FASTAEntry> fasta_entries,
                                        const std::vector<char>& with_electron_ions, std::vector<SpectrumMatchesTopN>& sms, std::vector<char>& done,
                                        const std::function<void(Size, Size)>& batch_done, CandidateScoring* scoring, const Tolerances* tolerances,
                                        Shared* shared)
  {
    return querySpectraOnGPU(spectra, fasta_entries, with_electron_ions, sms, done, batch_done, scoring, tolerances, shared, nullptr);
  }

  bool FragmentIndex::hasGPUBackend() noexcept { return sizeof(OPENMS_GPU_BACKEND) > 1; }

  FragmentIndex::FragmentIndex() : DefaultParamHandler("FragmentIndex"), gpus_(claimGPUs())
  {
    defaults_.setValue("ions:add_y_ions", "true", "Add peaks of y-ions to the spectrum");
    defaults_.setValidStrings("ions:add_y_ions", {"true","false"});
    
    defaults_.setValue("ions:add_b_ions", "true", "Add peaks of b-ions to the spectrum");
    defaults_.setValidStrings("ions:add_b_ions", {"true","false"});
    
    defaults_.setValue("ions:add_a_ions", "false", "Add peaks of a-ions to the spectrum");
    defaults_.setValidStrings("ions:add_a_ions", {"true","false"});
    
    defaults_.setValue("ions:add_c_ions", "false", "Add peaks of c-ions to the spectrum");
    defaults_.setValidStrings("ions:add_c_ions", {"true","false"});
    
    defaults_.setValue("ions:add_x_ions", "false", "Add peaks of  x-ions to the spectrum");
    defaults_.setValidStrings("ions:add_x_ions", {"true","false"});
    
    defaults_.setValue("ions:add_z_ions", "false", "Add peaks of z-ions (y - NH3) to the spectrum. For ETD, EThcD or ETciD spectra, use ions:add_zp1_ions instead.");
    defaults_.setValidStrings("ions:add_z_ions", {"true","false"});

    defaults_.setValue("ions:add_zp1_ions", "false", "Add peaks of z+1 ions (z-dot, y - NH2) to the spectrum, the main C-terminal fragments of ETD, EThcD and ETciD spectra.");
    defaults_.setValidStrings("ions:add_zp1_ions", {"true","false"});

    defaults_.setValue("ions:electron_ions", "false", "Also index c and z+1 ions, the main fragments of ETD, ECD, EThcD and ETciD spectra, apart from the ion series above: querySpectrum() matches a spectrum against them only when asked to, e.g. for an electron-activated spectrum. Series enabled above are not indexed twice.");
    defaults_.setValidStrings("ions:electron_ions", {"true","false"});
    defaults_.setSectionDescription("ions", "Theoretical ion series toggles");


    defaults_.setValue("precursor:mass_tolerance_lower", 20.0,
                       "Lower-side precursor-mass tolerance (positive magnitude; effective window "
                       "is [-lower, +upper] around the precursor). "
                       "When strongly asymmetric, also review precursor:isotope_error_min.");
    defaults_.setMinFloat("precursor:mass_tolerance_lower", 0.0);
    defaults_.setValue("precursor:mass_tolerance_upper", 20.0,
                       "Upper-side precursor-mass tolerance (positive magnitude).");
    defaults_.setMinFloat("precursor:mass_tolerance_upper", 0.0);
    defaults_.setValue("precursor:mass_tolerance_unit", "ppm", "Unit of precursor mass tolerance.");
    defaults_.setValidStrings("precursor:mass_tolerance_unit", {"ppm", "Da"});

    defaults_.setValue("fragment:mass_tolerance", 10.0, "Fragment mass tolerance");
    std::vector<std::string> fragment_mass_tolerance_unit_valid_strings;
    fragment_mass_tolerance_unit_valid_strings.emplace_back("ppm");
    fragment_mass_tolerance_unit_valid_strings.emplace_back("Da");
    defaults_.setValue("fragment:mass_tolerance_unit", "ppm", "Unit of fragment m");
    defaults_.setValidStrings("fragment:mass_tolerance_unit", fragment_mass_tolerance_unit_valid_strings);

    defaults_.setValue("precursor:min_charge", 2,
                       "min precursor charge. Spectra without a precursor charge are searched with every charge of the "
                       "range; spectra whose recorded charge lies outside of it are not searched.");
    defaults_.setValue("precursor:max_charge", 5, "max precursor charge (see precursor:min_charge)");
    defaults_.setValue("precursor:recorded_charge_outside_range", "skip",
                       "A spectrum whose recorded precursor charge lies outside of precursor:min_charge..max_charge: 'skip' "
                       "(default) does not search it; 'search' searches it at its recorded charge (OpenMS 3.5), up to charge 20.",
                       {"advanced"});
    defaults_.setValidStrings("precursor:recorded_charge_outside_range", {"skip", "search"});

    defaults_.setValue("fragment:min_mz", 150, "Minimal fragment mz for database");
    defaults_.setValue("fragment:max_mz", 2000, "Maximal fragment mz for database");
    defaults_.setValue("fragment:min_ion_index", 2, "Ions with index less than or equal to this value are not added to the fragment index (use 0 to include all ions; 2 skips b1/b2/y1/y2). Low-index ions are often noisy and unreliable.");
    defaults_.setMinInt("fragment:min_ion_index", 0);

    vector<std::string> all_mods;
    ModificationsDB::getInstance()->getAllSearchModifications(all_mods);
    defaults_.setValue("modifications:fixed", std::vector<std::string>{"Carbamidomethyl (C)"}, "Fixed modifications, specified using UniMod (www.unimod.org) terms, e.g. 'Carbamidomethyl (C)'");
    defaults_.setValidStrings("modifications:fixed", ListUtils::create<std::string>(all_mods));
    defaults_.setValue("modifications:variable", std::vector<std::string>{"Oxidation (M)"}, "Variable modifications, specified using UniMod (www.unimod.org) terms, e.g. 'Oxidation (M)'. A terminus and a residue carry one modification each: a variable terminal modification (e.g. 'Acetyl (Protein N-term)', 'Gln->pyro-Glu (N-term Q)') is not searched where a fixed one sits on that terminus (e.g. 'TMT6plex (N-term)'), and a variable residue modification (e.g. 'Glutathione (C)') is not searched where a fixed one sits on that residue (e.g. 'Carbamidomethyl (C)').");
    defaults_.setValidStrings("modifications:variable", ListUtils::create<std::string>(all_mods));
    defaults_.setValue("modifications:variable_max_per_peptide", 2, "Maximum number of residues carrying a variable modification per candidate peptide");

    vector<std::string> all_enzymes;
    ProteaseDB::getInstance()->getAllNames(all_enzymes);
    defaults_.setValue("enzyme", "Trypsin", "Enzyme for digestion");
    defaults_.setValidStrings("enzyme", ListUtils::create<std::string>(all_enzymes));


    defaults_.setValue("peptide:missed_cleavages", 1, "Missed cleavages for digestion");
    defaults_.setValue(
      "peptide:clip_nterm_methionine", "false",
      "Also consider loss of the initial M of a protein. Length and missed-cleavage limits apply to the clipped peptide, "
      "which remains eligible for protein N-terminal variable modifications. Non-specific searches already include these sequences.");
    defaults_.setValidStrings("peptide:clip_nterm_methionine", {"true", "false"});
    defaults_.setValue("peptide:deduplicate", "false",
                       "Index each exact modified peptide once, retaining one representative protein coordinate. "
                       "Callers must recover complete protein mappings separately. In peptide-mass mode, the index holds mother "
                       "peptides; the repeated peptidoforms among the candidates of a spectrum are dropped instead.",
                       {"advanced"});
    defaults_.setValidStrings("peptide:deduplicate", {"true", "false"});
    defaults_.setValue("peptide:enzyme_specificity", "full",
      "Enzyme cleavage specificity required for both peptide termini.\n"
      "  'full' : both termini must be enzyme-specific (canonical, e.g. tryptic).\n"
      "  'semi' : only one terminus needs to be enzyme-specific (semi-tryptic).\n"
      "  'none' : no enzyme constraint at either terminus; every substring of length\n"
      "           [min_size, max_size] is enumerated. This is the canonical setting for\n"
      "           immunopeptidomics (e.g. HLA peptides 8..12mers). For very large search\n"
      "           spaces consider tightening 'peptide:min_size'/'peptide:max_size'.");
    defaults_.setValidStrings("peptide:enzyme_specificity", {"full", "semi", "none"});
    defaults_.setValue("peptide:min_size", 7, "Minimal peptide length for database");
    defaults_.setValue("peptide:max_size", 40, "Maximal peptide length for database (0 = unlimited)");

    defaults_.setValue("peptide:min_mass", 100, "Minimal peptide mass for database");
    defaults_.setValue("peptide:max_mass", 9000, "Maximal peptide mass for database"); //Todo: set unlimited option


    is_build_ = false; // TODO: remove this and build on construction

    //Search-related params

    defaults_.setValue("fragment:min_matched_ions", 5, "Minimal number of matched ions to report a PSM");
    // Default iso range [-2, 0]: Orbitrap/QExactive/tims monoisotopic peak picking
    // fails predominantly *upward* (picks the +1 or +2 isotope instead of the true
    // monoisotopic). The query matches observed mass + isotope_error * C13C12, so an
    // upward mispick needs a negative isotope error. Symmetric ranges like [-1, +1]
    // waste a query slot on the rare downward mispick. Matches the MetaMorpheus/MSFragger
    // defaults (0, +1, +2 there, counted as observed minus theoretical).
    defaults_.setValue("precursor:isotope_error_min", -2,
                       "Minimum precursor isotope error searched, in 13C spacings (1.00336 Da) added to the observed "
                       "precursor mass: -1 finds a peptide whose first 13C isotope peak was selected as the precursor.");
    defaults_.setValue("precursor:isotope_error_max", 0,
                       "Maximum precursor isotope error searched, with the sign of precursor:isotope_error_min: +1 finds "
                       "a peptide whose precursor was selected one 13C spacing below its monoisotopic peak.");

    defaults_.setValue("low_memory", "false",
      "Non-specific searches (peptide:enzyme_specificity=none; ignored otherwise): index the peptide masses, as the "
      "prefixes of one mother peptide per protein position, instead of the fragments of every peptidoform, and "
      "generate the fragments of the peptidoforms in the precursor window at query time. Finds the same candidates "
      "with the same numbers of matched fragments with a fraction of the memory, but takes more time per spectrum, "
      "the more the wider the precursor window.");
    defaults_.setValidStrings("low_memory", {"true", "false"});

    defaults_.setValue("gpu", "off", "Find the candidates on the GPU, if built with a GPU backend (CUDA: the NVIDIA device with the most "
                                      "free memory; if CUDA_VISIBLE_DEVICES is set, among those it names, with the others of them "
                                      "that nobody else uses; Metal: the GPU of an Apple silicon Mac), with the results of the CPU. 'auto': open searches, and closed searches from 3.5*10^8 fragments by an "
                                      "upper bound (build() then indexes no fragments on the host); on the CPU if no device has the memory. "
                                      "'always': every closed search, on the device alone; an error if no device has the memory. 'off': never. "
                                      "Where a closed search leaves the fragments out, only the queries that are given the FASTA entries find candidates.");
    defaults_.setValidStrings("gpu", {"auto", "always", "off"});
    
    defaults_.setValue("fragment:max_charge", 2, "max fragment charge");
    defaults_.setValue("scoring:max_candidates_per_spectrum", 50, "The number of initial hits for which we calculate a score");
    defaults_.setSectionDescription("scoring", "Search/Scoring Limits");

    //defaults from the searchEngine that are not needed for this class, but otherwise we would generate a warning
    defaults_.setValue("decoys", "false", "Should decoys be generated?");
    defaults_.setValidStrings("decoys", {"true","false"} );
    defaults_.setValue("annotate:PSM",  std::vector<std::string>{"ALL"}, "Annotations added to each PSM.");
    // Kept in sync with VerSEAlgorithm's own "annotate:PSM" valid-strings list
    // (VerSEAlgorithm.cpp) — both declare this parameter since the merged Search:
    // subtree is passed down to FragmentIndex as well.
    defaults_.setValidStrings("annotate:PSM",
                              std::vector<std::string>{
                                "ALL",
                                Constants::UserParam::FRAGMENT_ERROR_MEDIAN_PPM_USERPARAM,
                                Constants::UserParam::PRECURSOR_ERROR_PPM_USERPARAM,
                                Constants::UserParam::MATCHED_PREFIX_IONS_FRACTION,
                                Constants::UserParam::MATCHED_SUFFIX_IONS_FRACTION,
                                Constants::UserParam::NUM_MATCHED_PEAKS,
                                Constants::UserParam::MATCHED_PREFIX_IONS,
                                Constants::UserParam::MATCHED_SUFFIX_IONS,
                                Constants::UserParam::LONGEST_PEPTIDE_ION_SEQUENCE,
                                Constants::UserParam::MATCHED_ION_CURRENT,
                                Constants::UserParam::FRAGMENT_ANNOTATION_USERPARAM,
                                Constants::UserParam::HYPERSCORE_ZSCORE,
                                Constants::UserParam::LN_NUM_CANDIDATES,
                                Constants::UserParam::MATCHED_ION_CURRENT_FRACTION,
                                Constants::UserParam::COMPLEMENTARY_IONS_FRACTION}
    );
    defaults_.setValue("report:top_hits", 1, "Maximum number of top scoring hits per spectrum that are reported.");
    defaults_.setSectionDescription("report", "Reporting Options");
    defaults_.setValue("peptide:motif", "", ""); // description: restrictSearchParameters()
    defaults_.setSectionDescription("peptide", "Peptide Options");
    restrictSearchParameters(defaults_);

    defaultsToParam_();
}

  void FragmentIndex::updateMembers_()
  {
    // checkSearchParameters(), with the motif compiled once
    checkSearchRanges(param_);
    peptide_motif_ = compileMotif(param_.getValue("peptide:motif").toString());

    add_b_ions_ = param_.getValue("ions:add_b_ions").toBool();
    add_y_ions_ = param_.getValue("ions:add_y_ions").toBool();
    add_a_ions_ = param_.getValue("ions:add_a_ions").toBool();
    add_c_ions_ = param_.getValue("ions:add_c_ions").toBool();
    add_x_ions_ = param_.getValue("ions:add_x_ions").toBool();
    add_z_ions_ = param_.getValue("ions:add_z_ions").toBool();
    add_zp1_ions_ = param_.getValue("ions:add_zp1_ions").toBool();
    electron_ions_ = param_.getValue("ions:electron_ions").toBool();
    digestion_enzyme_ = param_.getValue("enzyme").toString();
    clip_nterm_methionine_ = param_.getValue("peptide:clip_nterm_methionine").toBool();
    enzyme_specificity_ = EnzymaticDigestion::getSpecificityByName(
      param_.getValue("peptide:enzyme_specificity").toString());
    missed_cleavages_ = param_.getValue("peptide:missed_cleavages");
    peptide_min_mass_ = param_.getValue("peptide:min_mass");
    peptide_max_mass_ = param_.getValue("peptide:max_mass");
    peptide_min_length_ = param_.getValue("peptide:min_size");
    peptide_max_length_ = param_.getValue("peptide:max_size");
    fragment_min_mz_ = param_.getValue("fragment:min_mz");
    fragment_max_mz_ = param_.getValue("fragment:max_mz");
    min_ion_index_ = param_.getValue("fragment:min_ion_index");
    
    precursor_mass_tolerance_lower_ = param_.getValue("precursor:mass_tolerance_lower");
    precursor_mass_tolerance_upper_ = param_.getValue("precursor:mass_tolerance_upper");
    precursor_mass_tolerance_unit_ppm_ = param_.getValue("precursor:mass_tolerance_unit").toString() == "ppm";
    fragment_mz_tolerance_ = param_.getValue("fragment:mass_tolerance");
    fragment_mz_tolerance_unit_ppm_ = param_.getValue("fragment:mass_tolerance_unit").toString() == "ppm";

    modifications_fixed_ = ListUtils::toStringList<std::string>(param_.getValue("modifications:fixed"));
    modifications_variable_ = ListUtils::toStringList<std::string>(param_.getValue("modifications:variable"));
    max_variable_mods_per_peptide_ = param_.getValue("modifications:variable_max_per_peptide");

    min_matched_peaks_ = param_.getValue("fragment:min_matched_ions");
    min_isotope_error_ = param_.getValue("precursor:isotope_error_min");
    max_isotope_error_ = param_.getValue("precursor:isotope_error_max");
    min_precursor_charge_ = param_.getValue("precursor:min_charge");
    search_outside_charges_ = param_.getValue("precursor:recorded_charge_outside_range").toString() == "search";
    max_precursor_charge_ = param_.getValue("precursor:max_charge");
    max_fragment_charge_ = param_.getValue("fragment:max_charge");
    max_processed_hits_ = param_.getValue("scoring:max_candidates_per_spectrum");
    deduplicate_ = param_.getValue("peptide:deduplicate").toBool();

    // low_memory applies to non-specific searches only
    is_peptide_mass_mode_ = param_.getValue("low_memory").toBool() && enzyme_specificity_ == EnzymaticDigestion::SPEC_NONE;

    if (isOpenSearchMode_())
    {
      OPENMS_LOG_WARN << "[FragmentIndex] Open-search mode auto-triggered: window [-"
                      << precursor_mass_tolerance_lower_ << ", +"
                      << precursor_mass_tolerance_upper_ << "] "
                      << (precursor_mass_tolerance_unit_ppm_ ? "ppm" : "Da")
                      << " exceeds threshold. Isotope-error iteration collapses to [0, 0]."
                      << std::endl;
    }

    // Re-initialize modification tables to reflect the current
    // modifications_fixed_ / modifications_variable_ values.
    // Reset the guard so initModificationTables_() re-runs unconditionally.
    mod_tables_initialized_ = false;
    initModificationTables_();

    // Peptide-mass mode: precompute the Σ_delta enumeration for the query path.
    //   baseline:            ANYWHERE + N_TERM + C_TERM variable mods
    //   with_prot_nterm:     baseline + PROTEIN_N_TERM variable mods
    //   with_prot_cterm:     baseline + PROTEIN_C_TERM variable mods
    // Fragment-mode queries never consult these; populated unconditionally (cheap)
    // so that switching low_memory at runtime does not require a rebuild.
    sigma_delta_set_ = computeSigmaDeltaSet_(false, false);
    sigma_delta_set_with_prot_nterm_ = computeSigmaDeltaSet_(true, false);
    sigma_delta_set_with_prot_cterm_ = computeSigmaDeltaSet_(false, true);
    zero_sigma_subsets_ = nonemptyZeroSigmaSubsetExists_();

    // The shifts at which querySpectrumPeptideMasses_() looks up prefixes: all sums of at most variable_max_per_peptide
    // deltas, protein-terminal modifications included (of either terminus or both: a peptide may span a protein)
    {
      constexpr double shift_tolerance = 2e-4; // above the Σ matching tolerance of querySpectrumPeptideMasses_() (1e-4 Da)
      const auto near = [](const std::vector<double>& values, double v)
      {
        return std::any_of(values.begin(), values.end(), [v](double x) { return std::abs(x - v) <= shift_tolerance; });
      };
      const std::vector<std::vector<double>> levels = modShiftLevels_(true, true);
      mod_shifts_.clear();
      for (double sigma : computeSigmaDeltaSet_(true, true))
      {
        ModShift_ shift{sigma, !near(sigma_delta_set_, sigma), 0};
        while (shift.min_mods < levels.size() && !near(levels[shift.min_mods], sigma)) ++shift.min_mods;
        mod_shifts_.push_back(shift);
      }
      min_mod_shift_ = mod_shifts_.front().sigma; // ascending, with 0
      max_mod_shift_ = mod_shifts_.back().sigma;
    }

    const size_t largest_set = std::max({sigma_delta_set_.size(),
                                          sigma_delta_set_with_prot_nterm_.size(),
                                          sigma_delta_set_with_prot_cterm_.size()});
    if (is_peptide_mass_mode_ && largest_set > 64)
    {
      OPENMS_LOG_WARN << "[FragmentIndex] The peptide-mass mode Σ_delta set has "
                      << largest_set << " entries — query performance will "
                      << "scale linearly with this. Consider reducing "
                      << "modifications:variable or variable_max_per_peptide.\n";
    }
    if (is_peptide_mass_mode_ && isOpenSearchMode_())
    {
      OPENMS_LOG_WARN << "[FragmentIndex] The peptide-mass mode realizes and scores every sub-peptide in the precursor window. With an "
                      << "open-search window these are a large part of the database: expect a slow search.\n";
    }
  }

  bool FragmentIndex::isBuild() const
  {
    return is_build_;
  }

  const vector<FragmentIndex::Peptide>& FragmentIndex::getPeptides() const
  {
    return fi_peptides_;
  }

  bool FragmentIndex::isBuiltFrom(std::span<const FASTAFile::FASTAEntry> fasta_entries) const
  {
    if (!is_build_ || is_peptide_mass_mode_ || protein_lengths_.size() != fasta_entries.size()) return false;
    bool same_lengths = true;
#pragma omp parallel for schedule(static) reduction(&& : same_lengths)
    for (SignedSize i = 0; i < static_cast<SignedSize>(fasta_entries.size()); ++i)
    {
      same_lengths = same_lengths && protein_lengths_[i] == fasta_entries[i].sequence.size();
    }
    return same_lengths;
  }

  bool FragmentIndex::hasProteinOccurrences(std::span<const FASTAFile::FASTAEntry> fasta_entries) const
  {
    if (occurrences_lost_ || !isBuiltFrom(fasta_entries)) return false;
    // The configured modifications themselves (not the tables built from them): a protein-terminal one, fixed or
    // variable, may make the entries of a span depend on its position in the protein.
    for (const StringList* mods : {&modifications_fixed_, &modifications_variable_})
    {
      for (const auto& mod_residue : ModifiedPeptideGenerator::getModifications(*mods).val)
      {
        const ResidueModification::TermSpecificity term = mod_residue.first->getTermSpecificity();
        if (term == ResidueModification::PROTEIN_N_TERM || term == ResidueModification::PROTEIN_C_TERM) return false;
      }
    }
    return true;
  }

  void FragmentIndex::getProteinOccurrences(Size peptide_idx, std::span<const FASTAFile::FASTAEntry> fasta_entries,
                                            std::vector<std::pair<UInt32, UInt32>>& occurrences) const
  {
    const Size first_new = occurrences.size();
    const Peptide& peptide = fi_peptides_[peptide_idx];
    const float mz = peptide.precursor_mz_;
    const size_t length = peptide.sequence_.second;
    const char* residues = fasta_entries[peptide.protein_idx].sequence.data() + peptide.sequence_.first;
    // The entries of the spans with these residues and slots: same precursor_mz_ (bitwise), length, mod_bitmask_ and
    // residues, in the run of equal precursor_mz_ around peptide_idx (fi_peptides_ is sorted by precursor_mz_).
    if (deduplicate_)
    {
      // That is the entry itself: such entries are one peptidoform (if hasProteinOccurrences()), of which build()
      // kept one. Not walking the run saves most of the time here: an unspecific digest has about a thousand entries
      // of equal precursor_mz_ (peptides of the same composition), each a cache miss.
      occurrences.emplace_back(peptide.protein_idx, peptide.sequence_.first);
    }
    else
    {
      size_t first = peptide_idx;
      while (first > 0 && fi_peptides_[first - 1].precursor_mz_ == mz) --first;
      for (size_t i = first; i < fi_peptides_.size() && fi_peptides_[i].precursor_mz_ == mz; ++i)
      {
        const Peptide& entry = fi_peptides_[i];
        if (entry.sequence_.second == length && entry.mod_bitmask_ == peptide.mod_bitmask_
            && std::memcmp(fasta_entries[entry.protein_idx].sequence.data() + entry.sequence_.first, residues, length) == 0)
        {
          occurrences.emplace_back(entry.protein_idx, entry.sequence_.first);
        }
      }
    }
    // The occurrences of its peptidoform that peptide:deduplicate removed (removed_occurrences_ is ordered by the kept
    // entry). A span with several entries of the peptidoform (a modification configured fixed and variable renders
    // alike) is listed once.
    const UInt32 kept = static_cast<UInt32>(peptide_idx);
    const auto removed_begin = std::lower_bound(removed_occurrences_.begin(), removed_occurrences_.end(), kept,
      [](const RemovedOccurrence& occurrence, const UInt32 index) { return occurrence.peptide_idx < index; });
    const Size first_removed = occurrences.size();
    for (auto it = removed_begin; it != removed_occurrences_.end() && it->peptide_idx == kept; ++it)
    {
      occurrences.emplace_back(it->protein_idx, it->start);
    }
    // the spans that generatePeptides() gave no entries since the span of this entry or of one of its removed
    // occurrences has the same residues and context. Not those of the other entries found above: with protein-terminal
    // modifications, an equal mod_bitmask_ there can stand for another peptidoform, whose repeats build() would have
    // assigned to that entry.
    const Size end = occurrences.size();
    appendSpanRepeats_(peptide.protein_idx, peptide.sequence_.first, peptide.sequence_.second, occurrences);
    for (Size k = first_removed; k < end; ++k)
    {
      appendSpanRepeats_(occurrences[k].first, static_cast<uint16_t>(occurrences[k].second), static_cast<uint16_t>(length), occurrences);
    }
    std::sort(occurrences.begin() + first_new, occurrences.end());
    occurrences.erase(std::unique(occurrences.begin() + first_new, occurrences.end()), occurrences.end());
  }

  void FragmentIndex::appendSpanRepeats_(UInt32 protein, uint16_t start, uint16_t length, std::vector<std::pair<UInt32, UInt32>>& occurrences) const
  {
    const auto key = [](const SpanRepeat_& r) { return std::make_tuple(r.kept_protein, r.kept_start, r.length); };
    const auto wanted = std::make_tuple(protein, start, length);
    auto it = std::lower_bound(span_repeats_.begin(), span_repeats_.end(), wanted,
                               [&key](const SpanRepeat_& r, const decltype(wanted)& w) { return key(r) < w; });
    for (; it != span_repeats_.end() && key(*it) == wanted; ++it) occurrences.emplace_back(it->protein, it->start);
  }

  std::vector<FragmentIndex::RemovedOccurrence> FragmentIndex::getRemovedOccurrences() const
  {
    if (span_repeats_.empty()) return removed_occurrences_;
    // per kept entry: the removed occurrences and the repeats of its span and of theirs, in (protein, start) order,
    // the order of the entries that the deduplication in build() alone would have removed
    std::vector<RemovedOccurrence> all;
    std::vector<std::pair<UInt32, UInt32>> occurrences;
    auto removed = removed_occurrences_.cbegin();
    for (Size idx = 0; idx < fi_peptides_.size(); ++idx)
    {
      const Peptide& peptide = fi_peptides_[idx];
      occurrences.clear();
      for (; removed != removed_occurrences_.cend() && removed->peptide_idx == idx; ++removed) occurrences.emplace_back(removed->protein_idx, removed->start);
      const Size num_removed = occurrences.size();
      appendSpanRepeats_(peptide.protein_idx, peptide.sequence_.first, peptide.sequence_.second, occurrences);
      for (Size k = 0; k < num_removed; ++k)
      {
        appendSpanRepeats_(occurrences[k].first, static_cast<uint16_t>(occurrences[k].second), peptide.sequence_.second, occurrences);
      }
      std::sort(occurrences.begin(), occurrences.end());
      for (const auto& [protein, start] : occurrences)
      {
        all.push_back({static_cast<UInt32>(idx), protein, static_cast<uint16_t>(start)});
      }
    }
    return all;
  }

}
