// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer:  $
// $Authors: Raphael Förster $
// --------------------------------------------------------------------------

#include <OpenMS/ANALYSIS/ID/VERSE/VerSEAlgorithm.h>
#include "VerSEImpl.h"

#include <OpenMS/ANALYSIS/ID/CoIsolationDetector.h>
#include <OpenMS/ANALYSIS/ID/FragmentIndex.h>
#include <OpenMS/ANALYSIS/ID/VERSE/VerSEResources.h>
#include <OpenMS/ANALYSIS/ID/OpenSearchModificationAnalysis.h>
// Not guarded: header-only constants with no ONNX dependency, needed to register the same
// 'peptdeep:instrument' values in either build.
#include <OpenMS/ML/PEPTDEEP/PeptDeepUtils.h>
#include <OpenMS/CHEMISTRY/ModificationsDB.h>
#include <OpenMS/CHEMISTRY/ProteaseDB.h>
#include <OpenMS/CHEMISTRY/ResidueModification.h>
#include <OpenMS/CONCEPT/Constants.h>
#include <OpenMS/SYSTEM/StopWatch.h>
#include <OpenMS/SYSTEM/File.h>
#include <OpenMS/SYSTEM/PathUtils.h>
#include <OpenMS/DATASTRUCTURES/Param.h>
#include <OpenMS/FORMAT/FASTAFile.h>
#include <OpenMS/FORMAT/FileHandler.h>
#include <OpenMS/CONCEPT/LogStream.h>
#include <OpenMS/DATASTRUCTURES/ListUtils.h>
#include <OpenMS/METADATA/PeptideIdentificationList.h>
#include <OpenMS/METADATA/ProteinIdentification.h>
#include <OpenMS/KERNEL/MSExperiment.h>
#include <OpenMS/KERNEL/MSSpectrum.h>
#include <OpenMS/KERNEL/StandardTypes.h>
#include <OpenMS/PROCESSING/DEISOTOPING/Deisotoper.h>

#include <algorithm>
#include <OpenMS/SYSTEM/TempFiles.h>
#include <cmath>
#include <fstream>
#include <functional>
#include <future>
#include <deque>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <set>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_set>
#include <utility>

#ifdef _OPENMP
  #include <omp.h>
#endif
#ifdef __GLIBC__
  #include <malloc.h>
#endif

using namespace std;

namespace OpenMS
{
  using namespace Internal::VerSEAlgorithmHelpers;

  VerSEAlgorithm::VerSEAlgorithm() :
    DefaultParamHandler("VerSEAlgorithm"),
    ProgressLogger()
  {
    defaults_.setValue("precursor:mass_tolerance_lower", 10.0,
                       "Lower-side precursor-mass tolerance (positive magnitude; effective window "
                       "is [-lower, +upper] around the precursor). "
                       "When strongly asymmetric, also review precursor:isotope_error_min.");
    defaults_.setMinFloat("precursor:mass_tolerance_lower", 0.0);
    defaults_.setValue("precursor:mass_tolerance_upper", 10.0,
                       "Upper-side precursor-mass tolerance (positive magnitude).");
    defaults_.setMinFloat("precursor:mass_tolerance_upper", 0.0);
    defaults_.setValue("precursor:mass_tolerance_unit", "ppm", "Unit of precursor mass tolerance.");
    defaults_.setValidStrings("precursor:mass_tolerance_unit", {"ppm", "Da"});

    defaults_.setValue("precursor:min_charge", 2,
                       "Minimum precursor charge to be considered. Spectra without a precursor charge are searched with every "
                       "charge of the range; spectra whose recorded charge lies outside of it are searched at that charge, or "
                       "not at all with precursor:recorded_charge_outside_range 'skip'.");
    defaults_.setValue("precursor:max_charge", 5, "Maximum precursor charge to be considered (see precursor:min_charge).");
    defaults_.setValue("precursor:recorded_charge_outside_range", "skip",
                       "A spectrum whose recorded precursor charge lies outside of precursor:min_charge..max_charge: 'skip' "
                       "(the default, as OpenMS develop since #10713) does not search it; 'search' (the behaviour before #10713) "
                       "searches it at its recorded charge, up to charge 20. Spectra without a recorded charge are searched with every charge of the range.",
                       {"advanced"});
    defaults_.setValidStrings("precursor:recorded_charge_outside_range", {"search", "skip"});

    defaults_.setSectionDescription("precursor",
      "Precursor (Parent Ion) Options. mass_tolerance_lower/_upper are positive magnitudes "
      "applied as [-lower, +upper] around the precursor mass.");

    defaults_.setValue("fragment:mass_tolerance", 20.0, "Fragment mass tolerance");

    std::vector<std::string> fragment_mass_tolerance_unit_valid_strings;
    fragment_mass_tolerance_unit_valid_strings.emplace_back("ppm");
    fragment_mass_tolerance_unit_valid_strings.emplace_back("Da");

    defaults_.setValue("fragment:mass_tolerance_unit", "ppm", "Unit of fragment m");
    defaults_.setValidStrings("fragment:mass_tolerance_unit", fragment_mass_tolerance_unit_valid_strings);

    defaults_.setValue("fragment:deisotope", "auto", "MS2 deisotoping (single-charge deconvolution) before searching. 'auto' deisotopes only when the fragment tolerance is within the high-resolution deisotoper range (<= 0.1 Da / <= 100 ppm) and skips it for low-resolution (e.g. ion-trap CID) data; 'true' always deisotopes (requires a high-resolution fragment tolerance); 'false' never deisotopes.");
    defaults_.setValidStrings("fragment:deisotope", {"auto", "true", "false"});
    defaults_.setValue("fragment:deisotope_min_peaks", 2,
                       "Minimum number of peaks, the monoisotopic peak included, of an isotope envelope that MS2 deisotoping "
                       "collapses into its monoisotopic peak. With 2 (Sage-like), an ion whose M+2 peak is lost in the noise loses its "
                       "M+1 peak too, so the M+1 peak no longer takes a place in the per-window peak quota, and a multiply charged ion "
                       "seen with two isotope peaks is converted to charge 1; in dense spectra (e.g. timsTOF) more of the two-peak "
                       "multiply charged envelopes are chance pairs. 3 is the earlier behaviour.",
                       {"advanced"});
    defaults_.setMinInt("fragment:deisotope_min_peaks", 2);
    defaults_.setMaxInt("fragment:deisotope_min_peaks", 10);
    defaults_.setValue("fragment:deisotope_charge_cap", "precursor",
                       "Fragment charges that MS2 deisotoping tries. 'precursor' tries charges up to the precursor charge, but at most 3 "
                       "(1-3 when the precursor charge is unknown): a fragment cannot carry more charges than its precursor, so a chance "
                       "peak 1/3 Th above an ion of a 2+ precursor cannot turn the ion into a '3+' envelope at a wrong m/z. This is "
                       "Sage-like; Sage caps at the precursor charge without the limit of 3 and counts an unknown charge as 3. 'none' "
                       "tries charges 1-3 in every spectrum (the earlier behaviour).",
                       {"advanced"});
    defaults_.setValidStrings("fragment:deisotope_charge_cap", {"precursor", "none"});
    defaults_.setValue("fragment:deisotope_sum_intensity", "true",
                       "Give the monoisotopic peak of each isotope envelope the summed intensity of the envelope (Sage-like). "
                       "'false' keeps the monoisotopic peak's own intensity (the earlier behaviour).",
                       {"advanced"});
    defaults_.setValidStrings("fragment:deisotope_sum_intensity", {"true", "false"});


    defaults_.setValue("fragment:min_mz", 150, "Minimal fragment mz for database");
    defaults_.setValue("fragment:max_mz", 2000, "Maximal fragment mz for database");
    defaults_.setValue("fragment:min_ion_index", 2, "Ions with index less than or equal to this value are not added to the fragment index (use 0 to include all ions; 2 skips b1/b2/y1/y2). Low-index ions are often noisy and unreliable.");
    defaults_.setMinInt("fragment:min_ion_index", 0);

    defaults_.setValue("peaks:keep_n", 0, "Maximum number of MS2 peaks kept per spectrum (NLargest) before scoring. 0 = auto: a resolution-aware cap (~400 for high-res, ~80 at 0.5 Da, floor 60) that avoids the spurious low-resolution fragment matching which otherwise inflates HyperScore for targets and decoys alike. Set an explicit value to override (e.g. 400 for the legacy behavior). fragment:min_matched_ions counts the matches among the kept peaks: a small value (e.g. 25-50) reports fewer PSMs.", {"advanced"});
    defaults_.setMinInt("peaks:keep_n", 0);
    defaults_.setValue("peaks:window_top", 20, "Maximum number of MS2 peaks kept per 100 Da window (WindowMower) before scoring. fragment:min_matched_ions counts the matches among the kept peaks.", {"advanced"});
    defaults_.setMinInt("peaks:window_top", 1);
    defaults_.setValue(
      "fragment:query_spectrum", "processed",
      "The peaks of a spectrum with which the fragment index is searched for candidates. 'processed' (the default): the filtered peaks, "
      "those that are scored in any case: after deisotoping (fragment:deisotope), at most peaks:window_top per 100 Da and peaks:keep_n "
      "per spectrum (by default 20 and, for high-resolution fragments, 400). 'raw': all peaks of positive intensity as measured, before "
      "deisotoping and filtering, so that spectra whose matching fragments are not among the filtered peaks still get candidates. It "
      "costs an additional peak list per spectrum and more fragment matches and, with large databases, identifications: chance matches "
      "of the many peaks fill the scoring:max_candidates_per_spectrum places, and the correct peptide is dropped before it is scored. "
      "'auto' (the default of ProSE and of VerSE before 1.0.3): 'raw' for high-resolution fragments (<= 0.1 Da / <= 100 ppm), "
      "'processed' otherwise. Scoring always uses the filtered peaks, and a candidate still needs fragment:min_matched_ions matches "
      "among them.",
      {"advanced"});
    defaults_.setValidStrings("fragment:query_spectrum", {"auto", "raw", "processed"});
    defaults_.setValue("peaks:window_type", "auto",
                       "Local peak filtering. 'auto' uses jump_full for high-resolution fragments (<= 0.1 Da / <= 100 ppm), "
                       "preserving the strongest peaks even in a short final 100 Da window, and legacy jump filtering otherwise. "
                       "'jump' scales the last window's peak quota by its observed width; 'jump_full' keeps the full quota in every window.",
                       {"advanced"});
    defaults_.setValidStrings("peaks:window_type", {"auto", "jump", "jump_full"});

    defaults_.setSectionDescription("fragment", "Fragments (Product Ion) Options");

    vector<std::string> all_mods;
    ModificationsDB::getInstance()->getAllSearchModifications(all_mods);

    defaults_.setValue("modifications:fixed", std::vector<std::string>{"Carbamidomethyl (C)"}, "Fixed modifications, specified using UniMod (www.unimod.org) terms, e.g. 'Carbamidomethyl (C)'");
    defaults_.setValidStrings("modifications:fixed", ListUtils::create<std::string>(all_mods));
    defaults_.setValue("modifications:variable", std::vector<std::string>{"Oxidation (M)"}, "Variable modifications, specified using UniMod (www.unimod.org) terms, e.g. 'Oxidation (M)'. A terminus and a residue carry one modification each: a variable terminal modification (e.g. 'Acetyl (Protein N-term)', 'Gln->pyro-Glu (N-term Q)') is not searched where a fixed one sits on that terminus (e.g. 'TMT6plex (N-term)'), and a variable residue modification (e.g. 'Glutathione (C)') is not searched where a fixed one sits on that residue (e.g. 'Carbamidomethyl (C)').");
    defaults_.setValidStrings("modifications:variable", ListUtils::create<std::string>(all_mods));
    defaults_.setValue("modifications:variable_max_per_peptide", 2, "Maximum number of residues carrying a variable modification per candidate peptide");
    defaults_.setSectionDescription("modifications", "Modifications Options");

    vector<std::string> all_enzymes;
    ProteaseDB::getInstance()->getAllNames(all_enzymes);

    defaults_.setValue("enzyme", "Trypsin", "The enzyme used for peptide digestion.");
    defaults_.setValidStrings("enzyme", ListUtils::create<std::string>(all_enzymes));

    defaults_.setValue("decoys", "auto",
      "Decoy handling for target-decoy FDR. "
      "'auto': ensure decoys are available — reuse decoys already present in the database "
      "(marker auto-detected, prefix or suffix) or generate them if none are found. Supplied decoys are reused only "
      "at 0.5 to 2 decoys per target protein: target-decoy FDR needs about one decoy per target, so a database with "
      "far fewer or more is refused (use 'generate'). "
      "'generate': always (re)generate decoys from the target proteins (any pre-existing "
      "decoys are removed first to avoid decoy-of-decoy entries). "
      "'ignore': search the target proteins only — any decoys present in the database are removed.");
    defaults_.setValidStrings("decoys", {"auto","generate","ignore"} );

    defaults_.setValue("decoy_prefix", "DECOY_", "Accession prefix prepended to decoy proteins when VerSE generates them (modes 'auto' without existing decoys, and 'generate'). Pre-existing decoys in the database are detected automatically (any common marker, used as prefix or suffix) and do not require this setting. If the decoys of the database have an uncommon marker, set it to this marker: a database in which at least half of the entries are the reverse of another one, but have no known marker, is refused.", {"advanced"});
    defaults_.setValue("decoy_method", "reverse",
      "How VerSE generates decoys (decoys 'generate', or 'auto' with a database without decoys). 'reverse' (VerSEAlgorithm's "
      "default; the VerSE tool's default is 'keep_termini'): "
      "every enzymatic segment of the protein is reversed except its last residue (the last segment entirely), an "
      "initial Met stays first with peptide:clip_nterm_methionine. 'keep_termini': the construction of OpenMS "
      "DecoyDatabase (method reverse, Decoy:keepPeptideNTerm/keepPeptideCTerm true) with the search enzyme and as "
      "Decoy:non_shuffle_pattern the residues that the enzyme's cleavage rule names and P (K, R, X and P for Trypsin and "
      "Trypsin/P, for Trypsin/P the decoys of 'K,P,R'; F, Y, W, L, J, X and P for Chymotrypsin): in every segment of a "
      "digest without missed cleavages, the first and the last residue and every one of these residues stay in place and "
      "the rest is reversed. The decoys then have the cleavage sites of their targets, and every target peptide has a "
      "decoy with the same start, length, mass and cleavage sites: also every protein N-terminal and Met-clipped one, so "
      "that peptide:clip_nterm_methionine and protein N-terminal modifications add the same number of target and decoy "
      "candidates (except peptides that equal their decoy, e.g. made of short segments or of residues kept in place only; "
      "and modifications specific to a peptide's first residue, e.g. pyro-Glu on an N-terminal Q, apply to the target and "
      "its decoy alike only where that residue is kept in place). Semi- or non-specific digestion: as 'reverse'. A "
      "warning names the decoys whose cleavage sites differ from the target's (none with the enzymes of OpenMS). No "
      "effect on decoys taken from the database (decoys 'auto' with decoys in it). The results differ from "
      "'reverse'.", {"advanced"});
    defaults_.setValidStrings("decoy_method", {"reverse", "keep_termini"});
    defaults_.setValue("decoy_parity_report", "false",
      "Diagnostic: log the candidate counts of the fragment index per label (target, decoy) and subclass (internal, "
      "protein N-terminal with and without initial M, Met-clipped; and their protein N-terminally acetylated occurrences, "
      "none with a fixed N-terminal modification such as TMT, which leaves no room for a variable one), and a "
      "checksum of generated decoys. Chunked searches omit the candidate counts. Output unchanged.",
      {"advanced"});
    defaults_.setValidStrings("decoy_parity_report", {"true", "false"});

    defaults_.setValue("annotate:PSM",  std::vector<std::string>{"ALL"}, "Annotations added to each PSM.");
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

    defaults_.setValue("annotate:self_trained_ion_priors", "true",
      "Learn per-run fragment ion likelihoods from the confident PSMs of each file and add the Percolator features of "
      "annotate:ion_prior_features to every hit. The spectra are split into two halves "
      "by scan parity. Each half trains a model on its rank-one target hits at target-decoy competition q <= "
      "annotate:ion_prior_train_fdr of the native score (their reversed sequences on the same spectra are the noise "
      "model), and every hit is scored by the model of the other half, so no PSM is scored by a model that saw its "
      "spectrum or its label. Needs annotate:ion_prior_min_psms training PSMs in each half, otherwise the features are 0. "
      "Not applied to target-only searches (decoys=ignore), which get no features. Native scores and candidate selection "
      "are unchanged. Independent of annotate:PSM.", {"advanced"});
    defaults_.setValidStrings("annotate:self_trained_ion_priors", {"true", "false"});
    defaults_.setValue("annotate:ion_prior_model", "rich",
      "Contexts and outcomes of the ion priors. Both keep the ion series a/b, x/y, c and z apart (c and z ions are scored "
      "for electron-activated spectra, see ions:by_activation). 'rich': ion series, precursor charge, fragment charge, relative position, "
      "the residues at the cleavage site (bond before P, bond after D or E) and whether the complementary singly charged "
      "ion matched; outcome: intensity rank x mass error (|error| / tolerance below 0.25, below 0.5, up to 1). 'basic': "
      "ion series, precursor charge, fragment charge and relative position; outcome: intensity rank.", {"advanced"});
    defaults_.setValidStrings("annotate:ion_prior_model", {"rich", "basic"});
    defaults_.setValue("annotate:ion_prior_peaks", "all",
      "Peaks the ion priors rank and match. 'all': every peak after deisotoping, before the peaks:window_top and "
      "peaks:keep_n filters, so weak fragment ions count as evidence for the model without entering HyperScore. "
      "'scored': the peaks that are scored.", {"advanced"});
    defaults_.setValidStrings("annotate:ion_prior_peaks", {"all", "scored"});
    defaults_.setValue("annotate:ion_prior_max_fragment_charge", 2,
      "Highest fragment charge of the ions of the ion priors; capped at the precursor charge - 1 (at least 1).", {"advanced"});
    defaults_.setMinInt("annotate:ion_prior_max_fragment_charge", 1);
    defaults_.setValue("annotate:ion_prior_train_fdr", 0.01,
      "Target-decoy competition q-value threshold selecting the training PSMs of annotate:self_trained_ion_priors.", {"advanced"});
    defaults_.setMinFloat("annotate:ion_prior_train_fdr", 0.0);
    defaults_.setMaxFloat("annotate:ion_prior_train_fdr", 1.0);
    defaults_.setValue("annotate:ion_prior_min_psms", 100,
      "Minimum number of training PSMs of annotate:self_trained_ion_priors in each half of the spectra; with fewer, the "
      "features are 0.", {"advanced"});
    defaults_.setMinInt("annotate:ion_prior_min_psms", 1);
    defaults_.setValue("annotate:ion_prior_features",
      std::vector<std::string>{Constants::UserParam::ION_PRIOR_LLR, Constants::UserParam::ION_PRIOR_EXPLAINED},
      "Features of annotate:self_trained_ion_priors written to every hit and listed for Percolator: "
      "ion_prior_llr (summed log-likelihood ratio of the ion outcomes, signal vs reversed noise), ion_prior_explained "
      "(share of the predicted ion presence that was observed), ion_prior_topk_observed (share of the 6 ions most likely "
      "present that were observed).", {"advanced"});
    defaults_.setValidStrings("annotate:ion_prior_features",
      std::vector<std::string>{Constants::UserParam::ION_PRIOR_LLR, Constants::UserParam::ION_PRIOR_EXPLAINED,
                               Constants::UserParam::ION_PRIOR_TOPK_OBSERVED});

    defaults_.setValue("annotate:local_fragment_evidence", "true",
      "Add chance_match_surprise and mass_competition_evidence annotations and Percolator features. "
      "Uses local peak density and alternative intact/neutral-loss fragment assignments. "
      "Retains an additional peak list before window/top-N filtering, increasing memory use. "
      "Does not change native scores or candidate selection. Independent of annotate:PSM.", {"advanced"});
    defaults_.setValidStrings("annotate:local_fragment_evidence", {"true", "false"});
    defaults_.setSectionDescription("annotate", "Annotation Options");

    defaults_.setValue("peptdeep:enable", "false", "Add PeptDeep prediction-based rescoring features (ms2_cosine, ms2_spectral_angle, ms2_pearson, ms2_frac_pred_found, rt_abs_error) to every PSM. Uses the models shipped in OpenMS' 'share/OpenMS/models' unless 'peptdeep:ms2_model'/'peptdeep:rt_model' name others. Requires an OpenMS built with ONNX support.");
    defaults_.setValidStrings("peptdeep:enable", {"true", "false"});
    defaults_.setValue("peptdeep:ms2_model", "models/peptdeep_ms2_dynamic.onnx", "PeptDeep MS2 fragment-intensity ONNX model, used when 'peptdeep:enable' is true. A relative name is resolved against OpenMS' shared-data directory; an absolute path is used as given.");
    defaults_.setValue("peptdeep:rt_model", "models/peptdeep_rt_dynamic.onnx", "PeptDeep retention-time ONNX model. See 'peptdeep:ms2_model'.");
    defaults_.setValue("peptdeep:instrument", "QE", "Instrument class passed to the PeptDeep MS2 model. An instrument that is not in this list is best approximated by the closest one that is.");
    // peptdeep's own names, in peptdeep's own order, and registered whether or not this build has
    // ONNX so that an ini file means the same thing either way.
    std::vector<std::string> peptdeep_instruments;
    peptdeep_instruments.reserve(ML::ALPHAPEPTDEEP_INSTRUMENTS.size());
    for (const std::string_view name : ML::ALPHAPEPTDEEP_INSTRUMENTS) { peptdeep_instruments.emplace_back(name); }
    defaults_.setValidStrings("peptdeep:instrument", peptdeep_instruments);
    defaults_.setValue("peptdeep:nce", -1.0, "Normalised collision energy for the PeptDeep MS2 model. Negative selects it automatically from the collision energy recorded in the spectra, refined by scoring a small grid on confident PSMs.");
    defaults_.setValue("peptdeep:rt_model_type", "b_spline", "Model mapping predicted onto observed retention time.", {"advanced"});
    defaults_.setValidStrings("peptdeep:rt_model_type", {"b_spline", "lowess", "linear"});
    defaults_.setValue("peptdeep:batch_size", 64, "Peptides per ONNX inference call. The calls run side by side, one per thread: small ones keep the threads evenly busy and the memory low (on iPRG2015 with 16 threads, 64 took 40% less time than 500 and 1 GB less memory).", {"advanced"});
    defaults_.setMinInt("peptdeep:batch_size", 1);
    defaults_.setSectionDescription("peptdeep", "PeptDeep (ONNX) prediction-based rescoring features");

    defaults_.setValue("peptide:min_size", 7, "Minimum size a peptide must have after digestion to be considered in the search.");
    defaults_.setValue("peptide:max_size", 40, "Maximum size a peptide must have after digestion to be considered in the search (0 = disabled).");
    defaults_.setValue("peptide:missed_cleavages", 1, "Number of missed cleavages.");
    defaults_.setValue("peptide:clip_nterm_methionine", "true",
                       "Also search protein N-terminal peptides after removal of their initial methionine. "
                       "The retained-M form is still searched; length, mass and missed-cleavage limits apply to each form. "
                       "Set false for the previous search space.");
    defaults_.setValidStrings("peptide:clip_nterm_methionine", {"true", "false"});
    defaults_.setValue("peptide:deduplicate", "true",
                       "Index each exact peptidoform once before candidate selection. Protein mappings still list every protein occurrence. "
                       "Across database chunks, count each peptide/charge/isotope hypothesis once; retaining queried keys adds memory per spectrum. "
                       "With low_memory, the repeated peptidoforms among the candidates of a spectrum are dropped instead. "
                       "Set false for occurrence-based legacy candidates.",
                       {"advanced"});
    defaults_.setValidStrings("peptide:deduplicate", {"true", "false"});
    defaults_.setValue("peptide:protein_mapping", "index",
                       "How the hits are mapped to their proteins (peptide evidences, target_decoy, protein_references, protein hits). "
                       "'index': from the digest of the fragment index, which holds every protein occurrence of a candidate (with a "
                       "protein-terminal modification or a chunked database: from a pass over the database for the hits' sequences); the result is "
                       "that of PeptideIndexing, which runs instead wherever this cannot reproduce it exactly (e.g. low_memory or semi-specific "
                       "digestion without a chunked database, symbols other than letters in the "
                       "database). 'PeptideIndexing': always search every hit in the whole database "
                       "(Aho-Corasick), as before.",
                       {"advanced"});
    defaults_.setValidStrings("peptide:protein_mapping", {"index", "PeptideIndexing"});
    defaults_.setValue("peptide:enzyme_specificity", "full",
      "Enzyme cleavage specificity required for both peptide termini.\n"
      "  'full' : both termini must be enzyme-specific (canonical, e.g. tryptic).\n"
      "  'semi' : only one terminus needs to be enzyme-specific (semi-tryptic).\n"
      "  'none' : no enzyme constraint at either terminus; every substring of length\n"
      "           [min_size, max_size] is enumerated. Use this for immunopeptidomics\n"
      "           (e.g. HLA peptides 8..12mers). For very large search spaces consider\n"
      "           tightening 'peptide:min_size'/'peptide:max_size'.");
    defaults_.setValidStrings("peptide:enzyme_specificity", {"full", "semi", "none"});
    defaults_.setValue("peptide:motif", "", ""); // description: FragmentIndex::restrictSearchParameters()
    defaults_.setSectionDescription("peptide", "Peptide Options");

    // forwarded to FragmentIndex
    defaults_.setValue("gpu", "auto",
      "Find the candidates on the GPU, if VerSE was built with a GPU backend (CUDA: an NVIDIA GPU, the device with the most "
      "free memory; if CUDA_VISIBLE_DEVICES is set, among those it names, with the others of them that nobody "
      "else uses; Metal: the GPU of an Apple silicon Mac). The results are the same "
      "as on the CPU. 'auto': open searches, and closed searches with at least 3.5*10^8 fragments, or that divided by the number "
      "of files (at most 8), by an upper bound (length - 1 ions per ion series of every peptide); on the CPU if no device "
      "has the memory (with a warning, unless there is no device at all), and after every device has failed, or the first one at the set-up of a closed search. The device holds a fragment index of a closed search if its "
      "memory does and the ions and the fragment tolerance suit one; the database is searched in parts where each part "
      "then has one and the files pay for the builds (from three files on, or fewer with many spectra, up to 16 parts, 32 of a large metagenome; with a calibration up to 8). Else it "
      "generates the fragments of the candidates, and the CPU cores search spectra of several files as well, with a "
      "fragment index of their own, once the time left is longer than its build and if the main memory holds it; where other programs "
      "fill an NVIDIA GPU of up to 24 GB, 48 or more cores with that memory do a non-specific search of ten or more files alone. "
      "'always': the device alone, for every closed search; an error if no device has the memory, there is none, or it fails. "
      "'off': never. The log names the plan of a search and its reason. Whether the GPU or the CPU builds "
      "the device's fragment index follows from the machine (CUDA: the GPU; Metal: the GPU up to 16 performance cores), "
      "with a fallback to the CPU in the same run.");
    defaults_.setValidStrings("gpu", {"auto", "always", "off"});

    defaults_.setValue("low_memory", "auto",
      "Non-specific searches (peptide:enzyme_specificity=none; ignored otherwise): index the peptide masses, as the "
      "prefixes of one mother peptide per protein position, instead of the fragments of every peptidoform, and "
      "generate the fragments of the peptidoforms in the precursor window at query time. Finds the same candidates "
      "with a fraction of the memory (e.g. for immunopeptidomics against a human database), but takes more time per "
      "spectrum, the more the wider the precursor window. 'auto' (default): as 'true' if the CPU searches files, the memory does not hold the "
      "index of the fragments, and there are so few spectra that this is faster than a search of the database in parts (database:chunk_size 0), else as 'false'.");
    defaults_.setValidStrings("low_memory", {"auto", "true", "false"});

    defaults_.setValue("report:top_hits", 1,
                       "Maximum number of top scoring hits per spectrum that are reported. With 'rescore', only the best "
                       "hit per spectrum is reported after the rescoring, and the hits that Percolator rescores are set by "
                       "'rescoring:top_hits' (report:top_hits then applies to a run that is not rescored and to -out_pin). "
                       "FDR:PSM > 0 and the protein FDR (FDR:protein > 0) also keep the best hit of each spectrum only, so "
                       "values above 1 apply with 'rescore' false, FDR:PSM 0 and FDR:protein 0.");
    defaults_.setValue("report:isotope_error_convention", "observed_minus_theoretical",
                       "Sign of the precursor isotope error reported for each PSM (meta value 'isotope_error', in 13C "
                       "spacings of 1.00336 Da). 'observed_minus_theoretical': +1 means the observed precursor lies one "
                       "13C spacing above the peptide (its first 13C isotope peak was selected), as in MS-GF+, pepXML and "
                       "Sage; PercolatorInfile and PercolatorAdapter (-out_pin, -percolator_executable) remove the offset "
                       "from the precursor mass difference with this sign. The search parameters of the result record it "
                       "as 'isotope_error_convention'. 'theoretical_minus_observed': the opposite sign, as written by "
                       "earlier ProSE versions (no record in the search parameters); with it the Percolator input "
                       "doubles the offset in dm/absdm instead of removing it.",
                       {"advanced"});
    defaults_.setValidStrings("report:isotope_error_convention", {"observed_minus_theoretical", "theoretical_minus_observed"});
    defaults_.setSectionDescription("report", "Reporting Options");

    defaults_.setValue("rescore", "true",
                       "Rescore the PSMs of every search run (input file) in-process with Percolator (OpenMS' built-in "
                       "implementation, as PercolatorAdapter uses by default) before the FDR filters: Percolator q-values become "
                       "the main score (the SVM score and PEP are kept as meta values), Percolator rescores the top "
                       "'rescoring:top_hits' hits of each spectrum and only its best one per spectrum is kept, "
                       "and FDR:PSM and FDR:protein are applied to the rescored PSMs. Needs decoys (see 'decoys') and at least "
                       "100 PSMs. In the default per_file mode, a run without them, or for which Percolator fails, is not rescored and keeps its search engine "
                       "scores, which the FDR filters then use (the VerSE tool warns). If that happens to some files of a "
                       "multi-file search, the files rescored on their own keep their results (unless Percolator's sanity check rejected "
                       "the model learned on the file: then it is treated as these), and the others get the "
                       "scores of a model trained on the PSMs of those (on the scale of its training PSMs, with their PEP "
                       "at the same score; q-values by target-decoy competition of each file's PSMs on that score); if "
                       "Percolator can rescore no file on its own, all files are rescored together with one model. Only "
                       "if that fails too, the files keep their search engine scores (a file with a rejected model its single-feature "
                       "Percolator scores), and the pooled evaluation of the "
                       "files (the VerSE tool's -out_merged) scores the proteins by VerSE's score 'ln(hyperscore)' of all "
                       "PSMs instead of Percolator's PEP. See percolator:max_train_psms for the training PSMs. Set to "
                       "'false' to report the search engine scores. Keep it on for intermediates (FDR:protein 0) that "
                       "ProteomicsLFQ finishes: it takes the PEP (meta value MS:1001493) as main score and stops for an input "
                       "without PEPs.");
    defaults_.setValidStrings("rescore", {"true", "false"});
    defaults_.setValue("percolator:max_train_psms", 500000,
                       "With 'rescore': the most PSMs Percolator trains a model on (0: all). Every PSM is scored, also "
                       "beyond the cap. For a run with more PSMs, Percolator samples the training PSMs by spectrum (see "
                       "'rescoring:subset_mode'); for the model of the files of a multi-file search too small for a model of "
                       "their own (trained on the files rescored on their own), each of these files contributes at most "
                       "this many divided by the number of input files (reproducible random spectra), so that none "
                       "dominates, and all of them together at most 100000. The run log says when the training PSMs "
                       "were sampled. Searches below the cap are not affected. Until all files of such a search are searched, VerSE keeps their PSMs "
                       "before the rescoring for that model: all PSMs of the files too small, and of the others only their "
                       "share (with 0, all PSMs of every file, also with the VerSE tool's -out_pin).", {"advanced"});
    defaults_.setMinInt("percolator:max_train_psms", 0);
    defaults_.setSectionDescription("percolator", "Percolator rescoring ('rescore')");
    defaults_.setValue("rescore_solver", "newton",
                       "Solver of Percolator's SVMs with 'rescore' (Percolator's parameter 'solver'): 'newton' (default; "
                       "explicit-Hessian Newton method with exact line search and warm starts: the same SVM optimum for a "
                       "given training set as TRON, within the solver tolerance, much faster on large runs; as the earlier "
                       "iterations of the cross-validation stop at a looser tolerance, they may choose slightly different "
                       "training sets, so the models can differ from TRON's), 'tron' (Percolator's trust region Newton "
                       "method, the solver of the percolator executable and of earlier ProSE versions) or "
                       "'lda' (Fisher's linear discriminant instead of the SVM: fastest, an approximation).", {"advanced"});
    defaults_.setValidStrings("rescore_solver", {"newton", "tron", "lda"});
    defaults_.setValue("rescoring:top_hits", 2,
                       "With 'rescore': the top scoring hits per spectrum (by the search engine score) that Percolator "
                       "rescores: its training and scoring rows, of which its target-decoy competition keeps the best per "
                       "spectrum, which is reported. 2 (default) gives Percolator the runner-up of each spectrum as well; "
                       "more hits cost time and memory. 0 = 'report:top_hits' (as earlier "
                       "ProSE versions, whose Percolator rescored the reported hits). The search keeps these hits for "
                       "Percolator (with -out_pin also the reported ones): a run that Percolator does not rescore (fewer "
                       "than 100 PSMs, no decoy PSM, a failure) reports at most rescoring:top_hits (if above 0) of its "
                       "report:top_hits hits per spectrum; with decoys 'ignore' (no rescoring) report:top_hits.",
                       {"advanced"});
    defaults_.setMinInt("rescoring:top_hits", 0);
    defaults_.setValue("rescoring:subset_mode", "out_of_fold",
                       "With a training cap ('percolator:max_train_psms' > 0) on a run above it (Percolator's parameter 'subset_mode'): 'out_of_fold' "
                       "(default) assigns every spectrum to one of Percolator's three cross-validation folds first, draws "
                       "the training sample (whole spectra, at random from the entire run, seeded), trains each fold's "
                       "model on the sampled spectra of the other folds only, and scores every PSM with the model of its "
                       "own fold, which never saw its spectrum. 'out_of_fold_avg': the same, but the PSMs of the spectra "
                       "outside the sample (which no model saw) are scored by the average of the fold models. "
                       "'in_sample' = the percolator executable's --subset-max-train: cross-validation on the sample; each "
                       "sampled PSM is scored by the model of the fold in which it was a test PSM (each fold's scores mapped "
                       "to the mean and standard deviation of the other PSMs' scores), the other PSMs by the average of the "
                       "fold models (after a failed direction check all PSMs). 'learning_curve' (also without a cap): out-of-fold training on nested samples of "
                       "'rescoring:curve_start', twice, four times ... as many PSMs, up to 'percolator:max_train_psms' (0: "
                       "1,000,000) or the whole run but the validation spectra (the end of the random order, at most "
                       "250,000 PSMs or 20 %); each fold's model stops at the first doubling that adds less than "
                       "'rescoring:curve_min_gain' or 2 standard errors of targets at 1 % among the validation spectra of the "
                       "other folds (no label of its own fold is used), and is not trained further; every PSM is scored by its fold's model. The sizes and the curve are "
                       "recorded as Percolator:subset_curve.",
                       {"advanced"});
    defaults_.setValidStrings("rescoring:subset_mode", {"out_of_fold", "out_of_fold_avg", "in_sample", "learning_curve"});
    defaults_.setValue("rescoring:curve_start", 100000, "'rescoring:subset_mode' learning_curve: PSMs of the first sample.",
                       {"advanced"});
    defaults_.setMinInt("rescoring:curve_start", 1);
    defaults_.setValue("rescoring:curve_min_gain", 0.002,
                       "'rescoring:subset_mode' learning_curve: a fold stops at the first doubling that adds less than "
                       "this fraction of validation targets.", {"advanced"});
    defaults_.setMinFloat("rescoring:curve_min_gain", 0.0);
    defaults_.setValue("rescoring:iterations", 10,
                       "Iterations of Percolator's cross-validation training (the percolator executable's --maxiter). "
                       "Fewer are faster; the results differ.",
                       {"advanced"});
    defaults_.setMinInt("rescoring:iterations", 1);
    defaults_.setValue("rescoring:tron_epsilon", 1e-7,
                       "Stopping tolerance of the SVM solves of Percolator's training with rescore_solver 'tron' and "
                       "'newton' (Percolator: 1e-7). Larger values (e.g. 1e-3) train much faster on large runs; the "
                       "results differ.",
                       {"advanced"});
    defaults_.setMinFloat("rescoring:tron_epsilon", 1e-15);
    defaults_.setValue("rescoring:classic_training", "false",
                       "'false' (default): Percolator's current training: each SVM starts from its weights of the "
                       "previous iteration, each fold's (Cpos, Cneg) pair is fixed after three iterations, and the "
                       "training stops when it gains less than 0.1% over two iterations. 'true': Percolator trains as up "
                       "to its version 3.09 (Percolator's parameter 'classic_training'), as ProSE did with the earlier copy of "
                       "Percolator in OpenMS: all 'rescoring:iterations' iterations, every (Cpos, Cneg) pair in every "
                       "iteration, each SVM from zero weights (rescore_solver 'tron'; 'newton' and 'lda' start from the "
                       "weights of the iteration before); slower, for the results of that copy. Both are deterministic: "
                       "the same input and seed give the same results with any number of threads.",
                       {"advanced"});
    defaults_.setValidStrings("rescoring:classic_training", {"true", "false"});
    defaults_.setValue("rescoring:warm_start", "false",
                       "With 'rescoring:classic_training': each SVM training of an iteration starts from the weights of "
                       "the previous iteration instead of 0 (faster; the results differ). Without it (and with the "
                       "solvers 'newton' and 'lda') every training starts so.",
                       {"advanced"});
    defaults_.setValidStrings("rescoring:warm_start", {"true", "false"});
    defaults_.setValue("rescoring:single_cneg", "false",
                       "Percolator trains with one Cneg (3 x the target/decoy ratio x Cpos) instead of selecting among "
                       "three by cross-validation (faster; the results differ).",
                       {"advanced"});
    defaults_.setValidStrings("rescoring:single_cneg", {"true", "false"});
    defaults_.setValue("rescoring:use_pi0", "false",
                       "Percolator's q-values and PEPs without (default) or with its pi0 estimate. 'false': the q-values are "
                       "(decoys + 1) / targets, as the percolator executable computes them with target-decoy competition (-Y), "
                       "and as VerSE computes them for PSMs that Percolator did not score on their own. 'true': pi0 replaces the +1, "
                       "which makes the q-values too low after target-decoy competition, noticeably for files with few PSMs; "
                       "only the files that Percolator rescores on their own get it, so that the q-values of a small file depend on "
                       "the files searched with it. 'auto' decides as the executable: "
                       "with VerSE's target-decoy competition that is 'false'.",
                       {"advanced"});
    defaults_.setValidStrings("rescoring:use_pi0", {"true", "false", "auto"});
    defaults_.setValue("rescoring:train_use_pi0", "true",
                       "Percolator uses its pi0 estimate when it merges the scores of the cross-validation folds: the score at 1 % FDR "
                       "of each fold sets the scale of its scores, and the lower q-values with pi0 reach it in files with few PSMs "
                       "as well, which then rank better. The positive training examples are selected without pi0 either way. The "
                       "reported q-values and PEPs do not contain it (see 'rescoring:use_pi0'). 'false': as the percolator executable with "
                       "target-decoy competition (-Y).",
                       {"advanced"});
    defaults_.setValidStrings("rescoring:train_use_pi0", {"true", "false"});
    defaults_.setValue("rescoring:calc_mass_feature", "false",
                       "Percolator's training uses the CalcMass column (the theoretical m/z) as a feature. 'false' (the default): "
                       "as the percolator executable, which reads it as metadata (OpenMS develop since #10717); 'true': the "
                       "behaviour before #10717. The results differ.",
                       {"advanced"});
    defaults_.setValidStrings("rescoring:calc_mass_feature", {"true", "false"});
    defaults_.setValue("rescoring:fixed_enzyme_termini", "false",
                       "A protein terminus counts as an enzymatic site for the enzN/enzC features of the rescoring and of "
                       "'-out_pin' (Percolator's convention). Default 'false' keeps the former features, in which a peptide "
                       "at a protein N-terminus has enzN = 0 and one at a protein C-terminus that does not end in a "
                       "cleavage residue has enzC = 0; the results differ. The peptide after an initial Met (the Met-clipped protein "
                       "N-terminal peptide of peptide:clip_nterm_methionine) counts as N-terminal too. Experimental: tested "
                       "only with decoy_method 'keep_termini'; without the Met-clip rule, with the decoys of a database of "
                       "reversed proteins (which rarely start with M) enzN = 0 was left almost only to Met-clipped peptides "
                       "of targets and the FDR was no longer controlled (entrapment FDP 13-24 % at 1 % q).",
                       {"advanced"});
    defaults_.setValidStrings("rescoring:fixed_enzyme_termini", {"true", "false"});
    defaults_.setValue("rescoring:terminal_features", "false",
                       "Two more rescoring features: 'protein_nterm' (1 if the peptide occurs at a protein N-terminus) and "
                       "'met_clipped' (1 if it occurs only as the Met-clipped protein N-terminal peptide of "
                       "peptide:clip_nterm_methionine). They let the rescoring learn the different rate of correct "
                       "matches of these small peptide classes. Use them only with decoys that populate both classes like "
                       "the targets (decoy_method 'keep_termini'): with decoys that rarely start with M (reversed "
                       "proteins, reused with decoys 'auto') they would tell targets from decoys, so they are switched off "
                       "with a warning. The results differ.",
                       {"advanced"});
    defaults_.setValidStrings("rescoring:terminal_features", {"true", "false"});
    defaults_.setValue("rescoring:stratum_q_values", "false",
                       "Also q-values per stratum (meta values 'stratum' and 'stratum_q_value'): the rescored PSMs of "
                       "protein N-terminal peptides (incl. Met-clipped ones) and the others each get target-decoy "
                       "competition of their own ((decoys + 1) / targets, as mokapot's grouped confidence). For a list of "
                       "N-terminal peptides at an FDR, use the stratum q-value; the main score stays the pooled q-value. "
                       "Needs decoys that populate the N-terminal classes like the targets (decoy_method 'keep_termini'; with reused "
                       "decoys that rarely start with M it is switched off with a warning). With "
                       "rescore_method 'reset' the values are computed on RESET's scores (both decoy sets count as decoys "
                       "with reset:decoys 'two'), not as RESET's estimate.",
                       {"advanced"});
    defaults_.setValidStrings("rescoring:stratum_q_values", {"true", "false"});
    defaults_.setValue("rescoring:peptide_level", "true",
                       "Also Percolator's peptide-level q-values (default; 'false' leaves them out), as the percolator executable reports peptides (without -U): "
                       "after the target-decoy competition of the spectra, the best PSM of each peptide (modified sequence) "
                       "and label competes, and q-values and PEPs are estimated on these peptides. Every rescored hit gets "
                       "the values of its peptide as meta values 'percolator_peptide_q_value' and 'percolator_peptide_pep'; "
                       "a list of peptides at an FDR is the target peptides with percolator_peptide_q_value at most that FDR "
                       "(the distinct peptides of the PSMs at an FDR are not FDR-controlled at the peptide level). The main "
                       "score stays the PSM-level q-value. Default Percolator rescoring only (not with rescore_method 'reset', "
                       "which reports RESET:peptide_q_value, nor with rescore_reuse models). Independent of this parameter, "
                       "every rescored hit gets VerSE's peptide-level q-value 'peptide q-value' (the name FalseDiscoveryRate "
                       "writes and EntrapmentEvaluator reads), with one peptide definition for each run and for the pooled "
                       "runs of a multi-file search (the VerSE tool's -out_merged): FalseDiscoveryRate::applyBasicPeptideLevel() "
                       "(a peptide is an unmodified sequence, whose best PSM competes with its label) on the PSMs' Percolator PEPs, also with "
                       "rescore_reuse models; not with rescore_method 'reset'.",
                       {"advanced"});
    defaults_.setValidStrings("rescoring:peptide_level", {"true", "false"});
    defaults_.setSectionDescription("rescoring", "Options of the Percolator training of the rescoring (see 'rescore')");
    defaults_.setValue("rescore_method", "percolator",
                       "With 'rescore': 'percolator' = Percolator's PSM-level FDR (default); 'reset' = Percolator-RESET "
                       "(Freestone et al., J Proteome Res 2025): half of the decoy peptides (stems = unmodified sequences, by a "
                       "random coin per stem) train the model, the other half estimates the FDR, which is controlled at the "
                       "peptide (stem) level: every rescored hit gets the q-value of its stem as meta value "
                       "'RESET:peptide_q_value'. The main score (q-value) stays PSM-level, but under RESET it is a heuristic "
                       "(not FDR-controlled): 2 (estimating decoy PSMs + 1) / target PSMs. Experimental.", {"advanced"});
    defaults_.setValidStrings("rescore_method", {"percolator", "reset"});
    defaults_.setValue("reset:salt", "",
                       "rescore_method 'reset': salt of the decoy coins (unsigned 64-bit integer); empty = random per run. "
                       "The salt is recorded in the search parameters ('RESET:salt'). Never pick the best of several salts.",
                       {"advanced"});
    defaults_.setValue("reset:learner", "svm",
                       "rescore_method 'reset': 'svm' = linear SVM; 'mlp' = small MLP ensemble (experimental).", {"advanced"});
    defaults_.setValidStrings("reset:learner", {"svm", "mlp"});
    defaults_.setValue("reset:mlp_members", 8, "rescore_method 'reset', learner 'mlp': networks per ensemble.", {"advanced"});
    defaults_.setMinInt("reset:mlp_members", 1);
    defaults_.setValue("reset:mlp_hidden", 16, "rescore_method 'reset', learner 'mlp': units of each of the two hidden layers.", {"advanced"});
    defaults_.setMinInt("reset:mlp_hidden", 1);
    defaults_.setValue("reset:mlp_epochs", 30, "rescore_method 'reset', learner 'mlp': training epochs of the first round.", {"advanced"});
    defaults_.setMinInt("reset:mlp_epochs", 1);
    defaults_.setValue("reset:mlp_warm_epochs", 3,
                       "rescore_method 'reset', learner 'mlp': > 0 = the networks continue from the previous round for this many "
                       "epochs (warm starts); 0 = trained afresh (mlp_epochs) every round.", {"advanced"});
    defaults_.setMinInt("reset:mlp_warm_epochs", 0);
    defaults_.setValue("reset:mlp_crossfit", "true",
                       "rescore_method 'reset', learner 'mlp': score each peptide by the networks that did not train on it (3 folds "
                       "by sequence hash); 'false' = one final ensemble (memorizes its training decoys: fewer peptides).", {"advanced"});
    defaults_.setValidStrings("reset:mlp_crossfit", {"true", "false"});
    defaults_.setValue("reset:mlp_norm_min_decoys", 1000,
                       "rescore_method 'reset', learner 'mlp', cross-fitted: normalize the folds' scores (as Percolator) only if every "
                       "fold has at least this many training decoys (0 = always).", {"advanced"});
    defaults_.setMinInt("reset:mlp_norm_min_decoys", 0);
    defaults_.setValue("reset:representative", "model",
                       "rescore_method 'reset': the PSM that represents a peptide (stem): 'model' (default) = after each training "
                       "round, best score under the new model (+2 % peptides on DIA; the FDR then also assumes that null targets "
                       "and decoys are exchangeable over their whole PSM collections, including their sizes); 'search' = best "
                       "search engine score (the paper).", {"advanced"});
    defaults_.setValidStrings("reset:representative", {"search", "model"});
    defaults_.setValue("reset:iterations", 25,
                       "rescore_method 'reset': training rounds (the paper: 5; on DIA pseudo-spectra 5 rounds stop far from "
                       "convergence: 82 % of the peptides of 20 rounds on HeLa).", {"advanced"});
    defaults_.setMinInt("reset:iterations", 1);
    defaults_.setValue("reset:audit", "false",
                       "rescore_method 'reset': feature-symmetry audit before training (log).", {"advanced"});
    defaults_.setValidStrings("reset:audit", {"true", "false"});
    defaults_.setValue("reset:decoys", "single",
                       "rescore_method 'reset': 'single' = one decoy database (default); 'two' = the two-decoy mode of "
                       "Percolator-RESET: the database holds a second decoy set of the same construction (accessions starting "
                       "with reset:second_decoy_prefix, also recognized as decoys by the decoy marker), the spectra are "
                       "searched against targets and both decoy sets, and RESET estimates the FDR with the factors of two decoy "
                       "databases (fewer peptides lost to the decoy split, less variation between salts; the search is larger).",
                       {"advanced"});
    defaults_.setValidStrings("reset:decoys", {"single", "two"});
    defaults_.setValue("reset:second_decoy_prefix", "DECOY_X_",
                       "rescore_method 'reset', reset:decoys 'two': accession prefix of the proteins of the second decoy set.",
                       {"advanced"});
    defaults_.setSectionDescription("reset", "Percolator-RESET options (rescore_method 'reset')");
    defaults_.setValue("reset:stem_table", "",
                       "rescore_method 'reset': write the stems with their q-values (tab-separated) to this file, or, if it "
                       "ends with '/' or is a directory, to <dir>/<spectra file base name>.reset_stems.tsv per run.",
                       {"advanced"});
    defaults_.setValue("rescore_reuse:mode", "per_file",
                       "Which PSMs train the Percolator model of a run ('rescore'). 'per_file': the run itself, with Percolator's "
                       "three-fold cross-validation. The remaining modes cross-fit: the spectra are split into two halves at random "
                       "(by Percolator's seed), one model is trained per half on about 'rescore_reuse:max_train' PSMs, and every PSM is "
                       "scored by the model of the other half, so that no PSM is scored by a model that was trained on it (5 % of the "
                       "spectra of each half are not trained on: their decoys put the scores of their own half's model on one scale; they are scored by the other model). 'joint' (a "
                       "multi-file search): the training PSMs are drawn from all files, the same number from each, and the files are "
                       "rescored once all are searched (mokapot's joint model). 'static' (a multi-file search): they are drawn from the first "
                       "'rescore_reuse:static_files' files, and every later file is rescored with these models after its search, unless "
                       "the features of its PSMs differ from those of the training PSMs by more than 'rescore_reuse:max_shift': "
                       "then it is rescored as with 'per_file'. 'own': every file trains its two models on its own PSMs. By default, the "
                       "q-values and PEPs of a file come from its own target-decoy competition (Percolator's, as with 'per_file'). 'joint' and "
                       "'static' need an unchunked closed search of several files and keep all files' PSMs in memory until they are "
                       "rescored; otherwise 'per_file' applies.",
                       {"advanced"});
    defaults_.setValidStrings("rescore_reuse:mode", {"per_file", "joint", "static", "own"});
    defaults_.setValue("rescore_reuse:max_train", 250000,
                       "Training PSMs per model of 'rescore_reuse:mode' (0: all PSMs of the half but the calibration spectra). The spectra are "
                       "drawn at random, all PSMs of a drawn spectrum together, so the number is met on average; the files share it "
                       "equally (a file with fewer PSMs gives all).",
                       {"advanced"});
    defaults_.setMinInt("rescore_reuse:max_train", 0);
    defaults_.setValue("rescore_reuse:static_files", 1, "With 'rescore_reuse:mode' static: the number of (first) input files that train the models.",
                       {"advanced"});
    defaults_.setMinInt("rescore_reuse:static_files", 1);
    defaults_.setValue("rescore_reuse:max_shift", 0.5,
                       "With 'rescore_reuse:mode' static: the largest domain shift for which a file is rescored with the static models. "
                       "The shift is max |2 AUC - 1| over the features the models use, AUC comparing the file's PSMs with the "
                       "training PSMs, targets and decoys alike (0: same distribution, 1: separated).",
                       {"advanced"});
    defaults_.setMinFloat("rescore_reuse:max_shift", 0.0);
    defaults_.setMaxFloat("rescore_reuse:max_shift", 1.0);
    defaults_.setSectionDescription("rescore_reuse", "Percolator model reuse across the files of a search ('rescore')");

    defaults_.setValue("FDR:PSM", 0.0,
                       "Filter PSMs based on q-value (e.g., 0.05 = 5% FDR; 0 disables the filter). Target and decoy PSMs are filtered "
                       "alike by the threshold; decoys that pass are kept (no decoy-specific stripping here — decoys are removed only at "
                       "protein-FDR finalization). With 'rescore' (the default), the threshold applies to the Percolator q-values, the main "
                       "score of the rescored PSMs. Without rescoring ('rescore' false, or a run that Percolator did not rescore), 0 computes "
                       "no q-values: every PSM keeps its search engine score ('ln(hyperscore)') as main score, e.g. as input for Percolator "
                       "or a downstream FDR step. Above 0, the target-decoy q-value (see FDR:PSM_groups) replaces the main score (the search "
                       "engine score is kept as meta value 'ln(hyperscore)_score') and only the best hit of each spectrum is kept. The q-values "
                       "are (decoys + 1) / targets (except with rescoring:use_pi0 'true', rescore_method 'reset' and a pooled FDR:PSM_scope), so a file with T target PSMs has none below 1/T: a lower threshold reports no PSM "
                       "(with a warning that names the file's lowest q-value) instead of lifting the filter. Needs decoys ('decoys' auto or "
                       "generate); with 'ignore', a threshold above 0 is skipped with a warning (the QPX run view of the VerSE tool's "
                       "-qpx_extended records per input whether the filter was applied: 'psm_fdr_applied'). Afterwards, the "
                       "proteins that no remaining PSM references are removed. The final PSM FDR with FDR:protein > 0 (e.g. "
                       "0.01), a loose evidence threshold of the intermediates with FDR:protein 0 (e.g. 0.1; see there).");
    defaults_.setMinFloat("FDR:PSM", 0.0);
    defaults_.setMaxFloat("FDR:PSM", 1.0);
    defaults_.setValue("FDR:PSM_scope", "auto",
                       "Scope of PSM and peptide q-values. 'auto' keeps per-file FDR unless all files need the shared "
                       "Percolator fallback and at least 10 inputs (a majority) each have 1-99 target winners, too few "
                       "to reach FDR:PSM even without decoys. Then it pools with a warning. 'per_file' disables pooling. 'pooled' runs "
                       "Percolator once over comparable fractions before filtering. The FDR applies across all inputs, "
                       "with no guarantee for any one fraction. Requires the default rescore_reuse:mode, a closed search "
                       "and decoys. All candidates must fit in memory.", {"advanced"});
    defaults_.setValidStrings("FDR:PSM_scope", {"auto", "per_file", "pooled"});
    defaults_.setValue("FDR:PSM_groups", "scored_charges",
                       "Target-decoy competitions of FDR:PSM. 'pooled' ranks all PSMs together. 'scored_charges' computes q-values "
                       "separately for PSMs scored with different numbers of fragment charges (scoring:fragment_charges): HyperScore "
                       "grows with the number of theoretical ions, so when multiply charged fragments are scored for precursors of "
                       "charge 3 and above but not for charge 2, a pooled competition is dominated by the higher precursor charges. "
                       "With singly charged fragments only (deisotoped, high-resolution spectra) there is one group, as with 'pooled'. "
                       "With fragment:max_charge above 2, precursor charges of 4 and above form further groups with few PSMs per run. "
                       "Their q-values ((decoys + 1) / targets) are coarse: a group reports either no target PSM or at least "
                       "1 / FDR:PSM of them (100 at 1 %), so a small group, or one with decoys among its best PSMs, reports none. "
                       "A group without decoy or without target PSMs falls back to 'pooled'.",
                       {"advanced"});
    defaults_.setValidStrings("FDR:PSM_groups", {"scored_charges", "pooled"});
    defaults_.setValue("FDR:protein", 0.0, "Picked-protein FDR threshold (e.g. 0.01 = 1 %), and the switch between the two modes of a search. Above 0, the search is the whole experiment: its proteins are inferred on the pooled PSMs of all its inputs, filtered at this protein FDR, and the PSMs filtered finally, so every output is the final result (the decoys removed, see the VerSE tool's -keep_decoys). With 0 (the default), the search is one part of a larger experiment, e.g. one shard of files searched on one compute node: every output is a per-run intermediate (PSM q-values and PEPs per run, FDR:PSM as a loose evidence threshold, decoys and the proteins the search indexed for the run's PSMs kept), to be finished downstream on all parts together (e.g. ProteomicsLFQ, or IDMerger, ProteinInference, FalseDiscoveryRate and IDFilter). Uses the picked-protein approach (Savitski et al. 2015) which pairs target and decoy proteins by accession. The protein inference and the picked-protein FDR use the PSMs up to FDR:protein_inference_PSM, and a protein scores with the best posterior error probability of its PSMs (Percolator's, with 'rescore'; without it the best search engine score). The proteins and the protein groups (which have q-values of their own) are filtered at the threshold, and only the proteins of the groups that pass are kept. Proteins without a reported PSM (one that passes FDR:PSM) are removed afterwards, and so are the PSMs all of whose proteins failed the protein FDR. Needs decoys ('decoys' auto or generate).");
    defaults_.setMinFloat("FDR:protein", 0.0);
    defaults_.setMaxFloat("FDR:protein", 1.0);
    defaults_.setValue("FDR:protein_inference_PSM", 0.1,
                       "q-value cutoff of the PSMs that protein inference and the protein FDR (FDR:protein > 0) use; FDR:PSM "
                       "still filters the reported PSMs. Without the protein FDR it has no effect. The q-values are those FDR:PSM filters on (Percolator's with 'rescore', else "
                       "see FDR:PSM_groups). A looser cutoff than FDR:PSM leaves more decoy proteins for the picked-protein FDR, "
                       "as ProteomicsLFQ infers proteins on PSMs at a looser q-value than its PSM FDR. Values at or below FDR:PSM "
                       "use the PSMs of FDR:PSM; with FDR:PSM 0 (no PSM filter) all PSMs are used.",
                       {"advanced"});
    defaults_.setMinFloat("FDR:protein_inference_PSM", 0.0);
    defaults_.setMaxFloat("FDR:protein_inference_PSM", 1.0);
    defaults_.setSectionDescription("FDR", "False Discovery Rate control (requires decoys)");

    // Add parameters which are only used by FragmentIndex
    defaults_.setValue("peptide:min_mass", 100, "Minimal peptide mass for database");
    defaults_.setValue("peptide:max_mass", 9000, "Maximal peptide mass for database");

    // Fragment-level filtering
    defaults_.setValue("fragment:min_matched_ions", 5,
                       "Minimal number of matched fragment ions to report a PSM, counted when the candidate is scored: "
                       "over all ions of the scoring (including those that fragment:min_ion_index and the fragment m/z "
                       "range keep out of the fragment index), in the peaks left after peak selection (peaks:window_top, "
                       "peaks:keep_n), also when the candidate was retrieved with the raw peaks (fragment:query_spectrum). "
                       "The fragment index only preselects the candidates: the scoring:max_candidates_per_spectrum with "
                       "the most matched index ions, at least one.");

    // Precursor isotope error handling. The search convention (theoretical minus observed) is kept for these two
    // parameters; the reported isotope_error follows report:isotope_error_convention.
    defaults_.setValue("precursor:isotope_error_min", -1,
                       "Minimum precursor isotope error searched, in 13C spacings (1.00336 Da) added to the observed "
                       "precursor mass: -1 finds a peptide whose first 13C isotope peak was selected as the precursor. "
                       "The PSM meta value 'isotope_error' reports the opposite sign by default (see "
                       "report:isotope_error_convention). A peptide that fits a spectrum at several isotope errors, with a "
                       "precursor tolerance above 0.5 Da, is reported at the one closest to 0. Where it is listed at all of them "
                       "(report:top_hits), -n comes before +n, in the sign of this parameter.");
    defaults_.setValue("precursor:isotope_error_max", 1,
                       "Maximum precursor isotope error searched, with the sign of precursor:isotope_error_min: +1 finds "
                       "a peptide whose precursor was selected one 13C spacing below its monoisotopic peak.");

    // Fragment and scoring limits
    defaults_.setValue("fragment:max_charge", 2, "max fragment charge");
    defaults_.setValue("scoring:max_candidates_per_spectrum", 50, "The number of initial hits for which we calculate a score");
    defaults_.setValue(
      "scoring:fragment_charges", "auto",
      "Fragment charges of the theoretical spectra that score each candidate. 'single' scores singly charged fragments only. "
      "'multiple' adds charges up to min(precursor charge - 1, fragment:max_charge). 'auto' uses 'multiple' when the MS2 spectra "
      "are not deisotoped (fragment:deisotope=false, or a fragment tolerance above the deisotoper's limit of 0.1 Da / 100 ppm, "
      "as for ion-trap CID) and 'single' otherwise, because deisotoping converts fragments to charge 1.",
      {"advanced"});
    defaults_.setValidStrings("scoring:fragment_charges", {"auto", "single", "multiple"});
    defaults_.setValue("scoring:method", "auto",
                       "Native score. 'hyperscore' is the X!Tandem HyperScore. 'mass_accuracy' weights each matched fragment's "
                       "contribution to HyperScore's ion counts and intensity product by exp(-0.5 * (error / scoring:mass_error_sd)^2), "
                       "with the error in ppm, so that matches near the theoretical m/z count fully and matches at the edge of the "
                       "tolerance count little; exact matches score as HyperScore. The kernel is centred at 0 and suits high-resolution "
                       "fragments only. 'auto' (default) uses 'mass_accuracy' for fragment tolerances in ppm within the high-resolution "
                       "range (<= 100 ppm) and 'hyperscore' otherwise (Da tolerances, e.g. ion-trap CID). Matching tolerances, candidates "
                       "and the unweighted match annotations are unchanged. The score type stays 'ln(hyperscore)'; the search parameters "
                       "record scoring:method_resolved when the weighted score is used.",
                       {"advanced"});
    defaults_.setValidStrings("scoring:method", {"hyperscore", "mass_accuracy", "auto"});
    defaults_.setValue("scoring:mass_error_sd", 7.0,
                       "Standard deviation in ppm of the Gaussian fragment mass-error kernel of scoring:method 'mass_accuracy'. "
                       "Fixed (not fitted) and independent of the matching tolerance and of calibration.",
                       {"advanced"});
    defaults_.setMinFloat("scoring:mass_error_sd", 1e-6);
    defaults_.setSectionDescription("scoring", "Search/Scoring Limits");

    // Ion series toggles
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
    defaults_.setValue("ions:add_z_ions", "false", "Add peaks of z-ions (y - NH3) to the spectrum. These are not the z+1 ions of ETD-type spectra; see ions:by_activation and ions:add_zp1_ions.");
    defaults_.setValidStrings("ions:add_z_ions", {"true","false"});
    defaults_.setValue("ions:add_zp1_ions", "false", "Add peaks of z+1 ions (z-dot, y - NH2) to the spectrum, the main C-terminal fragments of ETD, EThcD and ETciD spectra, for all spectra. ions:by_activation adds them (with c ions) for spectra recorded as electron-activated; set this, typically with ions:add_c_ions, for ETD-type data without activation information.");
    defaults_.setValidStrings("ions:add_zp1_ions", {"true","false"});
    defaults_.setValue("ions:by_activation", "true", "Score spectra whose precursor was activated by electrons (ETD, ECD, EThcD or ETciD, as recorded in the input file) with c and z+1 ions in addition to the ion series above. Other spectra, and spectra without activation information, use the ion series above.");
    defaults_.setValidStrings("ions:by_activation", {"true","false"});
    defaults_.setSectionDescription("ions", "Theoretical ion series toggles");

    defaults_.setValue("calibration:enabled", "false",
      "Measure the mass error of the run and search with windows derived from it: a fast calibration pass on the most "
      "intense spectra (calibration:subset_ratio), searched with at least 20 ppm (in Da: twice the configured window, up "
      "to 0.5 Da) precursor and fragment windows (the configured ones if wider) so the error is measured and not censored, takes the offset (median) and the "
      "spread (robust standard deviation, 1.4826 * MAD) of the signed mass errors of its confident PSMs; the main search "
      "then uses the fragment tolerance |median| + k sigma (calibration:sigma_factor k) within "
      "[calibration:min_fragment_tolerance, the configured tolerance], and the precursor window [median - k sigma, "
      "median + k sigma] only with calibration:precursor_sigma_factor k > 0 (by default the precursor errors are "
      "measured and reported, the configured window kept): the configured tolerances are the widest windows searched. "
      "The pass takes its spectra per tenth of the run; a window that covers less than 98 % of the calibration PSMs "
      "(precursor; heavy tails or a mass offset that changes over the run) or 95 % of their matched fragment peaks "
      "(fragment) is not trusted, and the configured tolerance is kept with a warning. "
      "The fragment index is not rebuilt, only the query-time tolerances change. With too few PSMs "
      "(calibration:min_psms) the configured tolerances are used. 'false' searches with the configured tolerances as given.");
    defaults_.setValidStrings("calibration:enabled", {"true", "false"});
    defaults_.setValue("calibration:subset_ratio", 0.1,
      "Fraction of spectra (by TIC, highest first) used for the calibration pass (0.0-1.0).");
    defaults_.setMinFloat("calibration:subset_ratio", 0.01);
    defaults_.setMaxFloat("calibration:subset_ratio", 1.0);
    defaults_.setValue("calibration:min_psms", 50,
      "Minimum number of confident PSMs required for calibration. If fewer are found, "
      "calibration is skipped and the user-configured tolerances are used.");
    defaults_.setMinInt("calibration:min_psms", 1);
    defaults_.setValue("calibration:sigma_factor", 4.0,
      "Half-width of the calibrated fragment tolerance in robust standard deviations (1.4826 * MAD) of the signed errors "
      "of the matched fragment peaks of the calibration PSMs: |median| + k sigma. 4 covers practically all correct "
      "matches of a normal error distribution.");
    defaults_.setMinFloat("calibration:sigma_factor", 1.0);
    defaults_.setValue("calibration:precursor_sigma_factor", 0.0,
      "Half-width of the calibrated precursor window in robust standard deviations of the precursor errors of the "
      "calibration PSMs, around their median (asymmetric about zero when the run has an offset). 0 keeps the configured "
      "precursor window and only measures and reports the errors: precursor yields are flat from 5 to 50 ppm, and a "
      "tightened precursor window cost identifications on every Orbitrap HCD set of the benchmark (heavy tails), while "
      "the fragment window gains. A value such as 4 tightens it, within calibration:min_precursor_tolerance and the "
      "configured window, when the window covers 98 % of the calibration PSMs.");
    defaults_.setMinFloat("calibration:precursor_sigma_factor", 0.0);
    defaults_.setValue("calibration:min_precursor_tolerance", 0.0,
      "Smallest calibrated precursor tolerance per side, in precursor:mass_tolerance_unit (0: 2.5 ppm or 0.005 Da). "
      "The calibrated window never exceeds the configured one.");
    defaults_.setMinFloat("calibration:min_precursor_tolerance", 0.0);
    defaults_.setValue("calibration:min_fragment_tolerance", 0.0,
      "Smallest calibrated fragment tolerance, in fragment:mass_tolerance_unit (0: 10 ppm or 0.02 Da; 5 ppm or 0.01 Da "
      "with calibration:recalibrate). The calibrated tolerance never exceeds the configured one.");
    defaults_.setMinFloat("calibration:min_fragment_tolerance", 0.0);
    defaults_.setValue("calibration:recalibrate", "none",
      "Correct the m/z of the spectra by the mass errors the calibration pass measures, before the main search: "
      "'offset' subtracts the median error, 'linear' a line in m/z fitted to the errors (precursor errors against "
      "the precursor m/z, fragment errors against the fragment m/z), 'curve' a cubic polynomial in the square root of "
      "the fragment m/z, fitted to all peaks within 150 ppm of the fragments of the calibration PSMs (for data whose "
      "fragment error varies with m/z by more than the tolerance, e.g. a time-of-flight calibration with too few "
      "terms; with a ppm fragment tolerance only, otherwise the line; the precursor m/z is corrected as with 'offset'; "
      "the curve is measured on the peaks as measured, whatever fragment:query_spectrum is, and subtracted from each "
      "peak at the m/z it was measured at, a charge-reduced one before its charge reduction; a sample of about 10000 "
      "calibration spectra gives a first curve, "
      "then all of them are scored again as corrected by the last curve and the curve is fitted again, until it moves "
      "by at most 2 ppm where the fragments are (95th percentile), at most three passes; the curve is applied to the "
      "searched spectra once, at the end), each "
      "per retention-time chunk "
      "(calibration:recalibrate_rt_chunks) and interpolated between the chunks (the fragment curve: one per run); a chunk "
      "of the precursor model whose calibration PSMs are mostly false matches (more than a quarter of them decoy hits) "
      "takes the model of its neighbours. The precursor m/z and the fragment "
      "peaks of the searched MS2 spectra are corrected in place (the candidate retrieval, the scoring and the PSMs' "
      "mass errors use the corrected values; a PeakMap passed to the library is corrected too); the PSMs report the "
      "observed precursor m/z and their fragment annotations the observed peak m/z (with 'curve' the corrected one). The windows are then derived from "
      "the residual errors, with a fragment floor of 5 ppm (0.01 Da) unless calibration:min_fragment_tolerance is set. "
      "The co-isolated precursors of a chimeric search, from the same survey scans, are corrected by the precursor "
      "model. 'none' measures only.");
    defaults_.setValidStrings("calibration:recalibrate", {"none", "offset", "linear", "curve"});
    defaults_.setValue("calibration:recalibrate_rt_chunks", 1,
      "Retention-time chunks of the recalibration models (calibration:recalibrate): the calibration PSMs are split in "
      "acquisition order into this many groups of equal size (fewer when a group would hold less than "
      "calibration:min_psms PSMs), one model each, interpolated between the groups' median retention times. 1: one "
      "model for the run; 10 follows an offset that changes over the run (the pass samples each tenth of it).");
    defaults_.setMinInt("calibration:recalibrate_rt_chunks", 1);

    defaults_.setValue("database:chunk_size", 0,
      "Split the protein database into chunks of at most this many proteins for fragment index "
      "building. 0 = automatic: the entire database at once if the available memory (and that of the GPU, "
      "if it searches) holds its index, else the fewest chunks that fit (whole on the CPU rather than in more than 8 for the GPU); for "
      "three or more files, or fewer with many spectra, also those whose fragment index the GPU holds, if it does not hold that of the entire database. The size is estimated from a sample "
      "of the database. In searches of files only (not of spectra in memory); not with chimeric:enabled, low_memory 'true' or rescore_reuse:mode 'joint' and 'static', "
      "which need the entire database at once. A number of at least the database size (with decoys) always "
      "loads it at once. Each chunk builds its own fragment index. Fragment-index searches merge candidates across chunks "
      "before detailed scoring, applying scoring:max_candidates_per_spectrum once per spectrum. "
      "Nonspecific peptide-mass searches retain per-chunk scoring. "
      "Calibration (when enabled) searches its spectra against every chunk as well; with more than 8 chunks or "
      "calibration:recalibrate curve, against a sample of the database of the size of a chunk, which changes about 1 % "
      "of the PSMs. In multi-file mode (-in a.mzML b.mzML), "
      "each chunk's fragment index is built once and all files are searched "
      "against it before the next chunk is indexed. The preprocessed MS2 spectra and retained candidates of these files "
      "(about 32 bytes per candidate, up to scoring:max_candidates_per_spectrum per spectrum) stay in memory meanwhile: "
      "if it does not hold those of all files, the files are searched in groups, each against all chunks.");
    defaults_.setValue("database:partition_strategy", "protein",
      "Experimental multi-file closed-search partitioning. Mass strategies spool peptide records to temporary disk "
      "and use chunk_size for digest batches only. Requires simple specific digestion, deduplication, calibration off "
      "and no active protein-terminal variable modifications. compact adds evidence spill, exact peptide keys and "
      "a match-count bound. scheduled adds smaller scheduling blocks.",
      {"advanced"});
    defaults_.setValidStrings("database:partition_strategy", {"protein", "mass", "compact", "scheduled"});
    defaults_.setValue("database:mass_bin_width", 64,
      "Precursor mass interval per disk-backed partition in Da. Smaller intervals reduce the largest "
      "fragment index at the expense of additional boundary queries and more temporary files.", {"advanced"});
    defaults_.setMinInt("database:mass_bin_width", 16);
    defaults_.setMaxInt("database:mass_bin_width", 512);
    defaults_.setMinInt("database:chunk_size", 0);

    defaults_.setValue("chimeric:enabled", "false",
      "Also identify precursors co-isolated with the selected one (after the andes chimeric cascade). The survey scan of "
      "each MS2 spectrum is searched for isotope envelopes in its isolation window that fit averagine (needs centroided "
      "MS1 spectra in the input and isolation windows on the precursors). After the search, the peaks the best hit of the "
      "spectrum explains are removed, and the rest is searched for each co-isolated precursor in turn, at its m/z and "
      "charge; the best hit of each removes the peaks it explains before the next is searched. The best hit's peptide is "
      "not a hit of a co-isolated precursor, and a co-isolated precursor whose best hit repeats a PSM of the spectrum "
      "(same peptide and charge) is dropped. These PSMs get the spectrum reference of their spectrum and the PSM meta "
      "value 'chimeric_rank' 2 (the others 1). Not with database:chunk_size > 0.");
    defaults_.setValidStrings("chimeric:enabled", {"true", "false"});
    defaults_.setValue("chimeric:max_coisolated", 4, "At most this many co-isolated precursors per spectrum, the most intense first.");
    defaults_.setMinInt("chimeric:max_coisolated", 1);
    defaults_.setValue("chimeric:max_kl", 0.3,
      "Largest Kullback-Leibler divergence of an isotope envelope in the survey scan from averagine (first four isotope "
      "peaks) to accept it as a co-isolated precursor.");
    defaults_.setMinFloat("chimeric:max_kl", 0.0);
    defaults_.setValue("chimeric:top_hits", 3,
      "At most this many hits of a co-isolated precursor are reported (and at most report:top_hits). Each takes about as "
      "much memory as a hit of a spectrum.");
    defaults_.setMinInt("chimeric:top_hits", 1);
    defaults_.setValue("chimeric:mz_tolerance", 10.0, "Tolerance (ppm) for the m/z of the isotope peaks in the survey scan.");
    defaults_.setMinFloat("chimeric:mz_tolerance", 0.0);
    defaults_.setSectionDescription("chimeric", "Search of precursors co-isolated with the selected one (chimeric spectra).");

    defaults_.setSectionDescription("calibration",
      "Automatic mass tolerances (two-pass search). A fast first pass on the most intense spectra measures the offset and "
      "spread of the precursor and fragment mass errors of the run; the main search uses windows derived from them, "
      "never wider than the configured tolerances.");

    FragmentIndex::restrictSearchParameters(defaults_); // the bounds of the parameters it shares with the FragmentIndex
    // VerSE defines the parameters it shares with the FragmentIndex itself and passes its values on by name
    // (fragmentIndexParameters_()): fail if one of them is missing or defined differently, e.g. after a rename
    FragmentIndex::checkSharedParameters(defaults_, fragmentIndexParametersNotShared());

    defaultsToParam_();
  }

  void VerSEAlgorithm::updateMembers_()
  {
    // inverted ranges and an invalid peptide:motif, before anything is read (the FragmentIndex checks them again)
    FragmentIndex::checkSearchParameters(param_, parameter_name_prefix_);

    precursor_mass_tolerance_lower_ = param_.getValue("precursor:mass_tolerance_lower");
    precursor_mass_tolerance_upper_ = param_.getValue("precursor:mass_tolerance_upper");
    precursor_mass_tolerance_unit_ = param_.getValue("precursor:mass_tolerance_unit").toString();

    precursor_min_charge_ = param_.getValue("precursor:min_charge");
    precursor_max_charge_ = param_.getValue("precursor:max_charge");

    peptdeep_enable_ = param_.getValue("peptdeep:enable").toString() == "true";
    peptdeep_ms2_model_ = param_.getValue("peptdeep:ms2_model").toString();
    peptdeep_rt_model_ = param_.getValue("peptdeep:rt_model").toString();
    peptdeep_instrument_ = param_.getValue("peptdeep:instrument").toString();
    peptdeep_nce_ = param_.getValue("peptdeep:nce");
    peptdeep_rt_model_type_ = param_.getValue("peptdeep:rt_model_type").toString();
    peptdeep_batch_size_ = param_.getValue("peptdeep:batch_size");

    peaks_keep_n_ = (Size)(int)param_.getValue("peaks:keep_n");
    peaks_window_top_ = (Int)param_.getValue("peaks:window_top");
    peaks_window_type_ = param_.getValue("peaks:window_type").toString();

    fragment_mass_tolerance_ = param_.getValue("fragment:mass_tolerance");
    // Every scoring method and the fragment index match within this tolerance (0, negative and NaN tolerances match
    // nothing, infinity everything), and HyperScore::computeMassAccuracy() and local fragment evidence require it.
    // Checked here, before the parallel scoring loops.
    if (! std::isfinite(fragment_mass_tolerance_) || fragment_mass_tolerance_ <= 0.0)
    {
      throw Exception::InvalidParameter(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION,
        paramName_("fragment:mass_tolerance") + " must be finite and positive (got " + std::to_string(fragment_mass_tolerance_) + ").");
    }

    fragment_mass_tolerance_unit_ = param_.getValue("fragment:mass_tolerance_unit").toString();

    // Resolve the MS2 deisotoping mode (fragment:deisotope = auto|true|false) ONCE.
    // The Deisotoper supports a fragment tolerance <= 100 ppm / <= 0.1 Da and throws
    // otherwise; consult its non-throwing predicate so the limit lives in one place
    // (OpenMS#9619). 'false' never deisotopes; 'true'/'auto' deisotope only when the
    // tolerance is supported -- 'true' fails fast here with a clear parameter error
    // rather than aborting later inside preprocessSpectra_'s OpenMP region, while
    // 'auto' silently skips deisotoping for low-resolution data.
    const std::string deisotope_mode = param_.getValue("fragment:deisotope").toString();
    const bool deisotope_supported =
      Deisotoper::isToleranceSupported(fragment_mass_tolerance_, fragment_mass_tolerance_unit_ == "ppm");
    // Resolved from the configured tolerance, with the deisotoper's resolution boundary; calibration does not switch it.
    const std::string query_spectrum = param_.getValue("fragment:query_spectrum").toString();
    query_raw_spectrum_ = query_spectrum == "raw" || (query_spectrum == "auto" && deisotope_supported);
    deisotope_requested_ = (deisotope_mode != "false");
    if (deisotope_mode == "true" && !deisotope_supported)
    {
      throw Exception::InvalidParameter(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION,
        paramName_("fragment:deisotope") + "=true requires a high-resolution fragment tolerance (<= 0.1 Da or <= 100 ppm). "
        "Use 'auto' (deisotopes only for high-resolution data) or 'false' for low-resolution data.");
    }
    if (deisotope_mode == "auto" && !deisotope_supported)
    {
      OPENMS_LOG_WARN << "[VerSE] Fragment tolerance " << fragment_mass_tolerance_
                      << (fragment_mass_tolerance_unit_ == "ppm" ? " ppm" : " Da")
                      << " exceeds the deisotoping limit (100 ppm / 0.1 Da); skipping MS2 "
                      << "deisotoping (expected for low-resolution data)." << endl;
    }
    deisotoping_.min_peaks = static_cast<unsigned int>(static_cast<int>(param_.getValue("fragment:deisotope_min_peaks")));
    deisotoping_.charge_cap_precursor = param_.getValue("fragment:deisotope_charge_cap").toString() == "precursor";
    deisotoping_.sum_intensity = param_.getValue("fragment:deisotope_sum_intensity").toBool();

    // Spectra that are not deisotoped keep multiply charged fragments at their own m/z;
    // deisotoped spectra hold charge-1 fragments only.
    const std::string fragment_charges = param_.getValue("scoring:fragment_charges").toString();
    const bool deisotoped = deisotope_requested_ && deisotope_supported;
    scoring_multiple_charges_ = fragment_charges == "multiple" || (fragment_charges == "auto" && ! deisotoped);
    scoring_max_charge_ = static_cast<int>(param_.getValue("fragment:max_charge"));

    // Mass-accuracy weighting needs fragment errors of a few ppm; 'auto' uses it for high-resolution ppm tolerances only.
    const std::string scoring_method = param_.getValue("scoring:method").toString();
    const bool high_resolution_ppm = fragment_mass_tolerance_unit_ == "ppm" && deisotope_supported;
    mass_accuracy_score_ = scoring_method == "mass_accuracy" || (scoring_method == "auto" && high_resolution_ppm);
    mass_error_sd_ppm_ = param_.getValue("scoring:mass_error_sd");
    min_matched_ions_ = static_cast<UInt>(static_cast<int>(param_.getValue("fragment:min_matched_ions")));
    if (mass_accuracy_score_ && (! std::isfinite(mass_error_sd_ppm_) || mass_error_sd_ppm_ <= 0.0))
    {
      throw Exception::InvalidParameter(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION, paramName_("scoring:mass_error_sd") + " must be finite and positive.");
    }
    if (scoring_method == "mass_accuracy" && ! high_resolution_ppm)
    {
      OPENMS_LOG_WARN << "[VerSE] scoring:method=mass_accuracy weights fragment matches by a " << mass_error_sd_ppm_
                      << " ppm kernel, but the fragment tolerance is " << fragment_mass_tolerance_
                      << (fragment_mass_tolerance_unit_ == "ppm" ? " ppm" : " Da")
                      << "; matches far from the theoretical m/z score little. 'auto' uses HyperScore for such tolerances." << endl;
    }

    modifications_fixed_ = ListUtils::toStringList<std::string>(param_.getValue("modifications:fixed"));
    set<std::string> fixed_unique(modifications_fixed_.begin(), modifications_fixed_.end());
    if (fixed_unique.size() != modifications_fixed_.size())
    {
      OPENMS_LOG_WARN << "Duplicate fixed modification provided. Making them unique." << endl;
      modifications_fixed_.assign(fixed_unique.begin(), fixed_unique.end());
    }
    // fixed terminal modifications the fragment index cannot restrict: fail here, not after reading the database
    FragmentIndex::checkFixedModifications(modifications_fixed_, parameter_name_prefix_);

    modifications_variable_ = ListUtils::toStringList<std::string>(param_.getValue("modifications:variable"));
    set<std::string> var_unique(modifications_variable_.begin(), modifications_variable_.end());
    if (var_unique.size() != modifications_variable_.size())
    {
      OPENMS_LOG_WARN << "Duplicate variable modification provided. Making them unique." << endl;
      modifications_variable_.assign(var_unique.begin(), var_unique.end());
    }
    // A modification that is fixed as well applies everywhere already: the remedy is to drop the fixed one.
    const auto also_fixed = [this](const std::string& mod)
    {
      return std::find(modifications_fixed_.begin(), modifications_fixed_.end(), mod) != modifications_fixed_.end();
    };
    for (const std::string& mod : FragmentIndex::shadowedVariableTerminalModifications(modifications_fixed_, modifications_variable_))
    {
      if (also_fixed(mod))
      {
        OPENMS_LOG_WARN << "Variable modification '" << mod << "' is not searched: it is also a fixed modification, which "
                        << "applies to every such terminus. To search the terminus with and without it, remove it from "
                        << "modifications:fixed." << endl;
        continue;
      }
      OPENMS_LOG_WARN << "Variable modification '" << mod << "' is not searched: a fixed modification already sits on "
                      << "that terminus, which carries one modification. To search it, specify the fixed terminal "
                      << "modification as a variable one as well." << endl;
    }
    for (const std::string& mod : FragmentIndex::shadowedVariableResidueModifications(modifications_fixed_, modifications_variable_))
    {
      if (also_fixed(mod))
      {
        OPENMS_LOG_WARN << "Variable modification '" << mod << "' is not searched: it is also a fixed modification, which "
                        << "applies to every such residue. To search the residue with and without it, remove it from "
                        << "modifications:fixed." << endl;
        continue;
      }
      OPENMS_LOG_WARN << "Variable modification '" << mod << "' is not searched: a fixed modification already sits on "
                      << "that residue, which carries one modification. To search it, specify the fixed residue "
                      << "modification as a variable one instead." << endl;
    }

    modifications_max_variable_mods_per_peptide_ = param_.getValue("modifications:variable_max_per_peptide");

    enzyme_ = param_.getValue("enzyme").toString();

    peptide_min_size_ = param_.getValue("peptide:min_size");
    peptide_max_size_ = param_.getValue("peptide:max_size");
    peptide_missed_cleavages_ = param_.getValue("peptide:missed_cleavages");
    peptide_enzyme_specificity_ = EnzymaticDigestion::getSpecificityByName(
      param_.getValue("peptide:enzyme_specificity").toString());

    report_top_hits_ = param_.getValue("report:top_hits");
    rescore_top_hits_ = static_cast<Size>(static_cast<int>(param_.getValue("rescoring:top_hits")));
    isotope_error_observed_minus_theoretical_ =
      param_.getValue("report:isotope_error_convention").toString() == "observed_minus_theoretical";

    const std::string decoy_mode_str = param_.getValue("decoys").toString();
    if (decoy_mode_str == "generate")   { decoy_mode_ = DecoyMode_::GENERATE; }
    else if (decoy_mode_str == "ignore") { decoy_mode_ = DecoyMode_::IGNORE; }
    else                                 { decoy_mode_ = DecoyMode_::AUTO; }
    decoy_prefix_ = param_.getValue("decoy_prefix").toString();
    decoy_keep_termini_ = param_.getValue("decoy_method").toString() == "keep_termini";
    decoy_parity_report_ = param_.getValue("decoy_parity_report").toBool();
    terminal_features_ = param_.getValue("rescoring:terminal_features").toString() == "true";
    stratum_q_values_ = param_.getValue("rescoring:stratum_q_values").toString() == "true";
    annotate_psm_ = ListUtils::toStringList<std::string>(param_.getValue("annotate:PSM"));
    if (peptdeep_enable_
        && std::find(annotate_psm_.begin(), annotate_psm_.end(), "ALL") == annotate_psm_.end()
        && std::find(annotate_psm_.begin(), annotate_psm_.end(), Constants::UserParam::FRAGMENT_ANNOTATION_USERPARAM) == annotate_psm_.end())
    {
      // PeptDeepRescoring compares the predicted with the annotated fragment peaks of each PSM
      throw Exception::InvalidParameter(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION,
        paramName_("peptdeep:enable") + " needs the fragment annotation of the PSMs: " + paramName_("annotate:PSM") + " must contain 'ALL' or '"
        + std::string(Constants::UserParam::FRAGMENT_ANNOTATION_USERPARAM) + "'.");
    }
    self_trained_ion_priors_ = param_.getValue("annotate:self_trained_ion_priors").toBool();
    ion_prior_model_ = param_.getValue("annotate:ion_prior_model").toString() == "basic"
                         ? FragmentIonLikelihoodModel::ContextSet::BASIC : FragmentIonLikelihoodModel::ContextSet::RICH;
    ion_prior_scored_peaks_ = param_.getValue("annotate:ion_prior_peaks").toString() == "scored";
    ion_prior_max_fragment_charge_ = static_cast<int>(param_.getValue("annotate:ion_prior_max_fragment_charge"));
    ion_prior_train_fdr_ = param_.getValue("annotate:ion_prior_train_fdr");
    ion_prior_min_psms_ = static_cast<Size>(static_cast<int>(param_.getValue("annotate:ion_prior_min_psms")));
    {
      const StringList features = ListUtils::toStringList<std::string>(param_.getValue("annotate:ion_prior_features"));
      auto selected = [&features](const std::string& name) { return std::find(features.begin(), features.end(), name) != features.end(); };
      ion_prior_feature_llr_ = selected(Constants::UserParam::ION_PRIOR_LLR);
      ion_prior_feature_explained_ = selected(Constants::UserParam::ION_PRIOR_EXPLAINED);
      ion_prior_feature_topk_ = selected(Constants::UserParam::ION_PRIOR_TOPK_OBSERVED);
      if (self_trained_ion_priors_ && !(ion_prior_feature_llr_ || ion_prior_feature_explained_ || ion_prior_feature_topk_))
      {
        OPENMS_LOG_WARN << "[VerSE] annotate:self_trained_ion_priors is set, but annotate:ion_prior_features is empty: "
                        << "no ion priors are learned." << endl;
        self_trained_ion_priors_ = false;
      }
    }
    if (self_trained_ion_priors_ && decoy_mode_ == DecoyMode_::IGNORE)
    {
      // A target-only search has no target-decoy competition to select training PSMs, and Percolator cannot use its
      // output: nothing is learned or written (the output equals the one with the ion priors switched off).
      OPENMS_LOG_INFO << "[VerSE] annotate:self_trained_ion_priors: not applied to a target-only search (decoys=ignore)." << endl;
      self_trained_ion_priors_ = false;
    }
    rescore_ = param_.getValue("rescore").toString() == "true";
    max_train_psms_ = static_cast<Size>(static_cast<int>(param_.getValue("percolator:max_train_psms")));
    percolator_training_.subset_max_train = static_cast<int>(std::min<Size>(max_train_psms_, std::numeric_limits<int>::max()));
    percolator_training_.subset_mode = param_.getValue("rescoring:subset_mode").toString();
    percolator_training_.curve_start = static_cast<int>(param_.getValue("rescoring:curve_start"));
    percolator_training_.curve_min_gain = static_cast<double>(param_.getValue("rescoring:curve_min_gain"));
    percolator_training_.iterations = static_cast<int>(param_.getValue("rescoring:iterations"));
    percolator_training_.tron_epsilon = static_cast<double>(param_.getValue("rescoring:tron_epsilon"));
    percolator_training_.warm_start = param_.getValue("rescoring:warm_start").toString() == "true";
    percolator_training_.classic_training = param_.getValue("rescoring:classic_training").toString() == "true";
    percolator_training_.single_cneg = param_.getValue("rescoring:single_cneg").toString() == "true";
    percolator_training_.solver = param_.getValue("rescore_solver").toString();
    percolator_training_.use_pi0 = param_.getValue("rescoring:use_pi0").toString();
    percolator_training_.train_use_pi0 = param_.getValue("rescoring:train_use_pi0").toString() == "true";
    percolator_training_.calc_mass_feature = param_.getValue("rescoring:calc_mass_feature").toString() == "true";
    percolator_training_.fixed_enzyme_termini = param_.getValue("rescoring:fixed_enzyme_termini").toString() == "true";
    percolator_training_.peptide_level = param_.getValue("rescoring:peptide_level").toString() == "true";
    percolator_extra_ = Param();
    if (param_.getValue("rescore_method").toString() == "reset")
    {
      percolator_extra_.setValue("algorithm", "reset");
      for (const std::string key : {"salt", "learner", "audit", "stem_table", "representative", "mlp_crossfit", "decoys",
                                    "second_decoy_prefix"})
      {
        percolator_extra_.setValue("reset:" + key, param_.getValue("reset:" + key).toString());
      }
      for (const std::string key : {"iterations", "mlp_members", "mlp_hidden", "mlp_epochs", "mlp_warm_epochs", "mlp_norm_min_decoys"})
      {
        percolator_extra_.setValue("reset:" + key, static_cast<int>(param_.getValue("reset:" + key)));
      }
      if (static_cast<double>(param_.getValue("FDR:PSM")) > 0.0)
      {
        OPENMS_LOG_WARN << "[VerSE] rescore_method 'reset' with FDR:PSM > 0: the PSM q-values that FDR:PSM filters on are "
                           "heuristic under RESET (FDR is controlled at the peptide level: RESET:peptide_q_value)." << endl;
      }
    }
    reuse_mode_ = param_.getValue("rescore_reuse:mode").toString();
    reuse_max_train_ = static_cast<Size>(static_cast<int>(param_.getValue("rescore_reuse:max_train")));
    reuse_static_files_ = static_cast<Size>(static_cast<int>(param_.getValue("rescore_reuse:static_files")));
    reuse_max_shift_ = param_.getValue("rescore_reuse:max_shift");
    pooled_psm_fdr_ = param_.getValue("FDR:PSM_scope").toString() == "pooled";
    if (pooled_psm_fdr_ && (reuse_mode_ != "per_file" || !rescore_ || percolator_extra_.exists("algorithm") || decoy_mode_ == DecoyMode_::IGNORE || isOpenSearchMode_()))
    {
      throw Exception::IllegalArgument(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION,
        "FDR:PSM_scope pooled requires a closed search with rescore_reuse:mode per_file, rescore true, rescore_method percolator and decoys auto or generate.");
    }
    if (percolator_extra_.exists("algorithm") && reuse_mode_ != "per_file")
    {
      OPENMS_LOG_WARN << "[VerSE] rescore_reuse:mode '" << reuse_mode_ << "' does not apply with rescore_method 'reset' (the "
                         "reused models are Percolator models): every file is rescored by RESET ('per_file')." << endl;
      reuse_mode_ = "per_file";
    }
    fdr_psm_ = param_.getValue("FDR:PSM");
    fdr_psm_by_scored_charges_ = param_.getValue("FDR:PSM_groups").toString() == "scored_charges";
    fdr_protein_ = param_.getValue("FDR:protein");
    fdr_protein_inference_psm_ = param_.getValue("FDR:protein_inference_PSM");

    // Open search mode is automatically determined based on precursor tolerance in isOpenSearchMode_()

    add_a_ions_ = param_.getValue("ions:add_a_ions").toBool();
    add_b_ions_ = param_.getValue("ions:add_b_ions").toBool();
    add_c_ions_ = param_.getValue("ions:add_c_ions").toBool();
    add_x_ions_ = param_.getValue("ions:add_x_ions").toBool();
    add_y_ions_ = param_.getValue("ions:add_y_ions").toBool();
    add_z_ions_ = param_.getValue("ions:add_z_ions").toBool();
    add_zp1_ions_ = param_.getValue("ions:add_zp1_ions").toBool();
    ions_by_activation_ = param_.getValue("ions:by_activation").toBool();
    protein_mapping_from_index_ = param_.getValue("peptide:protein_mapping").toString() == "index";

    database_chunk_size_ = param_.getValue("database:chunk_size");
    chimeric_enabled_ = param_.getValue("chimeric:enabled").toBool();

    calibration_enabled_ = param_.getValue("calibration:enabled") == "true";
    calibration_subset_ratio_ = param_.getValue("calibration:subset_ratio");
    calibration_min_psms_ = param_.getValue("calibration:min_psms");
    calibration_sigma_factor_ = param_.getValue("calibration:sigma_factor");
    calibration_precursor_sigma_factor_ = param_.getValue("calibration:precursor_sigma_factor");
    calibration_min_precursor_tol_ = param_.getValue("calibration:min_precursor_tolerance");
    calibration_min_fragment_tol_ = param_.getValue("calibration:min_fragment_tolerance");
    calibration_recalibrate_ = param_.getValue("calibration:recalibrate").toString();
    calibration_recalibrate_rt_chunks_ = static_cast<Size>(static_cast<Int>(param_.getValue("calibration:recalibrate_rt_chunks")));
    if (calibration_enabled_ && isOpenSearchMode_())
    {
      OPENMS_LOG_WARN << "Warning: calibration not applicable in open-search mode." << std::endl;
    }
  }

  Size& VerSEAlgorithm::filesPerGroup_()
  {
    static Size files = 0;
    return files;
  }

  // =====================================================================
  // In-memory search: thin wrapper that builds a fresh SearchContext per call.
  // For repeated searches against the same database, prefer the
  // context-taking overload below.
  //
  // When database:chunk_size > 0 and the DB exceeds that size, the database
  // is split into chunks (DatabaseParts_): each chunk builds its own FragmentIndex, all spectra
  // are searched against each chunk, and their candidates are merged across chunks and scored
  // once, before a single postProcessHits_ + PeptideIndexing + FDR pass. This trades speed
  // (N × queries of the spectra) for memory (only one chunk's FragmentIndex in memory at a time).
  // =====================================================================
  VerSEAlgorithm::ExitCodes VerSEAlgorithm::search(
      PeakMap& spectra,
      const std::vector<FASTAFile::FASTAEntry>& fasta_db,
      vector<ProteinIdentification>& protein_ids,
      PeptideIdentificationList& peptide_ids) const
  {
    if (param_.getValue("database:partition_strategy").toString() != "protein")
      throw Exception::InvalidParameter(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION, "Mass routing requires the multi-file search interface");
    // Chunking disabled → take the existing single-context path (decoys built
    // lazily by prepareContext). The ctx is locally owned and not reused,
    // so opt in to eager FI release (M1) before PeptideIndexing.
    // ions:by_activation: index c and z+1 ions up front if electron-activated spectra are searched
    const bool electron_ions = countElectronActivated_(spectra) > 0;
    if (database_chunk_size_ == 0)
    {
      // single use: index only the peptides these spectra can reach
      std::function<const PeakMap*(Size)> searched_spectra;
      if (restrictIndexToSpectra_()) { searched_spectra = [&spectra](Size) { return &spectra; }; }
      SearchContext ctx = prepareContext_(std::vector<FASTAFile::FASTAEntry>(fasta_db), electron_ions, searched_spectra);
      ctx.release_fragment_index_after_scoring = true;
      return search(spectra, ctx, protein_ids, peptide_ids);
    }

    // Chunking configured: build the decoy-augmented DB once up-front, then
    // decide based on the AUGMENTED size. If the target DB is 3000 proteins
    // and chunk_size is 5000 with decoys enabled, the augmented DB (6000)
    // still exceeds chunk_size — decide-before-augment would have skipped
    // chunking and built a full FI 2× the user's declared memory budget.
    const DecoyStrategy_ strategy = resolveDecoyStrategy_(fasta_db);
    auto full_db = buildDecoyAugmentedDB_(fasta_db, strategy);
    SearchContext ctx;
    ctx.db = std::move(full_db);
    ctx.decoy_string = strategy.decoy_string;
    ctx.decoy_is_prefix = strategy.is_prefix;
    ctx.have_decoys = strategy.have_decoys;
    ctx.decoys_lack_initial_met = decoys_lack_initial_met_;
    ctx.release_fragment_index_after_scoring = true; // single-use ctx (M1)
    if (ctx.db.size() <= database_chunk_size_)
    {
      // Augmented DB fits in one chunk — use the single-context path but skip
      // prepareContext's internal decoy re-generation by building ctx inline.
      startProgress(0, 1, "Building fragment index...");
      ctx.fragment_index.setParameters(fragmentIndexParameters_(electron_ions));
      ctx.fragment_index.build(ctx.db);
      ctx.electron_ions = electron_ions;
      endProgress();
      logPlan_(ctx.fragment_index, "the whole database");
      reportDecoyParity_(ctx);
      return search(spectra, ctx, protein_ids, peptide_ids);
    }
    SharedSearchStats stats;
    DatabaseParts_ parts(*this, ctx, stats, {std::string()}, 1); // (this thread searches, with its threads)
    parts.keepPeptides(VerSEResources::reserve(VerSEResources::availableMemory()), 0); // (a calibration takes each part twice)
    parts.search(0, [&spectra](Size) { return std::move(spectra); }, {}, 1);
    in_parts_ = parts.take(0);
    spectra = std::move(in_parts_->spectra);
    return search(spectra, ctx, protein_ids, peptide_ids);
  }

  // =====================================================================
  // In-memory search using a pre-built SearchContext (no index rebuild).
  // Takes the context by non-const reference because the underlying
  // FragmentIndex::querySpectrum() and PeptideIndexing::run() APIs are both
  // non-const, even though neither conceptually mutates shared state.
  // =====================================================================
  VerSEAlgorithm::ExitCodes VerSEAlgorithm::search(
      PeakMap& spectra,
      SearchContext& ctx,
      vector<ProteinIdentification>& protein_ids,
      PeptideIdentificationList& peptide_ids) const
  {
    // Reset the per-run statistics bridge for this file. Callers copy it into
    // their SearchResult::stats after search() returns OK. The same for the pre-FDR PSMs: a copy
    // left by an earlier search must not end up in this file's result.
    last_run_stats_ = RunStatistics{};
    last_run_stats_.input_file = searched_file_;
    last_percolator_ = PercolatorRescoring{};
    pre_fdr_peptide_ids_ = PeptideIdentificationList();
    inference_only_peptide_ids_ = PeptideIdentificationList();
    // A file of a search in parts of the database: prepared, calibrated and searched against all parts but the last one
    const std::shared_ptr<FileInParts_> in_parts = std::move(in_parts_);

    // chimeric:enabled: find the precursors co-isolated with the selected one in the survey scans, which are not
    // searched themselves
    if (chimeric_enabled_ && !chimericSearch_() && !in_parts)
    {
      OPENMS_LOG_WARN << "[VerSE] chimeric:enabled is not supported with database:chunk_size > 0 and is ignored." << std::endl;
    }
    if (chimericSearch_())
    {
      std::vector<MSSpectrum>& all = spectra.getSpectra();
      const bool survey_scans = std::any_of(all.begin(), all.end(), [](const MSSpectrum& s) { return s.getMSLevel() == 1; });
      if (survey_scans)
      {
        const Size found = CoIsolationDetector::annotate(spectra, precursor_min_charge_, precursor_max_charge_,
                                                         param_.getValue("chimeric:mz_tolerance"), true,
                                                         param_.getValue("chimeric:max_kl"),
                                                         static_cast<Size>(static_cast<int>(param_.getValue("chimeric:max_coisolated"))));
        all.erase(std::remove_if(all.begin(), all.end(), [](const MSSpectrum& s) { return s.getMSLevel() == 1; }), all.end());
        OPENMS_LOG_INFO << "[VerSE] Chimeric search: " << found << " co-isolated precursors in the isolation windows of "
                        << spectra.size() << " spectra." << std::endl;
      }
      else if (std::none_of(all.begin(), all.end(), [](const MSSpectrum& s) { return s.metaValueExists(CoIsolationDetector::META_MZ); }))
      {
        OPENMS_LOG_WARN << "[VerSE] chimeric:enabled needs the survey (MS1) scans, which the spectra do not include;"
                        << " no co-isolated precursors are searched." << std::endl;
      }
    }

    bool fragment_mass_tolerance_unit_ppm = (fragment_mass_tolerance_unit_ == "ppm");

    bool open_search = isOpenSearchMode_();
    OPENMS_LOG_INFO << "[VerSE] open_search=" << (open_search ? "true" : "false")
                    << " (precursor tolerance [-" << precursor_mass_tolerance_lower_
                    << ", +" << precursor_mass_tolerance_upper_ << "] "
                    << precursor_mass_tolerance_unit_ << ")" << std::endl;

    takeBackThreadsOfEndedRead(); // here and between the other phases: see BackgroundSpectra
    startProgress(0, 1, "Filtering spectra...");
    FragmentIonLikelihoodModel::PeakLists ion_evidence; // annotate:self_trained_ion_priors
    PeakMap evidence_spectra, query_spectra;
    PeakMap* query_ptr = keepsMeasuredPeaks_() ? &query_spectra : nullptr;
    PeakMap* evidence_ptr = param_.getValue("annotate:local_fragment_evidence").toBool() ? &evidence_spectra : nullptr;
    PeakCharges_ peak_charges; // calibration:recalibrate curve: the correction in place (applyRecalibration_())
    if (in_parts)
    {
      ion_evidence = std::move(in_parts->ion_evidence);
      evidence_spectra = std::move(in_parts->evidence_spectra);
      query_spectra = std::move(in_parts->query_spectra);
    }
    else { preprocessSearchedSpectra_(spectra, "", &ion_evidence, evidence_ptr, query_ptr, &peak_charges); }
    endProgress();
    if (context_ready_) { context_ready_(); }
    setNtermOptions_(ctx.decoys_lack_initial_met); // (the context may come from another object, or from before setParameters())

    // ions:by_activation: electron-activated spectra are also scored with c and z+1 ions, so the
    // index must hold them. A context without them is left unchanged, as other searches may share
    // it; this call builds its own index instead.
    const Size n_electron_activated = countElectronActivated_(spectra);
    FragmentIndex electron_index;
    FragmentIndex* index = &ctx.fragment_index;
    if (n_electron_activated > 0)
    {
      OPENMS_LOG_INFO << "[VerSE] " << n_electron_activated << " of " << spectra.size()
                      << " spectra are electron-activated (ETD, ECD, EThcD or ETciD) and are also scored"
                      << " with c and z+1 ions." << std::endl;
      if (!ctx.electron_ions)
      {
        OPENMS_LOG_WARN << "[VerSE] The prepared fragment index holds no c and z+1 ions; building one for this"
                        << " search. prepareContext(fasta_db, true) prepares a context that has them." << std::endl;
        startProgress(0, 1, "Building fragment index with c and z+1 ions...");
        electron_index.setParameters(fragmentIndexParameters_(true));
        electron_index.build(ctx.db);
        endProgress();
        index = &electron_index;
      }
    }

    // Reference the prepared (decoy-augmented) database and the fragment index to search.
    std::vector<FASTAFile::FASTAEntry>& db = ctx.db;
    FragmentIndex& fragment_index_ = *index;
    const bool release_index_after_scoring = ctx.release_fragment_index_after_scoring || before_index_release_; // (the last file of several)

    // Effective tolerances: may be overridden by calibration pass below.
    // The precursor scalar passed to postProcessHits_ is the widest bound
    // (legacy API); calibration may narrow it. Fragment tolerance is a
    // single scalar throughout.
    double effective_precursor_tol = std::max(precursor_mass_tolerance_lower_,
                                              precursor_mass_tolerance_upper_);
    double effective_fragment_tol = fragment_mass_tolerance_;

    // The tolerances of the queries, which calibration may narrow. Not set in the index: the searches of other files
    // query it at the same time with theirs.
    FragmentIndex::Tolerances tolerances = fragment_index_.getTolerances();
    // Calibration also changes the tolerance members, which must not leak into the next search of this instance.
    const OnScopeExit restore_tolerances([this, lower = precursor_mass_tolerance_lower_, upper = precursor_mass_tolerance_upper_]() noexcept
    {
      precursor_mass_tolerance_lower_ = lower;
      precursor_mass_tolerance_upper_ = upper;
    });

    // --- Optional calibration pass ---
    // The model that the peak lists beside the spectra (evidence_spectra and ion_evidence) still have to be corrected by: where
    // they are read, one after the other, instead of in one more pass over all of them. nullptr: they are as searched.
    const MzRecalibration_* evidence_recalibration = nullptr;
    last_calibration_result_ = CalibrationResult_(); // (of this search only; recorded in the search parameters below)
    if (calibration_enabled_ && !open_search)
    {
      startProgress(0, 1, "Running calibration pass...");
      StopWatch sw_cal; sw_cal.start();
      {
        OnScopeExit end_progress([this]() { endProgress(); }); // also when the calibration loop rethrows
        const CalibrationResult_* const given = calibrationGiven_(file_index_);
        const auto calibrate = [&](FragmentIndex& of, const std::span<const FASTAFile::FASTAEntry> proteins, const CalibrationPart_* part)
        {
          return runCalibrationPass_(spectra, of, proteins, query_ptr, ctx.have_decoys ? ctx.decoy_string : std::string(), ctx.decoy_is_prefix, &peak_charges, part);
        };
        last_calibration_result_ = in_parts ? std::move(in_parts->calibration) : given != nullptr ? *given
                                   : ctx.other_parts.empty() ? calibrate(fragment_index_, db, nullptr) : CalibrationResult_();
        // Parts on devices of their own: the candidates of all are merged, in the order of the parts that DatabaseParts_::search() takes
        std::vector<std::vector<FragmentIndex::RankedPeptide>> candidates;
        for (Size p = given == nullptr && !ctx.other_parts.empty() ? ctx.other_parts.size() + 1 : 0; p-- > 0;)
        {
          const CalibrationPart_ part {db, p * ctx.part_size, p == 0, candidates};
          last_calibration_result_ = calibrate(ctx.indexOfPart(p), ctx.proteinsOfPart(p), &part);
        }
      }
      sw_cal.stop();
      last_run_stats_.seconds_calibration = sw_cal.getClockTime();
      const CalibrationResult_& cal = last_calibration_result_;

      if (cal.success)
      {
        // Fragment-side calibration is independent of the precursor positive-magnitude
        // representability check — always apply it when calibration succeeds.
        cal.narrow(tolerances);
        effective_fragment_tol = cal.fragment_tolerance;

        if (!cal.extreme_bias)
        {
          // Refresh algo-level member copies — OpenSearchModificationAnalysis reads them
          // via computeModMatchTolerance_() and would otherwise see stale pre-calibration
          // values.
          precursor_mass_tolerance_lower_ = cal.cal_lower;
          precursor_mass_tolerance_upper_ = cal.cal_upper;
          effective_precursor_tol = std::max(cal.cal_lower, cal.cal_upper);

          OPENMS_LOG_INFO << "[VerSE] Calibration: shift=" << StringUtils::number(cal.precursor_shift, 2)
                          << " spread=" << StringUtils::number(cal.precursor_spread, 2) << " "
                          << precursor_mass_tolerance_unit_
                          << " -> window [-" << StringUtils::number(cal.cal_lower, 2) << ", +" << StringUtils::number(cal.cal_upper, 2) << "]"
                          << std::endl;
        }
        else
        {
          OPENMS_LOG_WARN << "[VerSE] Calibration: the precursor errors have (almost) zero spread (sigma="
                          << cal.precursor_sigma << " " << precursor_mass_tolerance_unit_
                          << "): the configured precursor window is kept. Fragment calibration is still applied." << std::endl;
          // Precursor bounds unchanged; fragment_tolerance applied above.
        }

        if (!in_parts)
        {
          evidence_recalibration = cal.appliedFragmentRecalibration();
          const bool later = evidence_recalibration != nullptr;
          applyRecalibration_(cal, spectra, query_ptr, later ? nullptr : evidence_ptr, later ? nullptr : &ion_evidence, &peak_charges);
        }
      }
    }
    if (!query_raw_spectrum_) // (kept for the calibration only)
    {
      freeInParallel(query_spectra);
      query_ptr = nullptr;
    }

    // Capture the mod-match tolerance reflecting the current (post-calibration)
    // member state. This fires unconditionally — even for closed searches that
    // won't invoke OpenSearchModificationAnalysis — so tests can observe whether
    // calibration wiring reaches the helper regardless of search mode. search()
    // itself does not run OSMA: the searchWithModificationAnalysis wrappers run it
    // on the PSMs returned here and read this field instead of re-computing (by
    // then the members are reset to user-configured values).
    last_mod_match_tolerance_used_ = computeModMatchTolerance_();

    // spectrum generators with the ion series of the FragmentIndex
    const SpectrumGenerators_ generators = spectrumGenerators_();

    // storage for the PSMs of every spectrum (each grows on the thread that scores the spectrum)
    vector<vector<AnnotatedHit_> > annotated_hits(spectra.size(), vector<AnnotatedHit_>());
    std::vector<CandidatePoolStats_> pool_stats(spectra.size());
    if (in_parts)
    {
      annotated_hits = std::move(in_parts->hits);
      pool_stats = std::move(in_parts->pool_stats);
    }

    bool open_search_mode = open_search;

    StopWatch sw_search; sw_search.start();
    if (!in_parts || !in_parts->last_part.empty()) // (else searched already)
    {
      // (parts on devices of their own: one after the other; the candidates of all are scored after the last one)
      const bool parts_beside = !ctx.other_parts.empty();
      for (Size p = 0; p <= ctx.other_parts.size(); ++p)
      {
        scoreSpectraAgainstIndex_(spectra, p == 0 ? fragment_index_ : ctx.other_parts[p - 1], in_parts ? in_parts->last_part : ctx.proteinsOfPart(p), generators,
                                  effective_fragment_tol, fragment_mass_tolerance_unit_ppm,
                                  open_search_mode, annotated_hits, pool_stats,
                                  "Scoring peptide models against spectra...", query_ptr, in_parts || parts_beside ? &db : nullptr,
                                  in_parts ? in_parts->offset : p * ctx.part_size, nullptr, &tolerances,
                                  in_parts ? std::optional<bool>(true) : std::nullopt);
      }
    }
    // No file searches after this one, or next to it (index_kept_; else before_index_release_ waits for those and gives it up): a host
    // index beside the device that is not ready yet is not needed any more
    if (release_index_after_scoring && !index_kept_) { fragment_index_.abandonHost(); }
    // The search of the next file may start
    if (index_kept_) { index_kept_(); }
    FragmentIonLikelihoodModel::PeakLists* const ion_evidence_ptr = self_trained_ion_priors_ && !ion_prior_scored_peaks_ ? &ion_evidence : nullptr;
    if (in_parts && in_parts->evidence_to_come && (evidence_ptr != nullptr || ion_evidence_ptr != nullptr))
    {
      deisotopeQuerySpectra_(query_spectra, ion_evidence_ptr);
      if (evidence_ptr != nullptr) { evidence_spectra = std::move(query_spectra); }
    }
    freeInParallel(query_spectra);

    // chimeric:enabled: search the co-isolated precursors in what the other PSMs of their spectrum leave of it. Their
    // hits and pool statistics are appended after those of the searched spectra; their residual spectra are built
    // only after the fragment index is released (below), and removed again after the post-processing.
    const Size n_searched_spectra = spectra.size();
    std::vector<CoIsolatedPSM_> coisolated;
    std::vector<Size> coisolated_parent;
    if (chimericSearch_())
    {
      std::vector<std::vector<AnnotatedHit_>> coisolated_hits;
      std::vector<CandidatePoolStats_> coisolated_stats;
      searchCoIsolated_(spectra, annotated_hits, fragment_index_, db, generators, effective_fragment_tol,
                        fragment_mass_tolerance_unit_ppm, open_search_mode, tolerances, coisolated, coisolated_hits, coisolated_stats);
      annotated_hits.reserve(annotated_hits.size() + coisolated.size());
      pool_stats.reserve(pool_stats.size() + coisolated.size());
      coisolated_parent.reserve(coisolated.size());
      for (Size k = 0; k < coisolated.size(); ++k)
      {
        annotated_hits.push_back(std::move(coisolated_hits[k]));
        pool_stats.push_back(std::move(coisolated_stats[k]));
        coisolated_parent.push_back(coisolated[k].parent);
      }
    }

    // The parameters of the PeptideIndexing that maps the hits to their proteins below: the decoys as recorded in the
    // context (the same that were searched)
    const Param indexer_parameters = indexerParameters_(ctx.decoy_string, ctx.decoy_is_prefix);
    // peptide:protein_mapping = index: the protein occurrences of the hits' candidates are read from the index
    // while it is still there (the index holds them all, PeptideIndexing searches the whole database for them)
    ProteinMapping_ protein_mapping;
    if (protein_mapping_from_index_ && !in_parts && ctx.other_parts.empty())
    {
      std::vector<UInt32> candidates;
      for (const auto& hits : annotated_hits)
      {
        for (const auto& ah : hits) candidates.push_back(ah.index_peptide);
      }
      protein_mapping = buildProteinMapping_(fragment_index_, db, std::move(candidates), indexer_parameters, ctx.protein_mapping_cache.get());
    }

    // M1: release the fragment index eagerly when the caller opted in (single-
    // use context). All downstream work (postProcessHits_, open-search mod
    // analysis, PeptideIndexing) is FI-independent, and the subsequent
    // Aho-Corasick pass inside PeptideIndexing::run() is the RSS high-water
    // mark of the whole search on large databases. Freeing here cuts
    // hundreds of MB of steady-state peak on human-proteome runs.
    // Not unconditional: external callers building ctx via prepareContext()
    // and calling search(spectra, ctx, ...) multiple times would break.
    if (release_index_after_scoring)
    {
      if (before_index_release_)
      {
        sw_search.stop(); // (as the wait in front_done_())
        before_index_release_();
        sw_search.resume();
      }
      fragment_index_.clear();
      for (FragmentIndex& part : ctx.other_parts) { part.clear(); }
      if (only_search_ && !peptdeep_enable_) { fragment_index_.giveBackGPUsBeside(gpus_, ctx.other_parts); } // (PeptDeep's models may run on the same device)
    }
    // The index is not used from here on: the search of the next file may start (see the multi-file search)
    if (front_done_)
    {
      sw_search.stop(); // (the wait in front_done_() is not search time)
      front_done_();
      sw_search.resume();
    }
    if (protein_mapping_from_index_ && (in_parts || !ctx.other_parts.empty())) // no index holds the whole database: from one pass over it
    {
      std::vector<std::string> sequences;
      appendSequences_(annotated_hits, sequences);
      protein_mapping = buildProteinMapping_(std::move(sequences), db, indexer_parameters, ctx.protein_mapping_cache.get());
    }

    takeBackThreadsOfEndedRead();
    if (!coisolated.empty())
    {
      spectra.reserve(spectra.size() + coisolated.size());
      for (CoIsolatedPSM_& psm : coisolated)
      {
        MSSpectrum residual = residualSpectrum_(spectra[psm.parent], psm.removed, psm.precursor);
        spectra.addSpectrum(std::move(residual));
        psm = CoIsolatedPSM_();
      }
      std::vector<CoIsolatedPSM_>().swap(coisolated);
    }

    startProgress(0, 1, "Post-processing PSMs...");
    // The fragment annotations of a hit are needed only for the output: when the rescoring (all but the best hit of a
    // spectrum) or the PSM FDR drops hits, they are made after that, for the hits that remain. Not if anything reads
    // them before (PeptDeep features) or keeps the hits of before (the pre-FDR copy). A search that fails in the protein
    // mapping makes them before it returns its error.
    // Only for hits of this search (identifications already in @p peptide_ids keep theirs), found again by their
    // scan_index (stored as unsigned int).
    // Not with chimeric:enabled: its residual spectra, which annotate the PSMs of co-isolated precursors, are gone by then.
    const bool defer_peak_annotations = (rescore_ || fdr_psm_ > 0.0) && !peptdeep_enable_ && !keep_pre_fdr_psms_
      && !chimericSearch_() && peptide_ids.empty() && spectra.size() <= std::numeric_limits<unsigned int>::max();
    VerSEAlgorithm::postProcessHits_(spectra,
      annotated_hits,
      pool_stats,
      protein_ids,
      peptide_ids,
      searchTopHits_(),
      modifications_fixed_,
      modifications_variable_,
      peptide_missed_cleavages_,
      effective_precursor_tol,
      effective_fragment_tol,
      precursor_mass_tolerance_unit_,
      fragment_mass_tolerance_unit_,
      precursor_min_charge_,
      precursor_max_charge_,
      enzyme_,
      "", // no database filename for in-memory search
      evidence_ptr,
      &coisolated_parent, // the residual spectra use the peak lists of their spectra
      defer_peak_annotations,
      last_calibration_result_.appliedFragmentRecalibration(),
      evidence_recalibration
      );
    recordRecalibration_(last_calibration_result_, protein_ids);
    // Release the hits and the additional peak list before PeptideIndexing.
    freeOnOwnerThreads(annotated_hits, [&pool_stats](SignedSize i) { return pool_stats[i].scoring_thread; }); // (where scored)
    freeInParallel(pool_stats);
    freeInParallel(evidence_spectra);
    endProgress();

    // chimeric:enabled: the PSMs of co-isolated precursors refer to the spectrum they were found in (scan_index and
    // spectrum reference), next to its own PSMs, and are told apart by chimeric_rank
    if (chimericSearch_())
    {
      Size n_coisolated_psms = 0;
      for (PeptideIdentification& pi : peptide_ids)
      {
        bool coisolated = false;
        if (pi.metaValueExists("scan_index"))
        {
          const Size scan = static_cast<unsigned int>(pi.getMetaValue("scan_index"));
          if (scan >= n_searched_spectra && scan - n_searched_spectra < coisolated_parent.size())
          {
            pi.setMetaValue("scan_index", static_cast<unsigned int>(coisolated_parent[scan - n_searched_spectra]));
            coisolated = true;
            ++n_coisolated_psms;
          }
        }
        for (PeptideHit& hit : pi.getHits()) { hit.setMetaValue(CHIMERIC_RANK, coisolated ? 2 : 1); }
      }
      std::stable_sort(peptide_ids.begin(), peptide_ids.end(), [](const PeptideIdentification& a, const PeptideIdentification& b)
      {
        return static_cast<unsigned int>(a.getMetaValue("scan_index", 0u)) < static_cast<unsigned int>(b.getMetaValue("scan_index", 0u));
      });
      std::vector<MSSpectrum>& all = spectra.getSpectra();
      all.erase(all.begin() + static_cast<SignedSize>(n_searched_spectra), all.end());
      OPENMS_LOG_INFO << "[VerSE] Chimeric search: " << n_coisolated_psms << " PSMs of co-isolated precursors." << std::endl;
    }
    sw_search.stop();
    last_run_stats_.seconds_search = sw_search.getClockTime();

    // map the hits to their proteins: from the index, or with PeptideIndexing (the same result)
    const ExitCodes mapping_exit = mapProteins_(protein_mapping, db, indexer_parameters, protein_ids, peptide_ids);
    protein_mapping = ProteinMapping_(); // released before the FDR
    if (proteins_mapped_) { proteins_mapped_(); }
    if (mapping_exit != ExitCodes::EXECUTION_OK)
    {
      // (the hits returned with the error carry their fragment annotations, as before the deferral)
      if (defer_peak_annotations) annotateFragmentPeaks_(spectra, peptide_ids, effective_fragment_tol, fragment_mass_tolerance_unit_,
                                                     last_calibration_result_.appliedFragmentRecalibration());
      return mapping_exit;
    }

    // After the mapping, which labels the decoys: PeptDeep is calibrated on target hits only. (counted as search time)
    takeBackThreadsOfEndedRead();
    sw_search.resume();
    annotatePeptDeepFeatures_(spectra, protein_ids, peptide_ids);
    sw_search.stop();
    last_run_stats_.seconds_search = sw_search.getClockTime();

    // PSM-level FDR filtering. The context records whether decoys are present
    // (generated internally, or external decoys reused from the input FASTA).
    const bool has_decoys = ctx.have_decoys;

    // Optional per-run ion priors need the target/decoy labels and the native scores: after
    // PeptideIndexing, before FDR overwrites the scores.
    takeBackThreadsOfEndedRead();
    if (self_trained_ion_priors_)
    {
      if (in_parts && !in_parts->ion_evidence_file.empty()) { ion_evidence.restore(in_parts->ion_evidence_file); }
      annotateIonPriors_(spectra, ion_evidence, protein_ids, peptide_ids, evidence_recalibration);
      ion_evidence.clear();
    }

    // Capture pre-FDR stats now — BEFORE FDR, which drops pure-decoy hits
    // (FalseDiscoveryRate default add_decoy_peptides=false), may strip decoys
    // entirely, and overwrites each hit's HyperScore with its q-value.
    capturePreFdrStats_(peptide_ids, last_run_stats_);

    // PSM-level FDR, after Percolator rescoring with 'rescore' (see applyPsmFDR_)
    last_percolator_ = applyPsmFDR_(protein_ids, peptide_ids, has_decoys, last_run_stats_,
                                    keepPreRescoringPsms_() ? &pre_fdr_peptide_ids_ : nullptr, &inference_only_peptide_ids_);
    if (pool_files_ == 0) { warnIfNoPsmPasses_(last_run_stats_); } // (a multi-file search warns at its end)
    if (defer_peak_annotations)
    {
      takeBackThreadsOfEndedRead();
      // (counted as search time, as when postProcessHits_ made them)
      StopWatch sw_annotations;
      sw_annotations.start();
      annotateFragmentPeaks_(spectra, peptide_ids, effective_fragment_tol, fragment_mass_tolerance_unit_,
                             last_calibration_result_.appliedFragmentRecalibration());
      // Annotate the pre-FDR copy too when rescoreFilesTogether_() may promote it to the final result.
      if (pool_rescoring_ && needsFallbackRescoring_(last_percolator_))
      {
        annotateFragmentPeaks_(spectra, pre_fdr_peptide_ids_, effective_fragment_tol, fragment_mass_tolerance_unit_,
                               last_calibration_result_.appliedFragmentRecalibration());
      }
      sw_annotations.stop();
      last_run_stats_.seconds_search += sw_annotations.getClockTime();
    }

    takeBackThreadsOfEndedRead();
    collectRunStatistics_(spectra, protein_ids, peptide_ids, last_run_stats_);
    if (in_parts) { last_run_stats_.seconds_search = 0.0; } // (most of it took place before, for all files together)

    return ExitCodes::EXECUTION_OK;
  }

  namespace
  {
    // Starts the OpenMP threads of the calling thread, if they do not run yet, and returns their
    // number: 1 without OpenMP, with a single OpenMP thread, and inside a parallel region.
    Size startOpenMPThreads()
    {
      Size threads = 0;
#pragma omp parallel reduction(+ : threads)
      {
        ++threads;
      }
      return threads;
    }

    // The index build waits for the spectra that are read meanwhile, to index only the peptides they can reach, if
    // generating the fragments it skips takes longer than the rest of the read: with few threads (measured on
    // 8,000-spectrum files: faster for all instrument types up to 4 threads, slower for some from 6 threads on) and a
    // read that is short against the build (the read is serial, the build parallel): at most
    // MAX_SPECTRA_BYTES_PER_PEPTIDE / threads bytes of spectra file per peptide (measured with 9 M peptides: faster
    // with 11, 27 and 41 bytes per peptide at 2 threads and with 11 at 4 threads, even with 27, slower with 41).
    // With more threads, the single-file search always waits (and helps with the rest of the read, see
    // readerThreads()): the read then mostly ends while the peptides are generated and sorted, and the fragment passes over the third or so of the peptides that no spectrum reaches take longer
    // than the wait (measured at 16 threads on Orbitrap, Astral, timsTOF and TMT files of 8,000 spectra: 0.1-0.2 s
    // shorter per file; waiting for a read with a quarter of the threads was up to 0.1 s slower for some).
    constexpr Size MAX_THREADS_WAITING_FOR_SPECTRA = 4;
    constexpr UInt64 MAX_SPECTRA_BYTES_PER_PEPTIDE = 100;

    // Whether the first MBs of an mzML file name an electron-based activation (the terms that
    // MzMLHandler reads as ECD, ETD, ETciD or EThcD). A cheap prediction of what the spectra will
    // hold, used only to decide when to build the index, not what the index holds.
    bool mzMLHeadNamesElectronActivation(const std::string& filename)
    {
      std::string head(Size(8) << 20, '\0');
      std::ifstream in(to_path(filename), std::ios::binary);
      in.read(head.data(), static_cast<std::streamsize>(head.size()));
      head.resize(static_cast<Size>(in.gcount()));
      // MS:1000250, MS:1000598, MS:1003182 and MS:1002631: one pass for what they share
      const std::string_view text(head);
      for (Size pos = text.find("MS:100"); pos != std::string_view::npos; pos = text.find("MS:100", pos + 1))
      {
        const std::string_view number = text.substr(pos + 6, 4);
        if (number == "0250" || number == "0598" || number == "3182" || number == "2631")
        {
          return true;
        }
      }
      return false;
    }
  }

  // =====================================================================
  // File-based search: thin I/O wrapper that delegates to in-memory search
  // =====================================================================
  VerSEAlgorithm::ExitCodes VerSEAlgorithm::search(
      const std::string& in_spectra_location, const std::string& in_db,
      vector<ProteinIdentification>& protein_ids,
      PeptideIdentificationList& peptide_ids) const
  {
    // The name of the spectrum file, as it is logged and stored: of a remote location (e.g. s3://...) without its
    // credentials and query (FileHandler::displayName()). in_spectra_location is what the readers are given.
    const std::string in_spectra = FileHandler::displayName(in_spectra_location);
    reset_run_name_ = in_spectra; // names the RESET stem table of the run (reset:stem_table a directory)
    searched_file_ = File::basename(in_spectra);
    const OnScopeExit end_file_search([this]() { searched_file_.clear(); });
    // load MS2 map
    PeakMap spectra;

    vector<FASTAFile::FASTAEntry> fasta_db;
    DecoyStrategy_ strategy; // decoys of the searched database, for protein FDR below
    bool strategy_resolved = false;
    ExitCodes ec;
    const Size threads = startOpenMPThreads();
    if (database_chunk_size_ == 0 && FileHandler::getTypeByFileName(in_spectra) == FileTypes::MZML && threads > 1)
    {
      // Unchunked, multi-threaded search of an mzML file: a helper thread reads the spectra while
      // this thread reads the FASTA file and builds the fragment index; then the search continues
      // as search(spectra, fasta_db, ...) does. The two sides share no data: the spectra are used
      // here only after get(), and the registries of OpenMS are written only by the mzML reader
      // in the meantime (FASTA reading, decoys and the index build register no meta value names),
      // so they end up as after reading the spectra first. Other readers (.d, .raw) have not
      // been checked for this and keep the order below.
      // The OpenMP threads of this thread run before the helper starts (see the condition), as
      // they did when the spectra were read first (decoding them was the first parallel region):
      // started next to a busy helper, they more often end up on another NUMA node than this
      // thread, which slows down the index build and the scoring.
      BackgroundSpectra spectra_ready(in_spectra_location, false, readOptions_());

      // load FASTA
      loadFASTA(in_db, fasta_db);

      // ions:by_activation: the index needs c and z+1 ions if electron-activated spectra are
      // searched, which is known once the spectra are read. Wait for them if they are read already
      // (or failed to be read: get() rethrows) or if the file names an electron-based activation
      // early on. Otherwise build the index without these ions meanwhile, which is what most data
      // need, and rebuild it should such spectra turn up after all (as the multi-file search does
      // when a later file has them): the index searched is the one prepareContext(fasta_db, true)
      // builds.
      const bool spectra_read = spectra_ready.ready()
                                || (ions_by_activation_ && mzMLHeadNamesElectronActivation(in_spectra));
      if (spectra_read) { spectra = spectra_ready.get(); }
      bool spectra_waited = spectra_read;
      // The single-use index holds only the peptides the spectra can reach if they are read by the time the
      // peptides are generated, or if waiting for them pays off (see MAX_THREADS_WAITING_FOR_SPECTRA).
      std::function<const PeakMap*(Size)> searched_spectra;
      if (restrictIndexToSpectra_())
      {
        const UInt64 spectra_bytes = File::fileSize(in_spectra); // UInt64(-1) if unknown: no waiting
        searched_spectra = [&, spectra_bytes](Size peptides) -> const PeakMap*
        {
          if (!spectra_waited)
          {
            const bool wait = threads <= MAX_THREADS_WAITING_FOR_SPECTRA
                              && spectra_bytes <= MAX_SPECTRA_BYTES_PER_PEPTIDE * peptides / threads;
            if (!wait && !spectra_ready.ready())
            {
              return nullptr;
            }
            spectra = spectra_ready.get();
            spectra_waited = true;
          }
          return &spectra;
        };
      }
      // The context takes the entries over instead of copying them. fasta_db is not read
      // afterwards: protein FDR below takes the decoy marker from the context, which holds what
      // resolveDecoyStrategy_(fasta_db) returned.
      SearchContext ctx = prepareContext_(std::move(fasta_db), spectra_read && countElectronActivated_(spectra) > 0, searched_spectra);
      strategy.have_decoys = ctx.have_decoys;
      strategy.decoy_string = ctx.decoy_string;
      strategy.is_prefix = ctx.decoy_is_prefix;
      strategy_resolved = true;
      if (!spectra_read)
      {
        if (!spectra_waited)
        {
          spectra = spectra_ready.get();
          spectra_waited = true;
        }
        if (countElectronActivated_(spectra) > 0)
        {
          startProgress(0, 1, "Building fragment index with c and z+1 ions...");
          ctx.fragment_index.clear();
          buildFragmentIndex_(ctx, fragmentIndexParameters_(true), searched_spectra);
          ctx.electron_ions = true;
          endProgress();
          logPlan_(ctx.fragment_index, "the whole database");
        }
      }
      ctx.release_fragment_index_after_scoring = true; // single-use ctx (M1)
      ec = search(spectra, ctx, protein_ids, peptide_ids);
    }
    else
    {
      spectra = loadMS2Spectra(in_spectra_location, readerThreads(false), nullptr, 0, readOptions_());

      // load FASTA
      loadFASTA(in_db, fasta_db);

      // delegate to in-memory search
      ec = search(spectra, fasta_db, protein_ids, peptide_ids);
    }

    if (ec != ExitCodes::EXECUTION_OK)
    {
      return ec;
    }

    // Protein inference + picked-protein FDR for single-file search.
    // Must run before decoy removal so both target and decoy proteins
    // receive aggregated scores from BPIA. Resolve the decoy strategy from the
    // same input FASTA the search used so the marker/position match.
    // The strategy is only needed for protein FDR: do not scan the accessions again without it.
    if (fdr_protein_ > 0.0)
    {
      if (!strategy_resolved) { strategy = resolveDecoyStrategy_(fasta_db); } // else: known from the context
      if (strategy.have_decoys)
      {
        // Single input file = complete experiment, so picked-protein FDR is valid. Use the resolved
        // decoy marker (prefix or suffix, detected by DecoyHelper in resolveDecoyStrategy_) so the
        // shared finalization recognises the same decoys that were searched.
        applyCompleteSetProteinFDR(protein_ids, peptide_ids, strategy.decoy_string, strategy.is_prefix, fdr_protein_,
                                   true, inference_only_peptide_ids_);
      }
    }
    inference_only_peptide_ids_ = PeptideIdentificationList();

    // patch file-specific metadata
    protein_ids[0].getSearchParameters().db = in_db;
    protein_ids[0].setPrimaryMSRunPath({in_spectra}, spectra);

    return ExitCodes::EXECUTION_OK;
  }

  // =====================================================================
  // In-memory searchWithModificationAnalysis
  // =====================================================================
  VerSEAlgorithm::SearchResult
  VerSEAlgorithm::searchWithModificationAnalysis(
      PeakMap& spectra,
      const std::vector<FASTAFile::FASTAEntry>& fasta_db,
      const std::string& output_base_name) const
  {
    SearchResult result;
    result.is_open_search = isOpenSearchMode_();

    result.exit_code = search(spectra, fasta_db, result.protein_ids, result.peptide_ids);

    // Carry whatever statistics the search managed to populate, even on failure.
    result.stats = last_run_stats_;
    result.percolator = last_percolator_;
    result.inference_only_peptide_ids = std::move(inference_only_peptide_ids_);
    inference_only_peptide_ids_ = PeptideIdentificationList();

    if (result.exit_code != ExitCodes::EXECUTION_OK)
    {
      return result;
    }

    if (result.is_open_search)
    {
      OPENMS_LOG_INFO << "[VerSE] Running detailed modification analysis for open search results..." << std::endl;

      OpenSearchModificationAnalysis mod_analyzer;

      std::string output_file;
      if (!output_base_name.empty())
      {
        output_file = output_base_name + "_ModificationAnalysis.idXML";
      }

      // Read the post-calibration value captured during the internal search()
      // call. Do NOT re-compute here — by now search() has reset the tolerance
      // members to user-configured values.
      result.modification_analysis = mod_analyzer.analyzeModificationsWithStatistics(
        result.peptide_ids,
        last_mod_match_tolerance_used_,
        precursor_mass_tolerance_unit_ == "ppm",
        false, // no smoothing
        output_file
      );
    }
    else
    {
      OPENMS_LOG_INFO << "[VerSE] Closed search mode - modification analysis skipped" << std::endl;
    }

    // A single input is a complete experiment: protein FDR as in search(file).
    if (fdr_protein_ > 0.0 && !result.protein_ids.empty() && !result.peptide_ids.empty())
    {
      const DecoyStrategy_ strategy = resolveDecoyStrategy_(fasta_db);
      if (strategy.have_decoys)
      {
        applyCompleteSetProteinFDR(result.protein_ids, result.peptide_ids, strategy.decoy_string, strategy.is_prefix, fdr_protein_,
                                   true, result.inference_only_peptide_ids);
        updateFinalStats(result.stats, result.peptide_ids, enzyme_, result.stats.fdr_applied);
      }
    }
    result.inference_only_peptide_ids = PeptideIdentificationList(); // used by the protein FDR only

    return result;
  }

  int VerSEAlgorithm::consumerHelperThreads_(const int threads, const int cores, const int cpus, const int wanted_threads, const bool queued,
                                             bool& lend)
  {
    // (readBorrowsThreads() and helpersOversubscribe() with threadsGiven() = threads)
    const bool oversubscribe = threads >= cpus;
    return consumerHelperThreads(threads, true, threads < cores || oversubscribe, oversubscribe, wanted_threads, queued, lend);
  }

  // =====================================================================
  // Multi-file searchWithModificationAnalysis (in-memory FASTA).
  //
  // Builds the FragmentIndex once via prepareContext() and reuses it across
  // all input spectrum files. Each input file produces its own SearchResult
  // (with per-file modification analysis); a final aggregate SearchResult is
  // computed by pooling all per-file PSMs and running modification analysis
  // once on the pooled set. build_pooled_aggregate == false suppresses keeping
  // that pooled PSM copy (see the header for the exact contract).
  // =====================================================================
  VerSEAlgorithm::MultiFileSearchResult
  VerSEAlgorithm::searchWithModificationAnalysis(
      const std::vector<std::string>& in_spectra_files,
      const std::vector<FASTAFile::FASTAEntry>& fasta_db,
      const std::vector<std::string>& output_base_names,
      const std::string& aggregate_base_name,
      bool build_pooled_aggregate) const
  {
    return searchWithModificationAnalysis_(in_spectra_files, fasta_db, nullptr, output_base_names, aggregate_base_name,
                                           build_pooled_aggregate);
  }

  VerSEAlgorithm::MultiFileSearchResult
  VerSEAlgorithm::searchWithModificationAnalysis_(
      const std::vector<std::string>& in_spectra_locations,
      const std::vector<FASTAFile::FASTAEntry>& fasta_db_given,
      const std::string* in_db,
      const std::vector<std::string>& output_base_names,
      const std::string& aggregate_base_name,
      bool build_pooled_aggregate) const
  {
    // The parts of the database are decided before the GPU has a context: from its total memory, where a quarter of it
    // holds the search. If other processes hold so much of the device that the index does not fit after all, its build
    // says so before any file is searched: the search then starts again with the parts decided from the free memory, as
    // every search was planned before (what was read until then is read again). If the device is lost, or its free memory
    // changes again, and the host does not hold the index either, the parts are decided for the CPU. The files searched until
    // then are searched again; the consumer, which takes each result once, keeps those it has. These files keep their calibration,
    // which can depend on the parts (calibratesOnSample_()): their results are the same.
    const OnScopeExit reset_plan([this]()
    {
      without_gpu_.clear();
      low_memory_.clear();
      gpus_.reset();
      parts_beside_ = false;
    });
    gpus_ = FragmentIndex::claimGPUs();
    // The driver starts next to the reading of the database and of the first file. (Not for a small database, which may stay on the CPU without it.)
    const UInt64 db_bytes = in_db != nullptr ? File::fileSize(*in_db) : 500 * UInt64(fasta_db_given.size());
    if (db_bytes >= 1000000 && !lowMemory_() && param_.getValue("gpu") != "off") { FragmentIndex::startGPUDriver(isOpenSearchMode_()); }
    std::vector<std::shared_ptr<const CalibrationResult_>> results_given(in_spectra_locations.size());
    results_given_ = &results_given;
    const OnScopeExit reset_results_given([this]() { results_given_ = nullptr; });
    for (bool parts_by_free_memory = false;; parts_by_free_memory = true)
    {
      try
      {
        return searchWithPlannedParts_(in_spectra_locations, fasta_db_given, in_db, output_base_names, aggregate_base_name,
                                       build_pooled_aggregate, parts_by_free_memory);
      }
      catch (const FragmentIndex::GPUMemoryTaken& taken) // (not with without_gpu_: at most two of them)
      {
        OPENMS_LOG_INFO << "[VerSE] " << taken.what() << " The search starts again." << std::endl;
        // (where each part had devices of its own: next with one part after the other on those that are left)
        if ((taken.lost && !parts_beside_) || parts_by_free_memory) { without_gpu_ = "the GPU failed, or its memory is taken"; }
        // (this claim may be limited to the number of devices that the plan needed. One with a lost device is kept, as it leaves that out)
        if (!taken.lost) { gpus_ = FragmentIndex::claimGPUs(); }
      }
    }
  }

  VerSEAlgorithm::MultiFileSearchResult
  VerSEAlgorithm::searchWithPlannedParts_(
      const std::vector<std::string>& in_spectra_locations,
      const std::vector<FASTAFile::FASTAEntry>& fasta_db_given,
      const std::string* in_db,
      const std::vector<std::string>& output_base_names,
      const std::string& aggregate_base_name,
      bool build_pooled_aggregate,
      bool parts_by_free_memory) const
  {
    // The names of the spectrum files, as they are logged and stored: of a remote location (e.g. s3://...) without
    // its credentials and query (FileHandler::displayName()). in_spectra_locations is what the readers are given.
    std::vector<std::string> in_spectra_files;
    in_spectra_files.reserve(in_spectra_locations.size());
    for (const std::string& location : in_spectra_locations) { in_spectra_files.push_back(FileHandler::displayName(location)); }
    // The database: fasta_db_given, or read from *in_db below, once the first spectrum file is read in the background.
    std::vector<FASTAFile::FASTAEntry> fasta_db_read;
    const std::vector<FASTAFile::FASTAEntry>& fasta_db = in_db == nullptr ? fasta_db_given : fasta_db_read;
    if (!output_base_names.empty() && output_base_names.size() != in_spectra_files.size())
    {
      throw Exception::InvalidParameter(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION,
        "output_base_names must be empty or have exactly one entry per spectrum file (got "
        + StringUtils::toStr(output_base_names.size()) + " entries for " + StringUtils::toStr(in_spectra_files.size())
        + " spectrum files).");
    }

    MultiFileSearchResult mfres;
    mfres.aggregate.is_open_search = isOpenSearchMode_();
    // per file: the tolerance and output file of its modification analysis (open search), to redo it on the PSMs of
    // rescoreFilesTogether_()
    std::vector<std::pair<double, std::string>> mod_analysis_of_file(in_spectra_files.size(), {0.0, std::string()});
    released_hits_.reset(); // the releases of a search before (see the end of the loop below), so that they do not pile up
    // 'rescore' with several files: keep each file's PSMs before the rescoring until all files are searched, for
    // rescoreFilesTogether_() (in case Percolator cannot rescore some file on its own)
    pool_rescoring_ = rescore_ && in_spectra_files.size() > 1;
    pool_files_ = in_spectra_files.size();
    const OnScopeExit end_pool_rescoring([this]() { pool_rescoring_ = false; pool_files_ = 0; });
    // PeptDeep's models are loaded once for all files (annotatePeptDeepFeatures_()) and released with this search
    peptdeep_sessions_ = peptdeep_enable_ ? std::make_shared<PeptDeepSessions_>() : nullptr;
    const OnScopeExit release_peptdeep_sessions([this]() { peptdeep_sessions_.reset(); });

    if (in_spectra_files.empty())
    {
      if (in_db != nullptr) { loadFASTA(*in_db, fasta_db_read); } // reports a database that cannot be read, as before
      mfres.aggregate.exit_code = ExitCodes::INPUT_FILE_EMPTY;
      return mfres;
    }

    // Multi-threaded: a helper thread reads the spectra of an mzML file while this thread works, the
    // first file from here on while the database is prepared and the index built, and, with the
    // whole database in one index, file i + 1 while file i is searched. The OpenMP threads of this thread
    // are started first, as in search(file).
    // Registry order: idXML writes the UserParams of an object in the order in which their names were
    // registered. The mzML reader registers names (CV terms and user parameters of the file, and its
    // own, see MzMLHandler) while it runs. Preparing the database and building the index register
    // none, so with the first file the registry ends up as if the file had been read first. While
    // file i is searched, the search registers the names of what it writes (scan_index, the PSM
    // features, target_decoy, PeptideIndexer:*, spectra_data, ...); if the reader of file i + 1
    // registers names in between, these keep their order relative to each other. VerSE writes none
    // of the reader's names, unless a file carries a user parameter that is named like one of them.
    // Reading ahead (see read_next below), the readers of files i + 1 and i + 2 may register names next to each other
    // and to the search of file i; with the argument above (a reader registers only names that VerSE does not write, and
    // only those that no file before had, as file 0 is read before any search), the names VerSE writes keep their order.
    const Size startable = SysInfo::getAvailableThreads();
#ifdef _OPENMP
    const int threads_given = omp_get_max_threads();
    const int threads_within = static_cast<int>(VerSEResources::threadsWithin(static_cast<Size>(threads_given), startable));
    if (threads_within < threads_given)
    {
      OPENMS_LOG_WARN << "[VerSE] Only " << startable << " threads can be started (ulimit -u, or the pids.max of a container): searching with "
                      << threads_within << " instead of " << threads_given << " threads." << std::endl;
      omp_set_num_threads(threads_within); // (for good: what follows the search, as writing the last file, cannot start more either)
    }
#endif
    const Size threads_started = startOpenMPThreads();
    bool read_in_background = threads_started > 1;
    const auto is_mzml = [&in_spectra_files](Size i) { return FileHandler::getTypeByFileName(in_spectra_files[i]) == FileTypes::MZML; };
    // mzPeak files are read in the background as well (MzPeakFile, whole, with the reader's threads). File 0 then only next to
    // the database and the start of the GPU driver: the index build checks the mzML head of the file read next to it for an
    // electron-based activation. A large file 0 is read in the foreground: it takes far longer than the database, and the
    // memory that the threads of the reader leave behind (twice the size of the file) would add to the peak.
    const auto reads_in_background = [&in_spectra_files, &in_spectra_locations, &is_mzml](Size i)
    {
      return is_mzml(i) || (FileHandler::getTypeByFileName(in_spectra_files[i]) == FileTypes::MZPEAK && (i > 0 || File::fileSize(in_spectra_locations[0]) <= 1000000000));
    };
    // An mzPeak reader uses all the threads that it gets, and little next to the first one takes long: three quarters of the threads,
    // or, if it does not take them from this thread, as many as it has
    const int first_file_threads = readBorrowsThreads() ? std::max(1, 3 * threadsGiven() / 4) : threadsGiven();
    BackgroundSpectra next_spectra; // the spectra of the next file to search, if read in the background
    // Several reads at a time (with overlap_files below): the files after file 0 instead
    std::optional<ReadAhead> reads_ahead;
    // A single file is the only search of the context (r3 merge of WP7 and WP10): as in search(file), the index
    // holds only the peptides its spectra can reach if they are read by the time the peptides are generated, or
    // if waiting for them pays off (see MAX_THREADS_WAITING_FOR_SPECTRA); the spectra taken for that are searched.
    const bool restrict_index = in_spectra_files.size() == 1 && restrictIndexToSpectra_();
    // With more threads than MAX_THREADS_WAITING_FOR_SPECTRA, the index build waits for the spectra of such a file
    // (and helps to read them, see BackgroundSpectra::get()).
    const bool wait_for_first_spectra = restrict_index && threads_started > MAX_THREADS_WAITING_FOR_SPECTRA;
    // Whether the search of a file runs next to the post-processing of the file before (see below; set before file 1):
    // the next file's read then starts right away, as the files in flight would otherwise wait for it
    bool overlap_files = false;
    bool overlap_in_parts = false; // with a database in parts: several files at a time through all parts but the last one
    const auto read_next = [&](Size i)
    {
      if (!reads_ahead && read_in_background && i < in_spectra_files.size() && reads_in_background(i))
      {
        // File 0 next to the index build. A later one next to the search of the file before: from its rescoring on if
        // Percolator, which trains on at most 9 threads, leaves the reader's threads (a quarter) idle; otherwise from the
        // start (measured on three Orbitrap files at 16 threads without rescoring: from the end of the scoring on, 3%
        // slower, as more of the read is left for get()). The reader then registers the names of the file's meta values
        // after the protein mapping of the file before (see the registry order above).
        if (i == 0) { next_spectra.start(in_spectra_locations[i], wait_for_first_spectra, is_mzml(0) ? 0 : first_file_threads, readOptions_()); }
        else if (rescore_ && threads_started >= 12 && !overlap_files) { next_spectra.startDeferred(in_spectra_locations[i], readOptions_()); }
        else { next_spectra.start(in_spectra_locations[i], false, readerThreads(true, false), readOptions_()); }
      }
    };
    read_next(0);
    // Whether the first file names an electron-based activation early on, if build_index_while_first_file_is_read()
    // below asks: looked up meanwhile, from here on.
    std::future<bool> first_file_names_electron_activation;
    if (next_spectra.valid() && ions_by_activation_ && is_mzml(0))
    {
      first_file_names_electron_activation = std::async(std::launch::async | std::launch::deferred,
        [&in_spectra_files]() { return mzMLHeadNamesElectronActivation(in_spectra_files[0]); });
    }
    // A database read here is read while the first file is: neither registers meta value names (see above).
    if (in_db != nullptr) { loadFASTA(*in_db, fasta_db_read); }

    // Resolve decoy handling once from the shared input FASTA; reused for the
    // database, in parts or whole, and the downstream FDR steps.
    const DecoyStrategy_ strategy = resolveDecoyStrategy_(fasta_db);
    // Surface the effective marker so a caller doing merged-PSM protein FDR
    // (e.g. VerSE -out_merged) recognises the same decoys that were searched.
    mfres.decoy_string = strategy.decoy_string;
    mfres.decoy_is_prefix = strategy.is_prefix;
    mfres.have_decoys = strategy.have_decoys;

    // -- Shared configuration recap for the end-of-search report (built once) --
    {
      SharedSearchStats& sh = mfres.shared;
      sh.enzyme = enzyme_;
      sh.precursor_tol_lower = precursor_mass_tolerance_lower_;
      sh.precursor_tol_upper = precursor_mass_tolerance_upper_;
      sh.precursor_tol_unit = precursor_mass_tolerance_unit_;
      sh.fragment_tol = fragment_mass_tolerance_;
      sh.fragment_tol_unit = fragment_mass_tolerance_unit_;
      sh.min_charge = static_cast<Int>(precursor_min_charge_);
      sh.max_charge = static_cast<Int>(precursor_max_charge_);
      sh.missed_cleavages = peptide_missed_cleavages_;
      sh.fixed_mods.assign(modifications_fixed_.begin(), modifications_fixed_.end());
      sh.variable_mods.assign(modifications_variable_.begin(), modifications_variable_.end());
      if (add_a_ions_) sh.ion_series.push_back("a");
      if (add_b_ions_) sh.ion_series.push_back("b");
      if (add_c_ions_) sh.ion_series.push_back("c");
      if (add_x_ions_) sh.ion_series.push_back("x");
      if (add_y_ions_) sh.ion_series.push_back("y");
      if (add_z_ions_) sh.ion_series.push_back("z");
      if (add_zp1_ions_) sh.ion_series.push_back("z+1");
      if (ions_by_activation_) sh.ion_series.push_back("+c/z+1 for ETD/ECD/EThcD/ETciD");
      sh.open_search = isOpenSearchMode_();
      sh.calibration_enabled = calibration_enabled_;
      sh.recalibrate = calibration_enabled_ ? calibration_recalibrate_ : "none";
      sh.psm_fdr_threshold = fdr_psm_;
      sh.protein_fdr_threshold = fdr_protein_;
      // Decoy handling resolved via the auto/generate/ignore strategy (#9634):
      // target-only when no decoys are present, "generated" when VerSE synthesises
      // them, "external" when pre-existing decoys in the FASTA are reused.
      sh.decoy_mode = !strategy.have_decoys ? "none (target-only)"
                      : (strategy.generate ? "generated" : "external");
    }

    // Decide chunking on the decoy-augmented DB size (#9180): if decoy generation
    // doubles the target DB, a 3000-protein target against chunk_size=5000 should
    // still chunk because the augmented DB is 6000 — otherwise the resulting FI
    // would exceed the user's memory budget by 2×.
    // A database read from *in_db is not used after it is augmented (at most once, here or in prepare_context()
    // below): its entries are taken over instead of being copied.
    bool augmented = false; // (not seen from the result: an empty database stays empty)
    const auto augment_db = [&]()
    {
      augmented = true;
      return in_db == nullptr ? buildDecoyAugmentedDB_(fasta_db, strategy) : buildDecoyAugmentedDB_(std::move(fasta_db_read), strategy, true);
    };
    std::vector<FASTAFile::FASTAEntry> full_db;
    const std::string partition = param_.getValue("database:partition_strategy").toString();
    const bool routed = partition != "protein";
    if (routed)
    {
      if (calibration_enabled_) throw Exception::InvalidParameter(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION, "Mass routing requires calibration to be disabled");
      if (isOpenSearchMode_()) throw Exception::InvalidParameter(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION, "Mass routing requires a closed search");
      if (!database_chunk_size_) throw Exception::InvalidParameter(__FILE__, __LINE__, OPENMS_PRETTY_FUNCTION, "Mass routing requires positive database:chunk_size");
    }
    const OnScopeExit reset_chunk_size([this, configured = database_chunk_size_]() { database_chunk_size_ = configured; });
    size_t index_memory = 0; // that the index will take (0: not estimated)
    size_t parts_peptides = 0; // the memory of the peptides of all parts of the database (0: not estimated)
    std::string parts_reason = "database:chunk_size"; // of the plan
    bool parts_on_gpu = false; // (as estimated) a GPU searches the parts of the database
    size_t one_part_by_total = 0; // the memory of the GPU that a decision without its free memory counts on: the build of the index checks it
    // The spectra of the first file, if they were taken before its search: for the plan, or for the index (build_index_while_first_file_is_read())
    PeakMap first_spectra;
    bool first_spectra_taken = false;
    const auto take_first_spectra = [&]() -> const PeakMap&
    {
      first_spectra = next_spectra.valid() ? next_spectra.get() : loadMS2Spectra(in_spectra_locations[0], readerThreads(false), nullptr, 0, readOptions_());
      first_spectra_taken = true;
      return first_spectra;
    };
    const bool choose_parts = database_chunk_size_ == 0;
    if (choose_parts)
    {
      std::vector<FASTAFile::FASTAEntry> targets; // without the decoys that buildDecoyAugmentedDB_() drops, if there are any
      if (strategy.strip_existing)
      {
        std::copy_if(fasta_db.begin(), fasta_db.end(), std::back_inserter(targets), [&strategy](const FASTAFile::FASTAEntry& e) { return !strategy.strips(e.identifier); });
      }
      database_chunk_size_ = chooseChunkSize_(strategy.strip_existing ? targets : fasta_db, strategy.generate, in_spectra_locations, take_first_spectra, index_memory,
                                              parts_by_free_memory ? nullptr : &one_part_by_total, parts_reason);
    }
    bool use_chunked = false;
    if (database_chunk_size_ > 0)
    {
      full_db = augment_db();
      use_chunked = routed || (full_db.size() > database_chunk_size_);
    }

    // the consumer of the files' results (setFileResultConsumer()); waited for before the results that it has change
    BackgroundConsumer file_results;
    { // (what the search of the files needs goes with this block, before the PSMs of the files are pooled)
      SearchContext ctx;
      ctx.fragment_index.shareGPUs(gpus_);
      ctx.fragment_index.replanIfGPULost();
      ctx.fragment_index.setNumFiles(in_spectra_files.size());
      // The context is made while the first file is awaited (not for a small index: see prepare_context())
      if (one_part_by_total > 0 && index_memory >= (size_t(1) << 30)) { ctx.fragment_index.startGPUContext(fragmentIndexParameters_(false), one_part_by_total); }
      bool ctx_built = false;
      // With the database in parts, all files are searched against the other parts before the loop over the files below, which
      // finds the index of the last part in ctx (nullptr: the whole database in one index)
      std::unique_ptr<DatabaseParts_> parts;
      std::vector<std::vector<int>> gpus_of_parts; // each part has devices of its own (gpusOfParts_()): the loop searches every file against all parts
      size_t part_memory = 0;
      const auto count_proteins = [&]() // of ctx.db, by the resolved decoy marker
      {
        mfres.shared.db_decoy_proteins = strategy.have_decoys ? countDecoyEntries_(ctx.db, strategy.decoy_string, strategy.is_prefix) : 0;
        mfres.shared.db_target_proteins = ctx.db.size() - mfres.shared.db_decoy_proteins;
      };
      if (use_chunked)
      {
        if (decoy_parity_report_)
        {
          OPENMS_LOG_WARN << "[VerSE] decoy_parity_report omits per-label candidate counts for chunked searches. "
                          << "Use database:partition_strategy=protein and database:chunk_size=0 for full counts." << std::endl;
        }
        ctx.db = std::move(full_db);
        ctx.decoy_string = strategy.decoy_string;
        ctx.decoy_is_prefix = strategy.is_prefix;
        ctx.have_decoys = strategy.have_decoys;
        ctx.decoys_lack_initial_met = decoys_lack_initial_met_;
        ctx_built = true;
        mfres.shared.chunked = true;
        count_proteins();
        parts = std::make_unique<DatabaseParts_>(*this, ctx, mfres.shared, in_spectra_files, static_cast<int>(threads_started), parts_reason);
        // What the index of a part will take (not that of the whole database, if the parts were decided above), for the files that go
        // through the parts together. A peptide-mass index (low_memory) is small, and not estimated.
        const bool several_files = in_spectra_files.size() > 1;
        // (not after such a search had to start again)
        const bool beside = !routed && !parts_by_free_memory && FragmentIndex::numSearchGPUs() >= static_cast<int>(parts->parts()) && param_.getValue("gpu") != "off"
                            && without_gpu_.empty() && !isOpenSearchMode_() && !chimeric_enabled_ && !(calibration_enabled_ && calibratesOnSample_(parts->parts()));
        const bool by_mass_possible = !routed && !isOpenSearchMode_() && param_.getValue("gpu") != "off";
        if ((several_files || beside || by_mass_possible) && !lowMemory_())
        {
          FragmentIndex index;
          index.shareGPUs(gpus_);
          index.setParameters(fragmentIndexParameters_(false));
          index.setNumFiles(in_spectra_files.size());
          const VerSEResources::SearchSize part = index.estimateSize(ctx.db, 0, database_chunk_size_);
          part_memory = index.partMemory(part, parts_on_gpu);
          if (several_files)
          {
            index_memory = part_memory;
            parts_peptides = part.peptides * sizeof(FragmentIndex::Peptide) * parts->parts();
            ctx.fragment_index.replanIfGPULost(choose_parts && parts_on_gpu);
          }
          if (beside && parts_on_gpu) { gpus_of_parts = gpusOfParts_(index, part, parts->parts(), part_memory, in_spectra_locations); }
          if (!gpus_of_parts.empty())
          {
            parts_beside_ = true;
            index_memory = part_memory * parts->parts();
            parts.reset();
            ctx_built = false; // (but for the database: prepare_context())
          }
          // Parts by peptide mass where the GPU holds one (with the residues of all proteins), the memory holds the peptide list of
          // the whole database beside a few files, and the spectra are enough for the list to pay: it is made before the first part is
          // searched, and saves the search of every spectrum against the parts without its mass (break-even about 800 bytes of spectra
          // in memory per peptide and further part, for HLA peptides on an A30; twice that here)
          else if (by_mass_possible && parts_on_gpu)
          {
            const VerSEResources::SearchSize whole = index.estimateSize(ctx.db, 0, ctx.db.size());
            // (the ranges have equal summed mass, so the lightest one has the most peptides: up to about three times the mean)
            const Size share = std::max<Size>(1, parts->parts() / 3);
            const VerSEResources::SearchSize range {whole.peptides / share, whole.fragments / parts->parts(), whole.residues, 0.0,
                                                    whole.repeats / share};
            bool range_on_gpu = false;
            index.partMemory(range, range_on_gpu);
            const size_t available = VerSEResources::availableMemory(); // (0: unknown)
            const size_t usable = available - VerSEResources::reserve(available);
            const size_t spectra_reserve = VerSEResources::spectraBound(in_spectra_locations, 3);
            // Allow 48 bytes per generated entry, and respect the single-index limit while forming the full list.
            const size_t whole_limit = std::min<size_t>(std::numeric_limits<UInt32>::max(),
                                                       (usable - std::min(usable, spectra_reserve)) / DatabaseParts_::MASS_PEPTIDE_BUILD_BYTES);
            const double spectra = double(VerSEResources::spectraBound(in_spectra_locations, in_spectra_locations.size()));
            if (range_on_gpu && whole.peptides >= parts->parts() && whole.peptides <= whole_limit
                && whole.repeats <= whole_limit - whole.peptides
                && spectra * double(parts->parts() - 1) > 1600.0 * double(whole.peptides))
            {
              parts->divideByMass(whole_limit, range.peptides + range.repeats);
              index_memory += DatabaseParts_::MASS_PEPTIDE_BUILD_BYTES * (whole.peptides + whole.repeats);
            }
          }
        }
      }
      // The parts of the protein mapping from the index that depend on the database alone: computed once for the files.
      // Bound to ctx.db by contract (set once by prepare_context, never changed after), checked by its size only (another
      // size: computed per file); single-file searches compute them per search.
      if (protein_mapping_from_index_ && in_spectra_files.size() > 1)
      {
        ctx.protein_mapping_cache = newProteinMappingCache_(peptide_min_size_);
      }
      // ions:by_activation: the shared index gets c and z+1 ions once a file has electron-activated
      // spectra, by rebuilding it. Only such spectra are matched against these ions (see
      // scoreSpectraAgainstIndex_), so the results of the other files depend neither on whether
      // the index holds them nor on the input order, and no file has to be read in advance.
      // A single file is the only search of the context: its index holds only the peptides that the
      // spectra (read before) can reach, and so does its rebuild with c and z+1 ions, as in search(file).
      const auto make_full_db = [&]()
      {
        if (augmented) { return; }
        startProgress(0, 1, "Generate decoys...");
        full_db = augment_db();
        endProgress();
      };
      // Where a device searches without a fragment index ('gpu' 'auto', a closed search of the whole database, for several files
      // with several threads), the fragments are indexed on the host as well, for the cores (FragmentIndex::indexFragmentsOnHost()):
      // if the memory holds that index (VerSEResources::hostIndexFits()), and from the first batches on that show that the
      // device alone would need clearly longer for the rest than the build takes (VerSEResources::hostIndexPays()). The build runs on a thread
      // of its own, beside the files. It is ended (given up, if not ready) before the index is built again or released.
      const bool host_beside = threads_started > 1 && in_spectra_files.size() > 1 && param_.getValue("gpu") == "auto" && !isOpenSearchMode_() && !use_chunked;
      struct HostIndex
      {
        std::mutex m;         // of the members below, once the files are searched
        Size fragments = 0;   // that are to be indexed, at most (0: none are, or their build has begun)
        size_t bytes = 0;     // that the index may take (0: none is to be built)
        size_t spectra = 0;   // the bytes of the spectra of the files in flight, at most
        size_t memory = 0;    // available for both
        int threads = 1;      // of the build
        double counted = 0.0, counted_first = 0.0; // the share of the input in the batches that the device has counted, and in the first one
        std::chrono::steady_clock::time_point first; // when that one was counted
        OmpRootThread build;
        double seconds = 0.0; // that it took
      } host;
      const auto end_host_build = [&host, &ctx, &mfres]()
      {
        {
          const std::lock_guard<std::mutex> lock(host.m);
          host.fragments = 0; // (none begins from here on)
        }
        if (host.build.joinable())
        {
          ctx.fragment_index.abandonHost();
          host.build.join();
        }
        if (!ctx.fragment_index.hostReady()) { return; }
        mfres.shared.indexed_fragments = ctx.fragment_index.getNumFragments(); // (for the report: none was counted before)
        mfres.shared.seconds_index_build += std::exchange(host.seconds, 0.0);
      };
      const OnScopeExit host_build_ended(end_host_build);
      // Once the device can be searched: whether the host may index the fragments beside it, for the plan
      const auto plan_host_index = [&]() -> std::string
      {
        host.bytes = 0;
        host.counted = 0.0;
        const Size fragments = host_beside ? ctx.fragment_index.hostFragmentsBeside() : 0;
        if (fragments == 0) { return ""; }
        const VerSEResources::FilesInFlight window = VerSEResources::filesInFlight(in_spectra_files.size(), threads_started, startable);
        const Size peptides = ctx.fragment_index.getPeptides().size();
        host.spectra = VerSEResources::spectraBound(in_spectra_locations, window.most + window.read_ahead);
        const size_t loaded = reads_ahead ? reads_ahead->bytes() : 0; // (of these spectra)
        host.memory = VerSEResources::availableMemory();
        if (host.memory > 0) { host.memory += std::min(loaded, host.spectra); }
        const size_t bytes = VerSEResources::hostIndexMemory(fragments, peptides);
        const std::string needs = "the fragments on the host beside it (up to " + gibibytes(bytes) + ", the spectra up to " + gibibytes(host.spectra) + "; "
                                  + (host.memory > 0 ? gibibytes(host.memory) : "an unknown memory") + " available)";
        if (FragmentIndex::gpuTestHooks_().no_host_index || !VerSEResources::hostIndexFits(fragments, peptides, host.spectra, host.memory))
        {
          ctx.fragment_index.abandonHost(); // (the searches of the files then do not count on it either)
          return " The memory does not hold " + needs + ".";
        }
        host.threads = 1;
#ifdef _OPENMP
        host.threads = std::max(1, omp_get_max_threads() - omp_get_max_threads() / 8); // (the others feed the device)
#endif
        host.bytes = bytes;
        host.fragments = fragments;
        return " The cores index " + needs + " when that pays.";
      };
      // The searches of the files report each batch that the device has counted, with its @p share of the input
      const auto batch_counted = [&](const double share)
      {
        const std::lock_guard<std::mutex> lock(host.m);
        if (host.fragments == 0) { return; }
        const auto now = std::chrono::steady_clock::now();
        if (host.counted == 0.0)
        {
          host.first = now;
          host.counted_first = share;
        }
        host.counted = std::min(1.0, host.counted + share);
        // (from one second on: the first batches come slower, as the queries of all files in flight start)
        const double seconds = std::chrono::duration<double>(now - host.first).count();
        const double left = seconds < 1.0 ? 0.0 : (1.0 - host.counted) * seconds / std::max(1e-12, host.counted - host.counted_first);
        if (!VerSEResources::hostIndexPays(left, host.fragments, host.threads) && !FragmentIndex::gpuTestHooks_().host_pays) { return; }
        OPENMS_LOG_INFO << "[VerSE] The host indexes the fragments beside the GPU, which alone would need about " << std::lround(left) << " s for the rest of the search." << std::endl;
        host.fragments = 0;
        try { host.build = OmpRootThread([&host, &ctx]()
        {
          setThreadsOfHelper(host.threads);
          StopWatch watch;
          watch.start();
          const auto fits = [&host, &ctx](const Size fragments) // (counted; the memory that is left now, with the spectra in it already)
          {
            const size_t memory = VerSEResources::availableMemory();
            return VerSEResources::hostIndexFits(fragments, ctx.fragment_index.getPeptides().size(), host.spectra,
                                                 memory > 0 ? std::min(host.memory, memory + host.spectra) : 0);
          };
          try { ctx.fragment_index.indexFragmentsOnHost(ctx.db, fits); }
          catch (const std::exception& e)
          {
            OPENMS_LOG_WARN << "[VerSE] The fragments could not be indexed on the host beside the GPU, which searches alone: " << e.what() << std::endl;
          }
          if (!ctx.fragment_index.hostReady()) { ctx.fragment_index.abandonHost(); } // (the next searches do not count on it)
          host.seconds = watch.getClockTime();
        }, host.threads, Processor::ALL); } // (not on the processor of the file whose search starts it)
        catch (const std::exception& e) // (no thread)
        {
          OPENMS_LOG_WARN << "[VerSE] The fragments could not be indexed on the host beside the GPU, which searches alone: " << e.what() << std::endl;
          ctx.fragment_index.abandonHost();
          return;
        }
        if (FragmentIndex::gpuTestHooks_().host_pays && FragmentIndex::gpuTestHooks_().host_hold == 0) { host.build.join(); } // (test: no timing)
      };
      std::vector<double> share_of_file; // by the sizes of the files (the same if one is unknown)
      if (host_beside)
      {
        for (const std::string& file : in_spectra_locations) { share_of_file.push_back(static_cast<double>(VerSEResources::spectraBound({file}, 1))); }
        if (std::count(share_of_file.begin(), share_of_file.end(), 0.0) > 0) { std::fill(share_of_file.begin(), share_of_file.end(), 1.0); }
        const double all = std::accumulate(share_of_file.begin(), share_of_file.end(), 0.0);
        for (double& share : share_of_file) { share /= all; }
      }
      const auto file_counted = [&](const Size i) -> std::function<void(double)> // batch_counted_ of its search
      {
        if (!host_beside) { return {}; }
        return [&batch_counted, share = share_of_file[i]](const double part) { batch_counted(part * share); };
      };
      auto prepare_context = [&](bool electron_ions, const std::function<const PeakMap*(Size)>& searched_spectra, const ProgressLogger& progress)
      {
        if (ctx_built && (ctx.electron_ions || !electron_ions)) { return; }
        StopWatch sw_idx; sw_idx.start();
        end_host_build();
        if (!gpus_of_parts.empty())
        {
          progress.startProgress(0, 1, "Building the fragment indices of the parts of the database...");
          const OnScopeExit end_progress([&progress]() { progress.endProgress(); });
          indexPartsBeside_(ctx, fragmentIndexParameters_(electron_ions), gpus_of_parts, part_memory, in_spectra_files.size(), parts_reason);
          ctx.electron_ions = electron_ions;
        }
        else if (ctx_built)
        {
          progress.startProgress(0, 1, "Building fragment index with c and z+1 ions...");
          ctx.fragment_index.clear();
          try { buildFragmentIndex_(ctx, fragmentIndexParameters_(true), searched_spectra); }
          catch (const FragmentIndex::GPUMemoryTaken&)
          {
            progress.endProgress(); // (as below)
            throw;
          }
          ctx.electron_ions = true;
          progress.endProgress();
        }
        else
        {
          // As prepareContext(fasta_db, electron_ions), but with the decoy strategy resolved above
          // instead of detecting the decoys of fasta_db a second time. If chunk_size was set but the
          // augmented DB fits in one chunk, full_db holds it already.
          const Param index_parameters = fragmentIndexParameters_(electron_ions);
          ctx.fragment_index.startGPUContext(index_parameters, one_part_by_total); // (next to the decoys and peptides)
          make_full_db();
          ctx.db = std::move(full_db);
          ctx.decoy_string = strategy.decoy_string;
          ctx.decoy_is_prefix = strategy.is_prefix;
          ctx.have_decoys = strategy.have_decoys;
          ctx.decoys_lack_initial_met = decoys_lack_initial_met_;
          progress.startProgress(0, 1, "Building fragment index...");
          try { buildFragmentIndex_(ctx, index_parameters, searched_spectra); }
          catch (const FragmentIndex::GPUMemoryTaken&)
          {
            progress.endProgress(); // (the search goes on: searchWithModificationAnalysis_())
            throw;
          }
          ctx.electron_ions = electron_ions;
          progress.endProgress();
          reportDecoyParity_(ctx);
        }
        sw_idx.stop();
        if (gpus_of_parts.empty()) { logPlan_(ctx.fragment_index, "the whole database", plan_host_index()); }

        // Shared report stats: index built once (and rebuilt at most once, with c and z+1 ions)
        // and reused across all files.
        mfres.shared.chunked = use_chunked;
        mfres.shared.seconds_index_build += sw_idx.getClockTime();
        // Those of the index searched: the rebuild of a single file's index can hold other peptides than the first build,
        // which is restricted to the spectra only if they were read in time.
        // (a search without fragments on the host: those of the GPU's index, if it built one)
        const Size gpu_fragments = ctx.fragment_index.getNumGPUFragments();
        mfres.shared.indexed_fragments = gpu_fragments > 0 ? gpu_fragments : ctx.fragment_index.getNumFragments();
        mfres.shared.indexed_fragments_gpu = gpu_fragments > 0;
        mfres.shared.indexed_peptides = ctx.fragment_index.getPeptides().size();
        mfres.shared.peptide_mass_mode = ctx.fragment_index.isPeptideMassMode();
        for (const FragmentIndex& part : ctx.other_parts) // (as DatabaseParts_::count_())
        {
          const Size of_part = part.getNumGPUFragments();
          mfres.shared.indexed_fragments += of_part > 0 ? of_part : part.getNumFragments();
          mfres.shared.indexed_fragments_gpu = mfres.shared.indexed_fragments_gpu && of_part > 0;
          mfres.shared.indexed_peptides += part.getPeptides().size();
        }
        if (ctx_built) { return; } // a rebuild: same database
        ctx_built = true;
        count_proteins();
      };

      mfres.per_file.reserve(in_spectra_files.size());
      // Once a search took the GPU (hand_over, below), the results wait for the consumer (the idXML writer of
      // VerSE), whose helpers get a twelfth of the threads (2 to 4) each, so that no search waits for the idXML of the files
      // before (the writer formats blocks of identifications in parallel and writes them in
      // order: the same bytes with any number of threads). A consumer that allows it (setFileResultConsumer(): concurrent)
      // gets several helpers (VerSEResources::writers()), which take the queued results in order and consume one each at a time.
      // The queued results are those of per_file, kept to the end of the run anyway: the queue holds no more memory, however long.
      const int gpu_writer_threads = std::clamp(static_cast<int>(threads_started) / 12, 2, 4);
      std::atomic<bool> hand_over{false}; // a search took the GPU (device_taken_): the last file in flight is the one waiting for it

      // rescore_reuse joint/static: the searches of the first reuse_files files defer their rescoring and FDR:PSM until
      // the models are trained on them (finishDeferredRescoring_()); with 'static', the later files are rescored with
      // these models in their search.
      const bool reuse_across_files = rescore_ && (reuse_mode_ == "joint" || reuse_mode_ == "static")
                                      && in_spectra_files.size() > 1 && !isOpenSearchMode_() && !use_chunked;
      if (rescore_ && (reuse_mode_ == "joint" || reuse_mode_ == "static") && (use_chunked || (in_spectra_files.size() > 1 && isOpenSearchMode_())))
      {
        OPENMS_LOG_WARN << "[VerSE] rescore_reuse:mode " << reuse_mode_ << " needs " << (use_chunked ? "an unchunked" : "a closed") << " search: every file is rescored "
                        << "by Percolator trained on it ('per_file')." << std::endl;
      }
      const Size reuse_files = !reuse_across_files ? 0
                               : reuse_mode_ == "joint" ? in_spectra_files.size()
                               : std::min(reuse_static_files_, in_spectra_files.size());
      std::vector<Size> reuse_deferred;
      reuse_model_.reset();
      // the state of this search is not left behind, whichever way it ends
      const OnScopeExit reset_reuse([this]() { reuse_defer_ = false; reuse_model_.reset(); file_index_ = 0; });

      // While the first file is read: build the index, as search(file) does without c and z+1 ions
      // unless the spectra are read already or the file names an electron-based activation early on.
      // prepare_context() below adds them if the spectra need them after all.
      // With restrict_index (see above), the spectra taken for the index are searched.
      // Called for the first file, inside its progress step (the build overlaps with reading it), if its spectra are
      // not read yet.
      const auto build_index_while_first_file_is_read = [&]()
      {
        if (next_spectra.valid() && !next_spectra.ready() && is_mzml(0)
            && !(ions_by_activation_ && first_file_names_electron_activation.get()))
        {
          std::function<const PeakMap*(Size)> searched_spectra;
          if (restrict_index)
          {
            const UInt64 spectra_bytes = File::fileSize(in_spectra_files[0]); // UInt64(-1) if unknown: no waiting
            searched_spectra = [&, spectra_bytes](Size peptides) -> const PeakMap*
            {
              if (!first_spectra_taken)
              {
                const bool wait = wait_for_first_spectra || (threads_started <= MAX_THREADS_WAITING_FOR_SPECTRA
                                  && spectra_bytes <= MAX_SPECTRA_BYTES_PER_PEPTIDE * peptides / threads_started);
                if (!wait && !next_spectra.ready())
                {
                  return nullptr;
                }
                take_first_spectra();
              }
              return &first_spectra;
            };
          }
          prepare_context(false, searched_spectra, *this);
        }
      };

      // The modification analysis of an open search of file i: on the thread of its search, so that the files do not wait for each other
      std::vector<char> modifications_analyzed(in_spectra_files.size(), 0); // (of the files, each set by the thread of its search)
      const auto mod_analysis_file = [&](const Size i)
      {
        return i < output_base_names.size() && !output_base_names[i].empty() ? output_base_names[i] + "_ModificationAnalysis.idXML" : std::string();
      };
      const auto analyze_modifications = [&](const Size i, SearchResult& result, const VerSEAlgorithm& algo)
      {
        if (!result.is_open_search || result.exit_code != ExitCodes::EXECUTION_OK || std::exchange(modifications_analyzed[i], 1)) { return; }
        OPENMS_LOG_INFO << "[VerSE] Running detailed modification analysis for " << in_spectra_files[i] << std::endl;
        result.modification_analysis = OpenSearchModificationAnalysis().analyzeModificationsWithStatistics(
          result.peptide_ids, algo.last_mod_match_tolerance_used_,
          precursor_mass_tolerance_unit_ == "ppm", false, mod_analysis_file(i));
      };

      // The rest of a file's search (in the loop, or after the next file's search started): its result
      const auto finish_file = [&](const Size i, SearchResult& result, PeakMap& spectra, const VerSEAlgorithm& algo)
      {
        const std::string& in_spectra = in_spectra_files[i];

        if (result.exit_code != ExitCodes::EXECUTION_OK)
        {
          OPENMS_LOG_WARN << "[VerSE] Search failed for " << in_spectra
                          << " (exit code " << static_cast<int>(result.exit_code) << "). Continuing." << std::endl;
          result.stats = algo.last_run_stats_;
          result.percolator = algo.last_percolator_;
          result.stats.input_file = File::basename(in_spectra);
          mfres.per_file.push_back(std::move(result));
          return;
        }

        result.stats = algo.last_run_stats_;
        result.percolator = algo.last_percolator_;
        result.stats.input_file = File::basename(in_spectra);
        if (keepPreRescoringPsms_()) { result.pre_fdr_peptide_ids = std::move(algo.pre_fdr_peptide_ids_); }
        algo.pre_fdr_peptide_ids_ = PeptideIdentificationList();
        result.inference_only_peptide_ids = std::move(algo.inference_only_peptide_ids_);
        algo.inference_only_peptide_ids_ = PeptideIdentificationList();

        if (!result.protein_ids.empty())
        {
          result.protein_ids[0].setPrimaryMSRunPath({in_spectra}, spectra);
          // the database path, as the file-path overload sets it after the search (the same string, set again there):
          // the consumer writes the run as it is, without a copy to set it on; every searched file has it, so the
          // pooled runs (poolSearchedFiles_(), SearchParameters::mergeable()) still agree in it
          if (in_db != nullptr) { result.protein_ids[0].getSearchParameters().db = *in_db; }
        }

        if (result.is_open_search)
        {
          analyze_modifications(i, result, algo);
          mod_analysis_of_file[mfres.per_file.size()] = {algo.last_mod_match_tolerance_used_, mod_analysis_file(i)};
        }
        else
        {
          OPENMS_LOG_INFO << "[VerSE] Closed search mode - per-file modification analysis skipped" << std::endl;
        }
        // After the last file, its spectra are released by a helper thread, which the caller then writes the results
        // next to (0.5 s for the 250,000 spectra of a timsTOF run at 64 threads, most of it in the kernel returning their
        // memory); the holder joins it like the hits that the rescoring dropped (see released_hits_). Otherwise here.
        bool released_later = false;
#if !defined(OPENMS_WINDOWSPLATFORM) && defined(_OPENMP) // Windows: the holder may go under the loader lock (a static object of a DLL), where joining deadlocks
        if (i + 1 == in_spectra_files.size() && spectra.size() >= 1024 && omp_get_max_threads() > 1 && !helpersOversubscribe())
        {
          try
          {
            auto release = std::make_shared<SpectraRelease>();
            release->before = released_hits_;
            // with a quarter of the threads of this thread, as the dropped hits (the release of the database and the
            // output after this use parallel regions of their own)
            release->thread = std::thread([to_release = std::move(spectra), threads = std::max(1, omp_get_max_threads() / 4)]() mutable
            {
              setThreadsOfHelper(threads);
              freeInParallel(to_release);
            });
            released_hits_ = std::move(release);
            released_later = true;
          }
          catch (...) {} // the spectra (if not moved into the thread's function, and released with it) are released here
        }
#endif
        if (!released_later) { freeInParallel(spectra); }
        // after the last file, the database the index was built from
        if (i + 1 == in_spectra_files.size())
        {
          end_host_build(); // (it reads the database)
          releaseDatabase(ctx.db);
        }

        if (algo.reuse_defer_) { reuse_deferred.push_back(mfres.per_file.size()); }
        mfres.per_file.push_back(std::move(result));
        // (per_file holds all files' places, reserved above: the consumer's result stays where it is)
        // (with pool_rescoring_, a file that Percolator did not rescore on its own, or whose own model it rejected, may
        // still change: rescoreFilesTogether_())
        const bool last = i + 1 == in_spectra_files.size();
        if (file_result_consumer_ && (*results_given_)[i] == nullptr && !algo.reuse_defer_ && (!last || (hand_over && file_result_consumer_concurrent_))
            && mfres.per_file.back().exit_code == ExitCodes::EXECUTION_OK
            && (!pool_rescoring_ || !needsFallbackRescoring_(mfres.per_file.back().percolator)))
        {
          (*results_given_)[i] = std::make_shared<const CalibrationResult_>(algo.last_calibration_result_);
          // (not where files are still to be rescored together: next to that, by a helper)
          const bool rescored_together = pool_rescoring_ && std::any_of(mfres.per_file.begin(), mfres.per_file.end(), [this](const SearchResult& pf)
            { return hasPSMs_(pf.pre_fdr_peptide_ids) && needsFallbackRescoring_(pf.percolator); });
          if (last && !rescored_together) // here, next to the helpers: the caller would wait for the files before
          {
            try { file_result_consumer_(i, mfres.per_file.back()); }
            catch (...) {} // (the consumer handles its errors)
          }
          else if (hand_over)
          {
            file_results.start(file_result_consumer_, i, mfres.per_file.back(), gpu_writer_threads, in_spectra_files.size(),
                               file_result_consumer_concurrent_ ? VerSEResources::writers(threads_started) : 1);
          }
          else { file_results.start(file_result_consumer_, i, mfres.per_file.back(), parts ? 2 : 0); } // (parts: no reader borrows threads)
        }
      };

      // The search of file i + 1 starts once that of file i no longer needs the index (front_done_), while file i is
      // post-processed (protein mapping, Percolator, FDR) on its own thread with a quarter of the threads (at least the 9
      // Percolator trains on), which come on top of those of the search; one post-processing at a time. Each search runs
      // on a copy of this instance, which holds the members a search writes (a logger set with setLogger() gets the
      // progress of the files, not that of their searches). From 12 threads on (below, the post-processing would take
      // most of them), not with low_memory (several files in memory). Where OpenMP keeps one number of threads for the
      // process (MSVC), every team has that number (setThreadsOfHelper()).
#ifdef _OPENMP
#if _OPENMP >= 201307
      const bool unbound = omp_get_proc_bind() == omp_proc_bind_false;
#else
      const bool unbound = true;
#endif
      overlap_files = unbound // (not limited to spare CPUs: pinned to as many CPUs as threads, the overlap is faster, too)
                      && !reuse_across_files && !chimericSearch_() && in_spectra_files.size() > 1
                      && !lowMemory_();
      // (no Percolator before the last part: on a GPU also with fewer threads, measured with 4 and 8: 10 % less time; the CPU took 10 % more)
      overlap_in_parts = overlap_files && threads_started >= (parts_on_gpu ? 4 : 12);
      overlap_files = overlap_files && threads_started >= 12;
      mfres.shared.files_overlapped = overlap_files;
      // Several files in flight: file i is post-processed while file i + 1 finishes its search (protein mapping),
      // file i + 2 scores its spectra and file i + 3 already starts: once i + 2 has the GPU (device_taken_), so that the
      // spectra of i + 3 are preprocessed while the GPU counts those of i + 2. Without that hand-over (CPU index) at most
      // three: file i + 2 starts after the scoring of i + 1 (index_kept_). An open search, whose GPUs search one file
      // together, holds only two files more than GPUs. The next file waits for
      // front_done_ instead where it changes the index itself (a rebuild with c and z+1 ions) or releases it (the last
      // file). Once a search handed the GPU over, where the searches wait for the CPUs and the GPU idles: more files
      // in flight, and the last file starts as the others (late release: its search waits for the files before only
      // before it releases the index). Each file in flight holds its spectra and PSMs, so the memory limits them (see
      // VerSEResources::filesInFlight()); the outputs do not depend on the files in flight.
      // Post-processing in file order (Percolator keeps process-wide state): only Percolator's core (rescore() and the
      // release of its state, PercolatorSerialSection) waits for the core of the file before to have entered (its PIN
      // column names registered), so that the cores of several files run at once (Percolator.cpp shares the process-wide
      // state between them; each core's results are those of a core on its own); the write-back after it (with the trim,
      // the peptide-level q-values and the mark) waits for that of the file before, and so does a core that registers a
      // new PIN column name. The parts before the rescoring (postProcessHits_, protein mapping, ion priors, PIN features)
      // and after it (FDR, peak annotations, statistics) run next to the post-processing of the other files. The reuse
      // models and RESET keep the whole rescoring in file order (from post_serial_ to post_serial_end_). So the meta
      // value names come in the order of a run one file at a time; their registration order is the order of the
      // UserParams in the idXML. The first file is post-processed and its result taken on its own. If names are
      // registered outside the rescorings in file order while a part outside them may run next to the post-processing of
      // another file (the registry guard, Internal::countMetaNamesOfThread()), the files after it are post-processed one
      // at a time. A file that Percolator did not rescore, and the first one it rescored, keep their rescoring in file
      // order to the end of their post-processing, so that the names they register after it (e.g. FalseDiscoveryRate's
      // "ln(hyperscore)_score" of a run that is not rescored) come in that order as well. Without a rescoring per file
      // (no rescoring, FDR:PSM_scope pooled), one post-processing at a time.
      // Counts the points below that searches reach: the main thread waits for the next one. (No std::atomic::wait(): libstdc++ 13 can
      // lose its wake-up, see FragmentIndex::buildImpl_().)
      struct Steps
      {
        void add()
        {
          {
            const std::lock_guard<std::mutex> lock(m);
            ++reached;
          }
          changed.notify_all();
        }
        unsigned count()
        {
          const std::lock_guard<std::mutex> lock(m);
          return reached;
        }
        void wait(const unsigned seen)
        {
          std::unique_lock<std::mutex> lock(m);
          changed.wait(lock, [this, seen]() { return reached != seen; });
        }
        void waitShortly(const unsigned seen) // (at most 0.1 s)
        {
          std::unique_lock<std::mutex> lock(m);
          changed.wait_for(lock, std::chrono::milliseconds(100), [this, seen]() { return reached != seen; });
        }
        std::mutex m;
        std::condition_variable changed;
        unsigned reached = 0;
      };
      static Steps steps;
      struct InFlight
      {
        Size i = 0;
        SearchResult result;
        PeakMap spectra;
        std::unique_ptr<VerSEAlgorithm> algo;
        std::promise<void> kept, front; // device_taken_ or index_kept_, front_done_ reached
        std::shared_future<void> kept_done, front_done;
        std::optional<Order::Turn> turn; // its place in the file order (of its thread, from its start to its end)
        std::atomic<bool> reached_point{false}; // the search reached front_done_
        std::atomic<bool> on_device{false}; // its scoring has the GPU (from device_taken_ to index_kept_)
        bool one_at_a_time = false; // post-processed after the end of the file before (the guard fired)
        bool checking = false; // the registry guard watches a part outside the rescoring that began with
        UInt registry_size = 0; // this number of registered meta value names
        UInt names_counted = 0; // and this count of names registered in the rescorings in file order
        std::exception_ptr error;
        OmpRootThread thread; // (runs OpenMP tasks: with libomp a thread that never ends, see OmpRootThread)
        InFlight() : kept_done(kept.get_future().share()), front_done(front.get_future().share()) {}
        static void set(std::promise<void>& p)
        {
          try { p.set_value(); }
          catch (const std::future_error&) {}
          steps.add();
        }
        ~InFlight() { if (thread.joinable()) { thread.join(); } }
      };
      const int search_threads = static_cast<int>(threads_started); // (the first file's read may have borrowed threads of this thread)
      const int back_threads = std::max(9, search_threads / 4);
      const bool serial_rescoring = rescore_ && !pooled_psm_fdr_;
      // The OpenMP threads of Percolator's core in file order, where more than those of the rest of the post-processing:
      // half the search threads (24 of 48) for a rescoring of at least 150,000 PSMs. From there a fold's training set (two
      // of Percolator's 3 folds: two thirds of the rows) passes the 100,000 rows from which the cross-validation's row
      // loops are taskloops, and its SVM rows (decoys and selected targets) Newton's 8 blocks of 8192 rows (57,344, its
      // taskloop). Below about 86,000 rows neither, so the core runs at most 9 solves at a time (3 folds x 3 Cneg) and its
      // sorts and row loops: the threads of the post-processing cover that.
      const int core_threads = serial_rescoring ? std::max(back_threads, search_threads / 2) : 0;
      if (overlap_files)
      {
        OPENMS_LOG_INFO << "[VerSE] The post-processing of a file runs next to the search of the next one, with " << back_threads << " threads"
                        << "; a file's search starts once the one before has the GPU or has scored its spectra." << std::endl;
      }
      // The file order of the post-processing (one at a time without a rescoring per file, and for the later files once the
      // registry guard fired)
      Order order;
      order.one_at_a_time = !serial_rescoring;
      // the start and the end of a part outside the rescoring that may run next to the post-processing of another file
      const auto open_check = [serial_rescoring](InFlight& job)
      {
        job.checking = serial_rescoring && !job.one_at_a_time;
        if (job.checking) { std::tie(job.registry_size, job.names_counted) = Internal::metaNameCounts(); }
      };
      const auto close_check = [&order, &in_spectra_files](InFlight& job)
      {
        if (!job.checking) { return; }
        job.checking = false;
        // (less the names registered in the rescorings in file order meanwhile, which keep that order)
        UInt registered = 0, counted = 0;
        std::tie(registered, counted) = Internal::metaNameCounts();
        const UInt outside = (registered - job.registry_size) - (counted - job.names_counted);
        if (outside > 0 && !order.one_at_a_time.exchange(true))
        {
          std::string names; // (indices are given in order)
          for (UInt index = job.registry_size; index < registered; ++index)
          {
            names += (names.empty() ? "" : ", ") + MetaInfoInterface::metaRegistry().getName(index);
          }
          OPENMS_LOG_WARN << "[VerSE] Meta value names were registered (" << names << ", " << outside << " of them outside the "
                          << "rescorings in file order) while the post-processing of " << in_spectra_files[job.i] << " ran next to "
                          << "that of another file, which can change the order of the UserParams in the idXML; the files after it are "
                          << "post-processed one at a time." << std::endl;
        }
      };
      std::deque<std::unique_ptr<InFlight>> in_flight; // in file order
      // The first file's result is taken (finish_file(), which registers the names of its run's meta values, e.g.
      // spectra_data) before the others are post-processed. After in_flight, so that a search that waits for it goes on if
      // this scope is left before.
      const OnScopeExit all_taken([&order]() { order.pass(order.taken, std::numeric_limits<Size>::max() - 1); });
      const auto finish_oldest = [&]()
      {
        InFlight& job = *in_flight.front();
        job.thread.join();
        if (job.error) { std::rethrow_exception(job.error); }
        // a first file without PSMs has not registered the names of the post-processing, which the next files would then
        // register next to each other: all files one at a time (before they may start, see front_done_)
        const bool first_without_psms = serial_rescoring && job.i == 0 && (!job.reached_point || job.result.peptide_ids.empty());
        finish_file(job.i, job.result, job.spectra, *job.algo);
        if (first_without_psms && !order.one_at_a_time.exchange(true))
        {
          OPENMS_LOG_WARN << "[VerSE] " << in_spectra_files[0] << " has no PSMs; the files after it are post-processed one at a time." << std::endl;
        }
        if (job.i == 0)
        {
          // if its calibration failed, a later file would register these names next to the post-processing of others, and
          // the files after that would be post-processed one at a time
          if (serial_rescoring && calibration_enabled_ && !isOpenSearchMode_()) { registerCalibrationNames_(); }
        }
        order.pass(order.taken, job.i);
        if (job.algo->released_hits_) { released_hits_ = std::move(job.algo->released_hits_); } // (joins the one before)
        in_flight.pop_front();
      };
      // the files whose work has ended, in order; also those that ended or failed before their point (reported first)
      const auto finish_ended = [&]()
      {
        const auto ended = [&order](const InFlight& job) { const std::lock_guard<std::mutex> lock(order.m); return order.ended > job.i; };
        while (!in_flight.empty() && ended(*in_flight.front())) { finish_oldest(); }
      };
      // An exception on this thread (e.g. an unreadable next file) while files are in flight: finish them first, in file
      // order up to the first that failed, as the sequential search would have, instead of dropping their finished results
      const OnScopeExit finish_in_flight_on_error([&finish_oldest, &in_flight, exceptions = std::uncaught_exceptions()]()
      {
        if (std::uncaught_exceptions() > exceptions)
        {
          try { while (!in_flight.empty()) { finish_oldest(); } } catch (...) {} // (the exception in flight is the one reported)
        }
      });
#endif
      VerSEResources::FilesInFlight limits; // (set with the first file, whose spectra are measured)
      size_t largest_spectra = 0; // (overlap_files) the bytes of the spectra of the largest file, estimated from the first one
      std::vector<size_t> spectra_bytes(in_spectra_files.size()); // (as well) those of each file
      // How many files fit once the index is built: less memory is left, but the files read meanwhile are in it already
      // (and a host index beside the device is still to come)
      const auto files_after_build = [&]() { return VerSEResources::filesInMemory(largest_spectra, host.bytes, reads_ahead ? reads_ahead->bytes() : 0); };
      const auto limit_files = [&](const Size files)
      {
        limits = VerSEResources::filesInFlight(files, threads_started, startable);
        if (reads_ahead) { reads_ahead->setWindow(limits.read_ahead); }
        else { limits.read_ahead = std::min<Size>(limits.read_ahead, 1); } // (one read after the other)
      };
#ifdef _OPENMP
      // the build of the index next to the first files (below); joined before anything it uses goes
      Size files_with_index = 0; // files_after_build()
      std::promise<void> context_built;
      const std::shared_future<void> context_ready = context_built.get_future().share();
      OmpRootThread index_build;
      const OnScopeExit join_index_build([&index_build]() { if (index_build.joinable()) { index_build.join(); } });
#endif
      const auto estimate_spectra = [&](const PeakMap& spectra)
      {
        spectra_bytes = VerSEResources::estimateSpectra(in_spectra_locations, spectra);
        largest_spectra = *std::max_element(spectra_bytes.begin(), spectra_bytes.end());
      };
      // The threads of a search on the GPU next to others: a third (half of them is as fast, but takes more threads). With many files in flight, fewer, down to a
      // ninth: the threads of all files together are then four to five times those of the search, as most files wait or are in a serial step
      const auto file_team = [&]() { return static_cast<int>(std::max<Size>(1, std::clamp(4 * threads_started / limits.most, threads_started / 9, threads_started / 3))); };
      // Several reads at a time, of the files from @p first up to @p end
      const auto start_reads = [&](const Size first, const Size end, const Size window)
      {
        std::vector<Size> files;
        for (Size f = first; f < end; ++f) { if (reads_in_background(f)) { files.push_back(f); } }
        // (each read with a share of the threads; two at a time with a quarter together, as a single one)
        int share = std::clamp(static_cast<int>(threads_started / (limits.reads > 2 ? limits.reads : 8)), 1, 8);
        // (a fast device searches the first part faster than such reads bring the files, and reading takes about half of the CPU time until
        // then: half of the threads together, fewer than the three searches with all threads that the limits count and a GPU search does not have)
        if (parts_on_gpu && !limits.few_threads) { share = std::max(share, static_cast<int>(threads_started / (2 * limits.reads))); }
        OPENMS_LOG_DEBUG << "[VerSE] " << limits.reads << " files are read at a time, with " << share << " threads each." << std::endl;
        // (without parts, each file is searched on the processor that it was read on)
        const int processors = parts ? 1 : Processor::count(file_team());
        if (!files.empty()) { reads_ahead.emplace(std::move(files), in_spectra_locations, static_cast<int>(limits.reads), window, share, readOptions_(), processors); }
      };
      // With a database in parts: the search of the files from @p first on against all parts but the last one, of as many as the
      // memory holds (their spectra and candidates stay there between the parts). Returns the end of these files.
      size_t memory_to_leave = 0, bytes_of_first_files = 0; // (memory_to_leave: without parts, the reserve at the start)
      size_t memory_of_parts = 0;             // that was available for the parts, with the first file loaded (0: unknown)
      size_t peptides_aside = parts_peptides; // that the first files leave free for the peptides of the parts
      bool peptides_planned = false;          // peptides_aside is decided
      bool evidence_later = false;            // the files wait for the last part without their evidence spectra
      Size at_a_time = 1;                     // files searched at a time against the other parts, planned with the first file
      Size planned_in_flight = 1;             // (as well) files in flight in the last part, whatever memory is left then
      // The memory that the files which have ended left goes back to the system on a thread of its own, next to the searches and
      // writers: one thread returns about 8 GiB/s, whoever waits for it
      Size trimmed = 0;                       // the files that had ended when this began in the last part
      std::future<void> trim;                 // (it waits for its thread when it goes)
      const auto start_trim = [&]()
      {
#ifdef __GLIBC__
        if (trim.valid()) { trim.wait(); }
        const auto give_back = []()
        {
#ifdef _OPENMP
          omp_set_num_threads(std::min(8, omp_get_max_threads())); // (of a malloc_trim() that has threads, as VerSE's with jemalloc)
#endif
          malloc_trim(0);
        };
        try { trim = std::async(std::launch::async, give_back); }
        catch (const std::system_error&) { malloc_trim(0); } // (no thread)
#endif
      };
      // (once for the files that have ended before file @p i starts, and not while it runs)
      const auto trim_after_files = [&](const Size i)
      {
        const bool trimming = trim.valid() && trim.wait_for(std::chrono::seconds(0)) != std::future_status::ready;
        if (const Size ended = i - in_flight.size(); !trimming && std::exchange(trimmed, ended) != ended) { start_trim(); }
      };
      const auto search_parts = [&](const Size first)
      {
        // The files before have ended. Their memory goes back to the system: the next ones are read by other threads, which take new
        // memory instead of it (90 HLA files: 20 GiB more at the peak), and it would not count as available. Not where they had no evidence
        // spectra: there the peak is the same without this, which takes 2 % of the time
        if (first > 0 && !evidence_later) { start_trim(); }
        const auto read = [&](const Size i)
        {
          OPENMS_LOG_INFO << "[VerSE] Loading " << in_spectra_files[i] << std::endl;
          return i == 0 && std::exchange(first_spectra_taken, false) ? std::move(first_spectra)
                 : i == 0 && next_spectra.valid() ? next_spectra.get()
                 : reads_ahead && reads_ahead->next(i) ? reads_ahead->take()
                 : loadMS2Spectra(in_spectra_locations[i], readerThreads(false), nullptr, 0, readOptions_());
        };
        PeakMap first_file = read(first);
        if (first == 0)
        {
          read_in_background = false; // (the files are read here)
          estimate_spectra(first_file);
          const Size fit = VerSEResources::filesInMemory(largest_spectra, index_memory); // (0: unknown)
          limits = VerSEResources::filesInFlight(fit > 0 ? std::min(fit, in_spectra_files.size()) : in_spectra_files.size(), threads_started, startable);
          planned_in_flight = limits.most;
          // (the searches wait for the first index: meanwhile the files are read, as many as take an eighth of the memory)
          if (overlap_in_parts && limits.reads > 1) { start_reads(1, in_spectra_files.size(), std::max(limits.read_ahead, fit / 4)); }
          // Each with a third of the threads (where the CPU searches: DatabaseParts_::eachFile_())
          if (overlap_in_parts) { at_a_time = std::min(limits.most, parts_on_gpu ? std::max<Size>(3, limits.most / 2) : 3); }
          memory_of_parts = VerSEResources::availableMemory();
          memory_to_leave = VerSEResources::reserve(memory_of_parts) + (limits.reads + at_a_time) * largest_spectra;
          parts->keepPeptides(VerSEResources::reserve(memory_of_parts), 0);
          // The files wait without their evidence spectra only if the memory does not hold all files with them, at twice their spectra each,
          // or if the memory of the index is not known (a single file with database:chunk_size)
          const size_t all_files = 2 * std::accumulate(spectra_bytes.begin(), spectra_bytes.end(), size_t(0));
          evidence_later = (index_memory == 0 || memory_of_parts < memory_to_leave + index_memory + parts_peptides + all_files) && parts->makeEvidenceLater();
          OPENMS_LOG_DEBUG << "[VerSE] The files wait for the other parts of the database with" << (evidence_later ? "out" : "") << " their evidence spectra." << std::endl;
        }
        // What is available now decides: how much a file keeps is known only once it is prepared. Later on, the memory of the files
        // before is free for this process but not always counted as available: those files take as much as the first ones did, less
        // what the results of the files before keep: about 2 kB per PSM. In spectra: a file takes 1.1 to 1.3 times its own, twice with raw and
        // evidence spectra (measured: 1.95; 1.22 with a tolerance of 0.5 Da, whose spectra are not searched raw)
        const size_t per_psm = query_raw_spectrum_ && !evidence_later && param_.getValue("annotate:local_fragment_evidence").toBool() ? 1024 : 2048;
        size_t kept = 0;
        for (const SearchResult& result : mfres.per_file)
        {
          kept += per_psm * (result.peptide_ids.size() + result.pre_fdr_peptide_ids.size() + result.inference_only_peptide_ids.size());
        }
        // Once the first files (those before @p i) leave only @p left bytes, less than the peptides of the parts take, the memory
        // that they took tells whether the peptides or further files get it
        const auto plan_peptides = [&](const Size i, const size_t left)
        {
          const auto spectra_of = [&](const Size from, const Size to) { return std::accumulate(spectra_bytes.begin() + from, spectra_bytes.begin() + to, size_t(0)); };
          const size_t read = reads_ahead ? reads_ahead->bytes() : 0; // (the first file is not among them, but was there at the start)
          const size_t not_files = left + memory_to_leave + index_memory + read - std::min(read, spectra_of(1, i));
          const size_t taken = memory_of_parts + spectra_of(0, 1) - std::min(memory_of_parts, not_files); // (with the lists to come)
          const Size files = Size(std::ceil(double(i) * double(spectra_of(0, spectra_bytes.size())) / double(std::max<size_t>(1, spectra_of(0, i)))));
          // (a file is taken as long as anything is left: there is room for one more)
          const bool kept = VerSEResources::peptidesKept(parts_peptides, taken / i, files, taken + taken / i + left, parts->parts(), parts->calibratesOnParts(), parts_on_gpu);
          if (!kept) { peptides_aside = 0; }
          peptides_planned = true;
          parts->keepPeptides(VerSEResources::reserve(memory_of_parts), kept ? 0 : memory_to_leave - VerSEResources::reserve(memory_of_parts));
          OPENMS_LOG_DEBUG << "[VerSE] " << i << " files take " << gibibytes(taken) << ", " << gibibytes(left) << " are left: "
                           << (kept ? "" : "no ") << "room for the peptides of the parts of the database, " << gibibytes(parts_peptides) << "." << std::endl;
        };
        const Size end = parts->search(first, [&](const Size i) { return i == first ? std::move(first_file) : read(i); }, [&](const Size i)
        {
          const size_t bytes = std::accumulate(spectra_bytes.begin() + first, spectra_bytes.begin() + i + 1, size_t(0));
          if (filesPerGroup_() == 0 && bytes + kept > bytes_of_first_files && trim.valid()) { trim.wait(); } // (what it returns counts below)
          const size_t to_come = parts->indexed() ? 0 : index_memory; // (asked first: once it is there, the memory is without it)
          const size_t memory = VerSEResources::availableMemory(); // (0: unknown)
          if (filesPerGroup_() > 0) { return i - first < filesPerGroup_(); }
          if (memory == 0 || bytes + kept <= bytes_of_first_files) { return true; }
          const size_t needed = memory_to_leave + to_come + parts->listsToCome();
          if (memory <= needed) { return false; }
          if (first > 0) { return true; }
          // (while the index is being built, what the files take is not known: asked again then)
          if (!peptides_planned && memory - needed <= peptides_aside && (parts->indexed() || at_a_time == 1)) { plan_peptides(i, memory - needed); }
          return memory - needed > peptides_aside;
        }, at_a_time);
        if (first == 0) { bytes_of_first_files = std::accumulate(spectra_bytes.begin(), spectra_bytes.begin() + end, size_t(0)); }
        return end;
      };
      Size parts_end = 0; // the files before it have been searched against the other parts
#ifdef _OPENMP
      // The build of the index on a thread of its own. @p with_first_file: the first file is not read yet, so this thread sees how many files
      // fit once both are there
      const auto start_index_build = [&](const bool electron_ions, const bool with_first_file)
      {
        make_full_db(); // (here: it sets values of this instance, which the searches below copy, see buildDecoyAugmentedDB_())
        index_build = OmpRootThread([progress = ProgressLogger(*this), electron_ions, with_first_file, search_threads, threads_started, &prepare_context, &context_built,
                                     &files_after_build, &files_with_index, &reads_ahead]()
        {
          setThreadsOfHelper(search_threads);
          try
          {
            prepare_context(electron_ions, {}, progress);
            if (!with_first_file)
            {
              // here, while no search goes on that frees the spectra of its file
              files_with_index = files_after_build();
              reads_ahead->setWindow(VerSEResources::filesInFlight(files_with_index, threads_started).read_ahead);
            }
            context_built.set_value();
          }
          catch (...) { context_built.set_exception(std::current_exception()); }
        }, search_threads);
      };
#endif
      for (Size i = 0; i < in_spectra_files.size(); ++i)
      {
        const std::string& in_spectra = in_spectra_files[i];
        const bool last = i + 1 == in_spectra_files.size();
        if (parts && i == parts_end)
        {
#ifdef _OPENMP
          while (!in_flight.empty()) { finish_oldest(); } // (they use the index and hold their spectra)
#endif
          parts_end = search_parts(i);
          // These files stay in memory until the last part is searched: the threads limit how many of them are in flight, and the memory
          // that each takes on top then (last_part_fits()). (limits.ahead stays: until one has the GPU, no more than three are.)
          limits.most = std::min(parts_end - i, std::max(planned_in_flight, VerSEResources::filesInFlight(std::numeric_limits<Size>::max(), threads_started, startable).most));
          if (overlap_files) { OPENMS_LOG_DEBUG << "[VerSE] The last part of the database: " << parts_end - i << " files, up to " << limits.most << " in flight." << std::endl; }
        }

        // One progress step per input file, identified by its label, so that a progress display can tell which file
        // is searched. It ends with this iteration, whichever way it is left: the end, the continue of a failed
        // search, an exception. The steps of the search of the file nest below it (depth 1) only with one thread:
        // the background mzML reader shares the static step depth of the ProgressLogger.
        if (reuse_across_files && i == reuse_files)
        {
          finishDeferredRescoring_(mfres, reuse_deferred); // 'static': the models for this file and the later ones
          reuse_deferred.clear();
        }
        reuse_defer_ = reuse_across_files && i < reuse_files;
        file_index_ = i;

        startProgress(0, 1, "Searching " + File::basename(in_spectra) + " (" + StringUtils::toStr(i + 1) + " of "
                                + StringUtils::toStr(in_spectra_files.size()) + ")...");
        const OnScopeExit end_file_progress([this]() { endProgress(); });
        std::optional<ProgressScope> index_progress; // (of the index built next to this file; ends with the step of the file)

        OPENMS_LOG_INFO << "[VerSE] [" << (i + 1) << "/" << in_spectra_files.size()
                        << "] Searching " << in_spectra << std::endl;

#ifdef _OPENMP
        // The indices of all parts take about as long as a large file: the next files are read meanwhile, too
        if (i == 0 && overlap_files && !gpus_of_parts.empty())
        {
          if (getLogType() == NONE) { index_progress.emplace(*this, 0, 1, "Building fragment index..."); } // (as below)
          start_index_build(false, true);
        }
        else
#endif
        if (i == 0)
        {
          build_index_while_first_file_is_read();
        }
#ifdef _OPENMP
        // before this file's spectra are taken and the next read starts, so that no more files are in memory than fit
        Size most_in_flight = hand_over || index_build.joinable() ? limits.most : std::min<Size>(3, limits.most);
        // (three are always allowed: a search that holds no more, such as one with low_memory, does not ask the driver)
        if (in_flight.size() >= 3 && isOpenSearchMode_() && param_.getValue("gpu") != "off")
        {
          // (before the first file has them: as many as it may get)
          const int gpus = hand_over ? ctx.fragment_index.openSearchGPUs() : FragmentIndex::numSearchGPUs();
          // A fast multi-GPU search can exhaust its queue while the oldest file is still
          // being rescored. Allow one more file per GPU on large hosts, within the existing
          // memory and thread limits. The number of simultaneous reads is unchanged.
          most_in_flight = VerSEResources::openFilesInFlight(most_in_flight, gpus, threads_started);
        }
        while (!in_flight.empty() && in_flight.size() >= most_in_flight) { finish_oldest(); }
        // The results of all files stay in memory: where less is left than the reserve of the start and what this file takes, fewer
        // files are in flight and read ahead (two at least: the memory of a file that ended is not always counted as available)
        if (i > 0 && overlap_files && !parts && !index_build.joinable())
        {
          const auto low = [needed = memory_to_leave + 3 * spectra_bytes[i]]()
          {
            const size_t memory = VerSEResources::availableMemory();
            return memory > 0 && memory < needed;
          };
          const bool fewer = low();
          // (what files that have ended left may do, with any number in flight: it counts as available only once it goes back to the system)
          const auto give_back = [&]() { trim_after_files(i); if (trim.valid()) { trim.wait(); } };
          if (fewer) { give_back(); }
          while (in_flight.size() > 2 && low())
          {
            finish_oldest();
            give_back();
          }
          if (reads_ahead) { reads_ahead->setWindow(fewer ? std::min<Size>(limits.read_ahead, 1) : limits.read_ahead); }
        }
        // Whether the memory left now holds what this file and those up to @p to take in flight, next to the files in flight, with twice the
        // reserve to spare. Counted is as much again as the spectra of a file that still has to make its evidence spectra and peak lists
        // (from the peaks of ten ocean runs with one, three and five files in flight: 0.9 to 1.1 times), later half of it
        const auto last_part_fits = [&](const Size to)
        {
          size_t needed = 2 * VerSEResources::reserve(memory_of_parts);
          for (const auto& f : in_flight) { needed += spectra_bytes[f->i] / (evidence_later && !f->reached_point ? 1 : 2); }
          for (Size f = i; f <= to; ++f) { needed += spectra_bytes[f] / (evidence_later ? 1 : 2); }
          const size_t memory = VerSEResources::availableMemory(); // (0: unknown)
          return memory > 0 && memory >= needed;
        };
        // More files than planned only as far as they fit, asked again until then: the files that end meanwhile are finished (and written)
        const auto waits_for_memory = [&]() { return parts && in_flight.size() >= planned_in_flight && !last_part_fits(i); };
        if (waits_for_memory())
        {
          OPENMS_LOG_DEBUG << "[VerSE] File " << i + 1 << " waits for memory: " << gibibytes(VerSEResources::availableMemory()) << " are left next to "
                           << in_flight.size() << " files in flight." << std::endl;
          while (true)
          {
            const unsigned seen = steps.count();
            finish_ended();
            // (the memory of files that have ended is free in this process, but does not count as available until it goes back to the system)
            trim_after_files(i);
            if (!waits_for_memory()) { break; }
            steps.waitShortly(seen);
          }
        }
#endif

        if (parts) { in_parts_ = parts->take(i); }
        const OnScopeExit file_handed_over([this]() { in_parts_.reset(); }); // (to its search)
        int processor = Processor::ALL; // that its spectra are on
        PeakMap spectra = parts ? std::move(in_parts_->spectra)
                          : first_spectra_taken ? std::move(first_spectra)
                          : next_spectra.valid() ? next_spectra.get()
                          : reads_ahead && reads_ahead->next(i) ? reads_ahead->take(&processor)
                          : loadMS2Spectra(in_spectra_locations[i], readerThreads(false), nullptr, 0, readOptions_());
        first_spectra_taken = false;
        std::function<const PeakMap*(Size)> searched_spectra;
        if (restrict_index) { searched_spectra = [&spectra](Size) { return &spectra; }; }
        const bool electron_ions = countElectronActivated_(spectra) > 0;
        if (i == 0 && overlap_files && !parts) // (parts: search_parts())
        {
          estimate_spectra(spectra);
          memory_to_leave = VerSEResources::reserve(VerSEResources::availableMemory());
          limits = VerSEResources::filesInFlight(VerSEResources::filesInMemory(largest_spectra, gpus_of_parts.empty() && ctx_built ? host.bytes : index_memory), threads_started, startable);
        }
        // Next to the build of the index only with plenty of memory: on Metal that of the GPU's index is not in it yet
        const bool read_after_build = i == 0 && overlap_files && limits.read_ahead < 2 && gpus_of_parts.empty();
        if (!read_after_build && limits.read_ahead > 0)
        {
          if (i == 0 && overlap_files && in_spectra_files.size() > 2 && limits.reads > 1 && read_in_background) { start_reads(1, in_spectra_files.size(), limits.read_ahead); }
          read_next(i + 1);
        }
#ifdef _OPENMP
        if (index_build.joinable() && (electron_ions || context_ready.wait_for(std::chrono::seconds(0)) == std::future_status::ready))
        {
          index_build.join();
          context_ready.get(); // (rethrows what the build threw)
          limit_files(gpus_of_parts.empty() ? files_with_index : files_after_build());
        }
        const bool late_release = hand_over; // (read once for this file, see above)
        // a rebuild of the index (prepare_context()) or its release after this file's scoring: the files before are done
        // with it (each of them: the protein mapping of one may outlast the GPU query of the next). With late release, the
        // release waits for them in search() (before_index_release_).
        if ((last && !late_release) || (electron_ions && !ctx.electron_ions))
        {
          for (const auto& f : in_flight) { f->front_done.wait(); }
        }
        // With reads ahead, the index is built on a thread of its own: the files read meanwhile start and are preprocessed, so that
        // the GPU has work as soon as the index is there
        if (i == 0 && reads_ahead && !index_build.joinable() && !ctx_built)
        {
          // The copy for the thread has no logger set with setLogger(), which only this thread may call: it gets the step here
          if (getLogType() == NONE) { index_progress.emplace(*this, 0, 1, "Building fragment index..."); }
          start_index_build(electron_ions, false);
        }
        if (!index_build.joinable())
#endif
        {
          prepare_context(electron_ions, searched_spectra, *this);
          if (i == 0 && overlap_files && !parts)
          {
            limit_files(files_after_build());
            if (read_after_build && limits.read_ahead > 0) { read_next(i + 1); }
          }
        }

        SearchResult result;
        result.is_open_search = isOpenSearchMode_();
        // No file after the last one: its search() releases the index right after scoring (before_index_release_; in parallel,
        // and before the post-processing allocates) instead of the context's destructor at the end.
        reset_run_name_ = in_spectra_files[i]; // names the RESET stem table of the run (reset:stem_table a directory)
#ifdef _OPENMP
        if (overlap_files)
        {
          // the search on a copy of this instance, on a thread of its own; this file's progress step ends where the next starts
          auto job = std::make_unique<InFlight>();
          job->i = i;
          job->result = std::move(result);
          job->spectra = std::move(spectra);
          job->algo = std::make_unique<VerSEAlgorithm>(*this);
          job->algo->released_hits_.reset(); // (this instance's, kept here)
          if (index_build.joinable())
          {
            job->algo->context_ready_ = [context_ready, search_threads, &ctx, scored_before = in_flight.empty() ? std::shared_future<void>() : in_flight.back()->kept_done]()
            {
              context_ready.get();
              if (ctx.fragment_index.searchesOnGPU()) { return; }
              // no GPU: the CPU scores the spectra of one file after the other, with all threads
              if (scored_before.valid()) { scored_before.wait(); }
              setThreadsOfHelper(search_threads);
              Processor::releaseTeam();
            };
          }
          job->algo->batch_counted_ = file_counted(i);
          InFlight* j = job.get();
          // With many files on the GPU, all loops of a search have the same number of threads (but for those of its core of
          // Percolator): libgomp ends the threads that a smaller team leaves out, and a larger one starts them again, one by
          // one, each waiting for the lock of the address space. The last searches, next to fewer and fewer others, take all.
          // libomp (see OmpRootThread) keeps the threads that a smaller team leaves out: there, smaller teams only cost time,
          // so they are for a limited number of threads alone.
#ifdef KMP_VERSION_MAJOR
          const bool small_teams = limits.few_threads;
#else
          const bool small_teams = limits.few_threads || ((reads_ahead || parts) && i + 3 < in_spectra_files.size());
#endif
          const bool cpu_index = !index_build.joinable() && !ctx.fragment_index.searchesOnGPU(); // (also after the GPU was given up)
          const bool constant_team = small_teams && !cpu_index
                                     && (index_build.joinable() || ctx.fragment_index.isWithoutFragments() || ctx.fragment_index.openSearchGPUs() > 1);
          const int team = constant_team ? file_team() : 0;
          job->algo->constant_team_ = team > 0;
          // In the last part of the database the first file has the GPU to itself: all others are read and prepared, their
          // post-processing waits for its result, and next to three of them its search takes four times as long. Until its proteins
          // are mapped it has all threads, too: the others only search on the GPU meanwhile. (Its team gets smaller once, then.)
          const bool first_alone = parts && i == 0, all_threads = first_alone && !limits.few_threads;
          const int gpu_threads = team > 0 && !all_threads ? team : search_threads, post_threads = team > 0 ? team : back_threads;
          const bool starts_early = !last || late_release; // starts once the file before has the GPU or has scored its spectra
          if (starts_early)
          {
            // (device_taken_ also gives a file that waited for the GPU its threads back, see below)
            j->algo->device_taken_ = [j, gpu_threads, first_alone, &hand_over]()
            {
              setThreadsOfHelper(gpu_threads);
              j->on_device = true;
              hand_over = true;
              if (!first_alone) { InFlight::set(j->kept); }
            };
            j->algo->index_kept_ = [j]() { j->on_device = false; InFlight::set(j->kept); };
          }
          if (last)
          {
            std::vector<std::shared_future<void>> index_users;
            if (late_release) { for (const auto& f : in_flight) { index_users.push_back(f->front_done); } }
            j->algo->before_index_release_ = [index_users, &end_host_build]()
            {
              for (const auto& f : index_users) { f.wait(); }
              end_host_build();
            };
          }
          // A file that waits for the GPU of the file before is preprocessed with a third of the threads (16 of 48): next
          // to the scoring of that file on all threads and a post-processing, all threads would oversubscribe the CPUs.
          // (files_ahead > 1: also a file started while one before has not reached kept yet, see below)
          // On the CPU a file that starts early would keep its third of the threads, as no device_taken_ gives it the others
          // (two such files leave 6 of 16 cores idle): there one file after the other scores its spectra, with all threads.
          const Size files_ahead = cpu_index ? 1 : limits.ahead;
          const bool before_busy = files_ahead > 1
                                   ? std::any_of(in_flight.begin(), in_flight.end(), [](const std::unique_ptr<InFlight>& f)
                                       { return f->on_device || f->kept_done.wait_for(std::chrono::seconds(0)) != std::future_status::ready; })
                                   : !in_flight.empty() && in_flight.back()->on_device;
          const int start_threads = team > 0 && !all_threads ? team : starts_early && before_busy ? std::max(1, search_threads / 3) : search_threads;
          // the post-processing waits for the first file's result (order.taken), the rescoring for that of the file before:
          // its core for the core of the file before to have entered (order.entered), the write-back for its write-back
          // (order.applied)
          // no search runs next to the post-processing: it keeps the threads
          const bool alone = last || limits.most == 1 || (parts && planned_in_flight == 1 && (i + 1 == parts_end || !last_part_fits(i + 1)));
          j->algo->front_done_ = [j, alone, all_threads, post_threads, &hand_over, &order, &open_check]()
          {
            // (all_threads, on the CPU: the next file searches with all threads)
            if (!alone && !(all_threads && hand_over)) { setThreadsOfHelper(post_threads); }
            j->reached_point = true;
            InFlight::set(j->kept);
            InFlight::set(j->front);
            if (j->i > 0) { order.await(order.taken, 1); }
            if (order.one_at_a_time) // one post-processing at a time (see above)
            {
              j->one_at_a_time = true;
              order.await(order.ended, j->i);
            }
            if (j->i > 0) { open_check(*j); }
          };
          if (all_threads && !alone)
          {
            j->algo->proteins_mapped_ = [post_threads]()
            {
              OPENMS_LOG_DEBUG << "[VerSE] The proteins of the first file are mapped, with " << omp_get_max_threads() << " threads." << std::endl;
              setThreadsOfHelper(post_threads);
            };
          }
          if (serial_rescoring)
          {
            j->algo->post_core_threads_ = team > 0 ? 0 : core_threads;
            j->algo->post_core_min_rows_ = 150000;
            // names: nullptr for the whole rescoring, else the PIN column names of Percolator's core
            j->algo->post_serial_ = [j, &order, &close_check](const StringList* names)
            {
              close_check(*j);
              if (names != nullptr) { order.await(order.entered, j->i); }
              // the whole rescoring, or a PIN column name registered for the first time: also after the write-back of the
              // file before (its names first)
              const MetaInfoRegistry& registry = MetaInfoInterface::metaRegistry();
              if (names == nullptr || std::any_of(names->begin(), names->end(),
                                                  [&registry](const std::string& name) { return registry.getIndex(name) == UInt(-1); }))
              {
                order.await(order.applied, j->i);
              }
              Internal::countMetaNamesOfThread(true);
              if (names != nullptr)
              {
                for (const std::string& name : *names) { MetaInfoInterface::metaRegistry().registerName(name); }
                order.pass(order.entered, j->i); // (the core of the next file may enter)
              }
              j->turn->rescoring = Order::Turn::Rescoring::IN;
            };
            // Percolator's core left: the write-back waits for that of the file before
            j->algo->post_serial_core_end_ = [j, &order]() { order.await(order.applied, j->i); };
            j->algo->post_serial_end_ = [j, &order, &open_check](bool rescored)
            {
              // its core section failed on the way in (an exception in PercolatorSerialSection::enter, which Percolator
              // reports as failed; then no leave): the rest in file order as after a leave
              if (j->turn->rescoring == Order::Turn::Rescoring::BEFORE)
              {
                order.await(order.applied, j->i);
                Internal::countMetaNamesOfThread(true);
              }
              // kept to the end of the post-processing by a file that Percolator did not rescore, and by the first one it
              // rescored (not the first file, which is post-processed on its own)
              const bool hold = j->i > 0 && (!rescored || !order.rescored_before);
              if (rescored) { order.rescored_before = true; }
              j->turn->rescoring = hold ? Order::Turn::Rescoring::IN : Order::Turn::Rescoring::LEFT;
              if (!hold)
              {
                Internal::countMetaNamesOfThread(false);
                if (j->i > 0) { open_check(*j); }
              }
              order.pass(order.entered, j->i);
              if (!hold) { order.pass(order.applied, j->i); }
            };
          }
          in_flight.push_back(std::move(job)); // (before its search starts: should this fail, no search waits for a result of this thread)
          j->thread = OmpRootThread([j, &ctx, start_threads, last, serial_rescoring, &order, &close_check, &analyze_modifications]()
          {
            j->turn.emplace(order, j->i);
            setThreadsOfHelper(start_threads);
            try
            {
              j->result.exit_code = j->algo->search(j->spectra, ctx, j->result.protein_ids, j->result.peptide_ids);
              analyze_modifications(j->i, j->result, *j->algo);
            }
            catch (...) { j->error = std::current_exception(); }
            close_check(*j);
            // A search that ended (or failed) before its point waits below for the files before: front and kept first (the
            // main thread may wait for kept, and the files before may wait for the main thread: order.taken); front before
            // kept, as the main thread checks it once kept is set.
            if (!j->reached_point)
            {
              InFlight::set(j->front);
              InFlight::set(j->kept);
            }
            j->turn->leaveRescoring();
            if (serial_rescoring) { Internal::countMetaNamesOfThread(false); }
            // The peaks are released here, next to the search of the next file, not by the main thread, which starts the
            // searches; finish_file() reads only the spectra's settings (setPrimaryMSRunPath()).
            // Those of the last file as before (finish_file(): by a helper thread next to the output, if it has CPUs left).
            if (!last) { freeInParallel(j->spectra.getSpectra()); }
            j->turn.reset(); // (ended in file order)
            steps.add(); // (the main thread finishes the files that have ended)
          }, gpu_threads, team > 0 ? processor : Processor::ALL);
          // The files before are finished (results, idXML writer) only now that this one searches: the writer of the file
          // before may take longer than the next file's search up to the point below. This one may end meanwhile as well
          // (e.g. a file without spectra): j is not used from here on.
          // The next file starts once fewer than files_ahead files in flight have neither got the GPU nor scored their
          // spectra, so that the next file reads and preprocesses its spectra while this one still
          // preprocesses or waits for the GPU. The cap above bounds the files in flight; the GPU is taken in any order (the
          // outputs do not depend on it). Ahead of the last file only with late release: without it, that file waits for all
          // others anyway (front_done_).
          const auto ahead = [&]() { return !first_alone && (i + 2 < in_spectra_files.size() || hand_over) ? files_ahead : Size(1); };
          // Any of them, not the oldest one: it may be the last to get the GPU. Meanwhile the files that end are finished: the
          // post-processing of all others waits for the result of the first file to be taken.
          while (true)
          {
            const unsigned seen = steps.count();
            finish_ended();
            const auto pending = std::count_if(in_flight.begin(), in_flight.end(), [](const std::unique_ptr<InFlight>& f)
              { return f->kept_done.wait_for(std::chrono::seconds(0)) != std::future_status::ready; });
            if (static_cast<Size>(pending) < ahead()) { break; }
            steps.wait(seen);
          }
          if (std::any_of(in_flight.begin(), in_flight.end(), [](const std::unique_ptr<InFlight>& f)
              { return !f->reached_point && f->front_done.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }))
          {
            // a file ended or failed before its point: reported before the next file, after the files before, which are
            // finished as they end (percolator: the post-processing of file 1 waits for the result of file 0 to be taken)
            while (!in_flight.empty()) { finish_oldest(); }
          }
          continue;
        }
#endif
        if (last) { before_index_release_ = end_host_build; }
        batch_counted_ = file_counted(i);
        const OnScopeExit reset_calls([this]()
        {
          before_index_release_ = nullptr;
          batch_counted_ = nullptr;
        });
        result.exit_code = search(spectra, ctx, result.protein_ids, result.peptide_ids);
        finish_file(i, result, spectra, *this);
      }
#ifdef _OPENMP
      while (!in_flight.empty()) { finish_oldest(); }
#endif
      if (ctx.protein_mapping_cache)
      {
        const std::string cached = proteinMappingCacheSummary_(*ctx.protein_mapping_cache);
        if (!cached.empty()) { OPENMS_LOG_DEBUG << "[VerSE] Protein mapping: " << cached << "." << std::endl; }
        ctx.protein_mapping_cache.reset();
      }
      // On a GPU, the last results are consumed next to the rescoring below, which changes nothing of them but the PSMs before their
      // rescoring. (Else the consumer has threads of this thread; and these PSMs belong to the result if they are kept.)
      if (!hand_over || reuse_across_files || keep_pre_fdr_psms_) { file_results.finish(); }
      finishDeferredRescoring_(mfres, reuse_deferred); // 'joint': all files (nothing without rescore_reuse)
    }

    // 'rescore': the files that Percolator could not rescore on their own are rescored with all others, with one model
    if (pool_rescoring_) { rescoreFilesTogether_(mfres, in_spectra_files, mod_analysis_of_file); }
    file_results.finish();

    // On the final q-values of every file. With a pooled PSM FDR, FDR:PSM holds across the files, not for each.
    if (!mfres.pooled_psm_fdr)
    {
      for (const SearchResult& pf : mfres.per_file)
      {
        if (pf.exit_code == ExitCodes::EXECUTION_OK) { warnIfNoPsmPasses_(pf.stats); }
      }
    }

    // Build the aggregate result by pooling per-file PSMs.
    // If every per-file run failed, propagate the first non-OK exit code into the
    // aggregate (rather than overloading UNEXPECTED_RESULT, which has a specific
    // meaning - PeptideIndexing failure).
    bool any_ok = false;
    for (const auto& pf : mfres.per_file)
    {
      if (pf.exit_code == ExitCodes::EXECUTION_OK) { any_ok = true; break; }
    }

    if (!any_ok)
    {
      for (const auto& pf : mfres.per_file)
      {
        if (pf.exit_code != ExitCodes::EXECUTION_OK)
        {
          mfres.aggregate.exit_code = pf.exit_code;
          break;
        }
      }
      return mfres;
    }

    // Single-file fast path: the aggregate would just duplicate the only per-file
    // result and re-run modification analysis on the same PSMs. Skip the pooling
    // and analysis entirely. The aggregate is left with only @c is_open_search
    // and @c exit_code populated; callers should use @c per_file[0] for the
    // actual identifications. This is documented on @c MultiFileSearchResult.
    if (mfres.per_file.size() == 1 && mfres.per_file[0].exit_code == ExitCodes::EXECUTION_OK)
    {
      return mfres;
    }

    // Pooling copies every per-file PSM a second time. Skip it entirely when the caller
    // does not want the pooled set: nothing here needs it (the aggregate modification
    // analysis of an open search reads the PSMs of the files), so the aggregate is
    // almost empty as in the single-file fast path above (only is_open_search, exit_code
    // and the analysis populated), as documented on MultiFileSearchResult.
    if (build_pooled_aggregate)
    {
      // Merge per-file identifications into a single aggregate using
      // IDMergerAlgorithm — the canonical OpenMS pattern for cross-file protein
      // inference (mirrors ConsensusMapMergerAlgorithm::mergeAllIDRuns in
      // ProteomicsLFQ). This deduplicates ProteinHits by accession (union) and
      // remaps all PeptideIdentification identifiers to the merged run. No
      // PeptideIndexing re-run needed: per-file searches already linked
      // peptides to proteins.
      // Copying is mandatory here: per_file is returned to the caller and must
      // stay intact, so nothing may be moved out of it.
      poolSearchedFiles_(mfres.per_file, /*move=*/false, in_spectra_files,
                         mfres.aggregate.protein_ids, mfres.aggregate.peptide_ids,
                         std::max(precursor_mass_tolerance_lower_, precursor_mass_tolerance_upper_), fragment_mass_tolerance_);
    }

    // Note: protein inference + FDR on the aggregate is left to the caller
    // (e.g., the TOPP tool's -out_merged option) so that per-file outputs
    // retain run-level information without being overwritten by aggregate
    // protein lists. The aggregate here contains the merged (unfiltered)
    // proteins + pooled PSMs for downstream use.

    // Aggregate modification analysis on the PSMs of all files.
    std::vector<const PeptideIdentificationList*> psms_of_files;
    Size num_psms = 0;
    for (const SearchResult& pf : mfres.per_file)
    {
      if (!mfres.aggregate.is_open_search || !searched_(pf)) { continue; }
      psms_of_files.push_back(&pf.peptide_ids);
      num_psms += pf.peptide_ids.size();
    }
    if (num_psms > 0)
    {
      OPENMS_LOG_INFO << "[VerSE] Running aggregate modification analysis on "
                      << num_psms << " pooled PSM(s) from "
                      << in_spectra_files.size() << " input file(s)." << std::endl;

      OpenSearchModificationAnalysis mod_analyzer;
      std::string agg_output_file;
      if (!aggregate_base_name.empty())
      {
        agg_output_file = aggregate_base_name + "_ModificationAnalysis.idXML";
      }

      const bool ppm = precursor_mass_tolerance_unit_ == "ppm";
      mfres.aggregate.modification_analysis = build_pooled_aggregate // (its PSMs get the modifications found in all of them)
        ? mod_analyzer.analyzeModificationsWithStatistics(mfres.aggregate.peptide_ids, computeModMatchTolerance_(), ppm, false, agg_output_file)
        : mod_analyzer.analyzeModificationsTogether(psms_of_files, computeModMatchTolerance_(), ppm, false, agg_output_file);
    }

    return mfres;
  }

  // =====================================================================
  // Multi-file searchWithModificationAnalysis (FASTA file path).
  //
  // Loads the FASTA from disk once, delegates to the in-memory multi-file
  // overload, and patches the database file path on each per-file (and the
  // aggregate) ProteinIdentification.
  // =====================================================================
  VerSEAlgorithm::MultiFileSearchResult
  VerSEAlgorithm::searchWithModificationAnalysis(
      const std::vector<std::string>& in_spectra_files,
      const std::string& in_db,
      const std::vector<std::string>& output_base_names,
      const std::string& aggregate_base_name,
      bool build_pooled_aggregate) const
  {
    // load FASTA once (while the first spectrum file is read in the background)
    MultiFileSearchResult mfres = searchWithModificationAnalysis_(
      in_spectra_files, {}, &in_db, output_base_names, aggregate_base_name, build_pooled_aggregate);

    mfres.shared.database_file = in_db;

    // Patch database file path into each per-file and aggregate ProteinIdentification.
    for (auto& pf : mfres.per_file)
    {
      if (searched_(pf)) { pf.protein_ids[0].getSearchParameters().db = in_db; }
    }
    if (mfres.aggregate.exit_code == ExitCodes::EXECUTION_OK && !mfres.aggregate.protein_ids.empty())
    {
      mfres.aggregate.protein_ids[0].getSearchParameters().db = in_db;
    }

    return mfres;
  }

  // =====================================================================
  // File-based single-file searchWithModificationAnalysis: thin wrapper around
  // the multi-file overload using a single-element list.
  // =====================================================================
  VerSEAlgorithm::SearchResult
  VerSEAlgorithm::searchWithModificationAnalysis(const std::string& in_spectra,
                                                                  const std::string& in_db,
                                                                  const std::string& output_base_name) const
  {
    std::vector<std::string> in_files{in_spectra};
    std::vector<std::string> base_names;
    if (!output_base_name.empty()) { base_names.push_back(output_base_name); }

    MultiFileSearchResult mfres = searchWithModificationAnalysis(in_files, in_db, base_names, "");

    if (mfres.per_file.empty())
    {
      SearchResult empty_result;
      empty_result.exit_code = ExitCodes::INPUT_FILE_EMPTY;
      return empty_result;
    }

    // A single input is a complete experiment: protein FDR as in search(file).
    SearchResult& result = mfres.per_file[0];
    if (fdr_protein_ > 0.0 && mfres.have_decoys && result.exit_code == ExitCodes::EXECUTION_OK
        && !result.protein_ids.empty() && !result.peptide_ids.empty())
    {
      applyCompleteSetProteinFDR(result.protein_ids, result.peptide_ids, mfres.decoy_string, mfres.decoy_is_prefix, fdr_protein_,
                                 true, result.inference_only_peptide_ids);
      updateFinalStats(result.stats, result.peptide_ids, enzyme_, result.stats.fdr_applied);
    }
    result.inference_only_peptide_ids = PeptideIdentificationList(); // used by the protein FDR only
    return std::move(result);
  }
} // namespace OpenMS
