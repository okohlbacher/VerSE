// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer: Oliver Kohlbacher $
// $Authors: Oliver Kohlbacher $
// --------------------------------------------------------------------------

#include <OpenMS/CONCEPT/ClassTest.h>
#include <OpenMS/test_config.h>
#include <OpenMS/VerSESearches.h>

///////////////////////////////
#include <OpenMS/ANALYSIS/ID/VERSE/VerSEAlgorithm.h>
///////////////////////////////

#include <OpenMS/ANALYSIS/ID/PeptideIndexing.h>
#include <OpenMS/CHEMISTRY/ProteaseDigestion.h>
#include <OpenMS/FORMAT/FASTAFile.h>

#include <algorithm>
#include <iterator>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

using namespace OpenMS;
using namespace OpenMS::VerSETest;
using namespace std;

// The proteins that a search reports for its peptides

using Entries = vector<FASTAFile::FASTAEntry>;

// One occurrence of a peptide in a protein, as "P1 4-10 K.A" (positions from 0)
static std::string place(const std::string& protein, Size start, Size end, char before, char after)
{
  return protein + " " + std::to_string(start) + "-" + std::to_string(end) + " " + before + "." + after;
}

// Every place of @p peptide in @p db, by a plain string search
static std::string places(const Entries& db, const std::string& peptide)
{
  std::string all;
  for (const auto& [identifier, description, sequence] : db)
  {
    for (Size at = sequence.find(peptide); at != std::string::npos; at = sequence.find(peptide, at + 1))
    {
      const Size after = at + peptide.size();
      all += place(identifier, at, after - 1, at == 0 ? PeptideEvidence::N_TERMINAL_AA : sequence[at - 1],
                   after == sequence.size() ? PeptideEvidence::C_TERMINAL_AA : sequence[after]) + ", ";
    }
  }
  return all;
}

static std::string places(const PeptideHit& hit)
{
  std::string all;
  for (const PeptideEvidence& e : hit.getPeptideEvidences())
  {
    all += place(e.getProteinAccession(), Size(e.getStart()), Size(e.getEnd()), e.getAABefore(), e.getAAAfter()) + ", ";
  }
  return all;
}

// The best hits of a search of @p sequences, by sequence. (I and L have one mass: no other peptide may differ in them only)
static map<std::string, PeptideHit> search(const vector<std::string>& sequences, const Entries& db, const Values& values)
{
  Random random(1);
  PeakMap spectra;
  for (const std::string& sequence : sequences) { spectra.addSpectrum(probe(AASequence::fromString(sequence), 2, random)); }
  VerSEAlgorithm algo;
  configure(algo, values);
  vector<ProteinIdentification> proteins;
  PeptideIdentificationList psms;
  algo.search(spectra, db, proteins, psms);
  map<std::string, PeptideHit> best;
  for (const PeptideIdentification& psm : psms) { best[psm.getHits()[0].getSequence().toUnmodifiedString()] = psm.getHits()[0]; }
  return best;
}

// The protein mapping by itself
struct Mapping : VerSEAlgorithm
{
  using VerSEAlgorithm::buildProteinMapping_;
  using VerSEAlgorithm::newProteinMappingCache_;
  using VerSEAlgorithm::proteinMappingCacheSummary_;
};

// PeptideIndexing as a tryptic search sets it
static Param trypticIndexer()
{
  Param p = PeptideIndexing().getParameters();
  p.setValue("decoy_string", "DECOY_");
  p.setValue("enzyme:name", "Trypsin");
  p.setValue("enzyme:specificity", "full");
  return p;
}

// What the summary of a cache says about the table of the places where a peptide may start
static std::string tableOf(const Size places) { return "the site-start table (" + std::to_string(places) + " positions)"; }

START_TEST(VerSEProteins, "$Id$")

START_SECTION(([EXTRA] the places of peptides anywhere in long proteins are those of a plain string search))
{
  // Three proteins of 420 residues; the third one holds a part of the first one at another place, and twice
  Entries db = proteins(3, 420, 8);
  db[2].sequence.replace(20, 200, db[0].sequence.substr(120, 200));
  db[2].sequence.replace(300, 40, db[0].sequence.substr(120, 40));
  vector<std::string> wanted;
  for (const Size start : {0, 126, 127, 128, 255, 256, 300, 410}) { wanted.push_back(db[0].sequence.substr(start, 10)); }
  wanted.push_back(db[1].sequence.substr(382, 9)); // (behind residue 3 x 127)
  Cases cases;
  Size several = 0;
  const Values anywhere{{"peptide:enzyme_specificity", "none"}, {"peptide:min_size", 9}, {"peptide:max_size", 10}, {"modifications:variable", vector<std::string>{}}, {"decoys", "ignore"}};
  // by the index, by a pass over the database, and by PeptideIndexing: on request, and as low_memory has no list of the occurrences
  for (const auto& [name, more] : map<std::string, Values>{
         {"index", {}}, {"parts", {{"database:chunk_size", 2}}}, {"PeptideIndexing", {{"peptide:protein_mapping", "PeptideIndexing"}}}, {"low_memory", {{"low_memory", "true"}}}})
  {
    Values values = anywhere;
    values.insert(more.begin(), more.end());
    const auto found = search(wanted, db, values);
    cases.check(name + ", peptides", found.size(), wanted.size());
    for (const std::string& peptide : wanted)
    {
      const auto hit = found.find(peptide);
      const std::string expected = places(db, peptide);
      cases.check(name + ", " + peptide, hit == found.end() ? "not found" : places(hit->second), expected);
      several += std::count(expected.begin(), expected.end(), ',') > 2 ? 1 : 0;
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
  TEST_TRUE(several > 0)
}
END_SECTION

START_SECTION(([EXTRA] the proteins of peptides at the ends of a protein, in several, twice in one, and in targets and decoys))
{
  Entries db{
    {"START", "", "SAMPLEGWTRAAAAAK"},           // at the start
    {"MET", "", "MGWSAMPLETRAAAAAK"},            // behind the M, which is cut off or not
    {"END", "", "AAAAAKSAMPWEDTEYV"},            // at the end, without K or R
    {"TWICE", "", "AAAAAKWEDSAMPLRGGKWEDSAMPLRP"}, // the second one is followed by P: no site
    {"TWICE2", "", "AAAAAKTHRSAMPEKTHRSAMPEKGG"},
    {"BOTH", "", "AAAAAKSHAGEDFWK"},
    {"DECOY_BOTH", "", "AAAAARSHAGEDFWK"},
    {"DECOY_ONLY", "", "AAAAAKDECYDFWGHK"}};
  for (int i = 0; i < 3000; ++i) { db.push_back({"MANY" + std::to_string(i), "", "AAAAAKMANYPHDWK"}); }
  for (int i = 0; i < 3000; ++i) { db.push_back({"DECOY_MANY" + std::to_string(i), "", "AAAAAKGGGGGGK"}); } // (about one per target, or the search refuses them)
  const auto found = search({"SAMPLEGWTR", "GWSAMPLETR", "MGWSAMPLETR", "SAMPWEDTEYV", "WEDSAMPLR", "SAMPEK", "SHAGEDFWK", "DECYDFWGHK", "MANYPHDWK"}, db,
                            {{"decoys", "auto"}, {"peptide:min_size", 6}, {"modifications:variable", vector<std::string>{}}, {"peptide:missed_cleavages", 0}});
  const auto said = [&](const std::string& peptide)
  {
    const auto hit = found.find(peptide);
    return hit == found.end() ? std::string("not found")
                              : places(hit->second) + hit->second.getMetaValue("target_decoy").toString() + ", " + hit->second.getMetaValue("protein_references").toString();
  };
  Cases cases;
  cases.check("start", said("SAMPLEGWTR"), "START 0-9 [.A, target, unique");
  cases.check("M cut off", said("GWSAMPLETR"), "MET 1-10 M.A, target, unique");
  cases.check("with M", said("MGWSAMPLETR"), "MET 0-10 [.A, target, unique");
  cases.check("end", said("SAMPWEDTEYV"), "END 6-16 K.], target, unique");
  cases.check("before P", said("WEDSAMPLR"), "TWICE 6-14 K.G, target, unique");
  cases.check("twice", said("SAMPEK"), "TWICE2 9-14 R.T, TWICE2 18-23 R.G, target, unique");
  cases.check("target and decoy", said("SHAGEDFWK"), "BOTH 6-14 K.], DECOY_BOTH 6-14 R.], target+decoy, non-unique");
  cases.check("decoy", said("DECYDFWGHK"), "DECOY_ONLY 6-15 K.], decoy, unique");
  cases.check("many", said("MANYPHDWK"), places(db, "MANYPHDWK") + "target, non-unique");
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] without the memory for the table of the places where a peptide may start, the proteins are found by a pass over the database))
{
#ifdef OPENMS_WINDOWSPLATFORM
  NOT_TESTABLE // (no setenv())
#else
  // Several files share the table where their hits are not mapped through the index (a database in parts). A peptide may start behind each K:
  // 8 million places of 16 bytes, 122 MiB
  Entries db = proteins(200, 400, 5);
  ProteaseDigestion trypsin;
  trypsin.setMissedCleavages(1);
  vector<std::string> wanted;
  for (const auto& protein : db)
  {
    vector<AASequence> digest;
    trypsin.digest(AASequence::fromString(protein.sequence), digest, 7, 40);
    for (const AASequence& peptide : digest) { wanted.push_back(peptide.toString()); }
  }
  db.push_back({"AGAIN", "", db[7].sequence});
  for (int i = 0; i < 1000; ++i) { db.push_back({"K" + std::to_string(i), "", std::string(8000, 'K')}); }
  const Param p = trypticIndexer();
  const auto expected = Mapping::buildProteinMapping_(wanted, db, p); // (a single search: always by the pass)
  TEST_STRING_EQUAL(expected.fallback_reason, "")
  TEST_TRUE(expected.sequences.size() > 1000)
  TEST_TRUE(std::all_of(expected.occurrences.begin(), expected.occurrences.end(), [](const auto& places) { return !places.empty(); }))
  // {MB that are left as in a SLURM job, whether the table is made}
  Cases cases;
  for (const auto& [left_mb, table] : vector<pair<Size, bool>>{{0, false}, {20, false}, {2000, true}})
  {
    const ScopedVariable job("SLURM_MEM_PER_NODE", left_mb == 0 ? "1" : jobMemory(left_mb));
    const auto cache = Mapping::newProteinMappingCache_();
    for (int file = 1; file <= 2; ++file)
    {
      const std::string name = std::to_string(left_mb) + " MB left, file " + std::to_string(file);
      const auto mapping = Mapping::buildProteinMapping_(wanted, db, p, cache.get());
      cases.check(name + ", sequences", mapping.sequences == expected.sequences, true);
      cases.check(name + ", places", mapping.occurrences == expected.occurrences, true);
      cases.check(name + ", table", Mapping::proteinMappingCacheSummary_(*cache).find("site-start table") != std::string::npos, table);
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
#endif
}
END_SECTION

START_SECTION(([EXTRA] the table of the places where a peptide may start: peptides shorter and longer than its key, at the ends of proteins and of the database))
{
  const Param p = trypticIndexer();
  Cases cases;
  for (const Size length : {7, 8, 11, 12, 13, 30})
  {
    const std::string body = std::string("WYFHDENQSTAGVLIWYFHDENQSTAGVLIW").substr(0, length - 1);
    const std::string peptide = body + "K", other_end = body + "R", longer = peptide + "GGGK";
    const Entries db{{"START", "", longer},
                     {"MIDDLE", "", "AAK" + longer + "AA"},
                     {"END", "", "AAK" + peptide},
                     {"ALONE", "", peptide},
                     {"MET", "", "M" + peptide + "AAR"},
                     {"TWICE", "", "AAR" + peptide + peptide + "AAK"},
                     {"OTHER_END", "", "AAK" + other_end + "AAK"},
                     {"NO_SITE", "", "AAG" + peptide}, // (not behind K or R)
                     {"BEFORE_P", "", "AAK" + peptide + "PAAK"}, // (not a site)
                     {"SHORTER", "", "AAK" + body}, // (one residue less, at the end of its protein)
                     {"LAST", "", "AAAK" + peptide}};
    const vector<pair<std::string, std::string>> expected{{peptide, "0:0 1:3 2:3 3:0 4:1 5:3 5:" + std::to_string(3 + length) + " 10:4 "},
                                                          {longer, "0:0 1:3 "}, {other_end, "6:3 "}, {body, "9:3 "}};
    for (const bool with_shorter : {false, true}) // (of 6 residues for one of 7: below the shortest of the search, found without the table)
    {
      vector<std::string> wanted;
      for (const auto& [sequence, at] : expected) { if (with_shorter || sequence != body) { wanted.push_back(sequence); } }
      const auto cache = Mapping::newProteinMappingCache_(7);
      const auto mapping = Mapping::buildProteinMapping_(wanted, db, p, cache.get());
      const std::string name = std::to_string(length) + " residues" + (with_shorter ? " and one less" : "");
      cases.check(name + ", table", Mapping::proteinMappingCacheSummary_(*cache).find("the site-start table") != std::string::npos, length > 7 || !with_shorter);
      cases.check(name + ", as by the pass", mapping.occurrences == Mapping::buildProteinMapping_(wanted, db, p).occurrences, true);
      for (const auto& [sequence, at] : expected)
      {
        const Size entry = mapping.find(sequence);
        std::string found;
        if (entry < mapping.occurrences.size())
        {
          for (const auto& [protein, position] : mapping.occurrences[entry]) { found += std::to_string(protein) + ":" + std::to_string(position) + " "; }
        }
        cases.check(name + ", " + sequence, found, with_shorter || sequence != body ? at : "");
      }
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] one table of the places where a peptide may start serves files whose shortest peptides differ, with what a pass over the database finds))
{
  // Random proteins with many sites, with ambiguous residues and U, and with their own sequence or that of another one again
  Random random(3);
  Entries db;
  for (Size i = 0; i < 1500; ++i)
  {
    std::string sequence;
    const Size length = 1 + random.below(150);
    for (Size r = 0; r < length; ++r) { sequence += random.below(100) == 0 ? "BZXU"[random.below(4)] : "ACDEFGHIKLMNPQRSTVWYKRKR"[random.below(24)]; }
    if (i % 3 == 0) { sequence[0] = 'M'; }
    if (i % 5 == 0) { sequence += sequence.substr(sequence.size() / 2) + sequence; }
    if (i % 7 == 6) { sequence = sequence.substr(0, length / 2) + db[random.below(i)].sequence; }
    db.push_back({(i % 2 == 0 ? "P" : "DECOY_P") + std::to_string(i), "", sequence});
  }
  ProteaseDigestion trypsin;
  trypsin.setMissedCleavages(3);
  vector<std::string> all;
  Size places = 0, places_7 = 0;
  for (const auto& protein : db)
  {
    vector<std::string_view> digest;
    trypsin.digestUnmodified(protein.sequence, digest, 1, 60);
    all.insert(all.end(), digest.begin(), digest.end());
    for (Size i = 0; i < protein.sequence.size(); ++i)
    {
      const bool start = i == 0 || (i < 3 && protein.sequence[0] == 'M') || (std::string("KRX").find(protein.sequence[i - 1]) != std::string::npos && protein.sequence[i] != 'P');
      places += start ? 1 : 0;
      places_7 += start && i + 7 <= protein.sequence.size() ? 1 : 0;
    }
  }
  const Param p = trypticIndexer();
  Cases cases;
  Size several = 0;
  for (const Size shortest_of_search : {1, 7})
  {
    const auto cache = Mapping::newProteinMappingCache_(shortest_of_search);
    for (const int threads : {1, 4})
    {
      const ScopedThreads scoped(threads);
      for (const Size shortest : {13, 7, 12, 1, 8, 5, 31}) // (of a file)
      {
        vector<std::string> wanted;
        std::copy_if(all.begin(), all.end(), std::back_inserter(wanted), [shortest](const std::string& sequence) { return sequence.size() >= shortest; });
        const auto expected = Mapping::buildProteinMapping_(wanted, db, p), mapping = Mapping::buildProteinMapping_(wanted, db, p, cache.get());
        const std::string name = "from " + std::to_string(shortest_of_search) + " residues on, a file from " + std::to_string(shortest) + " on, " + std::to_string(threads) + " threads";
        cases.check(name + ", reason", expected.fallback_reason + mapping.fallback_reason, "");
        cases.check(name + ", sequences", mapping.sequences == expected.sequences && mapping.sequences.size() > 100, true);
        cases.check(name + ", places", mapping.occurrences == expected.occurrences, true);
        cases.check(name + ", one table", Mapping::proteinMappingCacheSummary_(*cache).find(tableOf(shortest_of_search == 1 ? places : places_7)) != std::string::npos, true);
        several += std::count_if(mapping.occurrences.begin(), mapping.occurrences.end(), [](const auto& found) { return found.size() > 1; });
      }
    }
  }
  TEST_STRING_EQUAL(cases.failed, "")
  TEST_TRUE(several > 1000)
}
END_SECTION

START_SECTION(([EXTRA] a peptide is compared only with the places that begin with its first 12 residues, or with all of a shorter one))
{
  const std::string peptide = "WYFHDENQSTAGVK";
  Entries db{{"SAME", "", "AAK" + peptide}};
  for (Size i = 0; i + 1 < peptide.size(); ++i) // (one other residue each)
  {
    db.push_back({"OTHER" + std::to_string(i), "", "AAK" + peptide});
    db.back().sequence[3 + i] = 'L';
  }
  Cases cases;
  for (const auto& [length, compared] : vector<pair<Size, Size>>{{14, 2}, {12, 2}, {11, 3}, {7, 7}})
  {
    const auto cache = Mapping::newProteinMappingCache_(7);
    Mapping::buildProteinMapping_({peptide.substr(0, length)}, db, trypticIndexer(), cache.get());
    const std::string summary = Mapping::proteinMappingCacheSummary_(*cache);
    cases.check(std::to_string(length) + " residues", summary.substr(summary.rfind("; ") + 2), std::to_string(compared) + " positions compared with a sequence");
  }
  TEST_STRING_EQUAL(cases.failed, "")
}
END_SECTION

START_SECTION(([EXTRA] PeptideIndexing misplaces peptides of more than 127 residues [open]))
{
  // The depth of the tree of PeptideIndexing has 7 bits (AhoCorasickAmbiguous.h). VerSE leaves peptides of more than 127 residues to it
  // (peptide:max_size above 127). Expected of a correct one: "P 5-134 K.A, "
  const Entries db{{"P", "", "AAAAK" + proteins(1, 130, 2)[0].sequence + "AAAA"}};
  const auto indexed = [&](Size length)
  {
    PeptideIndexing indexer;
    Param p = indexer.getParameters();
    p.setValue("enzyme:specificity", "none");
    p.setValue("missing_decoy_action", "silent");
    p.setValue("unmatched_action", "warn");
    indexer.setParameters(p);
    vector<ProteinIdentification> run(1);
    run[0].setIdentifier("run");
    PeptideIdentificationList psms;
    psms.resize(1);
    psms[0].setIdentifier("run");
    PeptideHit hit;
    hit.setSequence(AASequence::fromString(db[0].sequence.substr(5, length)));
    psms[0].setHits({hit});
    Entries copy = db;
    indexer.run(copy, run, psms);
    return places(psms[0].getHits()[0]);
  };
  TEST_STRING_EQUAL(indexed(127), places(db, db[0].sequence.substr(5, 127)))
  TEST_STRING_EQUAL(indexed(128), "")
  TEST_STRING_EQUAL(indexed(130).substr(0, 9), "P 133-262")
}
END_SECTION

/////////////////////////////////////////////////////////////
END_TEST
