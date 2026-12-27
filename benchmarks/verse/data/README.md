# Human protein database

`human-swissprot.fasta.xz` contains the 20,416 reviewed (Swiss-Prot) sequences of the human reference proteome UP000005640 from [UniProt](https://www.uniprot.org/), downloaded on 14 July 2026 with the query `(proteome:UP000005640) AND (reviewed:true)`. The same query gives a slightly different set today, so the file is included.

    python3 scripts/make_databases.py all DATA         # writes DATA/databases/human-swissprot.fasta and checks its SHA-256 checksum

UniProt is available under the licence [Creative Commons Attribution 4.0 (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). Citation: The UniProt Consortium, UniProt: The Universal Protein Knowledgebase in 2025, *Nucleic Acids Res.* **2025**, *53* (D1), D609–D617, [doi:10.1093/nar/gkae1010](https://doi.org/10.1093/nar/gkae1010).

The second database, `GP15GP17_MAD.fasta.transdecoder.fasta` (11.0 GB, 38,761,402 proteins of ocean metaproteomes), is part of PXD082533: `python3 scripts/fetch_data.py ocean-database DATA`.
