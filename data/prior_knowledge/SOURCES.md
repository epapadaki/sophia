# Knowledge files: sources and fingerprints

The knowledge files are not redistributed here, because several sources restrict redistribution (for example KEGG).
Obtain each file from its source and place it in this folder under the name and path shown. The fingerprint is
the first 16 hexadecimal digits of the SHA-256 of the file used in the article; kdash records the same fingerprint
in every exported session (`session.json`, `knowledge.versions`), so a re-run reports whether the files are the same.

Gene-set libraries (`*.txt`) are in the text format distributed by Enrichr and carry the names of the Enrichr libraries (Kuleshov et al. 2016,
https://maayanlab.cloud/Enrichr/#libraries).

| File | Source | SHA-256 (16) | Used in the case study |
|---|---|---|---|
| `Allen_Brain_Atlas_10x_scRNA_2021.txt` | Enrichr library Allen_Brain_Atlas_10x_scRNA_2021 | `6bedb4ae8544b616` |  |
| `Azimuth_2023.txt` | Enrichr library Azimuth_2023 | `03861dab6b594934` | yes |
| `CORUM.txt` | Enrichr library CORUM | `b16c8cf235f5fc52` | yes |
| `CellMarker_2024.txt` | Enrichr library CellMarker_2024 | `3dc1012889215a9b` | yes |
| `Chromosome_Location.txt` | Enrichr library Chromosome_Location | `a349f2f9fca8c9a6` |  |
| `DGIdb_Drug_Targets_2024.txt` | Enrichr library DGIdb_Drug_Targets_2024 | `9ae8ecd4357fb267` | yes |
| `GO_Biological_Process_2026.txt` | Enrichr library GO_Biological_Process_2026 | `93de35589130a5f4` | yes |
| `GTEx_Tissues_V8_2023.txt` | Enrichr library GTEx_Tissues_V8_2023 | `865788d5bb00052f` |  |
| `GWAS_Catalog_2025.txt` | Enrichr library GWAS_Catalog_2025 | `f86fae0441dc696b` | yes |
| `Jensen_DISEASES_Curated_2025.txt` | Enrichr library Jensen_DISEASES_Curated_2025 | `f84dcc3ec0dc99bd` | yes |
| `KEGG_2026.txt` | Enrichr library KEGG_2026 | `435b074141ee535d` | yes |
| `LINCS_L1000_Chem_Pert_Consensus_Sigs.txt` | Enrichr library LINCS_L1000_Chem_Pert_Consensus_Sigs | `bf0cd48341a75ad7` |  |
| `MSigDB_Hallmark_2020.txt` | Enrichr library MSigDB_Hallmark_2020 | `4275592957a15876` | yes |
| `Reactome_Pathways_2024.txt` | Enrichr library Reactome_Pathways_2024 | `1a7c43cb503d9db2` | yes |
| `SynGO_2024.txt` | Enrichr library SynGO_2024 | `da43d55419db5c46` | yes |
| `TRRUST_Transcription_Factors_2019.txt` | Enrichr library TRRUST_Transcription_Factors_2019 | `e626ed4dad106d4f` | yes |
| `miRTarBase_2017.txt` | Enrichr library miRTarBase_2017 | `f098b91770c1fdfb` | yes |
| `hierarchies/ReactomePathways.txt` | Reactome pathway list (reactome.org/download-data) | `b8103a50d625ffb6` |  |
| `hierarchies/ReactomePathwaysRelation.txt` | Reactome pathway hierarchy (reactome.org/download-data) | `aa3609ee85244289` |  |
| `hierarchies/go-basic.obo` | Gene Ontology, go-basic.obo (current.geneontology.org) | `b08d45b268b8c24c` |  |
| `hierarchies/kegg_br08901.json` | KEGG BRITE br08901, pathway hierarchy (KEGG) | `fe0723cc9b7562f0` |  |
| `ligand_receptor/complex_input.csv` | CellPhoneDB database (ventolab/cellphonedb-data) | `c761b75f5438d5b2` | yes |
| `ligand_receptor/gene_input.csv` | CellPhoneDB database (ventolab/cellphonedb-data) | `538fff62a77d9077` | yes |
| `ligand_receptor/interaction_input.csv` | CellPhoneDB database (ventolab/cellphonedb-data) | `3cf0ceace45dcb42` | yes |
| `ligand_receptor/omnipath_consensus_LR_human.csv` | OmniPath consensus ligand-receptor resource, via LIANA v2.1.2 | `d1c01782f6d640df` | yes |
| `ligand_receptor/protein_input.csv` | CellPhoneDB database (ventolab/cellphonedb-data) | `322f277963ca2fc8` | yes |
| `negative_knowledge/apoptosis_human.gmt` | see README_resources.md | `f7496ec4973cd57e` |  |
| `negative_knowledge/cell_cycle_human.gmt` | see README_resources.md | `17fdf538e5cd6919` |  |
| `negative_knowledge/gender_human.gmt` | see README_resources.md | `9634c225ba66ca52` |  |
| `negative_knowledge/mitochondrial_genes_human.gmt` | see README_resources.md | `8a4b4dcb285cb78c` |  |
| `negative_knowledge/ribosomal_genes_human.gmt` | see README_resources.md | `671cfd85037ec0fd` |  |
| `ontologies/cl.obo` | Cell Ontology (release 2026-11-13) | `f6c5911182da8226` |  |
| `ontologies/hp.obo` | Human Phenotype Ontology (release 2026-09-01) | `93dace952fcb3ec4` |  |
| `ppi/hetionet_v1_PPI_human_symbols.tsv` | Hetionet v1.0, Gene-interacts-Gene | `ac239bb9cd988526` |  |
| `signatures/emt_human.gmt` | EMT signature (pegasuspy 1.10.2) | `170c961e4787909f` |  |
| `signatures/h.all.v7.5.1.symbols.gmt` | MSigDB Hallmark v7.5.1 | `de0fdee38af2611a` |  |
| `tf_regulons/dorothea_hs_signed.csv` | DoRothEA human regulons, signed (confidence A-E; A-C used) | `ef37c241e02bbcb0` | yes |

See `README_resources.md` for further notes on the resources (downloaded 2026-11-30 unless stated).
