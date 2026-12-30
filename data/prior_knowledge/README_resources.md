# Prior-knowledge resources (complement to Enrichr GMTs)
Downloaded 2026-11-30. Human gene symbols unless noted.

## ligand_receptor/
- omnipath_consensus_LR_human.csv: 4,620 ligand–receptor pairs (OmniPath consensus, from the LIANA package, v2.1.2)
- interaction_input.csv, gene_input.csv, complex_input.csv, protein_input.csv: CellPhoneDB database (ventolab/cellphonedb-data, master); includes multi-subunit complexes

## tf_regulons/
- dorothea_hs_signed.csv: DoRothEA TF→target, 454,504 edges
  - confidence A–E (A = highest; use A–C for the lens: 13,223 edges)
  - mor = mode of regulation (+1 activation, −1 repression)

## ontologies/
- cl.obo: Cell Ontology (release 2026-11-13), with the hierarchy (is_a / part_of)
- hp.obo: Human Phenotype Ontology (release 2026-09-01)

## negative_knowledge/  (genes to EXCLUDE or regress out; from pegasuspy 1.10.2)
- cell_cycle_human.gmt: G1/S (43), G2/M (55) — Tirosh et al.
- mitochondrial_genes_human.gmt: mito genes, mito-ribosomal genes, mito non-coding genes
- ribosomal_genes_human.gmt: ribosomal genes, ribosomal-like genes
- gender_human.gmt: female score (3), male score (9) genes
- apoptosis_human.gmt: 87 genes

## signatures/
- h.all.v7.5.1.symbols.gmt: MSigDB Hallmark v7.5.1
- emt_human.gmt: EMT signature

## ppi/
- hetionet_v1_PPI_human_symbols.tsv: human PPI graph (Hetionet v1.0, Gene–interacts–Gene), 147,164 undirected edges, 15,165 genes (15,139 in the largest connected component). Columns: gene_a, gene_b, entrez_a, entrez_b
  - Sources: HI-II-14, Menche 2015 interactome and others (2017). No confidence scores.
  - Some symbols are outdated (e.g. ADRBK1 = GRK2): map via the Entrez IDs.
  - Strong study bias (APP has 1,906 neighbours): use degree-normalised propagation.

## NOT included (no access from the build environment). Download manually:
- STRING PPI (scored edges): https://string-db.org/cgi/download → 9606.protein.links.detailed.v12.0.txt.gz + 9606.protein.info.v12.0.txt.gz
- Open Targets associations (scored): https://platform.opentargets.org/downloads → "associationByOverallDirect"
- GO hierarchy (DAG): https://current.geneontology.org/ontology/go-basic.obo
- MONDO disease ontology: https://purl.obolibrary.org/obo/mondo.obo
- CollecTRI (successor of DoRothEA): via `decoupler.op.collectri()` in Python (needs omnipathdb.org)
- Dissociation-stress genes (van den Brink 2017), DAM signature (Keren-Shaul 2017): from the papers' supplementary tables
