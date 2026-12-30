kdash export
exported: 2026-12-30T19:18:22+00:00
dataset: C:\kdash_new\kdash\data\uploads\kamath2022_DA_neurons_sophia.h5ad  (file sha f2af0b1454d61a66, content 027df863adc1d28c)
knowledge folder: C:\kdash_new\kdash\data\prior_knowledge  (19 files, sha in session.json)
label column: author_cell_type   seed: 0   run parameters: {"n_null": 1000, "contrast": null, "n_perm": 1000, "min_pct": 0.1, "min_present": 5, "label_col": "author_cell_type", "seed": 0}

results_gene_sets.csv   one row per item x label: AUROC (ranking and colour), effect, Wilcoxon p (reported,
                        not used to rank), competitive null p / z / BH-FDR within category, star, origin
results_ligand_receptor.csv   ligand-receptor pairs per sender x receiver (permutation p, BH-FDR)
data_suggests.csv       items found by screening the data (search-corrected FDR), if any are pending
review.json             the review: proposed items (plan), data-driven suggestions, pre- and post-review sets
results_removed_items.csv   scores of the proposed items the researcher removed (for the comparison)
figure_cells.csv.gz     per cell: stored embedding, label, score of the top starred items (for figures)
robustness_groups.csv   items with findings grouped by the correlation of their per-cell scores
robustness_shared_genes.csv   each finding of a group re-tested without the genes shared with the group
robustness_donors.csv   each finding: AUROC within each donor, same-direction count, sign test
interpretation.md       the assistant's interpretation and the checks against the table
discussion.md           paper-style discussion with PubMed references (if written)
session.json            everything needed to re-run the session in kdash (Provenance -> Re-run)
log.csv                 every step: time, actor (user / agent / replay), action, parameters, status