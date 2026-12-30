# kdash — AI-in-the-loop knowledge dashboard for scRNA-seq labels

Generic tool (any tissue, any disease): load an annotated .h5ad, choose the label column (cell types or clusters),
select knowledge items, and see for every item SEPARATELY in which labels it is most and least active.
Items are never merged into one gene set. Status: **stage 3** of the spec (gene-set libraries + null; ligand–receptor module; T1–T5).

## Run (Windows PowerShell)
```powershell
$py = "path\to\venv\Scripts\python.exe"
# put the data next to the code (or type the paths in the app):
#   kdash\data\toy_AD_brain.h5ad      kdash\data\prior_knowledge\  (the folder from prior_knowledge_app.zip)
& $py web/run.py                      # http://127.0.0.1:8040
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"; & $py -m pytest -q -s tests
```

## Stage 1: what is in the slice
* Load an .h5ad (path or upload) — read with h5py, no anndata/scanpy needed. Choose the label column
  (categorical .obs columns with 2–200 values; `gt_*` columns are hidden and never used).
* One library: CellMarker_2024 (searchable), plus custom pasted gene lists.
* Item score per cell: the scanpy `score_genes` algorithm (25 expression bins, 50 control genes per bin),
  reimplemented; seeds derived from (global seed, item id), so an item's result never depends on the other items.
* One-vs-rest per label (cells are the unit): mean score, effect = mean(label) − mean(rest), AUROC,
  Wilcoxon p (reported, never used to rank or colour).
* Competitive null: 1,000 random gene sets of the same size, matched by mean-expression bins → empirical p of the
  effect; BH-FDR within each category. `*` = null FDR < 0.05 and AUROC ≥ 0.6 (or ≤ 0.4, depletion).
  The score is linear in expression, so the 1,000 null effects are computed exactly from per-label sums
  (≈ 0.3 s per item).
* Summary matrix (items × labels, colour = AUROC, `*`), click a row → dot plot of member genes × labels
  (size = % expressing, colour = scaled mean, genes clustered) + violin of the item score per label + per-label
  table. PNG/SVG export of every figure, CSV of every table. Every action is logged (`/api/log`).

## Stage 2: all gene-set libraries
* 13 gene-set libraries load (KEGG_2026 is used when present): 20,783 items, by category — pathways (Reactome,
  Hallmark, KEGG), GO BP, disease (Jensen, GWAS), drug targets (DGIdb), cell markers (CellMarker, Azimuth), other
  (SynGO, CORUM, TRRUST, miRTarBase). Search by category; the Knowledge inventory shows items and coverage per library.
* Comparison: each label vs rest (default) or label A vs label B.
* Summary matrix grouped by category (bands), rows ordered by the data (largest |AUROC − 0.5|).
* `screen_items`: fast AUROC/effect for thousands of items (no null; 11,404 items in ≈ 2 s) — used by T5 and,
  later, by "data suggests"; the null is then run on the candidates.
* `python benchmarks/stage2.py` writes T1/T4/T5 CSVs to `benchmarks/results/`.

## Stage 3: ligand–receptor (LR) pairs
* 6,797 LR pairs: OmniPath consensus (3,886), CellPhoneDB (2,177; UniProt subunits mapped to genes, complexes
  allowed, orientation from the receptor flags) and 734 in both; 269 have all genes in the toy dataset.
  Searchable as category "Ligand–receptor pairs" (search by gene or pair name).
* For every sender label → receiver label: score = mean(ligand in sender) × mean(receptor in receiver);
  complexes use the lowest subunit. p from 1,000 permutations of the cell labels (the same permutations for
  every pair); BH-FDR over pairs × sender × receiver. Ring = FDR < 0.05 and both sides expressed in ≥ 10 % of cells
  (CellPhoneDB's default; the spec only asks for FDR).
* Dot plot LR pairs × sender→receiver (colour = score, or scaled per pair; size = % expressing), sender and
  receiver filters, table and CSV. 269 pairs × 49 label pairs with 1,000 permutations: ≈ 2 s.

## Stage 4: TF regulons (DoRothEA A–C)
- 271 TF regulons, confidence A, B, C only (`data/prior_knowledge/tf_regulons/dorothea_hs_signed.csv`), category `tf`.
- Signed activity: activated targets (mor > 0) are scored like a gene set; repressed targets (mor < 0) are scored the
  same way and subtracted; each part is weighted by its share of the targets.
- Same statistics as every other item (AUROC, effect, Wilcoxon, competitive null of 1,000 sets, BH within the TF
  category, same star rule). The random sets keep the number of activated and repressed targets and their expression bins.
- Views: a TF × label heatmap (activity z-scored across labels), TF rows in the summary matrix, and in the detail panel a
  dot plot of the targets (repressed ones marked “(−)”) and the violin.
- Toy check (test): SPI1 → Microglia (AUROC 0.92 *), SOX10 → Oligodendrocyte (AUROC 0.88 *).

Settings added (defaults unchanged, waiting for the professor's answer): minimum genes per item (5) and the LR
expression threshold (10 %). When only LR pairs are selected the page says why there is no matrix.
When an expression bin has too few genes for the random sets, neighbouring bins are added (only in very small gene panels).

## Stage 5: the assistant proposes a plan, you approve it (checkpoint)
- Card “2 · AI assistant”: write what you want to look at; the assistant proposes knowledge items with a reason each.
  Nothing is selected or run until you tick items and press **Approve … and run** (or add them to the selection).
- What the assistant sees: your sentence, the label names and cell counts, and the knowledge files through three
  read-only tools (`list_categories`, `search_items`, `get_item`). Never expression values, `gt_*` or `.uns`.
- Every proposed item is rebuilt from the knowledge files by its id (names and genes never come from the model);
  invented ids are dropped and listed in the plan notes. Plans are pydantic models (`kdash.agent.Plan`).
- With a free Gemini key (`GEMINI_API_KEY`, from Google AI Studio): Gemini uses the same tools through the REST API,
  no extra package. Model: `KDASH_GEMINI_MODEL`, else the first that answers of gemini-3.5-flash, gemini-3-flash-preview,
  gemini-3.1-flash-lite, gemini-2.5-flash. Free-tier rate limits (HTTP 429) are waited out (15 s, 30 s, …).
  Tested with a scripted fake server only.
- Without an API key: a deterministic keyword planner (rarer words weigh more; one marker set per label name, preferring
  the tissue shared by the labels). With `ANTHROPIC_API_KEY` set and `pip install anthropic`: Claude uses the same tools
  (model from `KDASH_MODEL`). The Claude path is tested with a scripted fake client only.
- The log records `agent · plan` and `user · approve_plan` (approved and rejected items).

## Stage 6: data suggests
- Card “Data suggests”: every usable gene set and TF regulon (≈ 9,200 items in the toy data) is scored in every label
  (fast AUROC); per label and category the 3 strongest enriched items (no near-duplicates, Jaccard < 0.5, none already
  selected) get the full competitive null (1,000 sets); the p-value from the null z is corrected with BH over the whole
  search (all screened items of that category in that label; the unscreened count as p = 1). Shown: AUROC ≥ 0.6 and
  search-corrected FDR < 0.05, best 1 per label and category (setting). About a minute on the toy data.
- Checkpoint: suggestions are added to the selection only when the user ticks and approves them. Their rows in the
  matrix carry ◆ (plan items ▲); the results table has an `origin` column (user / agent plan / data suggests).
- Checks (tests): shuffled labels → 0 suggestions out of 3,933 screened; microglia split by the planted state (built
  inside the test) → DAM suggestions include Alzheimer's disease sets and DAP12 signalling, homeostatic ones P2Y12
  (P2RY12) signalling; cell markers suggested for Microglia/Astrocyte/OPC match their labels.
- Small terms (5–10 genes) dominate the suggestions; this is the open question on the minimum term size (setting).

## Stage 7: interpretation + feedback (T6, T7)
- Card “4 · Interpretation” under the matrix: the assistant reads ONLY the results table (AUROC, effect, null FDR,
  star, origin per item × label), the goal and the user's feedback, and writes 1–3 sentences per label plus
  “plan vs data”. Without a key a fixed template writes it from the table.
- Every statement about an item must come with a claim (item, label, AUROC, star). Claims and every “AUROC x” in the
  text are checked against the table: wrong numbers are corrected and listed, significance without a star is
  listed, unknown items are dropped (“Checked against the table: n claims, k problems”).
- Feedback: agree / disagree / comment per label, or a general comment. It is logged (`user · feedback`) and given to
  the assistant the next time it plans or interprets. Next items it proposes go to the plan checkpoint.
- T6 (tests): the template interpretation is fully grounded (0 problems); a scripted Gemini answer with a wrong
  AUROC, a false star, an invented item and an unsupported “significant” has all five caught.
- T7: `python benchmarks/t7_agent.py` runs the spec's text (“I study microglia and neurons in Alzheimer's disease:
  inflammation, synapse loss and drug targets”) end to end — plan → approve → run → data suggests → interpret — with
  Gemini/Claude if a key is set, and reports whether microglia/DAM and synapse items came from the plan or from
  “data suggests” (`benchmarks/results/T7_*`). Keyword planner: microglia/DAM 10 plan items (5 starred), synapse
  3 plan items (1 starred) + 4 from data suggests (e.g. Synapse Pruning).

## Stage 8: provenance and re-run
- Card “5 · Provenance”: **Export session (JSON)** saves one file with the dataset (path, file sha, content sha of
  matrix + genes + cells + obs, the same for .h5ad and its .npz copy), every knowledge file's sha, the seed, the label
  column, the whole log (timestamp, actor, the user's text, the agent's full plan, approvals and rejections, the
  user's edits, parameters, failed steps with their error), the selection with its origin, feedback,
  interpretation and the results tables. A **Session log** table shows the same steps on the page.
- **Re-run** takes such a file, loads the data and knowledge files (those loaded on the page if present, else the
  recorded paths), refuses a dataset whose content differs, reports knowledge files that differ, repeats every
  successful step in order (actor “replay”), and compares the fingerprint of every analysis run and the final table
  with the recorded ones: “Re-run done: identical results”. Language-model answers (plan, interpretation) are put
  back from the file, not asked again; discovery and the template interpretation are recomputed (deterministic).
- Code: `kdash.provenance.export_session / save_session / replay`.
- Tests: a session with plan, edits, a failed step, two runs, data suggests, feedback and interpretation re-runs
  identically (seed 7); a changed dataset is refused; a Gemini interpretation is restored without any request.

## Stage 9: polish, exports, UMAP
- Sections numbered in the order of work (1 Data · 2 Plan · 3 Data suggests · 4 Select by hand · 5 Results ·
  6 Interpretation · 7 Provenance and export) with a sticky section bar.
- Stored embedding: the 2-D embeddings in `.obsm` are listed (UMAP first, then t-SNE, others, PCA last) and drawn
  coloured by label; each item panel adds the item's score per cell on the same embedding. Nothing is recomputed;
  a file without an embedding gets a note instead of a plot. Above 50,000 cells a fixed random subset is drawn.
- Exports: every figure has PNG / SVG; results, dot plot and ligand–receptor tables have CSV; **Download everything
  (zip)** holds results (gene sets, ligand–receptor), skipped items, pending suggestions, the interpretation as
  Markdown, the step log as CSV, the session file and a README.

## Chat front door (professor's request after stage 9)
- The page opens with a chat (“Tell me what you are studying”), like ChatGPT. You describe your topic; the assistant
  asks short questions (label column, which cells and which biology matter), then states its conclusion and proposes
  items as a checkpoint card in the chat (nothing runs before **Approve … and run**). After the run it explains the
  results in the chat and offers next steps (data suggests, detailed interpretation), and the conversation goes on.
- No forms needed: **Use the example dataset** or the paperclip (attach an .h5ad) load the data; the knowledge files
  load automatically. The old forms are under “Manual controls”; results, interpretation and provenance stay below.
- The assistant sees the conversation, the dataset's size, label-column names with their values and counts (never
  gt_* or expression values), the knowledge base through read-only tools, and after a run the results table. It may
  set the label column (logged as an agent step); it cannot run anything or select items.
- Without a key a fixed script asks the same questions (dataset → label column → topic) and uses the keyword planner.
- Every chat turn is logged (`user · chat`); export and re-run keep the conversation (the model is not asked again).

## Three tabs (professor's structure)
1. **Assistant** (`/`): the chat only. It asks what you research, the label column and what matters, then states
   its conclusion and ticks items for you; the chat links to the next tab instead of showing a table.
2. **Browse knowledge** (`/browse`): all 27,851 items as a tree (kind › source › group › item), with the
   assistant's picks ticked and marked ▲, "data suggests" marked ◆ (button "Look at the data"), counts per branch,
   search, filters (All / Assistant / Data / Ticked, only items in my data) and the settings. Human in the loop:
   untick, add your own, then **Score** — logged as `user · review_selection` with what was approved, rejected,
   accepted from the data and added by hand.
3. **Results** (`/results`): embedding, summary matrix, TF heatmap, ligand–receptor, item panels, interpretation +
   feedback, provenance and export. The chat comments on new results in the background.
The old single page stays at `/classic` ("All on one page").

## Official hierarchies (Browse tab)
Files in `data/prior_knowledge/hierarchies/` (downloaded by the user): `kegg_br08901.json` (KEGG BRITE br08901),
`ReactomePathways.txt` + `ReactomePathwaysRelation.txt` (Reactome, human), `go-basic.obo` (Gene Ontology,
data-version 2026-07-26). Placement: KEGG 348/352 maps (class › subclass); Reactome 2,039/2,105 (top-level ›
sub-pathway); GO BP 5,914/5,954 (level 1 › level 2, is_a + part_of, “regulation of X” with X, specific branches
preferred to “cellular process”/“biological regulation”); SynGO 117/134. The rest: “Not in the official hierarchy”, A–Z.

## Tests (toy dataset; ground truth used only inside tests)
| Test | Result |
|---|---|
| T2: planted DAM_up list | highest AUROC in Microglia (0.835, `*`, null p = 0.001) |
| T3: CellMarker items, fixed rule (one `<type> Brain Human` term per type; InN: `GABAergic Neuron Brain Mouse`) | 7 / 7 correct (AUROC 0.89–1.00, all `*`) |
| T1: all libraries load, coverage per library | 13 libraries; GO covers 84% of the dataset genes, Hallmark 28% (table in the app and CSV) |
| T4: 50 random GO terms (seed 0) | 0 of 350 item × label cells starred (spec: < 5%) |
| T5: microglia only, DAM vs homeostatic (label built inside the test), all 11,404 GO/pathway/disease items | best process-matching item at rank 1 (GWAS family history of AD); 6 of the top 20 match the named processes (AD, DAP12 signalling, apoptotic cell clearance, myeloid cell activation); all starred |

## Layout
```
package/kdash/  io.py (h5ad/npz reader) · knowledge.py (GMT libraries → items) · lr.py (LR pairs) · scoring.py (score_genes,
                matched random gene sets) · stats.py (one-vs-rest / A vs B, AUROC, Wilcoxon, null, BH) · session.py
web/            run.py · backend/ (Starlette API, figures as Plotly.js JSON) · frontend/ (Jinja + Alpine + Plotly.js)
tests/          T1–T5, LR module (planted toy pair, complexes, missing genes), reproducibility, web over HTTP
```
Deviations from the spec (agreed): web app instead of Streamlit; no scanpy/anndata (blocked on the target machine),
the `score_genes` algorithm is reimplemented; AUROC is computed from ranks (no scikit-learn needed).

## Genes behind the results

For every item × label the results table now has two more columns:

* `genes` – the genes of the item that are in the dataset (`(−)` = a target the TF represses).
* `drivers` – the 5 genes that move the item score most in that label: mean expression in the label minus the mean
  in the other cells (or in label B for A vs B), times the gene's sign. Positive genes are listed when AUROC ≥ 0.5,
  negative ones when AUROC < 0.5. The item score is a weighted sum of these shifts, so they are an exact
  decomposition of its mean difference, not a separate test.

They are shown in the Results tab ("Genes behind the results"), in the hover of the summary matrix, in the item panel,
in the CSV, in the Browse reasons of "data suggests" items, and they are given to the interpreting assistant, which
may name only those genes.

## Validation: before / after the human review

Results › "Validation" opens a window with the AI's proposal on the left (before) and the selection you scored on
the right (after). "Before" is the assistant's plan plus any "data suggests" items, as they were when you reviewed them
in Browse knowledge; "after" is what you ticked. The run that scores your selection also scores the proposed items you
removed (`Session.review_extra`, not shown in the main results), so both sides come from the same statistics and differ
only by your choices. Each side shows: items, items with a star, % with a star, strength (mean over items of the
largest |AUROC − 0.5|), starred items per label and per category, the AUROC matrix (✕ = removed by you, + = added by
you) and the list of items with their best result. The logic is in `package/kdash/validation.py`.

## Discussion with PubMed references

Results › Interpretation › "Write discussion" writes 4–5 paragraphs like the Discussion of a paper
(`package/kdash/discussion.py`):

1. For the strongest starred findings, PubMed queries are built from the item's name, its driver genes and the disease
   of your topic (relaxed step by step when nothing is found), and sent to NCBI E-utilities (free; internet needed).
   Optional: `NCBI_API_KEY` (faster) and `NCBI_EMAIL` environment variables.
2. With Gemini (or Claude) the model reads the abstracts, may run up to 3 searches of its own, and writes the text
   citing papers only as PMIDs. Without a key a fixed template writes a shorter discussion.
3. The code numbers the citations and builds the reference list from PubMed's records (title, authors, journal, year,
   DOI, PMID): the model cannot invent a reference. A cited PMID that was not retrieved is removed and reported; every
   "AUROC = x" in the text is checked against the table. The model reads abstracts only: check each citation.

The discussion is in the session file and the export bundle (`discussion.md`); a replay restores it without asking
PubMed or the model again.

## Robustness of the findings (shared signal, donors)
Results → **Robustness checks** runs two checks on the findings of the last run (each label vs the rest).
They are logged as the session action `robustness`, exported and repeated by Re-run; they never change the
results table.

* **Shared signal** (`kdash/shared.py`): items with a finding are linked when the Spearman correlation of their
  per-cell scores is ≥ 0.5; for every finding of an item in a group, the genes shared with the other items of the
  group are removed and the rest is scored and tested again (same AUROC and competitive null, BH over the
  re-tests). "Persists" = still a finding, same side of 0.5. The correlation of each score with the number of
  detected genes per cell is also reported.
* **Donors** (`kdash/donors.py`, optional, choose the donor column): the AUROC of every finding within each donor
  with ≥ 20 cells in the label and in the rest; number of donors with the same direction and a two-sided sign
  test (the donor is the unit).

Export: `robustness_groups.csv`, `robustness_shared_genes.csv`, `robustness_donors.csv`.
The same checks run from the command line on an exported results table:

```powershell
python check_findings.py --data data\uploads\my.h5ad --label author_cell_type --donor donor_id --results results_gene_sets.csv --out check_out
```
