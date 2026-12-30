# SOPHIA

**An AI-in-the-loop platform for adaptive transcriptomic analysis guided by biomedical knowledge**

SOPHIA relates the cell populations of a single-cell RNA-seq dataset to prior biological knowledge. A language model
(Gemini) turns a research question into items of a knowledge base (pathways, Gene Ontology processes, disease and drug
gene sets, cell markers, transcription-factor regulons, ligand–receptor pairs). The domain expert reviews the proposal,
with the support of a data-driven screen, before anything is tested. Each item is then scored in every cell and compared
between populations by the AUROC, against a competitive null of expression-matched random gene sets. Further checks
show which findings depend on genes shared with other items and whether they hold within the individual donors. The
interpretation and discussion written by the model are checked against the results table, and every session is
recorded so that it can be re-run.

The package is called `kdash` in the code.

## Install and run (Windows PowerShell; Linux and macOS are analogous)

```powershell
python -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONPATH = "package"
venv\Scripts\python.exe -m uvicorn web.backend.main:app --port 8040
```

Open http://localhost:8040. The dataset and the knowledge files stay on your computer. The language-model steps need a
Gemini API key in the environment variable `GEMINI_API_KEY` (set it in the same PowerShell window before starting the
server: `$env:GEMINI_API_KEY = "..."`); without it, the keyword planner is used and the interpretation is written from a
template. The key is never written to exports.

## Knowledge files

The knowledge files are not included, because several sources restrict redistribution. `data/prior_knowledge/SOURCES.md`
lists every file with its source and its fingerprint (SHA-256), and `README_resources.md` gives further notes. Place the
files in `data/prior_knowledge/` (or point the application to another folder).

## Data

Datasets are read from `.h5ad` files (log-normalised expression, gene symbols as variable names) with `h5py`; AnnData and
Scanpy are not needed. `data/toy_AD_brain.h5ad` is a small synthetic dataset used by the tests.

## Case study (Kamath et al. 2022, human substantia nigra dopamine neurons)

`case_study/` holds the materials of the case study of the article:

* `prepare_h5ad.py`: converts the CZ CELLxGENE file "Human DA Neurons 10x scRNA-seq"
  (https://cellxgene.cziscience.com/collections/b0f0b447-ac37-45b0-b1bf-5c0b7d871120) from raw counts to
  log1p(CP10k) with gene symbols as variable names;
* `session.json`: the recorded session;
* `results/`: the exported results, review, robustness checks, interpretation, discussion and log.

To re-run the session and the robustness checks in one command (about 40 minutes, most of it the data-driven screen):

```powershell
venv\Scripts\python.exe rerun_case.py --session case_study\session.json --data path\to\kamath2022_DA_neurons_sophia.h5ad --out case_rerun.zip
```

The re-run reports whether the analysis and the final results table are identical to the recorded ones.

## Tests

```powershell
$env:PYTHONPATH = "package"
venv\Scripts\python.exe -m pytest -q tests
```

The tests use the toy dataset and need the knowledge files in `data/prior_knowledge/` (or `KDASH_KB` set to their
folder). The language-model steps are tested with scripted responses; no key is needed.

## Licence

MIT (see `LICENSE`). The knowledge resources keep their own licences.

## Citation

E. Papadaki, A.G. Vrahatis, SOPHIA: An AI-in-the-Loop Platform for Adaptive Transcriptomic Analysis Guided by
Biomedical Knowledge (submitted).

Developer notes from the stages of development are in `docs/DEVELOPMENT.md`.
