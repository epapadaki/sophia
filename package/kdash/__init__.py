"""kdash: AI-in-the-loop knowledge dashboard for scRNA-seq.

Each knowledge item (pathway, GO term, disease gene set, drug-target set, LR pair, TF regulon) is scored
SEPARATELY on the expression data and ranked by how strongly it changes AD vs Control per cell type, at donor
level, against expression-matched random gene sets. Items are never merged into one gene set.
"""
__version__ = "0.1.0"
