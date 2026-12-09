"""
main.py — Customizable starting point for MultiDimensionalAnalyzer
==================================================================
Edit the configuration below and run this file to perform your own analysis.

For a full showcase of every feature and parameter, see mda_examples.py:
    python mda_examples.py
"""

from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer
from Dendrogram import Dendrogram
from comprehensive_dataset_analysis import run_comprehensive_analysis

# ── 1. Data source ────────────────────────────────────────────────────────────
# Path to your CSV file. The first column must contain entity names;
# all remaining columns should be numeric features.
CSV_FILE = "patch_16.7.1_champStats.csv"

# ── 2. Category definitions ───────────────────────────────────────────────────
# Controls how CSV columns are grouped into named categories for analysis.
# Leave as None to let the analyzer auto-detect categories.
#
# Supported selector types per category value:
#   int           → single column by 0-based index            e.g.  5
#   str           → single column by CSV header name          e.g.  'Armor'
#   (start, end)  → range of columns [start, end)             e.g.  (5, 7)
#   (start, end, step) → stepped range                        e.g.  (0, 18, 2)
#   range(...)    → Python range object                       e.g.  range(0, 10, 2)
#   list          → mix any of the above freely               e.g.  ['HP', 0, (5, 7)]
#
# Example — grouping by stat theme:
#   category_definitions = {
#       'Tankiness': ['HP', 'Armor', 'Spell Block'],
#       'Mobility':  'Move Speed',
#       'Offense':   ['Attack Damage', 'Attack Speed', 'Attack Range'],
#       'Scaling':   (1, 18, 2),   # all per-level columns (odd indices)
#   }
# --- (A) Classic (start, end) tuple pairs — existing behaviour ---
category_definitions_classic = {
    'HP':           [(0, 2), (10, 12)],   # HP + HP Per Level, HP Regen + HP Regen Per Level
    'MP':           [(2, 4), (12, 14)],   # MP + MP Per Level, MP Regen + MP Regen Per Level
    'Move Speed':   (4, 5),               # Move Speed
    'Armor':        (5, 7),               # Armor + Armour Per Level
    'Spell Block':  (7, 9),               # Spell Block + Spell Block Per Level
    'Attack Range': (9, 10),              # Attack Range
    'Attack':       (14, 18),             # Attack Damage, Attack Damage Per Level, Attack Speed, Attack Speed Per Level
}

# --- (B) Single int — column by position ---
category_definitions_by_position = {
    'HP Base':          0,    # feature at index 0  → "HP"
    'MP Base':          2,    # feature at index 2  → "MP"
    'Move Speed':       4,
    'Base Armor':       5,
    'Base Spell Block': 7,
    'Attack Range':     9,
    'Base Attack Dmg':  14,
    'Attack Speed':     16,
}

# --- (C) CSV header name strings ---
category_definitions_by_name = {
    'Tankiness':     ['HP', 'Armor', 'Spell Block'],
    'Mobility':      'Move Speed',           # single string also works
    'Offense':       ['Attack Damage', 'Attack Speed', 'Attack Range'],
    'Scaling':       ['HP Per Level', 'Armor Per Level',
                      'Attack Damage Per Level', 'Attack Speed Per Level'],
    'Sustain':       ['HP Regen', 'HP Regen Per Level',
                      'MP Regen', 'MP Regen Per Level'],
}

# --- (D) range() objects ---
category_definitions_by_range = {
    'Base Stats':        range(0, 10, 2),    # every-other index: 0,2,4,6,8  (step tuple equivalent)
    'Per-Level Stats':   range(1, 18, 2),    # 1,3,5,7,9,11,13,15,17
}

# --- (E) Step tuples — (start, end, step) — any-size tuple ---
category_definitions_step_tuples = {
    'Even-indexed':  (0, 18, 2),   # 0,2,4,...,16  — base values
    'Odd-indexed':   (1, 18, 2),   # 1,3,5,...,17  — per-level values
}

# --- (F) Mixed lists — combine int, str, range, and tuple freely ---
category_definitions_mixed = {
    # HP-related columns: base HP by name + HP regen by position + HP/level by name
    'HP Group':      ['HP', 10, 'HP Per Level', 'HP Regen Per Level'],

    # Armor + Spell Block via range tuple, then Attack Range by header
    'Defensive':     [(5, 9), 'Attack Range'],

    # Attack columns: step-tuple for base attack + per-level, plus Attack Range by int
    'Offensive':     [(14, 18, 1), 9],      # (14,18,1) == range(14,18), plus index 9

    # Mobility: single string + single int (same column, deduplication test)
    'Movement':      ['Move Speed', 4],     # 'Move Speed' and index 4 are the same → deduplicated
}

category_definitions = category_definitions_by_name   # ← replace with a dict or leave as None for auto-detect

# ── 3. Normalization ──────────────────────────────────────────────────────────
# Method used to normalize feature values before analysis.
# Options:
#   'minmax_positive' → scales each feature to [0, 1]  (recommended)
#   'minmax'          → scales to [-1, 1]
#   'zscore'          → standardizes to mean=0, std=1
NORMALIZATION_METHOD = 'minmax_positive'

# ── 4. Auto-detect settings (only used when category_definitions is None) ─────
# Number of categories to automatically discover from the data.
# Increase for finer-grained groupings; decrease for broader ones.
NUM_AUTO_CATEGORIES = 8

# ── 5. Similarity / comparison settings ──────────────────────────────────────
# Distance metric for similarity calculations.
# Common options: 'euclidean', 'cosine', 'manhattan'
METRIC = 'manhattan'

# Number of nearest neighbours to show in similarity queries.
TOP_N = 15

# ── 6. Clustering settings ────────────────────────────────────────────────────
# Number of top-level clusters for the dendrogram and sub-cluster analysis.
# Set to None to have the elbow heuristic choose automatically.
N_CLUSTERS = None

# ── 7. Sub-cluster settings ───────────────────────────────────────────────────
# depth: total hierarchy levels.
#   1 → top-level clusters only (no sub-clustering)
#   2 → top level + one sub-level  (default)
#   3 → top level + two sub-levels
#   4 → top level + three sub-levels
DEPTH = 5

# n_subclusters: fixed number of children at every sub-level.
# Set to None to auto-detect per node using the elbow heuristic.
#   e.g. 3 → every cluster is split into exactly 3 sub-clusters
N_SUBCLUSTERS = None

# max_subclusters_per_level: hard cap on children per node at each sub-level.
#   int    → e.g. 3 means at most 3 sub-clusters per parent
#   'auto' → sqrt-based heuristic cap (explicit but equivalent to None)
#   None   → uncapped (elbow heuristic decides freely)
MAX_SUBCLUSTERS_PER_LEVEL = None

# ── 8. Output file names ──────────────────────────────────────────────────────
DENDROGRAM_SAVE_NAME = "dendrogram_output"      # saved as a PNG/SVG beside the script
JSON_RESULTS_NAME    = "results_output.json"    # exported cluster + analysis data
DENDROGRAM_TITLE     = "Multi-Dimensional Analyzer — Dendrogram"


# ═════════════════════════════════════════════════════════════════════════════
# Analysis — edit below this line only if you need custom behaviour
# ═════════════════════════════════════════════════════════════════════════════

def run_analysis() -> None:
    # ── Load & prepare data ───────────────────────────────────────────────────
    az = MultiDimensionalAnalyzer(category_definitions)
    az.load_data_from_csv(CSV_FILE)

    if category_definitions is None:
        # Auto-detect categories when no definitions are provided
        az.auto_detect_categories(num_categories=NUM_AUTO_CATEGORIES)

    az.normalize_all_data(method=NORMALIZATION_METHOD)

    # ── Feature importance analysis ───────────────────────────────────────────
    results = az.feature_importance_analysis()

    # ── Dendrogram ────────────────────────────────────────────────────────────
    dg = Dendrogram(
        az, results,
        title=DENDROGRAM_TITLE,
        save_path_name=DENDROGRAM_SAVE_NAME,
        num_clusters=N_CLUSTERS,
    )
    dg.create_plot_dendrogram()

    # ── Hierarchical sub-cluster analysis ─────────────────────────────────────
    subcluster_tree = az.print_subclusters(
        n_clusters=N_CLUSTERS,
        n_subclusters=N_SUBCLUSTERS,
        max_subclusters_per_level=MAX_SUBCLUSTERS_PER_LEVEL,
        depth=DEPTH,
        metric=METRIC,
    )

    # ── Export results ────────────────────────────────────────────────────────
    results['subcluster_tree'] = subcluster_tree
    az.export_results(results, JSON_RESULTS_NAME)

    print(f"\n✓ Saved '{DENDROGRAM_SAVE_NAME}' and '{JSON_RESULTS_NAME}'")

    # ── Comprehensive analysis ─────────────────────────────────────────────────
    run_comprehensive_analysis(
        csv_file=CSV_FILE,
        category_definitions=category_definitions,
        n_clusters=N_CLUSTERS,
        subcluster_depth=DEPTH,
        metric=METRIC,
        norm_method=NORMALIZATION_METHOD,
        sample_pairs=TOP_N,
        n_subclusters=N_SUBCLUSTERS,
        max_subclusters_per_level=MAX_SUBCLUSTERS_PER_LEVEL,
        dendrogram_title=DENDROGRAM_TITLE,
        dendrogram_save_name=DENDROGRAM_SAVE_NAME,
    )


if __name__ == "__main__":
    run_analysis()