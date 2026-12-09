from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer
from Dendrogram import Dendrogram

CSV_FILE = "patch_16.7.1_champStats.csv"

# ── shared champion names used across examples ────────────────────────────────
CHAMP_A       = 'Aatrox'
CHAMP_B       = "Rek'Sai"
CHAMP_C       = 'Mordekaiser'
CHAMP_D       = 'Ahri'
GROUP_A       = [CHAMP_A, CHAMP_D]       # used as "group A" in group-vs-group
GROUP_B       = [CHAMP_B, CHAMP_C]       # used as "group B" in group-vs-group
METRIC        = 'euclidean'
TOP_N         = 5
TOP_N_GROUP   = 3

# ============================================================================
# Category definition showcase
# ============================================================================
#
# CSV feature columns (0-based, after the "Name" column):
#   0  HP                    9  Attack Range
#   1  HP Per Level         10  HP Regen
#   2  MP                   11  HP Regen Per Level
#   3  MP Per Level         12  MP Regen
#   4  Move Speed           13  MP Regen Per Level
#   5  Armor                14  Attack Damage
#   6  Armour Per Level     15  Attack Damage Per Level
#   7  Spell Block          16  Attack Speed
#   8  Spell Block Per Level 17  Attack Speed Per Level
#
# NEW selector types supported:
#   int          → single column by position
#   str          → single column by CSV header name
#   range(...)   → Python range object
#   (s, e)       → classic (start, end) range tuple  [existing]
#   (s, e, step) → range tuple with step             [NEW – any size tuple]
#   list of any  → mix the above freely              [NEW]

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


# ── helpers ───────────────────────────────────────────────────────────────────

def _run_comparisons(az: MultiDimensionalAnalyzer) -> None:
    """Print entity-to-entity, entity-to-group and group-to-group comparisons."""
    print(f"\n{'─' * 60}")
    print("Entity-to-entity comparisons")
    print(f"{'─' * 60}")
    az.print_similar_entities(CHAMP_A, top_n=TOP_N, metric=METRIC)
    az.print_similar_entities(CHAMP_B, top_n=TOP_N, metric=METRIC)
    az.print_similar_entities(CHAMP_C, top_n=TOP_N, metric=METRIC)
    az.print_compare_entities(CHAMP_A, CHAMP_B, top_n=TOP_N, metric=METRIC)
    az.print_compare_entities(CHAMP_A, CHAMP_C, top_n=TOP_N, metric=METRIC)
    az.print_compare_entities(CHAMP_B, CHAMP_C, top_n=TOP_N, metric=METRIC)

    print(f"\n{'─' * 60}")
    print("Entity-to-group comparisons")
    print(f"{'─' * 60}")
    az.print_compare_entity_to_group(CHAMP_A, GROUP_B, top_n=TOP_N_GROUP, metric=METRIC)
    az.print_compare_entity_to_group(CHAMP_B, GROUP_A, top_n=TOP_N_GROUP, metric=METRIC)
    az.print_compare_entity_to_group(CHAMP_C, GROUP_A, top_n=TOP_N_GROUP, metric=METRIC)

    print(f"\n{'─' * 60}")
    print("Group-to-group comparisons")
    print(f"{'─' * 60}")
    az.print_compare_group_to_group(GROUP_A, GROUP_B, top_n=TOP_N_GROUP, metric=METRIC)

    print(f"\n{'─' * 60}")
    print("Group profile")
    print(f"{'─' * 60}")
    az.print_group_data(GROUP_B, group_name="Rek-Morde", top_n=TOP_N, print_all_features=False)


def _finish(
    az: MultiDimensionalAnalyzer,
    results,
    title: str,
    save_name: str,
    json_name: str,
    n_clusters: int = 8,
    # ── sub-cluster options ───────────────────────────────────────────────────
    depth: int = 2,
    n_subclusters: int = None,
    max_subclusters_per_level=None,
) -> None:
    """
    Plot dendrogram, run hierarchical sub-cluster analysis, and export results.

    Sub-cluster parameters
    ----------------------
    depth                    : Total hierarchy levels (1 = top only, 2 = top + 1
                               sub-level, 3 = top + 2 sub-levels, …).
    n_subclusters            : Fixed child count at every sub-level, or None for auto.
    max_subclusters_per_level: int cap, 'auto', or None (see cluster_with_subclusters).
    """
    dg = Dendrogram(az, results, title=title, save_path_name=save_name,
                    num_clusters=n_clusters)
    dg.create_plot_dendrogram()

    # ── hierarchical sub-cluster analysis ────────────────────────────────────
    print(f"\n{'─' * 80}")
    depth_desc = (
        "top-level only" if depth == 1
        else f"{depth - 1} sub-level{'s' if depth - 1 > 1 else ''}"
    )
    mscpl_desc = (
        str(max_subclusters_per_level)
        if isinstance(max_subclusters_per_level, int)
        else ("auto" if max_subclusters_per_level == 'auto' else "uncapped auto")
    )
    print(f"SUB-CLUSTER ANALYSIS  (depth={depth} [{depth_desc}], "
          f"max_per_level={mscpl_desc})")
    print(f"{'─' * 80}")

    subcluster_tree = az.print_subclusters(
        n_clusters=n_clusters,
        n_subclusters=n_subclusters,
        max_subclusters_per_level=max_subclusters_per_level,
        depth=depth,
        metric=METRIC,
    )

    # Attach the sub-cluster tree to results so it is included in the JSON export
    results['subcluster_tree'] = subcluster_tree

    az.export_results(results, json_name)
    print(f"\n✓ Saved dendrogram '{save_name}' and '{json_name}'")


def _finish_with_subclusters(
    az: MultiDimensionalAnalyzer,
    results,
    title: str,
    save_name: str,
    json_name: str,
    n_clusters: int = 8,
    *,
    depth: int = 2,
    n_subclusters=None,
    max_subclusters_per_level=None,
    cluster_threshold=None,
    subcluster_threshold=None,
    metric: str = METRIC,
) -> None:
    """
    Run the full dendrogram + export flow, then append a hierarchical
    sub-cluster analysis on top.

    Parameters mirror :meth:`_finish` for the dendrogram side and
    :meth:`MultiDimensionalAnalyzer.print_subclusters` for the sub-cluster side.
    """
    # ── 1. Dendrogram + JSON export (existing flow) ───────────────────────────
    _finish(az, results, title=title, save_name=save_name,
            json_name=json_name, n_clusters=n_clusters)

    # ── 2. Hierarchical sub-cluster analysis ─────────────────────────────────
    depth_label = (
        "top-level only" if depth == 1
        else f"{depth - 1} sub-level{'s' if depth - 1 > 1 else ''}"
    )
    print(f"\n{'=' * 80}")
    print(f"SUB-CLUSTER ANALYSIS  (depth={depth} → {depth_label})")
    print(f"{'=' * 80}")

    az.print_subclusters(
        n_clusters=n_clusters,
        n_subclusters=n_subclusters,
        max_subclusters_per_level=max_subclusters_per_level,
        depth=depth,
        cluster_threshold=cluster_threshold,
        subcluster_threshold=subcluster_threshold,
        metric=metric,
    )


# ── example functions ─────────────────────────────────────────────────────────

def run_example_1() -> None:
    """Auto-inferred categories — no definitions provided (baseline behaviour)."""
    print("\n### EXAMPLE 1: Auto-inferred categories ###")
    print("  Categories are detected automatically after loading the CSV.")

    az = MultiDimensionalAnalyzer()
    az.load_data_from_csv(CSV_FILE)
    az.auto_detect_categories(num_categories=8)
    az.normalize_all_data(method='minmax_positive')
    results = az.feature_importance_analysis()
    _run_comparisons(az)
    _finish(az, results,
            title="Champion Dendrogram (auto-inferred categories)",
            save_name="dendrogram_ex1_auto",
            json_name="results_ex1_auto.json")


def run_example_2() -> None:
    """Classic (start, end) range tuple definitions — existing behaviour."""
    print("\n### EXAMPLE 2: Classic (start, end) range tuples ###")
    print("  Categories defined as (start, end) or [(start, end), ...] index pairs.")
    print(f"  Definitions used: {category_definitions_classic}")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    results = az.feature_importance_analysis()
    _run_comparisons(az)
    _finish(az, results,
            title="Champion Dendrogram (classic range tuples)",
            save_name="dendrogram_ex2_classic",
            json_name="results_ex2_classic.json")


def run_example_3() -> None:
    """Single integer column position per category — NEW selector type."""
    print("\n### EXAMPLE 3: Single integer column position ###")
    print("  Each category contains exactly one feature, addressed by its 0-based index.")
    print(f"  Definitions used: {category_definitions_by_position}")

    az = MultiDimensionalAnalyzer(category_definitions_by_position)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    results = az.feature_importance_analysis()
    _run_comparisons(az)
    _finish(az, results,
            title="Champion Dendrogram (column-position categories)",
            save_name="dendrogram_ex3_position",
            json_name="results_ex3_position.json")


def run_example_4() -> None:
    """CSV header name strings as selectors — NEW selector type."""
    print("\n### EXAMPLE 4: CSV header name strings ###")
    print("  Columns are selected by their exact header name from the CSV.")
    print(f"  Definitions used: {category_definitions_by_name}")

    az = MultiDimensionalAnalyzer(category_definitions_by_name)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    results = az.feature_importance_analysis()
    _run_comparisons(az)
    _finish(az, results,
            title="Champion Dendrogram (header-name categories)",
            save_name="dendrogram_ex4_names",
            json_name="results_ex4_names.json")


def run_example_5() -> None:
    """Python range() objects as selectors — NEW selector type."""
    print("\n### EXAMPLE 5: Python range() objects ###")
    print("  range(0, 10, 2) selects feature indices 0, 2, 4, 6, 8.")
    print(f"  Definitions used: {category_definitions_by_range}")

    az = MultiDimensionalAnalyzer(category_definitions_by_range)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    results = az.feature_importance_analysis()
    _run_comparisons(az)
    _finish(az, results,
            title="Champion Dendrogram (range() categories)",
            save_name="dendrogram_ex5_range",
            json_name="results_ex5_range.json")


def run_example_6() -> None:
    """Step tuples (start, end, step) — NEW any-size tuple support."""
    print("\n### EXAMPLE 6: Step tuples (start, end, step) ###")
    print("  (0, 18, 2) behaves like range(0, 18, 2) — selects every other feature.")
    print(f"  Definitions used: {category_definitions_step_tuples}")

    az = MultiDimensionalAnalyzer(category_definitions_step_tuples)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    results = az.feature_importance_analysis()
    _run_comparisons(az)
    _finish(az, results,
            title="Champion Dendrogram (step-tuple categories)",
            save_name="dendrogram_ex6_step",
            json_name="results_ex6_step.json")


def run_example_7() -> None:
    """Mixed lists: int + str + range + tuple freely combined — NEW."""
    print("\n### EXAMPLE 7: Mixed category definitions ###")
    print("  A single category can combine header names, index positions, and range specs.")
    print("  Duplicate indices within one category are automatically deduplicated.")
    print(f"  Definitions used: {category_definitions_mixed}")

    az = MultiDimensionalAnalyzer(category_definitions_mixed)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    results = az.feature_importance_analysis()
    _run_comparisons(az)
    _finish(az, results,
            title="Champion Dendrogram (mixed category definitions)",
            save_name="dendrogram_ex7_mixed",
            json_name="results_ex7_mixed.json")


def run_example_8() -> None:
    """Find tuples of 5 similar items — the entity plus its 4 nearest neighbours."""
    print("\n### EXAMPLE 8: 5-item similarity tuples ###")
    print("  For every champion we find the 4 most similar champions,")
    print("  producing a quintuple (entity + 4 neighbours).")
    print("  Duplicate tuples (same set of 5) are removed before printing.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')

    TUPLE_SIZE = 5          # 1 anchor + 4 neighbours
    NEIGHBOURS = TUPLE_SIZE - 1

    seen: set = set()
    quintuples = []

    all_entities = list(az.normalized_data.keys())

    for entity in all_entities:
        try:
            similar = az.find_similar_entities(entity, top_n=NEIGHBOURS, metric=METRIC)
        except ValueError:
            continue

        neighbours = [name for name, _ in similar]
        if len(neighbours) < NEIGHBOURS:
            continue   # not enough data to form a full tuple

        group = tuple(sorted([entity] + neighbours))
        if group in seen:
            continue
        seen.add(group)
        quintuples.append((entity, neighbours, [score for _, score in similar]))

    print(f"\n{'=' * 80}")
    print(f"5-ITEM SIMILARITY TUPLES  ({len(quintuples)} unique tuples found)")
    print(f"{'=' * 80}")
    for i, (anchor, neighbours, scores) in enumerate(quintuples, start=1):
        neighbour_str = ", ".join(
            f"{n} ({s:.4f})" for n, s in zip(neighbours, scores)
        )
        print(f"  {i:>4}. [{anchor}]  →  {neighbour_str}")

    print(f"\n✓ Total unique 5-item tuples: {len(quintuples)}")


def run_example_9() -> None:
    """Sub-clusters — both cluster count and sub-cluster count auto-detected."""
    print("\n### EXAMPLE 9: Sub-clusters — fully automatic ###")
    print("  Neither n_clusters nor n_subclusters is specified.")
    print("  The elbow heuristic independently determines both levels.\n")

    az = MultiDimensionalAnalyzer(category_definitions_by_name)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    az.print_subclusters(metric=METRIC)


def run_example_10() -> None:
    """Sub-clusters — fixed top-level clusters, auto-detected sub-clusters."""
    print("\n### EXAMPLE 10: Sub-clusters — stated clusters, auto sub-clusters ###")
    print(f"  n_clusters=6 is fixed; sub-cluster count is auto-detected per cluster.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    az.print_subclusters(n_clusters=6, metric=METRIC)


def run_example_11() -> None:
    """Sub-clusters — auto-detected clusters, fixed sub-cluster count."""
    print("\n### EXAMPLE 11: Sub-clusters — auto clusters, stated sub-clusters ###")
    print(f"  n_subclusters=3 is fixed for every cluster; top-level k is auto-detected.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    az.print_subclusters(n_subclusters=3, metric=METRIC)


def run_example_12() -> None:
    """Sub-clusters — both cluster and sub-cluster count stated explicitly."""
    print("\n### EXAMPLE 12: Sub-clusters — both counts stated ###")
    print(f"  n_clusters=5, n_subclusters=2 — fully manual configuration.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    az.print_subclusters(n_clusters=5, n_subclusters=2, metric=METRIC)


def run_example_13() -> None:
    """Sub-clusters — threshold-driven auto-detection at both levels."""
    print("\n### EXAMPLE 13: Sub-clusters — custom thresholds ###")
    print("  cluster_threshold=0.6 controls where the top-level tree is cut.")
    print("  subcluster_threshold=0.3 controls where each sub-tree is cut.")
    print("  Lower thresholds produce more (finer) groups.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    az.print_subclusters(
        cluster_threshold=0.6,
        subcluster_threshold=0.3,
        metric=METRIC,
    )


# ── depth / max_subclusters_per_level examples (14–23) ───────────────────────

def run_example_14() -> None:
    """depth=1 — top-level clusters only, no sub-clustering at all."""
    print("\n### EXAMPLE 14: depth=1 — top-level clusters only ###")
    print("  The analysis stops after forming top-level clusters.")
    print("  No sub-clustering is performed regardless of other parameters.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    result = az.print_subclusters(
        n_clusters=6,
        depth=1,        # <-- top-level only; subclusters dicts will be empty
        metric=METRIC,
    )

    for cid, node in result.items():
        assert node['subclusters'] == {}, \
            f"Expected no subclusters for depth=1, got some in cluster {cid}"
    print("\n✓ Confirmed: no sub-clusters produced at depth=1")


def run_example_15() -> None:
    """depth=2 (default), auto k — standard one sub-level behaviour."""
    print("\n### EXAMPLE 15: depth=2, auto k (default) ###")
    print("  depth=2 is the default: top-level clusters + one layer of sub-clusters.")
    print("  Both k values are auto-detected via the elbow heuristic.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    az.print_subclusters(
        depth=2,        # default — explicit here for clarity
        metric=METRIC,
    )


def run_example_16() -> None:
    """depth=2, max_subclusters_per_level=3 — hard integer cap per node."""
    print("\n### EXAMPLE 16: depth=2, max_subclusters_per_level=3 ###")
    print("  At most 3 sub-clusters are produced per top-level cluster,")
    print("  regardless of what the elbow heuristic would suggest.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    az.print_subclusters(
        n_clusters=6,
        depth=2,
        max_subclusters_per_level=3,    # <-- integer cap
        metric=METRIC,
    )


def run_example_17() -> None:
    """depth=2, max_subclusters_per_level='auto' — explicit sqrt heuristic cap."""
    print("\n### EXAMPLE 17: depth=2, max_subclusters_per_level='auto' ###")
    print("  'auto' makes the sqrt-based heuristic cap explicit in the output.")
    print("  Functionally equivalent to None but documents intent clearly.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    az.print_subclusters(
        n_clusters=6,
        depth=2,
        max_subclusters_per_level='auto',   # <-- explicit 'auto'
        metric=METRIC,
    )


def run_example_18() -> None:
    """depth=3, auto k — two layers of sub-clusters, all k auto-detected."""
    print("\n### EXAMPLE 18: depth=3 — two sub-levels, auto k ###")
    print("  depth=3 adds a second sub-clustering layer.")
    print("  k is auto-detected independently at each node and each level.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    az.print_subclusters(
        n_clusters=6,
        depth=3,        # top + sub-level 1 + sub-level 2
        metric=METRIC,
    )


def run_example_19() -> None:
    """depth=3, max_subclusters_per_level=2 — binary-like hierarchy."""
    print("\n### EXAMPLE 19: depth=3, max_subclusters_per_level=2 (binary splits) ###")
    print("  Every node at every sub-level splits into at most 2 children,")
    print("  producing a compact binary-like tree.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    az.print_subclusters(
        n_clusters=6,
        depth=3,
        max_subclusters_per_level=2,    # <-- binary splits
        metric=METRIC,
    )


def run_example_20() -> None:
    """depth=3, fixed n_subclusters=3 at every level."""
    print("\n### EXAMPLE 20: depth=3, n_subclusters=3 (fixed k at every sub-level) ###")
    print("  Exactly 3 children are requested at every node at every sub-level.")
    print("  Nodes too small to split 3-ways are clamped automatically.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    az.print_subclusters(
        n_clusters=6,
        n_subclusters=3,    # <-- fixed k at every sub-level
        depth=3,
        metric=METRIC,
    )


def run_example_21() -> None:
    """depth=3, n_subclusters=4 but cap=3 — cap overrides the fixed k."""
    print("\n### EXAMPLE 21: depth=3, n_subclusters=4 but max_subclusters_per_level=3 ###")
    print("  When both are set, effective k = min(n_subclusters, max_subclusters_per_level).")
    print("  Here n_subclusters=4 but cap=3, so at most 3 children are produced.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    az.print_subclusters(
        n_clusters=6,
        n_subclusters=4,                # requested k
        max_subclusters_per_level=3,    # effective cap wins → k=3
        depth=3,
        metric=METRIC,
    )


def run_example_22() -> None:
    """depth=4, capped at 2 — three sub-levels, binary splits."""
    print("\n### EXAMPLE 22: depth=4 — three sub-levels, max_subclusters_per_level=2 ###")
    print("  depth=4 goes three layers deep below the top level.")
    print("  The cap of 2 keeps the tree readable; small nodes stop recursing early.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    az.print_subclusters(
        n_clusters=4,
        depth=4,                        # top + 3 sub-levels
        max_subclusters_per_level=2,
        metric=METRIC,
    )


def run_example_23() -> None:
    """depth=3, programmatic traversal of the returned nested dict."""
    print("\n### EXAMPLE 23: depth=3 — programmatic access to the result dict ###")
    print("  cluster_with_subclusters returns a nested dict.")
    print("  This example shows how to traverse all three levels in code.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    result = az.cluster_with_subclusters(
        n_clusters=6,
        depth=3,
        max_subclusters_per_level=3,
        metric=METRIC,
    )

    print("\nProgrammatic traversal of the result dict:")
    for cid, cluster_node in sorted(result.items()):
        members = cluster_node['members']
        print(f"\nCluster {cid}  ({len(members)} members): {', '.join(members)}")
        for sid, sub_node in sorted(cluster_node['subclusters'].items()):
            sub_members = sub_node['members']
            print(f"  Sub-cluster {cid}.{sid}  ({len(sub_members)} members): {', '.join(sub_members)}")
            for ssid, subsub_node in sorted(sub_node['subclusters'].items()):
                ssub_members = subsub_node['members']
                print(f"    Sub-sub-cluster {cid}.{sid}.{ssid}  ({len(ssub_members)} members): {', '.join(ssub_members)}")


# ── full-flow sub-cluster examples (24–28) ────────────────────────────────────

def run_example_24() -> None:
    """Full flow: depth=2, auto k — dendrogram + one sub-level (default)."""
    print("\n### EXAMPLE 24: Full flow — depth=2, auto k ###")
    print("  Runs the complete analysis and dendrogram, then appends one layer")
    print("  of sub-clustering with both k values auto-detected.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    results = az.feature_importance_analysis()
    _run_comparisons(az)
    _finish_with_subclusters(
        az, results,
        title="Champion Dendrogram — depth=2, auto k",
        save_name="dendrogram_ex24_depth2_auto",
        json_name="results_ex24_depth2_auto.json",
        n_clusters=8,
        depth=2,                        # top + one sub-level (default)
    )


def run_example_25() -> None:
    """Full flow: depth=2, max_subclusters_per_level=3 — hard cap per node."""
    print("\n### EXAMPLE 25: Full flow — depth=2, max_subclusters_per_level=3 ###")
    print("  Runs the complete analysis and dendrogram, then appends one sub-level")
    print("  capped at 3 children per top-level cluster.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    results = az.feature_importance_analysis()
    _run_comparisons(az)
    _finish_with_subclusters(
        az, results,
        title="Champion Dendrogram — depth=2, cap=3",
        save_name="dendrogram_ex25_depth2_cap3",
        json_name="results_ex25_depth2_cap3.json",
        n_clusters=8,
        depth=2,
        max_subclusters_per_level=3,    # at most 3 sub-clusters per cluster
    )


def run_example_26() -> None:
    """Full flow: depth=3, auto k — dendrogram + two sub-levels."""
    print("\n### EXAMPLE 26: Full flow — depth=3, two sub-levels, auto k ###")
    print("  Runs the complete analysis and dendrogram, then appends two layers")
    print("  of sub-clustering with k auto-detected at every node.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    results = az.feature_importance_analysis()
    _run_comparisons(az)
    _finish_with_subclusters(
        az, results,
        title="Champion Dendrogram — depth=3, auto k",
        save_name="dendrogram_ex26_depth3_auto",
        json_name="results_ex26_depth3_auto.json",
        n_clusters=8,
        depth=3,                        # top + two sub-levels
    )


def run_example_27() -> None:
    """Full flow: depth=3, max_subclusters_per_level=2 — binary tree."""
    print("\n### EXAMPLE 27: Full flow — depth=3, binary splits (cap=2) ###")
    print("  Runs the complete analysis and dendrogram, then appends two sub-levels")
    print("  where every node splits into at most 2 children.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    results = az.feature_importance_analysis()
    _run_comparisons(az)
    _finish_with_subclusters(
        az, results,
        title="Champion Dendrogram — depth=3, binary cap=2",
        save_name="dendrogram_ex27_depth3_binary",
        json_name="results_ex27_depth3_binary.json",
        n_clusters=8,
        depth=3,
        max_subclusters_per_level=2,    # binary-like splits
    )


def run_example_28() -> None:
    """Full flow: depth=4, fixed n_subclusters=3, cap=3 — three sub-levels."""
    print("\n### EXAMPLE 28: Full flow — depth=4, n_subclusters=3, cap=3 ###")
    print("  Runs the complete analysis and dendrogram, then appends three sub-levels.")
    print("  Each node requests exactly 3 children, also capped at 3 per level.\n")

    az = MultiDimensionalAnalyzer(category_definitions_by_name)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    results = az.feature_importance_analysis()
    _run_comparisons(az)
    _finish_with_subclusters(
        az, results,
        title="Champion Dendrogram — depth=4, fixed k=3",
        save_name="dendrogram_ex28_depth4_fixed3",
        json_name="results_ex28_depth4_fixed3.json",
        n_clusters=6,
        depth=4,                        # top + three sub-levels
        n_subclusters=3,                # fixed 3 children at every sub-level
        max_subclusters_per_level=3,    # cap matches — no surprise truncation
    )


# ── menu ──────────────────────────────────────────────────────────────────────

EXAMPLES = {
    1:  (run_example_1,  "Auto-inferred categories (baseline)"),
    2:  (run_example_2,  "Classic (start, end) range tuples"),
    3:  (run_example_3,  "Single integer column position"),
    4:  (run_example_4,  "CSV header name strings"),
    5:  (run_example_5,  "Python range() objects"),
    6:  (run_example_6,  "Step tuples (start, end, step)"),
    7:  (run_example_7,  "Mixed selectors: int+str+range+tuple"),
    8:  (run_example_8,  "5-item similarity tuples"),
    9:  (run_example_9,  "Sub-clusters — fully automatic"),
    10: (run_example_10, "Sub-clusters — stated k, auto sub"),
    11: (run_example_11, "Sub-clusters — auto k, stated sub"),
    12: (run_example_12, "Sub-clusters — both counts stated"),
    13: (run_example_13, "Sub-clusters — custom thresholds"),
    14: (run_example_14, "depth=1: top-level clusters only"),
    15: (run_example_15, "depth=2: one sub-level, auto k"),
    16: (run_example_16, "depth=2: one sub-level, int cap=3"),
    17: (run_example_17, "depth=2: one sub-level, 'auto' cap"),
    18: (run_example_18, "depth=3: two sub-levels, auto k"),
    19: (run_example_19, "depth=3: two sub-levels, binary cap=2"),
    20: (run_example_20, "depth=3: two sub-levels, fixed k=3"),
    21: (run_example_21, "depth=3: fixed k=4, cap=3 (cap wins)"),
    22: (run_example_22, "depth=4: three sub-levels, binary cap=2"),
    23: (run_example_23, "depth=3: programmatic traversal"),
    24: (run_example_24, "Full flow — depth=2, auto k                [NEW]"),
    25: (run_example_25, "Full flow — depth=2, cap=3                 [NEW]"),
    26: (run_example_26, "Full flow — depth=3, two sub-levels, auto  [NEW]"),
    27: (run_example_27, "Full flow — depth=3, binary cap=2          [NEW]"),
    28: (run_example_28, "Full flow — depth=4, fixed k=3, cap=3      [NEW]"),
}


def show_menu() -> int:
    print(f"\n{'=' * 80}")
    print("MULTI-DIMENSIONAL ANALYZER — EXAMPLE SELECTOR")
    print(f"{'=' * 80}")
    for num, (_, description) in EXAMPLES.items():
        print(f"  {num}. {description}")
    print(f"{'=' * 80}")

    while True:
        raw = input("Enter example number to run (1–28): ").strip()
        if raw.isdigit() and int(raw) in EXAMPLES:
            return int(raw)
        print(f"  ✗ Invalid choice '{raw}'. Please enter a number between 1 and 28.")


if __name__ == "__main__":
    choice = show_menu()
    fn, description = EXAMPLES[choice]
    print(f"\n{'=' * 80}")
    print(f"Running Example {choice}: {description}")
    print(f"{'=' * 80}")
    fn()
    print(f"\n{'=' * 80}")
    print("DONE!")
    print(f"{'=' * 80}")