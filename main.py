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


def _finish(az: MultiDimensionalAnalyzer, results, title: str, save_name: str,
            json_name: str, n_clusters: int = 8) -> None:
    """Plot dendrogram and export results."""
    dg = Dendrogram(az, results, title=title, save_path_name=save_name,
                    num_clusters=n_clusters)
    dg.create_plot_dendrogram()
    az.export_results(results, json_name)
    print(f"\n✓ Saved dendrogram '{save_name}' and '{json_name}'")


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
    9:  (run_example_9,  "Sub-clusters — fully automatic      [NEW]"),
    10: (run_example_10, "Sub-clusters — stated k, auto sub   [NEW]"),
    11: (run_example_11, "Sub-clusters — auto k, stated sub   [NEW]"),
    12: (run_example_12, "Sub-clusters — both counts stated   [NEW]"),
    13: (run_example_13, "Sub-clusters — custom thresholds    [NEW]"),
}


def show_menu() -> int:
    print(f"\n{'=' * 80}")
    print("MULTI-DIMENSIONAL ANALYZER — EXAMPLE SELECTOR")
    print(f"{'=' * 80}")
    for num, (_, description) in EXAMPLES.items():
        print(f"  {num}. {description}")
    print(f"{'=' * 80}")

    while True:
        raw = input("Enter example number to run (1–13): ").strip()
        if raw.isdigit() and int(raw) in EXAMPLES:
            return int(raw)
        print(f"  ✗ Invalid choice '{raw}'. Please enter a number between 1 and 13.")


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