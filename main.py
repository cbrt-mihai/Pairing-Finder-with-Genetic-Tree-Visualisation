from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer
from Dendrogram import Dendrogram

# Example usage
if __name__ == "__main__":
    # Example: categories may map to a single (start,end) tuple or a list/tuple of ranges.
    # For example, Economy data could be in two disjoint ranges in the feature vector:
    #   'Economy': [(0,5), (25,30)]  -> concatenates features 0-4 and 25-29 into the Economy vector
    category_definitions = {
        'HP': [(0, 2), (12, 14)],
        'MP': [(2, 4), (15, 17)],
        'Move Speed': (4, 5),
        'Armor': [(5, 7)],
        'Spell Block': [(8, 10)],
        'Attack Range': [(10, 11)],
    }

    print("=" * 80)
    print("MULTI-DIMENSIONAL ANALYZER - EXAMPLE USAGE")
    print("=" * 80)

    print("\n\n### EXAMPLE: Champion Stats Analysis ###")

    # Initialize analyzer
    analyzer = MultiDimensionalAnalyzer()
    # analyzer = MultiDimensionalAnalyzer(category_definitions)             # Used when you know the categories ahead of time

    analyzer.load_data_from_csv("patch_16.7.1_champStats.csv")

    # Auto-detect 8 categories
    analyzer.auto_detect_categories(num_categories=8)                       # Used when you don't know the categories ahead of time

    # Normalize using positive range (champion stats are non-negative)
    analyzer.normalize_all_data(method='minmax_positive')

    # ============================================================================
    # EXAMPLE 2: Feature Importance Analysis
    # ============================================================================

    results = analyzer.feature_importance_analysis()

    # ============================================================================
    # Additional Examples
    # ============================================================================

    # Find similar champions
    print("\n\n" + "=" * 80)
    print("FINDING SIMILAR CHAMPIONS")
    print("=" * 80)

    metric = 'euclidean'

    analyzer.print_similar_entities('Aatrox', top_n=5, metric=metric)
    analyzer.print_similar_entities('Rek\'Sai', top_n=5, metric=metric)
    analyzer.print_similar_entities('Mordekaiser', top_n=5, metric=metric)

    analyzer.print_compare_entities('Aatrox', 'Rek\'Sai', top_n=5, metric=metric)
    analyzer.print_compare_entities('Aatrox', 'Mordekaiser', top_n=5, metric=metric)
    analyzer.print_compare_entities('Rek\'Sai', 'Mordekaiser', top_n=5, metric=metric)
    analyzer.print_compare_entity_to_group('Aatrox', ['Rek\'Sai', 'Mordekaiser'], top_n=3, metric=metric)
    analyzer.print_compare_group_to_group(['Aatrox', 'Ahri'], ['Rek\'Sai', 'Mordekaiser'], top_n=3, metric=metric)

    analyzer.print_group_data(['Rek\'Sai', 'Mordekaiser'], group_name="Rek-Morde", top_n=5, print_all_features=False)

    # Plot dendrogram
    dendrogram_title = "Champion Dendrogram"
    save_path_name = "league_champion_dendrogram"
    n_clusters = 8

    dg = Dendrogram(analyzer, results, title=dendrogram_title, save_path_name=save_path_name, num_clusters=n_clusters)
    dg.create_plot_dendrogram()

    # Export results
    results_file_path = "champion_analysis_results.json"
    analyzer.export_results(results, results_file_path)

    # Final summary
    print(f"\n{'=' * 80}")
    print("ANALYSIS COMPLETE!")
    print(f"{'=' * 80}")
    print("\nKey Examples Demonstrated:")
    print("1. ✓ Different linkage methods (average, complete, single, ward)")
    print("2. ✓ Feature importance analysis for each cluster")
    print("3. ✓ Finding similar entities")
    print("4. ✓ Dendrogram visualization")
    print("5. ✓ Results export to JSON")

    print("\nGenerated Files:")
    print("- Dendrogram visualization")
    print("- Analysis results JSON")