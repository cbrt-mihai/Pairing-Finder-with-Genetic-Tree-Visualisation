# Pairing Finder with Genetic Tree Visualisation Documentation

## Overview

`Pairing Finder with Genetic Tree Visualisation` (`MultiDimensionalAnalyzer`) is a flexible Python tool for analyzing, clustering, visualizing, and **matchmaking** multi-dimensional data. It works with any CSV dataset containing entities (rows) with numerical features (columns).

The current entry point is **`driver_V4.py`**, which includes everything from V3.1 plus a **matchmaker mode** for forming fixed-size teams from weighted stats (e.g. balanced skill lobbies, similar playstyle groups, or diverse squads).

| File | Purpose |
| --- | --- |
| `driver_V4.py` | Latest driver — clustering, dendrograms, comparisons, **matchmaking** |
| `driver_V3_1.py` | Previous version (clustering only) |
| `patch_16.7.1_champStats.csv` | Sample League of Legends champion stats |
| `hunt_showdown_1896_players.csv` | Sample Hunt Showdown 1896 hunter stats (30 players) |

## Table of Contents

1. [Quick Start](#quick-start)
2. [Installation & Dependencies](#installation--dependencies)
3. [Basic Usage](#basic-usage)
4. [Advanced Features](#advanced-features)
5. [Matchmaker Mode (V4)](#matchmaker-mode-v4)
6. [Customization Guide](#customization-guide)
7. [Extending the Tool](#extending-the-tool)
8. [API Reference](#api-reference)

---
## Quick Start

### Clustering & dendrograms

```python
from driver_V4 import MultiDimensionalAnalyzer

# 1. Create analyzer
analyzer = MultiDimensionalAnalyzer()

# 2. Load your CSV data (categories are auto-inferred when no definitions are passed)
analyzer.load_data_from_csv("your_data.csv")

# 3. Normalize the data
analyzer.normalize_all_data(method='minmax_positive')

# 4. Run analysis
results = analyzer.comprehensive_analysis(n_clusters=5)

# 5. Find similar entities
analyzer.find_similar_entities('EntityName', top_n=5)

# 6. Compare two entities in detail
analyzer.compare_entities('EntityA', 'EntityB', top_n_features=10)

# 7. Visualize
analyzer.plot_dendrogram(
    results['full_linkage'],
    results['names'],
    title="Entity Dendrogram",
    save_path="dendrogram.png",
    show=False,
)
```

### Matchmaking (V4)

```python
from driver_V4 import MultiDimensionalAnalyzer, MatchmakerSpec

analyzer = MultiDimensionalAnalyzer()
analyzer.load_data_from_csv("hunt_showdown_1896_players.csv")
analyzer.normalize_all_data(method='minmax_positive')

spec = MatchmakerSpec(
    n_teams=6,
    team_size=5,
    feature_weights={'KDR': 2.0, 'Win Rate': 1.5, 'Headshot Pct': 1.0},
    objective='balanced',
    random_seed=1896,
)

results = analyzer.matchmake(spec)
analyzer.plot_matchmake_team_charts(
    results,
    save_path_stem="hunt_showdown_teams",  # writes _by_stat.png and _by_team.png
    show=False,
)
analyzer.export_matchmake_results(results, "hunt_showdown_teams.json")
```

Run the full demo (champion clustering + Hunt matchmaking):

```shell
python driver_V4.py
```


## Installation & Dependencies

### Required Packages

```python
import numpy as np
import csv
import json
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from scipy.spatial.distance import pdist, squareform
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional, Union
```

### Install via pip

```shell
pip install numpy scipy matplotlib
```

## Basic Usage
### 1. CSV Data Format
Your CSV must follow this structure:
``` 
Name,Feature1,Feature2,Feature3,...
Entity1,10,20,30,...
Entity2,15,25,35,...
```
**Requirements:**
- First column: Entity names (strings)
- Remaining columns: Numerical features (floats/integers)
- No missing values (or handle them before loading)

### 2. Simple Analysis Example
``` python
# Initialize without categories — categories are auto-inferred from feature count
analyzer = MultiDimensionalAnalyzer()

# Load data
analyzer.load_data_from_csv("patch_16.7.1_champStats.csv")

# Normalize (choose method based on your data type)
analyzer.normalize_all_data(method='minmax_positive')

# Run clustering
results = analyzer.comprehensive_analysis(n_clusters=5, metric='cosine')

# Export results
analyzer.export_results(results, "my_results.json")
```
### 3. Using Predefined Categories
If your features naturally group into categories, you can define them with a **single range** or **multiple disjoint ranges** per category:
``` python
# Single range per category: {name: (start_index, end_index)}
category_definitions = {
    'Economy': (0, 5),      # Features 0-4 (5 features)
    'Justice': (5, 10),     # Features 5-9 (5 features)
    'Laws': (10, 15)        # Features 10-14 (5 features)
}

# Multiple disjoint ranges per category (new in V3.1):
category_definitions = {
    'HP':         [(0, 2), (12, 14)],  # concatenate features 0-1 and 12-13
    'MP':         [(2, 4), (15, 17)],
    'Move Speed': (4, 5),
    'Armor':      [(5, 7)],
}

analyzer = MultiDimensionalAnalyzer(category_definitions)
analyzer.load_data_from_csv("input_political.txt")
analyzer.normalize_all_data(method='minmax_symmetric')

results = analyzer.comprehensive_analysis(n_clusters=4)
```
## Advanced Features
### Auto-Infer Categories
When `MultiDimensionalAnalyzer()` is created **without** arguments, categories are automatically inferred after loading data. The heuristic creates roughly one category per 5 features, capped at 12:
``` python
analyzer = MultiDimensionalAnalyzer()
analyzer.load_data_from_csv("data.csv")
# categories are auto-inferred here — no extra call needed

analyzer.normalize_all_data(method='minmax_positive')
results = analyzer.comprehensive_analysis(n_clusters=5)
```
You can also call `auto_detect_categories` explicitly to override the default number:
``` python
analyzer = MultiDimensionalAnalyzer()
analyzer.load_data_from_csv("data.csv")

# Override: explicitly create 8 equal categories
analyzer.auto_detect_categories(num_categories=8)

analyzer.normalize_all_data(method='minmax_positive')
results = analyzer.comprehensive_analysis(n_clusters=5)
```
### Find Similar Entities
now supports both `cosine` and `euclidean` metrics: `find_similar_entities`
``` python
# Overall similarity (cosine — higher is more similar)
analyzer.find_similar_entities('Azir', top_n=10)

# Euclidean distance (lower is closer)
analyzer.find_similar_entities('Azir', top_n=10, metric='euclidean')

# Category-specific similarity
analyzer.find_similar_entities('Azir', top_n=10, use_category='Category_1')
```
### Compare Two Entities
The new method produces a detailed breakdown of what makes two entities similar or different: `compare_entities`
``` python
result = analyzer.compare_entities('Aatrox', 'Mordekaiser', top_n_features=10, metric='euclidean')

# The returned dict contains:
# - overall_score: cosine similarity or euclidean distance
# - euclidean: euclidean distance (always computed as reference)
# - per_feature_diffs: all features sorted by absolute difference
# - top_feature_diffs: top N most differing features
# - per_feature_contribs: per-feature contributions to the score
# - top_contribs: top N features by contribution magnitude
# - category_scores: per-category similarity/distance (if categories defined)
# - neighbor_rank: rank of the second entity among all neighbors of the first
```
### Duplicate / Identical Vector Handling
Entities with **identical normalized feature vectors** are automatically collapsed into a single representative leaf in the dendrogram. The label is annotated with the number of duplicates:
``` 
EntityName (+3)   ← represents 4 entities with the same vector
```
All duplicates are still correctly assigned to clusters in the returned results.
### Category Agreement Analysis
When using categories, the tool automatically analyzes:
- How well cluster members agree on each category
- Cross-category consistency scores
``` python
# Results include agreement scores (printed to console)
results = analyzer.comprehensive_analysis(n_clusters=4)
# Check console output for:
# - Category agreement within clusters
# - Cross-category consistency scores
```

## Matchmaker Mode (V4)

In addition to hierarchical clustering, `driver_V4.py` can **form teams** from your data using configurable specs: how many teams, how many members per team, which columns matter (and their weights), and what optimization goal to use.

This is separate from dendrogram clustering — matchmaking produces fixed-size teams optimized for a chosen objective.

### `MatchmakerSpec`

```python
from driver_V4 import MatchmakerSpec

spec = MatchmakerSpec(
    n_teams=6,                    # number of teams
    team_size=5,                  # uniform size (or use team_sizes=[3, 3, 4])
    feature_weights={             # per-column importance
        'KDR': 2.0,
        'Win Rate': 1.5,
        'Headshot Pct': 1.0,
        'Extract Rate': 0.3,
    },
    category_weights=None,        # optional: weight whole categories instead
    objective='balanced',         # 'balanced' | 'similar' | 'diverse'
    metric='euclidean',           # 'euclidean' | 'cosine'
    entity_pool=None,             # optional subset of entities
    exclude_entities=None,
    fixed_assignments=None,       # e.g. {1: ['PlayerA'], 2: ['PlayerB']}
    random_seed=1896,
    refine_swaps=2000,            # swap refinement iterations
)
```

### Objectives

| Objective | Behavior |
| --- | --- |
| `'balanced'` | Snake-draft on weighted strength, then swap refinement so team centroids stay close — **fair / even teams** |
| `'similar'` | Groups alike entities together — **training squads / playstyle groups** |
| `'diverse'` | Maximizes spread within each team — **complementary skill coverage** |

### Team size rules

- Provide **`team_size`** for uniform teams: `n_teams × team_size` must equal the entity pool size.
- Provide **`team_sizes`** for variable teams: list length must equal `n_teams`, and the sum must equal the pool size.
- If neither is set, entities are divided as evenly as possible across `n_teams`.

### Run matchmaking

```python
analyzer = MultiDimensionalAnalyzer()
analyzer.load_data_from_csv("hunt_showdown_1896_players.csv")
analyzer.normalize_all_data(method='minmax_positive')

results = analyzer.matchmake(spec)

# results contains:
# - teams: Dict[team_id -> List[entity_names]]
# - team_stats: per-team strength, centroid, internal cohesion
# - objective_score: lower is better
# - feature_weights: resolved per-column weights
```

### Team profile charts

`plot_matchmake_team_charts()` always generates **two** bar charts from the same data:

| Output file | Layout |
| --- | --- |
| `{stem}_by_stat.png` | X-axis = stat; bars grouped by team |
| `{stem}_by_team.png` | X-axis = team; bars grouped by stat |

```python
analyzer.plot_matchmake_team_charts(
    results,
    features=['KDR', 'Win Rate', 'Headshot Pct', 'Extract Rate'],
    title_prefix="Hunt Showdown 1896 — Team Profiles",
    save_path_stem="hunt_showdown_teams",
    show=False,
)
```

Use `plot_matchmake_teams(..., group_by='feature'|'team')` for a single chart.

### Export matchmaking results

```python
analyzer.export_matchmake_results(results, "hunt_showdown_teams.json")
```

### Helper: `run_matchmaker()`

Module-level helper that runs matchmaking on the global `analyzer` instance and saves both charts:

```python
from driver_V4 import run_matchmaker, MatchmakerSpec

run_matchmaker(
    MatchmakerSpec(n_teams=4, team_size=5, objective='balanced'),
    plot_features=['KDR', 'Win Rate'],
    save_plot_path="teams",       # writes teams_by_stat.png and teams_by_team.png
    export_path="teams.json",
)
```

## Customization Guide
### Normalization Methods
Choose based on your data characteristics:
#### 1. **`minmax_positive`** (0 to 1)
- **Use for:** Non-negative data (game stats, measurements, counts)
- **Example:** Champion HP, damage, armor
``` python
analyzer.normalize_all_data(method='minmax_positive')
```
#### 2. **`minmax_symmetric`** (-1 to 1)
- **Use for:** Data with opposing directions (political views, ratings)
- **Preserves:** Positive vs. negative distinctions
- **Example:** Political compass data
``` python
analyzer.normalize_all_data(method='minmax_symmetric')
```
#### 3. **`standard`** (z-score)
- **Use for:** Normally distributed data, when you want to preserve outliers
- **Produces:** Mean=0, StdDev=1
``` python
analyzer.normalize_all_data(method='standard')
```
### Distance Metrics
Choose the similarity measurement:
#### 1. **`cosine`** (Recommended)
- **Range:** -1 (opposite) to 1 (identical)
- **Use for:** Directional similarity, comparing patterns
- **Best for:** Most use cases, especially with normalized data
``` python
results = analyzer.comprehensive_analysis(n_clusters=5, metric='cosine')
```
#### 2. **`euclidean`**
- **Range:** 0 (identical) to ∞ (different)
- **Use for:** Absolute distance between points
- **Best for:** Spatial data, continuous measurements
``` python
results = analyzer.comprehensive_analysis(n_clusters=5, metric='euclidean')
```
#### 3. **`manhattan`**
- **Range:** 0 (identical) to ∞ (different)
- **Use for:** Grid-like distances, less sensitive to outliers
- **Best for:** City-block distances, discrete features
``` python
results = analyzer.cluster_full_vectors(n_clusters=5, metric='manhattan')
```
### Linkage Methods
Control how clusters merge:
``` python
# Average linkage (default - balanced)
analyzer.cluster_full_vectors(n_clusters=5, linkage_method='average')

# Complete linkage (compact clusters)
analyzer.cluster_full_vectors(n_clusters=5, linkage_method='complete')

# Single linkage (chaining clusters)
analyzer.cluster_full_vectors(n_clusters=5, linkage_method='single')

# Ward linkage (minimizes variance, requires euclidean)
analyzer.cluster_full_vectors(n_clusters=5, linkage_method='ward')
```
### Visualization Options
now supports rich color customization and display controls: `plot_dendrogram`
``` python
# Default threshold-based coloring
analyzer.plot_dendrogram(
    linkage_matrix,
    names,
    title="Custom Title",
    save_path="output.png",
    show=False  # don't open an interactive window
)

# Flat-cluster coloring: each cluster gets a distinct color
analyzer.plot_dendrogram(
    results['full_linkage'],
    results['names'],
    title="Flat-cluster Colors",
    save_path="output_custom.png",
    color_by='flat',
    n_clusters=5,          # required when color_by='flat'
    palette=my_palette,    # optional list of colors
    show=False
)

# Use a named palette
analyzer.plot_dendrogram(
    results['full_linkage'],
    results['names'],
    title="Distinct Palette",
    save_path="output_distinct.png",
    color_by='flat',
    n_clusters=5,
    palette_name='distinct'  # see palette names below
)

# Custom figure size
analyzer.plot_dendrogram(
    linkage_matrix, names,
    figsize=(20, 30)
)
```
#### Available `palette_name` Values

| Name | Description |
| --- | --- |
| `'okabe_ito'` / `'okabe'` / `'colorblind'` | Colorblind-friendly 8-color Okabe-Ito palette (default for ≤8 clusters) |
| `'tab20'` / `'tab10'` / `'tab20b'` / `'tab20c'` | Matplotlib qualitative colormaps |
| `'distinct'` / `'maxdist'` / `'maximally_distinct'` | Golden-ratio HSV spacing for maximum visual separation |
| Any matplotlib colormap name | e.g. `'viridis'`, `'plasma'`, `'Set3'` |
A **color legend** is automatically added to the right side of flat-colored dendrograms.
**Font sizes auto-adjust based on entity count:**
- ≤50 entities: Font size 10
- 51–100: Font size 8
- 101–150: Font size 6
- 151+: Font size 5

**Figure height** scales automatically (0.2 inches per entity, min 10, max 100 inches), or you can override with `figsize`.
## Extending the Tool
### Add Custom Normalization Method
``` python
def _normalize_vectors(self, data: Dict[str, List[float]], method='minmax_symmetric'):
    """Normalize vectors while preserving directional relationships"""
    if not data:
        return data

    names = list(data.keys())
    vectors = np.array([data[name] for name in names])

    # ... existing code ...
    
    elif method == 'log_transform':
        # NEW: Log transformation normalization
        # Use for right-skewed data
        epsilon = 1e-10  # Avoid log(0)
        normalized = np.log(vectors + epsilon)
        # Rescale to [0, 1]
        mins = np.min(normalized, axis=0)
        maxs = np.max(normalized, axis=0)
        ranges = maxs - mins
        ranges = np.where(ranges == 0, 1, ranges)
        normalized = (normalized - mins) / ranges
        
    else:
        raise ValueError("Method must be 'minmax_symmetric', 'minmax_positive', 'standard', or 'log_transform'")
    
    # ... rest of existing code ...
```
### Add Custom Similarity Metric
Create a new method for specialized similarity calculations:
``` python
def calculate_weighted_similarity(self, entity1: str, entity2: str, 
                                 weights: Dict[str, float]) -> float:
    """
    Calculate weighted similarity based on category importance
    
    Args:
        entity1, entity2: Entity names to compare
        weights: Dict mapping category names to importance weights
                Example: {'Category_1': 0.5, 'Category_2': 0.3, 'Category_3': 0.2}
    
    Returns:
        Weighted similarity score
    """
    if not self.has_categories:
        raise ValueError("Weighted similarity requires categories")
    
    total_weight = sum(weights.values())
    weighted_sim = 0.0
    
    for category, weight in weights.items():
        if category not in self.category_normalized_data:
            continue
            
        vec1 = np.array(self.category_normalized_data[category][entity1])
        vec2 = np.array(self.category_normalized_data[category][entity2])
        
        # Cosine similarity
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 > 0 and norm2 > 0:
            sim = np.dot(vec1, vec2) / (norm1 * norm2)
            weighted_sim += (weight / total_weight) * sim
    
    return float(weighted_sim)
```
Usage:
``` python
# Prioritize certain categories
weights = {
    'Category_1': 0.6,  # 60% importance
    'Category_2': 0.3,  # 30% importance  
    'Category_3': 0.1   # 10% importance
}

similarity = analyzer.calculate_weighted_similarity('Azir', 'Kalista', weights)
print(f"Weighted similarity: {similarity:.4f}")
```
### Add Export to Different Formats
``` python
def export_to_csv(self, results, filename="clusters.csv"):
    """Export cluster assignments to CSV"""
    import csv
    
    with open(filename, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Entity', 'Cluster'])
        
        for cluster_id, members in results['full_clusters'].items():
            for member in members:
                writer.writerow([member, cluster_id])
    
    print(f"✓ Cluster assignments exported to {filename}")

def export_similarity_matrix(self, filename="similarity_matrix.csv"):
    """Export full pairwise similarity matrix to CSV"""
    import csv
    
    names = list(self.normalized_data.keys())
    
    with open(filename, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        
        # Header
        writer.writerow([''] + names)
        
        # Calculate and write similarities
        for name1 in names:
            row = [name1]
            vec1 = np.array(self.normalized_data[name1])
            
            for name2 in names:
                vec2 = np.array(self.normalized_data[name2])
                
                # Cosine similarity
                norm1 = np.linalg.norm(vec1)
                norm2 = np.linalg.norm(vec2)
                
                if norm1 > 0 and norm2 > 0:
                    sim = np.dot(vec1, vec2) / (norm1 * norm2)
                    row.append(f"{sim:.4f}")
                else:
                    row.append("0.0000")
            
            writer.writerow(row)
    
    print(f"✓ Similarity matrix exported to {filename}")
```
## API Reference
### Class: `MultiDimensionalAnalyzer`
#### Constructor
``` python
MultiDimensionalAnalyzer(
    category_definitions: Optional[Dict[str, Union[Tuple[int, int], List[Tuple[int, int]]]]] = None
)
```
**Parameters:**
- `category_definitions` (optional): Dictionary defining feature categories.
    - Key: Category name (string)
    - Value: A single `(start_index, end_index)` tuple **or** a list of such tuples for multiple disjoint ranges.
    - If `None` (default): categories are **automatically inferred** after `load_data_from_csv()` using a heuristic (≈1 category per 5 features, max 12).
    - If an empty dict `{}` is passed: all features are treated as a single group with no category breakdown.

**Examples:**
``` python
# Auto-infer categories
analyzer = MultiDimensionalAnalyzer()

# Single range per category
analyzer = MultiDimensionalAnalyzer({'Health': (0, 3), 'Damage': (3, 6)})

# Multiple disjoint ranges per category
analyzer = MultiDimensionalAnalyzer({
    'HP': [(0, 2), (12, 14)],
    'MP': [(2, 4), (15, 17)],
    'Move Speed': (4, 5),
})
```
#### Methods
##### `load_data_from_csv(filename: str)`
Load data from CSV file. If no `category_definitions` were provided at construction, categories are auto-inferred here.
**Parameters:**
- `filename`: Path to CSV file

**Returns:** `(data, headers)` tuple
**Raises:** `ValueError` if data is invalid
##### `auto_detect_categories(num_categories: int = 3)`
Explicitly divide features into equal-sized categories, overriding any previous definitions.
**Parameters:**
- `num_categories`: Number of categories to create (default: 3)

**Example:**
``` python
analyzer.auto_detect_categories(num_categories=8)
```
##### `normalize_all_data(method='minmax_symmetric')`
Normalize all data using specified method.
**Parameters:**
- `method`: Normalization method
    - `'minmax_positive'`: Scale to [0, 1]
    - `'minmax_symmetric'`: Scale to [-1, 1]
    - `'standard'`: Z-score normalization

**Example:**
``` python
analyzer.normalize_all_data(method='minmax_positive')
```
##### `comprehensive_analysis(n_clusters=4, metric='cosine')`
Run complete clustering analysis.
**Parameters:**
- `n_clusters`: Number of clusters to create (default: 4)
- `metric`: Distance metric to use — , `'euclidean'`, `'manhattan'` `'cosine'`

**Returns:** Dictionary containing:
- `'full_clusters'`: `Dict[cluster_id -> List[entity_names]]`
- `'category_clusters'`: Per-category clustering results
- `'category_linkage'`: Per-category `(linkage_matrix, names)` pairs for dendrogram plotting
- `'full_linkage'`: Linkage matrix for full-vector dendrogram
- `'names'`: List of representative entity names (duplicates collapsed)

**Example:**
``` python
results = analyzer.comprehensive_analysis(n_clusters=5, metric='cosine')
```
##### `find_similar_entities(entity_name, top_n=5, use_category=None, metric='cosine')`
Find most similar entities to a given entity.
**Parameters:**
- : Name of entity to compare `entity_name`
- : Number of similar entities to return (default: 5) `top_n`
- `use_category` (optional): Category name to use for comparison
- `metric`: (higher = more similar) or `'euclidean'` (lower = closer) `'cosine'`

**Returns:** List of `(name, score)` tuples
**Raises:** `ValueError` if entity not found
**Example:**
``` python
# Cosine similarity (all features)
similar = analyzer.find_similar_entities('Azir', top_n=10)

# Euclidean distance
similar = analyzer.find_similar_entities('Azir', top_n=10, metric='euclidean')

# Category-specific
similar = analyzer.find_similar_entities('Azir', top_n=10, use_category='Category_1')
```
``` python
result = analyzer.compare_entities('Aatrox', 'Mordekaiser', top_n_features=5, metric='euclidean')
print(result['neighbor_rank'])  # e.g. 3 — Mordekaiser is the 3rd closest to Aatrox
```
##### `analyze_feature_importance(cluster_id, clusters)`
Determine which features distinguish a specific cluster from the rest of the dataset.
**Parameters:**
- `cluster_id`: The cluster ID to analyze
- `clusters`: The cluster results dict from `comprehensive_analysis()`

**Returns:** `Dict[feature_name -> importance_score]` sorted by importance descending. Importance is the absolute difference between the cluster's mean and the overall dataset mean for each feature.
**Example:**
``` python
results = analyzer.comprehensive_analysis(n_clusters=5)
importance = analyzer.analyze_feature_importance(1, results['full_clusters'])

for feature, score in list(importance.items())[:10]:
    print(f"  {feature}: {score:.4f}")
```
``` python
# Save a flat-colored dendrogram without showing it
analyzer.plot_dendrogram(
    results['full_linkage'],
    results['names'],
    title="Champion Clustering",
    save_path="dendrogram.png",
    color_by='flat',
    n_clusters=5,
    palette_name='distinct',
    show=False
)
```
##### `export_results(results, filename="analysis_results.json")`
Export clustering results to JSON file.
**Parameters:**
- `results`: Results dictionary from `comprehensive_analysis()`
- `filename`: Output filename (default: `"analysis_results.json"`)

**Example:**
```python
analyzer.export_results(results, "my_analysis.json")
```

#### Matchmaker (V4)

##### `MatchmakerSpec`
Dataclass configuring team formation. See [Matchmaker Mode (V4)](#matchmaker-mode-v4) for full field descriptions.

##### `matchmake(spec: MatchmakerSpec) -> Dict`
Form teams from normalized data. Requires `normalize_all_data()` first.

**Returns:** `teams`, `team_sizes`, `objective`, `objective_score`, `team_stats`, `feature_weights`, `metric`

##### `plot_matchmake_teams(results, features=None, group_by='feature'|'team', ...)`
Single bar chart of team mean profiles. `group_by='feature'` (default) or `'team'`.

##### `plot_matchmake_team_charts(results, save_path_stem=None, ...)`
Generates both `_by_stat.png` and `_by_team.png` charts.

##### `export_matchmake_results(results, filename="matchmake_results.json")`
Export team assignments and stats to JSON.

### Helper Functions (module-level)
These are defined at module level and operate on a global `analyzer` instance, making it easy to call common workflows from a script.
##### `feature_importance_analysis(num_clusters=5, num_top_features=10, num_characteristics=5)`
Run `comprehensive_analysis` and print feature importance for each cluster.
##### `print_similar_entities(entity_name, top_n=5, metric='euclidean')`
Wrapper around `analyzer.find_similar_entities` with error handling.
##### `print_compare_entities(first_entity_name, second_entity_name, top_n=5, metric='euclidean')`
Wrapper around `analyzer.compare_entities` with error handling.
##### `create_plot_dendrogram(title="Dendrogram", save_path_name=None, num_clusters=5, per_category_dendrogram=False)`
Generate and save three dendrogram variants from `results`:
1. Default threshold-colored dendrogram (`<name>.png`)
2. Flat-cluster Okabe-Ito colored dendrogram (`<name>_custom.png`)
3. Maximally-distinct palette dendrogram (`<name>_distinct.png`)

Optionally also generates per-category dendrograms when `per_category_dendrogram=True`.

##### `run_matchmaker(spec, plot_features=None, save_plot_path=None, export_path=...)`
Run `matchmake()` on the global `analyzer`, save **both** team profile charts (`*_by_stat.png` and `*_by_team.png`), and export JSON.

## Common Use Cases
### Use Case 1: Game Character Analysis

```python
from driver_V4 import MultiDimensionalAnalyzer, feature_importance_analysis
from driver_V4 import print_similar_entities, print_compare_entities, create_plot_dendrogram

analyzer = MultiDimensionalAnalyzer()
analyzer.load_data_from_csv("champion_stats.csv")
# categories are auto-inferred; or override:
analyzer.auto_detect_categories(num_categories=8)
analyzer.normalize_all_data(method='minmax_positive')

results = feature_importance_analysis(num_clusters=5)
print_similar_entities('Aatrox', top_n=5, metric='euclidean')
print_compare_entities('Aatrox', "Rek'Sai", top_n=5, metric='euclidean')
create_plot_dendrogram("Champion Dendrogram", "champion_dendrogram", num_clusters=5)
analyzer.export_results(results, "champion_analysis_results.json")
```
### Use Case 2: Survey/Political Analysis
``` python
categories = {
    'Economic': (0, 10),
    'Social': (10, 20),
    'Foreign Policy': (20, 30)
}

analyzer = MultiDimensionalAnalyzer(categories)
analyzer.load_data_from_csv("survey_responses.csv")
analyzer.normalize_all_data(method='minmax_symmetric')

results = analyzer.comprehensive_analysis(n_clusters=4, metric='cosine')
```
### Use Case 3: Product Similarity
``` python
analyzer = MultiDimensionalAnalyzer()
analyzer.load_data_from_csv("product_features.csv")
analyzer.normalize_all_data(method='standard')

results = analyzer.comprehensive_analysis(n_clusters=8, metric='euclidean')
analyzer.export_results(results, "product_clusters.json")
```

### Use Case 4: Hunt Showdown 1896 — Balanced Teams (V4)

Use the bundled mock hunter dataset to test matchmaking. The CSV has 30 hunters with 19 stats (KDR, Win Rate, Extract Rate, Boss Damage, etc.).

```python
from driver_V4 import MultiDimensionalAnalyzer, MatchmakerSpec

hunt_analyzer = MultiDimensionalAnalyzer()
hunt_analyzer.load_data_from_csv("hunt_showdown_1896_players.csv")
hunt_analyzer.normalize_all_data(method='minmax_positive')

hunt_spec = MatchmakerSpec(
    n_teams=6,
    team_size=5,
    feature_weights={
        'KDR': 2.0,
        'Win Rate': 1.5,
        'Headshot Pct': 1.0,
        'Extract Rate': 0.3,   # down-weight stealth for combat lobbies
    },
    objective='balanced',
    random_seed=1896,
    refine_swaps=3000,
)

hunt_results = hunt_analyzer.matchmake(hunt_spec)
hunt_analyzer.plot_matchmake_team_charts(
    hunt_results,
    features=['KDR', 'Win Rate', 'Headshot Pct', 'Extract Rate', 'Boss Damage Per Match'],
    title_prefix="Hunt Showdown 1896 — Team Profiles",
    save_path_stem="hunt_showdown_teams",
    show=False,
)
hunt_analyzer.export_matchmake_results(hunt_results, "hunt_showdown_teams.json")
```

**Generated files:**
- `hunt_showdown_teams_by_stat.png`
- `hunt_showdown_teams_by_team.png`
- `hunt_showdown_teams.json`

## Troubleshooting
### Issue: "Entity not found"
**Solution:** Check entity names match exactly (case-sensitive)
``` python
# List available entities
print(list(analyzer.data.keys())[:10])
```
### Issue: NaN or Inf values
**Solution:** The tool handles this automatically (replaces with zeros/max distance), but check your source data
``` python
# Verify data loaded correctly
print(f"Loaded {len(analyzer.data)} entities")
```
### Issue: Poor clustering results
**Solutions:**
1. Try different normalization methods
2. Adjust number of clusters
3. Change distance metric
4. Check if categories make sense for your data
``` python
# Experiment with parameters
for n in [3, 4, 5, 6]:
    results = analyzer.comprehensive_analysis(n_clusters=n, metric='cosine')
    # Evaluate results
```
### Issue: Dendrogram looks flat / many zero-height merges
**Solution:** This usually means many entities share identical normalized vectors. They are automatically collapsed into single representative leaves annotated with `(+N)`. This is expected behavior and does not affect cluster assignments.

### Issue: "Team sizes sum to X but entity pool has Y members"
**Solution:** Matchmaking requires an exact fit. Either adjust `n_teams` / `team_size`, use `team_sizes` with the correct sum, or pass `entity_pool` with exactly the right number of entities.

```python
pool = list(analyzer.data.keys())[:20]  # 4 teams × 5 = 20
spec = MatchmakerSpec(n_teams=4, team_size=5, entity_pool=pool, objective='balanced')
```

### Issue: Unknown feature in `feature_weights`
**Solution:** Column names must match CSV headers exactly (case-sensitive). List available columns with `print(analyzer.headers)`.

## Best Practices
1. **Always normalize your data** before analysis
2. **Choose normalization based on data type:**
    - Non-negative → `minmax_positive`
    - Bidirectional → `minmax_symmetric`
    - Normal distribution → `standard`

3. **Use cosine similarity** for most cases; switch to `euclidean` when absolute magnitude matters
4. **Start with 3–6 clusters** and adjust based on results
5. **Use `compare_entities`** to understand why two entities ended up in the same or different clusters
6. **Use `analyze_feature_importance`** to understand what drives each cluster
7. **Export results** for reproducibility
8. **For matchmaking**, normalize first, then pick `objective` and weights to match your lobby goal (fair teams vs. similar groups vs. diverse squads)
9. **Use `plot_matchmake_team_charts`** to compare team profiles in both layouts (by stat and by team)

## Version History
- **v1.0**: Initial release with core clustering functionality
- **v2.0**: Added auto-category detection
- **v2.1**: Improved dendrogram visualization for large datasets
- **v3.0**: Enhanced error handling and validation
- **v3.1** (`driver_V3_1.py`): Custom color palettes for dendrograms; `analyze_feature_importance`; multiple disjoint feature ranges per category; auto-inference of categories; `euclidean` metric support; duplicate vector collapsing; `compare_entities` / `find_similar_entities` / `plot_dendrogram` enhancements; module-level helper functions
- **v4.0** (`driver_V4.py`): **Matchmaker mode** — `MatchmakerSpec`, `matchmake()`, weighted feature/category team building, `balanced` / `similar` / `diverse` objectives, fixed assignments, swap refinement; `plot_matchmake_teams` and `plot_matchmake_team_charts` (dual chart output); `export_matchmake_results`; `run_matchmaker` helper; Hunt Showdown 1896 sample dataset

**Questions or Issues?** Check the example usage in the `__main__` block of `driver_V4.py`.