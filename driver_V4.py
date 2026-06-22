import numpy as np
import csv
import json
import random
from dataclasses import dataclass
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from scipy.spatial.distance import pdist, squareform
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional, Union, Literal


@dataclass
class MatchmakerSpec:
    """
    Configuration for team matchmaking.

    Specify how many teams to form, how many members per team, which features
    matter (and how much), and the optimization goal.

    Examples:
        # 4 teams of 5, all features equal weight, balanced skill levels
        MatchmakerSpec(n_teams=4, team_size=5)

        # 8 teams, emphasize HP and Armor columns
        MatchmakerSpec(
            n_teams=8, team_size=2,
            feature_weights={'HP': 2.0, 'Armor': 1.5},
            objective='balanced'
        )

        # Variable team sizes, weight entire categories
        MatchmakerSpec(
            n_teams=3,
            team_sizes=[3, 3, 4],
            category_weights={'HP': 0.6, 'MP': 0.4},
            objective='similar'
        )
    """
    n_teams: int
    team_size: Optional[int] = None
    team_sizes: Optional[List[int]] = None
    feature_weights: Optional[Dict[str, float]] = None
    category_weights: Optional[Dict[str, float]] = None
    objective: Literal['balanced', 'similar', 'diverse'] = 'balanced'
    metric: Literal['euclidean', 'cosine'] = 'euclidean'
    entity_pool: Optional[List[str]] = None
    exclude_entities: Optional[List[str]] = None
    fixed_assignments: Optional[Dict[int, List[str]]] = None
    random_seed: Optional[int] = None
    refine_swaps: int = 2000
    normalize_method: Optional[str] = None  # if set, re-normalize before matchmaking


class MultiDimensionalAnalyzer:
    """
    Generalized multi-dimensional vector analyzer for clustering, similarity analysis,
    and team matchmaking.

    Works with any CSV data where:
    - First column: Entity names (e.g., people, champions, products)
    - Remaining columns: Numerical features

    Can optionally divide features into categories for category-specific analysis.

    In addition to hierarchical clustering / dendrograms, the class can act as a
    matchmaker via `matchmake()` — forming fixed-size teams from weighted features.
    """

    def __init__(self, category_definitions: Optional[Dict[str, Union[Tuple[int, int], List[Tuple[int, int]]]]] = None):
        """
        Args:
            category_definitions: Optional dict mapping category name to either a single
                (start_idx, end_idx) tuple or a list/tuple of such tuples (multiple ranges).
                Examples:
                    Single range:
                        {'Offense': (0, 5)}     # Features 0-4 (5 features)
                    Multiple ranges:
                        {'Economy': [(0,5), (25,30)]}  # concatenate features 0-4 and 25-29
                If None, all features are treated as a single category
        """
        # Keep track of whether the caller passed None (didn't state categories)
        # vs passed an explicit value (even if empty dict). If caller passed
        # None we will auto-infer categories later after headers are known.
        self._categories_arg_was_none = category_definitions is None
        self.category_definitions = category_definitions or {}
        self.data = {}
        self.headers = []
        self.normalized_data = {}
        self.category_data = {}  # Stores per-category vectors
        self.category_normalized_data = {}

        # has_categories reflects whether we currently have any category ranges
        self.has_categories = bool(self.category_definitions)

    def load_data_from_csv(self, filename: str, num_categories: Optional[int] = None):
        """Load data from CSV file"""
        data = {}
        headers = []

        with open(filename, 'r', encoding='utf8') as csv_file:
            reader = csv.reader(csv_file)
            headers = next(reader)[1:]  # Skip first column (name)

            for row in reader:
                name = row[0].strip()
                try:
                    vector = [float(x) for x in row[1:]]
                    data[name] = vector
                except ValueError as e:
                    print(f"Warning: Skipping row for '{name}' due to invalid data: {e}")
                    continue

        self.data = data
        self.headers = headers

        print(f"✓ Loaded {len(data)} entities with {len(headers)} features")

        # If the caller didn't provide any category_definitions (argument was
        # None), auto-infer categories now that we know the number of features.
        if self._categories_arg_was_none:
            total_features = len(self.headers)
            # Heuristic for number of categories:
            # - small feature sets -> single category
            # - otherwise, roughly one category per ~5 features, capped at 12
            if total_features <= 3:
                num = 1
            else:
                num = min(12, max(2, total_features // 5))
            print(f"  No category definitions provided -> auto-inferring {num} categories")
            self.auto_detect_categories(num_categories=num)
        elif self.has_categories:
            # Caller provided category_definitions: respect the names they gave
            print(f"  Categories: {list(self.category_definitions.keys())}")
            # Extract category-specific vectors
            self._extract_category_vectors()
        else:
            # Caller explicitly provided an (empty) dict: treat as single group
            print(f"  No categories defined - treating all features as one group")

        return data, headers

    def auto_detect_categories(self, num_categories: int = 3):
        """
        Automatically divide features into equal-sized categories

        Args:
            num_categories: Number of categories to create
        """
        total_features = len(self.headers)
        features_per_category = total_features // num_categories

        category_definitions = {}
        for i in range(num_categories):
            start_idx = i * features_per_category
            end_idx = start_idx + features_per_category if i < num_categories - 1 else total_features
            category_definitions[f'Category_{i + 1}'] = (start_idx, end_idx)

        self.category_definitions = category_definitions
        self.has_categories = True

        print(f"\n✓ Auto-detected {num_categories} categories:")
        for cat, (start, end) in category_definitions.items():
            print(f"  {cat}: features {start}-{end - 1} ({end - start} features)")
            print(f"    {self.headers[start:end]}")

        self._extract_category_vectors()

    def _extract_category_vectors(self):
        """Extract per-category vectors from full vectors"""
        for category, ranges_def in self.category_definitions.items():
            # Normalize ranges_def into a list of (start, end) tuples.
            ranges = None
            # If user provided a single pair (start,end) as a tuple of ints
            if isinstance(ranges_def, (list, tuple)) and len(ranges_def) == 2 and isinstance(ranges_def[0], int):
                ranges = [tuple(ranges_def)]
            else:
                # Assume it's an iterable of (start,end) pairs
                try:
                    ranges = [tuple(r) for r in ranges_def]
                except Exception:
                    # Fallback: treat as single range if unable to iterate
                    ranges = [tuple(ranges_def)]

            self.category_data[category] = {}

            total_features = 0
            for name, full_vector in self.data.items():
                # Concatenate sub-vectors from all ranges for this category
                cat_pieces = []
                for (start_idx, end_idx) in ranges:
                    # Guard: clamp indices to vector length
                    start_idx = max(0, int(start_idx))
                    end_idx = min(len(full_vector), int(end_idx))
                    if start_idx >= end_idx:
                        # empty slice
                        continue
                    cat_pieces.extend(full_vector[start_idx:end_idx])

                category_vector = cat_pieces
                self.category_data[category][name] = category_vector

            # Compute total features for logging (sum of each range length)
            try:
                total_features = sum(max(0, int(e) - int(s)) for s, e in ranges)
            except Exception:
                total_features = None

            if total_features is not None:
                print(f"  ✓ Extracted {category} vectors: {total_features} features (from {len(ranges)} range(s))")
            else:
                print(f"  ✓ Extracted {category} vectors from {len(ranges)} range(s)")

    def normalize_all_data(self, method='minmax_symmetric'):
        """
        Normalize both full vectors and category-specific vectors

        Args:
            method: 'minmax_symmetric' ([-1,1], preserves direction) or
                   'minmax_positive' ([0,1], for non-directional data) or
                   'standard' (z-score normalization)
        """
        print(f"\nNormalizing data using '{method}' method...")

        # Normalize full vectors
        self.normalized_data = self._normalize_vectors(self.data, method)
        print(f"  ✓ Normalized full vectors")

        # Normalize each category separately
        if self.has_categories:
            for category in self.category_definitions.keys():
                self.category_normalized_data[category] = self._normalize_vectors(
                    self.category_data[category], method
                )
                print(f"  ✓ Normalized {category} vectors")

    def _normalize_vectors(self, data: Dict[str, List[float]], method='minmax_symmetric'):
        """Normalize vectors while preserving directional relationships"""
        if not data:
            return data

        names = list(data.keys())
        vectors = np.array([data[name] for name in names])

        if method == 'minmax_symmetric':
            # Min-Max normalization to [-1, 1] - preserves direction
            mins = np.min(vectors, axis=0)
            maxs = np.max(vectors, axis=0)
            ranges = maxs - mins
            ranges = np.where(ranges == 0, 1, ranges)

            centers = (maxs + mins) / 2
            normalized = (vectors - centers) / (ranges / 2)

        elif method == 'minmax_positive':
            # Min-Max normalization to [0, 1] - for non-negative data
            mins = np.min(vectors, axis=0)
            maxs = np.max(vectors, axis=0)
            ranges = maxs - mins
            ranges = np.where(ranges == 0, 1, ranges)
            normalized = (vectors - mins) / ranges

        elif method == 'standard':
            # Z-score normalization
            means = np.mean(vectors, axis=0)
            stds = np.std(vectors, axis=0)
            stds = np.where(stds == 0, 1, stds)
            normalized = (vectors - means) / stds

        else:
            raise ValueError("Method must be 'minmax_symmetric', 'minmax_positive', or 'standard'")

        # Convert back to dictionary
        normalized_data = {}
        for i, name in enumerate(names):
            normalized_data[name] = normalized[i].tolist()

        return normalized_data

    def _collapse_identical_vectors(self, data_dict: Dict[str, List[float]], rounding: int = 12):
        """
        Collapse exactly-identical (within rounding) vectors into representative entries.

        Returns:
            rep_names: list of representative names (first seen in each group)
            rep_vectors: list of vectors corresponding to each representative
            rep_members: list of member-lists for each representative
        """
        groups = {}
        keys_order = []
        for name, vec in data_dict.items():
            # Use rounded tuple as grouping key to avoid tiny floating differences.
            key = tuple([round(float(x), rounding) for x in vec])
            if key not in groups:
                groups[key] = []
                keys_order.append(key)
            groups[key].append(name)

        rep_names = []
        rep_vectors = []
        rep_members = []
        for key in keys_order:
            members = groups[key]
            rep_members.append(members)
            rep_names.append(members[0])
            rep_vectors.append(list(data_dict[members[0]]))

        return rep_names, rep_vectors, rep_members

    def cluster_full_vectors(self, n_clusters=4, metric='cosine', linkage_method='average'):
        """
        Cluster entities based on their full feature vectors

        Args:
            n_clusters: Number of clusters to create
            metric: 'cosine' (directional), 'euclidean', 'manhattan', etc.
            linkage_method: 'average', 'complete', 'single', 'ward'

        Returns:
            clusters: Dict[cluster_id -> List[names]]
            linkage_matrix: For dendrogram visualization
            names: List of entity names
        """
        print(f"\n{'=' * 80}")
        print("CLUSTERING BASED ON FULL FEATURE VECTORS")
        print(f"{'=' * 80}")

        # Collapse identical normalized vectors into single representatives so
        # duplicate items (exactly identical feature vectors) are shown as a
        # single leaf in the dendrogram annotated with multiplicity. This makes
        # the visualization clearer when many items share the same measurements.
        rep_names, rep_vectors, rep_members = self._collapse_identical_vectors(self.normalized_data)
        names = rep_names
        vectors = np.array(rep_vectors)

        # Check for invalid values
        if np.any(np.isnan(vectors)) or np.any(np.isinf(vectors)):
            print("Warning: Found NaN or Inf values in normalized data!")
            vectors = np.nan_to_num(vectors, nan=0.0, posinf=0.0, neginf=0.0)

        # Handle trivial cases where collapsing results in <=1 representative
        clusters, linkage_matrix, plot_names = self.collapse_single_names(names, rep_members, rep_names)
        if clusters is not None and linkage_matrix is not None and linkage_matrix.size > 0 and plot_names:
            return clusters, linkage_matrix, plot_names

        # Perform hierarchical clustering
        if linkage_method == 'ward':
            linkage_matrix = linkage(vectors, method='ward')
        else:
            distances = pdist(vectors, metric=metric)

            if np.any(np.isnan(distances)) or np.any(np.isinf(distances)):
                print("Warning: Found NaN or Inf values in distance matrix!")
                distances = np.nan_to_num(distances, nan=1.0, posinf=1.0, neginf=1.0)

            linkage_matrix = linkage(distances, method=linkage_method)

        # Form flat clusters on the representative items
        cluster_labels = fcluster(linkage_matrix, n_clusters, criterion='maxclust')

        # Group representative names by cluster
        rep_clusters = {}
        for rep_name, label in zip(names, cluster_labels):
            if label not in rep_clusters:
                rep_clusters[label] = []
            rep_clusters[label].append(rep_name)

        # Expand representative clusters back to original item lists
        clusters = {}
        # build a mapping rep_name -> members list
        rep_to_members = {rep: members for rep, members in zip(rep_names, rep_members)}
        for label, reps in rep_clusters.items():
            expanded = []
            for rep in reps:
                expanded.extend(rep_to_members.get(rep, []))
            clusters[label] = expanded

        # Display results
        print(f"\nFound {len(clusters)} clusters:")
        for cluster_id in sorted(clusters.keys()):
            members = clusters[cluster_id]
            print(f"\n  Cluster {cluster_id}: ({len(members)} members)")
            # Print full member list to console (no truncation)
            if members:
                print(f"    {', '.join(members)}")
            else:
                print("    (no members)")

        # Prepare plotting labels: annotate representatives with multiplicity
        plot_names = []
        for rep, members in zip(rep_names, rep_members):
            if len(members) > 1:
                plot_names.append(f"{rep} (+{len(members) - 1})")
            else:
                plot_names.append(rep)

        return clusters, linkage_matrix, plot_names

    def cluster_by_category(self, category: str, n_clusters: Optional[int] = None, metric='cosine'):
        """
        Cluster entities based on a specific category

        Returns:
            clusters: Dict[cluster_id -> List[names]]
            linkage_matrix: For visualization
            names: List of entity names
        """
        if not self.has_categories:
            raise ValueError("No categories defined. Use auto_detect_categories() first.")

        print(f"\n{'=' * 80}")
        print(f"CLUSTERING BASED ON '{category.upper()}' CATEGORY")
        print(f"{'=' * 80}")

        if category not in self.category_normalized_data:
            raise ValueError(f"Category '{category}' not found")

        # Collapse identical vectors for this category into representatives
        rep_names, rep_vectors, rep_members = self._collapse_identical_vectors(
            self.category_normalized_data[category]
        )
        names = rep_names
        vectors = np.array(rep_vectors)

        # If caller didn't supply n_clusters, choose a sensible default per-category.
        # Heuristic: use ceil(sqrt(N)) with a minimum of 2 clusters and at most N.
        if n_clusters is None:
            N = len(names)
            # ensure at least two clusters for comparability
            auto_k = int(max(2, round(np.sqrt(N))))
            n_clusters = min(auto_k, N) if N > 0 else 1
            print(f"  Info: auto-selected n_clusters={n_clusters} for category '{category}' (heuristic)")

        # Check for invalid vectors
        if np.any(~np.isfinite(vectors)):
            print(f"Warning: Found NaN or Inf values in {category} vectors. Replacing with zeros.")
            vectors = np.nan_to_num(vectors, nan=0.0, posinf=0.0, neginf=0.0)

        # Handle trivial cases where collapsing results in <=1 representative
        clusters, linkage_matrix, plot_names = self.collapse_single_names(names, rep_members, rep_names)
        if clusters and (linkage_matrix is not None) and plot_names:
            return clusters, linkage_matrix, plot_names

        # Check for zero-length vectors when using cosine metric
        if metric == 'cosine':
            norms = np.linalg.norm(vectors, axis=1)
            zero_norm_indices = np.where(norms == 0)[0]
            if len(zero_norm_indices) > 0:
                print(f"Warning: Found {len(zero_norm_indices)} zero-length vectors in {category}.")
                vectors[zero_norm_indices] += 1e-10

        # Collapse identical normalized vectors into single representatives for
        # cleaner plotting and to avoid many zero-height merges overlapping.
        rep_names, rep_vectors, rep_members = self._collapse_identical_vectors(
            self.category_normalized_data[category]
        )
        names = rep_names
        vectors = np.array(rep_vectors)

        # Perform clustering
        distances = pdist(vectors, metric=metric)

        if np.any(~np.isfinite(distances)):
            print(f"Warning: Found non-finite distances. Replacing with maximum distance.")
            distances = np.nan_to_num(distances, nan=2.0, posinf=2.0, neginf=2.0)

        # Clamp n_clusters to the number of available representatives
        n_clusters = min(n_clusters, len(names))

        linkage_matrix = linkage(distances, method='average')
        cluster_labels = fcluster(linkage_matrix, n_clusters, criterion='maxclust')

        # Group representative names by cluster, then expand back to originals
        rep_clusters = {}
        for rep_name, label in zip(names, cluster_labels):
            rep_clusters.setdefault(label, []).append(rep_name)

        # build mapping rep_name -> members
        rep_to_members = {rep: members for rep, members in zip(rep_names, rep_members)}

        clusters = {}
        for label, reps in rep_clusters.items():
            expanded = []
            for rep in reps:
                expanded.extend(rep_to_members.get(rep, []))
            clusters[label] = expanded

        # Display results
        print(f"\nFound {len(clusters)} clusters for {category}:")
        for cluster_id in sorted(clusters.keys()):
            members = clusters[cluster_id]
            print(f"\n  Cluster {cluster_id}: ({len(members)} members)")
            # Print the full list of members (no truncation)
            if members:
                print(f"    {', '.join(members)}")
            else:
                print("    (no members)")

        # Annotate representative labels with multiplicity for plotting
        plot_names = []
        for rep, members in zip(rep_names, rep_members):
            if len(members) > 1:
                plot_names.append(f"{rep} (+{len(members) - 1})")
            else:
                plot_names.append(rep)

        return clusters, linkage_matrix, plot_names

    def find_similar_entities(self, entity_name: str, top_n=5,
                              use_category: Optional[str] = None,
                              metric: str = 'cosine'):
        """
        Find the most similar entities to a given entity

        Args:
            entity_name: Name of the entity to compare
            top_n: Number of similar entities to return
            use_category: If specified, compare only on this category
            metric: 'cosine' (default) or 'euclidean'

        Returns:
            List of (name, score) tuples — similarity for cosine, distance for euclidean
        """
        if use_category:
            if use_category not in self.category_normalized_data:
                raise ValueError(
                    f"Category '{use_category}' not found. Available: {list(self.category_normalized_data.keys())}")
            data = self.category_normalized_data[use_category]
            print(f"\nFinding similar entities to '{entity_name}' based on {use_category} ({metric}):")
        else:
            data = self.normalized_data
            print(f"\nFinding similar entities to '{entity_name}' based on all features ({metric}):")

        if entity_name not in data:
            available = list(data.keys())[:10]
            raise ValueError(f"Entity '{entity_name}' not found. Available entities (first 10): {available}")

        target_vector = np.array(data[entity_name])
        scores = []

        for name, vector in data.items():
            if name == entity_name:
                continue

            vec = np.array(vector)

            if metric == 'cosine':
                norm_target = np.linalg.norm(target_vector)
                norm_vec = np.linalg.norm(vec)
                if norm_target > 0 and norm_vec > 0:
                    score = np.dot(target_vector, vec) / (norm_target * norm_vec)
                    scores.append((name, float(score)))
            elif metric == 'euclidean':
                score = float(np.linalg.norm(target_vector - vec))
                scores.append((name, score))
            else:
                raise ValueError(f"Unsupported metric '{metric}'. Use 'cosine' or 'euclidean'.")

        # cosine: higher is better; euclidean: lower is better
        reverse = (metric == 'cosine')
        scores.sort(key=lambda x: x[1], reverse=reverse)

        label = "most similar" if metric == 'cosine' else "closest (by distance)"
        print(f"\n  Top {top_n} {label}:")
        for i, (name, score) in enumerate(scores[:top_n], 1):
            print(f"    {i}. {name}: {score:.4f}")

        return scores[:top_n]

    def analyze_category_agreement(self, cluster_members: List[str], category: str):
        """
        Analyze how much agreement exists within a cluster on a specific category

        Returns:
            avg_similarity: Average pairwise similarity within the cluster
        """
        if len(cluster_members) < 2:
            return 1.0

        data = self.category_normalized_data[category]
        vectors = [np.array(data[name]) for name in cluster_members]

        similarities = []
        for i in range(len(vectors)):
            for j in range(i + 1, len(vectors)):
                v1, v2 = vectors[i], vectors[j]
                norm1 = np.linalg.norm(v1)
                norm2 = np.linalg.norm(v2)

                if norm1 > 0 and norm2 > 0:
                    sim = np.dot(v1, v2) / (norm1 * norm2)
                    similarities.append(sim)

        return float(np.mean(similarities)) if similarities else 0.0

    def compare_entities(self, a: str, b: str, top_n_features: int = 10, metric: str = 'cosine') -> Dict:
        """
        Compare two entities and return a structured explanation of why they are similar or different.

        Args:
            a: Name of the first entity
            b: Name of the second entity
            top_n_features: Number of top features to highlight
            metric: 'cosine' or 'euclidean'

        Returns a dictionary containing:
          - overall_score: cosine similarity or euclidean distance between full normalized vectors
          - metric: the metric used
          - per_feature_diffs: list of (feature, a_val, b_val, abs_diff) sorted by abs_diff desc
          - top_feature_diffs: top N entries from per_feature_diffs
          - per_feature_contribs: per-feature contributions to the overall score
          - top_contribs: top N contributors by absolute contribution
          - category_scores: per-category scores (if categories defined)
          - neighbor_rank: rank of b among a's neighbors by the chosen metric
        """
        if metric not in ('cosine', 'euclidean'):
            raise ValueError(f"metric must be 'cosine' or 'euclidean', got '{metric}'")

        # Validate existence
        if a not in self.normalized_data:
            raise ValueError(f"Entity '{a}' not found in normalized data")
        if b not in self.normalized_data:
            raise ValueError(f"Entity '{b}' not found in normalized data")

        vec_a = np.array(self.normalized_data[a], dtype=float)
        vec_b = np.array(self.normalized_data[b], dtype=float)

        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)

        # Overall score
        if metric == 'cosine':
            if norm_a > 0 and norm_b > 0:
                overall_score = float(np.dot(vec_a, vec_b) / (norm_a * norm_b))
            else:
                overall_score = 0.0
        else:  # euclidean
            overall_score = float(np.linalg.norm(vec_a - vec_b))

        # Euclidean distance always reported for reference
        euclidean = float(np.linalg.norm(vec_a - vec_b))

        # Per-feature diffs
        per_feature = []
        for i, feat in enumerate(self.headers):
            a_val = float(vec_a[i])
            b_val = float(vec_b[i])
            diff = abs(a_val - b_val)
            per_feature.append((feat, a_val, b_val, diff))

        per_feature.sort(key=lambda x: x[3], reverse=True)
        top_feature_diffs = per_feature[:top_n_features]

        # Top similar features: smallest absolute difference (reverse of top_feature_diffs)
        top_feature_similar = sorted(per_feature, key=lambda x: x[3])[:top_n_features]

        # Per-feature contributions to the overall score
        per_feature_contribs = []
        if metric == 'cosine':
            if norm_a > 0 and norm_b > 0:
                denom = norm_a * norm_b
                for i, feat in enumerate(self.headers):
                    contrib = (vec_a[i] * vec_b[i]) / denom
                    per_feature_contribs.append((feat, float(vec_a[i]), float(vec_b[i]), float(contrib)))
            else:
                for i, feat in enumerate(self.headers):
                    per_feature_contribs.append((feat, float(vec_a[i]), float(vec_b[i]), 0.0))
        else:  # euclidean: contribution of each feature is its squared difference
            for i, feat in enumerate(self.headers):
                contrib = (vec_a[i] - vec_b[i]) ** 2  # positive; larger = more distance
                per_feature_contribs.append((feat, float(vec_a[i]), float(vec_b[i]), float(contrib)))

        per_feature_contribs.sort(key=lambda x: abs(x[3]), reverse=True)
        top_contribs = per_feature_contribs[:top_n_features]

        # Category-level scores
        category_scores = {}
        if self.has_categories:
            for cat, data in self.category_normalized_data.items():
                if a in data and b in data:
                    va = np.array(data[a], dtype=float)
                    vb = np.array(data[b], dtype=float)
                    if metric == 'cosine':
                        na, nb = np.linalg.norm(va), np.linalg.norm(vb)
                        cat_score = float(np.dot(va, vb) / (na * nb)) if na > 0 and nb > 0 else 0.0
                    else:
                        cat_score = float(np.linalg.norm(va - vb))
                    category_scores[cat] = cat_score
                else:
                    category_scores[cat] = None

        # Neighbor rank: where does b rank among a's neighbors by the chosen metric
        sims = []
        for name, vec in self.normalized_data.items():
            if name == a:
                continue
            v = np.array(vec, dtype=float)
            if metric == 'cosine':
                nv = np.linalg.norm(v)
                s = float(np.dot(vec_a, v) / (norm_a * nv)) if norm_a > 0 and nv > 0 else 0.0
            else:
                s = float(np.linalg.norm(vec_a - v))
            sims.append((name, s))

        # cosine: higher is better; euclidean: lower is better
        sims.sort(key=lambda x: x[1], reverse=(metric == 'cosine'))
        rank = next((i for i, (name, _) in enumerate(sims, start=1) if name == b), None)

        # Human-friendly explanation
        score_label = 'cosine similarity' if metric == 'cosine' else 'euclidean distance'
        better_label = 'higher' if metric == 'cosine' else 'lower'
        contrib_label = 'contribution to cosine' if metric == 'cosine' else 'squared difference (contribution to distance)'

        lines = [
            f"Comparing '{a}' ⇄ '{b}' (metric: {metric}):",
            f"  Overall {score_label} = {overall_score:.4f}",
        ]
        if metric != 'euclidean':
            lines.append(f"  Euclidean distance = {euclidean:.4f}")
        if rank is not None:
            lines.append(
                f"  '{b}' is ranked #{rank} ({better_label} is better) to '{a}' "
                f"out of {len(sims)} other entities"
            )

        lines.append("  Top differing features (biggest difference):")
        for feat, av, bv, diff in top_feature_diffs:
            lines.append(f"    - {feat}: {av:.4f} vs {bv:.4f} (Δ={diff:.4f})")

        lines.append("  Top similar features (smallest difference):")
        for feat, av, bv, diff in top_feature_similar:
            lines.append(f"    - {feat}: {av:.4f} vs {bv:.4f} (Δ={diff:.4f})")

        lines.append(f"  Top features by {contrib_label}:")
        for feat, av, bv, contrib in top_contribs:
            lines.append(f"    - {feat}: contrib={contrib:.4f} (a={av:.4f}, b={bv:.4f})")

        if category_scores:
            lines.append(f"  Per-category {score_label}s:")
            for cat, score in category_scores.items():
                if score is None:
                    lines.append(f"    - {cat}: one or both entities missing category data")
                else:
                    lines.append(f"    - {cat}: {score_label}={score:.4f}")

        print("\n" + "\n".join(lines))

        return {
            'a': a,
            'b': b,
            'metric': metric,
            'overall_score': overall_score,
            'euclidean': euclidean,
            'per_feature_diffs': per_feature,
            'top_feature_diffs': top_feature_diffs,
            'top_feature_similar': top_feature_similar,
            'per_feature_contribs': per_feature_contribs,
            'top_contribs': top_contribs,
            'category_scores': category_scores,
            'neighbor_rank': rank,
            'total_entities_compared': len(sims)
        }

    def compare_entity_to_group(self, entity_name: str, group: List[str],
                                top_n_features: int = 10, metric: str = 'cosine') -> Dict:
        """
        Compare a single entity against a group of entities (using the group's centroid).

        Args:
            entity_name: Name of the entity to compare
            group: List of entity names forming the group
            top_n_features: Number of top features to highlight
            metric: 'cosine' or 'euclidean'

        Returns a dictionary containing:
          - overall_score: similarity/distance between the entity and the group centroid
          - group_centroid: the mean vector of the group
          - top_feature_diffs: top N most differing features
          - top_contribs: top N features by contribution to score
          - category_scores: per-category scores (if categories defined)
          - neighbor_rank: rank of entity among ALL entities relative to the group centroid
        """
        if metric not in ('cosine', 'euclidean'):
            raise ValueError(f"metric must be 'cosine' or 'euclidean', got '{metric}'")
        if entity_name not in self.normalized_data:
            raise ValueError(f"Entity '{entity_name}' not found in normalized data")

        missing = [m for m in group if m not in self.normalized_data]
        if missing:
            raise ValueError(f"Group members not found in normalized data: {missing}")

        vec_entity = np.array(self.normalized_data[entity_name], dtype=float)

        # Build group centroid (exclude the entity itself if it's in the group)
        group_for_centroid = [m for m in group if m != entity_name]
        if not group_for_centroid:
            raise ValueError("Group is empty after excluding the target entity itself.")

        group_matrix = np.array([self.normalized_data[m] for m in group_for_centroid], dtype=float)
        centroid = np.mean(group_matrix, axis=0)

        norm_e = np.linalg.norm(vec_entity)
        norm_c = np.linalg.norm(centroid)

        # Overall score
        if metric == 'cosine':
            overall_score = float(np.dot(vec_entity, centroid) / (norm_e * norm_c)) \
                if norm_e > 0 and norm_c > 0 else 0.0
        else:
            overall_score = float(np.linalg.norm(vec_entity - centroid))

        euclidean = float(np.linalg.norm(vec_entity - centroid))

        # Per-feature diffs against the centroid
        per_feature = []
        for i, feat in enumerate(self.headers):
            e_val = float(vec_entity[i])
            c_val = float(centroid[i])
            diff = abs(e_val - c_val)
            per_feature.append((feat, e_val, c_val, diff))

        per_feature.sort(key=lambda x: x[3], reverse=True)
        top_feature_diffs = per_feature[:top_n_features]

        # Top similar features: smallest absolute difference
        top_feature_similar = sorted(per_feature, key=lambda x: x[3])[:top_n_features]

        # Per-feature contributions to the score
        per_feature_contribs = []
        if metric == 'cosine':
            denom = norm_e * norm_c if norm_e > 0 and norm_c > 0 else 1.0
            for i, feat in enumerate(self.headers):
                contrib = (vec_entity[i] * centroid[i]) / denom
                per_feature_contribs.append((feat, float(vec_entity[i]), float(centroid[i]), float(contrib)))
        else:
            for i, feat in enumerate(self.headers):
                contrib = (vec_entity[i] - centroid[i]) ** 2
                per_feature_contribs.append((feat, float(vec_entity[i]), float(centroid[i]), float(contrib)))

        per_feature_contribs.sort(key=lambda x: abs(x[3]), reverse=True)
        top_contribs = per_feature_contribs[:top_n_features]

        # Category-level scores against the centroid
        category_scores = {}
        if self.has_categories:
            for cat, cat_data in self.category_normalized_data.items():
                if entity_name not in cat_data:
                    category_scores[cat] = None
                    continue
                group_cat_vecs = [np.array(cat_data[m], dtype=float)
                                  for m in group_for_centroid if m in cat_data]
                if not group_cat_vecs:
                    category_scores[cat] = None
                    continue
                cat_centroid = np.mean(group_cat_vecs, axis=0)
                va = np.array(cat_data[entity_name], dtype=float)
                if metric == 'cosine':
                    na, nc = np.linalg.norm(va), np.linalg.norm(cat_centroid)
                    cat_score = float(np.dot(va, cat_centroid) / (na * nc)) \
                        if na > 0 and nc > 0 else 0.0
                else:
                    cat_score = float(np.linalg.norm(va - cat_centroid))
                category_scores[cat] = cat_score

        # Neighbor rank: rank of the entity vs ALL other entities relative to the centroid
        sims = []
        for name, vec in self.normalized_data.items():
            v = np.array(vec, dtype=float)
            nv = np.linalg.norm(v)
            if metric == 'cosine':
                s = float(np.dot(centroid, v) / (norm_c * nv)) if norm_c > 0 and nv > 0 else 0.0
            else:
                s = float(np.linalg.norm(centroid - v))
            sims.append((name, s))

        sims.sort(key=lambda x: x[1], reverse=(metric == 'cosine'))
        rank = next((i for i, (name, _) in enumerate(sims, start=1) if name == entity_name), None)

        # Human-friendly output
        score_label = 'cosine similarity' if metric == 'cosine' else 'euclidean distance'
        contrib_label = 'contribution to cosine' if metric == 'cosine' else 'squared difference'
        better_label = 'higher' if metric == 'cosine' else 'lower'

        lines = [
            f"\nComparing '{entity_name}' ⇄ group of {len(group_for_centroid)}"
            f" ({', '.join(group_for_centroid)}) [metric: {metric}]:",
            f"  Overall {score_label} to group centroid = {overall_score:.4f}",
        ]
        if metric != 'euclidean':
            lines.append(f"  Euclidean distance to centroid        = {euclidean:.4f}")
        if rank is not None:
            lines.append(
                f"  '{entity_name}' ranks #{rank} ({better_label} is closer) "
                f"to the group centroid out of {len(sims)} entities"
            )
        lines.append("  Top differing features vs. centroid:")
        for feat, ev, cv, diff in top_feature_diffs:
            lines.append(f"    - {feat}: entity={ev:.4f}, centroid={cv:.4f} (Δ={diff:.4f})")
        lines.append("  Top similar features vs. centroid (smallest difference):")
        for feat, ev, cv, diff in top_feature_similar:
            lines.append(f"    - {feat}: entity={ev:.4f}, centroid={cv:.4f} (Δ={diff:.4f})")
        lines.append(f"  Top features by {contrib_label}:")
        for feat, ev, cv, contrib in top_contribs:
            lines.append(f"    - {feat}: contrib={contrib:.4f} (entity={ev:.4f}, centroid={cv:.4f})")
        if category_scores:
            lines.append(f"  Per-category {score_label}s:")
            for cat, score in category_scores.items():
                if score is None:
                    lines.append(f"    - {cat}: data missing")
                else:
                    lines.append(f"    - {cat}: {score:.4f}")

        print("\n".join(lines))

        return {
            'entity': entity_name,
            'group': group_for_centroid,
            'metric': metric,
            'overall_score': overall_score,
            'euclidean': euclidean,
            'group_centroid': centroid.tolist(),
            'per_feature_diffs': per_feature,
            'top_feature_diffs': top_feature_diffs,
            'top_feature_similar': top_feature_similar,
            'per_feature_contribs': per_feature_contribs,
            'top_contribs': top_contribs,
            'category_scores': category_scores,
            'neighbor_rank': rank,
            'total_entities_compared': len(sims),
        }

    def compare_group_to_group(self, group_a: List[str], group_b: List[str],
                               top_n_features: int = 10, metric: str = 'cosine') -> Dict:
        """
        Compare two groups of entities by computing and comparing their centroids.

        Args:
            group_a: List of entity names forming the first group
            group_b: List of entity names forming the second group
            top_n_features: Number of top features to highlight
            metric: 'cosine' or 'euclidean'

        Returns a dictionary containing:
          - overall_score: similarity/distance between the two group centroids
          - centroid_a: mean vector of group_a
          - centroid_b: mean vector of group_b
          - top_feature_diffs: top N most differing features between centroids
          - top_contribs: top N features by contribution to score
          - category_scores: per-category scores (if categories defined)
        """
        if metric not in ('cosine', 'euclidean'):
            raise ValueError(f"metric must be 'cosine' or 'euclidean', got '{metric}'")

        missing_a = [m for m in group_a if m not in self.normalized_data]
        if missing_a:
            raise ValueError(f"Group A members not found in normalized data: {missing_a}")
        missing_b = [m for m in group_b if m not in self.normalized_data]
        if missing_b:
            raise ValueError(f"Group B members not found in normalized data: {missing_b}")

        if not group_a:
            raise ValueError("group_a is empty.")
        if not group_b:
            raise ValueError("group_b is empty.")

        # Build centroids
        matrix_a = np.array([self.normalized_data[m] for m in group_a], dtype=float)
        matrix_b = np.array([self.normalized_data[m] for m in group_b], dtype=float)
        centroid_a = np.mean(matrix_a, axis=0)
        centroid_b = np.mean(matrix_b, axis=0)

        norm_a = np.linalg.norm(centroid_a)
        norm_b = np.linalg.norm(centroid_b)

        # Overall score
        if metric == 'cosine':
            overall_score = float(np.dot(centroid_a, centroid_b) / (norm_a * norm_b)) \
                if norm_a > 0 and norm_b > 0 else 0.0
        else:
            overall_score = float(np.linalg.norm(centroid_a - centroid_b))

        euclidean = float(np.linalg.norm(centroid_a - centroid_b))

        # Per-feature diffs between the two centroids
        per_feature = []
        for i, feat in enumerate(self.headers):
            a_val = float(centroid_a[i])
            b_val = float(centroid_b[i])
            diff = abs(a_val - b_val)
            per_feature.append((feat, a_val, b_val, diff))

        per_feature.sort(key=lambda x: x[3], reverse=True)
        top_feature_diffs = per_feature[:top_n_features]

        # Top similar features: smallest absolute difference
        top_feature_similar = sorted(per_feature, key=lambda x: x[3])[:top_n_features]

        # Per-feature contributions to the score
        per_feature_contribs = []
        if metric == 'cosine':
            denom = norm_a * norm_b if norm_a > 0 and norm_b > 0 else 1.0
            for i, feat in enumerate(self.headers):
                contrib = (centroid_a[i] * centroid_b[i]) / denom
                per_feature_contribs.append((feat, float(centroid_a[i]), float(centroid_b[i]), float(contrib)))
        else:
            for i, feat in enumerate(self.headers):
                contrib = (centroid_a[i] - centroid_b[i]) ** 2
                per_feature_contribs.append((feat, float(centroid_a[i]), float(centroid_b[i]), float(contrib)))

        per_feature_contribs.sort(key=lambda x: abs(x[3]), reverse=True)
        top_contribs = per_feature_contribs[:top_n_features]

        # Category-level scores between the two centroids
        category_scores = {}
        if self.has_categories:
            for cat, cat_data in self.category_normalized_data.items():
                vecs_a = [np.array(cat_data[m], dtype=float) for m in group_a if m in cat_data]
                vecs_b = [np.array(cat_data[m], dtype=float) for m in group_b if m in cat_data]
                if not vecs_a or not vecs_b:
                    category_scores[cat] = None
                    continue
                cat_centroid_a = np.mean(vecs_a, axis=0)
                cat_centroid_b = np.mean(vecs_b, axis=0)
                if metric == 'cosine':
                    na, nb = np.linalg.norm(cat_centroid_a), np.linalg.norm(cat_centroid_b)
                    cat_score = float(np.dot(cat_centroid_a, cat_centroid_b) / (na * nb)) \
                        if na > 0 and nb > 0 else 0.0
                else:
                    cat_score = float(np.linalg.norm(cat_centroid_a - cat_centroid_b))
                category_scores[cat] = cat_score

        # Human-friendly output
        score_label = 'cosine similarity' if metric == 'cosine' else 'euclidean distance'
        contrib_label = 'contribution to cosine' if metric == 'cosine' else 'squared difference'

        lines = [
            f"\nComparing group A ({', '.join(group_a)}) ⇄ group B ({', '.join(group_b)}) [metric: {metric}]:",
            f"  Overall {score_label} between centroids = {overall_score:.4f}",
        ]
        if metric != 'euclidean':
            lines.append(f"  Euclidean distance between centroids  = {euclidean:.4f}")
        lines.append("  Top differing features between centroids:")
        for feat, av, bv, diff in top_feature_diffs:
            lines.append(f"    - {feat}: A={av:.4f}, B={bv:.4f} (Δ={diff:.4f})")
        lines.append("  Top similar features between centroids (smallest difference):")
        for feat, av, bv, diff in top_feature_similar:
            lines.append(f"    - {feat}: A={av:.4f}, B={bv:.4f} (Δ={diff:.4f})")
        lines.append(f"  Top features by {contrib_label}:")
        for feat, av, bv, contrib in top_contribs:
            lines.append(f"    - {feat}: contrib={contrib:.4f} (A={av:.4f}, B={bv:.4f})")
        if category_scores:
            lines.append(f"  Per-category {score_label}s:")
            for cat, score in category_scores.items():
                if score is None:
                    lines.append(f"    - {cat}: data missing for one or both groups")
                else:
                    lines.append(f"    - {cat}: {score:.4f}")

        print("\n".join(lines))

        return {
            'group_a': group_a,
            'group_b': group_b,
            'metric': metric,
            'overall_score': overall_score,
            'euclidean': euclidean,
            'centroid_a': centroid_a.tolist(),
            'centroid_b': centroid_b.tolist(),
            'per_feature_diffs': per_feature,
            'top_feature_diffs': top_feature_diffs,
            'top_feature_similar': top_feature_similar,
            'per_feature_contribs': per_feature_contribs,
            'top_contribs': top_contribs,
            'category_scores': category_scores,
        }

    def print_group_data(self, group: List[str], group_name: str = "Group", top_n: int = 10,
                         print_all_features: bool = False):
        """
        Print stats for a group of entities.

        The output is split into two main sections:
          1. Within-group: features that are most distinctive (high spread) or most
             consistent (low spread) among the group members themselves.
          2. Vs. dataset: features where the group mean differs most from / least
             from the overall dataset mean.

        Args:
            group: List of entity names to analyze
            group_name: Display name for the group
            top_n: Number of top features to highlight
            print_all_features: If True, print all features instead of just the top N
        """
        print(f"\n{'=' * 80}")
        print(f"GROUP STATS: {group_name} ({len(group)} members)")
        print(f"{'=' * 80}")

        missing = [m for m in group if m not in self.normalized_data]
        if missing:
            print(f"Error: Members not found in data: {missing}")
            return

        print(f"Members: {', '.join(group)}")

        # Compute per-feature mean and std for the group
        group_vectors = np.array([self.normalized_data[m] for m in group], dtype=float)
        group_mean = np.mean(group_vectors, axis=0)
        group_std = np.std(group_vectors, axis=0)

        # Compute overall dataset mean for comparison
        all_vectors = np.array(list(self.normalized_data.values()), dtype=float)
        overall_mean = np.mean(all_vectors, axis=0)

        # Build full feature stats table: (feat, group_mean, group_std, overall_mean, deviation)
        feature_stats = []
        for i, feat in enumerate(self.headers):
            deviation = abs(group_mean[i] - overall_mean[i])
            feature_stats.append((feat, group_mean[i], group_std[i], overall_mean[i], deviation))

        # ── helper: print a feature table with per-member rows ───────────────────
        header_row = f"  {'Feature':<25} {'Group Mean':>12} {'Group Std':>12} {'Dataset Mean':>14} {'Deviation':>12}"
        divider = f"  {'-' * 25} {'-' * 12} {'-' * 12} {'-' * 14} {'-' * 12}"

        def _print_feature_rows(rows):
            print(header_row)
            print(divider)
            for feat, mean, std, overall, deviation in rows:
                direction = "▲" if mean > overall else ("▼" if mean < overall else "=")
                print(f"  {feat:<25} {mean:>12.4f} {std:>12.4f} {overall:>14.4f} {direction}{deviation:>11.4f}")
                for member in group:
                    member_val = self.normalized_data[member][self.headers.index(feat)]
                    print(f"    {'':3}{member:<22} {member_val:>12.4f}")

        display_n = None if print_all_features else top_n
        label_prefix = "All" if print_all_features else f"Top {top_n}"

        # ════════════════════════════════════════════════════════════════════════
        # SECTION 1 — Within-group: most distinctive (highest std among members)
        # ════════════════════════════════════════════════════════════════════════
        print(f"\n{'─' * 80}")
        print(f"SECTION 1 — Within-group: {label_prefix} most distinctive features")
        print(f"  (features with the highest spread / disagreement among group members)")
        print(f"{'─' * 80}")
        within_distinctive = sorted(feature_stats, key=lambda x: x[2], reverse=True)
        _print_feature_rows(within_distinctive if display_n is None else within_distinctive[:display_n])

        # ════════════════════════════════════════════════════════════════════════
        # SECTION 2 — Within-group: most similar (lowest std among members)
        # ════════════════════════════════════════════════════════════════════════
        print(f"\n{'─' * 80}")
        print(f"SECTION 2 — Within-group: {label_prefix} most similar/consistent features")
        print(f"  (features where group members agree most with each other)")
        print(f"{'─' * 80}")
        within_similar = sorted(feature_stats, key=lambda x: x[2])
        _print_feature_rows(within_similar if display_n is None else within_similar[:display_n])

        # ════════════════════════════════════════════════════════════════════════
        # SECTION 3 — Vs. dataset: most distinctive (highest deviation from mean)
        # ════════════════════════════════════════════════════════════════════════
        print(f"\n{'─' * 80}")
        print(f"SECTION 3 — Vs. dataset: {label_prefix} most distinctive features")
        print(f"  (features where the group mean differs most from the overall dataset average)")
        print(f"{'─' * 80}")
        vs_distinctive = sorted(feature_stats, key=lambda x: x[4], reverse=True)
        _print_feature_rows(vs_distinctive if display_n is None else vs_distinctive[:display_n])

        # ════════════════════════════════════════════════════════════════════════
        # SECTION 4 — Vs. dataset: most similar (lowest deviation from mean)
        # ════════════════════════════════════════════════════════════════════════
        print(f"\n{'─' * 80}")
        print(f"SECTION 4 — Vs. dataset: {label_prefix} most similar features")
        print(f"  (features where the group mean is closest to the overall dataset average)")
        print(f"{'─' * 80}")
        vs_similar = sorted(feature_stats, key=lambda x: x[4])
        _print_feature_rows(vs_similar if display_n is None else vs_similar[:display_n])

        # Per-category stats (if categories are defined)
        if self.has_categories:
            print(f"\nPer-category mean vectors:")
            for cat, cat_data in self.category_normalized_data.items():
                cat_vecs = [np.array(cat_data[m], dtype=float) for m in group if m in cat_data]
                if not cat_vecs:
                    print(f"  {cat}: no data")
                    continue
                cat_mean = np.mean(cat_vecs, axis=0)
                cat_norm = float(np.linalg.norm(cat_mean))
                print(
                    f"  {cat}: centroid norm = {cat_norm:.4f}  (mean vector: [{', '.join(f'{v:.3f}' for v in cat_mean)}])")

        print()

    def comprehensive_analysis(self, n_clusters=4, metric='cosine'):
        """
        Run comprehensive analysis on all data

        Args:
            n_clusters: Number of clusters to create
            metric: Distance metric ('cosine', 'euclidean', etc.)
        """
        print(f"\n{'=' * 80}")
        print("COMPREHENSIVE MULTI-DIMENSIONAL ANALYSIS")
        print(f"{'=' * 80}")

        # 1. Cluster by full vectors
        full_clusters, full_linkage, names = self.cluster_full_vectors(
            n_clusters=n_clusters, metric=metric
        )

        # 2. Analyze each category (if categories exist)
        category_clusters = {}
        category_linkage = {}
        if self.has_categories:
            for category in self.category_definitions.keys():
                cat_clusters, cat_linkage, cat_names = self.cluster_by_category(
                    category, n_clusters=n_clusters, metric=metric
                )
                category_clusters[category] = cat_clusters
                # store linkage matrix and corresponding ordering of names for plotting
                category_linkage[category] = (cat_linkage, cat_names)

            # 3. Analyze agreement within full clusters for each category
            print(f"\n{'=' * 80}")
            print("CATEGORY AGREEMENT WITHIN OVERALL CLUSTERS")
            print(f"{'=' * 80}")

            for cluster_id, members in sorted(full_clusters.items()):
                # Print the complete member list for each cluster (no truncation)
                print(f"\nCluster {cluster_id}: {', '.join(members)}")

                for category in self.category_definitions.keys():
                    agreement = self.analyze_category_agreement(members, category)
                    print(f"  {category} agreement: {agreement:.4f}")

            # 4. Find cross-category patterns
            print(f"\n{'=' * 80}")
            print("CROSS-CATEGORY PATTERNS")
            print(f"{'=' * 80}")

            categories = list(self.category_definitions.keys())
            for i, cat1 in enumerate(categories):
                for cat2 in categories[i + 1:]:
                    overlap_score = self._calculate_cluster_overlap(
                        category_clusters[cat1], category_clusters[cat2]
                    )
                    print(f"  {cat1} ↔ {cat2} consistency: {overlap_score:.4f}")

        return {
            'full_clusters': full_clusters,
            'category_clusters': category_clusters,
            'category_linkage': category_linkage,
            'full_linkage': full_linkage,
            'names': names
        }

    def _calculate_cluster_overlap(self, clusters1, clusters2):
        """Calculate how consistent two clustering solutions are"""
        total_pairs = 0
        matching_pairs = 0

        names = set()
        for cluster in clusters1.values():
            names.update(cluster)

        names = list(names)

        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                name1, name2 = names[i], names[j]
                total_pairs += 1

                # Check if they're in same cluster in both solutions
                same_in_1 = any(name1 in c and name2 in c for c in clusters1.values())
                same_in_2 = any(name1 in c and name2 in c for c in clusters2.values())

                if same_in_1 == same_in_2:
                    matching_pairs += 1

        return matching_pairs / total_pairs if total_pairs > 0 else 0

    def _generate_distinct_colors(self, n: int) -> List[str]:
        """
        Generate n maximally distinct colors using golden-ratio HSV spacing.

        Returns a list of hex color strings.
        """
        if n <= 0:
            return []
        try:
            import colorsys
            from matplotlib.colors import to_hex

            colors = []
            # golden ratio conjugate for even hue distribution
            phi = 0.618033988749895
            h = 0.0
            for i in range(n):
                h = (h + phi) % 1.0
                s = 0.65
                v = 0.85
                r, g, b = colorsys.hsv_to_rgb(h, s, v)
                colors.append(to_hex((r, g, b)))

            return colors
        except Exception:
            # Fallback: evenly spaced hues via matplotlib
            cmap = plt.get_cmap('hsv')
            return [cmap(i / float(max(n, 1))) for i in range(n)]

    def plot_dendrogram(self, linkage_matrix, names, title="", save_path=None, max_labels=None,
                        color_by='threshold', color_threshold=None, n_clusters=None, palette=None,
                        palette_name: Optional[str] = None, figsize=None, show=True):
        """
        Plot dendrogram

        Args:
            linkage_matrix: The linkage matrix from clustering
            names: List of entity names
            title: Plot title
            save_path: Optional path to save the figure
            max_labels: Maximum number of labels to display. If None, shows all labels.
        """
        # Adjust figure size based on number of entities
        num_entities = len(names)

        # Scale figure height: 0.2 inches per entity, minimum 10, maximum 100
        if figsize is None:
            fig_height = max(10, min(num_entities * 0.2, 100))
            fig_width = 16
            plt.figure(figsize=(fig_width, fig_height))
        else:
            plt.figure(figsize=figsize)

        # Determine font size based on number of entities
        if num_entities <= 50:
            font_size = 10
        elif num_entities <= 100:
            font_size = 8
        elif num_entities <= 150:
            font_size = 6
        else:
            font_size = 5

        # Choose coloring method: 'threshold' uses color_threshold passed to dendrogram;
        # 'flat' colors branches according to flat cluster labels (fcluster with n_clusters)
        dendro_kwargs = dict(labels=names, orientation='right', distance_sort='ascending', leaf_font_size=font_size)

        if color_by == 'flat':
            if n_clusters is None:
                raise ValueError("n_clusters must be provided when color_by='flat'")

            # Compute flat cluster labels (1..k)
            flat_labels = fcluster(linkage_matrix, t=n_clusters, criterion='maxclust')
            n = len(names)

            # For very small datasets, skip building node mapping
            node_leaves = {}
            if n > 1:
                # Build mapping node->leaf indices for each internal node (n .. n+len(Z)-1)
                for i, row in enumerate(linkage_matrix):
                    # linkage rows are [a, b, height, count]
                    try:
                        a = int(row[0])
                        b = int(row[1])
                    except Exception:
                        # fallback: skip this node if indices are not valid
                        continue

                    node_id = n + i
                    leaves = set()
                    for child in (a, b):
                        if child < n:
                            leaves.add(child)
                        else:
                            # child should be a previously created node id
                            # guard against unexpected indices
                            leaves |= node_leaves.get(child, set())
                    node_leaves[node_id] = leaves

            # Map each internal node to a cluster label using the majority label among its leaves.
            # This ensures branch colors follow the dominant flat-cluster label and match leaf label colors.
            from collections import Counter
            node_cluster = {}
            for node_id, leaves in node_leaves.items():
                leaf_lab_list = list(flat_labels[list(leaves)])
                if not leaf_lab_list:
                    node_cluster[node_id] = None
                    continue
                most_common = Counter(leaf_lab_list).most_common(1)
                node_cluster[node_id] = most_common[0][0]

            # Prepare color palette. Prefer a colorblind-friendly palette (Okabe-Ito)
            # for small numbers of clusters, otherwise sample from a qualitative colormap.
            if palette is None:
                try:
                    # color palette selection by name (if provided)
                    if palette_name is not None:
                        pname = palette_name.lower()
                        if pname in ('okabe_ito', 'okabe', 'colorblind'):
                            okabe_ito = ['#E69F00', '#56B4E9', '#009E73', '#F0E442',
                                         '#0072B2', '#D55E00', '#CC79A7', '#000000']
                            if n_clusters is not None and n_clusters <= len(okabe_ito):
                                palette = okabe_ito[:n_clusters]
                            else:
                                palette = okabe_ito * ((n_clusters // len(okabe_ito)) + 1)
                        elif pname in ('tab20', 'tab10', 'tab20b', 'tab20c'):
                            cmap = plt.get_cmap(pname)
                            cmap_colors = getattr(cmap, 'colors', None)
                            if cmap_colors is not None:
                                palette = list(cmap_colors)
                            else:
                                count = max(n_clusters or 20, 20)
                                palette = [cmap(i / float(count)) for i in range(count)]
                        elif pname in ('distinct', 'maxdist', 'maximally_distinct'):
                            # Generate a maximally distinct palette for large k
                            try:
                                palette = self._generate_distinct_colors(n_clusters or 20)
                            except Exception:
                                palette = None
                        elif pname == 'seaborn_colorblind':
                            try:
                                import seaborn as sns
                                palette = sns.color_palette('colorblind', n_colors=max(8, n_clusters or 8)).as_hex()
                            except Exception:
                                palette = None
                        else:
                            # unknown name — attempt to use matplotlib colormap by name
                            cmap = plt.get_cmap(pname)
                            cmap_colors = getattr(cmap, 'colors', None)
                            if cmap_colors is not None:
                                palette = list(cmap_colors)
                            else:
                                count = max(n_clusters or 20, 20)
                                palette = [cmap(i / float(count)) for i in range(count)]
                    else:
                        # Default behavior: prefer Okabe-Ito for small k, else tab20
                        okabe_ito = ['#E69F00', '#56B4E9', '#009E73', '#F0E442',
                                     '#0072B2', '#D55E00', '#CC79A7', '#000000']
                        if n_clusters is not None and n_clusters <= len(okabe_ito):
                            palette = okabe_ito[:n_clusters]
                        else:
                            cmap = plt.get_cmap('tab20')
                            cmap_colors = getattr(cmap, 'colors', None)
                            if cmap_colors is not None:
                                palette = list(cmap_colors)
                            else:
                                # sample n colors evenly from the colormap
                                count = max(n_clusters or 20, 20)
                                palette = [cmap(i / float(count)) for i in range(count)]
                except Exception:
                    # fallback: use matplotlib's tab10 samples
                    cmap = plt.get_cmap('tab10')
                    palette = [cmap(i % 10) for i in range(max(10, n_clusters or 10))]
            import matplotlib.colors as mcolors
            # Ensure colors are matplotlib color strings (hex) for link_color_func compatibility
            color_for_label = {lab: mcolors.to_hex(palette[(lab - 1) % len(palette)]) for lab in
                               range(1, n_clusters + 1)}

            # link_color_func uses node id (int) and should return color
            def link_color_func(node_id):
                lab = node_cluster.get(node_id, None)
                return color_for_label[lab] if lab is not None else '0.5'  # gray for mixed nodes

            dendro_kwargs['link_color_func'] = link_color_func

        else:
            # threshold coloring (default behavior)
            if color_threshold is not None:
                dendro_kwargs['color_threshold'] = color_threshold

        # Always show labels, with chosen coloring behavior
        dn = dendrogram(linkage_matrix, **dendro_kwargs)

        # If flat coloring, also color the leaf labels to make clusters visually distinct
        if color_by == 'flat':
            try:
                ax = plt.gca()
                # dn['leaves'] gives leaf indices in plotting order
                leaves = dn.get('leaves', None)
                if leaves is not None:
                    # yticklabels correspond to leaves for orientation='right'
                    yticklabels = ax.get_yticklabels()
                    for i, leaf_idx in enumerate(leaves):
                        if i < len(yticklabels):
                            lab = flat_labels[leaf_idx]
                            col = color_for_label.get(lab, '0.5')
                            # matplotlib may use RGBA tuples; set_color accepts them
                            yticklabels[i].set_color(col)

                    # Recolor link segments robustly by matching dendrogram coordinate
                    # pairs (icoord/dcoord) returned by scipy's dendrogram. For each
                    # plotted link (one per icoord/dcoord), if any of its plotting
                    # coordinates touches a leaf position we recolor that link to
                    # the corresponding leaf's cluster color. This avoids fragile
                    # float-equality checks against tick positions alone.
                    try:
                        icoords = dn.get('icoord', [])
                        dcoords = dn.get('dcoord', [])
                        color_list = dn.get('color_list', [])

                        # Map plotted leaf order to their y-positions (orientation='right')
                        leaf_positions = [lbl.get_position()[1] for lbl in yticklabels]

                        # Iterate over each plotted link coord set and see if it touches
                        # any leaf position. If so, pick that leaf's color.
                        for idx, (ico, dco) in enumerate(zip(icoords, dcoords)):
                            # ico/dco are length-4 coordinate lists (plot coords)
                            # Check if any value in ico is close to a leaf position
                            assigned_color = None
                            for li, leaf_pos in enumerate(leaf_positions):
                                # use a reasonable tolerance in plotting coords
                                if any(abs(float(v) - float(leaf_pos)) < 1e-3 for v in ico):
                                    # leaf index li corresponds to leaves[li]
                                    if li < len(leaves):
                                        lab = flat_labels[leaves[li]]
                                        assigned_color = color_for_label.get(lab, None)
                                        break

                            if assigned_color is None:
                                # no leaf touched; skip recolor for this link
                                continue

                            # Find the matching Line2D object on the axes by comparing
                            # its x/y data to the coord pair (allow swapped coords
                            # depending on orientation). Use a tolerant allclose.
                            for line in ax.get_lines():
                                try:
                                    xdata = np.asarray(line.get_xdata(), dtype=float)
                                    ydata = np.asarray(line.get_ydata(), dtype=float)
                                except Exception:
                                    continue

                                # Two possible orientations: (ico -> x, dco -> y) or swapped.
                                if (xdata.size == 4 and ydata.size == 4 and
                                        (np.allclose(xdata, ico, atol=1e-3) and np.allclose(ydata, dco, atol=1e-3)) or
                                        (np.allclose(xdata, dco, atol=1e-3) and np.allclose(ydata, ico, atol=1e-3))):
                                    try:
                                        line.set_color(assigned_color)
                                    except Exception:
                                        pass
                                    break
                    except Exception:
                        # Coloring links is an enhancement; silently continue on any error
                        pass

                # Add a legend mapping colors to cluster ids
                import matplotlib.patches as mpatches
                handles = []
                for lab, col in color_for_label.items():
                    handles.append(mpatches.Patch(color=col, label=f'Cluster {lab}'))
                # place legend on the right
                ax.legend(handles=handles, title='Flat clusters', bbox_to_anchor=(1.02, 1), loc='upper left')
            except Exception:
                # Fail silently on any plotting oddities; colors are an enhancement only
                pass

        plt.title(title, fontsize=16, pad=20)
        plt.xlabel('Distance', fontsize=14)
        plt.ylabel('Entity Names', fontsize=14)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved dendrogram to {save_path}")
            print(f"  ({num_entities} entities shown with font size {font_size})")

        if show:
            plt.show()
        else:
            # Close the figure to avoid displaying it in non-interactive runs
            plt.close()

    def export_results(self, results, filename="analysis_results.json"):
        """Export analysis results to JSON"""
        export_data = {
            'full_clusters': {
                f'cluster_{k}': v for k, v in results['full_clusters'].items()
            },
            'category_clusters': {
                cat: {f'cluster_{k}': v for k, v in clusters.items()}
                for cat, clusters in results['category_clusters'].items()
            }
        }

        with open(filename, 'w', encoding='utf8') as f:
            json.dump(export_data, f, indent=2)

        print(f"\n✓ Results exported to {filename}")

    def analyze_feature_importance(self, cluster_id: int, clusters: Dict[int, List[str]]) -> Dict[str, float]:
        """
        Analyze feature importance for a given cluster.

        Feature importance is calculated by comparing the mean vector of the cluster
        with the mean vector of the entire dataset for each feature.

        Args:
            cluster_id: ID of the cluster to analyze
            clusters: Dictionary mapping cluster IDs to list of entity names

        Returns:
            Dictionary mapping feature names to their importance scores.
            Features with higher scores are more distinguishing for the cluster.
        """
        # Ensure the cluster_id exists
        if cluster_id not in clusters:
            raise ValueError(f"Cluster ID '{cluster_id}' not found in the clusters.")

        # Get the members of the cluster
        members = clusters[cluster_id]

        # Ensure there are members in the cluster
        if not members:
            raise ValueError(f"Cluster '{cluster_id}' is empty.")

        # Calculate the mean vector of the cluster
        cluster_vectors = np.array([self.normalized_data[name] for name in members])
        cluster_mean = np.mean(cluster_vectors, axis=0)

        # Calculate the mean vector of the entire dataset
        all_vectors = np.array(list(self.normalized_data.values()))
        overall_mean = np.mean(all_vectors, axis=0)

        # Calculate the feature importance score for each feature
        importance = {}
        for i, feature in enumerate(self.headers):
            # The absolute difference between cluster mean and overall mean
            importance[feature] = abs(cluster_mean[i] - overall_mean[i])

        # Sort the features by their importance scores in descending order
        sorted_importance = dict(sorted(importance.items(), key=lambda item: item[1], reverse=True))

        return sorted_importance

    # -------------------------------------------------------------------------
    # Matchmaker mode
    # -------------------------------------------------------------------------

    def _resolve_feature_weight_vector(
            self,
            feature_weights: Optional[Dict[str, float]] = None,
            category_weights: Optional[Dict[str, float]] = None,
    ) -> np.ndarray:
        """
        Build a per-feature weight vector from column and/or category weights.

        Unspecified features default to weight 1.0. Weights are normalized to sum to 1.
        """
        n_features = len(self.headers)
        weights = np.ones(n_features, dtype=float)

        if feature_weights:
            for name, w in feature_weights.items():
                if name not in self.headers:
                    raise ValueError(
                        f"Unknown feature '{name}' in feature_weights. "
                        f"Available: {self.headers}"
                    )
                weights[self.headers.index(name)] = float(w)

        if category_weights:
            if not self.has_categories:
                raise ValueError(
                    "category_weights requires category definitions. "
                    "Pass category_definitions to the constructor or call auto_detect_categories()."
                )
            for cat_name, cat_w in category_weights.items():
                if cat_name not in self.category_definitions:
                    raise ValueError(
                        f"Unknown category '{cat_name}' in category_weights. "
                        f"Available: {list(self.category_definitions.keys())}"
                    )
                ranges_def = self.category_definitions[cat_name]
                if (isinstance(ranges_def, (list, tuple)) and len(ranges_def) == 2
                        and isinstance(ranges_def[0], int)):
                    ranges = [tuple(ranges_def)]
                else:
                    ranges = [tuple(r) for r in ranges_def]
                for start_idx, end_idx in ranges:
                    for idx in range(max(0, int(start_idx)), min(n_features, int(end_idx))):
                        weights[idx] = float(cat_w)

        total = float(np.sum(weights))
        if total <= 0:
            raise ValueError("Feature weights must sum to a positive value.")
        return weights / total

    def _get_weighted_matrix(
            self,
            names: List[str],
            weight_vector: np.ndarray,
    ) -> np.ndarray:
        """Return (n_entities, n_features) matrix with weights applied."""
        matrix = np.array([self.normalized_data[name] for name in names], dtype=float)
        sqrt_w = np.sqrt(weight_vector)
        return matrix * sqrt_w

    def _pairwise_distances(
            self,
            matrix: np.ndarray,
            metric: str = 'euclidean',
    ) -> np.ndarray:
        """Full pairwise distance matrix for rows of matrix."""
        if len(matrix) <= 1:
            return np.zeros((len(matrix), len(matrix)))
        if metric == 'euclidean':
            return squareform(pdist(matrix, metric='euclidean'))
        if metric == 'cosine':
            dists = pdist(matrix, metric='cosine')
            return squareform(dists)
        raise ValueError(f"Unsupported metric '{metric}'. Use 'euclidean' or 'cosine'.")

    def _resolve_team_sizes(self, spec: MatchmakerSpec, pool_size: int) -> List[int]:
        """Determine per-team member counts from the spec."""
        if spec.team_sizes is not None:
            if len(spec.team_sizes) != spec.n_teams:
                raise ValueError(
                    f"team_sizes length ({len(spec.team_sizes)}) must equal n_teams ({spec.n_teams})"
                )
            sizes = list(spec.team_sizes)
        elif spec.team_size is not None:
            sizes = [spec.team_size] * spec.n_teams
        else:
            base, remainder = divmod(pool_size, spec.n_teams)
            if base == 0:
                raise ValueError(
                    f"Not enough entities ({pool_size}) for {spec.n_teams} teams."
                )
            sizes = [base + (1 if i < remainder else 0) for i in range(spec.n_teams)]

        if sum(sizes) != pool_size:
            raise ValueError(
                f"Team sizes sum to {sum(sizes)} but entity pool has {pool_size} members. "
                f"Sizes: {sizes}"
            )
        if any(s <= 0 for s in sizes):
            raise ValueError(f"Each team must have at least one member. Sizes: {sizes}")
        return sizes

    def _build_entity_pool(self, spec: MatchmakerSpec) -> List[str]:
        """Resolve which entities participate in matchmaking."""
        if spec.entity_pool is not None:
            pool = list(spec.entity_pool)
        else:
            pool = list(self.normalized_data.keys())

        if spec.exclude_entities:
            exclude = set(spec.exclude_entities)
            pool = [n for n in pool if n not in exclude]

        missing = [n for n in pool if n not in self.normalized_data]
        if missing:
            raise ValueError(f"Entities not found in normalized data: {missing}")

        fixed_names = []
        if spec.fixed_assignments:
            for members in spec.fixed_assignments.values():
                fixed_names.extend(members)
            dup_fixed = {n for n in fixed_names if fixed_names.count(n) > 1}
            if dup_fixed:
                raise ValueError(f"Entities appear in multiple fixed_assignments: {dup_fixed}")
            missing_fixed = [n for n in fixed_names if n not in self.normalized_data]
            if missing_fixed:
                raise ValueError(f"Fixed-assignment entities not found: {missing_fixed}")

        return pool

    def _team_centroid(self, member_indices: List[int], matrix: np.ndarray) -> np.ndarray:
        if not member_indices:
            return np.zeros(matrix.shape[1])
        return np.mean(matrix[member_indices], axis=0)

    def _within_team_score(
            self,
            member_indices: List[int],
            matrix: np.ndarray,
            dist_matrix: np.ndarray,
            objective: str,
    ) -> float:
        """Score for a single team (lower is better for balanced/similar, higher for diverse)."""
        if len(member_indices) <= 1:
            return 0.0

        if objective == 'diverse':
            total = 0.0
            count = 0
            for i in range(len(member_indices)):
                for j in range(i + 1, len(member_indices)):
                    total += dist_matrix[member_indices[i], member_indices[j]]
                    count += 1
            return total / count if count else 0.0

        # similar: minimize average pairwise distance (compact team)
        total = 0.0
        count = 0
        for i in range(len(member_indices)):
            for j in range(i + 1, len(member_indices)):
                total += dist_matrix[member_indices[i], member_indices[j]]
                count += 1
        return total / count if count else 0.0

    def _matchmake_objective(
            self,
            teams: List[List[int]],
            matrix: np.ndarray,
            dist_matrix: np.ndarray,
            objective: str,
    ) -> float:
        """
        Global objective across all teams (lower is better except diverse uses negation internally).
        """
        if objective == 'balanced':
            centroids = [self._team_centroid(t, matrix) for t in teams if t]
            if len(centroids) <= 1:
                return 0.0
            centroid_dists = pdist(np.array(centroids), metric='euclidean')
            return float(np.std(centroid_dists)) if len(centroid_dists) else 0.0

        if objective == 'similar':
            return sum(
                self._within_team_score(t, matrix, dist_matrix, 'similar')
                for t in teams if len(t) > 1
            )

        if objective == 'diverse':
            # maximize spread -> minimize negative spread
            spread = sum(
                self._within_team_score(t, matrix, dist_matrix, 'diverse')
                for t in teams if len(t) > 1
            )
            return -spread

        raise ValueError(f"Unknown objective '{objective}'")

    def _greedy_initial_teams(
            self,
            names: List[str],
            team_sizes: List[int],
            matrix: np.ndarray,
            dist_matrix: np.ndarray,
            objective: str,
            fixed_assignments: Optional[Dict[int, List[str]]] = None,
            rng: random.Random = None,
    ) -> List[List[int]]:
        """Build an initial team partition using a greedy heuristic."""
        rng = rng or random.Random()
        name_to_idx = {n: i for i, n in enumerate(names)}
        teams: List[List[int]] = [[] for _ in team_sizes]
        assigned = set()

        if fixed_assignments:
            for team_id, members in fixed_assignments.items():
                if team_id < 1 or team_id > len(teams):
                    raise ValueError(
                        f"fixed_assignments team id {team_id} out of range 1..{len(teams)}"
                    )
                for name in members:
                    if name not in name_to_idx:
                        raise ValueError(f"Fixed entity '{name}' not in matchmaking pool")
                    idx = name_to_idx[name]
                    if idx in assigned:
                        raise ValueError(f"Entity '{name}' assigned more than once")
                    if len(teams[team_id - 1]) >= team_sizes[team_id - 1]:
                        raise ValueError(
                            f"Team {team_id} exceeds capacity {team_sizes[team_id - 1]}"
                        )
                    teams[team_id - 1].append(idx)
                    assigned.add(idx)

        unassigned = [i for i in range(len(names)) if i not in assigned]

        if objective == 'balanced':
            # Snake draft on weighted strength (L2 norm of weighted vector)
            strengths = [float(np.linalg.norm(matrix[i])) for i in unassigned]
            order = [unassigned[i] for i in np.argsort(strengths)[::-1]]
            team_order = list(range(len(teams)))
            direction = 1
            pos = 0
            for idx in order:
                while len(teams[team_order[pos]]) >= team_sizes[team_order[pos]]:
                    pos = (pos + 1) % len(teams)
                teams[team_order[pos]].append(idx)
                if len(teams[team_order[pos]]) >= team_sizes[team_order[pos]]:
                    if direction == 1:
                        if pos == len(teams) - 1:
                            direction = -1
                        else:
                            pos += 1
                    else:
                        if pos == 0:
                            direction = 1
                        else:
                            pos -= 1
        elif objective == 'similar':
            # Seed: pick entity with highest average distance to others
            if unassigned:
                avg_dists = [np.mean(dist_matrix[i, unassigned]) for i in unassigned]
                seed_idx = unassigned[int(np.argmax(avg_dists))]
                teams[0].append(seed_idx)
                assigned.add(seed_idx)
                unassigned.remove(seed_idx)

            while unassigned:
                for t_idx, capacity in enumerate(team_sizes):
                    while len(teams[t_idx]) < capacity and unassigned:
                        if not teams[t_idx]:
                            pick = rng.choice(unassigned)
                        else:
                            # add entity closest to team centroid
                            centroid = self._team_centroid(teams[t_idx], matrix)
                            best_pick, best_dist = None, float('inf')
                            for cand in unassigned:
                                d = float(np.linalg.norm(matrix[cand] - centroid))
                                if d < best_dist:
                                    best_dist, best_pick = d, cand
                            pick = best_pick
                        teams[t_idx].append(pick)
                        unassigned.remove(pick)
                        assigned.add(pick)
        else:  # diverse
            while unassigned:
                for t_idx, capacity in enumerate(team_sizes):
                    while len(teams[t_idx]) < capacity and unassigned:
                        if not teams[t_idx]:
                            pick = rng.choice(unassigned)
                        else:
                            # add entity farthest from current team members
                            best_pick, best_dist = None, -1.0
                            for cand in unassigned:
                                min_d = min(dist_matrix[cand, m] for m in teams[t_idx])
                                if min_d > best_dist:
                                    best_dist, best_pick = min_d, cand
                            pick = best_pick
                        teams[t_idx].append(pick)
                        unassigned.remove(pick)
                        assigned.add(pick)

        return teams

    def _refine_teams_by_swaps(
            self,
            teams: List[List[int]],
            team_sizes: List[int],
            matrix: np.ndarray,
            dist_matrix: np.ndarray,
            objective: str,
            n_swaps: int,
            rng: random.Random,
    ) -> List[List[int]]:
        """Improve partition via random pairwise member swaps."""
        if n_swaps <= 0 or len(teams) < 2:
            return teams

        teams = [list(t) for t in teams]
        best_obj = self._matchmake_objective(teams, matrix, dist_matrix, objective)

        for _ in range(n_swaps):
            t_a, t_b = rng.sample(range(len(teams)), 2)
            if not teams[t_a] or not teams[t_b]:
                continue
            i = rng.choice(teams[t_a])
            j = rng.choice(teams[t_b])
            if i == j:
                continue

            teams[t_a] = [j if x == i else x for x in teams[t_a]]
            teams[t_b] = [i if x == j else x for x in teams[t_b]]

            if (len(teams[t_a]) != team_sizes[t_a] or len(teams[t_b]) != team_sizes[t_b]):
                teams[t_b] = [i if x == j else x for x in teams[t_b]]
                teams[t_a] = [j if x == i else x for x in teams[t_a]]
                continue

            new_obj = self._matchmake_objective(teams, matrix, dist_matrix, objective)
            if new_obj < best_obj:
                best_obj = new_obj
            else:
                teams[t_b] = [i if x == j else x for x in teams[t_b]]
                teams[t_a] = [j if x == i else x for x in teams[t_a]]

        return teams

    def matchmake(self, spec: MatchmakerSpec) -> Dict:
        """
        Form teams from entities using weighted features and a matchmaking objective.

        Args:
            spec: MatchmakerSpec with team counts, sizes, feature weights, objective, etc.

        Returns:
            Dictionary with:
              - teams: Dict[team_id -> List[entity_names]]
              - team_sizes: per-team capacity used
              - objective: optimization goal
              - objective_score: final score (lower is better)
              - team_stats: per-team summary (centroid, strength, internal cohesion)
              - feature_weights: resolved per-feature weights
              - metric: distance metric used
        """
        if not self.normalized_data:
            raise ValueError("No normalized data. Call normalize_all_data() first.")

        if spec.normalize_method:
            self.normalize_all_data(method=spec.normalize_method)

        if spec.n_teams < 1:
            raise ValueError("n_teams must be at least 1")

        pool = self._build_entity_pool(spec)
        weight_vector = self._resolve_feature_weight_vector(
            spec.feature_weights, spec.category_weights
        )

        team_sizes = self._resolve_team_sizes(spec, len(pool))
        names = pool
        matrix = self._get_weighted_matrix(names, weight_vector)
        dist_matrix = self._pairwise_distances(matrix, spec.metric)

        rng = random.Random(spec.random_seed)
        teams_idx = self._greedy_initial_teams(
            names, team_sizes, matrix, dist_matrix, spec.objective,
            fixed_assignments=spec.fixed_assignments, rng=rng,
        )
        teams_idx = self._refine_teams_by_swaps(
            teams_idx, team_sizes, matrix, dist_matrix,
            spec.objective, spec.refine_swaps, rng,
        )

        objective_score = self._matchmake_objective(
            teams_idx, matrix, dist_matrix, spec.objective
        )

        teams = {i + 1: [names[idx] for idx in team] for i, team in enumerate(teams_idx)}

        team_stats = {}
        for team_id, members in teams.items():
            indices = [names.index(m) for m in members]
            centroid = self._team_centroid(indices, matrix)
            cohesion = self._within_team_score(
                indices, matrix, dist_matrix,
                'similar' if spec.objective != 'diverse' else 'diverse'
            )
            team_stats[team_id] = {
                'members': members,
                'size': len(members),
                'strength': float(np.linalg.norm(centroid)),
                'centroid': centroid.tolist(),
                'internal_cohesion': float(cohesion),
            }

        print(f"\n{'=' * 80}")
        print("MATCHMAKER RESULTS")
        print(f"{'=' * 80}")
        print(f"  Objective: {spec.objective} ({spec.metric})")
        print(f"  Score: {objective_score:.6f} (lower is better)")
        print(f"  Teams: {spec.n_teams}  |  Sizes: {team_sizes}")
        if spec.feature_weights:
            print(f"  Feature weights: {spec.feature_weights}")
        if spec.category_weights:
            print(f"  Category weights: {spec.category_weights}")

        for team_id in sorted(teams.keys()):
            stats = team_stats[team_id]
            print(f"\n  Team {team_id} ({stats['size']} members, strength={stats['strength']:.4f}):")
            print(f"    {', '.join(stats['members'])}")
            print(f"    Internal cohesion: {stats['internal_cohesion']:.4f}")

        return {
            'teams': teams,
            'team_sizes': team_sizes,
            'objective': spec.objective,
            'objective_score': objective_score,
            'team_stats': team_stats,
            'feature_weights': {h: float(w) for h, w in zip(self.headers, weight_vector)},
            'metric': spec.metric,
        }

    def export_matchmake_results(self, results: Dict, filename: str = "matchmake_results.json"):
        """Export matchmaking results to JSON."""
        export_data = {
            'teams': {f'team_{k}': v for k, v in results['teams'].items()},
            'team_sizes': results['team_sizes'],
            'objective': results['objective'],
            'objective_score': results['objective_score'],
            'metric': results['metric'],
            'feature_weights': results['feature_weights'],
            'team_stats': {
                f'team_{k}': {
                    'members': v['members'],
                    'size': v['size'],
                    'strength': v['strength'],
                    'internal_cohesion': v['internal_cohesion'],
                }
                for k, v in results['team_stats'].items()
            },
        }
        with open(filename, 'w', encoding='utf8') as f:
            json.dump(export_data, f, indent=2)
        print(f"\n✓ Matchmake results exported to {filename}")

    def _compute_team_feature_means(
            self,
            results: Dict,
            features: List[str],
    ) -> Tuple[List[int], np.ndarray]:
        """Return (team_ids, means_matrix) where means_matrix shape is (n_teams, n_features)."""
        team_ids = sorted(results['teams'].keys())
        means_matrix = []
        for team_id in team_ids:
            members = results['teams'][team_id]
            row = []
            for feat in features:
                idx = self.headers.index(feat)
                vals = [self.normalized_data[m][idx] for m in members]
                row.append(float(np.mean(vals)))
            means_matrix.append(row)
        return team_ids, np.array(means_matrix, dtype=float)

    def plot_matchmake_teams(
            self,
            results: Dict,
            features: Optional[List[str]] = None,
            title: str = "Team Profiles",
            save_path: Optional[str] = None,
            show: bool = True,
            group_by: Literal['feature', 'team'] = 'feature',
    ):
        """
        Bar chart comparing team mean profiles on selected features.

        Args:
            results: Output from matchmake()
            features: Column names to plot (default: top 8 by weight)
            title: Chart title
            save_path: Optional PNG path
            show: Whether to display interactively
            group_by: 'feature' — x-axis is stat, bars grouped by team (default);
                      'team' — x-axis is team, bars grouped by stat
        """
        if features is None:
            weight_items = sorted(
                results['feature_weights'].items(), key=lambda x: x[1], reverse=True
            )
            features = [f for f, _ in weight_items[:8]]

        missing = [f for f in features if f not in self.headers]
        if missing:
            raise ValueError(f"Unknown features: {missing}")

        team_ids, means_matrix = self._compute_team_feature_means(results, features)
        n_teams = len(team_ids)
        n_feats = len(features)

        if group_by == 'feature':
            x = np.arange(n_feats)
            width = 0.8 / max(n_teams, 1)
            fig, ax = plt.subplots(figsize=(max(10, n_feats * 1.2), 6))
            colors = self._generate_distinct_colors(n_teams)

            for i, team_id in enumerate(team_ids):
                offset = (i - (n_teams - 1) / 2) * width
                ax.bar(
                    x + offset, means_matrix[i], width,
                    label=f'Team {team_id}', color=colors[i],
                )

            ax.set_xlabel('Feature')
            ax.set_xticks(x)
            ax.set_xticklabels(features, rotation=45, ha='right')
            ax.legend(title='Team')
        else:
            x = np.arange(n_teams)
            width = 0.8 / max(n_feats, 1)
            fig, ax = plt.subplots(figsize=(max(10, n_teams * 1.5), 6))
            colors = self._generate_distinct_colors(n_feats)

            for j, feat in enumerate(features):
                offset = (j - (n_feats - 1) / 2) * width
                ax.bar(
                    x + offset, means_matrix[:, j], width,
                    label=feat, color=colors[j],
                )

            ax.set_xlabel('Team')
            ax.set_xticks(x)
            ax.set_xticklabels([f'Team {tid}' for tid in team_ids])
            ax.legend(title='Feature', bbox_to_anchor=(1.02, 1), loc='upper left')

        ax.set_ylabel('Mean (normalized)')
        ax.set_title(title)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved team profile chart to {save_path}")

        if show:
            plt.show()
        else:
            plt.close()

    def plot_matchmake_team_charts(
            self,
            results: Dict,
            features: Optional[List[str]] = None,
            title_prefix: str = "Team Profiles",
            save_path_stem: Optional[str] = None,
            show: bool = False,
    ):
        """
        Generate both team-profile bar charts: grouped by stat and grouped by team.

        Args:
            results: Output from matchmake()
            features: Column names to plot (default: top 8 by weight)
            title_prefix: Base title for both charts
            save_path_stem: If set, saves ``{stem}_by_stat.png`` and ``{stem}_by_team.png``
            show: Whether to display the second chart interactively
        """
        by_stat_path = f"{save_path_stem}_by_stat.png" if save_path_stem else None
        by_team_path = f"{save_path_stem}_by_team.png" if save_path_stem else None

        self.plot_matchmake_teams(
            results,
            features=features,
            title=f"{title_prefix} (by stat)",
            save_path=by_stat_path,
            group_by='feature',
            show=False,
        )
        self.plot_matchmake_teams(
            results,
            features=features,
            title=f"{title_prefix} (by team)",
            save_path=by_team_path,
            group_by='team',
            show=show,
        )

    def collapse_single_names(self, names, rep_members, rep_names):
        if len(names) <= 1:
            linkage_matrix = np.zeros((0, 4))
            if len(names) == 1:
                clusters = {1: list(rep_members[0])}
            else:
                clusters = {}

            # Prepare plotting labels
            plot_names = []
            for rep, members in zip(rep_names, rep_members):
                if len(members) > 1:
                    plot_names.append(f"{rep} (+{len(members) - 1})")
                else:
                    plot_names.append(rep)

            return clusters, linkage_matrix, plot_names
        return None, None, None


def run_matchmaker(
        spec: MatchmakerSpec,
        plot_features: Optional[List[str]] = None,
        save_plot_path: Optional[str] = None,
        export_path: Optional[str] = "matchmake_results.json",
) -> Dict:
    """
    Run matchmaking on the module-level `analyzer` and optionally plot/export results.

    Args:
        spec: MatchmakerSpec configuration
        plot_features: Features to show in the team profile charts
        save_plot_path: Base path stem or ``.png`` path; saves both ``*_by_stat.png``
            and ``*_by_team.png`` (extension stripped if present)
        export_path: JSON export path (None to skip export)

    Returns:
        Results dict from analyzer.matchmake()
    """
    results = analyzer.matchmake(spec)

    if plot_features is not None or save_plot_path is not None:
        stem = save_plot_path
        if stem and stem.lower().endswith('.png'):
            stem = stem[:-4]
        analyzer.plot_matchmake_team_charts(
            results,
            features=plot_features,
            save_path_stem=stem,
            show=save_plot_path is None,
        )

    if export_path:
        analyzer.export_matchmake_results(results, export_path)

    return results


def feature_importance_analysis(num_clusters: int = 5, num_top_features: int = 10, num_characteristics: int = 5):
    print("\n\n" + "=" * 80)
    print("EXAMPLE 2: FEATURE IMPORTANCE ANALYSIS")
    print("=" * 80)
    print("\nAnalyzing which features make each cluster unique...")

    # Run comprehensive analysis
    results = analyzer.comprehensive_analysis(n_clusters=num_clusters, metric='euclidean')

    # Analyze feature importance for each cluster
    print("\n" + "=" * 80)
    print("FEATURE IMPORTANCE BY CLUSTER")
    print("=" * 80)

    for cluster_id in sorted(results['full_clusters'].keys()):
        members = results['full_clusters'][cluster_id]

        print(f"\n{'─' * 80}")
        print(f"CLUSTER {cluster_id} ({len(members)} members)")
        print(f"{'─' * 80}")

        # Show some example members
        display_members = members[:num_clusters]
        if len(members) > num_clusters:
            print(f"Example members: {', '.join(display_members)}... (+{len(members) - num_clusters} more)")
        else:
            print(f"Members: {', '.join(display_members)}")

        # Calculate feature importance
        importance = analyzer.analyze_feature_importance(cluster_id, results['full_clusters'])

        # Show top X distinguishing features
        print(f"\nTop {num_top_features} distinguishing features:")
        for i, (feature, score) in enumerate(list(importance.items())[:num_top_features], 1):
            print(f"  {i:2d}. {feature:20s}: {score:.4f}")

        # Calculate cluster mean for top features to show actual values
        cluster_vectors = np.array([analyzer.normalized_data[name] for name in members])
        cluster_mean = np.mean(cluster_vectors, axis=0)

        print(f"\nCluster {cluster_id} characteristics (top {num_characteristics} features):")
        top_x_features = list(importance.items())[:num_characteristics]
        for feature, _ in top_x_features:
            feature_idx = analyzer.headers.index(feature)
            mean_val = cluster_mean[feature_idx]
            print(f"  {feature}: normalized mean = {mean_val:.4f}")

    return results


def print_similar_entities(entity_name: str, top_n: int = 5, metric: str = "euclidean"):
    try:
        analyzer.find_similar_entities(entity_name, top_n=top_n, metric=metric)
    except ValueError as e:
        print(f"Error: {e}")


def print_compare_entities(first_entity_name: str, second_entity_name: str, top_n: int = 5, metric: str = "euclidean"):
    try:
        analyzer.compare_entities(first_entity_name, second_entity_name, top_n_features=top_n, metric=metric)
    except ValueError as e:
        print(f"Error: {e}")


def print_compare_entity_to_group(entity_name: str, group: List[str], top_n: int = 5, metric: str = "euclidean"):
    try:
        analyzer.compare_entity_to_group(entity_name, group, top_n_features=top_n, metric=metric)
    except ValueError as e:
        print(f"Error: {e}")


def print_compare_group_to_group(group_a: List[str], group_b: List[str], top_n: int = 5, metric: str = "euclidean"):
    try:
        analyzer.compare_group_to_group(group_a, group_b, top_n_features=top_n, metric=metric)
    except ValueError as e:
        print(f"Error: {e}")


def create_plot_dendrogram(title: str = "Dendrogram", save_path_name: str = None, num_clusters: int = 5,
                           per_category_dendrogram: bool = False):
    print("\n\n" + "=" * 80)
    print("GENERATING DENDROGRAM")
    print("=" * 80)

    # Default (average linkage) dendrogram
    analyzer.plot_dendrogram(
        results['full_linkage'],
        results['names'],
        title=title,
        save_path=f"{save_path_name}.png",
        show=False
    )

    # Custom-colored dendrogram by flat clusters
    try:
        # Prefer a colorblind-friendly base palette for small k, else use tab20
        okabe_ito = ['#E69F00', '#56B4E9', '#009E73', '#F0E442',
                     '#0072B2', '#D55E00', '#CC79A7', '#000000']
        if 7 <= len(okabe_ito):
            palette = okabe_ito * 4  # repeat to ensure enough colors if needed
        else:
            cmap = plt.get_cmap('tab20')
            cmap_colors = getattr(cmap, 'colors', None)
            if cmap_colors is not None:
                palette = list(cmap_colors)
            else:
                palette = [plt.get_cmap('tab20')(i % 20) for i in range(25)]

        analyzer.plot_dendrogram(
            results['full_linkage'],
            results['names'],
            title=f"{title} (Flat-cluster Colors)",
            save_path=f"{save_path_name}_custom.png",
            color_by='flat',
            n_clusters=num_clusters,
            palette=palette
        )
        print(f"✓ Saved custom-colored dendrogram to {save_path_name}_custom.png")
        # Also generate a version using the maximally-distinct palette for comparison
        try:
            analyzer.plot_dendrogram(
                results['full_linkage'],
                results['names'],
                title=f"{title} (Distinct Palette)",
                save_path=f"{save_path_name}_distinct.png",
                color_by='flat',
                n_clusters=num_clusters,
                palette_name='distinct'
            )
            print(f"✓ Saved distinct-palette dendrogram to {save_path_name}_distinct.png")
        except Exception as e:
            print(f"Error generating distinct-palette dendrogram: {e}")
    except Exception as e:
        print(f"Error generating custom-colored dendrogram: {e}")

    # Generate per-category dendrograms (if categories exist)
    # Set this flag to False to skip creating per-category dendrogram PNGs
    generate_category_dendrograms = per_category_dendrogram
    if analyzer.has_categories and generate_category_dendrograms:
        try:
            okabe_ito = ['#E69F00', '#56B4E9', '#009E73', '#F0E442',
                         '#0072B2', '#D55E00', '#CC79A7', '#000000']
            palette = okabe_ito * 4
        except Exception:
            palette = None

        for category, pair in results.get('category_linkage', {}).items():
            try:
                cat_linkage, cat_names = pair
                safe_cat = category.replace(' ', '_')
                fname_base = f"dendrogram_{safe_cat}"

                # Default dendrogram for the category
                analyzer.plot_dendrogram(
                    cat_linkage,
                    cat_names,
                    title=f"Stats - {category} (Category)",
                    save_path=f"{fname_base}.png",
                    show=False
                )

                # Flat-colored dendrogram for the category
                # determine n_clusters for coloring (fallback to 3)
                n_clusters_cat = 3
                if 'category_clusters' in results and category in results['category_clusters']:
                    n_clusters_cat = max(1, len(results['category_clusters'][category]))

                try:
                    analyzer.plot_dendrogram(
                        cat_linkage,
                        cat_names,
                        title=f"Stats - {category} (Flat-cluster Colors)",
                        save_path=f"{fname_base}_custom.png",
                        color_by='flat',
                        n_clusters=n_clusters_cat,
                        palette=palette,
                        show=False
                    )
                    print(f"✓ Saved custom-colored dendrogram to {fname_base}_custom.png")
                except Exception as e:
                    print(f"Error generating custom-colored dendrogram for {category}: {e}")

            except Exception as e:
                print(f"Error generating dendrograms for category '{category}': {e}")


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

    results = feature_importance_analysis()

    # ============================================================================
    # Additional Examples
    # ============================================================================

    # Find similar champions
    print("\n\n" + "=" * 80)
    print("FINDING SIMILAR CHAMPIONS")
    print("=" * 80)

    metric = 'euclidean'

    print_similar_entities('Aatrox', top_n=5, metric=metric)
    print_similar_entities('Rek\'Sai', top_n=5, metric=metric)
    print_similar_entities('Mordekaiser', top_n=5, metric=metric)

    print_compare_entities('Aatrox', 'Rek\'Sai', top_n=5, metric=metric)
    print_compare_entities('Aatrox', 'Mordekaiser', top_n=5, metric=metric)
    print_compare_entities('Rek\'Sai', 'Mordekaiser', top_n=5, metric=metric)
    print_compare_entity_to_group('Aatrox', ['Rek\'Sai', 'Mordekaiser'], top_n=3, metric=metric)
    print_compare_group_to_group(['Aatrox', 'Ahri'], ['Rek\'Sai', 'Mordekaiser'], top_n=3, metric=metric)

    analyzer.print_group_data(['Rek\'Sai', 'Mordekaiser'], group_name="Rek-Morde", top_n=5, print_all_features=False)

    # Plot dendrogram
    dendrogram_title = "Champion Dendrogram"
    save_path_name = "league_champion_dendrogram"
    n_clusters = 8

    create_plot_dendrogram(dendrogram_title, save_path_name, n_clusters)

    # Export results
    results_file_path = "champion_analysis_results.json"
    analyzer.export_results(results, results_file_path)

    # ============================================================================
    # EXAMPLE 3: Matchmaker mode — Hunt Showdown 1896
    # ============================================================================
    print("\n\n" + "=" * 80)
    print("EXAMPLE 3: MATCHMAKER — HUNT SHOWDOWN 1896 BALANCED TRIOS")
    print("=" * 80)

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
            'Extract Rate': 0.3,  # down-weight stealth for combat-focused lobbies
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
    print("6. ✓ Matchmaker: Hunt Showdown 1896 balanced team formation")
    print("7. ✓ Weighted combat stats (KDR, Win Rate, Headshot Pct)")

    print("\nGenerated Files:")
    print("- Dendrogram visualization")
    print("- Analysis results JSON")
    print("- Hunt Showdown team charts (by stat and by team) and JSON export")