import csv
import json
import os
import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from scipy.spatial.distance import pdist
from typing import Any, Dict, List, Set, Tuple, Optional, Union

import config as _config

class MultiDimensionalAnalyzer:
    """
    Generalized multi-dimensional vector analyzer for clustering and similarity analysis

    Works with any CSV data where:
    - First column: Entity names (e.g., people, champions, products)
    - Remaining columns: Numerical features

    Can optionally divide features into categories for category-specific analysis
    """

    def __init__(self, category_definitions: Optional[Dict[str, Any]] = None):
        """
        Args:
            category_definitions: Optional dict mapping a category name to one or more
                column selectors.  A selector can be any of the following types, or a
                *list* that mixes them freely:

                * ``int``   – a single column position (0-based, after the name column).
                              e.g. ``3`` selects only feature at index 3.
                * ``str``   – a CSV header name.
                              e.g. ``'Gold'`` selects the column whose header is "Gold".
                * ``range`` – a Python range object.
                              e.g. ``range(0, 5)`` selects features 0-4.
                * ``tuple`` – ``(start, end)`` or ``(start, end, step)`` – behaves like
                              ``range(*tuple)``, so any tuple size ≥ 2 is accepted.
                              e.g. ``(0, 10, 2)`` selects every other feature 0,2,4,6,8.

                Examples::

                    # Single integer-range tuple (classic behaviour)
                    {'Offense': (0, 5)}

                    # Tuple with step
                    {'EvenFeatures': (0, 20, 2)}

                    # Header names
                    {'Economy': ['Gold', 'Silver', 'Income']}

                    # Mixed list: a range tuple + header names + single position
                    {'Mixed': [(0, 5), 'Armor', 7, range(10, 15)]}

                    # Multiple disjoint ranges (classic multiple-range behaviour)
                    {'Economy': [(0, 5), (25, 30)]}

                If None, categories are auto-inferred after loading data.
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

        filepath = os.path.join(_config.INPUT_DIR, filename)
        with open(filepath, 'r', encoding='utf8') as csv_file:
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

    def load_data_from_dict(self, data: Dict[str, List[float]], headers: List[str]):
        """
        Load entity data directly from a dictionary instead of a CSV file.

        Args:
            data: Mapping of entity name -> list of numeric feature values.
                  All lists must have the same length as *headers*.
            headers: List of feature/column names (must not include the entity
                     name column).

        Example::

            analyzer.load_data_from_dict(
                data={
                    'Alice': [1200, 0.58, 42],
                    'Bob':   [980,  0.47, 38],
                },
                headers=['MMR', 'Win Rate', 'Rank'],
            )
        """
        if not headers:
            raise ValueError("headers must be a non-empty list of feature names.")
        if not data:
            raise ValueError("data must be a non-empty dict of entity -> feature list.")

        n = len(headers)
        clean_data: Dict[str, List[float]] = {}
        for name, vector in data.items():
            if len(vector) != n:
                raise ValueError(
                    f"Entity '{name}' has {len(vector)} features but {n} headers were provided."
                )
            try:
                clean_data[name.strip()] = [float(v) for v in vector]
            except (TypeError, ValueError) as exc:
                print(f"Warning: Skipping '{name}' – could not convert values: {exc}")

        self.data = clean_data
        self.headers = list(headers)

        print(f"✓ Loaded {len(clean_data)} entities with {len(headers)} features")

        if self._categories_arg_was_none:
            total_features = len(self.headers)
            if total_features <= 3:
                num = 1
            else:
                num = min(12, max(2, total_features // 5))
            print(f"  No category definitions provided -> auto-inferring {num} categories")
            self.auto_detect_categories(num_categories=num)
        elif self.has_categories:
            print(f"  Categories: {list(self.category_definitions.keys())}")
            self._extract_category_vectors()
        else:
            print(f"  No categories defined - treating all features as one group")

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

    def _resolve_single_spec(self, spec: Any) -> List[int]:
        """
        Resolve one atomic selector to a list of 0-based feature indices.

        Supported selector types
        ------------------------
        int           – single column index
        str           – column header name (looked up in ``self.headers``)
        range         – Python range object
        tuple         – (start,) , (start, end) or (start, end, step) —
                        passed to ``range(*spec)``, so any tuple size ≥ 1 works.
        """
        n = len(self.headers)

        if isinstance(spec, int):
            if spec < 0:
                spec = n + spec
            if not (0 <= spec < n):
                raise ValueError(
                    f"Column index {spec} is out of range for {n} features."
                )
            return [spec]

        if isinstance(spec, str):
            if spec not in self.headers:
                raise ValueError(
                    f"Header name '{spec}' not found. Available headers: {self.headers}"
                )
            return [self.headers.index(spec)]

        if isinstance(spec, range):
            indices = [i for i in spec if 0 <= i < n]
            return indices

        if isinstance(spec, tuple):
            if len(spec) == 0:
                return []
            # Distinguish between a tuple-of-specs (e.g. list of mixed items passed
            # as a tuple) and a range-like tuple of ints.
            # We treat it as range-like if ALL elements are ints.
            if all(isinstance(x, int) for x in spec):
                r = range(*spec)
                return [i for i in r if 0 <= i < n]
            else:
                # Treat each element as its own sub-spec (recursive)
                result: List[int] = []
                seen: Set[int] = set()
                for sub in spec:
                    for idx in self._resolve_single_spec(sub):
                        if idx not in seen:
                            seen.add(idx)
                            result.append(idx)
                return result

        raise TypeError(
            f"Unsupported category selector type {type(spec).__name__!r}: {spec!r}. "
            "Use int, str, range, or tuple."
        )

    def _resolve_category_indices(self, definition: Any) -> List[int]:
        """
        Resolve an entire category definition (which may be a single spec or a
        list/tuple of specs) to an ordered, deduplicated list of column indices.

        Handles:
          - single atomic spec (int / str / range / all-int tuple)
          - list of atomic specs  (order preserved, duplicates removed)
          - tuple that is itself a list of mixed specs (non-all-int tuple)
        """
        # A tuple of *all ints* is treated as a range spec, not as a list of specs.
        def _is_range_tuple(v: Any) -> bool:
            return isinstance(v, tuple) and bool(v) and all(isinstance(x, int) for x in v)

        # Wrap bare scalars / range objects / all-int tuples in a list so we can
        # iterate uniformly below.
        if isinstance(definition, (int, str, range)) or _is_range_tuple(definition):
            items = [definition]
        elif isinstance(definition, (list, tuple)):
            items = list(definition)
        else:
            items = [definition]

        result: List[int] = []
        seen: Set[int] = set()
        for item in items:
            for idx in self._resolve_single_spec(item):
                if idx not in seen:
                    seen.add(idx)
                    result.append(idx)
        return result

    def _extract_category_vectors(self):
        """Extract per-category vectors from full vectors using flexible column selectors."""
        for category, definition in self.category_definitions.items():
            indices = self._resolve_category_indices(definition)

            self.category_data[category] = {}
            for name, full_vector in self.data.items():
                self.category_data[category][name] = [full_vector[i] for i in indices if i < len(full_vector)]

            print(
                f"  ✓ Extracted '{category}' vectors: {len(indices)} feature(s) "
                f"→ indices {indices[:8]}{'...' if len(indices) > 8 else ''}"
            )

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

        # Resolve n_clusters to a concrete integer before calling fcluster
        if n_clusters is None:
            n_clusters = self._auto_detect_k(
                linkage_matrix,
                max_k=min(len(names), max(2, int(np.sqrt(len(names))))),
            )

        # Form flat clusters on the representative items
        cluster_labels = fcluster(linkage_matrix, int(n_clusters), criterion='maxclust')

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
        cluster_labels = fcluster(linkage_matrix, int(n_clusters), criterion='maxclust')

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
            elif metric == 'partwise':
                score = 0.0
                for i, feat in enumerate(self.headers):
                    a_val = float(target_vector[i])
                    b_val = float(vec[i])
                    diff = abs(a_val - b_val)
                    score += diff
                scores.append((name, float(score)))
            else:
                raise ValueError(f"Unsupported metric '{metric}'. Use 'cosine', 'euclidean' or 'partwise'.")

        # cosine: higher is better;
        # euclidean & partwise: lower is better;
        reverse = (metric == 'cosine')
        scores.sort(key=lambda x: x[1], reverse=reverse)

        if metric == 'cosine':
            label = "most similar"
        elif metric == 'euclidean':
            label = "closest (by distance)"
        elif metric == 'partwise':
            label = "closest (by partwise difference)"
        else:
            label = "unknown"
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
        if metric not in ('cosine', 'euclidean', 'partwise'):
            raise ValueError(f"metric must be 'cosine', 'euclidean' or 'partwise', got '{metric}'")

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

        elif metric == 'euclidean':
            overall_score = float(np.linalg.norm(vec_a - vec_b))

        elif metric == 'partwise' :
            overall_score = 0.0
            for i, feat in enumerate(self.headers):
                a_val = float(vec_a[i])
                b_val = float(vec_b[i])
                diff = abs(a_val - b_val)
                overall_score += diff

        else:
            raise ValueError(f"Unsupported metric '{metric}'. Use 'cosine', 'euclidean' or 'partwise'.")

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
        elif metric == 'euclidean':  # euclidean: contribution of each feature is its squared difference
            for i, feat in enumerate(self.headers):
                contrib = (vec_a[i] - vec_b[i]) ** 2  # positive; larger = more distance
                per_feature_contribs.append((feat, float(vec_a[i]), float(vec_b[i]), float(contrib)))
        elif metric == 'partwise':
            for i, feat in enumerate(self.headers):
                contrib = abs(vec_a[i] - vec_b[i])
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
            elif metric == 'euclidean':
                s = float(np.linalg.norm(vec_a - v))
            elif metric == 'partwise':
                s = float(sum(abs(vec_a[i] - v[i]) for i in range(len(vec_a))))
            else:
                s = float(np.linalg.norm(vec_a - v))
            sims.append((name, s))

        # cosine: higher is better; euclidean & partwise: lower is better
        sims.sort(key=lambda x: x[1], reverse=(metric == 'cosine'))
        rank = next((i for i, (name, _) in enumerate(sims, start=1) if name == b), None)

        # Human-friendly explanation
        if metric == 'cosine':
            score_label = 'cosine similarity'
            better_label = 'higher'
            contrib_label = 'contribution to cosine'
        elif metric == 'euclidean':
            score_label = 'euclidean distance'
            better_label = 'lower'
            contrib_label = 'squared difference (contribution to distance)'
        else:  # partwise
            score_label = 'partwise distance'
            better_label = 'lower'
            contrib_label = 'partwise difference (contribution to distance)'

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
        if metric not in ('cosine', 'euclidean', 'partwise'):
            raise ValueError(f"metric must be 'cosine', 'euclidean' or 'partwise', got '{metric}'")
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
        elif metric == 'euclidean':
            overall_score = float(np.linalg.norm(vec_entity - centroid))
        elif metric == 'partwise':
            overall_score = 0.0
            for i, feat in enumerate(self.headers):
                a_val = float(vec_entity[i])
                b_val = float(centroid[i])
                diff = abs(a_val - b_val)
                overall_score += diff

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
        elif metric == 'euclidean':
            for i, feat in enumerate(self.headers):
                contrib = (vec_entity[i] - centroid[i]) ** 2
                per_feature_contribs.append((feat, float(vec_entity[i]), float(centroid[i]), float(contrib)))
        elif metric == 'partwise':
            for i, feat in enumerate(self.headers):
                contrib = abs(vec_entity[i] - centroid[i])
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
                elif metric == 'euclidean':
                    cat_score = float(np.linalg.norm(va - cat_centroid))
                elif metric == 'partwise':
                    cat_score = 0.0
                    for i, feat in enumerate(self.headers):
                        a_val = float(va[i])
                        b_val = float(cat_centroid[i])
                        diff = abs(a_val - b_val)
                        cat_score += diff

                category_scores[cat] = cat_score

        # Neighbor rank: rank of the entity vs ALL other entities relative to the centroid
        sims = []
        for name, vec in self.normalized_data.items():
            v = np.array(vec, dtype=float)
            nv = np.linalg.norm(v)
            if metric == 'cosine':
                s = float(np.dot(centroid, v) / (norm_c * nv)) if norm_c > 0 and nv > 0 else 0.0
            elif metric == 'euclidean':
                s = float(np.linalg.norm(centroid - v))
            elif metric == 'partwise':
                s = 0.0
                for i, feat in enumerate(self.headers):
                    a_val = float(centroid[i])
                    b_val = float(vec[i])
                    diff = abs(a_val - b_val)
                    s += diff
            sims.append((name, s))

        sims.sort(key=lambda x: x[1], reverse=(metric == 'cosine'))
        rank = next((i for i, (name, _) in enumerate(sims, start=1) if name == entity_name), None)

        # Human-friendly output
        score_label = 'cosine similarity' if metric == 'cosine' else 'euclidean distance' if metric == 'euclidean' else 'partwise distance'
        contrib_label = 'contribution to cosine' if metric == 'cosine' else 'squared difference' if metric == 'euclidean' else 'partwise distance'
        better_label = 'higher' if metric == 'cosine' else 'lower' if metric == 'euclidean' else 'smaller'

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
        if metric not in ('cosine', 'euclidean', 'partwise'):
            raise ValueError(f"metric must be 'cosine', 'euclidean' or 'partwise', got '{metric}'")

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
        elif metric == 'euclidean':
            overall_score = float(np.linalg.norm(centroid_a - centroid_b))
        else:  # partwise
            overall_score = float(sum(abs(centroid_a[i] - centroid_b[i]) for i in range(len(centroid_a))))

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
        elif metric == 'euclidean':
            for i, feat in enumerate(self.headers):
                contrib = (centroid_a[i] - centroid_b[i]) ** 2
                per_feature_contribs.append((feat, float(centroid_a[i]), float(centroid_b[i]), float(contrib)))
        else:  # partwise
            for i, feat in enumerate(self.headers):
                contrib = abs(centroid_a[i] - centroid_b[i])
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
                elif metric == 'euclidean':
                    cat_score = float(np.linalg.norm(cat_centroid_a - cat_centroid_b))
                else:  # partwise
                    cat_score = float(sum(abs(cat_centroid_a[i] - cat_centroid_b[i])
                                         for i in range(len(cat_centroid_a))))
                category_scores[cat] = cat_score

        # Human-friendly output
        if metric == 'cosine':
            score_label = 'cosine similarity'
            contrib_label = 'contribution to cosine'
        elif metric == 'euclidean':
            score_label = 'euclidean distance'
            contrib_label = 'squared difference'
        else:  # partwise
            score_label = 'partwise distance'
            contrib_label = 'partwise difference'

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

    def feature_importance_analysis(self, num_clusters: int = 5, num_top_features: int = 10, num_characteristics: int = 5):
        """Run comprehensive analysis and print feature importance for each cluster."""
        print("\n\n" + "=" * 80)
        print("EXAMPLE 2: FEATURE IMPORTANCE ANALYSIS")
        print("=" * 80)
        print("\nAnalyzing which features make each cluster unique...")

        results = self.comprehensive_analysis(n_clusters=num_clusters, metric='euclidean')

        print("\n" + "=" * 80)
        print("FEATURE IMPORTANCE BY CLUSTER")
        print("=" * 80)

        for cluster_id in sorted(results['full_clusters'].keys()):
            members = results['full_clusters'][cluster_id]

            print(f"\n{'─' * 80}")
            print(f"CLUSTER {cluster_id} ({len(members)} members)")
            print(f"{'─' * 80}")

            display_members = members[:num_clusters]
            if len(members) > num_clusters:
                print(f"Example members: {', '.join(display_members)}... (+{len(members) - num_clusters} more)")
            else:
                print(f"Members: {', '.join(display_members)}")

            importance = self.analyze_feature_importance(cluster_id, results['full_clusters'])

            print(f"\nTop {num_top_features} distinguishing features:")
            for i, (feature, score) in enumerate(list(importance.items())[:num_top_features], 1):
                print(f"  {i:2d}. {feature:20s}: {score:.4f}")

            cluster_vectors = np.array([self.normalized_data[name] for name in members])
            cluster_mean = np.mean(cluster_vectors, axis=0)

            print(f"\nCluster {cluster_id} characteristics (top {num_characteristics} features):")
            top_x_features = list(importance.items())[:num_characteristics]
            for feature, _ in top_x_features:
                feature_idx = self.headers.index(feature)
                mean_val = cluster_mean[feature_idx]
                print(f"  {feature}: normalized mean = {mean_val:.4f}")

        return results

    def print_similar_entities(self, entity_name: str, top_n: int = 5, metric: str = "euclidean"):
        """Find and print the most similar entities to the given entity."""
        try:
            self.find_similar_entities(entity_name, top_n=top_n, metric=metric)
        except ValueError as e:
            print(f"Error: {e}")

    def print_compare_entities(self, first_entity_name: str, second_entity_name: str, top_n: int = 5, metric: str = "euclidean"):
        """Compare two entities and print the results."""
        try:
            self.compare_entities(first_entity_name, second_entity_name, top_n_features=top_n, metric=metric)
        except ValueError as e:
            print(f"Error: {e}")

    def print_compare_entity_to_group(self, entity_name: str, group: List[str], top_n: int = 5, metric: str = "euclidean"):
        """Compare an entity to a group and print the results."""
        try:
            self.compare_entity_to_group(entity_name, group, top_n_features=top_n, metric=metric)
        except ValueError as e:
            print(f"Error: {e}")

    def print_compare_group_to_group(self, group_a: List[str], group_b: List[str], top_n: int = 5, metric: str = "euclidean"):
        """Compare two groups and print the results."""
        try:
            self.compare_group_to_group(group_a, group_b, top_n_features=top_n, metric=metric)
        except ValueError as e:
            print(f"Error: {e}")

    def export_results(self, results, filename="analysis_results.json"):
        """Export analysis results to JSON, including sub-clusters when present."""

        def _serialise_subcluster_node(node: Dict[str, Any]) -> Dict[str, Any]:
            """Recursively convert a subcluster tree node to a JSON-safe dict."""
            return {
                'members': node['members'],
                'subclusters': {
                    str(sid): _serialise_subcluster_node(child)
                    for sid, child in node.get('subclusters', {}).items()
                }
            }

        export_data: Dict[str, Any] = {
            'full_clusters': {
                f'cluster_{k}': v for k, v in results['full_clusters'].items()
            },
            'category_clusters': {
                cat: {f'cluster_{k}': v for k, v in clusters.items()}
                for cat, clusters in results['category_clusters'].items()
            },
        }

        # Include sub-cluster hierarchy when it has been computed
        if 'subcluster_tree' in results and results['subcluster_tree']:
            export_data['subcluster_tree'] = {
                f'cluster_{cid}': _serialise_subcluster_node(node)
                for cid, node in results['subcluster_tree'].items()
            }

        os.makedirs(_config.OUTPUT_DIR, exist_ok=True)
        filepath = os.path.join(_config.OUTPUT_DIR, filename)
        with open(filepath, 'w', encoding='utf8') as f:
            json.dump(export_data, f, indent=2)

        print(f"\n✓ Results exported to {filepath}")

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

    def cluster_entities(self, n_clusters=4, metric='cosine', linkage_method='average'):
        """
        Alias for cluster_full_vectors.  Provided so that callers that check for
        this method name (e.g. older wizard versions) work correctly.

        Args:
            n_clusters: Number of clusters to create
            metric: 'cosine', 'euclidean', etc.
            linkage_method: 'average', 'complete', 'single', 'ward'

        Returns:
            clusters: Dict[cluster_id -> List[names]]
            linkage_matrix: For dendrogram visualization
            plot_names: List of entity names (with multiplicity annotations)
        """
        return self.cluster_full_vectors(
            n_clusters=n_clusters,
            metric=metric,
            linkage_method=linkage_method,
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Sub-cluster helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _auto_detect_k(
        self,
        linkage_matrix: np.ndarray,
        max_k: Optional[int] = None,
        threshold: Optional[float] = None,
    ) -> int:
        """
        Automatically choose the number of flat clusters from a linkage matrix.

        Two strategies are combined:
        1. **Threshold-based**: if *threshold* is given, return the number of
           clusters formed when the dendrogram is cut at that height (i.e. the
           number of merges whose height exceeds *threshold*) plus 1.
        2. **Elbow / largest-gap**: find the merge step whose merge distance
           (height) is largest relative to its neighbours — the "elbow" in the
           dendrogram.  The cut is placed just below that merge, so the returned
           k is the number of clusters just before that large jump.

        Args:
            linkage_matrix: Scipy linkage matrix (n-1 × 4).
            max_k:          Upper bound on the returned k (defaults to n).
            threshold:      If provided, overrides the elbow heuristic and cuts
                            the tree at this height.

        Returns:
            Optimal (or threshold-based) number of clusters ≥ 1.
        """
        n = len(linkage_matrix) + 1  # number of original observations
        if max_k is None:
            max_k = n
        max_k = max(1, min(max_k, n))

        if threshold is not None:
            # Count how many merge heights exceed the threshold → those merges
            # happen *above* the cut, so k = number_above + 1.
            heights = linkage_matrix[:, 2]
            k = int(np.sum(heights > threshold)) + 1
            return max(1, min(k, max_k))

        # Elbow: look at the sorted merge heights (ascending order in linkage).
        heights = linkage_matrix[:, 2]
        if len(heights) < 2:
            return 1

        # Differences between consecutive merge heights (last merges first).
        # A large jump at position i means cutting there yields a good k.
        diffs = np.diff(heights)
        # We want the largest gap; that gap index corresponds to the merge step
        # where the gap occurs.  Cutting just before this merge gives:
        #   k = (n - 1 - argmax_gap)   where indices are 0-based in diffs.
        best_gap_idx = int(np.argmax(diffs))
        k = n - 1 - best_gap_idx  # number of clusters before the big merge
        k = max(2, min(k, max_k))
        return k

    def _build_tree_from_linkage(
        self,
        linkage_matrix: np.ndarray,
        names: List[str],
        depth: int,
        current_depth: int,
        path_label: str,
        global_linkage: Optional[np.ndarray] = None,
        global_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Recursively reconstruct the actual binary merge hierarchy from a linkage
        matrix, up to *depth* levels.

        When *global_linkage* and *global_names* are provided the method locates
        the subtree root for the *names* subset within the **global** tree and
        walks that, ensuring the hierarchy exactly matches the full dendrogram.
        Otherwise it falls back to the supplied *linkage_matrix* (which was
        recomputed on the subset alone and may differ).

        Args:
            linkage_matrix: Scipy linkage matrix (n-1 × 4) for the *names* subset.
                            Used only when *global_linkage* is not provided.
            names:          Leaf names for the subset (in linkage row order).
            depth:          Total number of hierarchical levels to build.
            current_depth:  Depth of *this* node (0-based).
            path_label:     Human-readable label for the current node.
            global_linkage: Optional full-dataset linkage matrix.
            global_names:   Optional list of all leaf names (index = linkage leaf id).

        Returns:
            A node dict ``{'members': [...], 'subclusters': {...}}``.
        """
        # ── Choose which linkage to walk ──────────────────────────────────────
        use_global = (
            global_linkage is not None
            and global_names is not None
            and len(global_names) >= len(names)
        )

        if use_global:
            lm = global_linkage
            all_names = global_names
            N = len(all_names)

            def _get_members_g(node_id: int) -> List[str]:
                if node_id < N:
                    return [all_names[node_id]]
                row = lm[node_id - N]
                return _get_members_g(int(row[0])) + _get_members_g(int(row[1]))

            target_set = set(names)

            def _find_subtree_root(node_id: int) -> int:
                """
                Walk down from *node_id* to find the highest node whose full
                member set equals *target_set*.  Returns that node_id.
                """
                if node_id < N:
                    return node_id
                members_here = set(_get_members_g(node_id))
                if members_here == target_set:
                    return node_id
                row = lm[node_id - N]
                left_id, right_id = int(row[0]), int(row[1])
                left_set = set(_get_members_g(left_id))
                right_set = set(_get_members_g(right_id))
                if target_set <= left_set:
                    return _find_subtree_root(left_id)
                if target_set <= right_set:
                    return _find_subtree_root(right_id)
                # target spans both children — this node is the root
                return node_id

            global_root = 2 * N - 2
            subtree_root = _find_subtree_root(global_root)

            def _build(node_id: int, cdepth: int, label: str) -> Dict[str, Any]:
                raw_members = _get_members_g(node_id)
                # Filter to only the members that belong to this sub-cluster
                members = [m for m in raw_members if m in target_set]
                node: Dict[str, Any] = {'members': members, 'subclusters': {}}

                if cdepth >= depth - 1 or node_id < N or len(members) <= 1:
                    return node

                row = lm[node_id - N]
                left_id = int(row[0])
                right_id = int(row[1])

                left_members = [m for m in _get_members_g(left_id) if m in target_set]
                right_members = [m for m in _get_members_g(right_id) if m in target_set]

                # Drop empty sides (can happen if the global tree mixes clusters)
                children = [(left_id, left_members), (right_id, right_members)]
                children = [(cid, cm) for cid, cm in children if cm]

                if len(children) < 2:
                    # Only one real side — descend without splitting
                    if children:
                        return _build(children[0][0], cdepth, label)
                    return node

                indent = "  " * (cdepth + 2)
                print(f"{indent}Sub-clusters at level {cdepth + 1}: 2 (dendrogram merge)")
                for sid, (child_id, child_members) in enumerate(children, start=1):
                    child_label = f"{label}.{sid}"
                    print(f"{indent}  [{child_label}] {len(child_members)} member(s): {', '.join(child_members)}")
                    node['subclusters'][sid] = _build(child_id, cdepth + 1, child_label)

                return node

            return _build(subtree_root, current_depth, path_label)

        # ── Fallback: use the locally-recomputed linkage ──────────────────────
        n = len(names)

        def _get_members(node_id: int) -> List[str]:
            if node_id < n:
                return [names[node_id]]
            row = linkage_matrix[node_id - n]
            return _get_members(int(row[0])) + _get_members(int(row[1]))

        def _build_local(node_id: int, cdepth: int, label: str) -> Dict[str, Any]:
            members = _get_members(node_id)
            node: Dict[str, Any] = {'members': members, 'subclusters': {}}

            if cdepth >= depth - 1 or node_id < n:
                return node

            row = linkage_matrix[node_id - n]
            left_id = int(row[0])
            right_id = int(row[1])

            left_members = _get_members(left_id)
            right_members = _get_members(right_id)

            indent = "  " * (cdepth + 2)
            print(f"{indent}Sub-clusters at level {cdepth + 1}: 2 (dendrogram merge)")
            for sid, (child_id, child_members) in enumerate(
                [(left_id, left_members), (right_id, right_members)], start=1
            ):
                child_label = f"{label}.{sid}"
                print(f"{indent}  [{child_label}] {len(child_members)} member(s): {', '.join(child_members)}")
                node['subclusters'][sid] = _build_local(child_id, cdepth + 1, child_label)

            return node

        root_id = 2 * n - 2
        return _build_local(root_id, current_depth, path_label)

    def _build_cluster_tree(
        self,
        members: List[str],
        data_source: Dict[str, List[float]],
        depth: int,
        current_depth: int,
        n_subclusters: Optional[int],
        max_subclusters_per_level: Union[int, str, None],
        subcluster_threshold: Optional[float],
        metric: str,
        linkage_method: str,
        path_label: str,
        mode: str = 'flat',
        global_linkage: Optional[np.ndarray] = None,
        global_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Recursively build a cluster tree to a given depth.

        Args:
            members:                  Entity names at this node.
            data_source:              Mapping of name -> feature vector.
            depth:                    Total number of hierarchical levels to build
                                      (1 = top-level only, 2 = top + one sub-level, …).
            current_depth:            Depth of *this* node (0-based; 0 = top level).
            n_subclusters:            Fixed number of child clusters, or ``None`` for
                                      auto-detection.
            max_subclusters_per_level: Hard cap on child clusters at every level.
                                      Pass an ``int`` to cap, ``'auto'`` or ``None``
                                      to leave uncapped.
            subcluster_threshold:     Dendrogram height threshold for auto-detection.
            metric:                   Pairwise distance metric.
            linkage_method:           Linkage algorithm.
            path_label:               Human-readable label for the current node used
                                      in progress output (e.g. ``'1.2'``).

        Returns:
            A node dict::

                {
                    'members':     [list of entity names],
                    'subclusters': {child_id: <node dict>, ...}   # empty at leaves
                }
        """
        node: Dict[str, Any] = {'members': list(members), 'subclusters': {}}

        # Stop recursing if we've reached the requested depth or the cluster is trivial.
        if current_depth >= depth - 1 or len(members) <= 1:
            return node

        # ── Build vectors for this subset ─────────────────────────────────────
        sub_vecs = np.array([data_source[m] for m in members], dtype=float)
        if np.any(~np.isfinite(sub_vecs)):
            sub_vecs = np.nan_to_num(sub_vecs, nan=0.0, posinf=0.0, neginf=0.0)

        if metric == 'cosine':
            sub_norms = np.linalg.norm(sub_vecs, axis=1, keepdims=True)
            zmask = (sub_norms == 0).flatten()
            if zmask.any():
                sub_vecs[zmask] += 1e-10

        # ── Build linkage ─────────────────────────────────────────────────────
        if linkage_method == 'ward':
            sub_linkage = linkage(sub_vecs, method='ward')
        else:
            sub_dists = pdist(sub_vecs, metric=metric)
            sub_dists = np.nan_to_num(sub_dists, nan=1.0, posinf=1.0, neginf=1.0)
            sub_linkage = linkage(sub_dists, method=linkage_method)

        # ── Dendrogram mode: walk actual merge tree ───────────────────────────
        if mode == 'dendrogram':
            return self._build_tree_from_linkage(
                sub_linkage, members, depth, current_depth, path_label,
                global_linkage=global_linkage,
                global_names=global_names,
            )

        # ── Determine k for this level ────────────────────────────────────────
        M = len(members)

        # Resolve the effective max cap for this level.
        if isinstance(max_subclusters_per_level, int):
            level_max_k = max(1, min(max_subclusters_per_level, M))
        else:
            # 'auto' or None → use sqrt heuristic as the natural upper bound
            level_max_k = min(M, max(2, int(np.sqrt(M))))

        if n_subclusters is not None:
            k = max(1, min(n_subclusters, level_max_k))
            k_src = f"stated={n_subclusters}, capped={level_max_k}"
        else:
            k = self._auto_detect_k(
                sub_linkage,
                max_k=level_max_k,
                threshold=subcluster_threshold,
            )
            k_src = (
                f"threshold={subcluster_threshold}"
                if subcluster_threshold is not None
                else f"elbow heuristic, max_k={level_max_k}"
            )

        k = min(k, M)

        indent = "  " * (current_depth + 2)
        if k <= 1 or M <= 1:
            # Everything stays in one child node — no further split worth making.
            node['subclusters'][1] = self._build_cluster_tree(
                members, data_source, depth, current_depth + 1,
                n_subclusters, max_subclusters_per_level,
                subcluster_threshold, metric, linkage_method,
                f"{path_label}.1",
                mode=mode,
                global_linkage=global_linkage if mode == 'dendrogram' else None,
                global_names=global_names if mode == 'dendrogram' else None,
            )
            print(f"{indent}Sub-clusters at level {current_depth + 1}: 1 (trivial)")
        else:
            sub_labels = fcluster(sub_linkage, k, criterion='maxclust')
            child_map: Dict[int, List[str]] = {}
            for m, sl in zip(members, sub_labels):
                child_map.setdefault(int(sl), []).append(m)
            print(f"{indent}Sub-clusters at level {current_depth + 1}: {len(child_map)} ({k_src})")

            for sid in sorted(child_map.keys()):
                child_members = child_map[sid]
                child_label = f"{path_label}.{sid}"
                print(f"{indent}  [{child_label}] {len(child_members)} member(s): {', '.join(child_members)}")
                node['subclusters'][sid] = self._build_cluster_tree(
                    child_members, data_source, depth, current_depth + 1,
                    n_subclusters, max_subclusters_per_level,
                    subcluster_threshold, metric, linkage_method,
                    child_label,
                    mode=mode,
                    global_linkage=global_linkage if mode == 'dendrogram' else None,
                    global_names=global_names if mode == 'dendrogram' else None,
                )

        return node

    def cluster_with_subclusters(
        self,
        n_clusters: Optional[int] = None,
        n_subclusters: Optional[int] = None,
        max_subclusters_per_level: Union[int, str, None] = None,
        depth: int = 2,
        cluster_threshold: Optional[float] = None,
        subcluster_threshold: Optional[float] = None,
        metric: str = 'cosine',
        linkage_method: str = 'average',
        use_normalized: bool = True,
        mode: str = 'flat',
    ) -> Dict[int, Dict[str, Any]]:
        """
        Cluster entities into a hierarchy of configurable depth.

        Parameters
        ----------
        n_clusters : int or None
            Number of top-level clusters.  ``None`` → auto-detect.
        n_subclusters : int or None
            Fixed number of child clusters at *every* sub-level, or ``None``
            to auto-detect independently for each node.
        max_subclusters_per_level : int, ``'auto'``, or None
            Hard cap on the number of child clusters allowed at **any** level
            below the top level.

            * ``int``    – cap each level at this many sub-clusters.
            * ``'auto'`` – cap derived from ``ceil(sqrt(node_size))`` (same as the
                           uncapped auto heuristic, but made explicit).
            * ``None``   – no extra cap beyond the auto heuristic (default).
        depth : int
            Total number of hierarchical levels to produce.

            * ``1`` – top-level clusters only (no sub-clusters).
            * ``2`` – top-level + one layer of sub-clusters  *(default)*.
            * ``3`` – top-level + two layers of sub-clusters.
            * … and so on.

            Nodes that are too small to split further stop recursing early.
        cluster_threshold : float or None
            Dendrogram height threshold for top-level auto-detection.
        subcluster_threshold : float or None
            Dendrogram height threshold for sub-level auto-detection.
        metric : str
            Pairwise distance metric (``'cosine'``, ``'euclidean'``, …).
        linkage_method : str
            Linkage algorithm (``'average'``, ``'ward'``, …).
        use_normalized : bool
            If ``True`` (default) cluster on normalized vectors; otherwise use
            raw vectors.
                        mode : str
            Sub-cluster splitting strategy:

            * ``'flat'`` *(default)* – original behaviour: use ``fcluster`` with
              ``maxclust`` at each level, grouping members into *k* flat buckets.
              Quick and controllable but collapses internal dendrogram branching.
            * ``'dendrogram'`` – walk the **actual binary merge tree** produced by
              the linkage algorithm, so every intermediate branch is preserved
              exactly as shown in the dendrogram.  This means sub-clusters of
              size 2 (or any internal node) are faithfully represented, e.g.
              ``(Ambessa, Lee Sin)`` forms its own node before merging with
              ``Shen``.  *n_subclusters*, *max_subclusters_per_level*, and
              *subcluster_threshold* are ignored in this mode; *depth* still
              controls how many levels to unroll.

        Returns
        -------
        dict
            Arbitrarily nested dict::

                {
                  cluster_id: {
                    'members':     [entity names at this node],
                    'subclusters': {
                      child_id: {
                        'members': [...],
                        'subclusters': { ... }   # empty at leaves
                      },
                      ...
                    }
                  },
                  ...
                }

        Examples
        --------
        Top-level only::

            analyzer.cluster_with_subclusters(depth=1)

        Two levels, auto k, max 5 sub-clusters per node::

            analyzer.cluster_with_subclusters(depth=2, max_subclusters_per_level=5)

        Three levels, fixed 4 top-level clusters, auto sub-clusters::

            analyzer.cluster_with_subclusters(n_clusters=4, depth=3)

        Three levels, fixed 4 top-level, max 3 sub-clusters per sub-level::

            analyzer.cluster_with_subclusters(n_clusters=4, depth=3, max_subclusters_per_level=3)
        """
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}.")
        if isinstance(max_subclusters_per_level, int) and max_subclusters_per_level < 1:
            raise ValueError(f"max_subclusters_per_level must be >= 1 when an int, got {max_subclusters_per_level}.")

        data_source = self.normalized_data if use_normalized else self.data
        if not data_source:
            raise ValueError("No data loaded. Call load_data_from_csv() or load_data_from_dict() first.")

        names = list(data_source.keys())
        vectors = np.array([data_source[n] for n in names], dtype=float)

        # ── Sanitise vectors ──────────────────────────────────────────────────
        if np.any(~np.isfinite(vectors)):
            vectors = np.nan_to_num(vectors, nan=0.0, posinf=0.0, neginf=0.0)

        if metric == 'cosine':
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            zero_mask = (norms == 0).flatten()
            if zero_mask.any():
                vectors[zero_mask] += 1e-10

        # ── Build top-level linkage ───────────────────────────────────────────
        if linkage_method == 'ward':
            top_linkage = linkage(vectors, method='ward')
        else:
            distances = pdist(vectors, metric=metric)
            distances = np.nan_to_num(distances, nan=1.0, posinf=1.0, neginf=1.0)
            top_linkage = linkage(distances, method=linkage_method)

        # ── Determine top-level k ─────────────────────────────────────────────
        N = len(names)
        if n_clusters is not None:
            k_top = max(1, min(n_clusters, N))
            print(f"  Top-level clusters: {k_top} (stated)")
        else:
            k_top = self._auto_detect_k(
                top_linkage,
                max_k=min(N, max(2, int(np.sqrt(N)))),
                threshold=cluster_threshold,
            )
            label = f"threshold={cluster_threshold}" if cluster_threshold is not None else "elbow heuristic"
            print(f"  Top-level clusters: {k_top} (auto-detected via {label})")

        depth_label = (
            "top-level only" if depth == 1
            else f"{depth - 1} sub-level{'s' if depth - 1 > 1 else ''}"
        )
        mscpl_label = (
            str(max_subclusters_per_level)
            if isinstance(max_subclusters_per_level, int)
            else ("auto" if max_subclusters_per_level == 'auto' else "uncapped")
        )
        print(f"  Depth: {depth} ({depth_label})  |  max sub-clusters/level: {mscpl_label}  |  mode: {mode}")

        # ── Form top-level flat clusters ──────────────────────────────────────
        if N <= 1:
            top_labels = np.ones(N, dtype=int)
        else:
            top_labels = fcluster(top_linkage, k_top, criterion='maxclust')

        top_cluster_map: Dict[int, List[str]] = {}
        for name, lbl in zip(names, top_labels):
            top_cluster_map.setdefault(int(lbl), []).append(name)

        # ── Recursively build sub-clusters ────────────────────────────────────
        print(f"\n{'=' * 80}")
        print("CLUSTERING WITH SUB-CLUSTERS")
        print(f"{'=' * 80}")

        result: Dict[int, Dict[str, Any]] = {}

        for cid in sorted(top_cluster_map.keys()):
            members = top_cluster_map[cid]
            print(f"\n  Cluster {cid}: {len(members)} member(s) → {', '.join(members)}")

            result[cid] = self._build_cluster_tree(
                members=members,
                data_source=data_source,
                depth=depth,
                current_depth=0,
                n_subclusters=n_subclusters,
                max_subclusters_per_level=max_subclusters_per_level,
                subcluster_threshold=subcluster_threshold,
                metric=metric,
                linkage_method=linkage_method,
                path_label=str(cid),
                mode=mode,
                global_linkage=top_linkage if mode == 'dendrogram' else None,
                global_names=names if mode == 'dendrogram' else None,
            )

        return result

    def print_subclusters(
        self,
        n_clusters: Optional[int] = None,
        n_subclusters: Optional[int] = None,
        max_subclusters_per_level: Union[int, str, None] = None,
        depth: int = 2,
        cluster_threshold: Optional[float] = None,
        subcluster_threshold: Optional[float] = None,
        metric: str = 'cosine',
        linkage_method: str = 'average',
        mode: str = 'flat',
    ) -> Dict[int, Dict[str, Any]]:
        """
        Convenience wrapper around :meth:`cluster_with_subclusters` that runs the
        analysis and pretty-prints a compact indented summary.

        Parameters
        ----------
        n_clusters : int or None
            Number of top-level clusters.  ``None`` → auto-detect.
        n_subclusters : int or None
            Fixed number of child clusters at every sub-level, or ``None`` for
            auto-detection.
        max_subclusters_per_level : int, ``'auto'``, or None
            Hard cap on child clusters at any level below the top level.
            See :meth:`cluster_with_subclusters` for full details.
        depth : int
            Total number of hierarchical levels (1 = top only, 2 = top + 1
            sub-level, 3 = top + 2 sub-levels, …).
        cluster_threshold : float or None
            Dendrogram height threshold for top-level auto-detection.
        subcluster_threshold : float or None
            Dendrogram height threshold for sub-level auto-detection.
        metric : str
            Pairwise distance metric.
        linkage_method : str
            Linkage algorithm.
        mode : str
            ``'flat'`` (default, original behaviour) or ``'dendrogram'`` to
            faithfully reflect the actual binary merge hierarchy.  See
            :meth:`cluster_with_subclusters` for full details.

        Returns
        -------
        dict
            The same nested dict returned by :meth:`cluster_with_subclusters`.
        """
        result = self.cluster_with_subclusters(
            n_clusters=n_clusters,
            n_subclusters=n_subclusters,
            max_subclusters_per_level=max_subclusters_per_level,
            depth=depth,
            cluster_threshold=cluster_threshold,
            subcluster_threshold=subcluster_threshold,
            metric=metric,
            linkage_method=linkage_method,
            mode=mode,
        )

        print(f"\n{'=' * 80}")
        print("SUB-CLUSTER SUMMARY")
        print(f"{'=' * 80}")

        def _print_node(node: Dict[str, Any], label: str, indent: str) -> None:
            members = node['members']
            sub = node['subclusters']
            member_str = ', '.join(members)
            if not sub:
                # Leaf node
                print(f"{indent}[{label}] ({len(members)} members): {member_str}")
            else:
                print(f"{indent}[{label}] ({len(members)} members total)")
                for sid in sorted(sub.keys()):
                    _print_node(sub[sid], f"{label}.{sid}", indent + "  └─ ")

        for cid in sorted(result.keys()):
            _print_node(result[cid], str(cid), "")

        return result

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