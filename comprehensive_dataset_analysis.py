"""
comprehensive_dataset_analysis.py
===================================
A self-contained, end-to-end analysis of any CSV dataset using
MultiDimensionalAnalyzer and Dendrogram.

Sections produced
-----------------
1.  Raw data dump                – every entity and its raw feature vector
2.  Formatted summary table      – mean / std / min / max / median per feature
3.  Global statistics            – dataset-level descriptive stats + outlier report
4.  Pairwise similarity          – most & least similar entity pairs (sample)
5.  Full clustering              – cluster assignments + per-cluster profiles
6.  Per-category clustering      – cluster assignments per semantic category
7.  Sub-cluster analysis         – hierarchical sub-clusters
8.  Cross-category patterns      – consistency scores between category clusterings
9.  Feature importance           – which features distinguish each cluster most
10. Heatmaps                     – correlation heatmap + cluster heatmap + similarity heatmap
11. Dendrograms                  – full + per-category coloured dendrograms
12. Auto-generated explanations  – natural-language narrative for every result

Primary entry-point
-------------------
Call ``run_comprehensive_analysis()`` with your configuration, e.g. from main.py::

    from comprehensive_dataset_analysis import run_comprehensive_analysis
    run_comprehensive_analysis(
        csv_file="my_data.csv",
        category_definitions=my_cats,
        n_clusters=6,
        metric='euclidean',
    )

All plots are saved to the ``output/`` folder defined in config.py.
"""

import io
import os
import sys
import textwrap
from typing import Dict, List, Optional, Tuple, Any, Union

import matplotlib
matplotlib.use('Agg')          # non-interactive backend – works without a display
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import pdist, squareform

import config as _config
from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer
from Dendrogram import Dendrogram


# ═══════════════════════════════════════════════════════════════════════════════
# TEE WRITER — mirrors stdout to a file simultaneously
# ═══════════════════════════════════════════════════════════════════════════════

class _TeeWriter:
    """
    Context manager that transparently duplicates all stdout writes to a file.
    Use as::

        with _TeeWriter(filepath):
            print("hello")   # appears on console AND in the file
    """

    def __init__(self, filepath: str, encoding: str = 'utf-8') -> None:
        self._filepath = filepath
        self._encoding = encoding
        self._file: Optional[io.TextIOWrapper] = None
        self._original_stdout = None

    # noinspection PyAttributeOutsideInit
    def __enter__(self) -> '_TeeWriter':
        os.makedirs(os.path.dirname(self._filepath) or '.', exist_ok=True)
        self._file = open(self._filepath, 'w', encoding=self._encoding)
        self._original_stdout = sys.stdout
        sys.stdout = self
        return self

    def __exit__(self, *_) -> None:
        sys.stdout = self._original_stdout
        if self._file:
            self._file.close()
            self._file = None

    # --- file-like interface (required by sys.stdout replacement) -------------

    def write(self, text: str) -> int:
        self._original_stdout.write(text)
        if self._file:
            self._file.write(text)
        return len(text)

    def flush(self) -> None:
        self._original_stdout.flush()
        if self._file:
            self._file.flush()

    @property
    def encoding(self) -> str:
        return self._encoding

# ═══════════════════════════════════════════════════════════════════════════════
# DEFAULT CONFIGURATION  (used when running this file directly)
# ═══════════════════════════════════════════════════════════════════════════════

_DEFAULT_CSV_FILE         = "patch_16.7.1_champStats.csv"
_DEFAULT_N_CLUSTERS       = 7
_DEFAULT_SUBCLUSTER_DEPTH = 3
_DEFAULT_METRIC           = 'euclidean'
_DEFAULT_NORM_METHOD      = 'minmax_positive'
_DEFAULT_SAMPLE_PAIRS     = 10
_DEFAULT_N_SUBCLUSTERS    = None
_DEFAULT_MAX_SUB_PER_LVL  = 4
_DEFAULT_DENDROGRAM_TITLE = "Dataset — Full Dendrogram"
_DEFAULT_DENDROGRAM_SAVE  = "analysis_full_dendrogram"

_DEFAULT_CATEGORY_DEFINITIONS = {
    'Health':        [(0, 2), (10, 12)],
    'Mana':          [(2, 4), (12, 14)],
    'Mobility':      (4, 5),
    'Defense':       (5, 9),
    'Attack Range':  (9, 10),
    'Attack':        (14, 18),
}

_CATEGORY_COLOR_PALETTE = [
    '#E69F00', '#56B4E9', '#009E73', '#F0E442',
    '#0072B2', '#D55E00', '#CC79A7', '#000000',
]

# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _banner(title: str, char: str = '=', width: int = 80) -> None:
    print(f"\n{char * width}")
    print(title.center(width))
    print(char * width)


def _sub_banner(title: str) -> None:
    print(f"\n{'─' * 80}")
    print(f"  {title}")
    print(f"{'─' * 80}")


def _wrap(text: str, indent: int = 2) -> str:
    prefix = ' ' * indent
    return textwrap.fill(text, width=100, initial_indent=prefix,
                         subsequent_indent=prefix)


def _ensure_output() -> None:
    os.makedirs(_config.OUTPUT_DIR, exist_ok=True)


def _save_fig(filename: str) -> None:
    path = os.path.join(_config.OUTPUT_DIR, filename)
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved  →  {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — RAW DATA DUMP
# ═══════════════════════════════════════════════════════════════════════════════

def _print_raw_data(az: MultiDimensionalAnalyzer, csv_file: str) -> None:
    _banner("SECTION 1 — RAW DATA DUMP")
    print(f"  Dataset  : {csv_file}")
    print(f"  Entities : {len(az.data)}")
    print(f"  Features : {len(az.headers)}")
    print(f"\n  {'Entity':<30} " + "  ".join(f"{h:>8}" for h in az.headers))
    print(f"  {'─' * 30} " + "  ".join("─" * 8 for _ in az.headers))
    for name in sorted(az.data.keys()):
        vec  = az.data[name]
        vals = "  ".join(f"{v:>8.2f}" for v in vec)
        print(f"  {name:<30} {vals}")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — FORMATTED FEATURE SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════

def _print_formatted_summary(az: MultiDimensionalAnalyzer) -> Dict[str, Dict[str, float]]:
    _banner("SECTION 2 — FORMATTED FEATURE SUMMARY TABLE")

    vectors = np.array(list(az.data.values()))
    stats: Dict[str, Dict[str, float]] = {}

    header = (f"  {'Feature':<28} {'Mean':>10} {'Std':>10} {'Min':>10} "
              f"{'Max':>10} {'Median':>10} {'Range':>10}")
    print(header)
    print(f"  {'─' * 28} {'─' * 10} {'─' * 10} {'─' * 10} "
          f"{'─' * 10} {'─' * 10} {'─' * 10}")

    for i, feat in enumerate(az.headers):
        col    = vectors[:, i]
        mean   = float(np.mean(col))
        std    = float(np.std(col))
        mn     = float(np.min(col))
        mx     = float(np.max(col))
        median = float(np.median(col))
        rng    = mx - mn
        stats[feat] = dict(mean=mean, std=std, min=mn, max=mx, median=median, range=rng)
        print(f"  {feat:<28} {mean:>10.3f} {std:>10.3f} {mn:>10.3f} "
              f"{mx:>10.3f} {median:>10.3f} {rng:>10.3f}")

    return stats


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — GLOBAL STATISTICS & OUTLIERS
# ═══════════════════════════════════════════════════════════════════════════════

def _print_global_statistics(az: MultiDimensionalAnalyzer,
                              feat_stats: Dict[str, Dict[str, float]]) -> None:
    _banner("SECTION 3 — GLOBAL STATISTICS & OUTLIER REPORT")

    vectors = np.array(list(az.data.values()))
    names   = list(az.data.keys())
    n_ent   = len(names)
    n_feat  = len(az.headers)

    print(f"  Total entities         : {n_ent}")
    print(f"  Total features         : {n_feat}")
    print(f"  Feature × entity matrix: {n_ent} × {n_feat}")

    by_std = sorted(feat_stats.items(), key=lambda x: x[1]['std'], reverse=True)
    print(f"\n  Top-5 most variable features (highest std):")
    for feat, s in by_std[:5]:
        print(f"    {feat:<30} std={s['std']:.4f}  range={s['range']:.4f}")

    print(f"\n  Top-5 least variable features (lowest std):")
    for feat, s in by_std[-5:]:
        print(f"    {feat:<30} std={s['std']:.4f}  range={s['range']:.4f}")

    norms       = np.linalg.norm(vectors, axis=1)
    norm_sorted = sorted(zip(names, norms), key=lambda x: x[1], reverse=True)
    print(f"\n  Top-5 entities by overall feature magnitude (raw L2 norm):")
    for n, v in norm_sorted[:5]:
        print(f"    {n:<30} L2={v:.2f}")
    print(f"\n  Bottom-5 entities by overall feature magnitude:")
    for n, v in norm_sorted[-5:]:
        print(f"    {n:<30} L2={v:.2f}")

    means = np.mean(vectors, axis=0)
    stds  = np.std(vectors, axis=0)
    stds  = np.where(stds == 0, 1, stds)
    z     = np.abs((vectors - means) / stds)
    print(f"\n  Outlier report (entities with at least one feature > 3σ from mean):")
    found_any = False
    for i, name in enumerate(names):
        flags = [(az.headers[j], float(z[i, j]), float(vectors[i, j]))
                 for j in range(n_feat) if z[i, j] > 3.0]
        if flags:
            found_any = True
            flag_str = "; ".join(
                f"{feat}={val:.2f} (z={zv:.2f})" for feat, zv, val in flags
            )
            print(f"    {name:<30} → {flag_str}")
    if not found_any:
        print("    No entities exceeded the 3σ threshold on any feature.")

    corr = np.corrcoef(vectors.T)
    triu = corr[np.triu_indices(n_feat, k=1)]
    print(f"\n  Feature correlation summary:")
    print(f"    Mean  |r| = {np.mean(np.abs(triu)):.4f}")
    print(f"    Max   |r| = {np.max(np.abs(triu)):.4f}")
    print(f"    Min   |r| = {np.min(np.abs(triu)):.4f}")

    pairs = []
    for a in range(n_feat):
        for b in range(a + 1, n_feat):
            pairs.append((az.headers[a], az.headers[b], float(corr[a, b])))
    pairs.sort(key=lambda x: abs(x[2]), reverse=True)
    print(f"\n  Top-5 most correlated feature pairs:")
    for fa, fb, r in pairs[:5]:
        print(f"    {fa:<28} ↔ {fb:<28}  r={r:+.4f}")
    print(f"\n  Top-5 least correlated feature pairs (closest to zero):")
    for fa, fb, r in sorted(pairs, key=lambda x: abs(x[2]))[:5]:
        print(f"    {fa:<28} ↔ {fb:<28}  r={r:+.4f}")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — PAIRWISE SIMILARITY SAMPLE
# ═══════════════════════════════════════════════════════════════════════════════

def _print_pairwise_similarity(az: MultiDimensionalAnalyzer,
                                metric: str,
                                sample_pairs: int) -> List[Tuple[str, str, float]]:
    _banner("SECTION 4 — PAIRWISE SIMILARITY SAMPLE")

    names    = list(az.normalized_data.keys())
    vectors  = np.array([az.normalized_data[n] for n in names])
    dist_mat = squareform(pdist(vectors, metric=metric))

    pairs: List[Tuple[str, str, float]] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            pairs.append((names[i], names[j], float(dist_mat[i, j])))
    pairs.sort(key=lambda x: x[2])

    print(f"\n  Most similar pairs (smallest {metric} distance):")
    print(f"  {'#':<4} {'Entity A':<30} {'Entity B':<30} {'Distance':>10}")
    print(f"  {'─' * 4} {'─' * 30} {'─' * 30} {'─' * 10}")
    for rank, (a, b, d) in enumerate(pairs[:sample_pairs], 1):
        print(f"  {rank:<4} {a:<30} {b:<30} {d:>10.4f}")

    print(f"\n  Most dissimilar pairs (largest {metric} distance):")
    print(f"  {'#':<4} {'Entity A':<30} {'Entity B':<30} {'Distance':>10}")
    print(f"  {'─' * 4} {'─' * 30} {'─' * 30} {'─' * 10}")
    for rank, (a, b, d) in enumerate(reversed(pairs[-sample_pairs:]), 1):
        print(f"  {rank:<4} {a:<30} {b:<30} {d:>10.4f}")

    avg_dist = [(names[i], float(np.mean(dist_mat[i]))) for i in range(len(names))]
    avg_dist.sort(key=lambda x: x[1])
    print(f"\n  Most central entities (smallest average distance to all others):")
    for name, d in avg_dist[:5]:
        print(f"    {name:<30} avg_dist={d:.4f}")
    print(f"\n  Most peripheral entities (largest average distance to all others):")
    for name, d in avg_dist[-5:]:
        print(f"    {name:<30} avg_dist={d:.4f}")

    return pairs   # caller uses these for Section 12


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — FULL CLUSTERING PROFILE
# ═══════════════════════════════════════════════════════════════════════════════

def _print_cluster_profiles(az: MultiDimensionalAnalyzer,
                             clusters: Dict[int, List[str]]) -> None:
    _banner("SECTION 5 — FULL CLUSTER PROFILES")

    all_vecs = np.array(list(az.normalized_data.values()))
    all_mean = np.mean(all_vecs, axis=0)
    n_ent    = len(az.normalized_data)

    for cid in sorted(clusters.keys()):
        members = clusters[cid]
        _sub_banner(f"Cluster {cid}  ({len(members)} members,  "
                    f"{100.0 * len(members) / n_ent:.1f}% of dataset)")
        print(f"  Members: {', '.join(sorted(members))}\n")

        vecs       = np.array([az.normalized_data[m] for m in members])
        c_mean     = np.mean(vecs, axis=0)
        c_std      = np.std(vecs, axis=0)
        deviations = np.abs(c_mean - all_mean)
        idx_sorted = np.argsort(deviations)[::-1]

        print(f"  {'Feature':<28} {'Cluster Mean':>14} {'Cluster Std':>13} "
              f"{'Dataset Mean':>14} {'Deviation':>12} {'Dir':>4}")
        print(f"  {'─' * 28} {'─' * 14} {'─' * 13} {'─' * 14} {'─' * 12} {'─' * 4}")
        for idx in idx_sorted:
            feat      = az.headers[idx]
            direction = '▲' if c_mean[idx] > all_mean[idx] else '▼'
            print(f"  {feat:<28} {c_mean[idx]:>14.4f} {c_std[idx]:>13.4f} "
                  f"{all_mean[idx]:>14.4f} {deviations[idx]:>12.4f} {direction:>4}")

        if az.has_categories:
            print(f"\n  Per-category centroid norms for Cluster {cid}:")
            for cat, cat_data in az.category_normalized_data.items():
                cat_vecs = [np.array(cat_data[m]) for m in members if m in cat_data]
                if cat_vecs:
                    cat_centroid = np.mean(cat_vecs, axis=0)
                    print(f"    {cat:<20} norm={np.linalg.norm(cat_centroid):.4f}")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — PER-CATEGORY CLUSTERING
# ═══════════════════════════════════════════════════════════════════════════════

def _print_category_clusters(category_clusters: Dict[str, Dict[int, List[str]]]) -> None:
    _banner("SECTION 6 — PER-CATEGORY CLUSTERING")
    for cat, cat_clusters in category_clusters.items():
        _sub_banner(f"Category: {cat}")
        for cid in sorted(cat_clusters.keys()):
            members = cat_clusters[cid]
            print(f"  Cluster {cid} ({len(members)} members): {', '.join(sorted(members))}")
        print()


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — SUB-CLUSTER HIERARCHY
# ═══════════════════════════════════════════════════════════════════════════════

def _print_subcluster_hierarchy(subcluster_tree: Dict[int, Any],
                                 depth: int) -> None:
    _banner(f"SECTION 7 — SUB-CLUSTER HIERARCHY (depth {depth})")

    def _recurse(node: Dict, label: str, indent: str) -> None:
        members = node['members']
        sub     = node['subclusters']
        if not sub:
            print(f"{indent}[{label}] ({len(members)} members): {', '.join(sorted(members))}")
        else:
            print(f"{indent}[{label}] ({len(members)} members total)")
            for sid in sorted(sub.keys()):
                _recurse(sub[sid], f"{label}.{sid}", indent + "  └─ ")

    for cid in sorted(subcluster_tree.keys()):
        _recurse(subcluster_tree[cid], str(cid), "")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 8 — CROSS-CATEGORY PATTERNS
# ═══════════════════════════════════════════════════════════════════════════════

def _print_cross_category_patterns(az: MultiDimensionalAnalyzer,
                                    category_clusters: Dict[str, Dict[int, List[str]]]) -> None:
    _banner("SECTION 8 — CROSS-CATEGORY PATTERNS")

    cats = list(category_clusters.keys())
    if len(cats) < 2:
        print("  Not enough categories for cross-category analysis.")
        return

    print(f"  {'Category A':<22} {'Category B':<22} {'Consistency':>12}")
    print(f"  {'─' * 22} {'─' * 22} {'─' * 12}")
    for i, c1 in enumerate(cats):
        for c2 in cats[i + 1:]:
            score = az._calculate_cluster_overlap(category_clusters[c1],
                                                  category_clusters[c2])
            agreement = ("high" if score >= 0.75 else
                         "moderate" if score >= 0.50 else "low")
            print(f"  {c1:<22} {c2:<22} {score:>12.4f}  ({agreement})")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 9 — FEATURE IMPORTANCE BY CLUSTER
# ═══════════════════════════════════════════════════════════════════════════════

def _print_feature_importance(az: MultiDimensionalAnalyzer,
                               clusters: Dict[int, List[str]]) -> None:
    _banner("SECTION 9 — FEATURE IMPORTANCE BY CLUSTER")

    for cid in sorted(clusters.keys()):
        importance = az.analyze_feature_importance(cid, clusters)
        _sub_banner(f"Cluster {cid}  ({len(clusters[cid])} members)")
        print(f"  {'Rank':<6} {'Feature':<30} {'Importance Score':>18}")
        print(f"  {'─' * 6} {'─' * 30} {'─' * 18}")
        for rank, (feat, score) in enumerate(importance.items(), 1):
            bar = '█' * min(int(score * 50), 30)
            print(f"  {rank:<6} {feat:<30} {score:>18.6f}  {bar}")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 10 — HEATMAPS
# ═══════════════════════════════════════════════════════════════════════════════

def _generate_heatmaps(az: MultiDimensionalAnalyzer,
                        clusters: Dict[int, List[str]]) -> None:
    _banner("SECTION 10 — GENERATING HEATMAPS")
    _ensure_output()

    # ── 10a. Feature Correlation Heatmap ──────────────────────────────────────
    print("\n  10a. Feature correlation heatmap …")
    vectors = np.array(list(az.data.values()))
    corr    = np.corrcoef(vectors.T)
    n_feat  = len(az.headers)

    fig, ax = plt.subplots(figsize=(max(10, n_feat * 0.6), max(8, n_feat * 0.5)))
    im = ax.imshow(corr, aspect='auto', cmap='RdBu_r', vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax, label='Pearson r')
    ax.set_xticks(range(n_feat))
    ax.set_yticks(range(n_feat))
    ax.set_xticklabels(az.headers, rotation=45, ha='right', fontsize=7)
    ax.set_yticklabels(az.headers, fontsize=7)
    ax.set_title("Feature Correlation Heatmap", fontsize=14, pad=12)
    for r in range(n_feat):
        for c in range(n_feat):
            val   = corr[r, c]
            color = 'white' if abs(val) > 0.6 else 'black'
            ax.text(c, r, f"{val:.2f}", ha='center', va='center',
                    fontsize=5, color=color)
    plt.tight_layout()
    _save_fig("heatmap_feature_correlation.png")

    # ── 10b. Cluster Membership Heatmap ───────────────────────────────────────
    print("\n  10b. Cluster membership heatmap …")
    entity_order: List[str] = []
    cluster_boundaries: List[Tuple[int, int, int]] = []
    for cid in sorted(clusters.keys()):
        start = len(entity_order)
        entity_order.extend(sorted(clusters[cid]))
        cluster_boundaries.append((start, len(entity_order), cid))

    norm_vecs = np.array([az.normalized_data[e] for e in entity_order])
    n_ent = len(entity_order)

    # Sizing: each entity gets ~0.22 inches of height; each feature ~0.55 inches
    # of width.  Clamp to sensible minimums so the image is never tiny.
    cell_h   = 0.22          # inches per entity row
    cell_w   = 0.55          # inches per feature column
    y_label_w = 2.0          # inches reserved for entity name labels on the left
    cbar_w    = 0.8          # inches reserved for the colour-bar on the right
    fig_h = max(8, n_ent * cell_h)
    fig_w = max(8, n_feat * cell_w + y_label_w + cbar_w)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(norm_vecs, aspect='auto', cmap='viridis',
                   interpolation='nearest', vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label='Normalised value [0,1]', fraction=0.03, pad=0.02)

    # X axis → features
    feat_fs = max(5, min(9, int(200 / max(n_feat, 1))))
    ax.set_xticks(range(n_feat))
    ax.set_xticklabels(az.headers, rotation=45, ha='right', fontsize=feat_fs)
    ax.xaxis.set_ticks_position('bottom')

    # Y axis → entities
    ent_fs = max(4, min(8, int(400 / max(n_ent, 1))))
    ax.set_yticks(range(n_ent))
    ax.set_yticklabels(entity_order, fontsize=ent_fs)

    # Cluster separator lines and inline labels (drawn in axes-fraction coords
    # so they never push the figure boundary out of shape)
    palette = _CATEGORY_COLOR_PALETTE
    for start, end, cid in cluster_boundaries:
        color = palette[(cid - 1) % len(palette)]
        if start > 0:
            ax.axhline(start - 0.5, color=color, linewidth=1.5, linestyle='--', alpha=0.8)
        mid_y = (start + end - 1) / 2.0
        # Place cluster label just to the right of the last feature column
        ax.annotate(
            f" C{cid}",
            xy=(n_feat - 0.5, mid_y),
            xytext=(n_feat + 0.1, mid_y),
            fontsize=max(6, feat_fs),
            color=color,
            fontweight='bold',
            va='center',
            ha='left',
            annotation_clip=False,
        )

    ax.set_title("Cluster Membership Heatmap (entities × features, sorted by cluster)",
                 fontsize=11, pad=12)
    plt.tight_layout()
    _save_fig("heatmap_cluster_membership.png")

    # ── 10c. Pairwise Cosine Similarity Heatmap ───────────────────────────────
    print("\n  10c. Pairwise cosine similarity heatmap …")
    all_names = sorted(az.normalized_data.keys())
    max_show  = 80
    if len(all_names) > max_show:
        sample_names: List[str] = []
        per_cluster = max(1, max_show // len(clusters))
        for cid in sorted(clusters.keys()):
            sample_names.extend(sorted(clusters[cid])[:per_cluster])
        sample_names = sample_names[:max_show]
    else:
        sample_names = all_names

    samp_vecs = np.array([az.normalized_data[n] for n in sample_names])
    norms_s   = np.linalg.norm(samp_vecs, axis=1, keepdims=True)
    norms_s   = np.where(norms_s == 0, 1e-10, norms_s)
    sim_mat   = (samp_vecs / norms_s) @ (samp_vecs / norms_s).T
    sim_mat   = np.clip(sim_mat, -1, 1)
    n_samp    = len(sample_names)
    fig_sz    = max(10, n_samp * 0.17)
    fig, ax   = plt.subplots(figsize=(fig_sz, fig_sz))
    im = ax.imshow(sim_mat, aspect='auto', cmap='plasma', vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax, label='Cosine similarity')
    tick_fs = max(4, 7 - n_samp // 15)
    ax.set_xticks(range(n_samp))
    ax.set_yticks(range(n_samp))
    ax.set_xticklabels(sample_names, rotation=90, fontsize=tick_fs)
    ax.set_yticklabels(sample_names, fontsize=tick_fs)
    title_suf = f"(sample of {n_samp})" if n_samp < len(all_names) else ""
    ax.set_title(f"Pairwise Cosine Similarity Heatmap {title_suf}", fontsize=11, pad=12)
    plt.tight_layout()
    _save_fig("heatmap_pairwise_similarity.png")

    # ── 10d. Per-category cluster centroid heatmap ────────────────────────────
    if az.has_categories:
        print("\n  10d. Per-category cluster centroid heatmap …")
        cats = list(az.category_definitions.keys())
        mat  = np.zeros((len(clusters), len(cats)))
        for ci, cid in enumerate(sorted(clusters.keys())):
            members = clusters[cid]
            for catj, cat in enumerate(cats):
                cat_data = az.category_normalized_data.get(cat, {})
                vecs_c = [np.array(cat_data[m]) for m in members if m in cat_data]
                if vecs_c:
                    mat[ci, catj] = float(np.linalg.norm(np.mean(vecs_c, axis=0)))
        fig, ax = plt.subplots(figsize=(max(6, len(cats) * 1.1),
                                        max(4, len(clusters) * 0.7)))
        im = ax.imshow(mat, aspect='auto', cmap='YlOrRd', vmin=0)
        plt.colorbar(im, ax=ax, label='Centroid L2 norm')
        ax.set_xticks(range(len(cats)))
        ax.set_yticks(range(len(clusters)))
        ax.set_xticklabels(cats, rotation=35, ha='right', fontsize=9)
        ax.set_yticklabels([f"Cluster {cid}" for cid in sorted(clusters.keys())],
                           fontsize=9)
        for ci in range(mat.shape[0]):
            for catj in range(mat.shape[1]):
                ax.text(catj, ci, f"{mat[ci, catj]:.3f}", ha='center', va='center',
                        fontsize=8, color='black')
        ax.set_title("Per-category centroid norms by cluster", fontsize=11, pad=10)
        plt.tight_layout()
        _save_fig("heatmap_category_cluster_centroids.png")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 11 — DENDROGRAMS
# ═══════════════════════════════════════════════════════════════════════════════

def _generate_dendrograms(az: MultiDimensionalAnalyzer,
                           results: Dict,
                           n_clusters: int,
                           dendrogram_title: str,
                           dendrogram_save_name: str) -> None:
    _banner("SECTION 11 — GENERATING DENDROGRAMS")
    _ensure_output()

    dg = Dendrogram(
        az, results,
        title=dendrogram_title,
        save_path_name=dendrogram_save_name,
        num_clusters=n_clusters,
        per_category_dendrogram=True,
    )
    dg.create_plot_dendrogram()


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 12 — AUTO-GENERATED EXPLANATIONS
# ═══════════════════════════════════════════════════════════════════════════════

def _generate_explanations(
    az:                MultiDimensionalAnalyzer,
    feat_stats:        Dict[str, Dict[str, float]],
    clusters:          Dict[int, List[str]],
    category_clusters: Dict[str, Dict[int, List[str]]],
    subcluster_tree:   Dict[int, Any],
    pairs_data:        List[Tuple[str, str, float]],
    metric:            str,
) -> None:
    _banner("SECTION 12 — AUTO-GENERATED ANALYSIS EXPLANATIONS")

    names    = list(az.data.keys())
    n_ent    = len(names)
    n_feat   = len(az.headers)

    # ── 12.1  Dataset overview ────────────────────────────────────────────────
    _sub_banner("12.1  Dataset Overview")
    most_var        = sorted(feat_stats.items(), key=lambda x: x[1]['std'], reverse=True)
    least_var       = sorted(feat_stats.items(), key=lambda x: x[1]['std'])
    top_var_feats   = ", ".join(f[0] for f, _ in most_var[:3])
    low_var_feats   = ", ".join(f[0] for f, _ in least_var[:3])
    high_range_feat = most_var[0][0]
    high_range_val  = most_var[0][1]['range']

    print(_wrap(
        f"The dataset contains {n_ent} entities described by {n_feat} numerical features. "
        f"The features with the highest variability across entities are "
        f"{top_var_feats}, indicating that these dimensions differentiate entities the most. "
        f"Conversely, {low_var_feats} show the least variability, suggesting that "
        f"most entities share similar values in those dimensions and these features "
        f"contribute less to distinguishing individual profiles. "
        f"The feature with the widest absolute range is '{high_range_feat}' "
        f"(range = {high_range_val:.2f}), pointing to the broadest spread of raw values "
        f"in that dimension."
    ))

    # ── 12.2  Feature relationships ───────────────────────────────────────────
    _sub_banner("12.2  Feature Relationships and Correlations")
    vectors = np.array(list(az.data.values()))
    corr    = np.corrcoef(vectors.T)
    pairs_c: List[Tuple[str, str, float]] = [
        (az.headers[a], az.headers[b], float(corr[a, b]))
        for a in range(n_feat) for b in range(a + 1, n_feat)
    ]
    pairs_c.sort(key=lambda x: abs(x[2]), reverse=True)
    fa1, fb1, r1 = pairs_c[0]
    fa2, fb2, r2 = pairs_c[1]
    fa_l, fb_l, rl = sorted(pairs_c, key=lambda x: abs(x[2]))[0]

    print(_wrap(
        f"Examining pairwise Pearson correlations between all {n_feat} features reveals "
        f"that '{fa1}' and '{fb1}' are the most strongly "
        f"{'positively' if r1 > 0 else 'negatively'} correlated "
        f"(r = {r1:+.4f}), implying that entities with high '{fa1}' values tend to "
        f"have correspondingly {'high' if r1 > 0 else 'low'} '{fb1}' values. "
        f"Similarly, '{fa2}' and '{fb2}' show a strong "
        f"{'positive' if r2 > 0 else 'negative'} relationship (r = {r2:+.4f}). "
        f"At the other end of the spectrum, '{fa_l}' and '{fb_l}' are nearly "
        f"uncorrelated (r = {rl:+.4f}), indicating that an entity's value on one "
        f"of these features provides almost no information about the other."
    ))

    # ── 12.3  Cluster structure ───────────────────────────────────────────────
    _sub_banner("12.3  Cluster Structure and Profiles")
    all_norm_vecs = np.array(list(az.normalized_data.values()))
    all_norm_mean = np.mean(all_norm_vecs, axis=0)

    for cid in sorted(clusters.keys()):
        members  = clusters[cid]
        pct      = 100.0 * len(members) / n_ent
        c_vecs   = np.array([az.normalized_data[m] for m in members])
        c_mean   = np.mean(c_vecs, axis=0)
        c_std    = np.std(c_vecs, axis=0)
        devs     = np.abs(c_mean - all_norm_mean)
        top_idxs = np.argsort(devs)[::-1][:3]
        bot_idxs = np.argsort(devs)[:3]
        top_feats_desc = ", ".join(
            f"'{az.headers[i]}' ({'above' if c_mean[i] > all_norm_mean[i] else 'below'} avg, "
            f"Δ={devs[i]:.3f})"
            for i in top_idxs
        )
        bot_feats_desc = ", ".join(f"'{az.headers[i]}'" for i in bot_idxs)
        cohesion     = float(np.mean(c_std))
        cohesion_lbl = ("very tight" if cohesion < 0.05 else
                        "tight"      if cohesion < 0.10 else
                        "moderate"   if cohesion < 0.15 else "spread out")
        print(_wrap(
            f"Cluster {cid} contains {len(members)} entities ({pct:.1f}% of the dataset): "
            f"{', '.join(sorted(members)[:8])}"
            f"{' and others' if len(members) > 8 else ''}. "
            f"This cluster is most distinctively characterised by {top_feats_desc}. "
            f"The features closest to the dataset average within this cluster are "
            f"{bot_feats_desc}. "
            f"The internal cohesion of the cluster is {cohesion_lbl} "
            f"(mean intra-cluster std = {cohesion:.4f})."
        ))
        print()

    # ── 12.4  Relationships between clusters ──────────────────────────────────
    _sub_banner("12.4  Relationships Between Clusters")
    cids      = sorted(clusters.keys())
    centroids = {cid: np.mean(
        np.array([az.normalized_data[m] for m in clusters[cid]]), axis=0
    ) for cid in cids}

    closest_pair  = closest_dist  = None
    furthest_pair = furthest_dist = None
    closest_dist_val  = float('inf')
    furthest_dist_val = -float('inf')
    for i, c1 in enumerate(cids):
        for c2 in cids[i + 1:]:
            d = float(np.linalg.norm(centroids[c1] - centroids[c2]))
            if d < closest_dist_val:
                closest_dist_val, closest_pair  = d, (c1, c2)
            if d > furthest_dist_val:
                furthest_dist_val, furthest_pair = d, (c1, c2)

    print(_wrap(
        f"Among the {len(cids)} top-level clusters, the closest pair of cluster centroids "
        f"belongs to Cluster {closest_pair[0]} and Cluster {closest_pair[1]} "
        f"(centroid distance = {closest_dist_val:.4f}), indicating these two groups are the "
        f"most similar in their overall feature profiles. "
        f"The most distinct pair is Cluster {furthest_pair[0]} and Cluster {furthest_pair[1]} "
        f"(centroid distance = {furthest_dist_val:.4f}), representing the two most polarised "
        f"archetypes in the dataset."
    ))

    # ── 12.5  Category-level patterns ─────────────────────────────────────────
    if az.has_categories and len(category_clusters) >= 2:
        _sub_banner("12.5  Category-Level Patterns")
        cats = list(az.category_definitions.keys())
        consistency_scores: List[Tuple[str, str, float]] = []
        for i, c1 in enumerate(cats):
            for c2 in cats[i + 1:]:
                if c1 in category_clusters and c2 in category_clusters:
                    score = az._calculate_cluster_overlap(category_clusters[c1],
                                                          category_clusters[c2])
                    consistency_scores.append((c1, c2, score))
        if consistency_scores:
            consistency_scores.sort(key=lambda x: x[2], reverse=True)
            best_c  = consistency_scores[0]
            worst_c = consistency_scores[-1]
            print(_wrap(
                f"Cross-category consistency analysis reveals that the clustering patterns "
                f"of '{best_c[0]}' and '{best_c[1]}' are most aligned "
                f"(overlap score = {best_c[2]:.4f}), meaning that entities which end up "
                f"in the same cluster under one of those category lenses also tend to do so "
                f"under the other. "
                f"In contrast, '{worst_c[0]}' and '{worst_c[1]}' show the least alignment "
                f"(overlap score = {worst_c[2]:.4f}), implying that the groupings driven by "
                f"these two categories are largely independent of each other."
            ))

    # ── 12.6  Sub-cluster structure ───────────────────────────────────────────
    _sub_banner("12.6  Sub-Cluster Structure")

    def _count_leaves(node: Dict) -> int:
        if not node['subclusters']:
            return 1
        return sum(_count_leaves(c) for c in node['subclusters'].values())

    for cid in sorted(subcluster_tree.keys()):
        node     = subcluster_tree[cid]
        members  = node['members']
        n_sub    = len(node['subclusters'])
        n_leaves = _count_leaves(node)
        sub_desc = "no further internal structure" if n_sub == 0 else (
            f"{n_sub} direct sub-clusters expanding into {n_leaves} leaf groups"
        )
        sub_names = [
            f"sub-cluster {cid}.{sid} ({len(sn['members'])} members: "
            f"{', '.join(sorted(sn['members'])[:4])}"
            f"{'…' if len(sn['members']) > 4 else ''})"
            for sid, sn in sorted(node['subclusters'].items())
        ]
        sub_detail = ("; ".join(sub_names)) if sub_names else "none"
        print(_wrap(
            f"Cluster {cid} ({len(members)} members) has {sub_desc}. "
            + (f"Its immediate sub-groups are: {sub_detail}." if sub_names else "")
        ))
        print()

    # ── 12.7  Notable items ───────────────────────────────────────────────────
    _sub_banner("12.7  Notable Items — Extreme Entities")
    norms_all  = np.linalg.norm(all_norm_vecs, axis=1)
    norm_names = list(az.normalized_data.keys())
    top_entity = norm_names[int(np.argmax(norms_all))]
    bot_entity = norm_names[int(np.argmin(norms_all))]

    text = (
        f"Entity '{top_entity}' has the largest normalised feature vector magnitude "
        f"(L2 = {float(np.max(norms_all)):.4f}), making it the most extreme across "
        f"all features simultaneously. "
        f"Entity '{bot_entity}' has the smallest magnitude "
        f"(L2 = {float(np.min(norms_all)):.4f}), suggesting consistently low values "
        f"across most features. "
    )
    if pairs_data:
        sim_a,  sim_b,  sim_d  = pairs_data[0]
        dis_a,  dis_b,  dis_d  = pairs_data[-1]
        text += (
            f"The most similar pair in the entire dataset is '{sim_a}' and '{sim_b}' "
            f"({metric} distance = {sim_d:.4f}), which are almost interchangeable in their "
            f"feature profile. "
            f"The most dissimilar pair is '{dis_a}' and '{dis_b}' "
            f"({metric} distance = {dis_d:.4f}), representing the two ends of the "
            f"feature spectrum."
        )
    print(_wrap(text))


# ═══════════════════════════════════════════════════════════════════════════════
# PUBLIC ENTRY-POINT
# ═══════════════════════════════════════════════════════════════════════════════

def run_comprehensive_analysis(
    *,
    csv_file:              str                        = _DEFAULT_CSV_FILE,
    category_definitions:  Optional[Dict]             = _DEFAULT_CATEGORY_DEFINITIONS,
    n_clusters:            int                        = _DEFAULT_N_CLUSTERS,
    subcluster_depth:      int                        = _DEFAULT_SUBCLUSTER_DEPTH,
    metric:                str                        = _DEFAULT_METRIC,
    norm_method:           str                        = _DEFAULT_NORM_METHOD,
    sample_pairs:          int                        = _DEFAULT_SAMPLE_PAIRS,
    n_subclusters:         Optional[int]              = _DEFAULT_N_SUBCLUSTERS,
    max_subclusters_per_level: Union[int, str, None]  = _DEFAULT_MAX_SUB_PER_LVL,
    dendrogram_title:      str                        = _DEFAULT_DENDROGRAM_TITLE,
    dendrogram_save_name:  str                        = _DEFAULT_DENDROGRAM_SAVE,
) -> None:
    """
    Run the full 12-section comprehensive dataset analysis.

    Parameters
    ----------
    csv_file : str
        CSV filename inside the input directory (see config.py).
    category_definitions : dict or None
        Category selector dict passed to MultiDimensionalAnalyzer.
        Pass ``None`` to auto-detect categories.
    n_clusters : int
        Number of top-level clusters.
    subcluster_depth : int
        Total hierarchy depth (1 = top-level only, 2 = +1 sub-level, …).
    metric : str
        Pairwise distance metric (``'euclidean'``, ``'cosine'``, …).
    norm_method : str
        Normalisation method (``'minmax_positive'``, ``'minmax_symmetric'``,
        or ``'standard'``).
    sample_pairs : int
        Number of most-similar / most-dissimilar pairs shown in Section 4.
    n_subclusters : int or None
        Fixed number of children at every sub-level, or ``None`` for auto.
    max_subclusters_per_level : int, ``'auto'``, or None
        Hard cap on children per node at each sub-level.
    dendrogram_title : str
        Title printed on the dendrogram figure.
    dendrogram_save_name : str
        Base filename (without extension) for dendrogram PNGs.
    """
    _ensure_output()
    report_path = os.path.join(_config.OUTPUT_DIR, "comprehensive_analysis_report.txt")

    with _TeeWriter(report_path):
        _banner("COMPREHENSIVE DATASET ANALYSIS", char='█')
        print(f"  Dataset  : {csv_file}")
        print(f"  Clusters : {n_clusters}  |  Depth : {subcluster_depth}  |  "
              f"Metric : {metric}  |  Norm : {norm_method}")

        # ── Load & normalise ──────────────────────────────────────────────────
        az = MultiDimensionalAnalyzer(category_definitions)
        az.load_data_from_csv(csv_file)
        az.normalize_all_data(method=norm_method)

        # ── Section 1: Raw data ───────────────────────────────────────────────
        _print_raw_data(az, csv_file)

        # ── Section 2: Formatted summary ─────────────────────────────────────
        feat_stats = _print_formatted_summary(az)

        # ── Section 3: Global statistics ─────────────────────────────────────
        _print_global_statistics(az, feat_stats)

        # ── Section 4: Pairwise similarity ───────────────────────────────────
        pairs_all = _print_pairwise_similarity(az, metric=metric,
                                               sample_pairs=sample_pairs)

        # ── Run comprehensive analysis (Sections 5, 6, 8 share this result) ──
        _banner("RUNNING COMPREHENSIVE ANALYSIS (CLUSTERING + CATEGORIES)", char='-')
        results           = az.comprehensive_analysis(n_clusters=n_clusters, metric=metric)
        clusters          = results['full_clusters']
        category_clusters = results['category_clusters']

        # ── Section 5: Cluster profiles ──────────────────────────────────────
        _print_cluster_profiles(az, clusters)

        # ── Section 6: Per-category clustering ───────────────────────────────
        _print_category_clusters(category_clusters)

        # ── Section 7: Sub-cluster hierarchy ─────────────────────────────────
        _banner("RUNNING SUB-CLUSTER ANALYSIS", char='-')
        subcluster_tree = az.cluster_with_subclusters(
            n_clusters=n_clusters,
            n_subclusters=n_subclusters,
            max_subclusters_per_level=max_subclusters_per_level,
            depth=subcluster_depth,
            metric=metric,
        )
        _print_subcluster_hierarchy(subcluster_tree, depth=subcluster_depth)

        # ── Section 8: Cross-category patterns ───────────────────────────────
        _print_cross_category_patterns(az, category_clusters)

        # ── Section 9: Feature importance ────────────────────────────────────
        _print_feature_importance(az, clusters)

        # ── Section 10: Heatmaps ─────────────────────────────────────────────
        _generate_heatmaps(az, clusters)

        # ── Section 11: Dendrograms ───────────────────────────────────────────
        _generate_dendrograms(az, results,
                              n_clusters=n_clusters,
                              dendrogram_title=dendrogram_title,
                              dendrogram_save_name=dendrogram_save_name)

        # ── Section 12: Auto-generated explanations ───────────────────────────
        _generate_explanations(az, feat_stats, clusters, category_clusters,
                               subcluster_tree, pairs_all, metric=metric)

        # ── Export JSON results (includes sub-clusters) ───────────────────────
        results['subcluster_tree'] = subcluster_tree
        az.export_results(results, "comprehensive_results_output.json")

        # ── Done ──────────────────────────────────────────────────────────────
        _banner("ANALYSIS COMPLETE", char='█')
        print(f"  All plots saved to:  {os.path.abspath(_config.OUTPUT_DIR)}/")
        print(f"  Report saved to:     {os.path.abspath(report_path)}")
        print(f"  Sections completed:  1 Raw data, 2 Summary, 3 Global stats,")
        print(f"                       4 Pairwise similarity, 5 Cluster profiles,")
        print(f"                       6 Category clusters, 7 Sub-clusters,")
        print(f"                       8 Cross-category, 9 Feature importance,")
        print(f"                      10 Heatmaps, 11 Dendrograms, 12 Explanations")


# ═══════════════════════════════════════════════════════════════════════════════
# STANDALONE USAGE
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    run_comprehensive_analysis()
