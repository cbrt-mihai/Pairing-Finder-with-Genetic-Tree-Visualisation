import os
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import fcluster, dendrogram

import config as _config


class ColorOptions:
    """Controls how dendrogram branches and labels are colored."""
    color_by: str = 'threshold'  # 'threshold' or 'flat'
    color_threshold: Optional[float] = None
    n_clusters: Optional[int] = None  # required when color_by == 'flat'
    palette: Optional[List[str]] = None
    palette_name: Optional[str] = None


class Dendrogram:
    def __init__(self, analyzer, results, title: str = "Dendrogram", save_path_name: str = None, num_clusters: int = 5, per_category_dendrogram: bool = False):
        self.analyzer = analyzer
        self.results = results
        self.title = title
        self.save_path_name = save_path_name
        self.num_clusters = num_clusters
        self.per_category_dendrogram = per_category_dendrogram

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

    def create_plot_dendrogram(self):
        print("\n\n" + "=" * 80)
        print("GENERATING DENDROGRAM")
        print("=" * 80)

        os.makedirs(_config.OUTPUT_DIR, exist_ok=True)
        out = _config.OUTPUT_DIR
        save_base = os.path.join(out, self.save_path_name)

        # Default (average linkage) dendrogram
        self.plot_dendrogram(
            self.results['full_linkage'],
            self.results['names'],
            title=self.title,
            save_path=f"{save_base}.png",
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

            self.plot_dendrogram(
                self.results['full_linkage'],
                self.results['names'],
                title=f"{self.title} (Flat-cluster Colors)",
                save_path=f"{save_base}_custom.png",
                color_by='flat',
                n_clusters=self.num_clusters,
                palette=palette
            )
            print(f"✓ Saved custom-colored dendrogram to {save_base}_custom.png")
            # Also generate a version using the maximally-distinct palette for comparison
            try:
                self.plot_dendrogram(
                    self.results['full_linkage'],
                    self.results['names'],
                    title=f"{self.title} (Distinct Palette)",
                    save_path=f"{save_base}_distinct.png",
                    color_by='flat',
                    n_clusters=self.num_clusters,
                    palette_name='distinct'
                )
                print(f"✓ Saved distinct-palette dendrogram to {save_base}_distinct.png")
            except Exception as e:
                print(f"Error generating distinct-palette dendrogram: {e}")
        except Exception as e:
            print(f"Error generating custom-colored dendrogram: {e}")

        # Generate per-category dendrograms (if categories exist)
        # Set this flag to False to skip creating per-category dendrogram PNGs
        generate_category_dendrograms = self.per_category_dendrogram
        if self.analyzer.has_categories and generate_category_dendrograms:
            try:
                okabe_ito = ['#E69F00', '#56B4E9', '#009E73', '#F0E442',
                             '#0072B2', '#D55E00', '#CC79A7', '#000000']
                palette = okabe_ito * 4
            except Exception:
                palette = None

            for category, pair in self.results.get('category_linkage', {}).items():
                try:
                    cat_linkage, cat_names = pair
                    safe_cat = category.replace(' ', '_')
                    fname_base = os.path.join(out, f"dendrogram_{safe_cat}")

                    # Default dendrogram for the category
                    self.plot_dendrogram(
                        cat_linkage,
                        cat_names,
                        title=f"Stats - {category} (Category)",
                        save_path=f"{fname_base}.png",
                        show=False
                    )

                    # Flat-colored dendrogram for the category
                    # determine n_clusters for coloring (fallback to 3)
                    n_clusters_cat = 3
                    if 'category_clusters' in self.results and category in self.results['category_clusters']:
                        n_clusters_cat = max(1, len(self.results['category_clusters'][category]))

                    try:
                        self.plot_dendrogram(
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

    def plot_dendrogram(self, linkage_matrix, names, title: str = None, save_path=None,
                        coloring: Optional[ColorOptions] = None, figsize=None, show=True,
                        color_by: str = None, color_threshold: float = None,
                        n_clusters: int = None, palette=None, palette_name: str = None):
        """
        Plot dendrogram

        Args:
            linkage_matrix: The linkage matrix from clustering
            names: List of entity names
            title: Plot title (overrides instance title if provided)
            save_path: Optional path to save the figure
            coloring: Optional ColorOptions instance for advanced coloring control
            figsize: Optional figure size tuple
            show: Whether to display the figure interactively
            color_by: Shorthand for coloring.color_by ('threshold' or 'flat')
            color_threshold: Shorthand for coloring.color_threshold
            n_clusters: Shorthand for coloring.n_clusters
            palette: Shorthand for coloring.palette
            palette_name: Shorthand for coloring.palette_name
        """
        # Build a ColorOptions from kwargs if individual params are provided
        if coloring is None:
            coloring = ColorOptions()
            if color_by is not None:
                coloring.color_by = color_by
            if color_threshold is not None:
                coloring.color_threshold = color_threshold
            if n_clusters is not None:
                coloring.n_clusters = n_clusters
            if palette is not None:
                coloring.palette = palette
            if palette_name is not None:
                coloring.palette_name = palette_name

        plot_title = title if title is not None else self.title
        color_by = coloring.color_by
        color_threshold = coloring.color_threshold
        n_clusters = coloring.n_clusters
        palette = coloring.palette
        palette_name = coloring.palette_name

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

        plt.title(plot_title, fontsize=16, pad=20)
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