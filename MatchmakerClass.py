import json
import random
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform

from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer


@dataclass
class MatchupSpec:
    """
    Configuration for generating game matchups between already-formed teams.

    Takes the ``teams`` output from :meth:`Matchmaker.matchmake` and arranges
    those teams into games according to the parameters below.

    Args:
        teams_per_game: How many teams compete in a single game (default 2 for
            head-to-head).  Must be >= 2.
        max_strength_diff: Optional upper bound on the absolute difference
            between the highest and lowest team strength (L2-norm of centroid)
            within one game.  Games that exceed this threshold are flagged as
            ``imbalanced`` in the output but are still included unless
            ``strict_balance=True``.
        max_cohesion_diff: Optional upper bound on the absolute difference in
            ``internal_cohesion`` scores between the teams in a game.
        strict_balance: If ``True``, matchups that violate ``max_strength_diff``
            or ``max_cohesion_diff`` are skipped / re-tried rather than
            flagged.  Defaults to ``False``.
        shuffle: Randomize team order before pairing (default ``True``).
        random_seed: Seed for the shuffle RNG (``None`` = non-deterministic).
        allow_bye: When the number of teams is not divisible by
            ``teams_per_game``, the leftover teams are placed in a ``bye``
            list instead of raising an error (default ``True``).
        game_label_prefix: Prefix used in game keys, e.g. ``"game"`` →
            ``"game_1"``, ``"game_2"`` … (default ``"game"``).
        pairing_strategy: Controls how teams are paired into games.

            - ``"sequential"`` *(default)* — teams are shuffled (if
              ``shuffle=True``) then sliced into consecutive groups.  Fast and
              simple; balance depends on luck of the draw.  Works for any
              ``teams_per_game``.
            - ``"optimal"`` — greedily builds each game by picking the group of
              ``teams_per_game`` teams whose combined, tolerance-normalised
              strength + cohesion gap is smallest.  Each team is considered only
              once, so the algorithm runs in O(n²·k) time.  Produces the fewest
              imbalanced games of the three strategies.  Works for any
              ``teams_per_game``.
            - ``"rival"`` — intentionally creates high-drama matchups.  Each
              game is assembled by picking the group of ``teams_per_game`` teams
              whose combined stat spread (strength range + cohesion range) is
              largest while keeping the strength range below the strength spread
              of a random pairing, producing contests that are close in raw
              power but wildly different in playstyle.  Works for any
              ``teams_per_game``.

    Examples::

        # Simple 1v1 matchups, no constraints
        MatchupSpec(teams_per_game=2)

        # 3-team free-for-all games, balanced within 0.15 strength
        MatchupSpec(teams_per_game=3, max_strength_diff=0.15)

        # Strict 2v2 matchups — skip unbalanced pairings
        MatchupSpec(teams_per_game=2, max_strength_diff=0.10, strict_balance=True)

        # Find the globally most balanced 1v1 pairings
        MatchupSpec(teams_per_game=2, max_strength_diff=0.20,
                    max_cohesion_diff=0.15, pairing_strategy="optimal")

        # Dramatic matchups: evenly matched in strength, opposite in style
        MatchupSpec(teams_per_game=2, pairing_strategy="rival")

        # Optimal 3-team FFA grouping
        MatchupSpec(teams_per_game=3, max_strength_diff=0.25, pairing_strategy="optimal")

        # Dramatic 3-team FFA grouping
        MatchupSpec(teams_per_game=3, pairing_strategy="rival")
    """
    teams_per_game: int = 2
    max_strength_diff: Optional[float] = None
    max_cohesion_diff: Optional[float] = None
    strict_balance: bool = False
    shuffle: bool = True
    random_seed: Optional[int] = None
    allow_bye: bool = True
    game_label_prefix: str = "game"
    pairing_strategy: Literal["sequential", "optimal", "rival"] = "sequential"


@dataclass
class MatchmakerSpec:
    """
    Configuration for team matchmaking.

    Specify how many teams to form, how many members per team, which features
    matter (and how much), and the optimization goal.

    Examples:
        # 4 teams of 5, all features equal weight, balanced skill levels
        MatchmakerSpec(n_teams=4, team_size=5)

        # 8 teams, emphasize KDR and Win Rate columns
        MatchmakerSpec(
            n_teams=8, team_size=2,
            feature_weights={'KDR': 2.0, 'Win Rate': 1.5},
            objective='balanced'
        )

        # Variable team sizes, weight entire categories
        MatchmakerSpec(
            n_teams=3,
            team_sizes=[3, 3, 4],
            category_weights={'Offense': 0.6, 'Defense': 0.4},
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


class Matchmaker:
    """
    Matchmaker that forms balanced, similar, or diverse teams from an entity pool.

    Wraps a :class:`MultiDimensionalAnalyzer` instance and exposes all team-
    formation logic.  The analyzer must already have normalized data loaded
    (call ``analyzer.normalize_all_data()`` before creating a Matchmaker or
    supply ``MatchmakerSpec.normalize_method`` to trigger normalization
    automatically inside :meth:`matchmake`).

    Usage::

        from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer
        from MatchmakerClass import Matchmaker, MatchmakerSpec

        analyzer = MultiDimensionalAnalyzer()
        analyzer.load_data_from_csv("players.csv")
        analyzer.normalize_all_data(method='minmax_positive')

        mm = Matchmaker(analyzer)
        spec = MatchmakerSpec(n_teams=4, team_size=5, objective='balanced')
        results = mm.matchmake(spec)
    """

    def __init__(self, analyzer: MultiDimensionalAnalyzer):
        """
        Args:
            analyzer: A fully initialized and normalized
                :class:`MultiDimensionalAnalyzer` instance.
        """
        self.analyzer = analyzer

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def matchmake(self, spec: MatchmakerSpec) -> Dict:
        """
        Form teams from entities using weighted features and a matchmaking objective.

        Args:
            spec: :class:`MatchmakerSpec` with team counts, sizes, feature weights,
                  objective, etc.

        Returns:
            Dictionary with:

            - ``teams`` – ``Dict[team_id -> List[entity_names]]``
            - ``team_sizes`` – per-team capacity used
            - ``objective`` – optimization goal
            - ``objective_score`` – final score (lower is better)
            - ``team_stats`` – per-team summary (centroid, strength, cohesion)
            - ``feature_weights`` – resolved per-feature weights
            - ``metric`` – distance metric used
        """
        analyzer = self.analyzer

        if not analyzer.normalized_data:
            raise ValueError("No normalized data. Call analyzer.normalize_all_data() first.")

        if spec.normalize_method:
            analyzer.normalize_all_data(method=spec.normalize_method)

        if spec.n_teams < 1:
            raise ValueError("n_teams must be at least 1.")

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
            'feature_weights': {h: float(w) for h, w in zip(analyzer.headers, weight_vector)},
            'metric': spec.metric,
        }

    def export_results(self, results: Dict, filename: str = "matchmake_results.json"):
        """Export matchmaking results to a JSON file.

        Args:
            results: Output dict from :meth:`matchmake`.
            filename: Destination file path.
        """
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

    # ------------------------------------------------------------------
    # Team matchup API
    # ------------------------------------------------------------------

    def create_matchups(self, results: Dict, spec: MatchupSpec) -> Dict:
        """
        Arrange formed teams into game matchups.

        Takes the output of :meth:`matchmake` and groups teams into games
        according to *spec*.  Optionally enforces balance constraints
        (strength / cohesion tolerances) between teams in each game.

        Args:
            results: Output dict from :meth:`matchmake`.
            spec: :class:`MatchupSpec` controlling pairing behaviour.

        Returns:
            Dictionary with:

            - ``games`` – ``Dict[game_label -> Dict]`` each containing:

              - ``teams`` – list of team ids in this game
              - ``members`` – ``Dict[team_id -> List[entity_names]]``
              - ``team_strengths`` – ``Dict[team_id -> float]``
              - ``team_cohesions`` – ``Dict[team_id -> float]``
              - ``strength_diff`` – max minus min strength across teams
              - ``cohesion_diff`` – max minus min cohesion across teams
              - ``imbalanced`` – ``True`` if any tolerance was exceeded
              - ``balance_notes`` – list of human-readable violation strings

            - ``bye_teams`` – team ids that could not be placed in a game
            - ``spec`` – echo of the spec parameters used
            - ``summary`` – high-level counts / averages
        """
        if spec.teams_per_game < 2:
            raise ValueError("teams_per_game must be at least 2.")

        team_stats = results['team_stats']
        all_team_ids = sorted(results['teams'].keys())

        rng = random.Random(spec.random_seed)

        # --- dispatch to the chosen pairing strategy ----------------------
        strategy = spec.pairing_strategy
        if strategy == "optimal":
            team_order, bye_teams = self._pair_optimal(
                all_team_ids, team_stats, spec, rng
            )
        elif strategy == "rival":
            team_order, bye_teams = self._pair_rival(
                all_team_ids, team_stats, spec, rng
            )
        elif strategy == "sequential":
            team_order, bye_teams = self._pair_sequential(
                all_team_ids, spec, rng
            )
        else:
            raise ValueError(
                f"Unknown pairing_strategy '{strategy}'. "
                f"Choose 'sequential', 'optimal', or 'rival'."
            )
        # ------------------------------------------------------------------

        n_games = len(team_order) // spec.teams_per_game

        games: Dict[str, Dict] = {}
        skipped_groups: List[List[int]] = []

        for g_idx in range(n_games):
            group_ids = team_order[g_idx * spec.teams_per_game: (g_idx + 1) * spec.teams_per_game]

            strengths = {tid: team_stats[tid]['strength'] for tid in group_ids}
            cohesions = {tid: team_stats[tid]['internal_cohesion'] for tid in group_ids}

            strength_diff = max(strengths.values()) - min(strengths.values())
            cohesion_diff = max(cohesions.values()) - min(cohesions.values())

            balance_notes: List[str] = []
            if spec.max_strength_diff is not None and strength_diff > spec.max_strength_diff:
                balance_notes.append(
                    f"strength_diff {strength_diff:.4f} exceeds max_strength_diff "
                    f"{spec.max_strength_diff:.4f}"
                )
            if spec.max_cohesion_diff is not None and cohesion_diff > spec.max_cohesion_diff:
                balance_notes.append(
                    f"cohesion_diff {cohesion_diff:.4f} exceeds max_cohesion_diff "
                    f"{spec.max_cohesion_diff:.4f}"
                )

            imbalanced = len(balance_notes) > 0

            if imbalanced and spec.strict_balance:
                skipped_groups.append(group_ids)
                bye_teams.extend(group_ids)
                continue

            label = f"{spec.game_label_prefix}_{len(games) + 1}"
            games[label] = {
                'teams': group_ids,
                'members': {tid: results['teams'][tid] for tid in group_ids},
                'team_strengths': {tid: round(strengths[tid], 6) for tid in group_ids},
                'team_cohesions': {tid: round(cohesions[tid], 6) for tid in group_ids},
                'strength_diff': round(strength_diff, 6),
                'cohesion_diff': round(cohesion_diff, 6),
                'imbalanced': imbalanced,
                'balance_notes': balance_notes,
            }

        # Summary statistics
        n_imbalanced = sum(1 for g in games.values() if g['imbalanced'])
        avg_strength_diff = (
            float(np.mean([g['strength_diff'] for g in games.values()]))
            if games else 0.0
        )
        avg_cohesion_diff = (
            float(np.mean([g['cohesion_diff'] for g in games.values()]))
            if games else 0.0
        )

        summary = {
            'total_games': len(games),
            'teams_per_game': spec.teams_per_game,
            'bye_teams': bye_teams,
            'skipped_groups': skipped_groups,
            'imbalanced_games': n_imbalanced,
            'avg_strength_diff': round(avg_strength_diff, 6),
            'avg_cohesion_diff': round(avg_cohesion_diff, 6),
        }

        # Console output
        print(f"\n{'=' * 80}")
        print("MATCHUP RESULTS")
        print(f"{'=' * 80}")
        print(f"  Pairing strategy : {strategy}")
        print(f"  Teams per game   : {spec.teams_per_game}")
        print(f"  Total games      : {len(games)}")
        print(f"  Imbalanced       : {n_imbalanced}")
        if bye_teams:
            print(f"  Bye teams      : {bye_teams}")
        if skipped_groups:
            print(f"  Skipped groups : {skipped_groups}")
        print(f"  Avg strength Δ : {avg_strength_diff:.4f}")
        print(f"  Avg cohesion Δ : {avg_cohesion_diff:.4f}")

        for label, game in games.items():
            tag = " ⚠ IMBALANCED" if game['imbalanced'] else ""
            team_labels = " vs ".join(f"Team {tid}" for tid in game['teams'])
            print(f"\n  [{label}]  {team_labels}{tag}")
            for tid in game['teams']:
                s = game['team_strengths'][tid]
                c = game['team_cohesions'][tid]
                members_str = ", ".join(game['members'][tid])
                print(f"    Team {tid}  strength={s:.4f}  cohesion={c:.4f}")
                print(f"      Members: {members_str}")
            print(f"    strength_diff={game['strength_diff']:.4f}  "
                  f"cohesion_diff={game['cohesion_diff']:.4f}")
            for note in game['balance_notes']:
                print(f"    ⚠ {note}")

        return {
            'games': games,
            'bye_teams': bye_teams,
            'spec': {
                'teams_per_game': spec.teams_per_game,
                'max_strength_diff': spec.max_strength_diff,
                'max_cohesion_diff': spec.max_cohesion_diff,
                'strict_balance': spec.strict_balance,
                'shuffle': spec.shuffle,
                'random_seed': spec.random_seed,
                'allow_bye': spec.allow_bye,
                'game_label_prefix': spec.game_label_prefix,
                'pairing_strategy': strategy,
            },
            'summary': summary,
        }

    def export_matchups(
            self,
            matchup_results: Dict,
            filename: str = "matchup_results.json",
    ):
        """
        Export matchup results (from :meth:`create_matchups`) to a JSON file.

        Args:
            matchup_results: Output dict from :meth:`create_matchups`.
            filename: Destination file path (default ``matchup_results.json``).
        """
        export_data = {
            'spec': matchup_results['spec'],
            'summary': matchup_results['summary'],
            'bye_teams': matchup_results['bye_teams'],
            'games': {
                label: {
                    'teams': game['teams'],
                    'members': {str(tid): members for tid, members in game['members'].items()},
                    'team_strengths': {str(tid): s for tid, s in game['team_strengths'].items()},
                    'team_cohesions': {str(tid): c for tid, c in game['team_cohesions'].items()},
                    'strength_diff': game['strength_diff'],
                    'cohesion_diff': game['cohesion_diff'],
                    'imbalanced': game['imbalanced'],
                    'balance_notes': game['balance_notes'],
                }
                for label, game in matchup_results['games'].items()
            },
        }
        with open(filename, 'w', encoding='utf8') as f:
            json.dump(export_data, f, indent=2)
        print(f"\n✓ Matchup results exported to {filename}")

    def plot_teams(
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
            results: Output from :meth:`matchmake`.
            features: Column names to plot (default: top 8 by weight).
            title: Chart title.
            save_path: Optional PNG path.
            show: Whether to display interactively.
            group_by: ``'feature'`` — x-axis is stat, bars grouped by team (default);
                      ``'team'`` — x-axis is team, bars grouped by stat.
        """
        analyzer = self.analyzer

        if features is None:
            weight_items = sorted(
                results['feature_weights'].items(), key=lambda x: x[1], reverse=True
            )
            features = [f for f, _ in weight_items[:8]]

        missing = [f for f in features if f not in analyzer.headers]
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

    def plot_team_charts(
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
            results: Output from :meth:`matchmake`.
            features: Column names to plot (default: top 8 by weight).
            title_prefix: Base title for both charts.
            save_path_stem: If set, saves ``{stem}_by_stat.png`` and ``{stem}_by_team.png``.
            show: Whether to display the second chart interactively.
        """
        by_stat_path = f"{save_path_stem}_by_stat.png" if save_path_stem else None
        by_team_path = f"{save_path_stem}_by_team.png" if save_path_stem else None

        self.plot_teams(
            results,
            features=features,
            title=f"{title_prefix} (by stat)",
            save_path=by_stat_path,
            group_by='feature',
            show=False,
        )
        self.plot_teams(
            results,
            features=features,
            title=f"{title_prefix} (by team)",
            save_path=by_team_path,
            group_by='team',
            show=show,
        )

    # ------------------------------------------------------------------
    # Pairing strategies
    # ------------------------------------------------------------------

    @staticmethod
    def _pair_sequential(
            all_team_ids: List[int],
            spec: 'MatchupSpec',
            rng: random.Random,
    ) -> Tuple[List[int], List[int]]:
        """Original strategy: shuffle then slice into consecutive groups.

        Returns:
            ``(team_order, bye_teams)`` where *team_order* is trimmed to a
            multiple of ``teams_per_game`` and *bye_teams* holds any leftovers.
        """
        team_order = list(all_team_ids)
        if spec.shuffle:
            rng.shuffle(team_order)

        n_full = (len(team_order) // spec.teams_per_game) * spec.teams_per_game
        bye_teams: List[int] = []

        if len(team_order) > n_full:
            if spec.allow_bye:
                bye_teams = team_order[n_full:]
                team_order = team_order[:n_full]
            else:
                raise ValueError(
                    f"{len(all_team_ids)} teams cannot be divided evenly into games of "
                    f"{spec.teams_per_game}. Set allow_bye=True to permit leftover teams, "
                    f"or adjust n_teams / teams_per_game."
                )

        return team_order, bye_teams

    @staticmethod
    def _pair_optimal(
            all_team_ids: List[int],
            team_stats: Dict,
            spec: 'MatchupSpec',
            rng: random.Random,
    ) -> Tuple[List[int], List[int]]:
        """Globally balanced grouping for any ``teams_per_game`` value.

        Enumerates every possible group of ``teams_per_game`` teams and scores
        each group by its combined, tolerance-normalised strength + cohesion
        spread.  A greedy minimum-cost set-cover then picks non-overlapping
        groups until all (or as many as possible) teams are placed.

        When ``teams_per_game == 2`` this is equivalent to the classic
        minimum-weight perfect matching but generalises cleanly to 3-way FFAs,
        4-team brackets, etc.

        Leftover teams that cannot fill a complete group are placed in
        ``bye_teams`` when ``allow_bye=True``, otherwise a ``ValueError`` is
        raised.

        Returns:
            ``(team_order, bye_teams)`` – *team_order* is a flat list where
            each consecutive slice of ``teams_per_game`` forms one game.
        """
        from itertools import combinations

        k = spec.teams_per_game
        s_tol = spec.max_strength_diff if spec.max_strength_diff else 1.0
        c_tol = spec.max_cohesion_diff if spec.max_cohesion_diff else 1.0

        def _group_cost(group: Tuple[int, ...]) -> float:
            strengths = [team_stats[t]['strength'] for t in group]
            cohesions = [team_stats[t]['internal_cohesion'] for t in group]
            return (max(strengths) - min(strengths)) / s_tol + \
                   (max(cohesions) - min(cohesions)) / c_tol

        ids = list(all_team_ids)
        remainder = len(ids) % k

        if remainder != 0:
            if not spec.allow_bye:
                raise ValueError(
                    f"{len(ids)} teams cannot be divided evenly into games of {k}. "
                    "Set allow_bye=True to permit leftover teams."
                )

        # Score every candidate group once, sort cheapest-first
        all_groups = sorted(combinations(ids, k), key=_group_cost)

        # Greedy set-cover: pick the cheapest group whose teams are all free
        assigned: set = set()
        chosen: List[Tuple[int, ...]] = []
        for group in all_groups:
            if not any(t in assigned for t in group):
                chosen.append(group)
                assigned.update(group)
            if len(assigned) + (len(ids) - len(assigned)) < k:
                break  # not enough teams left for another full group

        bye_teams: List[int] = [t for t in ids if t not in assigned]

        # Flatten into team_order; shuffle within each group for variety
        team_order: List[int] = []
        for group in chosen:
            g = list(group)
            rng.shuffle(g)
            team_order.extend(g)

        return team_order, bye_teams

    @staticmethod
    def _pair_rival(
            all_team_ids: List[int],
            team_stats: Dict,
            spec: 'MatchupSpec',
            rng: random.Random,
    ) -> Tuple[List[int], List[int]]:
        """High-drama grouping for any ``teams_per_game`` value.

        Scores each candidate group by how narratively interesting it is:
        teams that are **close in strength** (outcome uncertain) but **far
        apart in cohesion** (clashing play-styles) score highest.

        Drama score for a group::

            drama = cohesion_spread / (strength_spread + ε)

        A greedy maximum-drama set-cover selects non-overlapping groups to
        maximise the total drama across the whole event.  Works for 1v1
        head-to-head, 3-way FFAs, 4-team brackets, etc.

        Leftover teams are placed in ``bye_teams`` when ``allow_bye=True``,
        otherwise a ``ValueError`` is raised.

        Returns:
            ``(team_order, bye_teams)`` compatible with the
            :meth:`create_matchups` loop.
        """
        from itertools import combinations

        k = spec.teams_per_game
        eps = 1e-6  # prevent division by zero when strengths are identical

        def _group_drama(group: Tuple[int, ...]) -> float:
            strengths = [team_stats[t]['strength'] for t in group]
            cohesions = [team_stats[t]['internal_cohesion'] for t in group]
            s_spread = max(strengths) - min(strengths)
            c_spread = max(cohesions) - min(cohesions)
            return c_spread / (s_spread + eps)

        ids = list(all_team_ids)
        remainder = len(ids) % k

        if remainder != 0:
            if not spec.allow_bye:
                raise ValueError(
                    f"{len(ids)} teams cannot be divided evenly into games of {k}. "
                    "Set allow_bye=True to permit leftover teams."
                )

        # Score every candidate group once, sort highest-drama-first
        all_groups = sorted(combinations(ids, k), key=_group_drama, reverse=True)

        # Greedy set-cover: pick the most dramatic group whose teams are all free
        assigned: set = set()
        chosen: List[Tuple[int, ...]] = []
        for group in all_groups:
            if not any(t in assigned for t in group):
                chosen.append(group)
                assigned.update(group)
            if len(assigned) + (len(ids) - len(assigned)) < k:
                break  # not enough teams left for another full group

        bye_teams: List[int] = [t for t in ids if t not in assigned]

        # Flatten into team_order; shuffle within each group for variety
        team_order: List[int] = []
        for group in chosen:
            g = list(group)
            rng.shuffle(g)
            team_order.extend(g)

        return team_order, bye_teams

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _resolve_feature_weight_vector(
            self,
            feature_weights: Optional[Dict[str, float]] = None,
            category_weights: Optional[Dict[str, float]] = None,
    ) -> np.ndarray:
        """Build a per-feature weight vector from column and/or category weights.

        Unspecified features default to weight 1.0.  Weights are normalized so
        they sum to 1.
        """
        analyzer = self.analyzer
        n_features = len(analyzer.headers)
        weights = np.ones(n_features, dtype=float)

        if feature_weights:
            for name, w in feature_weights.items():
                if name not in analyzer.headers:
                    raise ValueError(
                        f"Unknown feature '{name}' in feature_weights. "
                        f"Available: {analyzer.headers}"
                    )
                weights[analyzer.headers.index(name)] = float(w)

        if category_weights:
            if not analyzer.has_categories:
                raise ValueError(
                    "category_weights requires category definitions. "
                    "Pass category_definitions to the analyzer constructor or call "
                    "analyzer.auto_detect_categories()."
                )
            for cat_name, cat_w in category_weights.items():
                if cat_name not in analyzer.category_definitions:
                    raise ValueError(
                        f"Unknown category '{cat_name}' in category_weights. "
                        f"Available: {list(analyzer.category_definitions.keys())}"
                    )
                ranges_def = analyzer.category_definitions[cat_name]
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

    def _get_weighted_matrix(self, names: List[str], weight_vector: np.ndarray) -> np.ndarray:
        """Return (n_entities, n_features) matrix with weights applied."""
        analyzer = self.analyzer
        matrix = np.array([analyzer.normalized_data[name] for name in names], dtype=float)
        sqrt_w = np.sqrt(weight_vector)
        return matrix * sqrt_w

    def _pairwise_distances(self, matrix: np.ndarray, metric: str = 'euclidean') -> np.ndarray:
        """Full pairwise distance matrix for rows of *matrix*."""
        if len(matrix) <= 1:
            return np.zeros((len(matrix), len(matrix)))
        if metric == 'euclidean':
            return squareform(pdist(matrix, metric='euclidean'))
        if metric == 'cosine':
            return squareform(pdist(matrix, metric='cosine'))
        raise ValueError(f"Unsupported metric '{metric}'. Use 'euclidean' or 'cosine'.")

    def _resolve_team_sizes(self, spec: MatchmakerSpec, pool_size: int) -> List[int]:
        """Determine per-team member counts from the spec."""
        if spec.team_sizes is not None:
            if len(spec.team_sizes) != spec.n_teams:
                raise ValueError(
                    f"team_sizes length ({len(spec.team_sizes)}) must equal "
                    f"n_teams ({spec.n_teams})."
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
        analyzer = self.analyzer

        if spec.entity_pool is not None:
            pool = list(spec.entity_pool)
        else:
            pool = list(analyzer.normalized_data.keys())

        if spec.exclude_entities:
            exclude = set(spec.exclude_entities)
            pool = [n for n in pool if n not in exclude]

        missing = [n for n in pool if n not in analyzer.normalized_data]
        if missing:
            raise ValueError(f"Entities not found in normalized data: {missing}")

        fixed_names: List[str] = []
        if spec.fixed_assignments:
            for members in spec.fixed_assignments.values():
                fixed_names.extend(members)
            dup_fixed = {n for n in fixed_names if fixed_names.count(n) > 1}
            if dup_fixed:
                raise ValueError(f"Entities appear in multiple fixed_assignments: {dup_fixed}")
            missing_fixed = [n for n in fixed_names if n not in analyzer.normalized_data]
            if missing_fixed:
                raise ValueError(f"Fixed-assignment entities not found: {missing_fixed}")

        return pool

    @staticmethod
    def _team_centroid(member_indices: List[int], matrix: np.ndarray) -> np.ndarray:
        if not member_indices:
            return np.zeros(matrix.shape[1])
        return np.mean(matrix[member_indices], axis=0)

    @staticmethod
    def _within_team_score(
            member_indices: List[int],
            matrix: np.ndarray,
            dist_matrix: np.ndarray,
            objective: str,
    ) -> float:
        """Score for a single team (average pairwise distance; lower = closer)."""
        if len(member_indices) <= 1:
            return 0.0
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
        """Global objective across all teams (lower is always better here)."""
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
            spread = sum(
                self._within_team_score(t, matrix, dist_matrix, 'diverse')
                for t in teams if len(t) > 1
            )
            return -spread  # maximise spread → minimise negative spread

        raise ValueError(f"Unknown objective '{objective}'.")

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
        assigned: set = set()

        if fixed_assignments:
            for team_id, members in fixed_assignments.items():
                if team_id < 1 or team_id > len(teams):
                    raise ValueError(
                        f"fixed_assignments team id {team_id} out of range 1..{len(teams)}."
                    )
                for name in members:
                    if name not in name_to_idx:
                        raise ValueError(f"Fixed entity '{name}' not in matchmaking pool.")
                    idx = name_to_idx[name]
                    if idx in assigned:
                        raise ValueError(f"Entity '{name}' assigned more than once.")
                    if len(teams[team_id - 1]) >= team_sizes[team_id - 1]:
                        raise ValueError(
                            f"Team {team_id} exceeds capacity {team_sizes[team_id - 1]}."
                        )
                    teams[team_id - 1].append(idx)
                    assigned.add(idx)

        unassigned = [i for i in range(len(names)) if i not in assigned]

        if objective == 'balanced':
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

    def _compute_team_feature_means(
            self,
            results: Dict,
            features: List[str],
    ) -> Tuple[List[int], np.ndarray]:
        """Return (team_ids, means_matrix) where means_matrix is (n_teams, n_features)."""
        analyzer = self.analyzer
        team_ids = sorted(results['teams'].keys())
        means_matrix = []
        for team_id in team_ids:
            members = results['teams'][team_id]
            row = []
            for feat in features:
                idx = analyzer.headers.index(feat)
                vals = [analyzer.normalized_data[m][idx] for m in members]
                row.append(float(np.mean(vals)))
            means_matrix.append(row)
        return team_ids, np.array(means_matrix, dtype=float)

    @staticmethod
    def _generate_distinct_colors(n: int) -> List[str]:
        """Generate *n* maximally distinct colors using golden-ratio HSV spacing."""
        if n <= 0:
            return []
        try:
            import colorsys
            from matplotlib.colors import to_hex

            colors = []
            phi = 0.618033988749895
            h = 0.0
            for _ in range(n):
                h = (h + phi) % 1.0
                r, g, b = colorsys.hsv_to_rgb(h, 0.65, 0.85)
                colors.append(to_hex((r, g, b)))
            return colors
        except Exception:
            cmap = plt.get_cmap('hsv')
            return [cmap(i / float(max(n, 1))) for i in range(n)]
