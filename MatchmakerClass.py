import json
import math
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, Union

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform

from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer


# ======================================================================
# MMR Formula base + built-in implementations
# ======================================================================

class MMRFormula(ABC):
    """
    Abstract base class for MMR calculation strategies.

    Subclass this to implement a custom MMR formula.  The main entry-point is
    :meth:`player_mmr`, which receives a single player's normalized feature
    vector, the header list, and contextual metadata (team size, game team
    size, etc.) and returns a scalar MMR value.

    Optionally override :meth:`team_mmr` to aggregate per-player MMRs into a
    team score in a non-default way (default: mean of player MMRs).

    Two shared building-block helpers are provided so subclasses stay DRY:

    - :meth:`_weighted_ratio` — converts a feature vector + weight dict into a
      normalised 0–1 "strength ratio".
    - :meth:`_scale_to_range` — linearly maps a 0–1 ratio onto
      ``[mmr_min, mmr_max]``.

    A minimal custom formula only needs to call these two helpers::

        class MyFormula(MMRFormula):
            name = "MyFormula"
            def player_mmr(self, fv, headers, *, team_size=1, game_team_size=2,
                           player_name="", extra=None):
                ratio = self._weighted_ratio(fv, headers, {})
                return self._scale_to_range(ratio, 0, 3000)
    """

    @abstractmethod
    def player_mmr(
        self,
        feature_vector: np.ndarray,
        headers: List[str],
        *,
        team_size: int = 1,
        game_team_size: int = 2,
        player_name: str = "",
        extra: Optional[Dict[str, Any]] = None,
    ) -> float:
        """
        Compute the MMR for a single player.

        Args:
            feature_vector: Normalized feature vector for this player.
            headers: Feature names matching ``feature_vector`` positions.
            team_size: Number of players on this player's team.
            game_team_size: Number of teams in the game (e.g. 2 for 1v1).
            player_name: Optional name for logging / formula decisions.
            extra: Arbitrary dict of additional context (e.g. raw win-rate).

        Returns:
            Scalar MMR value (higher = stronger player).
        """

    def team_mmr(self, player_mmrs: List[float]) -> float:
        """
        Aggregate per-player MMR values into a single team MMR.

        Default implementation: arithmetic mean.  Override for other
        aggregation strategies (sum, geometric mean, etc.).

        Args:
            player_mmrs: List of individual player MMR values.

        Returns:
            Team-level MMR scalar.
        """
        return float(np.mean(player_mmrs)) if player_mmrs else 0.0

    @property
    def name(self) -> str:
        """Human-readable name used in reports."""
        return self.__class__.__name__

    # ------------------------------------------------------------------
    # Shared building-block helpers (available to every subclass)
    # ------------------------------------------------------------------

    @staticmethod
    def _weighted_ratio(
        feature_vector: np.ndarray,
        headers: List[str],
        feature_weights: Dict[str, float],
    ) -> float:
        """Convert a feature vector into a normalised [0, 1] strength ratio.

        Each feature is multiplied by its weight (default 1.0 for unspecified
        features), the weight vector is L1-normalised so it sums to 1, and the
        resulting weighted L2-norm is divided by the maximum possible norm
        (achieved when every feature equals 1).

        Args:
            feature_vector: Normalized feature values for one player.
            headers: Feature names aligned with ``feature_vector``.
            feature_weights: ``{feature_name: weight}`` overrides.

        Returns:
            Float in roughly [0, 1] (may slightly exceed 1 for extreme inputs).
        """
        weights = np.array(
            [feature_weights.get(h, 1.0) for h in headers], dtype=float
        )
        total_w = weights.sum()
        if total_w <= 0:
            return 0.0
        weights /= total_w
        raw = float(np.linalg.norm(feature_vector * weights))
        max_possible = float(np.linalg.norm(weights))
        return raw / max_possible if max_possible > 0 else 0.0

    @staticmethod
    def _scale_to_range(ratio: float, mmr_min: float, mmr_max: float) -> float:
        """Linearly map a [0, 1] ratio onto [mmr_min, mmr_max].

        Args:
            ratio: Normalised strength value (output of :meth:`_weighted_ratio`).
            mmr_min: Lower bound of the output MMR scale.
            mmr_max: Upper bound of the output MMR scale.

        Returns:
            Scalar MMR in [mmr_min, mmr_max] (unclamped for ratio outside [0,1]).
        """
        return mmr_min + ratio * (mmr_max - mmr_min)


class WeightedStrengthFormula(MMRFormula):
    """
    MMR = weighted L2-norm of the player's normalized feature vector, scaled
    to a configurable range.

    This is the simplest formula: each feature is multiplied by its weight,
    and the result is the Euclidean norm of the weighted vector, then
    linearly mapped to ``[mmr_min, mmr_max]``.

    Args:
        feature_weights: ``{feature_name: weight}`` overrides.  Missing
            features default to weight 1.0.
        mmr_min: Lower bound of the output MMR range (default 0).
        mmr_max: Upper bound of the output MMR range (default 3000).
        scale_by_team_size: If ``True``, slightly reduces MMR for larger
            teams (simulates diminishing individual impact in big rosters).

    Examples::

        f = WeightedStrengthFormula(
            feature_weights={'KDR': 2.0, 'Accuracy': 1.5},
            mmr_min=500, mmr_max=3500,
        )
    """

    def __init__(
        self,
        feature_weights: Optional[Dict[str, float]] = None,
        mmr_min: float = 0.0,
        mmr_max: float = 3000.0,
        scale_by_team_size: bool = False,
    ):
        self.feature_weights = feature_weights or {}
        self.mmr_min = mmr_min
        self.mmr_max = mmr_max
        self.scale_by_team_size = scale_by_team_size

    @property
    def name(self) -> str:
        return "WeightedStrength"

    def player_mmr(
        self,
        feature_vector: np.ndarray,
        headers: List[str],
        *,
        team_size: int = 1,
        game_team_size: int = 2,
        player_name: str = "",
        extra: Optional[Dict[str, Any]] = None,
    ) -> float:
        ratio = self._weighted_ratio(feature_vector, headers, self.feature_weights)
        mmr = self._scale_to_range(ratio, self.mmr_min, self.mmr_max)

        if self.scale_by_team_size and team_size > 1:
            mmr *= 1.0 / math.log2(1 + team_size)

        return float(mmr)


class WinRateAdjustedFormula(MMRFormula):
    """
    MMR = base strength (weighted norm) × win-rate multiplier.

    Requires a ``win_rate_column`` to be present in the analyzer headers.
    The win-rate value (assumed 0–1 after normalization) is used as a
    performance multiplier, amplified by ``win_rate_weight``.

    Args:
        win_rate_column: Name of the win-rate feature column.
        win_rate_weight: Exponent applied to the win-rate (> 1 amplifies
            differences, < 1 flattens them).  Default ``1.5``.
        feature_weights: Per-feature weight overrides for the base strength.
        mmr_min: Lower bound of output range.
        mmr_max: Upper bound of output range.

    Examples::

        f = WinRateAdjustedFormula(
            win_rate_column='Win Rate',
            win_rate_weight=2.0,
            mmr_max=5000,
        )
    """

    def __init__(
        self,
        win_rate_column: str = "Win Rate",
        win_rate_weight: float = 1.5,
        feature_weights: Optional[Dict[str, float]] = None,
        mmr_min: float = 0.0,
        mmr_max: float = 3000.0,
    ):
        self.win_rate_column = win_rate_column
        self.win_rate_weight = win_rate_weight
        self.feature_weights = feature_weights or {}
        self.mmr_min = mmr_min
        self.mmr_max = mmr_max

    @property
    def name(self) -> str:
        return "WinRateAdjusted"

    def player_mmr(
        self,
        feature_vector: np.ndarray,
        headers: List[str],
        *,
        team_size: int = 1,
        game_team_size: int = 2,
        player_name: str = "",
        extra: Optional[Dict[str, Any]] = None,
    ) -> float:
        ratio = self._weighted_ratio(feature_vector, headers, self.feature_weights)

        # Win-rate multiplier
        wr = 0.5  # neutral default
        if self.win_rate_column in headers:
            idx = headers.index(self.win_rate_column)
            wr = float(np.clip(feature_vector[idx], 0.0, 1.0))
        wr_multiplier = (wr ** self.win_rate_weight) / (0.5 ** self.win_rate_weight)

        mmr = self._scale_to_range(ratio * wr_multiplier, self.mmr_min, self.mmr_max)
        return float(np.clip(mmr, self.mmr_min, self.mmr_max * 2))


class TeamSizeScaledFormula(MMRFormula):
    """
    MMR that explicitly accounts for both team size and game team count.

    Larger teams dilute individual contribution; more teams in a game
    increase the competitive pressure.  Both effects are configurable.

    Formula::

        base  = weighted_norm(feature_vector) / max_possible_norm
        scale = team_size_factor(team_size) × game_teams_factor(game_team_size)
        mmr   = mmr_min + base × scale × (mmr_max − mmr_min)

    Args:
        feature_weights: Per-feature weight overrides.
        mmr_min: Lower bound.
        mmr_max: Upper bound.
        team_size_exponent: Exponent in ``1 / team_size ** exp``.  Higher
            values penalize large teams more (default ``0.3``).
        game_teams_exponent: Exponent in ``game_team_size ** exp``.  Higher
            values reward games with more competing teams (default ``0.2``).

    Examples::

        f = TeamSizeScaledFormula(
            feature_weights={'KDR': 2.0},
            team_size_exponent=0.5,
            game_teams_exponent=0.3,
        )
    """

    def __init__(
        self,
        feature_weights: Optional[Dict[str, float]] = None,
        mmr_min: float = 0.0,
        mmr_max: float = 3000.0,
        team_size_exponent: float = 0.3,
        game_teams_exponent: float = 0.2,
    ):
        self.feature_weights = feature_weights or {}
        self.mmr_min = mmr_min
        self.mmr_max = mmr_max
        self.team_size_exponent = team_size_exponent
        self.game_teams_exponent = game_teams_exponent

    @property
    def name(self) -> str:
        return "TeamSizeScaled"

    def player_mmr(
        self,
        feature_vector: np.ndarray,
        headers: List[str],
        *,
        team_size: int = 1,
        game_team_size: int = 2,
        player_name: str = "",
        extra: Optional[Dict[str, Any]] = None,
    ) -> float:
        base = self._weighted_ratio(feature_vector, headers, self.feature_weights)

        ts_factor = 1.0 / max(team_size ** self.team_size_exponent, 1e-9)
        gt_factor = max(game_team_size, 1) ** self.game_teams_exponent
        scale = ts_factor * gt_factor

        return float(self._scale_to_range(base * scale, self.mmr_min, self.mmr_max))


class EloStyleFormula(MMRFormula):
    """
    Stat-seeded Elo-style MMR with configurable K-factor.

    Initializes each player's MMR by mapping their weighted-norm stat
    strength to the Elo range.  Post-game, use
    :meth:`Matchmaker.update_mmr_from_outcome` to apply proper Elo deltas.

    Args:
        feature_weights: Per-feature weight overrides.
        mmr_base: Elo midpoint (default 1200, à la chess).
        mmr_range: ± spread around the base (default 800).
        k_factor: Elo K-factor used in :meth:`Matchmaker.update_mmr_from_outcome`
            (stored here for reference; not used during initial seeding).
        scale_by_team_size: Reduce initial MMR for larger team sizes.

    Examples::

        f = EloStyleFormula(mmr_base=1500, mmr_range=1000, k_factor=32)
    """

    def __init__(
        self,
        feature_weights: Optional[Dict[str, float]] = None,
        mmr_base: float = 1200.0,
        mmr_range: float = 800.0,
        k_factor: float = 32.0,
        scale_by_team_size: bool = False,
    ):
        self.feature_weights = feature_weights or {}
        self.mmr_base = mmr_base
        self.mmr_range = mmr_range
        self.k_factor = k_factor
        self.scale_by_team_size = scale_by_team_size

    @property
    def name(self) -> str:
        return "EloStyle"

    def player_mmr(
        self,
        feature_vector: np.ndarray,
        headers: List[str],
        *,
        team_size: int = 1,
        game_team_size: int = 2,
        player_name: str = "",
        extra: Optional[Dict[str, Any]] = None,
    ) -> float:
        ratio = self._weighted_ratio(feature_vector, headers, self.feature_weights)
        # Map [0, 1] → [base - range, base + range]
        mmr = self._scale_to_range(ratio, self.mmr_base - self.mmr_range,
                                   self.mmr_base + self.mmr_range)

        if self.scale_by_team_size and team_size > 1:
            mmr -= math.log2(team_size) * (self.mmr_range * 0.05)

        return float(mmr)


class CompositeFormula(MMRFormula):
    """
    Linearly combine multiple :class:`MMRFormula` instances with weights.

    Useful when you want to blend, say, 60% ``WeightedStrength`` with 40%
    ``WinRateAdjusted``.

    Args:
        formulas: List of ``(formula, weight)`` pairs.  Weights are
            automatically normalised to sum to 1.

    Examples::

        f = CompositeFormula([
            (WeightedStrengthFormula(mmr_max=3000), 0.6),
            (WinRateAdjustedFormula(win_rate_column='Win Rate'), 0.4),
        ])
    """

    def __init__(self, formulas: List[Tuple["MMRFormula", float]]):
        if not formulas:
            raise ValueError("CompositeFormula requires at least one (formula, weight) pair.")
        self.formulas = formulas
        total_w = sum(w for _, w in formulas)
        if total_w <= 0:
            raise ValueError("CompositeFormula weights must sum to a positive value.")
        self._normalized: List[Tuple["MMRFormula", float]] = [
            (f, w / total_w) for f, w in formulas
        ]

    @property
    def name(self) -> str:
        parts = "+".join(f"{f.name}×{w:.2f}" for f, w in self._normalized)
        return f"Composite({parts})"

    def player_mmr(
        self,
        feature_vector: np.ndarray,
        headers: List[str],
        *,
        team_size: int = 1,
        game_team_size: int = 2,
        player_name: str = "",
        extra: Optional[Dict[str, Any]] = None,
    ) -> float:
        total = 0.0
        for formula, weight in self._normalized:
            total += weight * formula.player_mmr(
                feature_vector,
                headers,
                team_size=team_size,
                game_team_size=game_team_size,
                player_name=player_name,
                extra=extra,
            )
        return float(total)

    def team_mmr(self, player_mmrs: List[float]) -> float:
        return float(np.mean(player_mmrs)) if player_mmrs else 0.0


# ======================================================================
# MMR formula registry  (plug-and-play, same pattern as metric strings)
# ======================================================================

#: Maps every built-in shorthand string to its :class:`MMRFormula` class.
#: Extend this dict via :func:`register_mmr_formula` to add custom modes.
#:
#: Built-in keys:
#:   ``"weighted_strength"``, ``"win_rate_adjusted"``,
#:   ``"team_size_scaled"``, ``"elo_style"``
MMR_FORMULAS: Dict[str, type] = {
    "weighted_strength": WeightedStrengthFormula,
    "win_rate_adjusted": WinRateAdjustedFormula,
    "team_size_scaled":  TeamSizeScaledFormula,
    "elo_style":         EloStyleFormula,
}


def register_mmr_formula(name: str, formula_class: type) -> None:
    """Register a custom :class:`MMRFormula` subclass under a shorthand string.

    After registration the name works everywhere a formula string is accepted —
    ``MMRSpec(formula='my_mode')``, ``mm.compute_mmr(spec, formula='my_mode')``,
    etc. — exactly like the built-in ``'weighted_strength'`` shorthand.

    Args:
        name: Shorthand key (e.g. ``"glicko_style"``).
        formula_class: An uninstantiated subclass of :class:`MMRFormula`.

    Raises:
        TypeError: If *formula_class* is not a subclass of :class:`MMRFormula`.

    Examples::

        class GlickoFormula(MMRFormula):
            name = "Glicko"
            def player_mmr(self, fv, headers, *, team_size=1,
                           game_team_size=2, player_name="", extra=None):
                ratio = self._weighted_ratio(fv, headers, {})
                return self._scale_to_range(ratio, 100, 3000)

        register_mmr_formula("glicko", GlickoFormula)
        mmr = mm.compute_mmr(spec, formula="glicko")
    """
    if not (isinstance(formula_class, type) and issubclass(formula_class, MMRFormula)):
        raise TypeError(
            f"formula_class must be a subclass of MMRFormula, got {formula_class!r}."
        )
    MMR_FORMULAS[name] = formula_class


def resolve_mmr_formula(
    formula: Union["MMRFormula", str, None],
    *,
    feature_weights: Optional[Dict[str, float]] = None,
    win_rate_column: str = "Win Rate",
) -> "MMRFormula":
    """Resolve a formula string, instance, or ``None`` into an :class:`MMRFormula`.

    This is the single resolution path used by all MMR methods — identical in
    spirit to how ``'euclidean'`` / ``'cosine'`` strings are resolved for
    similarity metrics.

    Resolution rules:

    1. ``None`` → :class:`WeightedStrengthFormula` (default).
    2. An :class:`MMRFormula` instance → returned as-is.
    3. A string key present in :data:`MMR_FORMULAS` → instantiated with
       *feature_weights* (and *win_rate_column* for ``"win_rate_adjusted"``).
    4. Any other value → ``ValueError`` listing valid keys.

    Args:
        formula: A shorthand string (e.g. ``'elo_style'``), an already-
            instantiated :class:`MMRFormula`, or ``None`` for the default.
        feature_weights: Forwarded to the constructed formula's constructor
            when *formula* is a string.  Ignored for instances.
        win_rate_column: Forwarded to :class:`WinRateAdjustedFormula` when
            *formula* is ``"win_rate_adjusted"``.

    Returns:
        A ready-to-use :class:`MMRFormula` instance.

    Raises:
        ValueError: If *formula* is an unrecognised string.

    Examples::

        f = resolve_mmr_formula('weighted_strength')
        f = resolve_mmr_formula('elo_style', feature_weights={'KDR': 2.0})
        f = resolve_mmr_formula(EloStyleFormula(mmr_base=1500))
        f = resolve_mmr_formula(None)   # → WeightedStrengthFormula()
    """
    if formula is None:
        return WeightedStrengthFormula(feature_weights=feature_weights or {})

    if isinstance(formula, MMRFormula):
        return formula

    if isinstance(formula, str):
        if formula not in MMR_FORMULAS:
            valid = "', '".join(sorted(MMR_FORMULAS))
            raise ValueError(
                f"Unknown MMR formula '{formula}'. "
                f"Valid shorthands: '{valid}'. "
                "Pass an MMRFormula instance or register a custom formula with "
                "register_mmr_formula()."
            )
        cls = MMR_FORMULAS[formula]
        fw = feature_weights or {}
        # WinRateAdjusted needs the extra win_rate_column kwarg
        if cls is WinRateAdjustedFormula:
            return cls(win_rate_column=win_rate_column, feature_weights=fw)
        # All other built-ins (and custom subclasses that follow the convention)
        # accept feature_weights as first kwarg
        try:
            return cls(feature_weights=fw)
        except TypeError:
            # Custom class doesn't take feature_weights — instantiate bare
            return cls()

    raise ValueError(
        f"formula must be a string shorthand, an MMRFormula instance, or None. "
        f"Got {type(formula).__name__!r}."
    )


# ======================================================================
# MMRSpec dataclass
# ======================================================================

#: Type alias for the ``formula`` field of :class:`MMRSpec` and the
#: ``formula=`` parameter of MMR methods.  Accepts any registered shorthand
#: string, an :class:`MMRFormula` instance, or ``None`` (→ default).
MMRFormulaLike = Union[MMRFormula, str, None]


@dataclass
class MMRSpec:
    """
    Configuration for MMR computation.

    The ``formula`` field (and the matching ``formula=`` parameter on
    :meth:`Matchmaker.compute_mmr`) accept **any string registered in**
    :data:`MMR_FORMULAS`, an :class:`MMRFormula` instance, or ``None``
    (uses :class:`WeightedStrengthFormula`).  This mirrors how ``metric=``
    works on comparison methods — a plain string is enough.

    Built-in formula shorthands:

    +------------------------+----------------------------------------------------+
    | ``'weighted_strength'``| Weighted L2-norm → ``[mmr_min, mmr_max]``          |
    +------------------------+----------------------------------------------------+
    | ``'win_rate_adjusted'``| Strength × win-rate exponent multiplier            |
    +------------------------+----------------------------------------------------+
    | ``'team_size_scaled'`` | Strength scaled by team-size and game-team factors |
    +------------------------+----------------------------------------------------+
    | ``'elo_style'``        | Stat-seeded Elo rating centred on ``mmr_base``     |
    +------------------------+----------------------------------------------------+

    Custom formulas can be registered globally::

        register_mmr_formula("my_mode", MyFormulaClass)
        MMRSpec(formula="my_mode")

    Args:
        formula: Shorthand string, :class:`MMRFormula` instance, or ``None``
            (default ``'weighted_strength'``).
        feature_weights: Per-feature weight overrides forwarded when *formula*
            is a string shorthand.  Ignored for instances.
        win_rate_column: Win-rate column name, forwarded to
            ``'win_rate_adjusted'``.
        default_team_size: Fallback team size when ``matchmake_results`` is
            not supplied.
        default_game_team_size: Fallback teams-per-game count.
        team_aggregation: How player MMRs combine into a team MMR —
            ``"mean"`` (default), ``"sum"``, ``"min"``, ``"max"``,
            ``"median"``.
        mmr_floor: Optional lower clamp.
        mmr_ceil: Optional upper clamp.
        entity_pool: Subset of entities (default: all).

    Examples::

        # Quickest possible — string shorthand only
        MMRSpec(formula='elo_style')

        # String shorthand + feature emphasis
        MMRSpec(formula='win_rate_adjusted', win_rate_column='Win%',
                feature_weights={'KDR': 2.0})

        # Fully configured instance
        MMRSpec(formula=EloStyleFormula(mmr_base=1500, k_factor=32),
                default_team_size=5, default_game_team_size=2)

        # Composite blend — still works as spec.formula
        MMRSpec(formula=CompositeFormula([
            (WeightedStrengthFormula(mmr_max=3000), 0.7),
            (WinRateAdjustedFormula(), 0.3),
        ]))

        # Custom registered formula
        register_mmr_formula("glicko", GlickoFormula)
        MMRSpec(formula="glicko")
    """
    formula: MMRFormulaLike = "weighted_strength"
    feature_weights: Optional[Dict[str, float]] = None
    win_rate_column: str = "Win Rate"
    default_team_size: int = 1
    default_game_team_size: int = 2
    team_aggregation: Literal["mean", "sum", "min", "max", "median"] = "mean"
    mmr_floor: Optional[float] = None
    mmr_ceil: Optional[float] = None
    entity_pool: Optional[List[str]] = None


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

    # ------------------------------------------------------------------
    # MMR API
    # ------------------------------------------------------------------

    def compute_mmr(
        self,
        spec: MMRSpec,
        matchmake_results: Optional[Dict] = None,
        *,
        formula: MMRFormulaLike = None,
    ) -> Dict:
        """
        Compute MMR for every player (and optionally every team) in the pool.

        Player MMR is derived from their normalized feature vector via the
        chosen formula.  The formula is resolved in this priority order:

        1. The ``formula=`` keyword argument (highest priority) — a string
           shorthand from :data:`MMR_FORMULAS`, an :class:`MMRFormula`
           instance, or ``None`` to fall through to the spec.
        2. ``spec.formula`` (the :class:`MMRSpec` default).

        This mirrors how ``metric='euclidean'`` works on comparison methods —
        a plain string is sufficient::

            mm.compute_mmr(spec, formula='elo_style')
            mm.compute_mmr(spec, formula='win_rate_adjusted')
            mm.compute_mmr(spec, formula=CompositeFormula([...]))

        Args:
            spec: :class:`MMRSpec` controlling weights, clamping, pool, etc.
            matchmake_results: Optional output from :meth:`matchmake`.  When
                provided, team-aware context (team size, teams per game) is
                read from it and team MMRs are reported.
            formula: Optional override for ``spec.formula``.  Accepts any
                string registered in :data:`MMR_FORMULAS`, an
                :class:`MMRFormula` instance, or ``None`` (uses spec).

        Returns:
            Dictionary with:

            - ``formula`` – name of the formula used
            - ``player_mmr`` – ``{player_name: mmr_value}``
            - ``player_rank`` – players sorted best-first
            - ``team_mmr`` – ``{team_id: mmr_value}`` (if matchmake_results supplied)
            - ``team_rank`` – teams sorted best-first (if supplied)
            - ``mmr_stats`` – min / max / mean / std / median across all players
            - ``spec_echo`` – parameters used
        """
        analyzer = self.analyzer

        if not analyzer.normalized_data:
            raise ValueError(
                "No normalized data. Call analyzer.normalize_all_data() first."
            )

        # --- Resolve the formula (inline arg overrides spec) ---------------
        effective_formula = formula if formula is not None else spec.formula
        resolved = resolve_mmr_formula(
            effective_formula,
            feature_weights=spec.feature_weights,
            win_rate_column=spec.win_rate_column,
        )
        # shadow local name to avoid confusion below
        formula = resolved  # type: ignore[assignment]

        # --- Determine entity pool -----------------------------------------
        if spec.entity_pool is not None:
            pool = list(spec.entity_pool)
            missing = [n for n in pool if n not in analyzer.normalized_data]
            if missing:
                raise ValueError(f"MMR entity pool contains unknown entities: {missing}")
        else:
            pool = list(analyzer.normalized_data.keys())

        headers = analyzer.headers

        # --- Build player → (team_id, team_size, game_team_size) lookup ----
        player_ctx: Dict[str, Tuple[Optional[int], int, int]] = {}
        if matchmake_results:
            teams_map = matchmake_results.get("teams", {})
            team_stats_map = matchmake_results.get("team_stats", {})
            # Infer game_team_size from matchup spec if embedded, else default
            matchup_spec_echo = matchmake_results.get("_matchup_spec", {})
            game_team_size_default = matchup_spec_echo.get(
                "teams_per_game", spec.default_game_team_size
            )
            for tid, members in teams_map.items():
                ts = len(members)
                for m in members:
                    player_ctx[m] = (tid, ts, game_team_size_default)
        for name in pool:
            if name not in player_ctx:
                player_ctx[name] = (None, spec.default_team_size, spec.default_game_team_size)

        # --- Compute per-player MMR -----------------------------------------
        player_mmr: Dict[str, float] = {}
        for name in pool:
            fv = np.array(analyzer.normalized_data[name], dtype=float)
            _, ts, gts = player_ctx[name]
            mmr_val = formula.player_mmr(
                fv, headers,
                team_size=ts,
                game_team_size=gts,
                player_name=name,
            )
            # Clamp
            if spec.mmr_floor is not None:
                mmr_val = max(mmr_val, spec.mmr_floor)
            if spec.mmr_ceil is not None:
                mmr_val = min(mmr_val, spec.mmr_ceil)
            player_mmr[name] = float(mmr_val)

        # --- Rank players -----------------------------------------------------
        player_rank = sorted(player_mmr.items(), key=lambda x: x[1], reverse=True)

        # --- Compute per-team MMR (if matchmake_results supplied) -----------
        team_mmr: Dict[int, float] = {}
        team_rank: List[Tuple[int, float]] = []
        if matchmake_results:
            teams_map = matchmake_results.get("teams", {})
            agg = spec.team_aggregation
            for tid, members in teams_map.items():
                p_mmrs = [player_mmr[m] for m in members if m in player_mmr]
                if not p_mmrs:
                    team_mmr[tid] = 0.0
                    continue
                if agg == "mean":
                    t_mmr = float(np.mean(p_mmrs))
                elif agg == "sum":
                    t_mmr = float(np.sum(p_mmrs))
                elif agg == "min":
                    t_mmr = float(np.min(p_mmrs))
                elif agg == "max":
                    t_mmr = float(np.max(p_mmrs))
                elif agg == "median":
                    t_mmr = float(np.median(p_mmrs))
                else:
                    t_mmr = formula.team_mmr(p_mmrs)
                if spec.mmr_floor is not None:
                    t_mmr = max(t_mmr, spec.mmr_floor)
                if spec.mmr_ceil is not None:
                    t_mmr = min(t_mmr, spec.mmr_ceil)
                team_mmr[tid] = float(t_mmr)
            team_rank = sorted(team_mmr.items(), key=lambda x: x[1], reverse=True)

        # --- Summary stats ---------------------------------------------------
        all_mmr_vals = list(player_mmr.values())
        mmr_stats = {
            "min": float(np.min(all_mmr_vals)) if all_mmr_vals else 0.0,
            "max": float(np.max(all_mmr_vals)) if all_mmr_vals else 0.0,
            "mean": float(np.mean(all_mmr_vals)) if all_mmr_vals else 0.0,
            "std": float(np.std(all_mmr_vals)) if all_mmr_vals else 0.0,
            "median": float(np.median(all_mmr_vals)) if all_mmr_vals else 0.0,
        }

        # --- Console output --------------------------------------------------
        print(f"\n{'=' * 80}")
        print("MMR RESULTS")
        print(f"{'=' * 80}")
        print(f"  Formula          : {formula.name}")
        print(f"  Players          : {len(player_mmr)}")
        print(f"  MMR range        : {mmr_stats['min']:.1f} – {mmr_stats['max']:.1f}")
        print(f"  MMR mean ± std   : {mmr_stats['mean']:.1f} ± {mmr_stats['std']:.1f}")
        print(f"  Team aggregation : {spec.team_aggregation}")

        print("\n  Player Rankings:")
        for rank_pos, (pname, pmmr) in enumerate(player_rank, 1):
            tid_str = ""
            if pname in player_ctx and player_ctx[pname][0] is not None:
                tid_str = f"  [Team {player_ctx[pname][0]}]"
            print(f"    #{rank_pos:>3}  {pname:<30} MMR={pmmr:>8.1f}{tid_str}")

        if team_rank:
            print("\n  Team Rankings:")
            for rank_pos, (tid, tmmr) in enumerate(team_rank, 1):
                members = matchmake_results["teams"].get(tid, [])
                print(
                    f"    #{rank_pos}  Team {tid:<4} MMR={tmmr:>8.1f}"
                    f"  ({', '.join(members)})"
                )

        return {
            "formula": formula.name,
            "player_mmr": player_mmr,
            "player_rank": player_rank,
            "team_mmr": team_mmr,
            "team_rank": team_rank,
            "mmr_stats": mmr_stats,
            "spec_echo": {
                "formula": formula.name,
                "team_aggregation": spec.team_aggregation,
                "default_team_size": spec.default_team_size,
                "default_game_team_size": spec.default_game_team_size,
                "mmr_floor": spec.mmr_floor,
                "mmr_ceil": spec.mmr_ceil,
            },
        }

    def update_mmr_from_outcome(
        self,
        mmr_results: Dict,
        winning_team_id: int,
        losing_team_ids: List[int],
        matchmake_results: Dict,
        k_factor: float = 32.0,
        draw: bool = False,
        *,
        formula: MMRFormulaLike = None,
    ) -> Dict:
        """
        Apply an Elo-style post-game MMR adjustment to team and player ratings.

        The expected win probability for a team is calculated with the
        standard Elo formula::

            E_A = 1 / (1 + 10 ** ((MMR_B - MMR_A) / 400))

        Each team's MMR is then updated by ``K × (S − E)``, and all player
        MMRs within a team are shifted by the same absolute delta.

        Supports any number of losing teams (the winner is compared against
        the average MMR of all losers).

        The optional ``formula=`` parameter accepts the same string shorthands
        as :meth:`compute_mmr` (see :data:`MMR_FORMULAS`).  It is stored in
        ``last_update["formula"]`` for auditability but does **not** recompute
        ratings — it only records which formula the update was associated with.

        Args:
            mmr_results: Output from :meth:`compute_mmr`.
            winning_team_id: Team id of the winner.
            losing_team_ids: Team ids of all losing teams.
            matchmake_results: Output from :meth:`matchmake` (for
                team membership lookup).
            k_factor: Elo K-factor (default 32).  Higher = faster rating
                movement.
            draw: If ``True``, treat the outcome as a draw (S = 0.5 for all).
            formula: Optional formula name or instance for audit logging.
                Defaults to the formula recorded in *mmr_results*.

        Returns:
            Updated ``mmr_results`` dict (a **new** dict; the original is not
            mutated) with the same structure plus a ``"last_update"`` key
            summarising the deltas applied.
        """
        import copy
        updated = copy.deepcopy(mmr_results)

        team_mmr = updated["team_mmr"]
        player_mmr = updated["player_mmr"]
        teams_map = matchmake_results.get("teams", {})

        if winning_team_id not in team_mmr:
            raise ValueError(f"Winning team id {winning_team_id} not found in mmr_results.")
        missing_losers = [t for t in losing_team_ids if t not in team_mmr]
        if missing_losers:
            raise ValueError(f"Losing team ids not found in mmr_results: {missing_losers}")

        mmr_winner = team_mmr[winning_team_id]
        mmr_loser_avg = float(np.mean([team_mmr[t] for t in losing_team_ids]))

        def elo_expected(rating_a: float, rating_b: float) -> float:
            return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))

        deltas: Dict[int, float] = {}

        if draw:
            s_winner, s_loser = 0.5, 0.5
        else:
            s_winner, s_loser = 1.0, 0.0

        # Winner update
        e_win = elo_expected(mmr_winner, mmr_loser_avg)
        delta_win = k_factor * (s_winner - e_win)
        team_mmr[winning_team_id] = float(mmr_winner + delta_win)
        deltas[winning_team_id] = float(delta_win)
        for m in teams_map.get(winning_team_id, []):
            if m in player_mmr:
                player_mmr[m] = float(player_mmr[m] + delta_win)

        # Loser(s) update
        for tid in losing_team_ids:
            mmr_t = team_mmr[tid]
            e_lose = elo_expected(mmr_t, mmr_winner)
            delta_lose = k_factor * (s_loser - e_lose)
            team_mmr[tid] = float(mmr_t + delta_lose)
            deltas[tid] = float(delta_lose)
            for m in teams_map.get(tid, []):
                if m in player_mmr:
                    player_mmr[m] = float(player_mmr[m] + delta_lose)

        # Re-rank
        updated["player_rank"] = sorted(
            player_mmr.items(), key=lambda x: x[1], reverse=True
        )
        updated["team_rank"] = sorted(
            team_mmr.items(), key=lambda x: x[1], reverse=True
        )
        # Refresh stats
        vals = list(player_mmr.values())
        updated["mmr_stats"] = {
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "median": float(np.median(vals)),
        }
        # Resolve formula name for audit trail (never re-computes ratings)
        _audit_formula_name: str
        if formula is not None:
            try:
                _audit_formula_name = resolve_mmr_formula(formula).name
            except (ValueError, TypeError):
                _audit_formula_name = str(formula)
        else:
            _audit_formula_name = mmr_results.get("formula", "unknown")

        updated["last_update"] = {
            "k_factor": k_factor,
            "draw": draw,
            "winning_team": winning_team_id,
            "losing_teams": losing_team_ids,
            "deltas": deltas,
            "formula": _audit_formula_name,
        }

        # Console output
        print(f"\n{'=' * 80}")
        print("MMR UPDATE (Elo-style)")
        print(f"{'=' * 80}")
        outcome_str = "DRAW" if draw else "WIN"
        print(f"  Outcome : {outcome_str}")
        print(f"  K-factor: {k_factor}")
        for tid, delta in deltas.items():
            sign = "+" if delta >= 0 else ""
            members = teams_map.get(tid, [])
            print(
                f"  Team {tid}: {sign}{delta:+.1f}  →  {team_mmr[tid]:.1f}"
                f"  ({', '.join(members)})"
            )

        return updated

    def export_mmr(
        self,
        mmr_results: Dict,
        filename: str = "mmr_results.json",
    ):
        """
        Export MMR results to a JSON file.

        Args:
            mmr_results: Output dict from :meth:`compute_mmr` (or
                :meth:`update_mmr_from_outcome`).
            filename: Destination file path.
        """
        export_data = {
            "formula": mmr_results.get("formula", ""),
            "mmr_stats": mmr_results.get("mmr_stats", {}),
            "spec_echo": mmr_results.get("spec_echo", {}),
            "player_mmr": mmr_results.get("player_mmr", {}),
            "player_rank": [
                {"rank": i + 1, "player": name, "mmr": mmr}
                for i, (name, mmr) in enumerate(mmr_results.get("player_rank", []))
            ],
            "team_mmr": {
                str(tid): mmr for tid, mmr in mmr_results.get("team_mmr", {}).items()
            },
            "team_rank": [
                {"rank": i + 1, "team_id": tid, "mmr": mmr}
                for i, (tid, mmr) in enumerate(mmr_results.get("team_rank", []))
            ],
        }
        if "last_update" in mmr_results:
            lu = mmr_results["last_update"]
            export_data["last_update"] = {
                **lu,
                "deltas": {str(k): v for k, v in lu.get("deltas", {}).items()},
            }
        with open(filename, "w", encoding="utf8") as f:
            json.dump(export_data, f, indent=2)
        print(f"\n✓ MMR results exported to {filename}")

    def plot_mmr(
        self,
        mmr_results: Dict,
        top_n: int = 20,
        title: str = "Player MMR Rankings",
        save_path: Optional[str] = None,
        show: bool = True,
        color_by_team: bool = True,
        matchmake_results: Optional[Dict] = None,
    ):
        """
        Bar chart of player MMR rankings.

        Args:
            mmr_results: Output from :meth:`compute_mmr`.
            top_n: Maximum number of players to display (default 20).
            title: Chart title.
            save_path: Optional path to save a PNG.
            show: Whether to display the chart interactively.
            color_by_team: If ``True`` and *matchmake_results* is provided,
                bars are colored by team membership.
            matchmake_results: Passed to enable team-color mode.
        """
        player_rank = mmr_results.get("player_rank", [])
        if not player_rank:
            print("No MMR data to plot.")
            return

        display = player_rank[:top_n]
        names = [n for n, _ in display]
        values = [v for _, v in display]

        # Build team color map
        bar_colors = None
        if color_by_team and matchmake_results is not None:
            teams_map = matchmake_results.get("teams", {})
            player_to_team: Dict[str, int] = {}
            for tid, members in teams_map.items():
                for m in members:
                    player_to_team[m] = tid
            unique_teams = sorted({player_to_team.get(n, 0) for n in names})
            palette = self._generate_distinct_colors(len(unique_teams))
            team_color_map = {tid: palette[i] for i, tid in enumerate(unique_teams)}
            bar_colors = [team_color_map.get(player_to_team.get(n, 0), "#aaaaaa") for n in names]

        fig, ax = plt.subplots(figsize=(max(10, len(names) * 0.55), 6))
        x = np.arange(len(names))
        ax.bar(x, values, color=bar_colors or "#4c72b0", edgecolor="white", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=45, ha="right", fontsize=9)
        ax.set_ylabel("MMR")
        ax.set_title(f"{title}  [{mmr_results.get('formula', '')}]")

        # Annotate bars
        for xi, val in zip(x, values):
            ax.text(xi, val + (max(values) - min(values)) * 0.01, f"{val:.0f}",
                    ha="center", va="bottom", fontsize=7)

        # Legend for teams
        if color_by_team and matchmake_results is not None and bar_colors:
            from matplotlib.patches import Patch
            legend_elements = [
                Patch(facecolor=team_color_map[tid], label=f"Team {tid}")
                for tid in unique_teams
            ]
            ax.legend(handles=legend_elements, title="Team",
                      bbox_to_anchor=(1.01, 1), loc="upper left")

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"✓ Saved MMR chart to {save_path}")
        if show:
            plt.show()
        else:
            plt.close()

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
    # Compare & find-similar API
    # ------------------------------------------------------------------

    def compare_teams(
            self,
            team_id_a: int,
            team_id_b: int,
            results: Dict,
            top_n_features: int = 10,
            metric: str = 'euclidean',
    ) -> Dict:
        """
        Compare two teams from a :meth:`matchmake` result by their centroid vectors.

        Mirrors :meth:`~MultiDimensionalAnalyzerClass.MultiDimensionalAnalyzer.compare_entities`
        but operates on team centroids rather than individual entity vectors.

        Args:
            team_id_a: ID of the first team (key in ``results['teams']``).
            team_id_b: ID of the second team.
            results: Output dict from :meth:`matchmake`.
            top_n_features: Number of top features to highlight.
            metric: ``'cosine'``, ``'euclidean'``, or ``'partwise'``.

        Returns:
            Dictionary with:

            - ``team_a`` / ``team_b`` – team ids
            - ``metric`` – metric used
            - ``overall_score`` – similarity or distance between centroids
            - ``euclidean`` – euclidean distance (always computed)
            - ``centroid_a`` / ``centroid_b`` – raw centroid vectors
            - ``strength_a`` / ``strength_b`` – L2 norms of centroids
            - ``cohesion_a`` / ``cohesion_b`` – internal cohesion scores
            - ``per_feature_diffs`` – all features sorted by |Δ| descending
            - ``top_feature_diffs`` – top N most differing features
            - ``top_feature_similar`` – top N most similar features
            - ``per_feature_contribs`` – per-feature contributions to score
            - ``top_contribs`` – top N contributors
            - ``category_scores`` – per-category scores (if categories defined)
        """
        if metric not in ('cosine', 'euclidean', 'partwise'):
            raise ValueError(f"metric must be 'cosine', 'euclidean' or 'partwise', got '{metric}'")

        team_stats = results['team_stats']
        if team_id_a not in team_stats:
            raise ValueError(f"Team id {team_id_a} not found in results.")
        if team_id_b not in team_stats:
            raise ValueError(f"Team id {team_id_b} not found in results.")

        analyzer = self.analyzer
        names_a = results['teams'][team_id_a]
        names_b = results['teams'][team_id_b]

        vec_a = np.array(team_stats[team_id_a]['centroid'], dtype=float)
        vec_b = np.array(team_stats[team_id_b]['centroid'], dtype=float)
        norm_a = float(np.linalg.norm(vec_a))
        norm_b = float(np.linalg.norm(vec_b))

        # Overall score
        if metric == 'cosine':
            overall_score = float(np.dot(vec_a, vec_b) / (norm_a * norm_b)) \
                if norm_a > 0 and norm_b > 0 else 0.0
        elif metric == 'euclidean':
            overall_score = float(np.linalg.norm(vec_a - vec_b))
        else:  # partwise
            overall_score = float(sum(abs(vec_a[i] - vec_b[i]) for i in range(len(vec_a))))

        euclidean = float(np.linalg.norm(vec_a - vec_b))

        # Per-feature diffs
        per_feature = []
        for i, feat in enumerate(analyzer.headers):
            a_val = float(vec_a[i])
            b_val = float(vec_b[i])
            diff = abs(a_val - b_val)
            per_feature.append((feat, a_val, b_val, diff))

        per_feature.sort(key=lambda x: x[3], reverse=True)
        top_feature_diffs = per_feature[:top_n_features]
        top_feature_similar = sorted(per_feature, key=lambda x: x[3])[:top_n_features]

        # Per-feature contributions
        per_feature_contribs = []
        if metric == 'cosine':
            denom = norm_a * norm_b if norm_a > 0 and norm_b > 0 else 1.0
            for i, feat in enumerate(analyzer.headers):
                contrib = (vec_a[i] * vec_b[i]) / denom
                per_feature_contribs.append((feat, float(vec_a[i]), float(vec_b[i]), float(contrib)))
        elif metric == 'euclidean':
            for i, feat in enumerate(analyzer.headers):
                contrib = (vec_a[i] - vec_b[i]) ** 2
                per_feature_contribs.append((feat, float(vec_a[i]), float(vec_b[i]), float(contrib)))
        else:  # partwise
            for i, feat in enumerate(analyzer.headers):
                contrib = abs(vec_a[i] - vec_b[i])
                per_feature_contribs.append((feat, float(vec_a[i]), float(vec_b[i]), float(contrib)))

        per_feature_contribs.sort(key=lambda x: abs(x[3]), reverse=True)
        top_contribs = per_feature_contribs[:top_n_features]

        # Category-level scores
        category_scores = {}
        if analyzer.has_categories:
            for cat, cat_data in analyzer.category_normalized_data.items():
                vecs_a = [np.array(cat_data[m], dtype=float) for m in names_a if m in cat_data]
                vecs_b = [np.array(cat_data[m], dtype=float) for m in names_b if m in cat_data]
                if not vecs_a or not vecs_b:
                    category_scores[cat] = None
                    continue
                ca = np.mean(vecs_a, axis=0)
                cb = np.mean(vecs_b, axis=0)
                na, nb = np.linalg.norm(ca), np.linalg.norm(cb)
                if metric == 'cosine':
                    cat_score = float(np.dot(ca, cb) / (na * nb)) if na > 0 and nb > 0 else 0.0
                elif metric == 'euclidean':
                    cat_score = float(np.linalg.norm(ca - cb))
                else:
                    cat_score = float(sum(abs(ca[i] - cb[i]) for i in range(len(ca))))
                category_scores[cat] = cat_score

        # Console output
        if metric == 'cosine':
            score_label, contrib_label, better_label = 'cosine similarity', 'contribution to cosine', 'higher'
        elif metric == 'euclidean':
            score_label, contrib_label, better_label = 'euclidean distance', 'squared difference', 'lower'
        else:
            score_label, contrib_label, better_label = 'partwise distance', 'partwise difference', 'lower'

        lines = [
            f"\n{'=' * 80}",
            f"COMPARE TEAMS: Team {team_id_a} ⇄ Team {team_id_b}  [metric: {metric}]",
            f"{'=' * 80}",
            f"  Team {team_id_a} members : {', '.join(names_a)}",
            f"  Team {team_id_b} members : {', '.join(names_b)}",
            f"  Overall {score_label} = {overall_score:.4f}",
        ]
        if metric != 'euclidean':
            lines.append(f"  Euclidean distance        = {euclidean:.4f}")
        lines += [
            f"  Strength  Team {team_id_a}={team_stats[team_id_a]['strength']:.4f}  "
            f"Team {team_id_b}={team_stats[team_id_b]['strength']:.4f}",
            f"  Cohesion  Team {team_id_a}={team_stats[team_id_a]['internal_cohesion']:.4f}  "
            f"Team {team_id_b}={team_stats[team_id_b]['internal_cohesion']:.4f}",
            "  Top differing features (biggest Δ):",
        ]
        for feat, av, bv, diff in top_feature_diffs:
            lines.append(f"    - {feat}: T{team_id_a}={av:.4f}, T{team_id_b}={bv:.4f} (Δ={diff:.4f})")
        lines.append("  Top similar features (smallest Δ):")
        for feat, av, bv, diff in top_feature_similar:
            lines.append(f"    - {feat}: T{team_id_a}={av:.4f}, T{team_id_b}={bv:.4f} (Δ={diff:.4f})")
        lines.append(f"  Top features by {contrib_label}:")
        for feat, av, bv, contrib in top_contribs:
            lines.append(f"    - {feat}: contrib={contrib:.4f} (T{team_id_a}={av:.4f}, T{team_id_b}={bv:.4f})")
        if category_scores:
            lines.append(f"  Per-category {score_label}s:")
            for cat, score in category_scores.items():
                if score is None:
                    lines.append(f"    - {cat}: data missing")
                else:
                    lines.append(f"    - {cat}: {score:.4f}")
        print("\n".join(lines))

        return {
            'team_a': team_id_a,
            'team_b': team_id_b,
            'metric': metric,
            'overall_score': overall_score,
            'euclidean': euclidean,
            'centroid_a': vec_a.tolist(),
            'centroid_b': vec_b.tolist(),
            'strength_a': team_stats[team_id_a]['strength'],
            'strength_b': team_stats[team_id_b]['strength'],
            'cohesion_a': team_stats[team_id_a]['internal_cohesion'],
            'cohesion_b': team_stats[team_id_b]['internal_cohesion'],
            'per_feature_diffs': per_feature,
            'top_feature_diffs': top_feature_diffs,
            'top_feature_similar': top_feature_similar,
            'per_feature_contribs': per_feature_contribs,
            'top_contribs': top_contribs,
            'category_scores': category_scores,
        }

    def compare_team_to_group(
            self,
            team_id: int,
            group_team_ids: List[int],
            results: Dict,
            top_n_features: int = 10,
            metric: str = 'euclidean',
    ) -> Dict:
        """
        Compare one team's centroid against the super-centroid of a group of teams.

        Mirrors
        :meth:`~MultiDimensionalAnalyzerClass.MultiDimensionalAnalyzer.compare_entity_to_group`
        at the team level.

        Args:
            team_id: ID of the team to compare.
            group_team_ids: IDs of teams that form the reference group.
            results: Output dict from :meth:`matchmake`.
            top_n_features: Number of top features to highlight.
            metric: ``'cosine'``, ``'euclidean'``, or ``'partwise'``.

        Returns:
            Dictionary with:

            - ``team`` – the queried team id
            - ``group`` – list of team ids in the reference group
            - ``metric`` – metric used
            - ``overall_score`` – similarity/distance to group centroid
            - ``euclidean`` – euclidean distance (always computed)
            - ``team_centroid`` – centroid of the queried team
            - ``group_centroid`` – super-centroid of the reference group
            - ``neighbor_rank`` – rank of the team among all teams vs. group centroid
            - ``per_feature_diffs``, ``top_feature_diffs``, ``top_feature_similar``
            - ``per_feature_contribs``, ``top_contribs``
            - ``category_scores``
        """
        if metric not in ('cosine', 'euclidean', 'partwise'):
            raise ValueError(f"metric must be 'cosine', 'euclidean' or 'partwise', got '{metric}'")

        team_stats = results['team_stats']
        if team_id not in team_stats:
            raise ValueError(f"Team id {team_id} not found in results.")
        missing = [t for t in group_team_ids if t not in team_stats]
        if missing:
            raise ValueError(f"Group team ids not found in results: {missing}")

        analyzer = self.analyzer

        vec_team = np.array(team_stats[team_id]['centroid'], dtype=float)

        # Build group super-centroid (exclude the query team itself)
        group_for_centroid = [t for t in group_team_ids if t != team_id]
        if not group_for_centroid:
            raise ValueError("Group is empty after excluding the target team itself.")

        group_centroids = np.array(
            [team_stats[t]['centroid'] for t in group_for_centroid], dtype=float
        )
        group_centroid = np.mean(group_centroids, axis=0)

        norm_t = float(np.linalg.norm(vec_team))
        norm_g = float(np.linalg.norm(group_centroid))

        if metric == 'cosine':
            overall_score = float(np.dot(vec_team, group_centroid) / (norm_t * norm_g)) \
                if norm_t > 0 and norm_g > 0 else 0.0
        elif metric == 'euclidean':
            overall_score = float(np.linalg.norm(vec_team - group_centroid))
        else:
            overall_score = float(sum(abs(vec_team[i] - group_centroid[i]) for i in range(len(vec_team))))

        euclidean = float(np.linalg.norm(vec_team - group_centroid))

        # Per-feature diffs
        per_feature = []
        for i, feat in enumerate(analyzer.headers):
            t_val = float(vec_team[i])
            g_val = float(group_centroid[i])
            diff = abs(t_val - g_val)
            per_feature.append((feat, t_val, g_val, diff))

        per_feature.sort(key=lambda x: x[3], reverse=True)
        top_feature_diffs = per_feature[:top_n_features]
        top_feature_similar = sorted(per_feature, key=lambda x: x[3])[:top_n_features]

        # Per-feature contributions
        per_feature_contribs = []
        if metric == 'cosine':
            denom = norm_t * norm_g if norm_t > 0 and norm_g > 0 else 1.0
            for i, feat in enumerate(analyzer.headers):
                contrib = (vec_team[i] * group_centroid[i]) / denom
                per_feature_contribs.append((feat, float(vec_team[i]), float(group_centroid[i]), float(contrib)))
        elif metric == 'euclidean':
            for i, feat in enumerate(analyzer.headers):
                contrib = (vec_team[i] - group_centroid[i]) ** 2
                per_feature_contribs.append((feat, float(vec_team[i]), float(group_centroid[i]), float(contrib)))
        else:
            for i, feat in enumerate(analyzer.headers):
                contrib = abs(vec_team[i] - group_centroid[i])
                per_feature_contribs.append((feat, float(vec_team[i]), float(group_centroid[i]), float(contrib)))

        per_feature_contribs.sort(key=lambda x: abs(x[3]), reverse=True)
        top_contribs = per_feature_contribs[:top_n_features]

        # Category-level scores
        category_scores = {}
        if analyzer.has_categories:
            for cat, cat_data in analyzer.category_normalized_data.items():
                t_members = results['teams'][team_id]
                group_members = [m for t in group_for_centroid for m in results['teams'][t]]
                vecs_t = [np.array(cat_data[m], dtype=float) for m in t_members if m in cat_data]
                vecs_g = [np.array(cat_data[m], dtype=float) for m in group_members if m in cat_data]
                if not vecs_t or not vecs_g:
                    category_scores[cat] = None
                    continue
                ct = np.mean(vecs_t, axis=0)
                cg = np.mean(vecs_g, axis=0)
                nt, ng = np.linalg.norm(ct), np.linalg.norm(cg)
                if metric == 'cosine':
                    cat_score = float(np.dot(ct, cg) / (nt * ng)) if nt > 0 and ng > 0 else 0.0
                elif metric == 'euclidean':
                    cat_score = float(np.linalg.norm(ct - cg))
                else:
                    cat_score = float(sum(abs(ct[i] - cg[i]) for i in range(len(ct))))
                category_scores[cat] = cat_score

        # Neighbor rank among all teams vs. group centroid
        all_team_ids = sorted(results['teams'].keys())
        sims = []
        for tid in all_team_ids:
            v = np.array(team_stats[tid]['centroid'], dtype=float)
            nv = float(np.linalg.norm(v))
            if metric == 'cosine':
                s = float(np.dot(group_centroid, v) / (norm_g * nv)) if norm_g > 0 and nv > 0 else 0.0
            elif metric == 'euclidean':
                s = float(np.linalg.norm(group_centroid - v))
            else:
                s = float(sum(abs(group_centroid[i] - v[i]) for i in range(len(group_centroid))))
            sims.append((tid, s))

        sims.sort(key=lambda x: x[1], reverse=(metric == 'cosine'))
        rank = next((i for i, (tid, _) in enumerate(sims, start=1) if tid == team_id), None)

        if metric == 'cosine':
            score_label, contrib_label, better_label = 'cosine similarity', 'contribution to cosine', 'higher'
        elif metric == 'euclidean':
            score_label, contrib_label, better_label = 'euclidean distance', 'squared difference', 'lower'
        else:
            score_label, contrib_label, better_label = 'partwise distance', 'partwise difference', 'lower'

        lines = [
            f"\n{'=' * 80}",
            f"COMPARE TEAM {team_id} ⇄ GROUP {group_for_centroid}  [metric: {metric}]",
            f"{'=' * 80}",
            f"  Team {team_id} members : {', '.join(results['teams'][team_id])}",
            f"  Group teams centroid built from: {group_for_centroid}",
            f"  Overall {score_label} to group centroid = {overall_score:.4f}",
        ]
        if metric != 'euclidean':
            lines.append(f"  Euclidean distance                       = {euclidean:.4f}")
        if rank is not None:
            lines.append(
                f"  Team {team_id} ranks #{rank} ({better_label} is closer) "
                f"to the group centroid out of {len(sims)} teams"
            )
        lines.append("  Top differing features vs. group centroid:")
        for feat, tv, gv, diff in top_feature_diffs:
            lines.append(f"    - {feat}: team={tv:.4f}, group={gv:.4f} (Δ={diff:.4f})")
        lines.append("  Top similar features vs. group centroid (smallest Δ):")
        for feat, tv, gv, diff in top_feature_similar:
            lines.append(f"    - {feat}: team={tv:.4f}, group={gv:.4f} (Δ={diff:.4f})")
        lines.append(f"  Top features by {contrib_label}:")
        for feat, tv, gv, contrib in top_contribs:
            lines.append(f"    - {feat}: contrib={contrib:.4f} (team={tv:.4f}, group={gv:.4f})")
        if category_scores:
            lines.append(f"  Per-category {score_label}s:")
            for cat, score in category_scores.items():
                if score is None:
                    lines.append(f"    - {cat}: data missing")
                else:
                    lines.append(f"    - {cat}: {score:.4f}")
        print("\n".join(lines))

        return {
            'team': team_id,
            'group': group_for_centroid,
            'metric': metric,
            'overall_score': overall_score,
            'euclidean': euclidean,
            'team_centroid': vec_team.tolist(),
            'group_centroid': group_centroid.tolist(),
            'neighbor_rank': rank,
            'total_teams_compared': len(sims),
            'per_feature_diffs': per_feature,
            'top_feature_diffs': top_feature_diffs,
            'top_feature_similar': top_feature_similar,
            'per_feature_contribs': per_feature_contribs,
            'top_contribs': top_contribs,
            'category_scores': category_scores,
        }

    def find_similar_teams(
            self,
            team_id: int,
            results: Dict,
            top_n: int = 3,
            metric: str = 'euclidean',
    ) -> List[Tuple[int, float]]:
        """
        Find the most similar teams to a given team by centroid distance.

        Mirrors
        :meth:`~MultiDimensionalAnalyzerClass.MultiDimensionalAnalyzer.find_similar_entities`
        at the team level.

        Args:
            team_id: ID of the query team.
            results: Output dict from :meth:`matchmake`.
            top_n: Number of similar teams to return.
            metric: ``'cosine'``, ``'euclidean'``, or ``'partwise'``.

        Returns:
            List of ``(other_team_id, score)`` tuples, ordered best-first
            (highest cosine similarity, or lowest distance).
        """
        if metric not in ('cosine', 'euclidean', 'partwise'):
            raise ValueError(f"metric must be 'cosine', 'euclidean' or 'partwise', got '{metric}'")

        team_stats = results['team_stats']
        if team_id not in team_stats:
            raise ValueError(f"Team id {team_id} not found in results.")

        target = np.array(team_stats[team_id]['centroid'], dtype=float)
        norm_target = float(np.linalg.norm(target))

        if metric == 'cosine':
            label = 'most similar (by cosine similarity; higher is better)'
        elif metric == 'euclidean':
            label = 'closest (by euclidean distance; lower is better)'
        else:
            label = 'closest (by partwise distance; lower is better)'

        print(f"\nFinding teams similar to Team {team_id} ({metric}):")

        scores = []
        for tid, stats in team_stats.items():
            if tid == team_id:
                continue
            vec = np.array(stats['centroid'], dtype=float)
            nv = float(np.linalg.norm(vec))
            if metric == 'cosine':
                score = float(np.dot(target, vec) / (norm_target * nv)) \
                    if norm_target > 0 and nv > 0 else 0.0
            elif metric == 'euclidean':
                score = float(np.linalg.norm(target - vec))
            else:
                score = float(sum(abs(target[i] - vec[i]) for i in range(len(target))))
            scores.append((tid, score))

        scores.sort(key=lambda x: x[1], reverse=(metric == 'cosine'))

        print(f"  Top {min(top_n, len(scores))} {label}:")
        for i, (tid, score) in enumerate(scores[:top_n], 1):
            members_str = ', '.join(results['teams'][tid])
            print(f"    {i}. Team {tid} (score={score:.4f}): {members_str}")

        return scores[:top_n]

    def find_similar_entities(
            self,
            entity_name: str,
            top_n: int = 5,
            use_category: Optional[str] = None,
            metric: str = 'cosine',
    ) -> List[Tuple[str, float]]:
        """
        Find the most similar entities to a given entity using the underlying analyzer.

        Delegates directly to
        :meth:`~MultiDimensionalAnalyzerClass.MultiDimensionalAnalyzer.find_similar_entities`
        so callers can query entity-level similarity without leaving the
        :class:`Matchmaker` API.

        Args:
            entity_name: Name of the entity to compare.
            top_n: Number of similar entities to return.
            use_category: If set, compare only on this category's features.
            metric: ``'cosine'`` (default), ``'euclidean'``, or ``'partwise'``.

        Returns:
            List of ``(name, score)`` tuples ordered best-first.
        """
        return self.analyzer.find_similar_entities(
            entity_name,
            top_n=top_n,
            use_category=use_category,
            metric=metric,
        )

    # ------------------------------------------------------------------
    # Compare & find-similar API
    # ------------------------------------------------------------------

    def compare_teams(
            self,
            team_id_a: int,
            team_id_b: int,
            results: Dict,
            top_n_features: int = 10,
            metric: str = 'euclidean',
    ) -> Dict:
        """
        Compare two teams from a :meth:`matchmake` result by their centroid vectors.

        Mirrors :meth:`~MultiDimensionalAnalyzerClass.MultiDimensionalAnalyzer.compare_entities`
        but operates on team centroids rather than individual entity vectors.

        Args:
            team_id_a: ID of the first team (key in ``results['teams']``).
            team_id_b: ID of the second team.
            results: Output dict from :meth:`matchmake`.
            top_n_features: Number of top features to highlight.
            metric: ``'cosine'``, ``'euclidean'``, or ``'partwise'``.

        Returns:
            Dictionary with:

            - ``team_a`` / ``team_b`` – team ids
            - ``metric`` – metric used
            - ``overall_score`` – similarity or distance between centroids
            - ``euclidean`` – euclidean distance (always computed)
            - ``centroid_a`` / ``centroid_b`` – raw centroid vectors
            - ``strength_a`` / ``strength_b`` – L2 norms of centroids
            - ``cohesion_a`` / ``cohesion_b`` – internal cohesion scores
            - ``per_feature_diffs`` – all features sorted by |Δ| descending
            - ``top_feature_diffs`` – top N most differing features
            - ``top_feature_similar`` – top N most similar features
            - ``per_feature_contribs`` – per-feature contributions to score
            - ``top_contribs`` – top N contributors
            - ``category_scores`` – per-category scores (if categories defined)
        """
        if metric not in ('cosine', 'euclidean', 'partwise'):
            raise ValueError(f"metric must be 'cosine', 'euclidean' or 'partwise', got '{metric}'")

        team_stats = results['team_stats']
        if team_id_a not in team_stats:
            raise ValueError(f"Team id {team_id_a} not found in results.")
        if team_id_b not in team_stats:
            raise ValueError(f"Team id {team_id_b} not found in results.")

        analyzer = self.analyzer
        names_a = results['teams'][team_id_a]
        names_b = results['teams'][team_id_b]

        vec_a = np.array(team_stats[team_id_a]['centroid'], dtype=float)
        vec_b = np.array(team_stats[team_id_b]['centroid'], dtype=float)
        norm_a = float(np.linalg.norm(vec_a))
        norm_b = float(np.linalg.norm(vec_b))

        # Overall score
        if metric == 'cosine':
            overall_score = float(np.dot(vec_a, vec_b) / (norm_a * norm_b)) \
                if norm_a > 0 and norm_b > 0 else 0.0
        elif metric == 'euclidean':
            overall_score = float(np.linalg.norm(vec_a - vec_b))
        else:  # partwise
            overall_score = float(sum(abs(vec_a[i] - vec_b[i]) for i in range(len(vec_a))))

        euclidean = float(np.linalg.norm(vec_a - vec_b))

        # Per-feature diffs
        per_feature = []
        for i, feat in enumerate(analyzer.headers):
            a_val = float(vec_a[i])
            b_val = float(vec_b[i])
            diff = abs(a_val - b_val)
            per_feature.append((feat, a_val, b_val, diff))

        per_feature.sort(key=lambda x: x[3], reverse=True)
        top_feature_diffs = per_feature[:top_n_features]
        top_feature_similar = sorted(per_feature, key=lambda x: x[3])[:top_n_features]

        # Per-feature contributions
        per_feature_contribs = []
        if metric == 'cosine':
            denom = norm_a * norm_b if norm_a > 0 and norm_b > 0 else 1.0
            for i, feat in enumerate(analyzer.headers):
                contrib = (vec_a[i] * vec_b[i]) / denom
                per_feature_contribs.append((feat, float(vec_a[i]), float(vec_b[i]), float(contrib)))
        elif metric == 'euclidean':
            for i, feat in enumerate(analyzer.headers):
                contrib = (vec_a[i] - vec_b[i]) ** 2
                per_feature_contribs.append((feat, float(vec_a[i]), float(vec_b[i]), float(contrib)))
        else:  # partwise
            for i, feat in enumerate(analyzer.headers):
                contrib = abs(vec_a[i] - vec_b[i])
                per_feature_contribs.append((feat, float(vec_a[i]), float(vec_b[i]), float(contrib)))

        per_feature_contribs.sort(key=lambda x: abs(x[3]), reverse=True)
        top_contribs = per_feature_contribs[:top_n_features]

        # Category-level scores
        category_scores = {}
        if analyzer.has_categories:
            for cat, cat_data in analyzer.category_normalized_data.items():
                vecs_a = [np.array(cat_data[m], dtype=float) for m in names_a if m in cat_data]
                vecs_b = [np.array(cat_data[m], dtype=float) for m in names_b if m in cat_data]
                if not vecs_a or not vecs_b:
                    category_scores[cat] = None
                    continue
                ca = np.mean(vecs_a, axis=0)
                cb = np.mean(vecs_b, axis=0)
                na, nb = np.linalg.norm(ca), np.linalg.norm(cb)
                if metric == 'cosine':
                    cat_score = float(np.dot(ca, cb) / (na * nb)) if na > 0 and nb > 0 else 0.0
                elif metric == 'euclidean':
                    cat_score = float(np.linalg.norm(ca - cb))
                else:
                    cat_score = float(sum(abs(ca[i] - cb[i]) for i in range(len(ca))))
                category_scores[cat] = cat_score

        # Console output
        if metric == 'cosine':
            score_label, contrib_label = 'cosine similarity', 'contribution to cosine'
        elif metric == 'euclidean':
            score_label, contrib_label = 'euclidean distance', 'squared difference'
        else:
            score_label, contrib_label = 'partwise distance', 'partwise difference'

        lines = [
            f"\n{'=' * 80}",
            f"COMPARE TEAMS: Team {team_id_a} ⇄ Team {team_id_b}  [metric: {metric}]",
            f"{'=' * 80}",
            f"  Team {team_id_a} members : {', '.join(names_a)}",
            f"  Team {team_id_b} members : {', '.join(names_b)}",
            f"  Overall {score_label} = {overall_score:.4f}",
        ]
        if metric != 'euclidean':
            lines.append(f"  Euclidean distance        = {euclidean:.4f}")
        lines += [
            f"  Strength  Team {team_id_a}={team_stats[team_id_a]['strength']:.4f}  "
            f"Team {team_id_b}={team_stats[team_id_b]['strength']:.4f}",
            f"  Cohesion  Team {team_id_a}={team_stats[team_id_a]['internal_cohesion']:.4f}  "
            f"Team {team_id_b}={team_stats[team_id_b]['internal_cohesion']:.4f}",
            "  Top differing features (biggest Δ):",
        ]
        for feat, av, bv, diff in top_feature_diffs:
            lines.append(f"    - {feat}: T{team_id_a}={av:.4f}, T{team_id_b}={bv:.4f} (Δ={diff:.4f})")
        lines.append("  Top similar features (smallest Δ):")
        for feat, av, bv, diff in top_feature_similar:
            lines.append(f"    - {feat}: T{team_id_a}={av:.4f}, T{team_id_b}={bv:.4f} (Δ={diff:.4f})")
        lines.append(f"  Top features by {contrib_label}:")
        for feat, av, bv, contrib in top_contribs:
            lines.append(f"    - {feat}: contrib={contrib:.4f} (T{team_id_a}={av:.4f}, T{team_id_b}={bv:.4f})")
        if category_scores:
            lines.append(f"  Per-category {score_label}s:")
            for cat, score in category_scores.items():
                if score is None:
                    lines.append(f"    - {cat}: data missing")
                else:
                    lines.append(f"    - {cat}: {score:.4f}")
        print("\n".join(lines))

        return {
            'team_a': team_id_a,
            'team_b': team_id_b,
            'metric': metric,
            'overall_score': overall_score,
            'euclidean': euclidean,
            'centroid_a': vec_a.tolist(),
            'centroid_b': vec_b.tolist(),
            'strength_a': team_stats[team_id_a]['strength'],
            'strength_b': team_stats[team_id_b]['strength'],
            'cohesion_a': team_stats[team_id_a]['internal_cohesion'],
            'cohesion_b': team_stats[team_id_b]['internal_cohesion'],
            'per_feature_diffs': per_feature,
            'top_feature_diffs': top_feature_diffs,
            'top_feature_similar': top_feature_similar,
            'per_feature_contribs': per_feature_contribs,
            'top_contribs': top_contribs,
            'category_scores': category_scores,
        }

    def compare_team_to_group(
            self,
            team_id: int,
            group_team_ids: List[int],
            results: Dict,
            top_n_features: int = 10,
            metric: str = 'euclidean',
    ) -> Dict:
        """
        Compare one team's centroid against the super-centroid of a group of teams.

        Mirrors
        :meth:`~MultiDimensionalAnalyzerClass.MultiDimensionalAnalyzer.compare_entity_to_group`
        at the team level.

        Args:
            team_id: ID of the team to compare.
            group_team_ids: IDs of teams that form the reference group.
            results: Output dict from :meth:`matchmake`.
            top_n_features: Number of top features to highlight.
            metric: ``'cosine'``, ``'euclidean'``, or ``'partwise'``.

        Returns:
            Dictionary with:

            - ``team`` – the queried team id
            - ``group`` – list of team ids in the reference group (target excluded)
            - ``metric`` – metric used
            - ``overall_score`` – similarity/distance to group centroid
            - ``euclidean`` – euclidean distance (always computed)
            - ``team_centroid`` / ``group_centroid`` – centroid vectors
            - ``neighbor_rank`` – rank of this team among all teams vs. group centroid
            - ``total_teams_compared`` – total teams ranked
            - ``per_feature_diffs``, ``top_feature_diffs``, ``top_feature_similar``
            - ``per_feature_contribs``, ``top_contribs``
            - ``category_scores``
        """
        if metric not in ('cosine', 'euclidean', 'partwise'):
            raise ValueError(f"metric must be 'cosine', 'euclidean' or 'partwise', got '{metric}'")

        team_stats = results['team_stats']
        if team_id not in team_stats:
            raise ValueError(f"Team id {team_id} not found in results.")
        missing = [t for t in group_team_ids if t not in team_stats]
        if missing:
            raise ValueError(f"Group team ids not found in results: {missing}")

        analyzer = self.analyzer

        vec_team = np.array(team_stats[team_id]['centroid'], dtype=float)

        # Build group super-centroid (exclude the query team itself)
        group_for_centroid = [t for t in group_team_ids if t != team_id]
        if not group_for_centroid:
            raise ValueError("Group is empty after excluding the target team itself.")

        group_centroids = np.array(
            [team_stats[t]['centroid'] for t in group_for_centroid], dtype=float
        )
        group_centroid = np.mean(group_centroids, axis=0)

        norm_t = float(np.linalg.norm(vec_team))
        norm_g = float(np.linalg.norm(group_centroid))

        if metric == 'cosine':
            overall_score = float(np.dot(vec_team, group_centroid) / (norm_t * norm_g)) \
                if norm_t > 0 and norm_g > 0 else 0.0
        elif metric == 'euclidean':
            overall_score = float(np.linalg.norm(vec_team - group_centroid))
        else:
            overall_score = float(sum(abs(vec_team[i] - group_centroid[i]) for i in range(len(vec_team))))

        euclidean = float(np.linalg.norm(vec_team - group_centroid))

        # Per-feature diffs
        per_feature = []
        for i, feat in enumerate(analyzer.headers):
            t_val = float(vec_team[i])
            g_val = float(group_centroid[i])
            diff = abs(t_val - g_val)
            per_feature.append((feat, t_val, g_val, diff))

        per_feature.sort(key=lambda x: x[3], reverse=True)
        top_feature_diffs = per_feature[:top_n_features]
        top_feature_similar = sorted(per_feature, key=lambda x: x[3])[:top_n_features]

        # Per-feature contributions
        per_feature_contribs = []
        if metric == 'cosine':
            denom = norm_t * norm_g if norm_t > 0 and norm_g > 0 else 1.0
            for i, feat in enumerate(analyzer.headers):
                contrib = (vec_team[i] * group_centroid[i]) / denom
                per_feature_contribs.append(
                    (feat, float(vec_team[i]), float(group_centroid[i]), float(contrib)))
        elif metric == 'euclidean':
            for i, feat in enumerate(analyzer.headers):
                contrib = (vec_team[i] - group_centroid[i]) ** 2
                per_feature_contribs.append(
                    (feat, float(vec_team[i]), float(group_centroid[i]), float(contrib)))
        else:
            for i, feat in enumerate(analyzer.headers):
                contrib = abs(vec_team[i] - group_centroid[i])
                per_feature_contribs.append(
                    (feat, float(vec_team[i]), float(group_centroid[i]), float(contrib)))

        per_feature_contribs.sort(key=lambda x: abs(x[3]), reverse=True)
        top_contribs = per_feature_contribs[:top_n_features]

        # Category-level scores
        category_scores = {}
        if analyzer.has_categories:
            for cat, cat_data in analyzer.category_normalized_data.items():
                t_members = results['teams'][team_id]
                group_members = [m for t in group_for_centroid for m in results['teams'][t]]
                vecs_t = [np.array(cat_data[m], dtype=float) for m in t_members if m in cat_data]
                vecs_g = [np.array(cat_data[m], dtype=float) for m in group_members if m in cat_data]
                if not vecs_t or not vecs_g:
                    category_scores[cat] = None
                    continue
                ct = np.mean(vecs_t, axis=0)
                cg = np.mean(vecs_g, axis=0)
                nt, ng = np.linalg.norm(ct), np.linalg.norm(cg)
                if metric == 'cosine':
                    cat_score = float(np.dot(ct, cg) / (nt * ng)) if nt > 0 and ng > 0 else 0.0
                elif metric == 'euclidean':
                    cat_score = float(np.linalg.norm(ct - cg))
                else:
                    cat_score = float(sum(abs(ct[i] - cg[i]) for i in range(len(ct))))
                category_scores[cat] = cat_score

        # Neighbor rank among all teams vs. group centroid
        all_team_ids = sorted(results['teams'].keys())
        sims = []
        for tid in all_team_ids:
            v = np.array(team_stats[tid]['centroid'], dtype=float)
            nv = float(np.linalg.norm(v))
            if metric == 'cosine':
                s = float(np.dot(group_centroid, v) / (norm_g * nv)) \
                    if norm_g > 0 and nv > 0 else 0.0
            elif metric == 'euclidean':
                s = float(np.linalg.norm(group_centroid - v))
            else:
                s = float(sum(abs(group_centroid[i] - v[i]) for i in range(len(group_centroid))))
            sims.append((tid, s))

        sims.sort(key=lambda x: x[1], reverse=(metric == 'cosine'))
        rank = next((i for i, (tid, _) in enumerate(sims, start=1) if tid == team_id), None)

        if metric == 'cosine':
            score_label, contrib_label, better_label = 'cosine similarity', 'contribution to cosine', 'higher'
        elif metric == 'euclidean':
            score_label, contrib_label, better_label = 'euclidean distance', 'squared difference', 'lower'
        else:
            score_label, contrib_label, better_label = 'partwise distance', 'partwise difference', 'lower'

        lines = [
            f"\n{'=' * 80}",
            f"COMPARE TEAM {team_id} ⇄ GROUP {group_for_centroid}  [metric: {metric}]",
            f"{'=' * 80}",
            f"  Team {team_id} members : {', '.join(results['teams'][team_id])}",
            f"  Group centroid built from teams: {group_for_centroid}",
            f"  Overall {score_label} to group centroid = {overall_score:.4f}",
        ]
        if metric != 'euclidean':
            lines.append(f"  Euclidean distance                       = {euclidean:.4f}")
        if rank is not None:
            lines.append(
                f"  Team {team_id} ranks #{rank} ({better_label} is closer) "
                f"to the group centroid out of {len(sims)} teams"
            )
        lines.append("  Top differing features vs. group centroid:")
        for feat, tv, gv, diff in top_feature_diffs:
            lines.append(f"    - {feat}: team={tv:.4f}, group={gv:.4f} (Δ={diff:.4f})")
        lines.append("  Top similar features vs. group centroid (smallest Δ):")
        for feat, tv, gv, diff in top_feature_similar:
            lines.append(f"    - {feat}: team={tv:.4f}, group={gv:.4f} (Δ={diff:.4f})")
        lines.append(f"  Top features by {contrib_label}:")
        for feat, tv, gv, contrib in top_contribs:
            lines.append(f"    - {feat}: contrib={contrib:.4f} (team={tv:.4f}, group={gv:.4f})")
        if category_scores:
            lines.append(f"  Per-category {score_label}s:")
            for cat, score in category_scores.items():
                if score is None:
                    lines.append(f"    - {cat}: data missing")
                else:
                    lines.append(f"    - {cat}: {score:.4f}")
        print("\n".join(lines))

        return {
            'team': team_id,
            'group': group_for_centroid,
            'metric': metric,
            'overall_score': overall_score,
            'euclidean': euclidean,
            'team_centroid': vec_team.tolist(),
            'group_centroid': group_centroid.tolist(),
            'neighbor_rank': rank,
            'total_teams_compared': len(sims),
            'per_feature_diffs': per_feature,
            'top_feature_diffs': top_feature_diffs,
            'top_feature_similar': top_feature_similar,
            'per_feature_contribs': per_feature_contribs,
            'top_contribs': top_contribs,
            'category_scores': category_scores,
        }

    def find_similar_teams(
            self,
            team_id: int,
            results: Dict,
            top_n: int = 3,
            metric: str = 'euclidean',
    ) -> List[Tuple[int, float]]:
        """
        Find the most similar teams to a given team by centroid distance.

        Mirrors
        :meth:`~MultiDimensionalAnalyzerClass.MultiDimensionalAnalyzer.find_similar_entities`
        at the team level.

        Args:
            team_id: ID of the query team.
            results: Output dict from :meth:`matchmake`.
            top_n: Number of similar teams to return.
            metric: ``'cosine'``, ``'euclidean'``, or ``'partwise'``.

        Returns:
            List of ``(other_team_id, score)`` tuples, ordered best-first
            (highest cosine similarity, or lowest distance).
        """
        if metric not in ('cosine', 'euclidean', 'partwise'):
            raise ValueError(f"metric must be 'cosine', 'euclidean' or 'partwise', got '{metric}'")

        team_stats = results['team_stats']
        if team_id not in team_stats:
            raise ValueError(f"Team id {team_id} not found in results.")

        target = np.array(team_stats[team_id]['centroid'], dtype=float)
        norm_target = float(np.linalg.norm(target))

        if metric == 'cosine':
            label = 'most similar (cosine similarity; higher is better)'
        elif metric == 'euclidean':
            label = 'closest (euclidean distance; lower is better)'
        else:
            label = 'closest (partwise distance; lower is better)'

        print(f"\nFinding teams similar to Team {team_id} ({metric}):")

        scores = []
        for tid, stats in team_stats.items():
            if tid == team_id:
                continue
            vec = np.array(stats['centroid'], dtype=float)
            nv = float(np.linalg.norm(vec))
            if metric == 'cosine':
                score = float(np.dot(target, vec) / (norm_target * nv)) \
                    if norm_target > 0 and nv > 0 else 0.0
            elif metric == 'euclidean':
                score = float(np.linalg.norm(target - vec))
            else:
                score = float(sum(abs(target[i] - vec[i]) for i in range(len(target))))
            scores.append((tid, score))

        scores.sort(key=lambda x: x[1], reverse=(metric == 'cosine'))

        print(f"  Top {min(top_n, len(scores))} {label}:")
        for i, (tid, score) in enumerate(scores[:top_n], 1):
            members_str = ', '.join(results['teams'][tid])
            print(f"    {i}. Team {tid} (score={score:.4f}): {members_str}")

        return scores[:top_n]

    def find_similar_entities(
            self,
            entity_name: str,
            top_n: int = 5,
            use_category: Optional[str] = None,
            metric: str = 'cosine',
    ) -> List[Tuple[str, float]]:
        """
        Find the most similar entities to a given entity using the underlying analyzer.

        Delegates directly to
        :meth:`~MultiDimensionalAnalyzerClass.MultiDimensionalAnalyzer.find_similar_entities`
        so callers can query entity-level similarity without leaving the
        :class:`Matchmaker` API.

        Args:
            entity_name: Name of the entity to compare.
            top_n: Number of similar entities to return.
            use_category: If set, compare only on this category's features.
            metric: ``'cosine'`` (default), ``'euclidean'``, or ``'partwise'``.

        Returns:
            List of ``(name, score)`` tuples ordered best-first.
        """
        return self.analyzer.find_similar_entities(
            entity_name,
            top_n=top_n,
            use_category=use_category,
            metric=metric,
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
