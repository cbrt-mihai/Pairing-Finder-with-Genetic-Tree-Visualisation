"""
matchmaker_example.py
=====================
End-to-end matchmaking examples across four games:

  1. hunt      — Hunt: Showdown 1896, real player CSV, balanced duos & trios
  2. lol_champ — League of Legends, champion-stats CSV, diverse 5v5 draft teams
  3. lol_player— League of Legends, mock player-stats CSV, balanced lobbies
  4. overwatch — Overwatch 2, mock player-stats CSV, balanced 5v5 lobbies

Change the EXAMPLE variable below to run a different example.
"""

from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer
from MatchmakerClass import Matchmaker, MatchmakerSpec, MatchupSpec

# ---------------------------------------------------------------------------
# ► SET THIS to choose which example to run:
#   'hunt'       — Hunt: Showdown 1896 (real CSV data)
#   'lol_champ'  — League of Legends champion stats (real CSV data)
#   'lol_player' — League of Legends player stats (mock CSV data)
#   'overwatch'  — Overwatch 2 player stats (mock CSV data)
# ---------------------------------------------------------------------------
EXAMPLE = 'hunt'

VALID_EXAMPLES = ('hunt', 'lol_champ', 'lol_player', 'overwatch')
if EXAMPLE not in VALID_EXAMPLES:
    raise ValueError(
        f"Unknown EXAMPLE '{EXAMPLE}'. Choose one of: {VALID_EXAMPLES}"
    )

# ============================================================================
# HUNT: SHOWDOWN 1896
# ============================================================================

if EXAMPLE == 'hunt':
    print("\n" + "=" * 80)
    print("HUNT: SHOWDOWN 1896 — MATCHMAKING")
    print("=" * 80)

    hunt_analyzer = MultiDimensionalAnalyzer()
    hunt_analyzer.load_data_from_csv("hunt_showdown_1896_players.csv")
    hunt_analyzer.normalize_all_data(method='minmax_positive')
    hunt_mm = Matchmaker(hunt_analyzer)

    # ── Hunt A: 15 balanced duos ───────────────────────────────────────────
    print("\n" + "-" * 80)
    print("HUNT A — 15 Balanced duos (2-player teams)")
    print("-" * 80)

    hunt_spec_duos = MatchmakerSpec(
        n_teams=15,
        team_size=2,
        objective='balanced',
        metric='euclidean',
        feature_weights={
            'KDR':                  3.0,
            'Win Rate':             2.5,
            'Avg Damage Dealt':     2.0,
            'Headshot Pct':         1.5,
            'PvP Kills Per Match':  1.5,
            'Accuracy Pct':         1.0,
            'Deaths Per Match':     1.0,
            'Extract Rate':         0.8,
        },
        random_seed=42,
        refine_swaps=3000,
    )
    hunt_results_duos = hunt_mm.matchmake(hunt_spec_duos)
    hunt_mm.plot_team_charts(
        hunt_results_duos,
        features=['KDR', 'Win Rate', 'Avg Damage Dealt', 'Headshot Pct',
                  'PvP Kills Per Match', 'Accuracy Pct'],
        title_prefix="Hunt: Showdown – Balanced Duos",
        save_path_stem="hunt_balanced_duos",
        show=False,
    )
    hunt_mm.export_results(hunt_results_duos, "hunt_balanced_duos.json")

    # ── Hunt B: 10 balanced trios ──────────────────────────────────────────
    print("\n" + "-" * 80)
    print("HUNT B — 10 Balanced trios (3-player teams)")
    print("-" * 80)

    hunt_spec_trios = MatchmakerSpec(
        n_teams=10,
        team_size=3,
        objective='balanced',
        metric='euclidean',
        feature_weights={
            'KDR':                  3.0,
            'Win Rate':             2.5,
            'Avg Damage Dealt':     2.0,
            'Headshot Pct':         1.5,
            'PvP Kills Per Match':  1.5,
            'Accuracy Pct':         1.0,
            'Revives Per Match':    1.0,
            'Assists Per Match':    0.8,
        },
        random_seed=7,
        refine_swaps=3000,
    )
    hunt_results_trios = hunt_mm.matchmake(hunt_spec_trios)
    hunt_mm.plot_team_charts(
        hunt_results_trios,
        features=['KDR', 'Win Rate', 'Avg Damage Dealt',
                  'Revives Per Match', 'Assists Per Match', 'Accuracy Pct'],
        title_prefix="Hunt: Showdown – Balanced Trios",
        save_path_stem="hunt_balanced_trios",
        show=False,
    )
    hunt_mm.export_results(hunt_results_trios, "hunt_balanced_trios.json")

    # ── Hunt C: 10 diverse trios ───────────────────────────────────────────
    print("\n" + "-" * 80)
    print("HUNT C — 10 Diverse trios (each team spans the skill spectrum)")
    print("-" * 80)

    hunt_spec_diverse = MatchmakerSpec(
        n_teams=10,
        team_size=3,
        objective='diverse',
        metric='euclidean',
        feature_weights={
            'KDR':          3.0,
            'Win Rate':     2.5,
            'Hours Played': 1.5,
            'Hunter Level': 1.0,
            'Prestige':     0.8,
        },
        random_seed=99,
        refine_swaps=3000,
    )
    hunt_results_diverse = hunt_mm.matchmake(hunt_spec_diverse)
    hunt_mm.export_results(hunt_results_diverse, "hunt_diverse_trios.json")

    # ── Hunt D: 1v1 matchups from balanced duos ────────────────────────────
    print("\n" + "-" * 80)
    print("HUNT D — Head-to-head matchups: pair the 15 balanced duo teams (1v1)")
    print("-" * 80)

    hunt_matchup_1v1 = MatchupSpec(
        teams_per_game=2,
        # Tolerate up to 0.20 strength gap between opposing duos
        max_strength_diff=0.20,
        # Flag (but do not drop) games where cohesion differs by more than 0.15
        max_cohesion_diff=0.15,
        strict_balance=False,
        shuffle=True,
        random_seed=42,
        allow_bye=True,
        game_label_prefix="duel",
    )
    hunt_matchups_1v1 = hunt_mm.create_matchups(hunt_results_duos, hunt_matchup_1v1)
    hunt_mm.export_matchups(hunt_matchups_1v1, "hunt_duo_matchups.json")

    # ── Hunt E: 3-way FFA matchups from balanced trios ─────────────────────
    print("\n" + "-" * 80)
    print("HUNT E — 3-team FFA matchups from the 10 balanced trio teams")
    print("-" * 80)

    hunt_matchup_ffa = MatchupSpec(
        teams_per_game=3,
        # Keep games tightly balanced — drop any group exceeding the diff
        max_strength_diff=0.25,
        strict_balance=False,
        shuffle=True,
        random_seed=7,
        allow_bye=True,
        game_label_prefix="ffa",
    )
    hunt_matchups_ffa = hunt_mm.create_matchups(hunt_results_trios, hunt_matchup_ffa)
    hunt_mm.export_matchups(hunt_matchups_ffa, "hunt_trio_ffa_matchups.json")

    # ── Hunt F: compare & find-similar ────────────────────────────────────
    print("\n" + "-" * 80)
    print("HUNT F — Compare teams and find similar teams / entities")
    print("-" * 80)

    # Compare Team 1 vs Team 2 from the balanced duos result
    hunt_mm.compare_teams(1, 2, hunt_results_duos, top_n_features=6, metric='euclidean')

    # Compare Team 1 vs all other duo teams (treat teams 2–5 as the reference group)
    hunt_mm.compare_team_to_group(1, [2, 3, 4, 5], hunt_results_duos,
                                  top_n_features=6, metric='euclidean')

    # Find the 3 duo teams most similar to Team 1
    hunt_mm.find_similar_teams(1, hunt_results_duos, top_n=3, metric='euclidean')

    # Compare two trio teams using cosine similarity
    hunt_mm.compare_teams(1, 2, hunt_results_trios, top_n_features=5, metric='cosine')

    # Find the 3 trio teams most similar to Team 3
    hunt_mm.find_similar_teams(3, hunt_results_trios, top_n=3, metric='cosine')

    # Entity-level: find the 5 players most similar to the first player in Team 1
    first_player = hunt_results_duos['teams'][1][0]
    hunt_mm.find_similar_entities(first_player, top_n=5, metric='euclidean')

    print("\n" + "=" * 80)
    print("HUNT EXAMPLE COMPLETE")
    print("=" * 80)
    print("Generated files:")
    print("  hunt_balanced_duos_by_stat.png / _by_team.png")
    print("  hunt_balanced_duos.json")
    print("  hunt_balanced_trios_by_stat.png / _by_team.png")
    print("  hunt_balanced_trios.json")
    print("  hunt_diverse_trios.json")
    print("  hunt_duo_matchups.json")
    print("  hunt_trio_ffa_matchups.json")

# ============================================================================
# LEAGUE OF LEGENDS — CHAMPION STATS (CSV)
# ============================================================================

elif EXAMPLE == 'lol_champ':
    print("\n" + "=" * 80)
    print("LEAGUE OF LEGENDS — CHAMPION STATS MATCHMAKING")
    print("=" * 80)

    lol_champ_analyzer = MultiDimensionalAnalyzer()
    lol_champ_analyzer.load_data_from_csv("patch_16.7.1_champStats.csv")
    lol_champ_analyzer.normalize_all_data(method='minmax_positive')
    lol_champ_mm = Matchmaker(lol_champ_analyzer)

    all_champs = list(lol_champ_analyzer.normalized_data.keys())
    pool_size  = (len(all_champs) // 5) * 5
    n_teams    = pool_size // 5
    champ_pool = all_champs[:pool_size]
    feat1, feat2, feat3, feat4 = lol_champ_analyzer.headers[:4]

    # ── LoL Champ A: diverse draft teams ──────────────────────────────────
    print("\n" + "-" * 80)
    print(f"LOL CHAMP A — {n_teams} Diverse teams of 5 (archetype variety per team)")
    print("-" * 80)

    lol_spec_diverse = MatchmakerSpec(
        n_teams=n_teams,
        team_size=5,
        objective='diverse',
        metric='euclidean',
        entity_pool=champ_pool,
        feature_weights={
            feat1: 2.0,
            feat2: 1.5,
            feat3: 1.0,
            feat4: 0.5,
        },
        random_seed=42,
        refine_swaps=2000,
    )
    lol_results_diverse = lol_champ_mm.matchmake(lol_spec_diverse)
    lol_champ_mm.plot_team_charts(
        lol_results_diverse,
        features=[feat1, feat2, feat3, feat4],
        title_prefix="LoL Champion Stats – Diverse Draft Teams",
        save_path_stem="lol_champ_diverse_teams",
        show=False,
    )
    lol_champ_mm.export_results(lol_results_diverse, "lol_champ_diverse_teams.json")

    # ── LoL Champ B: balanced power teams ─────────────────────────────────
    print("\n" + "-" * 80)
    print(f"LOL CHAMP B — {n_teams} Balanced teams of 5 (even overall power)")
    print("-" * 80)

    lol_spec_balanced = MatchmakerSpec(
        n_teams=n_teams,
        team_size=5,
        objective='balanced',
        metric='euclidean',
        entity_pool=champ_pool,
        random_seed=7,
        refine_swaps=2000,
    )
    lol_results_balanced = lol_champ_mm.matchmake(lol_spec_balanced)
    lol_champ_mm.export_results(lol_results_balanced, "lol_champ_balanced_teams.json")

    # ── LoL Champ C: 1v1 matchups from diverse draft teams ────────────────
    print("\n" + "-" * 80)
    print("LOL CHAMP C — 1v1 matchups from diverse draft teams (no balance cap)")
    print("-" * 80)

    lol_matchup_diverse = MatchupSpec(
        teams_per_game=2,
        # Diverse teams are intentionally different — no strength cap enforced
        max_strength_diff=None,
        shuffle=True,
        random_seed=42,
        allow_bye=True,
        game_label_prefix="match",
    )
    lol_matchups_diverse = lol_champ_mm.create_matchups(lol_results_diverse, lol_matchup_diverse)
    lol_champ_mm.export_matchups(lol_matchups_diverse, "lol_champ_diverse_matchups.json")

    # ── LoL Champ D: strict 1v1 matchups from balanced power teams ────────
    print("\n" + "-" * 80)
    print("LOL CHAMP D — Strict 1v1 matchups from balanced power teams")
    print("             (games violating the strength cap are skipped to bye)")
    print("-" * 80)

    lol_matchup_strict = MatchupSpec(
        teams_per_game=2,
        # Only allow matchups where team strengths are very close
        max_strength_diff=0.10,
        strict_balance=True,
        shuffle=True,
        random_seed=7,
        allow_bye=True,
        game_label_prefix="match",
    )
    lol_matchups_strict = lol_champ_mm.create_matchups(lol_results_balanced, lol_matchup_strict)
    lol_champ_mm.export_matchups(lol_matchups_strict, "lol_champ_balanced_matchups_strict.json")

    # ── LoL Champ E: compare & find-similar ───────────────────────────────
    print("\n" + "-" * 80)
    print("LOL CHAMP E — Compare teams and find similar teams / champions")
    print("-" * 80)

    # Compare Team 1 vs Team 2 from diverse draft teams (euclidean)
    lol_champ_mm.compare_teams(1, 2, lol_results_diverse,
                               top_n_features=5, metric='euclidean')

    # Compare Team 1 vs Team 2 from balanced power teams (cosine)
    lol_champ_mm.compare_teams(1, 2, lol_results_balanced,
                               top_n_features=5, metric='cosine')

    # Compare Team 1 against teams 2–4 as a reference group (diverse result)
    lol_champ_mm.compare_team_to_group(1, [2, 3, 4], lol_results_diverse,
                                       top_n_features=5, metric='euclidean')

    # Find the 3 balanced teams most similar to Team 1
    lol_champ_mm.find_similar_teams(1, lol_results_balanced, top_n=3, metric='euclidean')

    # Find the 3 diverse teams most similar to Team 2 by cosine
    lol_champ_mm.find_similar_teams(2, lol_results_diverse, top_n=3, metric='cosine')

    # Entity-level: find the 5 champions most similar to the first pick in Team 1
    first_champ = lol_results_diverse['teams'][1][0]
    lol_champ_mm.find_similar_entities(first_champ, top_n=5, metric='cosine')

    print("\n" + "=" * 80)
    print("LOL CHAMPION EXAMPLE COMPLETE")
    print("=" * 80)
    print("Generated files:")
    print("  lol_champ_diverse_teams_by_stat.png / _by_team.png")
    print("  lol_champ_diverse_teams.json")
    print("  lol_champ_balanced_teams.json")
    print("  lol_champ_diverse_matchups.json")
    print("  lol_champ_balanced_matchups_strict.json")

# ============================================================================
# LEAGUE OF LEGENDS — PLAYER STATS (mock CSV)
# ============================================================================

elif EXAMPLE == 'lol_player':
    print("\n" + "=" * 80)
    print("LEAGUE OF LEGENDS — PLAYER STATS MATCHMAKING")
    print("=" * 80)

    lol_player_analyzer = MultiDimensionalAnalyzer()
    lol_player_analyzer.load_data_from_csv("mock/lol_player_stats.csv")
    lol_player_analyzer.normalize_all_data(method='minmax_positive')
    lol_player_mm = Matchmaker(lol_player_analyzer)

    all_lol_players = list(lol_player_analyzer.normalized_data.keys())

    # ── LoL Player A: 2 balanced 5v5 teams from one 10-player lobby ───────
    print("\n" + "-" * 80)
    print("LOL PLAYER A — 2 Balanced 5-player teams (10-player lobby)")
    print("-" * 80)

    lol_player_spec_balanced = MatchmakerSpec(
        n_teams=2,
        team_size=5,
        objective='balanced',
        metric='euclidean',
        feature_weights={
            'MMR':          4.0,
            'Win Rate':     3.0,
            'KDA':          2.0,
            'CS per Min':   1.5,
            'Rank Tier':    2.5,
            'Games Played': 0.5,
        },
        random_seed=42,
        refine_swaps=2000,
        entity_pool=all_lol_players[:10],
    )
    lol_player_results_balanced = lol_player_mm.matchmake(lol_player_spec_balanced)
    lol_player_mm.plot_team_charts(
        lol_player_results_balanced,
        features=['MMR', 'Win Rate', 'KDA', 'CS per Min',
                  'Vision Score per Game', 'Rank Tier'],
        title_prefix="LoL Player Stats – Balanced Teams",
        save_path_stem="lol_player_balanced_teams",
        show=False,
    )
    lol_player_mm.export_results(lol_player_results_balanced, "lol_player_balanced_teams.json")

    # ── LoL Player B: 4 balanced 5v5 teams from full 20-player pool ───────
    print("\n" + "-" * 80)
    print("LOL PLAYER B — 4 Balanced 5-player teams (full 20-player pool)")
    print("-" * 80)

    lol_player_spec_full = MatchmakerSpec(
        n_teams=4,
        team_size=5,
        objective='balanced',
        metric='euclidean',
        feature_weights={
            'MMR':        4.0,
            'Win Rate':   3.0,
            'KDA':        2.0,
            'CS per Min': 1.5,
            'Rank Tier':  2.5,
        },
        random_seed=7,
        refine_swaps=3000,
    )
    lol_player_results_full = lol_player_mm.matchmake(lol_player_spec_full)
    lol_player_mm.export_results(lol_player_results_full, "lol_player_balanced_teams_full.json")

    # ── LoL Player C: 1v1 matchup from the 10-player lobby ────────────────
    print("\n" + "-" * 80)
    print("LOL PLAYER C — 1v1 matchup for the 2-team 10-player lobby")
    print("-" * 80)

    lol_player_matchup_lobby = MatchupSpec(
        teams_per_game=2,
        # 10-player lobbies: allow up to 0.12 MMR-strength gap
        max_strength_diff=0.12,
        max_cohesion_diff=0.20,
        strict_balance=False,
        shuffle=False,          # only 2 teams — shuffle has no effect
        random_seed=42,
        allow_bye=False,        # exactly 2 teams, no bye possible
        game_label_prefix="game",
    )
    lol_player_matchups_lobby = lol_player_mm.create_matchups(
        lol_player_results_balanced, lol_player_matchup_lobby
    )
    lol_player_mm.export_matchups(lol_player_matchups_lobby, "lol_player_lobby_matchup.json")

    # ── LoL Player D: 2-game bracket from the full 20-player pool ─────────
    print("\n" + "-" * 80)
    print("LOL PLAYER D — 2-game bracket from the 4-team full-pool result")
    print("-" * 80)

    lol_player_matchup_bracket = MatchupSpec(
        teams_per_game=2,
        max_strength_diff=0.15,
        strict_balance=False,
        shuffle=True,
        random_seed=7,
        allow_bye=False,        # 4 teams ÷ 2 = exactly 2 games
        game_label_prefix="round1",
    )
    lol_player_matchups_bracket = lol_player_mm.create_matchups(
        lol_player_results_full, lol_player_matchup_bracket
    )
    lol_player_mm.export_matchups(lol_player_matchups_bracket, "lol_player_bracket_matchups.json")

    # ── LoL Player E: compare & find-similar ──────────────────────────────
    print("\n" + "-" * 80)
    print("LOL PLAYER E — Compare teams and find similar teams / players")
    print("-" * 80)

    # Compare all four full-pool teams pairwise (Team 1 vs each other)
    for opponent_id in [2, 3, 4]:
        lol_player_mm.compare_teams(1, opponent_id, lol_player_results_full,
                                    top_n_features=5, metric='euclidean')

    # Compare Team 1 against teams 2–4 as a reference group
    lol_player_mm.compare_team_to_group(1, [2, 3, 4], lol_player_results_full,
                                        top_n_features=5, metric='euclidean')

    # Find the most similar team to each team in the full-pool result
    for tid in sorted(lol_player_results_full['teams'].keys()):
        lol_player_mm.find_similar_teams(tid, lol_player_results_full,
                                         top_n=1, metric='euclidean')

    # Entity-level: find the 5 players most similar to the first player in Team 1
    first_player = lol_player_results_full['teams'][1][0]
    lol_player_mm.find_similar_entities(first_player, top_n=5, metric='euclidean')

    # Entity-level: same query using cosine similarity
    lol_player_mm.find_similar_entities(first_player, top_n=5, metric='cosine')

    print("\n" + "=" * 80)
    print("LOL PLAYER EXAMPLE COMPLETE")
    print("=" * 80)
    print("Generated files:")
    print("  lol_player_balanced_teams_by_stat.png / _by_team.png")
    print("  lol_player_balanced_teams.json")
    print("  lol_player_balanced_teams_full.json")
    print("  lol_player_lobby_matchup.json")
    print("  lol_player_bracket_matchups.json")

# ============================================================================
# OVERWATCH 2 — PLAYER STATS (mock CSV)
# ============================================================================

elif EXAMPLE == 'overwatch':
    print("\n" + "=" * 80)
    print("OVERWATCH 2 — PLAYER STATS MATCHMAKING")
    print("=" * 80)

    ow_analyzer = MultiDimensionalAnalyzer()
    ow_analyzer.load_data_from_csv("mock/overwatch2_player_stats.csv")
    ow_analyzer.normalize_all_data(method='minmax_positive')
    ow_mm = Matchmaker(ow_analyzer)

    all_ow_players = list(ow_analyzer.normalized_data.keys())

    # ── OW A: 2 balanced 5v5 teams (10-player lobby) ──────────────────────
    print("\n" + "-" * 80)
    print("OW A — 2 Balanced 5v5 teams (SR-balanced, 10-player lobby)")
    print("-" * 80)

    ow_spec_balanced = MatchmakerSpec(
        n_teams=2,
        team_size=5,
        objective='balanced',
        metric='euclidean',
        feature_weights={
            'SR':                5.0,
            'Win Rate':          3.0,
            'Elims per 10':      1.5,
            'Deaths per 10':     1.5,
            'Consistency Score': 2.0,
        },
        random_seed=42,
        refine_swaps=2000,
        entity_pool=all_ow_players[:10],
    )
    ow_results_balanced = ow_mm.matchmake(ow_spec_balanced)
    ow_mm.plot_team_charts(
        ow_results_balanced,
        features=['SR', 'Win Rate', 'Elims per 10', 'Deaths per 10',
                  'Healing per 10', 'Consistency Score'],
        title_prefix="Overwatch 2 – Balanced 5v5 Teams",
        save_path_stem="ow_balanced_teams",
        show=False,
    )
    ow_mm.export_results(ow_results_balanced, "ow_balanced_teams.json")

    # ── OW B: 4 balanced 5v5 teams (full 20-player pool) ──────────────────
    print("\n" + "-" * 80)
    print("OW B — 4 Balanced 5v5 teams (full 20-player pool)")
    print("-" * 80)

    ow_spec_full = MatchmakerSpec(
        n_teams=4,
        team_size=5,
        objective='balanced',
        metric='euclidean',
        feature_weights={
            'SR':                5.0,
            'Win Rate':          3.0,
            'Elims per 10':      1.5,
            'Deaths per 10':     1.5,
            'Consistency Score': 2.0,
        },
        random_seed=7,
        refine_swaps=3000,
    )
    ow_results_full = ow_mm.matchmake(ow_spec_full)
    ow_mm.plot_team_charts(
        ow_results_full,
        features=['SR', 'Win Rate', 'Elims per 10', 'Deaths per 10',
                  'Healing per 10', 'Damage per 10', 'Consistency Score'],
        title_prefix="Overwatch 2 – Full Pool Balanced Teams",
        save_path_stem="ow_full_balanced_teams",
        show=False,
    )
    ow_mm.export_results(ow_results_full, "ow_full_balanced_teams.json")

    # ── OW C: 4 diverse 5v5 teams (complementary role coverage) ──────────
    print("\n" + "-" * 80)
    print("OW C — 4 Diverse 5v5 teams (complementary role profiles)")
    print("-" * 80)

    ow_spec_diverse = MatchmakerSpec(
        n_teams=4,
        team_size=5,
        objective='diverse',
        metric='euclidean',
        feature_weights={
            'Tank Proficiency':    3.0,
            'Damage Proficiency':  3.0,
            'Support Proficiency': 3.0,
            'SR':                  1.5,
            'Win Rate':            1.0,
        },
        random_seed=99,
        refine_swaps=3000,
    )
    ow_results_diverse = ow_mm.matchmake(ow_spec_diverse)
    ow_mm.export_results(ow_results_diverse, "ow_diverse_teams.json")

    # ── OW D: 1v1 matchup from the 10-player lobby ────────────────────────
    print("\n" + "-" * 80)
    print("OW D — SR-gated 1v1 matchup for the 2-team 10-player lobby")
    print("-" * 80)

    ow_matchup_lobby = MatchupSpec(
        teams_per_game=2,
        # OW competitive: keep SR-strength gap tight
        max_strength_diff=0.10,
        max_cohesion_diff=0.25,
        strict_balance=False,   # flag imbalance but don't drop the only game
        shuffle=False,
        random_seed=42,
        allow_bye=False,
        game_label_prefix="game",
    )
    ow_matchups_lobby = ow_mm.create_matchups(ow_results_balanced, ow_matchup_lobby)
    ow_mm.export_matchups(ow_matchups_lobby, "ow_lobby_matchup.json")

    # ── OW E: 2-game bracket from the full 20-player pool ─────────────────
    print("\n" + "-" * 80)
    print("OW E — 2-game bracket from the 4-team full-pool result")
    print("       (strict SR balance: skip games exceeding the threshold)")
    print("-" * 80)

    ow_matchup_bracket = MatchupSpec(
        teams_per_game=2,
        max_strength_diff=0.12,
        strict_balance=True,    # drop unbalanced pairings; leftovers go to bye
        shuffle=True,
        random_seed=7,
        allow_bye=True,
        game_label_prefix="match",
    )
    ow_matchups_bracket = ow_mm.create_matchups(ow_results_full, ow_matchup_bracket)
    ow_mm.export_matchups(ow_matchups_bracket, "ow_bracket_matchups.json")

    # ── OW F: 3-team showdown from the diverse role-coverage teams ─────────
    print("\n" + "-" * 80)
    print("OW F — 3-team showdown matchups from the 4 diverse role-coverage teams")
    print("-" * 80)

    ow_matchup_3way = MatchupSpec(
        teams_per_game=3,
        # Role-diverse teams will naturally differ in raw strength — be lenient
        max_strength_diff=0.40,
        strict_balance=False,
        shuffle=True,
        random_seed=99,
        allow_bye=True,         # 4 teams ÷ 3 = 1 game + 1 bye team
        game_label_prefix="showdown",
    )
    ow_matchups_3way = ow_mm.create_matchups(ow_results_diverse, ow_matchup_3way)
    ow_mm.export_matchups(ow_matchups_3way, "ow_3way_showdown_matchups.json")

    # ── OW G: compare & find-similar ──────────────────────────────────────
    print("\n" + "-" * 80)
    print("OW G — Compare teams and find similar teams / players")
    print("-" * 80)

    # Compare Team 1 vs Team 2 from the full balanced pool (euclidean)
    ow_mm.compare_teams(1, 2, ow_results_full, top_n_features=6, metric='euclidean')

    # Compare Team 1 vs Team 2 from the full balanced pool (cosine)
    ow_mm.compare_teams(1, 2, ow_results_full, top_n_features=6, metric='cosine')

    # Compare Team 1 against teams 2–4 as a reference group
    ow_mm.compare_team_to_group(1, [2, 3, 4], ow_results_full,
                                top_n_features=6, metric='euclidean')

    # Compare Team 2 against teams 1 and 3 as a reference group (partwise)
    ow_mm.compare_team_to_group(2, [1, 3], ow_results_full,
                                top_n_features=5, metric='partwise')

    # Find the 3 full-pool teams most similar to Team 1
    ow_mm.find_similar_teams(1, ow_results_full, top_n=3, metric='euclidean')

    # Find the most similar diverse team to Team 1
    ow_mm.find_similar_teams(1, ow_results_diverse, top_n=3, metric='euclidean')

    # Entity-level: find the 5 players most similar to the first player in Team 1
    first_player = ow_results_full['teams'][1][0]
    ow_mm.find_similar_entities(first_player, top_n=5, metric='euclidean')

    # Entity-level: same query scoped to a specific category (if categories exist)
    if ow_analyzer.has_categories:
        first_cat = list(ow_analyzer.category_definitions.keys())[0]
        ow_mm.find_similar_entities(first_player, top_n=5,
                                    use_category=first_cat, metric='cosine')

    print("\n" + "=" * 80)
    print("OVERWATCH EXAMPLE COMPLETE")
    print("=" * 80)
    print("Generated files:")
    print("  ow_balanced_teams_by_stat.png / _by_team.png")
    print("  ow_balanced_teams.json")
    print("  ow_full_balanced_teams_by_stat.png / _by_team.png")
    print("  ow_full_balanced_teams.json")
    print("  ow_diverse_teams.json")
    print("  ow_lobby_matchup.json")
    print("  ow_bracket_matchups.json")
    print("  ow_3way_showdown_matchups.json")
