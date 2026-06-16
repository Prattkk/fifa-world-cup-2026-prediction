"""
FIFA 2026 Full Prediction Pipeline
====================================
Generates predictions for all 72 group stage + 32 knockout matches
in DataCamp competition format.

Output: data/predictions/group_predictions.csv
        data/predictions/knockout_predictions.csv
"""

import numpy as np
import pandas as pd
from scipy.stats import poisson
from pathlib import Path
import pickle
import warnings
warnings.filterwarnings("ignore")

FEAT = Path("data/features")
PRED = Path("data/predictions")
PRED.mkdir(parents=True, exist_ok=True)

# ─── LOAD MODEL ──────────────────────────────────────────────────────────────
with open(FEAT / "model.pkl", "rb") as f:
    model = pickle.load(f)

attack = model["attack"]
defense = model["defense"]
mu = model["mu"]
home_adv = model["home_adv"]
team_idx = model["team_idx"]
team_avgs = model["team_avgs"]
global_avg_corners = model["global_avg_corners_per_team"]
global_avg_yellow = model["global_avg_yellow_per_team"]
global_avg_red = model["global_avg_red_per_team"]

df_elo = pd.read_csv("data/processed/team_elo.csv", index_col="team_name")

# Load fixtures
df_fixtures = pd.read_csv("data/raw/group_fixtures.csv")
df_knockout = pd.read_csv("data/raw/knockout_slots.csv")
# Copy raw fixtures to statsbomb dir for reference
import shutil

# ─── TEAM NAME STANDARDIZATION ────────────────────────────────────────────────
# Fixture CSV → ELO/model names
FIXTURE_TO_MODEL = {
    "USA": "United States",
    "Côte d'Ivoire": "Côte d'Ivoire",
    "Curaçao": "Curaçao",
}

# ELO estimates for playoff teams (conservative mid-tier estimates)
PLAYOFF_ELO = {
    "UEFA Playoff A": 1810,   # Turkey/Ukraine/Greece/Czech tier
    "UEFA Playoff B": 1780,   # Austria/Slovakia/Romania tier
    "UEFA Playoff C": 1760,   # Hungary/Serbia/Bosnia tier
    "UEFA Playoff D": 1790,   # Wales/Finland/Romania tier
    "FIFA Playoff 1": 1640,   # OFC/CONCACAF playoff
    "FIFA Playoff 2": 1720,   # intercontinental playoff
}

# Host nations get small advantage
HOST_NATIONS = {"Mexico", "United States", "Canada"}

def resolve_team_name(name):
    return FIXTURE_TO_MODEL.get(name, name)

# ─── CORE PREDICTION FUNCTIONS ────────────────────────────────────────────────
def get_elo(team):
    if team in df_elo.index:
        return df_elo.loc[team, "elo_rating"]
    return PLAYOFF_ELO.get(team, 1700)

def elo_to_lambdas(elo_h, elo_a, base_goals):
    """Convert ELO ratings to expected goals using logistic-based scaling."""
    total_goals = 2 * base_goals  # total expected goals in the match
    delta = elo_h - elo_a
    p_h = 1 / (1 + 10 ** (-delta / 400))
    p_a = 1 - p_h
    # Scale proportionally to win probability
    lambda_h = total_goals * p_h
    lambda_a = total_goals * p_a
    return lambda_h, lambda_a

def dc_lambdas(home_team, away_team, blend=0.4):
    """
    Predict expected goals blending Dixon-Coles (40%) + ELO (60%).
    blend=0.4: 40% DC weight.
    """
    elo_h = get_elo(home_team)
    elo_a = get_elo(away_team)

    base = np.exp(mu) if mu > -5 else 1.2
    elo_lh, elo_la = elo_to_lambdas(elo_h, elo_a, base)

    # Dixon-Coles component
    hi = team_idx.get(home_team, -1)
    ai = team_idx.get(away_team, -1)

    if hi >= 0 and ai >= 0:
        dc_lh = np.exp(mu + attack[hi] - defense[ai])
        dc_la = np.exp(mu + attack[ai] - defense[hi])
        w = blend
    elif hi >= 0:
        dc_lh = np.exp(mu + attack[hi])
        dc_la = np.exp(mu - defense[hi])
        w = blend * 0.4
    elif ai >= 0:
        dc_lh = np.exp(mu - defense[ai])
        dc_la = np.exp(mu + attack[ai])
        w = blend * 0.4
    else:
        dc_lh, dc_la = elo_lh, elo_la
        w = 0.0

    lh = w * dc_lh + (1 - w) * elo_lh
    la = w * dc_la + (1 - w) * elo_la

    # Host advantage
    if home_team in HOST_NATIONS:
        lh *= 1.06
        la *= 0.95
    if away_team in HOST_NATIONS:
        la *= 1.06
        lh *= 0.95

    # Sanity clamp: max ~4 expected goals per team
    lh = min(max(lh, 0.1), 4.5)
    la = min(max(la, 0.1), 4.5)
    return lh, la

def score_distribution(lh, la, max_goals=8):
    """Compute P(h,a) matrix with Dixon-Coles low-score correction."""
    rho = -0.13
    probs = np.zeros((max_goals + 1, max_goals + 1))
    for h in range(max_goals + 1):
        for a in range(max_goals + 1):
            tau = 1.0
            if h == 0 and a == 0: tau = max(1 - lh * la * rho, 1e-6)
            elif h == 0 and a == 1: tau = max(1 + lh * rho, 1e-6)
            elif h == 1 and a == 0: tau = max(1 + la * rho, 1e-6)
            elif h == 1 and a == 1: tau = max(1 - rho, 1e-6)
            probs[h, a] = poisson.pmf(h, lh) * poisson.pmf(a, la) * tau
    return probs / probs.sum()

def predict_score(home_team, away_team, knockout=False):
    """
    Returns predicted (home_goals, away_goals).
    Group stage: round(expected) — balanced, higher scoring.
    Knockout: most-likely score or tie-break for close match.
    """
    lh, la = dc_lambdas(home_team, away_team)
    if not knockout:
        # Group stage: use expected goals rounded
        h = round(lh)
        a = round(la)
    else:
        # Knockout: use floor(λ) = mode of Poisson (most likely goal count)
        # round() would give 1 for λ=0.52 which is WRONG (mode=0 for Poisson(0.52))
        diff = abs(lh - la)
        if diff < 0.10 and lh > 0.7 and la > 0.7:
            # Genuine toss-up: both score 1, goes to penalties
            h, a = 1, 1
        else:
            h = int(lh)  # floor = Poisson mode
            a = int(la)
            # Ensure at least one team scores (boring 0-0 only if really even)
            if h == 0 and a == 0:
                if lh >= la:
                    h = 1
                else:
                    a = 1
    return h, a

def predict_corners_cards(home_team, away_team):
    """Predict corners and cards using team averages + ELO adjustment."""
    ta = team_avgs.set_index("team")

    def get_stat(team, col, default):
        if team in ta.index:
            return ta.loc[team, col]
        return default

    h_c = get_stat(home_team, "avg_corners", global_avg_corners)
    a_c = get_stat(away_team, "avg_corners", global_avg_corners)
    h_y = get_stat(home_team, "avg_yellow", global_avg_yellow)
    a_y = get_stat(away_team, "avg_yellow", global_avg_yellow)
    h_r = get_stat(home_team, "avg_red", global_avg_red)
    a_r = get_stat(away_team, "avg_red", global_avg_red)

    # ELO ratio for corner adjustment
    elo_h = get_elo(home_team)
    elo_a = get_elo(away_team)
    ratio = (elo_h / elo_a) ** 0.12

    return {
        "corners_home": max(round(h_c * ratio), 0),
        "corners_away": max(round(a_c / ratio), 0),
        "yellow_home": max(round(h_y), 0),
        "yellow_away": max(round(a_y), 0),
        "red_home": max(round(h_r), 0),
        "red_away": max(round(a_r), 0),
    }

def win_prob(home_team, away_team):
    """Return (p_home_win, p_draw, p_away_win)."""
    lh, la = dc_lambdas(home_team, away_team)
    probs = score_distribution(lh, la)
    p_hw = probs[np.tril_indices(probs.shape[0], k=-1)].sum()
    # Actually: upper triangle = home win (h > a)
    p_hw = sum(probs[h, a] for h in range(9) for a in range(9) if h > a)
    p_aw = sum(probs[h, a] for h in range(9) for a in range(9) if a > h)
    p_d = 1 - p_hw - p_aw
    return p_hw, p_d, p_aw

# ─── 1. GROUP STAGE PREDICTIONS ──────────────────────────────────────────────
print("=== GROUP STAGE PREDICTIONS ===")

group_preds = []

for _, row in df_fixtures.iterrows():
    home = resolve_team_name(str(row["home_team"]))
    away = resolve_team_name(str(row["away_team"]))

    h_goals, a_goals = predict_score(home, away)
    cc = predict_corners_cards(home, away)
    lh, la = dc_lambdas(home, away)
    p_hw, p_d, p_aw = win_prob(home, away)

    # Determine match winner prediction
    if h_goals > a_goals:
        winner = home
    elif a_goals > h_goals:
        winner = away
    else:
        # In group stage draws are possible; predict winner as higher prob
        winner = home if p_hw > p_aw else away

    group_preds.append({
        "match_id": row["match_id"],
        "group": row["group"],
        "home_team": row["home_team"],
        "away_team": row["away_team"],
        "predicted_home_score": h_goals,
        "predicted_away_score": a_goals,
        "predicted_corners_home": cc["corners_home"],
        "predicted_corners_away": cc["corners_away"],
        "predicted_yellow_home": cc["yellow_home"],
        "predicted_yellow_away": cc["yellow_away"],
        "predicted_red_home": cc["red_home"],
        "predicted_red_away": cc["red_away"],
        "expected_home_goals": round(lh, 3),
        "expected_away_goals": round(la, 3),
        "p_home_win": round(p_hw, 4),
        "p_draw": round(p_d, 4),
        "p_away_win": round(p_aw, 4),
        "predicted_winner": winner,
    })

df_group_preds = pd.DataFrame(group_preds)
df_group_preds.to_csv(PRED / "group_predictions.csv", index=False)
print(f"✓ {len(df_group_preds)} group predictions")

# ─── 2. SIMULATE GROUP STANDINGS ─────────────────────────────────────────────
print("\n=== GROUP STANDINGS SIMULATION ===")

def simulate_group_standings(group_fixtures, group_preds_df):
    """
    Compute expected group standings from predictions.
    Returns {group: [team_1st, team_2nd, team_3rd, team_4th, team_points]}
    """
    standings = {}

    for group_name in group_fixtures["group"].unique():
        grp = group_fixtures[group_fixtures["group"] == group_name].copy()
        grp_preds = group_preds_df[group_preds_df["group"] == group_name].copy()

        # Extract all teams in group
        teams = list(pd.unique(grp[["home_team", "away_team"]].values.ravel()))
        teams = [t for t in teams if not t.startswith(("UEFA Playoff", "FIFA Playoff"))]

        # Points table
        pts = {t: 0 for t in teams}
        gf  = {t: 0 for t in teams}
        ga  = {t: 0 for t in teams}
        gd  = {t: 0 for t in teams}

        for _, row in grp_preds.iterrows():
            h = str(row["home_team"])
            a = str(row["away_team"])
            hg = int(row["predicted_home_score"])
            ag = int(row["predicted_away_score"])

            if h in pts: gf[h] += hg; ga[h] += ag; gd[h] += hg - ag
            if a in pts: gf[a] += ag; ga[a] += hg; gd[a] += ag - hg

            if hg > ag:
                if h in pts: pts[h] += 3
            elif ag > hg:
                if a in pts: pts[a] += 3
            else:
                if h in pts: pts[h] += 1
                if a in pts: pts[a] += 1

        # Sort: pts → gd → gf
        table = sorted(teams,
                       key=lambda t: (pts.get(t, 0), gd.get(t, 0), gf.get(t, 0)),
                       reverse=True)

        standings[group_name] = {
            "teams": table,
            "points": {t: pts.get(t, 0) for t in table},
            "gd": {t: gd.get(t, 0) for t in table},
            "gf": {t: gf.get(t, 0) for t in table},
        }

    return standings


# Handle playoff teams in fixture resolution
def fixture_home_team(row, standings):
    """Resolve slot team name from group standings."""
    team = str(row["home_team"])
    if team.startswith("UEFA Playoff") or team.startswith("FIFA Playoff"):
        return team  # unknown until playoffs
    return team

standings = simulate_group_standings(df_fixtures, df_group_preds)

# Print standings
print("\nGroup Standings:")
all_third_place = []
for grp, data in sorted(standings.items()):
    teams = data["teams"]
    pts = data["points"]
    gd = data["gd"]
    print(f"\nGroup {grp}:")
    for i, t in enumerate(teams):
        pos = ["1st", "2nd", "3rd", "4th"][min(i, 3)]
        print(f"  {pos}: {t:25s} | pts={pts[t]} gd={gd[t]}")
        if i == 2 and len(teams) > 2:
            all_third_place.append({
                "team": t,
                "group": grp,
                "pts": pts[t],
                "gd": gd[t],
                "gf": data["gf"][t],
            })

# Determine best 3rd-place teams (top 8 of 12 groups advance)
df_3rd = pd.DataFrame(all_third_place).sort_values(
    ["pts", "gd", "gf"], ascending=False
).reset_index(drop=True)
print("\n\nAll 3rd-place teams ranked:")
print(df_3rd.to_string(index=False))
best_3rd = df_3rd.head(8)["team"].tolist()
best_3rd_groups = df_3rd.head(8)["group"].tolist()
_used_best_3rd = set()  # track which best-3rd teams already assigned
print(f"\nBest 8 3rd-place teams: {best_3rd}")

# ─── 3. RESOLVE KNOCKOUT BRACKET ─────────────────────────────────────────────
print("\n=== KNOCKOUT BRACKET ===")

def resolve_slot(slot, standings, best_3rd, best_3rd_groups):
    """Map 'Winner Group A' / 'Runner-up Group B' / 'Best 3rd...' to team name."""
    if slot.startswith("Winner Group "):
        grp = slot.split()[-1]
        if grp in standings and standings[grp]["teams"]:
            return standings[grp]["teams"][0]

    elif slot.startswith("Runner-up Group "):
        grp = slot.split()[-1]
        if grp in standings and len(standings[grp]["teams"]) >= 2:
            return standings[grp]["teams"][1]

    elif slot.startswith("Best 3rd"):
        # Extract groups from slot like "Best 3rd (Groups A/B/C/D/F)"
        import re
        match = re.search(r'\(Groups ([^)]+)\)', slot)
        if match:
            candidate_groups = match.group(1).split("/")
            # Find best available (unused) 3rd-place team from those groups
            for team, grp in zip(best_3rd, best_3rd_groups):
                if grp in candidate_groups and team not in _used_best_3rd:
                    _used_best_3rd.add(team)
                    return team
        # Fallback: any unused 3rd place team
        for team in best_3rd:
            if team not in _used_best_3rd:
                _used_best_3rd.add(team)
                return team
        return best_3rd[0] if best_3rd else "TBD"

    elif slot.startswith("Winner Match "):
        return slot  # will be resolved in knockout sim

    elif slot.startswith("Loser Match "):
        return slot

    return slot  # Playoff teams stay as-is


# Build knockout bracket
knockout_results = {}  # match_id → predicted winner

# Round of 32 first
r32 = df_knockout[df_knockout["round"] == "Round of 32"].copy()
r16 = df_knockout[df_knockout["round"] == "Round of 16"].copy()
qf  = df_knockout[df_knockout["round"] == "Quarter-final"].copy()
sf  = df_knockout[df_knockout["round"] == "Semi-final"].copy()
tp  = df_knockout[df_knockout["round"] == "Third-place playoff"].copy()
fi  = df_knockout[df_knockout["round"] == "Final"].copy()

knockout_preds = []

def predict_knockout_match(match_id, home_team, away_team, multiplier):
    """Predict knockout match. Returns winner (no draws - go to penalties)."""
    home_r = resolve_team_name(str(home_team))
    away_r = resolve_team_name(str(away_team))

    lh, la = dc_lambdas(home_r, away_r)
    probs = score_distribution(lh, la)
    p_hw, p_d, p_aw = win_prob(home_r, away_r)

    # In knockout: if draw after 90min → penalties
    # After 90min result:
    h_goals, a_goals = predict_score(home_r, away_r, knockout=True)

    if h_goals == a_goals:
        # Tiebreaker: slight edge to higher ELO team
        if get_elo(home_r) >= get_elo(away_r):
            winner = home_team
            winner_r = home_r
        else:
            winner = away_team
            winner_r = away_r
        went_to_penalties = True
    else:
        winner = home_team if h_goals > a_goals else away_team
        winner_r = home_r if h_goals > a_goals else away_r
        went_to_penalties = False

    cc = predict_corners_cards(home_r, away_r)

    return {
        "match_id": match_id,
        "home_team": home_team,
        "away_team": away_team,
        "home_team_resolved": home_r,
        "away_team_resolved": away_r,
        "predicted_home_score": h_goals,
        "predicted_away_score": a_goals,
        "predicted_corners_home": cc["corners_home"],
        "predicted_corners_away": cc["corners_away"],
        "predicted_yellow_home": cc["yellow_home"],
        "predicted_yellow_away": cc["yellow_away"],
        "predicted_red_home": cc["red_home"],
        "predicted_red_away": cc["red_away"],
        "expected_home_goals": round(lh, 3),
        "expected_away_goals": round(la, 3),
        "p_home_win": round(p_hw, 4),
        "p_away_win": round(p_aw, 4),
        "predicted_winner": winner,
        "predicted_winner_resolved": winner_r,
        "went_to_penalties": went_to_penalties,
        "multiplier": multiplier,
    }


# Process rounds sequentially
for round_df in [r32, r16, qf, sf]:
    print(f"\n{round_df['round'].iloc[0]}:")
    for _, row in round_df.iterrows():
        match_id = row["match_id"]
        mult = row["multiplier"]

        # Resolve slots
        h_slot = str(row["slot_home"])
        a_slot = str(row["slot_away"])

        # If "Winner Match X", look up from knockout_results
        def resolve_match_slot(slot):
            if slot.startswith("Winner Match "):
                mid = int(slot.split()[-1])
                if mid in knockout_results:
                    return knockout_results[mid]["predicted_winner"], knockout_results[mid]["predicted_winner_resolved"]
                return slot, slot
            elif slot.startswith("Loser Match "):
                mid = int(slot.split()[-1])
                if mid in knockout_results:
                    res = knockout_results[mid]
                    w = res["predicted_winner"]
                    wr = res["predicted_winner_resolved"]
                    # Loser is the other team
                    if w == res["home_team"]:
                        return res["away_team"], res["away_team_resolved"]
                    else:
                        return res["home_team"], res["home_team_resolved"]
                return slot, slot
            else:
                r = resolve_slot(slot, standings, best_3rd, best_3rd_groups)
                return r, resolve_team_name(str(r))

        home_team, home_r = resolve_match_slot(h_slot)
        away_team, away_r = resolve_match_slot(a_slot)

        result = predict_knockout_match(match_id, home_team, away_team, mult)
        result["home_team_resolved"] = home_r
        result["away_team_resolved"] = away_r
        knockout_results[match_id] = result
        knockout_preds.append(result)

        print(f"  Match {match_id}: {str(home_team)[:22]:22s} vs {str(away_team)[:22]:22s} → {result['predicted_winner']} ({result['predicted_home_score']}-{result['predicted_away_score']}) {'(PEN)' if result['went_to_penalties'] else ''}")

# Third place and Final
for round_df in [tp, fi]:
    print(f"\n{round_df['round'].iloc[0]}:")
    for _, row in round_df.iterrows():
        match_id = row["match_id"]
        h_slot = str(row["slot_home"])
        a_slot = str(row["slot_away"])

        def resolve_match_slot_local(slot):
            if slot.startswith("Winner Match "):
                mid = int(slot.split()[-1])
                if mid in knockout_results:
                    return knockout_results[mid]["predicted_winner"], knockout_results[mid]["predicted_winner_resolved"]
                return slot, slot
            elif slot.startswith("Loser Match "):
                mid = int(slot.split()[-1])
                if mid in knockout_results:
                    res = knockout_results[mid]
                    w = res["predicted_winner"]
                    if w == res["home_team"]:
                        return res["away_team"], res["away_team_resolved"]
                    else:
                        return res["home_team"], res["home_team_resolved"]
                return slot, slot
            else:
                r = resolve_slot(slot, standings, best_3rd, best_3rd_groups)
                return r, resolve_team_name(str(r))

        home_team, home_r = resolve_match_slot_local(h_slot)
        away_team, away_r = resolve_match_slot_local(a_slot)

        result = predict_knockout_match(match_id, home_team, away_team, row["multiplier"])
        knockout_results[match_id] = result
        knockout_preds.append(result)
        print(f"  Match {match_id}: {str(home_team)[:22]:22s} vs {str(away_team)[:22]:22s} → {result['predicted_winner']} ({result['predicted_home_score']}-{result['predicted_away_score']}) {'(PEN)' if result['went_to_penalties'] else ''}")

# ─── 4. SAVE PREDICTIONS ─────────────────────────────────────────────────────
df_knockout_preds = pd.DataFrame(knockout_preds)
df_knockout_preds.to_csv(PRED / "knockout_predictions.csv", index=False)

print(f"\n✓ {len(df_knockout_preds)} knockout predictions saved")
print(f"✓ Group predictions: data/predictions/group_predictions.csv")
print(f"✓ Knockout predictions: data/predictions/knockout_predictions.csv")

# ─── 5. SUMMARY ──────────────────────────────────────────────────────────────
print("\n=== TOURNAMENT SUMMARY ===")
final_row = df_knockout_preds[df_knockout_preds["match_id"] == 104].iloc[0]
third_row = df_knockout_preds[df_knockout_preds["match_id"] == 103].iloc[0]
print(f"\nPredicted Champion:    {final_row['predicted_winner']}")
print(f"Predicted Runner-up:   {final_row['home_team'] if final_row['predicted_winner'] == final_row['away_team'] else final_row['away_team']}")
print(f"Predicted 3rd Place:   {third_row['predicted_winner']}")

# Semifinalists
sf_rows = df_knockout_preds[df_knockout_preds["match_id"].isin([101, 102])]
semi_teams = set()
for _, r in sf_rows.iterrows():
    semi_teams.add(str(r["home_team"]))
    semi_teams.add(str(r["away_team"]))
print(f"Predicted Semifinalists: {', '.join(semi_teams)}")
print("\n=== DONE ===")
