"""
FIFA 2026 Prediction Model
==========================
1. Dixon-Coles Poisson model trained on historical international matches
2. ELO-calibrated expected goals for fallback / blending
3. Corners + cards models from WC 2018/2022 event data
4. Group stage simulation → knockout bracket propagation
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

PROC = Path("data/processed")
FEAT = Path("data/features")
FEAT.mkdir(parents=True, exist_ok=True)
RAW = Path("data/raw")

# ─── LOAD DATA ────────────────────────────────────────────────────────────────
df_matches = pd.read_csv(PROC / "historical_matches.csv")
df_elo = pd.read_csv(PROC / "team_elo.csv", index_col="team_name")
df_events = pd.read_csv(RAW / "statsbomb/all_match_events.csv")
df_fixtures = pd.read_csv("../Downloads/group_fixtures.csv")
df_knockout = pd.read_csv("../Downloads/knockout_slots.csv")

print(f"Historical matches: {len(df_matches)}")
print(f"ELO teams: {len(df_elo)}")
print(f"Event data matches: {len(df_events)}")
print(f"Group fixtures: {len(df_fixtures)}")

# ─── TEAM NAME STANDARDIZATION ────────────────────────────────────────────────
# Fixture CSV team names → ELO team names
FIXTURE_TO_ELO = {
    "USA": "United States",
    "Cote d'Ivoire": "Côte d'Ivoire",
    "Curacao": "Curaçao",
    "Cabo Verde": "Cabo Verde",
    "FIFA Playoff 1": "FIFA Playoff 1",
    "FIFA Playoff 2": "FIFA Playoff 2",
    "UEFA Playoff A": "UEFA Playoff A",
    "UEFA Playoff B": "UEFA Playoff B",
    "UEFA Playoff C": "UEFA Playoff C",
    "UEFA Playoff D": "UEFA Playoff D",
}

# StatsBomb → ELO names (already done in step 3, but double check)
SB_NAME_FIX = {
    "United States": "United States",
    "Korea Republic": "South Korea",
    "Ivory Coast": "Côte d'Ivoire",
    "Curacao": "Curaçao",
    "Cape Verde": "Cabo Verde",
}
df_matches["home_team"] = df_matches["home_team"].replace(SB_NAME_FIX)
df_matches["away_team"] = df_matches["away_team"].replace(SB_NAME_FIX)

# Playoff teams - assign estimated ELO based on typical teams involved
PLAYOFF_ELO_ESTIMATES = {
    "UEFA Playoff A": 1800,   # likely Turkey/Ukraine/Czech range
    "UEFA Playoff B": 1780,   #
    "UEFA Playoff C": 1760,   #
    "UEFA Playoff D": 1780,   # possibly Wales, Romania, etc.
    "FIFA Playoff 1": 1640,   # CONCACAF/OFC playoff
    "FIFA Playoff 2": 1720,   # Intercontinental playoff team
}

# ─── 1. DIXON-COLES MODEL ─────────────────────────────────────────────────────
print("\n=== DIXON-COLES MODEL ===")

# Filter recent matches (since 2018) for training
df_matches["date"] = pd.to_datetime(df_matches["date"])
df_train = df_matches[df_matches["date"] >= "2018-01-01"].copy()
df_train = df_train.dropna(subset=["home_goals", "away_goals"])
df_train["home_goals"] = df_train["home_goals"].astype(int)
df_train["away_goals"] = df_train["away_goals"].astype(int)

# Recency weighting: more recent = more weight
days_ago = (pd.Timestamp("2026-05-23") - df_train["date"]).dt.days
df_train["weight"] = np.exp(-days_ago / 365)  # half-life ~ 1 year

print(f"Training matches: {len(df_train)}")
print(f"Date range: {df_train['date'].min().date()} to {df_train['date'].max().date()}")

# Get all teams in training set
all_teams_train = sorted(set(df_train["home_team"].tolist() + df_train["away_team"].tolist()))
print(f"Teams in training data: {len(all_teams_train)}")

# Team → index mapping
team_idx = {t: i for i, t in enumerate(all_teams_train)}
n_teams = len(all_teams_train)

def dixon_coles_log_likelihood(params, df, team_idx, n_teams, reg_strength=0.01):
    """
    Dixon-Coles log-likelihood with recency weighting.
    params: [attack_0, ..., attack_n, defense_0, ..., defense_n, home_adv, intercept]
    Identifiability: attack[0] = 0 (reference team)
    """
    attack = np.zeros(n_teams)
    defense = np.zeros(n_teams)
    attack[1:] = params[:n_teams - 1]
    defense[1:] = params[n_teams - 1: 2 * (n_teams - 1)]
    mu = params[2 * (n_teams - 1)]     # overall intercept (log scale)
    home_adv = params[2 * (n_teams - 1) + 1]  # home advantage

    ll = 0.0
    for _, row in df.iterrows():
        hi = team_idx.get(row["home_team"], -1)
        ai = team_idx.get(row["away_team"], -1)
        if hi < 0 or ai < 0:
            continue

        h_goals = int(row["home_goals"])
        a_goals = int(row["away_goals"])
        w = row.get("weight", 1.0)

        # Expected goals (neutral = no home adv for international tournaments)
        # All WC/Euro/Copa games are at neutral venues
        lambda_h = np.exp(mu + attack[hi] - defense[ai])
        lambda_a = np.exp(mu + attack[ai] - defense[hi])

        # Dixon-Coles low-score correction factor
        rho = -0.13  # standard value from Dixon & Coles 1997
        if h_goals == 0 and a_goals == 0:
            tau = 1 - lambda_h * lambda_a * rho
        elif h_goals == 0 and a_goals == 1:
            tau = 1 + lambda_h * rho
        elif h_goals == 1 and a_goals == 0:
            tau = 1 + lambda_a * rho
        elif h_goals == 1 and a_goals == 1:
            tau = 1 - rho
        else:
            tau = 1.0

        tau = max(tau, 1e-6)

        ll += w * (
            poisson.logpmf(h_goals, lambda_h)
            + poisson.logpmf(a_goals, lambda_a)
            + np.log(tau)
        )

    # Regularization: penalize large deviations from zero
    ll -= reg_strength * (np.sum(params[:2*(n_teams-1)]**2))
    return -ll  # minimize negative log-likelihood


# Initial params
n_params = 2 * (n_teams - 1) + 2
x0 = np.zeros(n_params)
x0[2 * (n_teams - 1)] = np.log(1.2)  # intercept: ~1.2 goals/game
x0[2 * (n_teams - 1) + 1] = 0.1  # small home advantage

print("Optimizing Dixon-Coles parameters...")
result = minimize(
    dixon_coles_log_likelihood,
    x0,
    args=(df_train, team_idx, n_teams, 0.02),
    method="L-BFGS-B",
    options={"maxiter": 1000, "ftol": 1e-8}
)

print(f"Optimization: {'SUCCESS' if result.success else 'FAILED'} | LL={-result.fun:.1f}")

# Extract parameters
opt_params = result.x
attack = np.zeros(n_teams)
defense = np.zeros(n_teams)
attack[1:] = opt_params[:n_teams - 1]
defense[1:] = opt_params[n_teams - 1: 2 * (n_teams - 1)]
mu = opt_params[2 * (n_teams - 1)]
home_adv = opt_params[2 * (n_teams - 1) + 1]

print(f"Intercept (mu): {mu:.3f} → base rate {np.exp(mu):.2f} goals")
print(f"Home advantage: {np.exp(home_adv):.3f}x")

# Build team strength DataFrame
dc_teams = pd.DataFrame({
    "team": all_teams_train,
    "attack": attack,
    "defense": defense,
    "net_strength": attack - defense,
}).sort_values("net_strength", ascending=False)

print("\nTop 15 teams by DC net strength:")
print(dc_teams.head(15).to_string(index=False))
dc_teams.to_csv(FEAT / "dc_team_params.csv", index=False)

# ─── 2. ELO-BASED EXPECTED GOALS CALIBRATION ─────────────────────────────────
print("\n=== ELO CALIBRATION ===")

# Relationship between ELO difference and expected goals
# From historical WC data: calibrate elo_diff → lambda ratio
# lambda_ratio = expected goals team A / expected goals team B ~ f(elo_diff)
# Known: 200 ELO difference ≈ 0.76 win probability ≈ ~30% more goals

# ELO to expected goals conversion
BASE_GOALS_PER_TEAM = np.exp(mu)  # from DC model

def elo_to_lambda(elo_a, elo_b, base=BASE_GOALS_PER_TEAM, scale=400):
    """
    Given ELO ratings, compute expected goals for each team.
    Based on: probability of winning = 1 / (1 + 10^(-delta/400))
    Goals scale as sqrt of probability ratio (rough heuristic calibrated on WC data)
    """
    delta = elo_a - elo_b
    prob_a = 1 / (1 + 10 ** (-delta / scale))
    prob_b = 1 - prob_a

    # Scale goals: total goals per match ~ 2.4 (WC average)
    # lambda_a / lambda_b = prob_a / prob_b (proportional)
    total = 2 * base
    lambda_a = total * prob_a
    lambda_b = total * prob_b
    return lambda_a, lambda_b

# Test: Spain (ELO 2165) vs Haiti (ELO 1532)
la, lb = elo_to_lambda(2165, 1532)
print(f"Spain vs Haiti: {la:.2f} - {lb:.2f} expected goals")

la, lb = elo_to_lambda(2081, 1984)  # France vs Brazil
print(f"France vs Brazil: {la:.2f} - {lb:.2f} expected goals")

# ─── 3. PREDICT MATCH: BLEND DC + ELO ────────────────────────────────────────
def get_dc_lambda(team_name, team_idx, attack, defense, mu):
    """Get Dixon-Coles attack/defense for a team. Returns (attack, defense, found)."""
    idx = team_idx.get(team_name, -1)
    if idx >= 0:
        return attack[idx], defense[idx], True
    return 0.0, 0.0, False

def predict_match(home_team, away_team, df_elo, team_idx, attack, defense, mu,
                  host_teams=None, blend=0.5):
    """
    Predict expected goals for home_team vs away_team.
    blend=0.0 → pure ELO, blend=1.0 → pure DC, blend=0.5 → equal weight.
    host_teams: set of home nations (Mexico, USA, Canada) for small home advantage.
    """
    # Get ELO ratings
    elo_h = df_elo.loc[home_team, "elo_rating"] if home_team in df_elo.index else PLAYOFF_ELO_ESTIMATES.get(home_team, 1700)
    elo_a = df_elo.loc[away_team, "elo_rating"] if away_team in df_elo.index else PLAYOFF_ELO_ESTIMATES.get(away_team, 1700)

    # ELO-based prediction
    elo_lambda_h, elo_lambda_a = elo_to_lambda(elo_h, elo_a, base=np.exp(mu))

    # DC-based prediction
    atk_h, def_h, has_h = get_dc_lambda(home_team, team_idx, attack, defense, mu)
    atk_a, def_a, has_a = get_dc_lambda(away_team, team_idx, attack, defense, mu)

    if has_h and has_a:
        dc_lambda_h = np.exp(mu + atk_h - def_a)
        dc_lambda_a = np.exp(mu + atk_a - def_h)
        actual_blend = blend
    elif has_h:
        dc_lambda_h = np.exp(mu + atk_h)
        dc_lambda_a = np.exp(mu - def_h)
        actual_blend = blend * 0.5
    elif has_a:
        dc_lambda_h = np.exp(mu - def_a)
        dc_lambda_a = np.exp(mu + atk_a)
        actual_blend = blend * 0.5
    else:
        dc_lambda_h = np.exp(mu)
        dc_lambda_a = np.exp(mu)
        actual_blend = 0.0

    # Blend
    lambda_h = actual_blend * dc_lambda_h + (1 - actual_blend) * elo_lambda_h
    lambda_a = actual_blend * dc_lambda_a + (1 - actual_blend) * elo_lambda_a

    # Host nation advantage: Mexico/USA/Canada get slight boost
    if host_teams and home_team in host_teams:
        lambda_h *= 1.05
        lambda_a *= 0.97

    return lambda_h, lambda_a

def score_distribution(lambda_h, lambda_a, max_goals=8):
    """Compute P(score) matrix for all (h, a) score combos."""
    probs = np.zeros((max_goals + 1, max_goals + 1))
    for h in range(max_goals + 1):
        for a in range(max_goals + 1):
            tau = 1.0
            rho = -0.13
            if h == 0 and a == 0: tau = 1 - lambda_h * lambda_a * rho
            elif h == 0 and a == 1: tau = 1 + lambda_h * rho
            elif h == 1 and a == 0: tau = 1 + lambda_a * rho
            elif h == 1 and a == 1: tau = 1 - rho
            tau = max(tau, 1e-6)
            probs[h, a] = poisson.pmf(h, lambda_h) * poisson.pmf(a, lambda_a) * tau
    probs /= probs.sum()  # renormalize
    return probs

def most_likely_score(probs):
    """Return (h, a) most likely score."""
    idx = np.unravel_index(np.argmax(probs), probs.shape)
    return idx[0], idx[1]

def expected_score(probs):
    """Return (E[h], E[a]) expected goals."""
    max_g = probs.shape[0] - 1
    goals = np.arange(max_g + 1)
    e_h = sum(goals[h] * probs[h, :].sum() for h in range(max_g + 1))
    e_a = sum(goals[a] * probs[:, a].sum() for a in range(max_g + 1))
    return e_h, e_a

def win_probs(probs):
    """Return (P_home_win, P_draw, P_away_win)."""
    p_hw = sum(probs[h, a] for h in range(probs.shape[0]) for a in range(probs.shape[1]) if h > a)
    p_aw = sum(probs[h, a] for h in range(probs.shape[0]) for a in range(probs.shape[1]) if a > h)
    p_d = 1 - p_hw - p_aw
    return p_hw, p_d, p_aw

# Test
lh, la = predict_match("Spain", "Cabo Verde", df_elo, team_idx, attack, defense, mu)
probs = score_distribution(lh, la)
ml_h, ml_a = most_likely_score(probs)
pw, pd_, pa = win_probs(probs)
print(f"\nSpain vs Cabo Verde: λ={lh:.2f}-{la:.2f} | MLS {ml_h}-{ml_a} | P(W/D/L)={pw:.1%}/{pd_:.1%}/{pa:.1%}")

lh, la = predict_match("Brazil", "Morocco", df_elo, team_idx, attack, defense, mu)
probs = score_distribution(lh, la)
ml_h, ml_a = most_likely_score(probs)
pw, pd_, pa = win_probs(probs)
print(f"Brazil vs Morocco:   λ={lh:.2f}-{la:.2f} | MLS {ml_h}-{ml_a} | P(W/D/L)={pw:.1%}/{pd_:.1%}/{pa:.1%}")

lh, la = predict_match("Germany", "France", df_elo, team_idx, attack, defense, mu)
probs = score_distribution(lh, la)
ml_h, ml_a = most_likely_score(probs)
pw, pd_, pa = win_probs(probs)
print(f"Germany vs France:   λ={lh:.2f}-{la:.2f} | MLS {ml_h}-{ml_a} | P(W/D/L)={pw:.1%}/{pd_:.1%}/{pa:.1%}")

# ─── 4. CORNERS + CARDS MODEL ────────────────────────────────────────────────
print("\n=== CORNERS + CARDS MODEL ===")

# Compute team-level averages from WC event data
def build_team_averages(df_events):
    records = []
    for _, row in df_events.iterrows():
        for side in ["home", "away"]:
            opp = "away" if side == "home" else "home"
            records.append({
                "team": row[f"{side}_team"],
                "corners": row[f"{side}_corners"],
                "yellow": row[f"{side}_yellow"],
                "red": row[f"{side}_red"],
                "goals_for": row[f"{side}_goals"],
                "goals_against": row[f"{opp}_goals"],
            })
    df = pd.DataFrame(records)
    return df.groupby("team").agg(
        matches=("corners", "count"),
        avg_corners=("corners", "mean"),
        avg_yellow=("yellow", "mean"),
        avg_red=("red", "mean"),
    ).reset_index()

team_avgs = build_team_averages(df_events)
print(f"Team averages from {len(df_events)} matches:")
print(team_avgs.sort_values("avg_corners", ascending=False).head(15).to_string(index=False))
team_avgs.to_csv(FEAT / "team_match_averages.csv", index=False)

# Global WC averages (fallback for teams not in dataset)
global_avg_corners_per_team = df_events["total_corners"].mean() / 2
global_avg_yellow_per_team = df_events["total_yellow"].mean() / 2
global_avg_red_per_team = df_events["total_red"].mean() / 2

print(f"\nGlobal WC averages per team per match:")
print(f"  Corners: {global_avg_corners_per_team:.2f}")
print(f"  Yellow:  {global_avg_yellow_per_team:.2f}")
print(f"  Red:     {global_avg_red_per_team:.4f}")

# ELO-adjusted corners: stronger teams tend to attack more = more corners
# But weaker teams also give up corners defending deep
# Net effect: roughly ELO-neutral. Use global average.

def predict_corners_cards(home_team, away_team, team_avgs, df_elo):
    """Predict corners and cards for a match."""
    ta = team_avgs.set_index("team")

    def get_avg(team, col, default):
        if team in ta.index:
            return ta.loc[team, col]
        return default

    h_corners = get_avg(home_team, "avg_corners", global_avg_corners_per_team)
    a_corners = get_avg(away_team, "avg_corners", global_avg_corners_per_team)
    h_yellow = get_avg(home_team, "avg_yellow", global_avg_yellow_per_team)
    a_yellow = get_avg(away_team, "avg_yellow", global_avg_yellow_per_team)
    h_red = get_avg(home_team, "avg_red", global_avg_red_per_team)
    a_red = get_avg(away_team, "avg_red", global_avg_red_per_team)

    # ELO-based adjustment: weaker team (defending) tends to give more corners
    elo_h = df_elo.loc[home_team, "elo_rating"] if home_team in df_elo.index else 1700
    elo_a = df_elo.loc[away_team, "elo_rating"] if away_team in df_elo.index else 1700

    # Stronger team attacks more → more corners for them, more corners against weaker
    # Scale by elo difference slightly
    elo_ratio = elo_h / elo_a
    adj = min(max(elo_ratio ** 0.15, 0.85), 1.15)

    pred_corners_h = h_corners * adj
    pred_corners_a = a_corners / adj
    pred_yellow_h = h_yellow  # cards roughly uniform
    pred_yellow_a = a_yellow
    pred_red_h = h_red
    pred_red_a = a_red

    return {
        "corners_home": max(round(pred_corners_h), 0),
        "corners_away": max(round(pred_corners_a), 0),
        "yellow_home": max(round(pred_yellow_h), 0),
        "yellow_away": max(round(pred_yellow_a), 0),
        "red_home": max(round(pred_red_h), 0),
        "red_away": max(round(pred_red_a), 0),
    }

# Test
cc = predict_corners_cards("Spain", "Cabo Verde", team_avgs, df_elo)
print(f"\nSpain vs Cabo Verde corners/cards: {cc}")
cc = predict_corners_cards("Brazil", "Morocco", team_avgs, df_elo)
print(f"Brazil vs Morocco corners/cards:   {cc}")

# ─── 5. SAVE MODEL ARTIFACTS ──────────────────────────────────────────────────
import pickle

model = {
    "attack": attack,
    "defense": defense,
    "mu": mu,
    "home_adv": home_adv,
    "team_idx": team_idx,
    "all_teams_train": all_teams_train,
    "team_avgs": team_avgs,
    "global_avg_corners_per_team": global_avg_corners_per_team,
    "global_avg_yellow_per_team": global_avg_yellow_per_team,
    "global_avg_red_per_team": global_avg_red_per_team,
}

with open(FEAT / "model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\n✓ Model saved to data/features/model.pkl")
print("\n=== DONE ===")
