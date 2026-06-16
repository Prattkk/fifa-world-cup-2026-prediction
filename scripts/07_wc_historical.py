"""
Process historical WC data (1930-2022) to extract:
1. Team-level WC attack/defense strength (recency-weighted)
2. WC average goals trend calibration
3. Historical WC appearances → consistency signal
4. Tournament-level avg goals for model calibration
"""

import pandas as pd
import numpy as np
from pathlib import Path

RAW = Path("data/raw")
PROC = Path("data/processed")
FEAT = Path("data/features")

# ─── LOAD ALL WC HISTORICAL FILES ────────────────────────────────────────────

WC_YEARS = [1930,1934,1938,1950,1954,1958,1962,1966,
            1970,1974,1978,1982,1986,1990,1994,1998,
            2002,2006,2010,2014,2018,2022]

# Team name standardization for historical data
HIST_NAME_FIX = {
    "West Germany": "Germany",
    "FR Yugoslavia": "Serbia",
    "Yugoslavia": "Serbia",
    "Soviet Union": "Russia",
    "Republic of Ireland": "Ireland",
    "Ivory Coast": "Côte d'Ivoire",
    "Dutch East Indies": "Indonesia",
    "Zaire": "DR Congo",
    "Korea Republic": "South Korea",
    "China PR": "China",
    "Serbia and Montenegro": "Serbia",
    "Bosnia and Herzegovina": "Bosnia",
    "Trinidad and Tobago": "Trinidad & Tobago",
}

all_records = []
summary_data = []

for year in WC_YEARS:
    fpath = RAW / f"FIFA - {year}.csv"
    if not fpath.exists():
        continue
    df = pd.read_csv(fpath)
    df.columns = [c.strip() for c in df.columns]

    # Standardize column names
    col_map = {
        "Games Played": "games",
        "Win": "wins",
        "Draw": "draws",
        "Loss": "losses",
        "Goals For": "gf",
        "Goals Against": "ga",
        "Goal Difference": "gd",
        "Points": "pts",
    }
    df = df.rename(columns=col_map)
    df["year"] = year
    df["team"] = df["Team"].apply(lambda x: HIST_NAME_FIX.get(str(x).strip(), str(x).strip()))
    df["gf"] = pd.to_numeric(df["gf"].astype(str).str.replace("−","-").str.replace(",",""), errors="coerce")
    df["ga"] = pd.to_numeric(df["ga"].astype(str).str.replace("−","-").str.replace(",",""), errors="coerce")
    df["gd_numeric"] = pd.to_numeric(df["gd"].astype(str).str.replace("−","-").str.replace(",",""), errors="coerce")
    df["games"] = pd.to_numeric(df["games"], errors="coerce")
    df["wins"]  = pd.to_numeric(df["wins"], errors="coerce")

    df["attack_rate"] = df["gf"] / df["games"]     # goals scored per game
    df["defense_rate"] = df["ga"] / df["games"]    # goals conceded per game
    df["win_rate"] = df["wins"] / df["games"]
    df["position"] = df["Position"].astype(str).str.extract(r'(\d+)').astype(float)

    # Add to records
    for _, row in df.iterrows():
        all_records.append({
            "year": year,
            "position": row.get("position", np.nan),
            "team": row["team"],
            "games": row["games"],
            "gf": row["gf"],
            "ga": row["ga"],
            "gd": row.get("gd_numeric", 0),
            "attack_rate": row["attack_rate"],
            "defense_rate": row["defense_rate"],
            "win_rate": row["win_rate"],
        })

df_hist = pd.DataFrame(all_records)
df_hist.to_csv(PROC / "wc_historical_all.csv", index=False)
print(f"Historical records: {len(df_hist)} team-tournaments")
print(f"Teams: {df_hist['team'].nunique()}")

# ─── WC AVERAGE GOALS TREND ──────────────────────────────────────────────────
print("\n=== WC GOALS TREND ===")
summary_csv = RAW / "FIFA - World Cup Summary.csv"
df_summary = pd.read_csv(summary_csv)
df_summary.columns = [c.strip() for c in df_summary.columns]
df_summary["year"] = df_summary["YEAR"]
df_summary["avg_goals"] = pd.to_numeric(df_summary["AVG GOALS PER GAME"], errors="coerce")
df_summary["total_goals"] = pd.to_numeric(df_summary["GOALS SCORED"], errors="coerce")
df_summary["matches"] = pd.to_numeric(df_summary["MATCHES PLAYED"], errors="coerce")

# Compute per-team average goals (total / (2 * matches))
df_summary["avg_goals_per_team"] = df_summary["total_goals"] / (2 * df_summary["matches"])

print(df_summary[["year","avg_goals","avg_goals_per_team","total_goals","matches"]].to_string(index=False))

# Recent trend (last 5 WCs since 1998, 32-team era)
recent = df_summary[df_summary["year"] >= 1998]
avg_goals_recent = recent["avg_goals"].mean()
avg_per_team_recent = recent["avg_goals_per_team"].mean()
print(f"\nModern WC avg goals/game (1998-2022): {avg_goals_recent:.2f}")
print(f"Modern WC avg goals/team/game:        {avg_per_team_recent:.2f}")

# 2026 estimate: 48 teams, more mismatches → slightly higher
# Last 3 WCs: 2.6, 2.7, 2.7 → estimate ~2.7 for 2026 base
wc2026_base_per_team = avg_per_team_recent
print(f"\nUsing base goals per team per match: {wc2026_base_per_team:.3f}")

# ─── TEAM WC STRENGTH (RECENCY-WEIGHTED) ─────────────────────────────────────
print("\n=== TEAM WC STRENGTH ===")

# Exponential decay: more recent WC = higher weight
# Half-life = 2 WCs (8 years)
CURRENT_YEAR = 2026

def recency_weight(year, current=CURRENT_YEAR, halflife=16):
    """Exponential decay by years."""
    return np.exp(-np.log(2) * (current - year) / halflife)

df_hist["weight"] = df_hist["year"].apply(recency_weight)

# For each team: weighted average attack/defense rate
# Filter to years where the format is comparable (≥1998 = 32 teams)
# Use 1986+ (24+ teams) and weight heavily toward recent
df_recent = df_hist[df_hist["year"] >= 1986].copy()

team_wc_strength = df_recent.groupby("team").apply(
    lambda g: pd.Series({
        "wc_appearances": len(g),
        "avg_attack_rate_raw": (g["attack_rate"] * g["weight"]).sum() / g["weight"].sum(),
        "avg_defense_rate_raw": (g["defense_rate"] * g["weight"]).sum() / g["weight"].sum(),
        "avg_win_rate": (g["win_rate"] * g["weight"]).sum() / g["weight"].sum(),
        "best_position": g["position"].min(),
        "last_appearance": g["year"].max(),
        "total_weight": g["weight"].sum(),
    })
).reset_index()

# Normalize attack/defense rates relative to tournament average
# Attack index = team attack rate / tournament avg (should average ~1.0)
team_wc_strength["attack_index"] = team_wc_strength["avg_attack_rate_raw"] / avg_per_team_recent
team_wc_strength["defense_index"] = team_wc_strength["avg_defense_rate_raw"] / avg_per_team_recent

# For teams with few appearances, shrink toward 1.0 (mean)
# Shrinkage factor: n / (n + K) where K = 2 (full WC appearances = weight of 2)
K_shrink = 2.0
team_wc_strength["shrinkage"] = team_wc_strength["total_weight"] / (team_wc_strength["total_weight"] + K_shrink)
team_wc_strength["attack_index_shrunk"] = (
    team_wc_strength["shrinkage"] * team_wc_strength["attack_index"] +
    (1 - team_wc_strength["shrinkage"]) * 1.0
)
team_wc_strength["defense_index_shrunk"] = (
    team_wc_strength["shrinkage"] * team_wc_strength["defense_index"] +
    (1 - team_wc_strength["shrinkage"]) * 1.0
)

# Net WC strength: attack / defense (higher = stronger)
team_wc_strength["wc_net_strength"] = (
    team_wc_strength["attack_index_shrunk"] / team_wc_strength["defense_index_shrunk"]
)

team_wc_strength = team_wc_strength.sort_values("wc_net_strength", ascending=False)

print("\nTop WC teams by net historical strength:")
cols = ["team","wc_appearances","attack_index_shrunk","defense_index_shrunk","wc_net_strength","best_position","last_appearance"]
print(team_wc_strength[cols].head(25).to_string(index=False))

team_wc_strength.to_csv(FEAT / "team_wc_strength.csv", index=False)

# ─── MAP TO 2026 WC TEAMS ────────────────────────────────────────────────────
print("\n=== 2026 WC TEAM WC STRENGTH ===")

WC2026_TEAMS = [
    "Mexico","South Africa","South Korea","Canada","Qatar","Switzerland",
    "Brazil","Morocco","Haiti","Scotland","United States","Paraguay","Australia",
    "Germany","Côte d'Ivoire","Ecuador","Curaçao","Netherlands","Japan","Tunisia",
    "Spain","Cabo Verde","Saudi Arabia","Uruguay","Belgium","Egypt","Iran","New Zealand",
    "Austria","Jordan","France","Senegal","Norway","Argentina","Algeria","Portugal",
    "Uzbekistan","Colombia","England","Croatia","Ghana","Panama"
]

# Teams that don't appear in historical data → new/first-time WC teams
ts_indexed = team_wc_strength.set_index("team")
missing_teams = [t for t in WC2026_TEAMS if t not in ts_indexed.index]
print(f"\nTeams without WC history: {missing_teams}")

# For missing teams: assign weak WC strength (0.6 attack, 1.3 defense = bottom tier)
DEFAULT_NEW_TEAM = {
    "attack_index_shrunk": 0.75,  # score ~75% of avg
    "defense_index_shrunk": 1.25,  # concede ~125% of avg
    "wc_net_strength": 0.60,
    "wc_appearances": 0,
    "best_position": 50,
}

# Build final strength table for 2026 WC teams
rows = []
for team in WC2026_TEAMS:
    if team in ts_indexed.index:
        row = ts_indexed.loc[team]
        rows.append({
            "team": team,
            "wc_appearances": int(row["wc_appearances"]),
            "attack_index": row["attack_index_shrunk"],
            "defense_index": row["defense_index_shrunk"],
            "wc_net_strength": row["wc_net_strength"],
            "best_position": row["best_position"],
        })
    else:
        rows.append({
            "team": team,
            "wc_appearances": 0,
            "attack_index": DEFAULT_NEW_TEAM["attack_index_shrunk"],
            "defense_index": DEFAULT_NEW_TEAM["defense_index_shrunk"],
            "wc_net_strength": DEFAULT_NEW_TEAM["wc_net_strength"],
            "best_position": 50,
        })

df_wc2026 = pd.DataFrame(rows).sort_values("wc_net_strength", ascending=False)
print("\n2026 WC team historical strength:")
print(df_wc2026.to_string(index=False))
df_wc2026.to_csv(FEAT / "wc2026_team_strength.csv", index=False)

print(f"\n✓ WC historical analysis complete")
print(f"  Base goals per team per WC match: {wc2026_base_per_team:.3f}")
print(f"  Team WC strengths saved: {len(df_wc2026)} teams")
