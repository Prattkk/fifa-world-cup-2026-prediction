"""
Map ELO country codes → full team names for all 2026 WC teams.
Also fetch FIFA rankings for additional strength signal.
"""

import requests
import pandas as pd
from pathlib import Path
import re

RAW = Path("data/raw")
PROC = Path("data/processed")
PROC.mkdir(parents=True, exist_ok=True)

# ─── ELO CODE → TEAM NAME MAPPING ────────────────────────────────────────────
# eloratings.net uses non-standard 2-letter codes
# Build mapping for all 2026 WC participating teams

ELO_CODE_MAP = {
    # Group A
    "MX": "Mexico",
    "ZA": "South Africa",
    "KR": "South Korea",
    # Group B
    "CA": "Canada",
    "QA": "Qatar",
    "CH": "Switzerland",
    # Group C
    "BR": "Brazil",
    "MA": "Morocco",
    "HT": "Haiti",
    "SQ": "Scotland",
    # Group D
    "US": "United States",
    "PY": "Paraguay",
    "AU": "Australia",
    # Group E
    "DE": "Germany",
    "CI": "Côte d'Ivoire",
    "EC": "Ecuador",
    "CW": "Curaçao",
    # Group F
    "NL": "Netherlands",
    "JP": "Japan",
    "TN": "Tunisia",
    # Group G
    "BE": "Belgium",
    "EG": "Egypt",
    "IR": "Iran",
    "NZ": "New Zealand",
    # Group H
    "ES": "Spain",
    "CV": "Cabo Verde",
    "SA": "Saudi Arabia",
    "UY": "Uruguay",
    # Group I
    "FR": "France",
    "SN": "Senegal",
    "NO": "Norway",
    # Group J
    "AR": "Argentina",
    "DZ": "Algeria",
    "AT": "Austria",
    "JO": "Jordan",
    # Group K
    "PT": "Portugal",
    "UZ": "Uzbekistan",
    "CO": "Colombia",
    # Group L
    "EN": "England",   # eloratings uses EN for England
    "HR": "Croatia",
    "GH": "Ghana",
    "PA": "Panama",
}

# Reverse map: full name → ELO code
NAME_TO_CODE = {v: k for k, v in ELO_CODE_MAP.items()}

# ─── STATSBOMB NAME → ELO NAME MAPPING ───────────────────────────────────────
# StatsBomb uses slightly different team names
SB_TO_ELO = {
    "United States": "United States",
    "USA": "United States",
    "Korea Republic": "South Korea",
    "Republic of Ireland": "Ireland",
    "Czech Republic": "Czech Republic",
    "Ivory Coast": "Côte d'Ivoire",
    "Cote d'Ivoire": "Côte d'Ivoire",
    "Curacao": "Curaçao",
    "Cape Verde": "Cabo Verde",
    "Saudi Arabia": "Saudi Arabia",
}

# ─── LOAD ELO DATA ────────────────────────────────────────────────────────────
elo_df = pd.read_csv(RAW / "elo_ratings.csv")
print(f"ELO data: {len(elo_df)} teams")
print(elo_df.head(15))

# Add full names
elo_df["team_name"] = elo_df["country_code"].map(ELO_CODE_MAP)

# Check which WC teams we have ELO for
wc_teams = list(ELO_CODE_MAP.values())
elo_wc = elo_df[elo_df["country_code"].isin(ELO_CODE_MAP.keys())].copy()
print(f"\nWC teams with ELO data: {len(elo_wc)}/{len(wc_teams)}")
print(elo_wc[["country_code", "team_name", "elo_rating", "elo_rank"]].sort_values("elo_rating", ascending=False).to_string())

# Save
elo_wc.to_csv(PROC / "elo_wc_teams.csv", index=False)

# ─── LOAD HISTORICAL MATCH DATA ──────────────────────────────────────────────
df_matches = pd.read_csv(RAW / "statsbomb/all_matches.csv")
print(f"\nHistorical matches: {len(df_matches)}")

# Standardize team names in match data
def standardize_name(name):
    return SB_TO_ELO.get(name, name)

df_matches["home_team"] = df_matches["home_team"].apply(standardize_name)
df_matches["away_team"] = df_matches["away_team"].apply(standardize_name)

# Filter to teams that appear in WC 2026 or are strong teams
df_matches.to_csv(PROC / "historical_matches.csv", index=False)
print("\nTeams in historical data:")
all_teams_hist = set(df_matches["home_team"].tolist() + df_matches["away_team"].tolist())
print(sorted(all_teams_hist))

# Save ELO + name mapping
name_elo = elo_wc[["team_name", "elo_rating", "elo_rank"]].set_index("team_name")
name_elo.to_csv(PROC / "team_elo.csv")
print("\n✓ Team ELO saved")
print("\n=== ELO RANKING OF WC 2026 TEAMS ===")
print(elo_wc[["team_name", "elo_rating", "elo_rank"]].sort_values("elo_rating", ascending=False).to_string(index=False))
