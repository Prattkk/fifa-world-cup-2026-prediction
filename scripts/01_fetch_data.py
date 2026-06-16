"""
Data collection script for FIFA 2026 prediction model.
Sources:
  1. eloratings.net - current ELO ratings
  2. football-data.org API - historical WC/international matches (free tier)
  3. FBref via soccerdata - national team corners/cards stats
  4. FIFA rankings (manual/scraped)
"""

import os
import time
import requests
import pandas as pd
import numpy as np
from pathlib import Path

RAW = Path("data/raw")
RAW.mkdir(parents=True, exist_ok=True)

# ─── 1. ELO RATINGS ──────────────────────────────────────────────────────────
print("\n=== 1. ELO RATINGS ===")

r = requests.get(
    "http://www.eloratings.net/World.tsv",
    headers={"User-Agent": "Mozilla/5.0"},
    timeout=30
)

# Parse the TSV - cols: rank, ?, country_code, elo, then many more cols
lines = r.text.strip().split("\n")
elo_records = []
for line in lines:
    parts = line.split("\t")
    if len(parts) >= 4:
        try:
            elo_records.append({
                "elo_rank": int(parts[0]),
                "country_code": parts[2].strip(),
                "elo_rating": int(parts[3]),
            })
        except:
            pass

elo_df = pd.DataFrame(elo_records)
print(f"ELO records: {len(elo_df)}")
print(elo_df.head(10))
elo_df.to_csv(RAW / "elo_ratings.csv", index=False)

# ─── 2. TEAM NAME → ELO MAPPING ──────────────────────────────────────────────
# eloratings uses 2-letter codes; need to map to full team names
# Will build this from the HTML page which has full names
print("\n=== 2. ELO TEAM NAMES (HTML parse) ===")

r_html = requests.get(
    "https://www.eloratings.net/",
    headers={"User-Agent": "Mozilla/5.0"},
    timeout=30
)

# The site is JS-rendered but we can try their data endpoint
# Try the API endpoint they use internally
r_data = requests.get(
    "https://www.eloratings.net/api/v1/ratings/world",
    headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"},
    timeout=30
)
print(f"ELO API status: {r_data.status_code}, size: {len(r_data.content)}")
if r_data.status_code == 200:
    try:
        elo_json = r_data.json()
        print(f"Keys: {list(elo_json.keys())[:10]}")
        with open(RAW / "elo_api.json", "w") as f:
            import json
            json.dump(elo_json, f)
    except:
        print("Not JSON")
        print(r_data.text[:300])

# ─── 3. FOOTBALL-DATA.ORG — Historical International Results ─────────────────
print("\n=== 3. FOOTBALL-DATA.ORG ===")

FOOTBALL_DATA_KEY = ""  # free tier - no key needed for some competitions

headers_fd = {"X-Auth-Token": FOOTBALL_DATA_KEY} if FOOTBALL_DATA_KEY else {}

# Get all competitions to find which ones we can access
comps_r = requests.get(
    "https://api.football-data.org/v4/competitions",
    headers=headers_fd,
    timeout=15
)
comps = comps_r.json().get("competitions", [])
# Find World Cup and major international tournaments
intl_comps = [c for c in comps if c["type"] == "CUP" and c.get("plan") in ["TIER_ONE", None]]
print(f"Accessible cup competitions: {len(intl_comps)}")
for c in intl_comps[:20]:
    print(f"  {c['id']:5d} {c['code']:10s} {c['name'][:40]:40s} {c.get('plan')}")

# Save competition list
pd.DataFrame(comps).to_csv(RAW / "fd_competitions.csv", index=False)

# ─── 4. FETCH WORLD CUP HISTORICAL MATCHES via football-data.org ─────────────
print("\n=== 4. WC HISTORICAL MATCHES ===")

all_matches = []

# World Cup competition - try ID 2000 (FIFA World Cup)
wc_ids_to_try = [2000, 2001]  # WC + other IDs
for comp_id in wc_ids_to_try:
    for year in [2018, 2022]:
        url = f"https://api.football-data.org/v4/competitions/{comp_id}/matches?season={year}"
        r = requests.get(url, headers=headers_fd, timeout=15)
        print(f"  Comp {comp_id}, {year}: status={r.status_code}")
        if r.status_code == 200:
            data = r.json()
            matches = data.get("matches", [])
            print(f"    → {len(matches)} matches")
            for m in matches:
                all_matches.append({
                    "competition": data.get("competition", {}).get("name", ""),
                    "season": year,
                    "match_id": m["id"],
                    "date": m["utcDate"],
                    "status": m["status"],
                    "home_team": m["homeTeam"]["name"],
                    "away_team": m["awayTeam"]["name"],
                    "home_goals": m["score"]["fullTime"]["home"],
                    "away_goals": m["score"]["fullTime"]["away"],
                    "stage": m["stage"],
                    "group": m.get("group", ""),
                })
        time.sleep(0.5)

if all_matches:
    matches_df = pd.DataFrame(all_matches)
    matches_df.to_csv(RAW / "historical_wc_matches.csv", index=False)
    print(f"Saved {len(matches_df)} WC matches")
else:
    print("No WC matches fetched - need API key for this tier")

# ─── 5. TRY ALTERNATIVE: Nations League / Friendlies / Qualifiers ────────────
print("\n=== 5. INTERNATIONAL MATCHES — other sources ===")

# Try UEFA Nations League (free?)
for comp_code, comp_id in [("UNL", 2267), ("EC", 2018), ("CA", 2152)]:
    for year in [2024, 2023, 2022, 2021]:
        url = f"https://api.football-data.org/v4/competitions/{comp_id}/matches?season={year}"
        r = requests.get(url, headers=headers_fd, timeout=15)
        if r.status_code == 200:
            data = r.json()
            matches = data.get("matches", [])
            print(f"  {comp_code} {year}: {len(matches)} matches ✓")
            for m in matches:
                if m["status"] == "FINISHED" and m["score"]["fullTime"]["home"] is not None:
                    all_matches.append({
                        "competition": comp_code,
                        "season": year,
                        "match_id": m["id"],
                        "date": m["utcDate"][:10],
                        "home_team": m["homeTeam"]["name"],
                        "away_team": m["awayTeam"]["name"],
                        "home_goals": m["score"]["fullTime"]["home"],
                        "away_goals": m["score"]["fullTime"]["away"],
                        "stage": m.get("stage", ""),
                    })
        else:
            print(f"  {comp_code} {year}: {r.status_code} (restricted)")
        time.sleep(0.5)

if all_matches:
    all_df = pd.DataFrame(all_matches)
    all_df.to_csv(RAW / "all_international_matches.csv", index=False)
    print(f"\nTotal matches fetched: {len(all_df)}")
    print(all_df.groupby("competition")["match_id"].count())

print("\n=== DONE ===")
