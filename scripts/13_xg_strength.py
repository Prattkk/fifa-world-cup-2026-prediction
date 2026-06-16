"""
13_xg_strength.py
Fetches StatsBomb open event data for major tournaments and computes
xG-based attack / defense strength indices per national team.

Output:
  data/features/team_xg_strength.csv
  Prints XG_STRENGTH dict ready to paste into submission.py
"""

import json
import os
import sys
import time
from collections import defaultdict

import pandas as pd
import requests

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

BASE_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"

HEADERS = {"User-Agent": "Mozilla/5.0"}
TIMEOUT = 30

# (comp_id, season_id, label, weight)
COMPETITIONS = [
    (43, 106, "WC2022", 1.0),
    (43,   3, "WC2018", 0.6),
    (55, 282, "Euro2024", 0.4),
    (55,  43, "Euro2020", 0.4),
    (223, 282, "Copa2024", 0.4),
]

WC_BASE_RATE = 1.268  # goals (xG proxy) per team per match in modern WC era

NAME_FIX = {
    "Korea Republic": "South Korea",
    "Ivory Coast": "Côte d'Ivoire",
    "Cote d'Ivoire": "Côte d'Ivoire",
    "Curacao": "Curaçao",
    "Cape Verde": "Cabo Verde",
}

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "features")
OUT_CSV = os.path.join(OUT_DIR, "team_xg_strength.csv")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def fix_name(name: str) -> str:
    return NAME_FIX.get(name, name)


def fetch_json(url: str):
    """Return parsed JSON or None on error."""
    try:
        r = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json()
    except requests.exceptions.Timeout:
        print(f"  [TIMEOUT] {url}", flush=True)
        return None
    except Exception as e:
        print(f"  [ERROR] {url}: {e}", flush=True)
        return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # Accumulate per (team, comp_label): list of (xg_scored, xg_conceded, weight)
    # team_data[team][comp_label] -> list of (xg_for, xg_against, weight)
    # We store flat rows for the CSV too.
    rows = []  # for CSV: team, xg_att, xg_def, games, comp

    # For computing weighted averages: accumulate per team across ALL comps
    # {team: {"sum_w_xg_att": float, "sum_w_xg_def": float, "sum_w": float, "games": int}}
    agg = defaultdict(lambda: {"sum_w_xg_att": 0.0, "sum_w_xg_def": 0.0, "sum_w": 0.0, "games": 0})

    total_matches_processed = 0

    for comp_id, season_id, label, weight in COMPETITIONS:
        matches_url = f"{BASE_URL}/matches/{comp_id}/{season_id}.json"
        print(f"\n{'='*60}", flush=True)
        print(f"Fetching match list: {label}  (comp={comp_id}, season={season_id})", flush=True)

        matches = fetch_json(matches_url)
        if matches is None:
            print(f"  [SKIP] Could not fetch match list for {label}", flush=True)
            continue

        print(f"  Found {len(matches)} matches", flush=True)

        comp_team_stats = defaultdict(lambda: {"xg_att": 0.0, "xg_def": 0.0, "games": 0})

        for i, match in enumerate(matches, 1):
            match_id = match["match_id"]
            home_team = fix_name(match["home_team"]["home_team_name"])
            away_team = fix_name(match["away_team"]["away_team_name"])

            events_url = f"{BASE_URL}/events/{match_id}.json"
            events = fetch_json(events_url)

            if i % 20 == 0 or i == 1:
                print(f"  [{label}] {i}/{len(matches)} matches processed...", flush=True)

            if events is None:
                print(f"  [SKIP] match_id={match_id}", flush=True)
                continue

            # Sum xG by team
            xg_by_team = defaultdict(float)
            for ev in events:
                if ev.get("type", {}).get("name") == "Shot":
                    team_name = fix_name(ev.get("team", {}).get("name", ""))
                    xg = ev.get("shot", {}).get("statsbomb_xg", 0.0) or 0.0
                    xg_by_team[team_name] += xg

            home_xg = xg_by_team.get(home_team, 0.0)
            away_xg = xg_by_team.get(away_team, 0.0)

            # Accumulate per-comp stats
            comp_team_stats[home_team]["xg_att"] += home_xg
            comp_team_stats[home_team]["xg_def"] += away_xg
            comp_team_stats[home_team]["games"] += 1

            comp_team_stats[away_team]["xg_att"] += away_xg
            comp_team_stats[away_team]["xg_def"] += home_xg
            comp_team_stats[away_team]["games"] += 1

            total_matches_processed += 1

        # Build CSV rows and weighted aggregates for this competition
        for team, stats in comp_team_stats.items():
            g = stats["games"]
            if g == 0:
                continue
            avg_att = stats["xg_att"] / g
            avg_def = stats["xg_def"] / g

            rows.append({
                "team": team,
                "xg_att": round(avg_att, 4),
                "xg_def": round(avg_def, 4),
                "games": g,
                "comp": label,
            })

            # Weighted accumulation across comps
            agg[team]["sum_w_xg_att"] += avg_att * weight * g
            agg[team]["sum_w_xg_def"] += avg_def * weight * g
            agg[team]["sum_w"]        += weight * g
            agg[team]["games"]        += g

        print(f"  [{label}] Done. Teams seen: {len(comp_team_stats)}", flush=True)

    print(f"\nTotal matches processed across all comps: {total_matches_processed}", flush=True)

    # Save CSV
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved CSV -> {OUT_CSV}", flush=True)

    # Build final XG_STRENGTH dict (teams with >= 3 total games)
    xg_strength = {}
    for team, vals in sorted(agg.items()):
        total_games = vals["games"]
        if total_games < 3:
            continue
        sw = vals["sum_w"]
        if sw == 0:
            continue
        wavg_att = vals["sum_w_xg_att"] / sw
        wavg_def = vals["sum_w_xg_def"] / sw
        attack_index  = wavg_att / WC_BASE_RATE
        defense_index = wavg_def / WC_BASE_RATE
        xg_strength[team] = {
            "attack":  round(attack_index,  4),
            "defense": round(defense_index, 4),
        }

    # Pretty-print as Python dict
    print("\n" + "="*60, flush=True)
    print("# --- paste into submission.py ---", flush=True)
    print("XG_STRENGTH = {", flush=True)
    for team, vals in sorted(xg_strength.items()):
        print(f'    "{team}": {{"attack": {vals["attack"]}, "defense": {vals["defense"]}}},', flush=True)
    print("}", flush=True)
    print("="*60, flush=True)
    print(f"\nTeams in XG_STRENGTH (>= 3 games): {len(xg_strength)}", flush=True)


if __name__ == "__main__":
    main()
