"""
Fetch StatsBomb open data: FIFA World Cup 2018/2022, Euro 2024, Copa America 2024.
This gives us match-level + event-level data for national teams.
"""

import requests
import json
import pandas as pd
from pathlib import Path
import time

RAW = Path("data/raw/statsbomb")
RAW.mkdir(parents=True, exist_ok=True)

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"

# Competitions we want: competition_id, season_id, name
TARGETS = [
    (43, 3,   "WC_2018"),
    (43, 106, "WC_2022"),
    (55, 43,  "Euro_2020"),
    (55, 282, "Euro_2024"),
    (223, 282, "Copa_2024"),
]

def fetch_json(url, retries=3):
    for attempt in range(retries):
        try:
            r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
            if r.status_code == 200:
                return r.json()
            else:
                print(f"  HTTP {r.status_code}: {url[-60:]}")
        except Exception as e:
            print(f"  Error attempt {attempt+1}: {e}")
        time.sleep(1)
    return None


all_match_summaries = []
all_match_stats = []  # corners, cards per match

for comp_id, season_id, label in TARGETS:
    print(f"\n=== {label} (comp={comp_id}, season={season_id}) ===")

    # 1. Get match list
    matches_url = f"{BASE}/matches/{comp_id}/{season_id}.json"
    matches = fetch_json(matches_url)
    if not matches:
        print(f"  No matches found for {label}")
        continue
    print(f"  {len(matches)} matches")

    # Save raw matches
    with open(RAW / f"matches_{label}.json", "w") as f:
        json.dump(matches, f)

    # 2. Parse match summaries (no need to fetch events for basic stats)
    for m in matches:
        home = m["home_team"]["home_team_name"]
        away = m["away_team"]["away_team_name"]
        home_g = m["home_score"]
        away_g = m["away_score"]

        # Get stats from match metadata
        stats = {
            "tournament": label,
            "match_id": m["match_id"],
            "date": m["match_date"],
            "home_team": home,
            "away_team": away,
            "home_goals": home_g,
            "away_goals": away_g,
            "stage": m.get("competition_stage", {}).get("name", ""),
            "neutral": True,  # international tournaments mostly neutral
        }
        all_match_summaries.append(stats)

    print(f"  Parsed {len(matches)} match summaries")
    time.sleep(0.5)

# Save consolidated match data
df_matches = pd.DataFrame(all_match_summaries)
df_matches.to_csv(RAW / "all_matches.csv", index=False)
print(f"\n✓ Total matches saved: {len(df_matches)}")
print(df_matches.groupby("tournament")[["match_id"]].count())

# Summary stats per team
print("\n=== TEAM GOAL STATS ===")
records = []
for _, row in df_matches.iterrows():
    records.append({"team": row["home_team"], "goals_for": row["home_goals"], "goals_against": row["away_goals"], "tournament": row["tournament"]})
    records.append({"team": row["away_team"], "goals_for": row["away_goals"], "goals_against": row["home_goals"], "tournament": row["tournament"]})

df_team = pd.DataFrame(records)
team_stats = df_team.groupby("team").agg(
    matches=("goals_for", "count"),
    avg_goals_for=("goals_for", "mean"),
    avg_goals_against=("goals_against", "mean"),
).reset_index()
team_stats = team_stats[team_stats["matches"] >= 3].sort_values("avg_goals_for", ascending=False)
print(team_stats.head(20).to_string())
team_stats.to_csv(RAW / "team_goal_stats.csv", index=False)

# ─── NOW FETCH EVENTS FOR CORNERS + CARDS ────────────────────────────────────
# Fetch events for WC 2022 (most recent, most relevant)
print("\n=== FETCHING EVENTS (corners + cards) for WC 2022 ===")

wc22_matches = fetch_json(f"{BASE}/matches/43/106.json") or []
match_event_stats = []

for i, m in enumerate(wc22_matches[:64]):  # all 64 WC 2022 matches
    match_id = m["match_id"]
    home = m["home_team"]["home_team_name"]
    away = m["away_team"]["away_team_name"]

    events_url = f"{BASE}/events/{match_id}.json"
    events = fetch_json(events_url)
    if not events:
        continue

    # Count corners (Shot from corner flag? or type "Corner")
    # In StatsBomb: pass type "Corner" = corner kick
    home_corners = 0
    away_corners = 0
    home_yellow = 0
    away_yellow = 0
    home_red = 0
    away_red = 0

    for ev in events:
        team = ev.get("team", {}).get("name", "")
        etype = ev.get("type", {}).get("name", "")

        if etype == "Pass":
            pass_type = ev.get("pass", {}).get("type", {})
            if isinstance(pass_type, dict) and pass_type.get("name") == "Corner":
                if team == home:
                    home_corners += 1
                else:
                    away_corners += 1

        elif etype == "Bad Behaviour":
            card = ev.get("bad_behaviour", {}).get("card", {})
            if isinstance(card, dict):
                card_type = card.get("name", "")
                if "Yellow" in card_type:
                    if team == home: home_yellow += 1
                    else: away_yellow += 1
                elif "Red" in card_type:
                    if team == home: home_red += 1
                    else: away_red += 1

        elif etype == "Foul Committed":
            foul = ev.get("foul_committed", {})
            card = foul.get("card", {}) if isinstance(foul, dict) else {}
            if isinstance(card, dict):
                card_type = card.get("name", "")
                if "Yellow" in card_type:
                    if team == home: home_yellow += 1
                    else: away_yellow += 1
                elif "Red" in card_type:
                    if team == home: home_red += 1
                    else: away_red += 1

    match_event_stats.append({
        "match_id": match_id,
        "tournament": "WC_2022",
        "home_team": home,
        "away_team": away,
        "home_goals": m["home_score"],
        "away_goals": m["away_score"],
        "home_corners": home_corners,
        "away_corners": away_corners,
        "home_yellow": home_yellow,
        "away_yellow": away_yellow,
        "home_red": home_red,
        "away_red": away_red,
        "total_corners": home_corners + away_corners,
        "total_yellow": home_yellow + away_yellow,
        "total_red": home_red + away_red,
    })

    if (i + 1) % 10 == 0:
        print(f"  Processed {i+1}/{len(wc22_matches)} matches...")
    time.sleep(0.3)

df_events = pd.DataFrame(match_event_stats)
df_events.to_csv(RAW / "wc2022_match_events.csv", index=False)
print(f"\n✓ Event stats for {len(df_events)} WC 2022 matches")
print(f"  Avg corners/match: {df_events['total_corners'].mean():.1f}")
print(f"  Avg yellow/match:  {df_events['total_yellow'].mean():.1f}")
print(f"  Avg red/match:     {df_events['total_red'].mean():.1f}")

# Also do WC 2018
print("\n=== FETCHING EVENTS for WC 2018 ===")
wc18_matches = fetch_json(f"{BASE}/matches/43/3.json") or []
match_event_stats_18 = []

for i, m in enumerate(wc18_matches[:64]):
    match_id = m["match_id"]
    home = m["home_team"]["home_team_name"]
    away = m["away_team"]["away_team_name"]

    events_url = f"{BASE}/events/{match_id}.json"
    events = fetch_json(events_url)
    if not events:
        continue

    home_corners = away_corners = home_yellow = away_yellow = home_red = away_red = 0
    for ev in events:
        team = ev.get("team", {}).get("name", "")
        etype = ev.get("type", {}).get("name", "")
        if etype == "Pass":
            pass_type = ev.get("pass", {}).get("type", {})
            if isinstance(pass_type, dict) and pass_type.get("name") == "Corner":
                if team == home: home_corners += 1
                else: away_corners += 1
        elif etype in ["Bad Behaviour", "Foul Committed"]:
            src = ev.get("bad_behaviour", {}) or ev.get("foul_committed", {})
            card = src.get("card", {}) if isinstance(src, dict) else {}
            if isinstance(card, dict):
                ct = card.get("name", "")
                if "Yellow" in ct:
                    if team == home: home_yellow += 1
                    else: away_yellow += 1
                elif "Red" in ct:
                    if team == home: home_red += 1
                    else: away_red += 1

    match_event_stats_18.append({
        "match_id": match_id, "tournament": "WC_2018",
        "home_team": home, "away_team": away,
        "home_goals": m["home_score"], "away_goals": m["away_score"],
        "home_corners": home_corners, "away_corners": away_corners,
        "home_yellow": home_yellow, "away_yellow": away_yellow,
        "home_red": home_red, "away_red": away_red,
        "total_corners": home_corners + away_corners,
        "total_yellow": home_yellow + away_yellow,
        "total_red": home_red + away_red,
    })
    if (i + 1) % 10 == 0:
        print(f"  {i+1}/{len(wc18_matches)}...")
    time.sleep(0.3)

df18 = pd.DataFrame(match_event_stats_18)
df18.to_csv(RAW / "wc2018_match_events.csv", index=False)
print(f"✓ Event stats for {len(df18)} WC 2018 matches")
print(f"  Avg corners/match: {df18['total_corners'].mean():.1f}")
print(f"  Avg yellow/match:  {df18['total_yellow'].mean():.1f}")
print(f"  Avg red/match:     {df18['total_red'].mean():.1f}")

# Combined events
df_all_events = pd.concat([df_events, df18], ignore_index=True)
df_all_events.to_csv(RAW / "all_match_events.csv", index=False)
print(f"\n✓ Combined event stats: {len(df_all_events)} matches")

print("\n=== DONE ===")
