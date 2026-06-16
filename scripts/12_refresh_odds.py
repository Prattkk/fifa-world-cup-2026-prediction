"""
Daily odds refresh — WC 2026
============================
Fetches fresh 1X2 bookmaker odds from the-odds-api.com (Shin-corrected),
compares with previous snapshot, logs changes, saves updated CSV.

Usage:
  python3 scripts/12_refresh_odds.py            # refresh + show diff
  python3 scripts/12_refresh_odds.py --regen    # refresh + regenerate predictions

Scheduled daily via cron (see bottom of file).
API: 1 call per run. 498 calls remaining as of 2026-05-23.
"""

import requests
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timezone
import argparse
import sys
import json
import subprocess

# ─── Config ───────────────────────────────────────────────────────────────────
ODDS_API_KEY = ""
PROC   = Path("data/processed")
PRED   = Path("data/predictions")
LOG    = Path("data/processed/odds_refresh_log.jsonl")

ODDS_PATH = PROC / "live_match_odds.csv"
ODDS_ARCHIVE = PROC / f"odds_archive"

NAME_FIX = {
    "USA": "United States",
    "Bosnia & Herzegovina": "Bosnia",
    "Korea Republic": "South Korea",
    "Ivory Coast": "Côte d'Ivoire",
    "Cape Verde": "Cabo Verde",
    "Curacao": "Curaçao",
}

# ─── Fetch ────────────────────────────────────────────────────────────────────
def fetch_odds():
    """Fetch all WC 2026 group match odds. Returns list of dicts."""
    print(f"[{datetime.now():%Y-%m-%d %H:%M}] Fetching odds from the-odds-api.com...")
    r = requests.get(
        "https://api.the-odds-api.com/v4/sports/soccer_fifa_world_cup/odds/",
        params={"apiKey": ODDS_API_KEY, "regions": "eu", "markets": "h2h",
                "oddsFormat": "decimal"},
        timeout=30
    )
    r.raise_for_status()
    remaining = r.headers.get("X-Requests-Remaining", "?")
    used      = r.headers.get("X-Requests-Used", "?")
    print(f"  API calls used: {used}  |  remaining: {remaining}")

    rows = []
    for game in r.json():
        home_o = NAME_FIX.get(game["home_team"], game["home_team"])
        away_o = NAME_FIX.get(game["away_team"], game["away_team"])
        commence = game.get("commence_time", "")

        raw_h = raw_d = raw_a = None
        for bk in game.get("bookmakers", []):
            for mkt in bk.get("markets", []):
                if mkt["key"] == "h2h":
                    oc = {o["name"]: o["price"] for o in mkt["outcomes"]}
                    raw_h = oc.get(game["home_team"], oc.get(home_o))
                    raw_a = oc.get(game["away_team"], oc.get(away_o))
                    raw_d = oc.get("Draw")
                    if raw_h and raw_d and raw_a:
                        break
            if raw_h and raw_d and raw_a:
                break

        if raw_h and raw_d and raw_a:
            # Shin correction (remove bookmaker margin)
            tot = 1/raw_h + 1/raw_d + 1/raw_a
            rows.append({
                "home": home_o, "away": away_o,
                "ph": round((1/raw_h)/tot, 4),
                "pd": round((1/raw_d)/tot, 4),
                "pa": round((1/raw_a)/tot, 4),
                "raw_h": raw_h, "raw_d": raw_d, "raw_a": raw_a,
                "commence": commence,
            })

    print(f"  {len(rows)} matches fetched")
    return pd.DataFrame(rows), int(remaining) if remaining != "?" else None

# ─── Diff ─────────────────────────────────────────────────────────────────────
def compute_diff(old_df, new_df):
    """Compare old vs new odds. Return list of changed matches."""
    changes = []
    old_idx = {(r["home"], r["away"]): r for _, r in old_df.iterrows()}
    new_idx = {(r["home"], r["away"]): r for _, r in new_df.iterrows()}

    for key, new_row in new_idx.items():
        if key in old_idx:
            old_row = old_idx[key]
            dh = new_row["ph"] - old_row["ph"]
            dd = new_row["pd"] - old_row["pd"]
            da = new_row["pa"] - old_row["pa"]
            # Flag if any prob shifted >1.5%
            if max(abs(dh), abs(dd), abs(da)) > 0.015:
                # Determine direction
                if abs(dh) >= abs(da):
                    move = f"Home {'↑' if dh>0 else '↓'} {abs(dh):.1%}"
                else:
                    move = f"Away {'↑' if da>0 else '↓'} {abs(da):.1%}"
                changes.append({
                    "match": f"{key[0]} vs {key[1]}",
                    "old":   f"H={old_row['ph']:.1%} D={old_row['pd']:.1%} A={old_row['pa']:.1%}",
                    "new":   f"H={new_row['ph']:.1%} D={new_row['pd']:.1%} A={new_row['pa']:.1%}",
                    "move":  move,
                    "commence": new_row["commence"],
                })
        else:
            changes.append({
                "match": f"{key[0]} vs {key[1]} (NEW)",
                "old": "—",
                "new": f"H={new_row['ph']:.1%} D={new_row['pd']:.1%} A={new_row['pa']:.1%}",
                "move": "New game",
                "commence": new_row["commence"],
            })

    # Check for dropped games (already played = removed by API)
    for key in old_idx:
        if key not in new_idx:
            changes.append({
                "match": f"{key[0]} vs {key[1]} (REMOVED — played?)",
                "old": f"H={old_idx[key]['ph']:.1%} D={old_idx[key]['pd']:.1%} A={old_idx[key]['pa']:.1%}",
                "new": "—",
                "move": "Removed from API",
                "commence": old_idx[key]["commence"],
            })
    return changes

# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--regen", action="store_true",
                        help="Re-run full prediction script after refresh")
    parser.add_argument("--force", action="store_true",
                        help="Save even if no significant changes")
    args = parser.parse_args()

    # Load existing odds
    old_df = pd.read_csv(ODDS_PATH) if ODDS_PATH.exists() else pd.DataFrame()

    # Fetch new odds
    new_df, remaining = fetch_odds()

    if new_df.empty:
        print("No odds returned — API may have removed WC 2026 (tournament over?).")
        sys.exit(1)

    # Diff
    changes = compute_diff(old_df, new_df) if not old_df.empty else []
    significant = [c for c in changes if "REMOVED" not in c["move"]]

    if changes:
        print(f"\n{'='*60}")
        print(f"ODDS MOVEMENTS ({len(significant)} significant shifts):")
        print(f"{'='*60}")
        for c in sorted(changes, key=lambda x: x["commence"]):
            print(f"  {c['match']}")
            print(f"    {c['old']}  →  {c['new']}  [{c['move']}]")
        print()
    else:
        print("  No significant odds movements since last refresh.")

    # Archive previous snapshot
    ODDS_ARCHIVE.mkdir(parents=True, exist_ok=True)
    if ODDS_PATH.exists():
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
        old_df.to_csv(ODDS_ARCHIVE / f"odds_{ts}.csv", index=False)

    # Save new odds
    new_df.to_csv(ODDS_PATH, index=False)
    print(f"Saved {len(new_df)} matches → {ODDS_PATH}")

    # Log this refresh
    log_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "matches": len(new_df),
        "significant_changes": len(significant),
        "api_remaining": remaining,
        "changes": [{k: v for k, v in c.items() if k != "commence"} for c in significant[:10]],
    }
    with open(LOG, "a") as f:
        f.write(json.dumps(log_entry) + "\n")

    # Show biggest line moves (useful for updating model priors)
    if significant:
        print("\nBIGGEST MOVES (update model if >5% shift on key match):")
        sorted_changes = sorted(significant,
            key=lambda c: max(
                abs(float(c["new"].split("H=")[1].split("%")[0]) -
                    float(c["old"].split("H=")[1].split("%")[0])),
            ), reverse=True)
        for c in sorted_changes[:5]:
            print(f"  ⚡ {c['match']}: {c['move']}")

    # API usage warning
    if remaining is not None and remaining < 100:
        print(f"\n⚠️  WARNING: Only {remaining} API calls remaining!")
        print("   Consider fetching only matches within 48hrs:")
        print("   Add &commenceTimeFrom=...&commenceTimeTo=... params")

    # Regenerate predictions
    if args.regen:
        print("\nRegenerating predictions with fresh odds...")
        # Wrapper script patches /data/ → data/raw/ for local execution
        wrapper = (
            "import pandas as _pd\n"
            "_orig = _pd.read_csv\n"
            "def _p(path, **kw):\n"
            "    if isinstance(path,str) and path.startswith('/data/'):\n"
            "        path='data/raw/'+path[len('/data/'):]\n"
            "    return _orig(path,**kw)\n"
            "_pd.read_csv=_p\n"
            "exec(open('notebooks/fifa2026_submission.py').read())\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", wrapper],
            capture_output=True, text=True, cwd=Path.cwd()
        )
        if result.returncode == 0:
            for line in result.stdout.split("\n"):
                if any(k in line for k in ["Champion", "Runner", "Third",
                                            "Live odds", "All 104", "training",
                                            "matches → "]):
                    print(f"  {line.strip()}")
            print("  Predictions regenerated OK")
        else:
            print(f"  ERROR in regen:\n{result.stderr[-800:]}")

    print(f"\nNext refresh: run again tomorrow (or closer to match day)")
    if remaining:
        print(f"API budget: {remaining} calls remaining")
        days_left = 19  # June 11 - May 23
        print(f"Days to group stage end: ~{days_left}d  →  budget covers {remaining//1} daily refreshes")


if __name__ == "__main__":
    main()
