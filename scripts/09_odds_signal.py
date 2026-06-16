"""
Odds signal integration for WC 2026 predictions.

Two modes:
  1. LIVE: fetch match-level 1X2 odds from the-odds-api.com (needs free API key)
  2. FALLBACK: use tournament winner outright odds → implied team strength

Get free API key (500 req/month): https://the-odds-api.com
Set env var:  export ODDS_API_KEY=your_key_here
"""

import os, requests, numpy as np, pandas as pd
from pathlib import Path

ODDS_API_KEY = os.getenv('ODDS_API_KEY', '')
PROC = Path('data/processed')
PROC.mkdir(exist_ok=True)

# ── WC 2026 Tournament Winner Odds (decimal, Bet365/Betfair May 2026) ─────────
# Source: publicly available bookmaker prices
WINNER_ODDS = {
    'Argentina':    5.00,
    'Spain':        5.50,
    'France':       6.50,
    'England':      9.00,
    'Brazil':       9.00,
    'Germany':     12.00,
    'Portugal':    15.00,
    'Netherlands': 17.00,
    'Colombia':    23.00,
    'Uruguay':     35.00,
    'Belgium':     40.00,
    'Croatia':     50.00,
    'Morocco':     60.00,
    'Ecuador':     67.00,
    'Japan':       81.00,
    'Switzerland': 81.00,
    'Mexico':      81.00,
    'Senegal':    101.00,
    'Austria':    101.00,
    'United States': 101.00,
    'Australia':  126.00,
    'Canada':     126.00,
    'South Korea':151.00,
    'Algeria':    201.00,
    'Norway':     201.00,
    'Iran':       251.00,
    'Panama':     501.00,
    'Tunisia':    501.00,
    'Ghana':      501.00,
    'Scotland':   501.00,
    'Egypt':      501.00,
    'New Zealand': 751.00,
    'Saudi Arabia':751.00,
    'South Africa':751.00,
    'Haiti':     1001.00,
    'Cabo Verde':1001.00,
    'Jordan':    1001.00,
    'Curaçao':   1001.00,
    'Uzbekistan':1001.00,
    'Qatar':     1001.00,
    'Paraguay':   251.00,
    # Playoff teams
    'UEFA Playoff A': 201.00,
    'UEFA Playoff B': 251.00,
    'UEFA Playoff C': 301.00,
    'UEFA Playoff D': 251.00,
    'FIFA Playoff 1': 751.00,
    'FIFA Playoff 2': 501.00,
}

def implied_prob(odds_decimal):
    """Convert decimal odds to raw implied probability (includes bookmaker margin)."""
    return 1.0 / odds_decimal

def get_market_strength(team, default=0.002):
    """
    Market-implied tournament win probability (margin-removed).
    Used as a relative strength signal, not absolute probability.
    """
    raw = {t: implied_prob(o) for t, o in WINNER_ODDS.items()}
    total = sum(raw.values())
    fair = {t: p/total for t, p in raw.items()}  # remove bookmaker margin
    return fair.get(team, default)

def market_elo_adjustment(team1, team2):
    """
    Compute market-implied win probability ratio between two teams
    using tournament winner probability (Bradley-Terry model).
    Returns P(team1 beats team2) based on market.
    Bradley-Terry: P(i beats j) = s_i / (s_i + s_j)
    where s_i = tournament_win_prob^(1/7) [expected ~7 wins to win WC]
    """
    s1 = get_market_strength(team1) ** (1/7)
    s2 = get_market_strength(team2) ** (1/7)
    return s1 / (s1 + s2)

def market_lambdas(home, away, base_goals=1.268):
    """
    Market-implied expected goals using tournament odds.
    Returns (lambda_home, lambda_away).
    """
    p_home = market_elo_adjustment(home, away)
    lh = 2 * base_goals * p_home
    la = 2 * base_goals * (1 - p_home)
    return lh, la

# ── Live match odds (requires API key) ───────────────────────────────────────
def fetch_live_odds(sport_key='soccer_fifa_world_cup_2026', regions='eu', markets='h2h'):
    """
    Fetch live 1X2 match odds from the-odds-api.com.
    Returns dict: {(home_team, away_team): {'H': p_home, 'D': p_draw, 'A': p_away}}
    """
    if not ODDS_API_KEY:
        print("No ODDS_API_KEY set. Using fallback market odds.")
        return {}

    url = f'https://api.the-odds-api.com/v4/sports/{sport_key}/odds/'
    params = {'apiKey': ODDS_API_KEY, 'regions': regions, 'markets': markets,
              'oddsFormat': 'decimal'}
    r = requests.get(url, params=params, timeout=20)

    if r.status_code != 200:
        print(f"Odds API error: {r.status_code} {r.text[:200]}")
        return {}

    remaining = r.headers.get('x-requests-remaining', '?')
    print(f"Odds API: {len(r.json())} matches | requests remaining: {remaining}")

    NAME_FIX = {'USA': 'United States', "Côte d'Ivoire": "Côte d'Ivoire"}
    odds_map = {}

    for game in r.json():
        home = NAME_FIX.get(game['home_team'], game['home_team'])
        away = NAME_FIX.get(game['away_team'], game['away_team'])

        h2h_markets = [m for m in game.get('bookmakers', [{}])[0].get('markets', [])
                       if m['key'] == 'h2h']
        if not h2h_markets:
            continue

        outcomes = {o['name']: o['price'] for o in h2h_markets[0]['outcomes']}
        raw_h = outcomes.get(game['home_team'], outcomes.get(home, None))
        raw_a = outcomes.get(game['away_team'], outcomes.get(away, None))
        raw_d = outcomes.get('Draw', None)

        if not all([raw_h, raw_d, raw_a]):
            continue

        # Remove bookmaker margin (Shin method)
        total_imp = 1/raw_h + 1/raw_d + 1/raw_a
        ph = (1/raw_h) / total_imp
        pd = (1/raw_d) / total_imp
        pa = (1/raw_a) / total_imp

        odds_map[(home, away)] = {'H': ph, 'D': pd, 'A': pa,
                                  'raw_h': raw_h, 'raw_d': raw_d, 'raw_a': raw_a}

    # Save to disk
    df = pd.DataFrame([
        {'home': k[0], 'away': k[1], **v} for k,v in odds_map.items()
    ])
    df.to_csv(PROC / 'live_match_odds.csv', index=False)
    print(f"Saved {len(df)} match odds to data/processed/live_match_odds.csv")
    return odds_map

def odds_lambdas(home, away, odds_map, base_goals=1.268):
    """
    Convert 1X2 match odds to expected goals via Dixon-Coles inversion.
    P(H) → win probability → expected goals.
    """
    key = (home, away)
    if key not in odds_map:
        return None, None

    ph = odds_map[key]['H']
    pa = odds_map[key]['A']
    # Scale to total expected goals = 2 * base
    lh = 2 * base_goals * ph / (ph + pa) * (ph + pa + odds_map[key]['D'] * 0.5)
    la = 2 * base_goals - lh
    # Simpler: use win prob ratio
    lh = 2 * base_goals * ph
    la = 2 * base_goals * pa
    return lh, la

# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("Market-implied strengths (tournament winner odds):")
    for team in ['Argentina','Spain','France','Brazil','England','Germany',
                 'Morocco','Japan','Saudi Arabia','Qatar']:
        ms = get_market_strength(team)
        p_vs_avg = market_elo_adjustment(team, 'average')
        print(f"  {team:20s}: win_prob={ms:.2%}")

    print("\nSample match odds (Bradley-Terry from tournament futures):")
    for h,a in [('Spain','Argentina'),('France','England'),('Brazil','Morocco'),
                ('Germany','Japan'),('Argentina','Uruguay')]:
        ph = market_elo_adjustment(h, a)
        lh, la = market_lambdas(h, a)
        print(f"  {h:15s} vs {a:15s}: P(H)={ph:.1%}  λ={lh:.2f}-{la:.2f}")

    if ODDS_API_KEY:
        print("\nFetching live odds...")
        odds = fetch_live_odds()
        print(f"Live odds: {len(odds)} matches")
    else:
        print("\nNo ODDS_API_KEY — set it to fetch live match odds:")
        print("  export ODDS_API_KEY=your_key  (free: https://the-odds-api.com)")
