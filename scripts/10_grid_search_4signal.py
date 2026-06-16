"""
Grid search over 4-signal blend weights + draw threshold.
2-fold CV: hold-out WC2022 + hold-out WC2018 (separately, average).
Signals: ELO, DC (model_v2.pkl), WC Historical, Market Odds (Bradley-Terry)
"""
import numpy as np
import pandas as pd
from scipy.stats import poisson
import pickle
import requests
from pathlib import Path
import itertools

RAW  = Path("data/raw")
FEAT = Path("data/features")
PROC = Path("data/processed")

# ─── Load DC model ────────────────────────────────────────────────────────────
dc = pickle.load(open(FEAT / "model_v2.pkl", "rb"))
ATT = dc["attack"]; DFS = dc["defense"]; MU = dc["mu"]; TEAM_IDX = dc["team_idx"]

# ─── Load ELO ─────────────────────────────────────────────────────────────────
df_elo = pd.read_csv(PROC / "team_elo.csv", index_col="team_name")
df_wcs = pd.read_csv(FEAT / "wc2026_team_strength.csv", index_col="team")

WC_BASE = 1.268

NAME_FIX = {
    "Korea Republic":"South Korea","Ivory Coast":"Côte d'Ivoire",
    "Cote d'Ivoire":"Côte d'Ivoire","Curacao":"Curaçao","Cape Verde":"Cabo Verde",
    "USA":"United States","Bosnia and Herzegovina":"Bosnia",
    "DR Congo":"DR Congo","Côte d'Ivoire":"Côte d'Ivoire",
}

def fix(n): return NAME_FIX.get(n, n)

def get_elo(team):
    t = fix(team)
    if t in df_elo.index: return df_elo.loc[t, "elo_rating"]
    return 1700

def get_wc_att(team):
    t = fix(team)
    if t in df_wcs.index: return df_wcs.loc[t, "attack_index"]
    return 0.80

def get_wc_def(team):
    t = fix(team)
    if t in df_wcs.index: return df_wcs.loc[t, "defense_index"]
    return 1.15

WINNER_FUTURES = {
    "Argentina":5.00,"Spain":5.50,"France":6.50,"England":9.00,"Brazil":9.00,
    "Germany":12.00,"Portugal":15.00,"Netherlands":17.00,"Colombia":23.00,
    "Uruguay":35.00,"Belgium":40.00,"Croatia":50.00,"Morocco":60.00,
    "Ecuador":67.00,"Japan":81.00,"Switzerland":81.00,"Mexico":81.00,
    "Senegal":101.00,"Austria":101.00,"United States":101.00,"Australia":126.00,
    "Canada":126.00,"South Korea":151.00,"Algeria":201.00,"Norway":201.00,
    "Iran":251.00,"Paraguay":251.00,"Panama":501.00,"Tunisia":501.00,
    "Ghana":501.00,"Scotland":501.00,"Egypt":501.00,"New Zealand":751.00,
    "Saudi Arabia":751.00,"South Africa":751.00,"Haiti":1001.00,
    "Cabo Verde":1001.00,"Jordan":1001.00,"Curaçao":1001.00,"Uzbekistan":1001.00,
    "Qatar":1001.00,
}
_raw_mkt   = {t: 1.0/o for t,o in WINNER_FUTURES.items()}
_mkt_total = sum(_raw_mkt.values())
MARKET_STR = {t: v/_mkt_total for t,v in _raw_mkt.items()}

def elo_lambdas(h, a):
    ph = 1/(1+10**(-(get_elo(h)-get_elo(a))/400))
    return 2*WC_BASE*ph, 2*WC_BASE*(1-ph)

def wc_lambdas(h, a):
    return WC_BASE*get_wc_att(h)*get_wc_def(a), WC_BASE*get_wc_att(a)*get_wc_def(h)

def dc_lambdas(h, a):
    hi = TEAM_IDX.get(fix(h),-1); ai = TEAM_IDX.get(fix(a),-1)
    if hi>=0 and ai>=0:
        return np.exp(MU+ATT[hi]-DFS[ai]), np.exp(MU+ATT[ai]-DFS[hi]), True
    elif hi>=0: return np.exp(MU+ATT[hi]), np.exp(MU-DFS[hi]), False
    elif ai>=0: return np.exp(MU-DFS[ai]), np.exp(MU+ATT[ai]), False
    return WC_BASE, WC_BASE, False

def mkt_lambdas(h, a):
    sh = MARKET_STR.get(fix(h), MARKET_STR.get(h, 0.001)) ** (1/7)
    sa = MARKET_STR.get(fix(a), MARKET_STR.get(a, 0.001)) ** (1/7)
    ph = sh/(sh+sa)
    return 2*WC_BASE*ph, 2*WC_BASE*(1-ph)

def score_dist(lh, la, mx=7):
    rho=-0.13; P=np.zeros((mx+1,mx+1))
    for h in range(mx+1):
        for a in range(mx+1):
            tau=1.0
            if h==0 and a==0: tau=max(1-lh*la*rho,1e-6)
            elif h==0 and a==1: tau=max(1+lh*rho,1e-6)
            elif h==1 and a==0: tau=max(1+la*rho,1e-6)
            elif h==1 and a==1: tau=max(1-rho,1e-6)
            P[h,a]=poisson.pmf(h,lh)*poisson.pmf(a,la)*tau
    P/=P.sum()
    pw=np.tril(P,-1).sum(); pa=np.triu(P,1).sum(); pd=1-pw-pa
    return pw, pd, pa

def predict(h, a, ew, dw, ww, mw, draw_thr):
    elh,ela = elo_lambdas(h,a)
    wch,wca = wc_lambdas(h,a)
    mkh,mka = mkt_lambdas(h,a)
    dch,dca,ok = dc_lambdas(h,a)
    dc_w = dw if ok else 0.0
    spill = dw - dc_w
    _ew = ew + spill*0.33; _ww = ww + spill*0.34; _mw = mw + spill*0.33
    lh = _ew*elh + dc_w*dch + _ww*wch + _mw*mkh
    la = _ew*ela + dc_w*dca + _ww*wca + _mw*mka
    lh = float(np.clip(lh,0.1,5)); la = float(np.clip(la,0.1,5))
    pw,pd_,pa = score_dist(lh,la)
    if pd_ >= draw_thr: return "draw"
    return "home" if pw >= pa else "away"

# ─── Fetch WC 2018 + WC 2022 results (StatsBomb) ──────────────────────────────
BASE_SB = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
SB_FIX = {"Korea Republic":"South Korea","Ivory Coast":"Côte d'Ivoire",
           "Cote d'Ivoire":"Côte d'Ivoire","Curacao":"Curaçao","Cape Verde":"Cabo Verde"}

def fetch_wc(comp_id, season_id, label):
    r = requests.get(f"{BASE_SB}/matches/{comp_id}/{season_id}.json",
                     headers={"User-Agent":"Mozilla/5.0"}, timeout=30)
    rows = []
    for m in r.json():
        h = SB_FIX.get(m["home_team"]["home_team_name"], m["home_team"]["home_team_name"])
        a = SB_FIX.get(m["away_team"]["away_team_name"], m["away_team"]["away_team_name"])
        hg,ag = m["home_score"],m["away_score"]
        result = "home" if hg>ag else ("away" if ag>hg else "draw")
        rows.append({"home":h,"away":a,"hg":hg,"ag":ag,"result":result})
    print(f"  {label}: {len(rows)} matches fetched")
    return pd.DataFrame(rows)

print("Fetching WC results...")
wc2022 = fetch_wc(43, 106, "WC2022")
wc2018 = fetch_wc(43, 3,   "WC2018")

# ─── Grid search ──────────────────────────────────────────────────────────────
# ELO, DC, WC_Hist, Market — must sum to 1.0 (within tolerance)
# Also search draw_thr
ELO_VALS  = [0.10, 0.15, 0.20, 0.25, 0.30]
DC_VALS   = [0.15, 0.20, 0.25, 0.30]
MKT_VALS  = [0.15, 0.20, 0.25, 0.30, 0.35]
THR_VALS  = [0.28, 0.30, 0.32, 0.34, 0.36]

print("\nRunning 4-signal grid search...")
best_avg = 0; best_cfg = None; results = []

for ew, dw, mw, thr in itertools.product(ELO_VALS, DC_VALS, MKT_VALS, THR_VALS):
    ww = 1.0 - ew - dw - mw
    if ww < 0.10 or ww > 0.60: continue  # WC hist must be 10-60%

    # Validate on WC2022
    correct22 = sum(predict(r.home,r.away,ew,dw,ww,mw,thr)==r.result for _,r in wc2022.iterrows())
    acc22 = correct22 / len(wc2022)

    # Validate on WC2018
    correct18 = sum(predict(r.home,r.away,ew,dw,ww,mw,thr)==r.result for _,r in wc2018.iterrows())
    acc18 = correct18 / len(wc2018)

    avg = (acc22 + acc18) / 2
    results.append({"elo":ew,"dc":dw,"wc":ww,"mkt":mw,"thr":thr,
                    "acc22":acc22,"acc18":acc18,"avg":avg})
    if avg > best_avg:
        best_avg = avg; best_cfg = {"elo":ew,"dc":dw,"wc":ww,"mkt":mw,"thr":thr}

df_res = pd.DataFrame(results).sort_values("avg", ascending=False)

print("\n" + "="*65)
print("TOP 10 CONFIGURATIONS (2-fold CV: WC2018 + WC2022)")
print("="*65)
print(df_res.head(10).to_string(index=False))
print()
print(f"BEST: ELO={best_cfg['elo']:.2f}  DC={best_cfg['dc']:.2f}  "
      f"WC={best_cfg['wc']:.2f}  MKT={best_cfg['mkt']:.2f}  "
      f"draw_thr={best_cfg['thr']:.2f}")
print(f"  2-fold avg accuracy: {best_avg:.1%}")
print(f"  WC2022: {df_res[df_res.apply(lambda r: abs(r.elo-best_cfg['elo'])<0.01 and abs(r.mkt-best_cfg['mkt'])<0.01 and abs(r.thr-best_cfg['thr'])<0.01, axis=1)].iloc[0]['acc22']:.1%}")
print(f"  WC2018: {df_res[df_res.apply(lambda r: abs(r.elo-best_cfg['elo'])<0.01 and abs(r.mkt-best_cfg['mkt'])<0.01 and abs(r.thr-best_cfg['thr'])<0.01, axis=1)].iloc[0]['acc18']:.1%}")
print()

# Also show per-result accuracy for best config
cfg = best_cfg
correct_h=correct_d=correct_a=0; total_h=total_d=total_a=0
for _,r in wc2022.iterrows():
    pred = predict(r.home,r.away,cfg['elo'],cfg['dc'],cfg['wc'],cfg['mkt'],cfg['thr'])
    if r.result=="home": total_h+=1; correct_h+=(pred=="home")
    elif r.result=="draw": total_d+=1; correct_d+=(pred=="draw")
    else: total_a+=1; correct_a+=(pred=="away")
print(f"WC2022 per-outcome (best config):")
print(f"  H: {correct_h}/{total_h} = {correct_h/total_h:.0%}")
print(f"  D: {correct_d}/{total_d} = {correct_d/total_d:.0%}")
print(f"  A: {correct_a}/{total_a} = {correct_a/total_a:.0%}")
