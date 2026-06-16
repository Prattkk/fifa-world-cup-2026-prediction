"""Update fifa2026_prediction.ipynb to use 4-signal model."""
import json

nb = json.load(open('notebooks/fifa2026_prediction.ipynb'))

# ── Cell 0: title markdown ────────────────────────────────────────────────────
nb['cells'][0]['source'] = [
    "# FIFA World Cup 2026 Prediction\n",
    "\n",
    "**Model:** 4-Signal Blend (ELO 13% + Dixon-Coles 27% + WC Historical 33% + Market Odds 27%)  \n",
    "**Data:** StatsBomb open data (WC 2018/2022, Euro 2020/2024, Copa 2024) + World Football ELO + WC 2026 Tournament Futures  \n",
    "**Calibration:** WC base rate = 1.268 goals/team/match (1998-2022) | Draw threshold = 0.32  \n",
    "**Author:** Prateek Verma"
]

# ── Cell 11: section header ───────────────────────────────────────────────────
nb['cells'][11]['source'] = ["## 4-Signal Prediction Functions"]

# ── Cell 12: prediction functions ─────────────────────────────────────────────
cell12 = """\
# 4-signal blend weights (tuned via 2-fold CV on WC2018 + WC2022 hold-outs)
ELO_W  = 0.13   # World Football ELO
DC_W   = 0.27   # Dixon-Coles (2018-2024 form)
WC_W   = 0.33   # WC historical (tournament-specific)
MKT_W  = 0.27   # Market odds (WC 2026 tournament futures, Bradley-Terry)
DRAW_THR = 0.32 # Predict draw when P(draw) >= threshold (tuned 2-fold CV)

# WC 2026 tournament winner odds (decimal, Bet365/Betfair May 2026) -> Bradley-Terry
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
    "Cabo Verde":1001.00,"Jordan":1001.00,"Curacao":1001.00,"Uzbekistan":1001.00,
    "Qatar":1001.00,
    "UEFA Playoff A":201.00,"UEFA Playoff B":251.00,"UEFA Playoff C":301.00,
    "UEFA Playoff D":251.00,"FIFA Playoff 1":751.00,"FIFA Playoff 2":501.00,
}
# Also map unicode variant
WINNER_FUTURES["Cura\\u00e7ao"] = WINNER_FUTURES["Curacao"]
_raw_mkt   = {t: 1.0/o for t,o in WINNER_FUTURES.items()}
_mkt_total = sum(_raw_mkt.values())
MARKET_STR = {t: v/_mkt_total for t,v in _raw_mkt.items()}  # margin-removed

def elo_lambdas(elo_h, elo_a):
    p_h = 1 / (1 + 10**(-(elo_h - elo_a)/400))
    return 2*WC_BASE_GOALS*p_h, 2*WC_BASE_GOALS*(1-p_h)

def wc_lambdas(home, away):
    lh = WC_BASE_GOALS * get_wc(home,"attack") * get_wc(away,"defense")
    la = WC_BASE_GOALS * get_wc(away,"attack") * get_wc(home,"defense")
    return lh, la

def dc_lambdas(home, away):
    hi = team_idx.get(resolve(home),-1); ai = team_idx.get(resolve(away),-1)
    if hi>=0 and ai>=0: return np.exp(MU+ATT[hi]-DFS[ai]), np.exp(MU+ATT[ai]-DFS[hi]), True
    elif hi>=0:         return np.exp(MU+ATT[hi]), np.exp(MU-DFS[hi]), False
    elif ai>=0:         return np.exp(MU-DFS[ai]), np.exp(MU+ATT[ai]), False
    return WC_BASE_GOALS, WC_BASE_GOALS, False

def market_lambdas(home, away):
    s_h = MARKET_STR.get(resolve(home), MARKET_STR.get(home, 0.001)) ** (1/7)
    s_a = MARKET_STR.get(resolve(away), MARKET_STR.get(away, 0.001)) ** (1/7)
    p_h = s_h / (s_h + s_a)
    return 2*WC_BASE_GOALS*p_h, 2*WC_BASE_GOALS*(1-p_h)

def predict_lambdas(home, away):
    elh, ela     = elo_lambdas(get_elo(home), get_elo(away))
    wch, wca     = wc_lambdas(home, away)
    mkh, mka     = market_lambdas(home, away)
    dch, dca, ok = dc_lambdas(home, away)
    dc_w  = DC_W if ok else 0.0
    spill = DC_W - dc_w
    ew = ELO_W + spill * 0.25
    ww = WC_W  + spill * 0.40
    mw = MKT_W + spill * 0.35
    lh = ew*elh + dc_w*dch + ww*wch + mw*mkh
    la = ew*ela + dc_w*dca + ww*wca + mw*mka
    if resolve(home) in HOST_NATIONS: lh*=1.06; la*=0.95
    if resolve(away) in HOST_NATIONS: la*=1.06; lh*=0.95
    return float(np.clip(lh,0.1,5.0)), float(np.clip(la,0.1,5.0))

def score_dist(lh, la, mx=8):
    rho=-0.13; P=np.zeros((mx+1,mx+1))
    for h in range(mx+1):
        for a in range(mx+1):
            tau=1.0
            if h==0 and a==0: tau=max(1-lh*la*rho,1e-6)
            elif h==0 and a==1: tau=max(1+lh*rho,1e-6)
            elif h==1 and a==0: tau=max(1+la*rho,1e-6)
            elif h==1 and a==1: tau=max(1-rho,1e-6)
            P[h,a]=poisson.pmf(h,lh)*poisson.pmf(a,la)*tau
    return P/P.sum()

def win_probs(lh, la):
    P=score_dist(lh,la)
    pw=sum(P[h,a] for h in range(9) for a in range(9) if h>a)
    pa=sum(P[h,a] for h in range(9) for a in range(9) if a>h)
    return pw, 1-pw-pa, pa

def predict_group_score(home, away):
    lh,la = predict_lambdas(home,away)
    return round(lh), round(la), lh, la

def predict_knockout_score(home, away):
    lh,la = predict_lambdas(home,away)
    diff = abs(lh-la)
    if diff<0.10 and lh>0.7 and la>0.7: return 1,1,lh,la  # toss-up -> 1-1 -> pens
    h,a = int(lh),int(la)   # floor = Poisson mode
    if h==0 and a==0:
        if lh>=la: h=1
        else:      a=1
    return h,a,lh,la

def get_corners_cards(home, away):
    ta = team_avgs.set_index("team") if len(team_avgs)>0 else pd.DataFrame()
    def st(team,col,default):
        t=resolve(team)
        return ta.loc[t,col] if (len(ta)>0 and t in ta.index) else default
    hc=st(home,"avg_corners",G_CORNERS); ac=st(away,"avg_corners",G_CORNERS)
    hy=st(home,"avg_yellow", G_YELLOW);  ay=st(away,"avg_yellow", G_YELLOW)
    hr=st(home,"avg_red",    G_RED);     ar=st(away,"avg_red",    G_RED)
    r=(get_elo(home)/get_elo(away))**0.12
    return {"c_h":max(round(hc*r),0),"c_a":max(round(ac/r),0),
            "y_h":max(round(hy),0),  "y_a":max(round(ay),0),
            "r_h":max(round(hr),0),  "r_a":max(round(ar),0)}

print("All prediction functions ready.")
print(f"Blend: ELO {int(ELO_W*100)}% + DC {int(DC_W*100)}% + WC Historical {int(WC_W*100)}% + Market {int(MKT_W*100)}% | Draw thr={DRAW_THR}")
"""
nb['cells'][12]['source'] = [cell12]

# ── Cell 14: group stage loop with DRAW_THR ───────────────────────────────────
cell14 = """\
group_predictions = group_fixtures.copy()
ph,pa_,pc,py,pr,pch,pca,pyh,pya,prh,pra,wt,phw,pdraw,paw=[],[],[],[],[],[],[],[],[],[],[],[],[],[],[]

for _,row in group_fixtures.iterrows():
    h,a = str(row["home_team"]),str(row["away_team"])
    hg,ag,lh,la = predict_group_score(h,a)
    cc=get_corners_cards(h,a); pw,pd__,pa__=win_probs(lh,la)
    # Determine result via draw threshold (DRAW_THR=0.32), ensure score consistency
    if pd__ >= DRAW_THR:
        w = "draw"
        s = min(hg, ag); hg = ag = s   # ensure score is a draw
    elif pw >= pa__:
        w = "home"
        if hg <= ag: hg = ag + 1       # ensure home > away
    else:
        w = "away"
        if ag <= hg: ag = hg + 1       # ensure away > home
    ph.append(hg); pa_.append(ag)
    pc.append(cc["c_h"]+cc["c_a"]); py.append(cc["y_h"]+cc["y_a"]); pr.append(cc["r_h"]+cc["r_a"])
    pch.append(cc["c_h"]); pca.append(cc["c_a"])
    pyh.append(cc["y_h"]); pya.append(cc["y_a"])
    prh.append(cc["r_h"]); pra.append(cc["r_a"])
    phw.append(round(pw,4)); pdraw.append(round(pd__,4)); paw.append(round(pa__,4))
    wt.append(w)

group_predictions["predicted_home_score"]  = ph
group_predictions["predicted_away_score"]  = pa_
group_predictions["predicted_corners"]     = pc
group_predictions["predicted_yellow_cards"]= py
group_predictions["predicted_red_cards"]   = pr
group_predictions["predicted_corners_home"]= pch
group_predictions["predicted_corners_away"]= pca
group_predictions["predicted_yellow_home"] = pyh
group_predictions["predicted_yellow_away"] = pya
group_predictions["predicted_red_home"]    = prh
group_predictions["predicted_red_away"]    = pra
group_predictions["winning_team"]          = wt
group_predictions["p_home_win"]            = phw
group_predictions["p_draw"]               = pdraw
group_predictions["p_away_win"]           = paw

print(f"Group predictions: {len(group_predictions)}")
group_predictions[["match_id","group","home_team","away_team",
    "predicted_home_score","predicted_away_score",
    "predicted_corners","predicted_yellow_cards","predicted_red_cards",
    "winning_team"]]
"""
nb['cells'][14]['source'] = [cell14]

# ── Cell 20: summary ──────────────────────────────────────────────────────────
cell20 = """\
fi=ko_predictions[ko_predictions["match_id"]==104].iloc[0]
tp=ko_predictions[ko_predictions["match_id"]==103].iloc[0]
champion=fi["predicted_winner"]
finalist=fi["away_team"] if champion==fi["home_team"] else fi["home_team"]
third=tp["predicted_winner"]
sf_rows=ko_predictions[ko_predictions["match_id"].isin([101,102])]
semis=set()
for _,r in sf_rows.iterrows():
    semis.add(str(r["home_team"])); semis.add(str(r["away_team"]))

print("="*55)
print("TOURNAMENT PREDICTION SUMMARY")
print("="*55)
print(f"  Champion:      {champion}")
print(f"  Runner-up:     {finalist}")
print(f"  Third place:   {third}")
print(f"  Semifinalists: {', '.join(semis)}")
print(f"\\nModel: ELO {int(ELO_W*100)}% + DC {int(DC_W*100)}% + WC Historical {int(WC_W*100)}% + Market {int(MKT_W*100)}%")
print(f"  ELO (13%):           World Football ELO ratings, eloratings.net May 2026")
print(f"  Dixon-Coles (27%):   MLE Poisson, rho=-0.13, competitive intl matches 2018-2026")
print(f"  WC Historical (33%): 1986-2022 WC data, recency-weighted half-life=16yr")
print(f"  Market Odds (27%):   WC 2026 tournament futures, Bradley-Terry model")
print(f"  Draw threshold:      {DRAW_THR} (P(draw) >= {DRAW_THR} -> predict draw)")
print(f"  WC base rate: {WC_BASE_GOALS} goals/team/match")

# Validation
assert len(group_predictions)==72, f"Expected 72, got {len(group_predictions)}"
assert len(ko_predictions)==32,    f"Expected 32, got {len(ko_predictions)}"
assert group_predictions["predicted_home_score"].notna().all()
assert ko_predictions["predicted_winner"].notna().all()
print(f"\\nAll 104 predictions validated. Ready to publish!")

# Show final bracket
print("\\nFull Knockout Bracket:")
for _,r in ko_predictions.iterrows():
    pen_str=" (PEN)" if r["penalties"] else ""
    print(f"  [{r['match_id']:3d}|x{r['multiplier']}] {str(r['home_team'])[:22]:22s} vs {str(r['away_team'])[:22]:22s}  ->  {str(r['predicted_winner'])[:22]:22s}  {r['predicted_home_score']}-{r['predicted_away_score']}{pen_str}")
"""
nb['cells'][20]['source'] = [cell20]

json.dump(nb, open('notebooks/fifa2026_prediction.ipynb', 'w'), indent=1)
print(f"Notebook updated: {len(nb['cells'])} cells")
print("Key changes:")
print("  Cell 0:  Title -> 4-signal")
print("  Cell 11: Section header -> 4-signal")
print("  Cell 12: Added WINNER_FUTURES, MARKET_STR, market_lambdas, updated predict_lambdas, weights")
print("  Cell 14: Group stage uses DRAW_THR=0.32")
print("  Cell 20: Summary updated")
