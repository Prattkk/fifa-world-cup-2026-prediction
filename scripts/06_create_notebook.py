"""
Convert the submission Python script into a Jupyter notebook.
The notebook content is self-contained and ready for DataCamp.
"""

import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell
from pathlib import Path

nb = new_notebook()

# ─── CELL 0: Background + setup ──────────────────────────────────────────────
cells = []

cells.append(new_markdown_cell("""# FIFA World Cup 2026 Prediction

**Model:** Dixon-Coles Poisson + ELO blend
**Data:** StatsBomb open data (WC 2018/2022, Euro 2020/2024, Copa America 2024) + World Football ELO ratings
**Author:** Prateek Verma
"""))

cells.append(new_code_cell("""import pandas as pd
import numpy as np
from scipy.stats import poisson
from scipy.optimize import minimize
import requests
import re
import warnings
warnings.filterwarnings("ignore")

# Load fixture data
group_fixtures = pd.read_csv("/data/group_fixtures.csv")
knockout_slots  = pd.read_csv("/data/knockout_slots.csv")

print(f"Group fixtures: {len(group_fixtures)}")
print(f"Knockout slots: {len(knockout_slots)}")
group_fixtures.head()
"""))

# ─── CELL 1: ELO ratings ─────────────────────────────────────────────────────
cells.append(new_markdown_cell("## World Football ELO Ratings (May 2026)"))

cells.append(new_code_cell("""# World Football ELO ratings sourced from eloratings.net
ELO_RATINGS = {
    "Spain": 2165, "Argentina": 2113, "France": 2081, "England": 2020,
    "Brazil": 1984, "Portugal": 1984, "Colombia": 1975, "Netherlands": 1961,
    "Ecuador": 1933, "Croatia": 1930, "Germany": 1923, "Norway": 1912,
    "Japan": 1904, "Uruguay": 1892, "Switzerland": 1889, "Senegal": 1878,
    "Belgium": 1867, "Mexico": 1858, "Paraguay": 1833, "Austria": 1827,
    "Morocco": 1821, "Canada": 1784, "Australia": 1783, "Scotland": 1767,
    "Iran": 1760, "South Korea": 1752, "Algeria": 1743, "Panama": 1737,
    "Uzbekistan": 1727, "United States": 1721, "Jordan": 1690,
    "Egypt": 1689, "Côte d'Ivoire": 1676, "Tunisia": 1636,
    "New Zealand": 1585, "Saudi Arabia": 1568, "Cabo Verde": 1549,
    "Haiti": 1532, "South Africa": 1524, "Ghana": 1505,
    "Curaçao": 1436, "Qatar": 1425,
    # Playoff teams (estimated based on likely qualifiers)
    "UEFA Playoff A": 1810, "UEFA Playoff B": 1780,
    "UEFA Playoff C": 1760, "UEFA Playoff D": 1790,
    "FIFA Playoff 1": 1640, "FIFA Playoff 2": 1720,
}

TEAM_NAME_MAP = {
    "USA": "United States",
    "Côte d\\'Ivoire": "Côte d\\'Ivoire",
    "Curaçao": "Curaçao",
}

HOST_NATIONS = {"Mexico", "United States", "USA", "Canada"}

def get_elo(team):
    name = TEAM_NAME_MAP.get(team, team)
    return ELO_RATINGS.get(name, 1700)

def resolve_name(team):
    return TEAM_NAME_MAP.get(team, team)

# Display ELO rankings for WC 2026 teams
elo_df = pd.DataFrame([(k, v) for k,v in ELO_RATINGS.items() if not k.startswith(("UEFA","FIFA"))],
                       columns=["Team","ELO"]).sort_values("ELO", ascending=False)
print(elo_df.to_string(index=False))
"""))

# ─── CELL 2: Fetch historical data + train DC model ──────────────────────────
cells.append(new_markdown_cell("## Historical Match Data + Dixon-Coles Model"))

cells.append(new_code_cell("""# Fetch StatsBomb open data
BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
TARGETS = [
    (43, 3,   "WC_2018"),
    (43, 106, "WC_2022"),
    (55, 43,  "Euro_2020"),
    (55, 282, "Euro_2024"),
    (223, 282, "Copa_2024"),
]
SB_NAME_FIX = {
    "Korea Republic": "South Korea", "Ivory Coast": "Côte d\\'Ivoire",
    "Cote d\\'Ivoire": "Côte d\\'Ivoire", "Curacao": "Curaçao",
    "Cape Verde": "Cabo Verde",
}

all_matches = []
for comp_id, season_id, label in TARGETS:
    try:
        r = requests.get(f"{BASE}/matches/{comp_id}/{season_id}.json",
                        headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
        if r.status_code == 200:
            for m in r.json():
                home = SB_NAME_FIX.get(m["home_team"]["home_team_name"], m["home_team"]["home_team_name"])
                away = SB_NAME_FIX.get(m["away_team"]["away_team_name"], m["away_team"]["away_team_name"])
                all_matches.append({"tournament":label, "date":m["match_date"],
                    "home_team":home, "away_team":away,
                    "home_goals":m["home_score"], "away_goals":m["away_score"]})
            print(f"  {label}: {len([m for m in r.json()])} matches")
    except Exception as e:
        print(f"  {label}: {e}")

df_train = pd.DataFrame(all_matches)
df_train["date"] = pd.to_datetime(df_train["date"])
df_train = df_train.dropna(subset=["home_goals","away_goals"])
df_train["home_goals"] = df_train["home_goals"].astype(int)
df_train["away_goals"] = df_train["away_goals"].astype(int)
days_ago = (pd.Timestamp("2026-05-23") - df_train["date"]).dt.days
df_train["weight"] = np.exp(-days_ago / 365)  # recency weighting

print(f"\\nTotal: {len(df_train)} matches | {df_train.date.min().date()} - {df_train.date.max().date()}")
"""))

cells.append(new_code_cell("""# Train Dixon-Coles Poisson model
all_teams = sorted(set(df_train["home_team"].tolist() + df_train["away_team"].tolist()))
team_idx = {t: i for i, t in enumerate(all_teams)}
N = len(all_teams)

def neg_ll(params, df, tidx, n, reg=0.02):
    att = np.zeros(n); att[1:] = params[:n-1]
    dfs = np.zeros(n); dfs[1:] = params[n-1:2*(n-1)]
    mu_ = params[2*(n-1)]
    ll = 0.0; rho = -0.13
    for _, row in df.iterrows():
        hi = tidx.get(row["home_team"],-1); ai = tidx.get(row["away_team"],-1)
        if hi<0 or ai<0: continue
        hg,ag = int(row["home_goals"]),int(row["away_goals"])
        w = row["weight"]
        lh = np.exp(mu_+att[hi]-dfs[ai]); la = np.exp(mu_+att[ai]-dfs[hi])
        tau = 1.0
        if hg==0 and ag==0: tau=max(1-lh*la*rho,1e-6)
        elif hg==0 and ag==1: tau=max(1+lh*rho,1e-6)
        elif hg==1 and ag==0: tau=max(1+la*rho,1e-6)
        elif hg==1 and ag==1: tau=max(1-rho,1e-6)
        ll += w*(poisson.logpmf(hg,lh)+poisson.logpmf(ag,la)+np.log(tau))
    ll -= reg*np.sum(params[:2*(n-1)]**2)
    return -ll

x0 = np.zeros(2*(N-1)+1); x0[-1] = np.log(1.2)
print("Optimizing Dixon-Coles parameters...")
res = minimize(neg_ll, x0, args=(df_train,team_idx,N,0.02),
               method="L-BFGS-B", options={"maxiter":1000})
opt = res.x
ATT = np.zeros(N); ATT[1:] = opt[:N-1]
DFS = np.zeros(N); DFS[1:] = opt[N-1:2*(N-1)]
MU  = opt[2*(N-1)]
print(f"✓ Optimization: {'SUCCESS' if res.success else 'FAILED'} | base rate: {np.exp(MU):.2f} goals/team/match")
"""))

# ─── CELL 3: WC event data for corners/cards ─────────────────────────────────
cells.append(new_markdown_cell("## Corners & Cards Model (StatsBomb Event Data)"))

cells.append(new_code_cell("""# Fetch WC 2018 + 2022 event data for corners and cards
import time

event_stats = []
for comp_id, season_id, label in [(43, 106, "WC_2022"), (43, 3, "WC_2018")]:
    try:
        r = requests.get(f"{BASE}/matches/{comp_id}/{season_id}.json",
                        headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
        matches = r.json() if r.status_code==200 else []
        print(f"{label}: fetching events for {len(matches)} matches...")
        for m in matches:
            mid = m["match_id"]
            home = SB_NAME_FIX.get(m["home_team"]["home_team_name"], m["home_team"]["home_team_name"])
            away = SB_NAME_FIX.get(m["away_team"]["away_team_name"], m["away_team"]["away_team_name"])
            try:
                er = requests.get(f"{BASE}/events/{mid}.json",
                                  headers={"User-Agent":"Mozilla/5.0"}, timeout=30)
                if er.status_code!=200: continue
                hc=ac=hy=ay=hr=ar=0
                for ev in er.json():
                    t = ev.get("team",{}).get("name","")
                    etype = ev.get("type",{}).get("name","")
                    if etype=="Pass":
                        pt = ev.get("pass",{}).get("type",{})
                        if isinstance(pt,dict) and pt.get("name")=="Corner":
                            if t==home: hc+=1
                            else: ac+=1
                    elif etype in ["Bad Behaviour","Foul Committed"]:
                        src = ev.get("bad_behaviour",ev.get("foul_committed",{}))
                        card = src.get("card",{}) if isinstance(src,dict) else {}
                        if isinstance(card,dict):
                            ct=card.get("name","")
                            if "Yellow" in ct:
                                if t==home: hy+=1
                                else: ay+=1
                            elif "Red" in ct:
                                if t==home: hr+=1
                                else: ar+=1
                event_stats.append({"home_team":home,"away_team":away,
                    "home_corners":hc,"away_corners":ac,
                    "home_yellow":hy,"away_yellow":ay,
                    "home_red":hr,"away_red":ar})
            except: pass
    except: pass

df_ev = pd.DataFrame(event_stats)
print(f"\\n✓ Event data: {len(df_ev)} matches")
if len(df_ev) > 0:
    # Per-team averages
    recs = []
    for _,r in df_ev.iterrows():
        for s,o in [("home","away"),("away","home")]:
            recs.append({"team":r[f"{s}_team"],
                "corners":r[f"{s}_corners"],"yellow":r[f"{s}_yellow"],"red":r[f"{s}_red"]})
    team_avgs = pd.DataFrame(recs).groupby("team").agg(
        matches=("corners","count"),avg_corners=("corners","mean"),
        avg_yellow=("yellow","mean"),avg_red=("red","mean")).reset_index()
    G_CORNERS = (df_ev["home_corners"]+df_ev["away_corners"]).mean()/2
    G_YELLOW  = (df_ev["home_yellow"]+df_ev["away_yellow"]).mean()/2
    G_RED     = (df_ev["home_red"]+df_ev["away_red"]).mean()/2
else:
    team_avgs = pd.DataFrame(columns=["team","matches","avg_corners","avg_yellow","avg_red"])
    G_CORNERS, G_YELLOW, G_RED = 4.5, 1.7, 0.012

print(f"Global averages per team/match: corners={G_CORNERS:.1f}, yellow={G_YELLOW:.1f}, red={G_RED:.3f}")
"""))

# ─── CELL 4: Core prediction functions ───────────────────────────────────────
cells.append(new_markdown_cell("## Prediction Functions"))

cells.append(new_code_cell("""def elo_lambdas(elo_h, elo_a, base):
    total = 2*base
    p_h = 1/(1+10**(-(elo_h-elo_a)/400))
    return total*p_h, total*(1-p_h)

def predict_lambdas(home, away, blend=0.4):
    elo_h=get_elo(home); elo_a=get_elo(away)
    base = max(np.exp(MU), 0.9)
    elh,ela = elo_lambdas(elo_h,elo_a,base)
    hi=team_idx.get(resolve_name(home),-1); ai=team_idx.get(resolve_name(away),-1)
    if hi>=0 and ai>=0:
        dlh=np.exp(MU+ATT[hi]-DFS[ai]); dla=np.exp(MU+ATT[ai]-DFS[hi]); w=blend
    else:
        dlh,dla=elh,ela; w=0.0
    lh=w*dlh+(1-w)*elh; la=w*dla+(1-w)*ela
    if home in HOST_NATIONS: lh*=1.06; la*=0.95
    if away in HOST_NATIONS: la*=1.06; lh*=0.95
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

def predict_group_score(h, a):
    lh,la=predict_lambdas(h,a)
    return round(lh), round(la), lh, la

def predict_knockout_score(h, a):
    lh,la=predict_lambdas(h,a); diff=abs(lh-la)
    if diff<0.10 and lh>0.7 and la>0.7: hg,ag=1,1
    else:
        hg,ag=int(lh),int(la)
        if hg==0 and ag==0:
            if lh>=la: hg=1
            else: ag=1
    return hg, ag, lh, la

def get_corners_cards(h, a):
    ta=team_avgs.set_index("team") if len(team_avgs)>0 else pd.DataFrame()
    def st(team,col,default):
        t=resolve_name(team)
        return ta.loc[t,col] if (len(ta)>0 and t in ta.index) else default
    hc=st(h,"avg_corners",G_CORNERS); ac=st(a,"avg_corners",G_CORNERS)
    hy=st(h,"avg_yellow",G_YELLOW);   ay=st(a,"avg_yellow",G_YELLOW)
    hr=st(h,"avg_red",G_RED);         ar=st(a,"avg_red",G_RED)
    r=(get_elo(h)/get_elo(a))**0.12
    return {"c_h":max(round(hc*r),0),"c_a":max(round(ac/r),0),
            "y_h":max(round(hy),0),"y_a":max(round(ay),0),
            "r_h":max(round(hr),0),"r_a":max(round(ar),0)}

def win_probs(lh, la):
    P=score_dist(lh,la)
    pw=sum(P[h,a] for h in range(9) for a in range(9) if h>a)
    pa=sum(P[h,a] for h in range(9) for a in range(9) if a>h)
    return pw, 1-pw-pa, pa

print("✓ Prediction functions ready")
"""))

# ─── CELL 5: Group stage predictions ─────────────────────────────────────────
cells.append(new_markdown_cell("## Group Stage Predictions"))

cells.append(new_code_cell("""group_predictions = group_fixtures.copy()

ph_score,pa_score=[],[]
p_corners,p_yellow,p_red=[],[],[]
p_ch,p_ca,p_yh,p_ya,p_rh,p_ra=[],[],[],[],[],[]
winning_team,p_hw,p_d,p_aw=[],[],[],[]

for _,row in group_fixtures.iterrows():
    h,a = str(row["home_team"]),str(row["away_team"])
    hg,ag,lh,la = predict_group_score(h,a)
    cc = get_corners_cards(h,a)
    pw,pd_,pa_ = win_probs(lh,la)

    ph_score.append(hg); pa_score.append(ag)
    p_corners.append(cc["c_h"]+cc["c_a"])
    p_yellow.append(cc["y_h"]+cc["y_a"])
    p_red.append(cc["r_h"]+cc["r_a"])
    p_ch.append(cc["c_h"]); p_ca.append(cc["c_a"])
    p_yh.append(cc["y_h"]); p_ya.append(cc["y_a"])
    p_rh.append(cc["r_h"]); p_ra.append(cc["r_a"])
    p_hw.append(round(pw,4)); p_d.append(round(pd_,4)); p_aw.append(round(pa_,4))

    if hg>ag: wt="home"
    elif ag>hg: wt="away"
    else: wt="draw" if pd_>0.15 else ("home" if pw>pa_ else "away")
    winning_team.append(wt)

group_predictions["predicted_home_score"] = ph_score
group_predictions["predicted_away_score"] = pa_score
group_predictions["predicted_corners"]    = p_corners
group_predictions["predicted_yellow_cards"] = p_yellow
group_predictions["predicted_red_cards"] = p_red
group_predictions["predicted_corners_home"] = p_ch
group_predictions["predicted_corners_away"] = p_ca
group_predictions["predicted_yellow_home"] = p_yh
group_predictions["predicted_yellow_away"] = p_ya
group_predictions["predicted_red_home"] = p_rh
group_predictions["predicted_red_away"] = p_ra
group_predictions["winning_team"] = winning_team
group_predictions["p_home_win"] = p_hw
group_predictions["p_draw"]     = p_d
group_predictions["p_away_win"] = p_aw

print(f"✓ {len(group_predictions)} group predictions")
group_predictions[["match_id","group","home_team","away_team",
    "predicted_home_score","predicted_away_score",
    "predicted_corners","predicted_yellow_cards","predicted_red_cards","winning_team"]]
"""))

# ─── CELL 6: Group standings simulation ──────────────────────────────────────
cells.append(new_markdown_cell("## Group Standings Simulation"))

cells.append(new_code_cell("""def simulate_standings(fixtures, preds):
    standings = {}
    for grp in fixtures["group"].unique():
        gf=fixtures[fixtures["group"]==grp]; gp=preds[preds["group"]==grp]
        teams=[t for t in pd.unique(gf[["home_team","away_team"]].values.ravel())
               if not str(t).startswith(("UEFA Playoff","FIFA Playoff"))]
        pts={t:0 for t in teams}; gfor={t:0 for t in teams}
        gag={t:0 for t in teams}; gd={t:0 for t in teams}
        for _,r in gp.iterrows():
            h,a=str(r["home_team"]),str(r["away_team"])
            hg,ag=int(r["predicted_home_score"]),int(r["predicted_away_score"])
            for t,g,c in [(h,hg,ag),(a,ag,hg)]:
                if t in pts: gfor[t]+=g; gag[t]+=c; gd[t]+=g-c
            if hg>ag:
                if h in pts: pts[h]+=3
            elif ag>hg:
                if a in pts: pts[a]+=3
            else:
                if h in pts: pts[h]+=1
                if a in pts: pts[a]+=1
        table=sorted(teams,key=lambda t:(pts.get(t,0),gd.get(t,0),gfor.get(t,0)),reverse=True)
        standings[grp]={"teams":table,"pts":pts,"gd":gd,"gf":gfor}
    return standings

standings = simulate_standings(group_fixtures, group_predictions)

# Best 3rd place teams
all_3rd=[]
for grp,data in standings.items():
    if len(data["teams"])>=3:
        t=data["teams"][2]
        all_3rd.append({"team":t,"group":grp,"pts":data["pts"].get(t,0),
                        "gd":data["gd"].get(t,0),"gf":data["gf"].get(t,0)})
df_3rd=pd.DataFrame(all_3rd).sort_values(["pts","gd","gf"],ascending=False).reset_index(drop=True)
best_3rd=df_3rd.head(8)["team"].tolist()
best_3rd_groups=df_3rd.head(8)["group"].tolist()
used_3rd=set()

print("Group Standings:")
for grp,data in sorted(standings.items()):
    t=data["teams"]; p=data["pts"]
    print(f"  Group {grp}: {t[0]}({p.get(t[0],0)}) | {t[1] if len(t)>1 else '?'}({p.get(t[1],0) if len(t)>1 else 0}) | 3rd: {t[2] if len(t)>2 else '?'}")

print(f"\\nBest 8 third-place: {best_3rd}")
"""))

# ─── CELL 7: Knockout predictions ────────────────────────────────────────────
cells.append(new_markdown_cell("## Knockout Stage Predictions"))

cells.append(new_code_cell("""def resolve_slot(slot, standings, best_3rd, best_3rd_groups, used_3rd, ko_res):
    slot=str(slot)
    if slot.startswith("Winner Group "):
        grp=slot.split()[-1]; teams=standings.get(grp,{}).get("teams",[])
        return teams[0] if teams else slot
    elif slot.startswith("Runner-up Group "):
        grp=slot.split()[-1]; teams=standings.get(grp,{}).get("teams",[])
        return teams[1] if len(teams)>1 else slot
    elif slot.startswith("Best 3rd"):
        m=re.search(r'\\(Groups ([^)]+)\\)',slot)
        if m:
            cands=m.group(1).split("/")
            for t,g in zip(best_3rd,best_3rd_groups):
                if g in cands and t not in used_3rd: used_3rd.add(t); return t
        for t in best_3rd:
            if t not in used_3rd: used_3rd.add(t); return t
        return best_3rd[0] if best_3rd else slot
    elif slot.startswith("Winner Match "):
        mid=int(slot.split()[-1]); return ko_res.get(mid,{}).get("winner",slot)
    elif slot.startswith("Loser Match "):
        mid=int(slot.split()[-1]); res=ko_res.get(mid,{})
        w=res.get("winner",""); h=res.get("h",""); a=res.get("a","")
        return a if w==h else h
    return slot

ko_res={}; ko_predictions=knockout_slots.copy()
sh,sa,khs,kas,kc,ky,kr,kch,kca,kyh,kya,krh,kra,kw,kp,kph,kpa=[],[],[],[],[],[],[],[],[],[],[],[],[],[],[],[],[]

print("Knockout Predictions:\\n")
for _,row in knockout_slots.iterrows():
    mid=row["match_id"]; mult=row["multiplier"]; rnd=str(row["round"])
    home=resolve_slot(str(row["slot_home"]),standings,best_3rd,best_3rd_groups,used_3rd,ko_res)
    away=resolve_slot(str(row["slot_away"]),standings,best_3rd,best_3rd_groups,used_3rd,ko_res)
    hr_=resolve_name(str(home)); ar_=resolve_name(str(away))

    hg,ag,lh,la=predict_knockout_score(hr_,ar_)
    cc=get_corners_cards(hr_,ar_); pw,_,pa_=win_probs(lh,la)

    if hg>ag: winner=home; pens=False
    elif ag>hg: winner=away; pens=False
    else:
        winner=home if get_elo(hr_)>=get_elo(ar_) else away; pens=True

    ko_res[mid]={"h":home,"a":away,"winner":winner}
    sh.append(home); sa.append(away)
    khs.append(hg); kas.append(ag)
    kc.append(cc["c_h"]+cc["c_a"]); ky.append(cc["y_h"]+cc["y_a"]); kr.append(cc["r_h"]+cc["r_a"])
    kch.append(cc["c_h"]); kca.append(cc["c_a"])
    kyh.append(cc["y_h"]); kya.append(cc["y_a"])
    krh.append(cc["r_h"]); kra.append(cc["r_a"])
    kw.append(str(winner)); kp.append(pens); kph.append(round(pw,4)); kpa.append(round(pa_,4))
    print(f"  [{mid:3d}|×{mult}] {str(home)[:22]:22s} vs {str(away)[:22]:22s}  →  {str(winner)[:22]:22s}  {hg}-{ag}{'(PEN)' if pens else ''}")

ko_predictions["home_team_predicted"]=sh; ko_predictions["away_team_predicted"]=sa
ko_predictions["predicted_home_score"]=khs; ko_predictions["predicted_away_score"]=kas
ko_predictions["predicted_corners"]=kc; ko_predictions["predicted_yellow_cards"]=ky; ko_predictions["predicted_red_cards"]=kr
ko_predictions["predicted_corners_home"]=kch; ko_predictions["predicted_corners_away"]=kca
ko_predictions["predicted_yellow_home"]=kyh; ko_predictions["predicted_yellow_away"]=kya
ko_predictions["predicted_red_home"]=krh; ko_predictions["predicted_red_away"]=kra
ko_predictions["predicted_winner"]=kw; ko_predictions["penalties"]=kp
ko_predictions["p_home_win"]=kph; ko_predictions["p_away_win"]=kpa
"""))

# ─── CELL 8: Summary + Validation ────────────────────────────────────────────
cells.append(new_markdown_cell("## Summary & Validation"))

cells.append(new_code_cell("""# Summary
fi=ko_predictions[ko_predictions["match_id"]==104].iloc[0]
tp=ko_predictions[ko_predictions["match_id"]==103].iloc[0]
champion=fi["predicted_winner"]
finalist=fi["away_team_predicted"] if champion==fi["home_team_predicted"] else fi["home_team_predicted"]
third=tp["predicted_winner"]
sf_rows=ko_predictions[ko_predictions["match_id"].isin([101,102])]
semis=set()
for _,r in sf_rows.iterrows():
    semis.add(str(r["home_team_predicted"])); semis.add(str(r["away_team_predicted"]))

print("="*50)
print("TOURNAMENT PREDICTION SUMMARY")
print("="*50)
print(f"Champion:      {champion}")
print(f"Runner-up:     {finalist}")
print(f"Third place:   {third}")
print(f"Semifinalists: {', '.join(semis)}")

# Validation
assert len(group_predictions)==72
assert len(ko_predictions)==32
assert group_predictions["predicted_home_score"].notna().all()
assert group_predictions["predicted_away_score"].notna().all()
assert ko_predictions["predicted_winner"].notna().all()
print("\\n✓ All 72 group + 32 knockout predictions complete")
print("✓ No null values")
print("\\nReady to publish for DataCamp competition submission!")
"""))

cells.append(new_code_cell("""# Final output for DataCamp
print("GROUP PREDICTIONS:")
print(group_predictions[["match_id","group","home_team","away_team",
    "predicted_home_score","predicted_away_score",
    "predicted_corners","predicted_yellow_cards","predicted_red_cards",
    "winning_team"]].to_string(index=False))

print("\\nKNOCKOUT PREDICTIONS:")
print(ko_predictions[["match_id","round","home_team_predicted","away_team_predicted",
    "predicted_home_score","predicted_away_score",
    "predicted_corners","predicted_yellow_cards",
    "predicted_winner","penalties"]].to_string(index=False))
"""))

nb.cells = cells
nb.metadata["kernelspec"] = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3"
}

output_path = Path("notebooks/fifa2026_prediction.ipynb")
with open(output_path, "w") as f:
    nbformat.write(nb, f)

print(f"✓ Notebook saved: {output_path}")
print(f"  Cells: {len(nb.cells)}")
