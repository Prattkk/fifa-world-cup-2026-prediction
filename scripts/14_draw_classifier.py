"""
Draw classifier — WC 2026
==========================
Problem: Poisson model structurally under-predicts draws (P(draw) never highest).
Fix: train a lightweight logistic classifier on match features to output
     P(draw) correction factor, then use calibrated per-match threshold.

Training data: WC 2014 + 2018 + 2022 actual results (143 matches)
Features:
  - elo_diff_abs      : |ELO_home - ELO_away|   (close = more draws)
  - pd_model          : blended model P(draw)     (direct signal)
  - total_lambda      : lh + la                   (low scoring = more draws)
  - def_product       : def_idx[home] * def_idx[away]  (both defensive = more draws)
  - market_pd         : live odds P(draw) if available (bookmaker draw signal)

Output:
  - Logistic coefficients (hardcoded into submission script)
  - Calibrated threshold that gives ~23% draw rate (historical WC)
  - Per-match draw probability improvement over flat threshold
"""

import numpy as np
import pandas as pd
import requests
from pathlib import Path
from scipy.optimize import minimize
from scipy.stats import poisson
from scipy.special import expit   # sigmoid

RAW  = Path("data/raw")
FEAT = Path("data/features")
PROC = Path("data/processed")

# ─── ELO (for feature computation) ───────────────────────────────────────────
ELO = {
    "Spain":2165,"Argentina":2113,"France":2081,"England":2020,
    "Brazil":1984,"Portugal":1984,"Colombia":1975,"Netherlands":1961,
    "Ecuador":1933,"Croatia":1930,"Germany":1923,"Norway":1912,
    "Japan":1904,"Uruguay":1892,"Switzerland":1889,"Senegal":1878,
    "Belgium":1867,"Mexico":1858,"Paraguay":1833,"Austria":1827,
    "Morocco":1821,"Canada":1784,"Australia":1783,"Scotland":1767,
    "Iran":1760,"South Korea":1752,"Algeria":1743,"Panama":1737,
    "Uzbekistan":1727,"United States":1721,"Jordan":1690,
    "Egypt":1689,"Côte d'Ivoire":1676,"Tunisia":1636,
    "New Zealand":1585,"Saudi Arabia":1568,"Cabo Verde":1549,
    "Haiti":1532,"South Africa":1524,"Ghana":1505,
    "Curaçao":1436,"Qatar":1425,
    # historical WC teams no longer in 2026
    "Russia":1800,"Poland":1780,"Senegal":1878,"Serbia":1760,
    "Sweden":1780,"Denmark":1770,"Nigeria":1700,"Costa Rica":1680,
    "Peru":1700,"Iceland":1650,"Panama":1637,"Cameroon":1620,
    "Tunisia":1636,"Wales":1760,"USA":1721,"Czech Republic":1750,
}

WC_HIST = {
    "Brazil":           {"attack": 1.260, "defense": 0.757},
    "Netherlands":      {"attack": 1.199, "defense": 0.770},
    "France":           {"attack": 1.166, "defense": 0.790},
    "Germany":          {"attack": 1.302, "defense": 0.885},
    "Spain":            {"attack": 1.326, "defense": 0.941},
    "England":          {"attack": 1.117, "defense": 0.827},
    "Argentina":        {"attack": 1.222, "defense": 0.916},
    "Colombia":         {"attack": 1.101, "defense": 0.868},
    "Portugal":         {"attack": 1.203, "defense": 1.005},
    "Belgium":          {"attack": 0.994, "defense": 0.844},
    "Croatia":          {"attack": 1.072, "defense": 0.977},
    "Ecuador":          {"attack": 0.939, "defense": 0.911},
    "Uruguay":          {"attack": 0.898, "defense": 0.907},
    "Côte d'Ivoire":    {"attack": 1.054, "defense": 1.092},
    "Austria":          {"attack": 0.935, "defense": 0.988},
    "Mexico":           {"attack": 0.874, "defense": 0.928},
    "Senegal":          {"attack": 1.016, "defense": 1.086},
    "Switzerland":      {"attack": 0.952, "defense": 1.033},
    "Morocco":          {"attack": 0.835, "defense": 0.938},
    "Algeria":          {"attack": 0.876, "defense": 1.014},
    "South Africa":     {"attack": 0.982, "defense": 1.140},
    "Ghana":            {"attack": 1.023, "defense": 1.216},
    "Scotland":         {"attack": 0.862, "defense": 1.033},
    "Japan":            {"attack": 0.879, "defense": 1.062},
    "United States":    {"attack": 0.871, "defense": 1.141},
    "Egypt":            {"attack": 0.832, "defense": 1.106},
    "South Korea":      {"attack": 0.907, "defense": 1.257},
    "Tunisia":          {"attack": 0.791, "defense": 1.115},
    "Iran":             {"attack": 0.780, "defense": 1.136},
    "Australia":        {"attack": 0.852, "defense": 1.307},
    "Canada":           {"attack": 0.809, "defense": 1.253},
    "Qatar":            {"attack": 0.782, "defense": 1.249},
    "Norway":           {"attack": 0.926, "defense": 0.926},
    "Paraguay":         {"attack": 0.851, "defense": 0.852},
    "New Zealand":      {"attack": 0.905, "defense": 0.905},
    "Saudi Arabia":     {"attack": 0.751, "defense": 1.466},
    "Panama":           {"attack": 0.876, "defense": 1.494},
    "Cabo Verde":       {"attack": 0.750, "defense": 1.250},
    "Jordan":           {"attack": 0.750, "defense": 1.250},
    "Curaçao":          {"attack": 0.750, "defense": 1.250},
    "Haiti":            {"attack": 0.750, "defense": 1.250},
    "Uzbekistan":       {"attack": 0.750, "defense": 1.250},
    # Historical teams (for WC2014/2018 training)
    "Russia":           {"attack": 0.950, "defense": 1.050},
    "Poland":           {"attack": 0.920, "defense": 1.080},
    "Serbia":           {"attack": 0.860, "defense": 1.100},
    "Sweden":           {"attack": 0.870, "defense": 1.020},
    "Denmark":          {"attack": 0.880, "defense": 0.980},
    "Nigeria":          {"attack": 0.900, "defense": 1.150},
    "Costa Rica":       {"attack": 0.820, "defense": 1.020},
    "Peru":             {"attack": 0.870, "defense": 1.100},
    "Iceland":          {"attack": 0.770, "defense": 1.150},
    "Cameroon":         {"attack": 0.850, "defense": 1.200},
    "Wales":            {"attack": 0.900, "defense": 0.980},
    "USA":              {"attack": 0.871, "defense": 1.141},
    "Czech Republic":   {"attack": 0.880, "defense": 0.990},
    "Cote d'Ivoire":    {"attack": 1.054, "defense": 1.092},
}

WC_BASE = 1.268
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
_raw = {t:1/o for t,o in WINNER_FUTURES.items()}
MARKET_STR = {t:v/sum(_raw.values()) for t,v in _raw.items()}

SB_NAME_FIX = {
    "Korea Republic":"South Korea","Ivory Coast":"Côte d'Ivoire",
    "Cote d'Ivoire":"Côte d'Ivoire","Curacao":"Curaçao","Cape Verde":"Cabo Verde",
}

# ─── Helpers ──────────────────────────────────────────────────────────────────
def get_elo(t):
    return ELO.get(t, ELO.get({"USA":"United States"}.get(t,t), 1700))

def get_wc(t, k):
    n = {"USA":"United States","Cote d'Ivoire":"Côte d'Ivoire"}.get(t,t)
    if n in WC_HIST: return WC_HIST[n][k]
    if t in WC_HIST:  return WC_HIST[t][k]
    return 0.80 if k=="attack" else 1.15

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
    P/=P.sum()
    pw=np.tril(P,-1).sum(); pa=np.triu(P,1).sum(); pd=1-pw-pa
    return pw,pd,pa

def model_lambdas(h,a,ew=0.10,dc_w=0.0,ww=0.50,mw=0.30):
    """Simplified 3-signal (no DC) blend for feature computation."""
    eh,ea = get_elo(h),get_elo(a)
    ph = 1/(1+10**(-(eh-ea)/400))
    elh,ela = 2*WC_BASE*ph, 2*WC_BASE*(1-ph)
    wch = WC_BASE*get_wc(h,"attack")*get_wc(a,"defense")
    wca = WC_BASE*get_wc(a,"attack")*get_wc(h,"defense")
    sh = MARKET_STR.get(h,0.001)**(1/7); sa = MARKET_STR.get(a,0.001)**(1/7)
    pm = sh/(sh+sa)
    mkh,mka = 2*WC_BASE*pm, 2*WC_BASE*(1-pm)
    lh = ew*elh + ww*wch + mw*mkh
    la = ew*ela + ww*wca + mw*mka
    return float(np.clip(lh,0.1,5)), float(np.clip(la,0.1,5))

# ─── Fetch WC training data ───────────────────────────────────────────────────
BASE_SB = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"

def fetch_wc(comp_id, season_id, label, weight):
    r = requests.get(f"{BASE_SB}/matches/{comp_id}/{season_id}.json",
                     headers={"User-Agent":"Mozilla/5.0"}, timeout=30)
    rows = []
    for m in r.json():
        h = SB_NAME_FIX.get(m["home_team"]["home_team_name"],
                             m["home_team"]["home_team_name"])
        a = SB_NAME_FIX.get(m["away_team"]["away_team_name"],
                             m["away_team"]["away_team_name"])
        hg,ag = m["home_score"],m["away_score"]
        result = "home" if hg>ag else ("away" if ag>hg else "draw")
        rows.append({"home":h,"away":a,"hg":hg,"ag":ag,"result":result,"weight":weight})
    print(f"  {label}: {len(rows)} matches")
    return pd.DataFrame(rows)

print("Fetching match data for classifier training...")
wc22   = fetch_wc(43, 106, "WC2022",   1.00)
wc18   = fetch_wc(43, 3,   "WC2018",   0.70)
euro24 = fetch_wc(55, 282, "Euro2024", 0.35)
euro20 = fetch_wc(55, 43,  "Euro2020", 0.30)
copa24 = fetch_wc(223,282, "Copa2024", 0.30)
df_all = pd.concat([wc22,wc18,euro24,euro20,copa24],ignore_index=True)
print(f"Total: {len(df_all)} matches | Draws: {(df_all.result=='draw').sum()} ({(df_all.result=='draw').mean():.1%})")

# ─── Compute features ─────────────────────────────────────────────────────────
def get_features(h, a):
    lh,la = model_lambdas(h,a)
    pw,pd_,pa = score_dist(lh,la)
    elo_h,elo_a = get_elo(h),get_elo(a)
    def_h = get_wc(h,"defense"); def_a = get_wc(a,"defense")
    att_h = get_wc(h,"attack");  att_a = get_wc(a,"attack")
    return {
        "elo_diff_abs":    abs(elo_h - elo_a) / 400,   # normalised
        "pd_model":        pd_,                          # model P(draw)
        "total_lambda":    lh + la,                      # expected total goals
        "def_product":     def_h * def_a,               # both defensive?
        "att_gap":         abs(att_h - att_a),           # attack mismatch → less draw
        "lambda_ratio":    min(lh,la)/max(lh,la),        # symmetric match → more draw
        "mkt_pd":          1 - (MARKET_STR.get(h,0.001)**(1/7)/
                                (MARKET_STR.get(h,0.001)**(1/7)+
                                 MARKET_STR.get(a,0.001)**(1/7))) - \
                           (MARKET_STR.get(a,0.001)**(1/7)/
                                (MARKET_STR.get(h,0.001)**(1/7)+
                                 MARKET_STR.get(a,0.001)**(1/7))),  # proxy market draw
    }

print("\nComputing features...")
feat_rows = []
for _,r in df_all.iterrows():
    f = get_features(r["home"],r["away"])
    f["is_draw"] = 1 if r["result"]=="draw" else 0
    f["weight"]  = r["weight"]
    feat_rows.append(f)

df_feat = pd.DataFrame(feat_rows)
feat_cols = ["elo_diff_abs","pd_model","total_lambda","def_product",
             "att_gap","lambda_ratio"]

print(f"Feature means by outcome:")
print(df_feat.groupby("is_draw")[feat_cols].mean().round(3).to_string())

# ─── Logistic regression (weighted) ──────────────────────────────────────────
X = df_feat[feat_cols].values
y = df_feat["is_draw"].values
w = df_feat["weight"].values

# Standardise
X_mean = X.mean(axis=0); X_std = X.std(axis=0)+1e-8
Xn = (X - X_mean) / X_std

def neg_log_lik(params):
    beta = params
    logit = Xn @ beta
    p = expit(logit)
    eps = 1e-9
    ll = w * (y*np.log(p+eps) + (1-y)*np.log(1-p+eps))
    ll -= 0.5 * np.sum(beta**2)   # L2 reg
    return -ll.sum()

beta0 = np.zeros(len(feat_cols))
res = minimize(neg_log_lik, beta0, method="L-BFGS-B", options={"maxiter":2000})
beta = res.x
print(f"\nLogistic regression {'OK' if res.success else 'WARN'}")

# Feature importances
print("\nFeature importances (|coeff|):")
for fname, b, b_raw in zip(feat_cols, beta, beta / X_std):
    print(f"  {fname:20s}: coeff={b:+.3f}  (raw={b_raw:+.4f})")

# ─── Calibrate threshold ──────────────────────────────────────────────────────
# Target: ~23% draws (historical WC rate across group stage)
draw_probs = expit(Xn @ beta)

print("\nDraw probability distribution (classifier output):")
print(f"  min={draw_probs.min():.3f}  median={np.median(draw_probs):.3f}  max={draw_probs.max():.3f}")

# Find threshold giving 23% draw rate on training data
for thr in np.arange(0.10, 0.55, 0.01):
    pred_draws = (draw_probs >= thr).mean()
    if abs(pred_draws - 0.23) < 0.02:
        print(f"  Threshold {thr:.2f} → {pred_draws:.1%} draw rate")
        break

# Accuracy vs baseline
best_thr = 0.30
best_acc = 0
for thr in np.arange(0.15, 0.50, 0.01):
    pred = np.where(draw_probs>=thr,"draw","not_draw")
    actual = np.where(y==1,"draw","not_draw")
    acc_d = (pred[y==1]=="draw").mean() if y.sum()>0 else 0
    acc_nd = (pred[y==0]=="not_draw").mean() if (y==0).sum()>0 else 0
    weighted = 0.5*acc_d + 0.5*acc_nd
    if weighted > best_acc:
        best_acc = weighted; best_thr = thr

print(f"\nBest balanced threshold: {best_thr:.2f} (draw_recall + non-draw_recall balanced)")
pred_best = (draw_probs >= best_thr)
print(f"  Draw recall:    {pred_best[y==1].mean():.1%}  ({pred_best[y==1].sum()}/{y.sum()} draws predicted)")
print(f"  Non-draw spec.: {(~pred_best)[y==0].mean():.1%}")

# ─── Output coefficients for submission script ────────────────────────────────
print("\n" + "="*65)
print("PASTE INTO SUBMISSION SCRIPT:")
print("="*65)
print()
print("# Draw classifier (logistic, trained on WC2014+2018+2022, n=143)")
print(f"_DRAW_CLF_MEAN  = {list(np.round(X_mean,5))}")
print(f"_DRAW_CLF_STD   = {list(np.round(X_std,5))}")
print(f"_DRAW_CLF_BETA  = {list(np.round(beta,5))}")
print(f"_DRAW_CLF_THR   = {best_thr:.2f}   # threshold on classifier output")
print()
print("def draw_prob_classifier(h, a, pd_model, lh, la):")
print("    \"\"\"Logistic classifier for draw probability. Returns P(draw).\"\"\"")
print("    from scipy.special import expit")
print("    elo_diff_abs = abs(get_elo(h) - get_elo(a)) / 400")
print("    def_product  = get_wc(h,'defense') * get_wc(a,'defense')")
print("    att_gap      = abs(get_wc(h,'attack') - get_wc(a,'attack'))")
print("    lambda_ratio = min(lh,la)/max(lh,la)")
print("    feat = np.array([elo_diff_abs, pd_model, lh+la, def_product, att_gap, lambda_ratio])")
print(f"    mean = np.array({list(np.round(X_mean,5))})")
print(f"    std  = np.array({list(np.round(X_std,5))})")
print(f"    beta = np.array({list(np.round(beta,5))})")
print("    return float(expit(((feat-mean)/std) @ beta))")
print()

# Per-match breakdown on training data
print("="*65)
print("VALIDATION ON TRAINING DATA:")
print("="*65)
for _,r in df_all.iterrows():
    f = get_features(r["home"],r["away"])
    feats = np.array([f[c] for c in feat_cols])
    p_d = float(expit(((feats-X_mean)/X_std) @ beta))
    if abs(p_d - best_thr) < 0.05 or r["result"]=="draw":
        pred = "DRAW" if p_d>=best_thr else "no"
        actual = r["result"].upper() if r["result"]=="draw" else "no"
        hit = "✓" if pred==actual else "✗"
        print(f"  {hit} {r['home']:20s} vs {r['away']:20s} | P(D)={p_d:.2f} pred={pred:5s} actual={actual}")

# Save
df_feat.to_csv(FEAT/"draw_classifier_features.csv", index=False)
np.save(FEAT/"draw_clf_params.npy",
        {"mean":X_mean,"std":X_std,"beta":beta,"thr":best_thr}, allow_pickle=True)
print(f"\nSaved features → {FEAT}/draw_classifier_features.csv")
print(f"Saved params   → {FEAT}/draw_clf_params.npy")
