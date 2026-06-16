# FIFA World Cup 2026 — Match Prediction Model

A multi-signal statistical model predicting all **104 matches** of the 2026 FIFA World Cup (72 group + 32 knockout): scorelines, winners, corners, and cards. Built for the DataCamp *FIFA World Cup 2026 Prediction* competition.

## Approach

The model blends five independent signals into a per-match goal-expectation (λ) for each team, then derives every output (score, winner, draw, corners, cards) from those expectations.

| Signal | Weight | Source |
|--------|--------|--------|
| World Cup historical strength | 65% | Tournament results 1950–2022 |
| Market / bookmaker odds | 20% | Tournament futures (Bradley-Terry) + live 1X2 |
| ELO ratings | 15% | International match ELO |
| StatsBomb xG | blend 0.15 | Shot-level expected goals (38 teams) |
| Dixon-Coles Poisson | (tuned to 0) | MLE attack/defense params, ρ = −0.13 |

### Key techniques
- **Dixon-Coles Poisson** — MLE-estimated attack/defense parameters, low-score correlation correction.
- **Bradley-Terry** — converts tournament-winner futures into per-match win probabilities.
- **Shin correction** — strips bookmaker margin from 1X2 odds for true probabilities.
- **Bookmaker λ recovery** — combines Asian-handicap spreads + over/under totals to back out exact per-team goal expectations.
- **Adaptive draw threshold** — per-match adjustment on λ-ratio and defensive product.
- **Grid search** — signal weights tuned via 2-fold CV on WC2018 + WC2022 (1,070 combinations).

## Validation
- **60.9%** winner accuracy on WC2022 hold-out (model-only, no live odds).

## Repo structure
```
scripts/        # pipeline: 01_fetch → 14_draw_classifier
data/           # raw, processed, features, predictions
notebooks/      # submission notebook + source script
group_predictions.csv      # 72 group-stage predictions
knockout_predictions.csv   # 32 knockout predictions
FIFA_WC2026_SUBMIT.ipynb   # final competition deliverable
```

## Champion prediction
🇪🇸 **Spain**

## Stack
Python · pandas · scipy · numpy · StatsBomb (`statsbombpy`) · the-odds-api

---
*Built by [Prateek Verma](https://github.com/Prattkk) — MS Business Analytics, UIUC.*
