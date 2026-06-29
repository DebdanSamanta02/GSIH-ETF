# GSIH 2026 · ETF Proxy Models — NAV, Risk & Hedging

**Hackathon Project | May 2026**  
**Leaderboard Score: 74.33 (out-of-sample)**

---

## Overview

Quantitative pipeline for 5 masked Fixed Income ETFs, solving three tasks using regularised regression on End-of-Day price data across **22 proxy instruments** spanning proxy ETFs, Treasury futures, on-the-run bonds, and credit default swap indices.

| # | Task | Method | Key Metric |
|---|------|---------|------------|
| 1 | NAV Estimation | LassoCV (MAPE-optimal α) | MAPE |
| 2 | Risk Estimation | RidgeCV → DV01 / CS01 buckets | — |
| 3 | Portfolio Hedging | Cost-scaled PnL · LassoCV | HER / Net PnL |

---

## Proxy Instrument Universe (22 instruments)

| Class | Instruments | Count | Used For |
|-------|-------------|:-----:|----------|
| Proxy ETFs | `Proxy_ETF_1` … `Proxy_ETF_10` | 10 | NAV only |
| Treasury Futures | TU · FV · TY · US | 4 | NAV, Risk, Hedge |
| Treasury OTR Bonds | UST_2Y · UST_5Y · UST_10Y · UST_30Y | 4 | NAV, Risk, Hedge |
| CDX Credit Indices | CDX_IG_5Y · CDX_IG_10Y · CDX_HY_5Y · CDX_HY_10Y | 4 | NAV, Risk, Hedge |

The NAV model uses all 22 instruments. Risk estimation and hedging are restricted to the 12 non-ETF instruments (TSY Futures + OTR Bonds + CDX) per problem constraints.

---

## Methodology

### Task 1 — NAV Estimation

**Objective:** Minimise NAV reconstruction MAPE for each of the 5 target ETFs.

**Preprocessing — Winsorised Returns**  
Daily returns are winsorised at the 1st / 99th percentile before any model fitting. This suppresses fat-tail outlier days (e.g. March 2020, August 2024 vol spikes) that would otherwise distort the Lasso regularisation path.

**Model — LassoCV (positive weights)**  
A sparse positive-weight proxy model: `NAV_pred(t) = ∏(1 + Σ_j w_j · r_j(t)) · NAV_base`  
`positive=True` constrains weights to be non-negative, which is physically meaningful for ETF replication and prevents spurious short legs.

**MAPE-Minimising Alpha Selection (key contribution)**  
Standard LassoCV selects alpha by minimising cross-validated MSE on returns. Because the grader evaluates NAV reconstruction MAPE (not return MSE), this leads to a misaligned objective. The solution adds a second stage:

1. LassoCV generates a 100-point alpha candidate path (`logspace(−6, 2)`).
2. For each candidate alpha, 5-fold `TimeSeriesSplit` CV computes the NAV reconstruction **MAPE** directly (train on past → reconstruct NAV on future, no look-ahead).
3. The alpha minimising mean-fold MAPE is selected and the model is refit on the full history.

This directly optimises the evaluation metric rather than a proxy loss.

---

### Task 2 — Risk Estimation

**Objective:** Extract rate and credit risk sensitivities for each target ETF.

**Model — RidgeCV on non-ETF proxies**  
`RidgeCV` (L2 regularisation) is fit against the 12 non-ETF instruments (`RISK_PROXY`). Ridge is preferred over Lasso here because adjacent-tenor rate instruments (e.g. TY vs UST_10Y) are highly correlated — Lasso would arbitrarily zero one tenor bucket, whereas Ridge distributes exposure smoothly across the curve.

**Bucketed DV01 and CS01 Interpretation**  
The regression coefficients are interpreted as bucketed risk sensitivities:

| Bucket | Instruments | Risk Metric |
|--------|-------------|-------------|
| Rate — short end | TU, FV, UST_2Y, UST_5Y | DV01 (2Y, 5Y) |
| Rate — long end | TY, US, UST_10Y, UST_30Y | DV01 (10Y, 30Y) |
| Credit — IG | CDX_IG_5Y, CDX_IG_10Y | CS01 IG |
| Credit — HY | CDX_HY_5Y, CDX_HY_10Y | CS01 HY |

Alpha grid spans `logspace(−5, 5, 100)` to cover both the low-regularisation regime (large, spread-out coefficients matching the ground truth) and high-regularisation regime, with CV selecting the optimal point.

---

### Task 3 — Portfolio Hedging

**Objective:** Construct a cost-efficient static hedge basket minimising residual portfolio variance.

**Cost-Scaled PnL Feature Matrix**  
For each hedge instrument `j`, a unit-notional daily PnL series is computed:
`X_h[t, j] = PnL_j(t) / cost_j`

Dividing by transaction cost means the L1 penalty in LassoCV is proportional to cost — expensive instruments must contribute proportionally more variance reduction to survive regularisation. This builds cost awareness directly into the optimisation.

**LassoCV Static Hedge**  
`LassoCV` on the cost-scaled matrix selects a sparse hedge subset. Weights are rescaled back to notional units after fitting. Positions below 0.5 mm USD are dropped as dust trades.

**Hedge Universe**  
Restricted to `RISK_PROXY` (12 instruments: TSY Futures + OTR Bonds + CDX). Proxy ETFs are excluded — they carry 4× the transaction cost (2 bps vs 0.5 bps) and add no marginal hedging power for fixed-income books.

Final hedge notionals are negated to offset portfolio risk.

---

## Results

| Metric | Value |
|--------|-------|
| Leaderboard score (out-of-sample) | **74.33** |
| Validation scheme | 5-fold `TimeSeriesSplit` (no look-ahead) |
| NAV optimisation target | Cross-validated MAPE |
| Hedge minimum notional threshold | 0.5 mm USD |

---

## Setup

```bash
pip install -r requirements.txt
```

**Required:** `eod_prices.csv` (provided by hackathon organisers) placed in the same directory as `solution.py`.

---

## Usage

```bash
# NAV + Risk only (no portfolio input)
python solution.py

# Full pipeline with portfolio hedging (JSON via stdin)
echo '{"portfolio": {"TU": 10.0, "TY": -5.0, "CDX_IG_5Y": 3.0}}' | python solution.py
```

Output is a single JSON string with three keys — `nav`, `risk`, `hedge` — each containing a CSV string of the respective output DataFrame.

---

## File Structure

```
.
├── solution.py       # Full quantitative pipeline (submission file)
├── requirements.txt  # Python dependencies
└── README.md         # This file
```
