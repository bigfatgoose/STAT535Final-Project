# Teammate Alignment Brief: Experiment 3b & Experiment 4 -> Experiment 6 Interface

**Repository**: `bigfatgoose/STAT535Final-Project`  
**Prepared for**: Experiment 3b & Experiment 4 owner (`bigfatgoose`)  
**Prepared by**: Experiment 5 & Experiment 6 owner (`zhangzhaoyue2006`)  
**Date**: 2026-11-28

---

## 1. Current Parallel Status (Zero Conflict)

- **Already pushed on `main`**: Phase 0, Exp 1, Calendar Audit, Exp 2, Exp 3a (`bigfatgoose`), and Exp 5 (`zhangzhaoyue2006`).
- **Ready from Exp 6 branch**: Experiment 6 has been implemented and verified directly against the **frozen `reports/experiment3a/fits.json`** parameters (no data leakage, no re-estimation):
  - **Benchmark 6B**: `GARCH_Gaussian__Gaussian` (`w = 0.50`, `H = 63`, `d = 0.30`).
  - **Benchmark 6C**: `GARCH_StudentT__StudentT` (Exp 3a top-scoring model: `US df = 5.8390`, `CA df = 6.9794`, `copula rho = 0.6789`, `copula df = 7.6073`, `lambda_L = 0.2329`; compares both same-threshold `d = 0.30` tail-risk uplift and rare-event `d = 0.35`).
- **How Exp 3b & Exp 4 connect to Exp 6**: Once Exp 3b and Exp 4 are finalized, if Exp 4 recommends a different focal `(w, H, d)` slice or prefers one of the other two Exp 3a dynamic models (`GARCH_Gaussian__StudentT` or `GARCH_StudentT__Gaussian`), Exp 6 can be re-run in one command by updating `configs/experiment6.json` without rewriting any Subset Simulation code.

---

## 2. Exact Mathematical Definitions That Must Stay Aligned

To ensure numbers in **Exp 3b**, **Exp 4**, and **Exp 6** are directly comparable in the final report and oral defense, please keep these 5 definitions identical:

1. **Portfolio Simple Return from Log Returns**:
   - Daily log returns `r_US,t`, `r_CA,t` are converted via `R_i,t = exp(r_i,t) - 1 = expm1(r_i,t)`.
   - Portfolio simple return with daily rebalancing: `R_p,t = w * R_US,t + (1 - w) * R_CA,t`.
2. **Wealth & Maximum Drawdown Recursion (`W_0 = 1` Included in Running Peak)**:
   - `W_0 = 1.0`, `W_t = W_{t-1} * (1 + R_p,t)`.
   - Running peak `M_t = max(W_0, W_1, ..., W_t)` (must include `W_0 = 1.0` so an immediate day-1 loss produces `D_1 > 0`).
   - Drawdown `D_t = 1 - W_t / M_t`, Maximum Drawdown `MDD_H = max_{0 <= t <= H} D_t`.
3. **First-Passage Time `tau_d`**:
   - `tau_d = inf { t in {1, ..., H} : D_t >= d }`, and `None` / non-hit indicator when `MDD_H < d`.
   - Always verify the exact identity: `tau_d is not None` iff `MDD_H >= d`.
4. **Unit-Variance Student-t GARCH(1,1) Standardization**:
   - Exact match to `src/tailrisk/garch.py`: `z_t = sqrt((df - 2) / df) * t_df^{-1}(U_t)` so `Var(z_t) = 1` and `h_t = omega + alpha * e_{t-1}^2 + beta * h_{t-1}` with `h_0 = initial_variance` from `reports/experiment3a/fits.json`.
5. **Sample Split & Horizon**:
   - Common intervals `10,367` (`8,293` train through `2017-07-27`, `2,074` evaluation starting `2017-07-27 -> 2017-07-28`).
   - Primary focal horizon `H = 63` (approx. 1 trading quarter) and balanced weight `w = 0.50` should be included in Exp 3b and Exp 4 tables so Exp 6B (`d = 0.30`) and Exp 6C (`d = 0.30, 0.35`) tie directly to the Exp 4 sensitivity grid.

---

## 3. Recommended Handoff Artifact from Experiment 4

When Experiment 4 finishes, exporting one small summary block (e.g. inside `reports/experiment4/results.json` or `EXPERIMENT4_REPORT.md`) with the following fields allows immediate verification of Exp 6 alignment:

```json
{
  "selected_model_for_exp6": "GARCH_StudentT__StudentT",
  "rare_event_regime_candidates": [
    {
      "w": 0.50,
      "H": 63,
      "d": 0.35,
      "direct_mc_paths": 10000,
      "direct_mc_hits": 3,
      "direct_mc_zero_hit_or_high_cv": true
    }
  ]
}
```

## 4. Scope Guardrails (Shared Across All Team Members)

- Stay strictly within `EXPERIMENT_PLAN_1.md`: **no** Importance Sampling, **no** Extreme Value Theory (EVT), **no** Vine Copulas, **no** Bayesian inference, and **no** Yeo-Johnson power transform (closed after Exp 2 trial).
- Committed notebooks under `notebooks/` must keep **zero embedded outputs** per `AGENTS.md`, and any new `reports/experimentN` / `reports/tables/experimentN` paths must be allowlisted in `.gitignore`.
