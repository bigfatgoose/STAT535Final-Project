# Experiment 5 Report: Finite-State Reversible vs. Non-Reversible Markov Chains

## 1. Research Question & Scope Compliance
- **Execution Engine**: Python 3.11.2 standard library (deterministic) (`seed=53501`, `N=10`, `δ=0.1`, `T=1000`, `R=2000`).
- **Scope Boundary**: Strictly restricted to finite-state Markov chain benchmarks (Uniform Cycle & Discrete Bimodal). Completely decoupled from Experiment 1–4 financial returns and does **not** implement Experiment 6 Subset Simulation.

## 2. Transition Matrix, Balance & Poisson Equation Audit
| Benchmark / Observable | Dim (Rev / NonRev) | Stat Err (Rev / NonRev) | DB Err (Rev / NonRev) | Aug Marginal Err | Poisson Residual (Rev / NonRev) | Irred & Aper |
|---|---:|---:|---:|---:|---:|---|
| `uniform_cycle__smooth_cos` | 10 / 20 | 0.0e+00 / 6.9e-18 | 0.0e+00 / **3.825e-02** | 0.0e+00 | 8.9e-16 / 1.7e-15 | PASS |
| `uniform_cycle__indicator_half` | 10 / 20 | 0.0e+00 / 6.9e-18 | 0.0e+00 / **3.825e-02** | 0.0e+00 | 4.4e-16 / 7.2e-16 | PASS |
| `uniform_cycle__alternating_counterexample` | 10 / 20 | 0.0e+00 / 1.4e-17 | 0.0e+00 / **2.475e-02** | 0.0e+00 | 0.0e+00 / 4.4e-16 | PASS |
| `discrete_bimodal__mode_indicator` | 10 / 20 | 2.8e-17 / 6.9e-18 | 6.9e-18 / **4.933e-02** | 0.0e+00 | 3.6e-15 / 2.7e-15 | PASS |
| `discrete_bimodal__linear_mean` | 10 / 20 | 2.8e-17 / 6.9e-18 | 6.9e-18 / **4.933e-02** | 0.0e+00 | 2.7e-15 / 1.6e-15 | PASS |
| `discrete_bimodal__symmetric_local_counterexample` | 10 / 20 | 2.8e-17 / 6.9e-18 | 6.9e-18 / **2.740e-02** | 0.0e+00 | 1.7e-16 / 8.3e-16 | PASS |

## 3. Theoretical vs. Empirical Asymptotic Variance & Counterexamples (R = 2000)
| Case | Counterexample? | γ | Theory σ²_rev | Theory σ²_nonrev | Ratio (NonRev/Rev) | Emp σ²_rev | Emp σ²_nonrev | ESS/s Ratio (NonRev/Rev) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `uniform_cycle__smooth_cos` | No | 0.15 | 5.3179 | 1.0822 | **0.204×** | 5.1937 | 1.0719 | 7.32× |
| `uniform_cycle__indicator_half` | No | 0.15 | 2.2500 | 0.4690 | **0.208×** | 2.2096 | 0.4584 | 5.83× |
| `uniform_cycle__alternating_counterexample` | YES (NonRev worse) | 0.45 | 0.1111 | 1.0202 | **9.182×** | 0.1080 | 1.0315 | 0.14× |
| `discrete_bimodal__mode_indicator` | No | 0.10 | 18.7748 | 5.7304 | **0.305×** | 19.2933 | 5.5714 | 3.66× |
| `discrete_bimodal__linear_mean` | No | 0.10 | 6.8654 | 2.1475 | **0.313×** | 6.4806 | 2.0719 | 3.61× |
| `discrete_bimodal__symmetric_local_counterexample` | YES (NonRev worse) | 0.50 | 0.5066 | 0.7125 | **1.406×** | 0.5117 | 0.7110 | 0.73× |

## 4. State-Space Scaling (N = 6 to 16)
| N | Augmented Dim (2N) | Cycle Rev σ² | Cycle NonRev σ² | Cycle Ratio | Bimodal Rev σ² | Bimodal NonRev σ² | Bimodal Ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 | 12 | 1.722 | 0.448 | 0.260× | 3.083 | 0.624 | 0.202× |
| 8 | 16 | 3.294 | 0.725 | 0.220× | 9.976 | 2.942 | 0.295× |
| 10 | 20 | 5.318 | 1.082 | 0.204× | 18.775 | 5.730 | 0.305× |
| 12 | 24 | 7.793 | 1.519 | 0.195× | 27.890 | 8.113 | 0.291× |
| 14 | 28 | 10.720 | 2.036 | 0.190× | 38.496 | 10.726 | 0.279× |
| 16 | 32 | 14.097 | 2.631 | 0.187× | 50.460 | 13.393 | 0.265× |

## 5. Finite-Horizon Chain-Length Convergence (Discrete Bimodal Mode Indicator, R = 2000)
| Chain Length T | Rev Emp ± 1.96 SE | Rev Exact Finite-T | Rev Limit σ² | NonRev Emp ± 1.96 SE | NonRev Exact Finite-T | NonRev Limit σ² |
|---:|---:|---:|---:|---:|---:|---:|
| 200 | 15.41 ± 0.96 | 15.08 | 18.77 | 5.56 ± 0.34 | 5.42 | 5.73 |
| 500 | 17.76 ± 1.10 | 17.29 | 18.77 | 5.50 ± 0.34 | 5.61 | 5.73 |
| 1000 | 17.92 ± 1.11 | 18.03 | 18.77 | 5.66 ± 0.35 | 5.67 | 5.73 |
| 2000 | 18.65 ± 1.16 | 18.40 | 18.77 | 5.77 ± 0.36 | 5.70 | 5.73 |
| 5000 | 18.08 ± 1.12 | 18.63 | 18.77 | 6.10 ± 0.38 | 5.72 | 5.73 |

## 6. Key Findings & Methodological Limitations
1. **Stationarity Without Detailed Balance**: All non-reversible chains violate detailed balance (`max |π_i P_ij - π_j P_ji| > 0.02`) while preserving global balance (`||πP - π||_∞ < 1e-16`) and recovering exact marginal target `π(x)` (`marginal_error = 0`).
2. **Exact Finite-T & Asymptotic Convergence**: With `R = 2000` replications and chain length extended to `T = 5000`, both reversible and non-reversible empirical `T · Var_hat(f_bar_T)` track exact finite-T theory across every `T` and converge cleanly into their Poisson asymptotic limits (`18.77` and `5.73`).
3. **Explicit Counterexamples (Non-Reversibility Is Not Universally Better)**:
   - On Uniform Cycle with high-frequency alternating `f(x) = (-1)^x` (`γ = 0.45`), non-reversible asymptotic variance is `9.182×` worse than reversible RW because direction-flipping stays at the same position `x`, destroying negative lag-1 autocorrelation.
   - On Discrete Bimodal with center-symmetric quadratic observable (`γ = 0.50`), crossing between modes provides no variance benefit and Lifted MH underperforms standard reversible MH both in raw asymptotic variance (`1.406×`) and wall-clock `ESS/s`.
4. **No Extrapolation to High-Dimensional Financial Paths**: Small finite-state variance reduction ratios do **not** guarantee net efficiency gains in Experiment 6 continuous high-dimensional financial path spaces (Subset Simulation), which must be evaluated independently after Exp 4 & Exp 5 sign-off.
