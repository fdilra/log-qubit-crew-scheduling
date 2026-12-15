# Classical Global Optimum Benchmark Report

> **Note:** These solutions are **classical exact benchmarks** generated to evaluate our quantum algorithms against proven global optima. Per [the challenge specification](../docs/QubiTO_Hackathon_2026_ACN_Challenge_vF.pdf), they are for internal benchmarking only and were not submitted as quantum deliverables.

---

## 1. Globally Optimal Benchmark Results

All four instances were solved to **0.00% MIP gap (certified global optimality)** using an exact **Integer Multi-Commodity Flow (MCF)** MILP solved with HiGHS (`highspy 1.16.1`), and every output CSV passed [judge.py](../judge.py) with exit code `0`.

| Instance | Routes | Stations | Sweep-Line LB | 1-Comm Circulation LB | MCF LP Relaxation | **Global Optimum $`N^*`$** | MIP Gap | B&B Nodes | MILP Time | Min Deadhead Legs (at $`N^*`$) | Judge |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `small` | 15 | 4 | 3 | 5 | 5.0000 | **5** | 0.00% | 0 | 0.5 ms | 2 | VALID |
| `mediumA` | 60 | 6 | 10 | 16 | 16.0000 | **16** | 0.00% | 1 | 6.0 ms | 5 | VALID |
| `mediumB` | 57 | 9 | 5 | 10 | 10.0000 | **10** | 0.00% | 1 | 5.1 ms | 6 | VALID |
| `large` | 197 | 18 | 24 | 40 | 40.0000 | **40** | 0.00% | 1 | 20.2 ms | 21 | VALID |

### Why Optimality Is Double-Certified
On all four instances, the **single-commodity circulation lower bound** (which even relaxes the individual home-station return constraint) and the **MCF LP relaxation** both equal $`N^*`$ exactly:

```math
N_{\text{1-comm}} = z_{\text{LP}} = N^* \in \{5, 16, 10, 40\}
```

Therefore, no valid schedule can possibly use fewer than $5, 16, 10, 40$ people, and each generated CSV provides an explicit judge-verified schedule achieving that exact lower bound.

---

## 2. Method Summary

1. **Space-Time DAG & Exact Reachability Pruning:**
   Every route strictly increases time ($`0 \le t^{\text{dep}}_r < t^{\text{arr}}_r \le 1440`$). For each candidate home station $s \in S$, forward BFS from $`(s, t^{\text{first\_dep}}_s)`$ and backward BFS from $`(s, t^{\text{last\_arr}}_s)`$ are intersected to retain only arcs that can participate in a valid duty starting and ending at $s$, and intermediate waiting-only timestamps are contracted.
2. **Exact Multi-Commodity Flow ILP:**
   One integer commodity per home station $s \in S$ minimizes $`\sum_{s \in S} N_s`$ subject to flow conservation per commodity and route coverage $`\sum_s f^{(s)}_r \ge 1`$ for every route $r \in R$.
3. **Secondary Deadhead Minimization (Optional Cleanliness Pass):**
   With $`\sum_s N_s = N^*`$ fixed, a second solve minimizes total route legs $`\sum_{s, r} f^{(s)}_r`$ to report the minimum required passenger/deadhead legs at $`N^*`$.
4. **DAG Flow Decomposition:**
   Each commodity's integer flow $`f^{(s)}`$ decomposes in linear time into $`N_s`$ valid person schedules.

---

## 3. Model Sizes & Structural Insights (Useful for Quantum Modeling)

| Instance | Contracted MCF Vars (total / route / wait) | Flow Eqns | Forced Single-Home-Station Routes | Routes/Person (min–max) | Crew Distribution by Home Station ($`s: N_s`$) |
| --- | --- | ---: | ---: | :---: | --- |
| `small` | 76 (29 route + 43 wait + 4 $`N_s`$) | 58 | 8 / 15 (53%) | 2–4 | `1:1, 2:1, 3:2, 4:1` |
| `mediumA` | 482 (172 route + 304 wait + 6 $`N_s`$) | 338 | 18 / 60 (30%) | 2–8 | `1:3, 2:2, 3:3, 4:3, 5:2, 6:3` |
| `mediumB` | 724 (262 route + 453 wait + 9 $`N_s`$) | 524 | 11 / 57 (19%) | 4–12 | `1:2, 2:1, 3:1, 4:1, 5:1, 6:1, 7:2, 9:1` *(station 8 unused)* |
| `large` | 2,098 (748 route + 1,332 wait + 18 $`N_s`$) | 1,490 | 54 / 197 (27%) | 2–9 | `1:1, 2:2, 3:4, 4:3, 5:4, 6:4, 7:1, 8:1, 9:2, 10:1, 11:1, 12:4, 13:1, 14:3, 15:2, 16:1, 17:3, 18:2` |

### Key Takeaways for Your Quantum Algorithm
- **Deadheading is mandatory on every instance:** Enforcing exact set partitioning ($`\sum_s f^{(s)}_r = 1`$, no passengers) makes **all four instances infeasible**. Any quantum encoding must allow coverage $\ge 1$ (e.g., via deadhead/passenger allowances or inequality slacks).
- **Optimality-preserving pre-processing:** Forward/backward per-station reachability pruning (implemented in `build_pruned_commodities` in [solve_benchmark.py](solve_benchmark.py)) is polynomial-time and provably preserves optimality; it immediately locks 19%–53% of routes to a unique home station and dramatically shrinks feasible duty/arc spaces.
- **Scoring reference ([challenge spec](../docs/QubiTO_Hackathon_2026_ACN_Challenge_vF.pdf) Section 9):** Full quantitative points (10/10 per instance) require matching $`N^* = (5, 16, 10, 40)`$, with $-3$ pts per extra person ($+1$ person $\to 7$ pts, $+2 \to 4$ pts, $+3 \to 1$ pt, $\ge +4 \to 0$ pts).

---

## 4. Reproducing the Benchmark

```bash
python benchmark/solve_benchmark.py
```

Generated files:
- Solver: [solve_benchmark.py](solve_benchmark.py)
- Metrics JSON: [benchmark_results.json](benchmark_results.json)
- Verified optimal schedules: [solution_small.csv](solution_small.csv), [solution_mediumA.csv](solution_mediumA.csv), [solution_mediumB.csv](solution_mediumB.csv), [solution_large.csv](solution_large.csv)
