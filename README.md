# Log-Qubit Crew Scheduling (Priority VQA)

**2nd Place — QubiTO Quantum Hackathon 2026 (Accenture Challenge, Politecnico di Torino)**
*Team Entagl3d*

A hybrid variational quantum algorithm for railway/transit **crew scheduling** that encodes all surviving feasible duties into a **logarithmic qubit register** ($`\lceil \log_2 M \rceil`$ qubits for $M$ candidate duties). Every readout is **feasible by construction**—even under real QPU noise—without penalty terms or classical repair.

On the largest challenge timetable (197 routes, 18 stations, 5,305 feasible duties), exact optimality-preserving preprocessing and logarithmic encoding compress the problem to **11 qubits** (compared to 1,874 qubits for a one-hot encoding). The pipeline was executed on an ideal simulator as well as real superconducting QPUs (**PoliTO Lagrange** and **IQM Garnet**), with every submitted schedule verified by the official `judge.py`.

---

## Problem Overview

Given a daily timetable of directed routes `(route_id, dep_station, dep_time, arr_station, arr_time)`, find a set of feasible crew duties covering every route with the **minimum number of people** $N$, subject to:

- **Continuity:** each route in a person's duty departs from the previous route's arrival station at or after its arrival time.
- **Home-station return:** each person starts and ends their day at the same station.
- **Deadheading allowed:** multiple crew members may ride the same route (one operates, others travel as passengers), turning the problem into minimum **set cover** over feasible round-trip duties.

Full problem specification and challenge rules are in [docs/QubiTO_Hackathon_2026_ACN_Challenge_vF.pdf](docs/QubiTO_Hackathon_2026_ACN_Challenge_vF.pdf).

---

## Approach

### 1. Exact, Optimality-Preserving Preprocessing

We build an implicit temporal connection graph ($O(N \log N)$), enumerate all $P$ feasible round-trip duties via shared-suffix dynamic programming, filter to **maximal duties** (any duty strictly contained in a longer feasible duty can never improve the optimum), and apply lossless set-cover kernel reductions (essential columns, duplicate/implied rows, duplicate/dominated/empty columns).

![Preprocessing pipeline](docs/assets/preprocessing.png)

| Instance | Routes | Stations | Feasible Duties $P$ | Maximal Duties | Fixed Duties | Candidates $M$ | Residual Routes | Qubits $`\lceil \log_2 M \rceil`$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `small` | 15 | 4 | 21 | 10 | 3 | 4 | 4 | **2** |
| `mediumA` | 60 | 6 | 657 | 268 | 0 | 248 | 55 | **8** |
| `mediumB` | 57 | 9 | 2,899 | 227 | 1 | 124 | 31 | **7** |
| `large` | 197 | 18 | 5,305 | 1,918 | 0 | 1,874 | 174 | **11** |

### 2. Logarithmic-Register Priority VQA

Each of the $M$ surviving candidate duties is assigned a computational basis state $`|j\rangle`$ of $`n = \lceil \log_2 M \rceil`$ qubits. A real hardware-efficient ansatz ($H$, then $L+1$ layers of $`R_Y(\theta)`$ rotations interleaved with linear CNOT chains) prepares a probability distribution $`w_s = |\psi_s(\theta)|^2`$.

We minimize the smooth **Priority energy** ($\varepsilon = 5 \times 10^{-4}$) using exact adjoint gradients and L-BFGS-B with $\beta$-annealing ($\beta: 1 \to 64$), restarts, and basin hops:

```math
q_{r,s} = \frac{(w_s + \varepsilon)^\beta}{\sum_{s' \in C_r} (w_{s'} + \varepsilon)^\beta}, \qquad E_\beta(\theta) = \sum_s \left[ 1 - \prod_{r:\, s \in C_r} (1 - q_{r,s}) \right]
```

As $\beta \to \infty$ (with unique per-route maxima), $`E_\beta(\theta)`$ converges to the exact number of distinct duties selected by the readout. The classical optimizer and checkpoint selector observe only the quantum parameters $\theta$, energy $`E_\beta(\theta)`$, and gradient $`\nabla E_\beta(\theta)`$.

![Quantum algorithm pipeline](docs/assets/quantum_algorithm.png)

### 3. Fixed Deterministic Readout (No Classical Repair)

From measured shot counts $`\hat{n}_s`$, each residual route $r$ deterministically selects its highest-count covering duty $`s^*(r) = \arg\max_{s \in C_r} \hat{n}_s`$ (breaking ties by smallest register index). The final crew is $`F \cup \{s^*(r) : r \in R\}`$. Because every candidate is a complete feasible duty and every route always has a winner, **any** non-negative distribution with non-zero mass on the $M$ candidate states—including noisy QPU samples—decodes to a valid schedule.

![Postprocessing pipeline](docs/assets/postprocessing.png)

---

## Formal Guarantees

Detailed proofs are provided in [docs/algorithm_explanation.pdf](docs/algorithm_explanation.pdf) (Section 8):

1. **Structural validity:** Every non-negative weight vector over the register (with non-zero candidate support in `decoding.py`) decodes to a valid schedule covering all original routes.
2. **Reachability:** There exists an $n$-qubit state $`|\psi\rangle`$ whose readout achieves the exact global optimum $`N^*`$.
3. **Zero relaxation gap:** $`\min_q E(q) = \mathrm{OPT}'`$ with no penalty hyperparameters to tune.
4. **Qubit lower bound:** Reading one weight per candidate from one circuit in a single basis requires at least $`\lceil \log_2 M \rceil`$ qubits.
5. **Entanglement is necessary:** On `small`, no full-support product state can decode to an optimal crew; the optimal register states are Bell-type entangled states.

---

## Results

All outputs below (saved in `results/*_energysel/` and summarized in [results/resource_summary.md](results/resource_summary.md)) were verified as `VALID` with [judge.py](judge.py) using a single run (`best-of-1`). Certified classical optima $`N^*`$ come from an exact Multi-Commodity Flow MILP ([benchmark/benchmark_report.md](benchmark/benchmark_report.md)), used strictly as an offline reference. An additional 32-restart ablation on `large` (`results/ideal_simulator_energysel_r32/`) likewise reached $N = 45$.

| Instance | Platform | Valid | Crew $N$ | Certified Opt $`N^*`$ | Gap | Qubits | Layers | Logical CNOTs | Transpiled Depth / 2Q | Shots |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `small` | Ideal Simulator | Yes | **5** | 5 | 0 | 2 | 2 | 2 | 6 / 2 | 4,096 |
| `small` | **Lagrange QPU (PoliTO)** | Yes | **5** | 5 | 0 | 2 | 2 | 2 | 6 / 2 CZ | 1,024 |
| `mediumA` | Ideal Simulator | Yes | **16** | 16 | 0 | 8 | 24 | 168 | 79 / 168 | 4,096 |
| `mediumA` | **IQM Garnet QPU** | Yes | **18** | 16 | +2 | 8 | 3 | 21 | 24 / 21 CZ | 4,096 |
| `mediumB` | Ideal Simulator | Yes | **10** | 10 | 0 | 7 | 24 | 144 | 78 / 144 | 4,096 |
| `mediumB` | **IQM Garnet QPU** | Yes | **10** | 10 | 0 | 7 | 3 | 18 | 22 / 18 CZ | 4,096 |
| `large` | Ideal Simulator | Yes | **45** | 40 | +5 | 11 | 24 | 240 | 82 / 240 | 4,096 |
| `large` | **IQM Garnet QPU** | Yes | **71** | 40 | +31 | 11 | 2 | 20 | 26 / 20 CZ | 4,096 |

### Honest Limitations

- **Classical statevector training:** Circuit parameters $\theta$ are trained on an exact NumPy statevector simulator; QPUs only sample the final trained circuits.
- **Explicit candidate pool:** Priority VQA requires the complete explicit maximal duty pool. If the candidate sweep exceeds the work budget or the timetable contains zero-duration cycles, `schedule_generator.prepare()` returns an implicit `SlotModel` (a separate QUBO path) and Priority VQA aborts with a `ValueError`.
- **Large-instance gap & hardware noise:** `large` reaches $N = 45$ vs. $`N^* = 40`$ noiselessly and degrades to $N = 71$ on Garnet due to shallow hardware depth ($L = 2$) and noise spreading shots across many duties.
- **Unused basis states:** When $M$ is not a power of two (e.g., 174 of 2,048 states on `large`), shots on unused states are ignored (0–10.3% of shots across the 8 runs).

---

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── .env.example                 # Template for optional QPU credentials
├── judge.py                     # Official hackathon solution validator
├── instances/                   # Official timetable CSVs + toy example
├── src/
│   ├── main.ipynb               # End-to-end simulator & QPU execution notebook
│   ├── algorithm.py             # CrewSchedulingAlgorithm (lifecycle + cache)
│   ├── platforms.py             # IdealSimulator, Lagrange, and Garnet backends
│   ├── reporting.py             # Official judge integration & summary exporter
│   ├── io_utils.py              # CSV loaders/writers
│   └── crew_vqa/                # Exact preprocessing, ansatz, energy, VQA, decoding
├── benchmark/                   # Exact classical MILP benchmark (HiGHS)
├── results/                     # Verified simulator & QPU solutions + artifacts + cache
└── docs/                        # Challenge PDF, paper-style report, slides, figures
```

---

## Quickstart

### 1. Install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Validate saved hackathon solutions

`judge.py` requires only the Python 3.8+ standard library:

```bash
python3 judge.py instances/instance_small.csv results/lagrange_energysel/solution_small.csv
python3 judge.py instances/instance_mediumB.csv results/garnet_energysel/solution_mediumB.csv
python3 judge.py instances/instance_large.csv results/ideal_simulator_energysel/solution_large.csv
```

### 3. Run the Priority VQA pipeline (statevector CLI)

Trains from scratch on the exact NumPy statevector (without Qiskit shot sampling or reusing `results/.trained_cache/`) and writes outputs to `outputs/`:

```bash
# Quick settings (default: 2 restarts, 0 hops, maxiter=120)
PYTHONPATH=src python3 -m crew_vqa.pipeline instances/instance_small.csv

# Full hackathon training budget across all official instances
PYTHONPATH=src python3 -m crew_vqa.pipeline --full
```

### 4. Run the full multi-platform notebook

```bash
jupyter notebook src/main.ipynb
```

Ideal simulator runs work out of the box (and reuse cached trained parameters in `results/.trained_cache/`).

To run on real QPUs, install the optional QPU packages in [requirements.txt](requirements.txt), copy `.env.example` to `.env`, and configure your credentials:

```bash
cp .env.example .env
# Set IQM_TOKEN in .env for IQM Garnet, and place your `lagrangeclient` token file at secrets/tokens.json
```

### 5. Reproduce the classical exact benchmark (optional)

```bash
python3 benchmark/solve_benchmark.py
```

---

## Documentation

- **Technical write-up & proofs:** [docs/algorithm_explanation.pdf](docs/algorithm_explanation.pdf)
- **Results summary & analysis:** [docs/results_summary.pdf](docs/results_summary.pdf)
- **Hackathon presentation slides:** [docs/presentation_slides.pdf](docs/presentation_slides.pdf)
- **Resource summary table:** [results/resource_summary.md](results/resource_summary.md)
- **Classical benchmark report:** [benchmark/benchmark_report.md](benchmark/benchmark_report.md)
- **Official challenge specification:** [docs/QubiTO_Hackathon_2026_ACN_Challenge_vF.pdf](docs/QubiTO_Hackathon_2026_ACN_Challenge_vF.pdf)

---

## Authors

**Team Entagl3d** — QubiTO Quantum Hackathon 2026 (Politecnico di Torino):

- Alessandra Iula
- Franco D'Ilario
- María Mìnguez Ostos
- Ruben Corrado Converso
