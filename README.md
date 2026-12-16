# Empirical Traffic Modelling & Dual-Intelligence Adaptive Signal Control

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-26%20Passed-brightgreen.svg)]()
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg)]()
[![Dataset](https://img.shields.io/badge/Trajectories-2.4M%20Points%20(Drone%20GT)-orange.svg)]()

> **A high-performance microscopic traffic simulation and adaptive signal control framework empirically calibrated on drone trajectory datasets of heterogeneous, unstructured Indian urban intersections.**

---

## 📖 Table of Contents

- [Why This Matters: The Real-World Problem](#-why-this-matters-the-real-world-problem)
- [The Dual-Intelligence Architecture](#-the-dual-intelligence-architecture)
- [Latest Benchmark Results (2026-12-16)](#latest-benchmark-results-2026-12-16)
- [Quickstart Guide](#-quickstart-guide)
- [Repository Directory Structure](#-repository-directory-structure)
- [References and Theoretical Foundations](#-references-and-theoretical-foundations)
- [License](#-license)

---

## 🚦 Why This Matters: The Real-World Problem

Urban intersections in India and across the Global South do not resemble standard Western traffic:
1. **Unstructured & Lane-Free:** Vehicles do not stay inside neat lanes. Two-wheelers weave through gaps, auto-rickshaws squeeze alongside cars, and buses command right-of-way.
2. **Extreme Heterogeneity:** A single green phase serves vehicles varying by an order of magnitude in footprint, acceleration, and inertia (from 0.5 PCU scooters to 2.5 PCU heavy buses).
3. **Aggressive Gap Compression:** Human drivers do not maintain polite 2-meter distances. When a light turns green, queues compress bumper-to-bumper ($s_0 < 0.5\text{ m}, T \approx 0.7\text{ s}$) to maximize flow.

```
┌───────────────────────────────────────────────────────────────────────────────┐
│                           THE DOUBLE FAILURE OF TODAY'S SYSTEMS              │
├───────────────────────────────────────┬───────────────────────────────────────┤
│ 1. Western Simulators (SUMO / Vissim) │ 2. Fixed-Cycle Traffic Signal Timers  │
├───────────────────────────────────────┼───────────────────────────────────────┤
│ • Assume lane discipline & 2.0s gaps. │ • Run rigid timers regardless of load.│
│ • Predict false "phantom braking"     │ • Enforce static 6s all-red intervals,│
│   and massive artificial gridlocks.   │   wasting green time on empty tarmac. │
│ • Fail to capture human adaptation.   │ • Leave choked approaches stranded.   │
└───────────────────────────────────────┴───────────────────────────────────────┘
```

### The Solution: A Dual-Intelligence Framework
This repository combines **macroscopic signal control** (H-QC-MPC) with **microscopic vehicle modeling** and an optional online Dual-EKF learner. The benchmark below reports what the current implementation achieved on the saved drone recordings; it does not assume that the controller or learner improves real-world traffic.

---

## 🧠 The Dual-Intelligence Architecture

<p align="center">
  <img src="results/figures/framework_architecture.png" width="100%" alt="Dual-Intelligence Architecture Framework">
</p>

<details>
<summary><b>View System Workflow Flowchart (Click to expand)</b></summary>

```mermaid
flowchart LR
    classDef macro fill:#1E3A8A,stroke:#0F172A,stroke-width:2px,color:#FFFFFF,rx:8px,ry:8px;
    classDef micro fill:#0D9488,stroke:#042F2E,stroke-width:2px,color:#FFFFFF,rx:8px,ry:8px;

    subgraph MACRO ["MACROSCOPIC SIGNAL CONTROL (H-QC-MPC)"]
        direction TB
        M1["Heterogeneous Queue Weighting<br/><b>IRC: 106-1990 PCU Scale</b>"]:::macro
        M2["Dynamic Pressure Differential<br/><b>Upstream vs Downstream</b>"]:::macro
        M3["Queue-aware green allocation<br/><b>Current behavior evaluated below</b>"]:::macro
        M4["Conflict-box clearance logic<br/><b>Early clearance remains an issue</b>"]:::macro
        M1 --> M2 --> M3 --> M4
    end

    subgraph MICRO ["MICROSCOPIC DRIVER INTELLIGENCE (DUAL-EKF)"]
        direction TB
        U1["Empirical Drone Priors<br/><b>Heterogeneous Distributions</b>"]:::micro
        U2["2D Physical Dynamics<br/><b>IDM + Boundary Potential Fields</b>"]:::micro
        U3["Online Dual-EKF Filter<br/><b>Zero-Allocation Analytical Matrix</b>"]:::micro
        U4["Dynamic Parameter Adaptation<br/><b>Personalized Headway & Accel</b>"]:::micro
        U1 --> U2 --> U3 --> U4
    end

    M4 ==>|Signal State Permissions| U2
    U4 ==>|Discharged Platoon Flow| M2
```

</details>

### 1. Macroscopic Brain: Heterogeneous Queue-Clearing MPC (H-QC-MPC)
* **Heterogeneous PCU Weighting:** Implements Indian Roads Congress (IRC: 106-1990) standards ($\gamma_{\text{small}} = 0.5$, $\gamma_{\text{medium}} = 1.0$, $\gamma_{\text{large}} = 2.5$) so signal decisions prioritize high-capacity transport rather than raw vehicle counts.
* **Queue-aware green allocation:** H-QC-MPC allocates green using queue pressure. In the latest run some approaches waited too long at red, so the implementation does not yet provide consistently balanced service.
* **Conflict-box clearance:** The controller includes logic to inspect the junction conflict area. In the latest run, the clearance phase did not end early when the area emptied; event-driven early clearance is therefore not claimed as a demonstrated result.
* **Anti-starvation logic:** The controller includes a penalty for neglected approaches, but long red waits remain a known behavior to investigate.

### 2. Microscopic Brain: Online Dual-EKF Vehicle Learner
* **Online parameter estimation:** The optional Extended Kalman Filter updates vehicle-model parameters during simulation (nominal update interval: $0.25\text{ s}$).
* **Parameters adapted:** The learner estimates time headway $T_i$, maximum acceleration $a_{\max}^{(i)}$, and standstill distance $s_{0,i}$. In the latest run, estimates sometimes moved to configured limits and the EKF variant completed fewer vehicles than H-QC-MPC alone.


---

## Latest Benchmark Results (2026-12-16)

This is the current benchmark report for the repository. It compares four signal controllers on the same four drone-recorded flights. Each cell is the number of vehicles that completed a crossing during that flight's evaluation window; higher is better. “Real” is the observed count in the recorded junction, not a simulated controller.

| Flight | Recorded real | Fixed-time | Max-pressure | H-QC-MPC | H-QC-MPC + EKF |
| --- | ---: | ---: | ---: | ---: | ---: |
| `flight_dji0003_13_5` | 264 | 149 | **199** | 171 | 165 |
| `flight_dji0005_21_8` | 137 | 77 | 99 | **100** | 80 |
| `flight_dji0007` | 212 | 120 | **133** | 117 | 110 |
| `flight_dji003_21_8` | 876 | 485 | **559** | 528 | 519 |

### What the benchmark shows

- **Against fixed-time:** H-QC-MPC completed more vehicles on 3 of 4 flights, averaging 21.25 more vehicles per flight. Across the four paired flights, the comparison was not statistically conclusive (`p = 0.109`).
- **Against max-pressure:** Max-pressure completed more vehicles than H-QC-MPC on 3 of 4 flights and one fewer on the remaining flight. It had the highest count on three recordings.
- **Effect of the EKF:** H-QC-MPC + EKF completed fewer vehicles than H-QC-MPC on all four flights (by 6, 20, 7, and 9 vehicles). This run provides no evidence of an EKF throughput benefit.
- **Compared with recorded traffic:** All simulated controllers completed fewer vehicles than the recorded junction. From the counts in this table, the shortfall ranges from about 25% to 48%, depending on the flight and controller. This gap limits how confidently controller rankings can be interpreted.
- **Collisions:** The saved metrics record 0–6 in-junction collisions per run. The current simulation results are not collision-free.

The simulator is deterministic for a given flight and configuration. There was one run for each of 4 controllers × 4 flights (16 benchmark runs), so the statistical comparison uses the four flights as paired observations. Four observations are too few to support a broad claim about all intersections. Vehicle counts in this table are not PCU values.

### Figures that explain the results

The figures below were generated from the dated benchmark summary and per-run logs. Source values are in [`figure_data.csv`](results/figures_2026-12-16/figure_data.csv).

**1. Completed vehicles, including the real-junction reference.** Each cluster is one flight; colored bars are simulated controllers and the black tick marks the observed real count. It shows both the controller ranking and the simulation-to-reality gap.

<p align="center"><img src="results/figures_2026-12-16/fig1_throughput_comparison.png" width="95%" alt="Completed vehicles by controller and flight, compared with the recorded real count"></p>

**2. Time in system.** Mean time from entering the simulated system to completing a crossing, per flight and controller, with the real observation shown as a reference. It complements throughput: a lower travel-time value does not necessarily mean more vehicles finish during the evaluation window.

<p align="center"><img src="results/figures_2026-12-16/fig2_delay_and_tail_latency.png" width="95%" alt="Mean time in system by flight and controller with recorded real reference"></p>

**3. Queues by approach arm.** The per-flight panels show mean queue sizes for arms 2, 4, 6, and 8. Read these alongside the completion counts: persistent or uneven queues can help explain why an approach is underserved.

<p align="center"><img src="results/figures_2026-12-16/fig3_queue_dynamics_per_arm.png" width="95%" alt="Mean queue size per approach arm for each flight and controller"></p>

**4. Calibration score.** The 50-trial parameter search reduced the objective from 31.5344 to 30.4844 (lower is better, about a 3.3% reduction). The selected best setting occurred at trial 5; the other 45 trials did not improve it. This is a modest objective improvement, not proof that simulated traffic matches reality.

<p align="center"><img src="results/figures_2026-12-16/fig4_calibration_score.png" width="75%" alt="Initial and best calibration objective scores"></p>

**5. EKF parameter histories.** The plotted drivers are the five with the longest histories in the selected flight. Dotted lines are configured parameter bounds; traces reaching those lines illustrate why the learner's bound-seeking behavior needs investigation.

<p align="center"><img src="results/figures_2026-12-16/fig5_dual_ekf_trajectories.png" width="95%" alt="Online EKF parameter traces with calibrated prior and parameter bounds"></p>

**6. Reality gap and collisions.** The left panel normalizes simulated completions against each flight's recorded count (100% is the real count). The right panel gives collision counts for every controller-flight run.

<p align="center"><img src="results/figures_2026-12-16/fig6_real_gap_and_collisions.png" width="95%" alt="Simulation completion as a fraction of recorded real traffic and collision counts"></p>

### How this run was performed

1. A 50-trial calibration search produced the universal profile saved at [`results/gcp_run_2026-12-16/calibration/universal_profile.json`](results/gcp_run_2026-12-16/calibration/universal_profile.json). Its tuning record is [`tuning_log.jsonl`](results/gcp_run_2026-12-16/calibration/tuning_log.jsonl).
2. The benchmark ran each of four controllers on each of four flights, using the full recording and the same calibrated profile: 16 runs total. Controller metrics, per-frame logs, and EKF parameter histories are saved under [`results/gcp_run_2026-12-16/benchmark/`](results/gcp_run_2026-12-16/benchmark/).
3. The run also saved its command script, console log, and source commit in [`results/gcp_run_2026-12-16/logs/`](results/gcp_run_2026-12-16/logs/). The benchmark summary reports about 2,482 seconds of benchmark wall time.
4. It ran on a temporary Google Cloud VM that was deleted after results were copied back. The recorded cost was about $3. The archive and file checksums are [`results_gcp.tgz`](results/gcp_run_2026-12-16/results_gcp.tgz) and [`SHA256SUMS`](results/gcp_run_2026-12-16/SHA256SUMS).
5. Figures in this README were regenerated locally from the saved benchmark with:

```bash
python3 experiments/generate_figures.py \
  --bench-dir results/gcp_run_2026-12-16/benchmark \
  --out-dir results/figures_2026-12-16
```

The figure generator writes six plots and a CSV of plotted values. The new figures are kept separate from both the archived GCP bundle and the repository's older `results/figures/` directory.

### Issues to resolve before stronger claims

- Some approaches wait too long at red under H-QC-MPC.
- The clearance phase does not finish early when the conflict area is empty.
- EKF estimates can move to configured parameter limits, and the EKF variant underperformed H-QC-MPC on completed vehicles in all four flights.
- The simulation completes fewer vehicles than the recorded junction and has nonzero collision counts.

These are current limitations visible in the saved run. The results are exploratory simulation findings, not evidence of deployment readiness.

---

## 🚀 Quickstart Guide

### 1. Installation
```bash
git clone https://github.com/Sharkyii/Hetero-Traffic-Control.git
cd Hetero-Traffic-Control
pip install -r requirements.txt
```

### 2. Verify Test Suite (26 Passed)
```bash
python main.py --test
# or directly with pytest:
pytest tests/
```

### 3. Interactive Visual Simulation with Real-Time HUD
Launch the real-time Pygame simulator featuring an interactive live queue HUD and signal phase displays:
```bash
python main.py --sim --flight flight_dji0003_13_5
```

### 4. Headless Dual-Model Comparison
Compare Model 1 (Pure H-QC-MPC) vs. Model 2 (H-QC-MPC + Dual-EKF) head-to-head on any flight recording:
```bash
python main.py --eval --flight flight_dji0003_13_5 --frames 500
```

### 5. Benchmark Suite
Run simulations across datasets with the selected number of workers:
```bash
python main.py --benchmark --workers 16
```

### 6. Regenerate the dated benchmark figures
Render figures from the saved 2026-12-16 run without using the default benchmark directory:
```bash
python3 experiments/generate_figures.py \
  --bench-dir results/gcp_run_2026-12-16/benchmark \
  --out-dir results/figures_2026-12-16
```

---

## 📂 Repository Directory Structure

```
Hetero-Traffic-Control/
├── controllers/                          # Macroscopic traffic signal controllers
│   ├── baseline_max_pressure.py          # Classical Heterogeneous Max-Pressure (Lioris et al., 2016)
│   ├── max_pressure.py                   # Proposed Heterogeneous Queue-Clearing MPC (H-QC-MPC)
│   └── phase_scheduler.py                # IRC 4-phase cyclic and actuated stage schedules
├── models/                               # Microscopic car-following & driver learning models
│   ├── idm.py                            # Numerically stable Intelligent Driver Model (Treiber et al., 2000)
│   ├── potential_fields.py               # Solenoidal driving forces & lateral boundary wall repulsion
│   ├── vehicle_classifier.py             # Empirical priors & multi-objective trajectory loss
│   └── vehicle_learner.py                # Online zero-allocation Dual-EKF parameter learner
├── simulation/                           # Physics simulation engine & visualizer
│   ├── config.py                         # Physical constants, road topology & IRC vehicle dimensions
│   ├── data_loader.py                    # Drone CSV trajectory parser with temporal index caching
│   ├── junction_sim.py                   # Pygame visual simulation loop with real-time HUD
│   ├── road_geometry.py                  # Bezier curve transit, boundary clamping & collision mechanics
│   ├── segment_evaluator.py              # Offline single-polygon trajectory replay evaluator
│   └── visualizer.py                     # Visualizer integration & real-time telemetry rendering
├── calibration/                          # Offline optimization & parameter space management
│   ├── force_optimizer.py                # Multi-objective parameter search using empirical drone priors
│   ├── horizon_optimizer.py              # Lookahead prediction horizon sensitivity optimizer (tau = 1s..10s)
│   ├── param_profile.py                  # Parameter profile persistence & runtime injection
│   ├── param_space.py                    # Parameter bounds & definitions
│   └── profiles/                         # Master calibrated parameter profiles (JSON)
├── experiments/                          # Headless evaluation, benchmarks & figure generators
│   ├── batch_evaluate.py                 # Multi-flight batch evaluation runner
│   ├── evaluate_flight.py                # Head-to-head dual model evaluation pipeline
│   ├── generate_figures.py               # 300 DPI publication figure generator
│   └── run_monte_carlo.py                # Multi-core parallel Monte Carlo benchmark suite
├── data/                                 # Empirical trajectory data & metadata
│   ├── metadata/                         # Intersection polygon boundaries & turning movement ratios
│   └── trajectories/                     # Git-LFS tracked drone trajectory recordings (.csv)
├── results/                              # Output metrics, benchmark logs & publication figures
│   ├── figures_2026-12-16/               # Figures generated from the latest saved benchmark
│   ├── gcp_run_2026-12-16/               # Calibration, benchmark, logs, archive and checksums
│   └── logs/                             # Per-run metrics and parameter traces
├── tests/                                # Automated verification test suite (26 unit tests)
│   ├── test_hetero_maxpressure.py        # Validates Max-Pressure, PCU weighting & turning estimation
│   ├── test_hetero_qc_controller.py      # Validates exhaustive clearing & dynamic box clearance
│   ├── test_vehicle_online_learner.py    # Validates Dual-EKF parameter convergence & speed
│   └── test_verified_fixes.py            # Regression test suite for junction collision mechanics
├── .gitattributes                        # Git LFS tracking rules for trajectory datasets
├── .gitignore                            # Python, Pygame, and log exclusion patterns
├── LICENSE                               # MIT License
├── main.py                               # Unified entrypoint CLI
├── README.md                             # Academic project documentation
└── requirements.txt                      # Python dependencies
```

---

## 📚 References and Theoretical Foundations

* **Adaptive Max-Pressure Signal Control:**  
  Lioris, J., Kurzhanskiy, A. A., & Varaiya, P. (2016). *Adaptive max pressure control of network of signalized intersections*. IFAC-PapersOnLine, 49(22), 19-24.
* **Intelligent Driver Model (IDM):**  
  Treiber, M., Hennecke, A., & Helbing, D. (2000). *Congested traffic states in empirical observations and microscopic simulations*. Physical Review E, 62(2), 1805.
* **Indian Roads Congress (IRC) Traffic Standards:**  
  Indian Roads Congress (IRC: 106-1990). *Guidelines for Capacity of Urban Roads in Plain Areas*.

---

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
