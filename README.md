# Empirical Traffic Modelling and Adaptive Signal Control

This project simulates a busy, lane-free Indian junction and tests traffic-signal controllers on it. The simulation is built from drone recordings of the real junction: four flights in which every vehicle was tracked from above. Each simulated vehicle enters where and when the real vehicle entered, and heads for the exit it really took.

Four signal controllers are compared:

| Controller | How it decides |
| --- | --- |
| Fixed-time | Each arm gets 20 s of green in turn, followed by 6 s of all-red. |
| Max-pressure | Gives green to the arm with the largest weighted queue. |
| H-QC-MPC (this work) | Keeps an arm green until its queue is cleared, then picks the busiest arm next. |
| H-QC-MPC + EKF (this work) | The same controller, with an online filter that learns each driver's behaviour from the drone data. |

The junction follows two rules. Only one arm has green at a time, and a red light is a hard stop. Each vehicle knows only its exit lane and follows a smooth curved path to it. Vehicles that turned left on the free-left slip roads in the video do the same in the simulation, since they never enter the junction box.

All results below are from 16 December 2026.

## Results

### 1. Vehicles completing a crossing over each full flight

Each controller ran over the full length of every flight, with green limited to at most 20 s. The table counts the vehicles that crossed the junction and reached their exit road. The mean time each vehicle spent in the system is shown in brackets.

| Flight (length) | Real junction | Fixed-time | Max-pressure | H-QC-MPC | H-QC-MPC + EKF |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0003_13_5 (145 s) | 264 (71.3 s) | 149 (79.6 s) | 199 (76.7 s) | 171 (78.6 s) | 165 (78.8 s) |
| 0005_21_8 (80 s) | 137 (41.8 s) | 77 (45.9 s) | 99 (44.2 s) | 100 (44.6 s) | 80 (45.6 s) |
| 0007 (125 s) | 212 (51.2 s) | 120 (61.6 s) | 133 (58.8 s) | 117 (61.9 s) | 110 (62.7 s) |
| 003_21_8 (352 s) | 876 (112.2 s) | 485 (152.8 s) | 559 (145.7 s) | 528 (148.9 s) | 519 (151.7 s) |
| Total | 1,489 | 831 | 990 | 916 | 874 |

<p align="center">
  <img src="results/figures_2026-12-16/fig1_throughput_comparison.png" width="85%" alt="Vehicles completing a crossing per flight for each controller, with the real count marked">
</p>

What this shows:

- H-QC-MPC moves more vehicles than fixed-time on three of the four flights, about 21 more per flight on average. With only four flights the difference is not statistically significant (p = 0.11).
- Max-pressure moves the most vehicles on three of the four flights. On these results it outperforms H-QC-MPC.
- Adding the EKF driver learner lowers throughput on every flight compared with H-QC-MPC alone.
- Every controller moves between 52% and 75% of the vehicles the real junction moved. The simulated junction drains more slowly than the real one, which limits how far these comparisons can be pushed.

### 2. Effect of the maximum green time

The same runs were repeated with the maximum green time set to each value from 1 s to 10 s, and to the current 20 s. The table gives the total vehicles completed across all four flights.

| Maximum green | 1 s | 2 s | 3 s | 4 s | 5 s | 6 s | 7 s | 8 s | 9 s | 10 s | 20 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed-time | 339 | 502 | 568 | 623 | 650 | 672 | 713 | 755 | 763 | 785 | 831 |
| Max-pressure | 329 | 502 | 570 | 639 | 670 | 729 | 774 | 801 | 839 | 872 | 990 |
| H-QC-MPC | 339 | 445 | 496 | 562 | 610 | 644 | 705 | 716 | 743 | 778 | 916 |
| H-QC-MPC + EKF | 356 | 417 | 478 | 532 | 575 | 588 | 602 | 669 | 676 | 701 | 874 |

Throughput rises steadily with longer green for every controller, and 20 s is better than any value up to 10 s. This is expected. Every change of green costs 6 to 8 s of all-red while the junction box clears, so short greens spend most of the cycle with no arm moving. The sweep therefore does not identify a best green time below 20 s. It shows only that, at this junction, switching often is costly.

### 3. How closely the simulation follows the real junction in its first 10 seconds

At the start of each flight the simulation and the real junction are in the same state. The table compares them second by second over the first 10 s, for H-QC-MPC, averaged over the four flights. Position error is the average distance between each simulated vehicle and the same vehicle in the video.

| Time | Crossed the stop line (real / sim) | Queued vehicles (real / sim) | Mean approach speed, m/s (real / sim) | Position error |
| ---: | ---: | ---: | ---: | ---: |
| 1 s | 2.3 / 4.0 | 87 / 96 | 1.11 / 0.84 | 0.5 m |
| 2 s | 5.8 / 4.8 | 91 / 104 | 1.05 / 0.80 | 0.9 m |
| 4 s | 14.0 / 6.8 | 99 / 114 | 0.91 / 0.82 | 1.8 m |
| 6 s | 20.3 / 10.0 | 105 / 122 | 0.82 / 0.74 | 2.6 m |
| 8 s | 24.0 / 14.8 | 105 / 130 | 0.88 / 0.66 | 3.4 m |
| 10 s | 30.8 / 17.8 | 112 / 136 | 0.79 / 0.61 | 4.2 m |

Within 10 s the simulation lets through about 40% fewer vehicles than the real junction, its queues grow faster, and the average position error reaches about 4 m. The gap opens in the first few seconds, so it comes from how quickly simulated vehicles start and move off, not from the signal plan.

This comparison only covers the start of each flight. Later in a flight the simulation and reality have diverged, so comparing them at the same clock time measures the error built up over the whole run, not short-term accuracy. A proper test of the model's 1 to 10 s predictions, restarting the simulation from the real state at many points in each flight, is the next planned step.

## Known limitations

1. **Slow discharge.** Simulated vehicles leave the stop line more slowly than real ones. This is the main cause of the gap between the simulation and the real junction.
2. **Long clearance.** The junction box is about 40 m across and rarely empties within 6 s. H-QC-MPC's all-red clearance therefore usually runs to its 8 s limit and costs more time per switch than fixed-time's 6 s.
3. **Waiting arms.** H-QC-MPC can keep other arms on red for a long time while it clears one queue.
4. **Driver learner.** The online EKF often pushes driver parameters to their allowed limits, and it reduces throughput on all four flights.
5. **Collisions.** Between 0 and 6 vehicle overlaps occur inside the box per run, mostly on the longest flight.

## Reproducing the results

Install the dependencies and run the tests:

```bash
git clone https://github.com/Sharkyii/Hetero-Traffic-Control.git
cd Hetero-Traffic-Control
pip install -r requirements.txt
pytest -q tests/
```

Watch the simulation live. SPACE pauses, P shows or hides the vehicle paths, + and - change the speed, and Q quits:

```bash
python3 simulation/visualizer.py --source flight_dji0005_21_8 --model model1_h_qc_mpc
```

Run the full benchmark from Section 1 and redraw its figure:

```bash
python3 main.py --benchmark --workers 16
python3 experiments/generate_figures.py --bench-dir results/gcp_run_2026-12-16/benchmark --out-dir results/figures_2026-12-16
```

Run the green-time sweep from Sections 2 and 3:

```bash
python3 experiments/interval_green_drift.py --workers 16 --out-dir results/interval_green_drift
```

The full benchmark and sweep need a lot of memory. They were run on a 32-core, 128 GB cloud machine.

## Where the results are stored

| Folder | Contents |
| --- | --- |
| `results/gcp_run_2026-12-16/` | Calibrated driver parameters and the full benchmark (Section 1). |
| `results/interval_green_drift/` | Green-time sweep and first-10-second comparison (Sections 2 and 3). |
| `results/figures_2026-12-16/` | Figures. |

Each results folder includes a `SHA256SUMS` file for checking the files.

## Repository layout

```
controllers/    signal controllers (fixed-time, max-pressure, H-QC-MPC)
models/         driver behaviour (car-following model, forces, vehicle classes, EKF learner)
simulation/     junction geometry, vehicle movement, data loading, live viewer
calibration/    fitting driver parameters to the drone data
experiments/    benchmark, green-time sweep and figure scripts
results/        saved outputs
tests/          automated tests
main.py         command-line entry point
```

## References

- Lioris, J., Kurzhanskiy, A. A., and Varaiya, P. (2016). Adaptive max pressure control of network of signalized intersections. IFAC-PapersOnLine, 49(22), 19-24.
- Treiber, M., Hennecke, A., and Helbing, D. (2000). Congested traffic states in empirical observations and microscopic simulations. Physical Review E, 62(2), 1805.
- Indian Roads Congress (IRC 106-1990). Guidelines for Capacity of Urban Roads in Plain Areas.
