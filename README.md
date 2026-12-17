# Empirical Traffic Modelling and Adaptive Signal Control

This project simulates a busy, lane-free Indian junction and tests traffic-signal controllers on it. The simulation is built from drone recordings of the real junction, in which every vehicle was tracked from above. Each simulated vehicle enters where and when the real vehicle entered, and heads for the exit it really took.

There are three distinct recordings: `0005_21_8` (80 s), `0007` (125 s) and `003_21_8` (352 s). A fourth file, `0003_13_5`, turned out to be the first 145 s of `003_21_8` (597 of 602 vehicle positions are identical), so it is left out of every result below.

Four signal controllers are compared:

| Controller | How it decides |
| --- | --- |
| Fixed-time | Each arm gets 20 s of green in turn, followed by 6 s of all-red. |
| Max-pressure | Gives green to the arm with the largest weighted queue. |
| H-QC-MPC (this work) | Keeps an arm green until its queue is cleared, then picks the busiest arm next. |
| H-QC-MPC + EKF (this work) | The same controller, with an online filter that learns each driver's behaviour from the drone data. |

Only one arm has green at a time, and a red light is a hard stop. Each vehicle knows only its exit and follows a smooth curved path to it. Vehicles push sideways on each other and on the road edges, as in real lane-free traffic. Vehicles that used the free-left slip roads in the video do the same in the simulation, since they never enter the junction box.

All results below come from one run on 17 December 2026. They are stored in `results/gcp_run_2026-12-17/`.

<p align="center">
  <img src="docs/real_vs_sim.png" width="100%" alt="The drone recording (left) and the simulation (right) of flight 003 at 99.5 s, side by side">
</p>

*Flight 003 at 99.5 s. Left: the real vehicles from the drone recording. Right: the simulation (H-QC-MPC drivers, calibrated profile, real signal replayed). By this point 174 vehicles had entered the junction box in the video and 177 in the simulation. The left panel shows more vehicles because it also draws tracked vehicles further down the exit roads and outside the modelled roads; the simulation removes a vehicle once it reaches its exit.*

## Results

### 1. The real signal, read from the video

The recordings contain no signal data, so the signal was read from the traffic itself. A vehicle crosses its stop line into the junction box only when its arm has green. Grouping the box entries by arm and time therefore gives each green period. Slip-road vehicles are ignored because they do not wait for the signal.

| Arm | Mean green | Range | Complete greens observed |
| --- | ---: | ---: | ---: |
| 2 | 37.1 s | 33.3 to 39.0 s | 3 |
| 8 | 31.3 s | 27.3 to 35.5 s | 4 |
| 6 | 48.5 s | 47.5 to 49.5 s | 2 |
| 4 | 32.5 s | 31.3 to 33.8 s | 2 |

- The arms always follow the same order: 2, then 8, then 6, then 4. One full cycle takes about 150 s.
- There is almost no all-red between greens: 0.16 s on average. About 20% of box entries come from an arm whose green has just ended, as the last vehicles of a platoon keep moving.
- Greens cut off by the start or end of a recording are not counted.

### 2. Calibration in the main simulator

The driver parameters were fitted inside the full simulator, with the real signal replayed. The simulation was restarted from the real state at many points: every 5 s of every recording, 103 starting points in all. Every second starting point was used for fitting (52); the others were kept aside for testing (51).

Only the six parameters that affect the simulator were tuned: four of the car-following model and two of the road-edge force. The fit minimises two errors equally, each relative to its starting value:

1. how far simulated vehicles end up from the same vehicles in the video over 1 to 10 s;
2. how many vehicles cross the stop line, compared with the video.

Position error alone was not used, because fitting to it made drivers slower and worsened the stop-line count.

| Parameter | Before | After |
| --- | ---: | ---: |
| Maximum acceleration `IDM_A` | 1.12 m/s² | 0.62 m/s² |
| Comfortable braking `IDM_B` | 2.33 m/s² | 1.29 m/s² |
| Time headway `IDM_T` | 1.20 s | 0.25 s |
| Minimum gap `IDM_S0` | 0.94 m | 0.10 m |
| Road-edge force strength | 1094 | 117 |
| Road-edge force range | 0.91 m | 0.33 m |

On the fitting windows, the stop-line count error fell by 25% (from 5.9 to 4.5 vehicles) while the position error stayed at 3.7 m. All values are within their allowed ranges. The very short headway and gap match dense traffic dominated by two-wheelers.

### 3. Result 1: how closely the simulation follows the video over 1 to 10 s

For each of the 51 test windows, the simulation was started from the real state, given the real signal, and compared with the video 1 to 10 s later. The figures are means over the windows. The stay-still reference is the position error of a guess that no vehicle moves.

<p align="center">
  <img src="results/gcp_run_2026-12-17/drift/fig_drift_1_10s.png" width="100%" alt="Simulation against video at horizons of 1 to 10 seconds for six measures">
</p>

H-QC-MPC drivers with the calibrated profile (real / simulated):

| Horizon | Crossed the stop line | Queued vehicles | Mean approach speed | Density (veh per 100 m) | Position error | Stay-still error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 s | 2.9 / 1.8 | 164 / 161 | 0.60 / 0.79 m/s | 99 / 98 | 0.5 m | 0.8 m |
| 2 s | 5.7 / 4.2 | 163 / 106 | 0.61 / 0.96 m/s | 99 / 98 | 1.2 m | 1.5 m |
| 5 s | 13.9 / 11.0 | 163 / 140 | 0.63 / 0.89 m/s | 100 / 101 | 3.4 m | 3.7 m |
| 10 s | 28.1 / 21.5 | 166 / 171 | 0.59 / 0.61 m/s | 101 / 105 | 6.5 m | 7.2 m |

Error at 10 s for each setup (percentage difference of the means):

| Setup | Crossed the stop line | Queue | Speed | Density | Rush (PCU) | Position error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H-QC-MPC, calibrated profile | -23% | +3% | +3% | +3% | +2% | 6.5 m |
| H-QC-MPC, previous profile | -40% | +24% | -48% | +6% | +5% | 6.9 m |
| H-QC-MPC + EKF, calibrated profile | -43% | +18% | -33% | +6% | +5% | 6.5 m |

What this shows:

- Calibration closes most of the gap for H-QC-MPC drivers. At 10 s, queue, speed, density and rush are within 3% of the video, and the stop-line shortfall drops from 40% to 23%.
- Part of that improvement comes from a start-up surge. In the first 2 to 5 s, calibrated vehicles move off faster than real ones (0.96 against 0.61 m/s), so the queue briefly drops well below the real one before recovering. The 10 s match is therefore partly a balance of early overshoot and later slowing, not a close match throughout.
- Calibration makes almost no difference to the EKF model. Its online filter learns each driver's parameters and overrides the fitted values. It settles on slower drivers, and the model still lets through about 43% fewer vehicles than the video.
- Every setup predicts positions better than assuming no vehicle moves, by 0.3 to 0.7 m at 10 s.

### 4. Result 2: the best green time for each arm

A fixed cycle was used in the real order (2, 8, 6, 4), with 3 s of all-red between greens. Every plan was run over all three recordings with the H-QC-MPC drivers and the calibrated profile. The score is the mean time each vehicle spends in the system. A plan counts only if it completes at least as many vehicles as the real greens do.

- **Round 1** changed one arm at a time, to 0.5, 0.75, 1.25, 1.5 or 2 times its real green.
- **Round 2** combined the best change for each arm and refined that plan.

<p align="center">
  <img src="results/gcp_run_2026-12-17/green_search/fig_green_search.png" width="100%" alt="Mean time in system when each arm's green is changed alone, and the best green per arm against the real and Webster greens">
</p>

| Plan | Arm 2 | Arm 8 | Arm 6 | Arm 4 | Cycle | Mean time in system | Vehicles completed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Real signal, replayed as in the video | varies | varies | varies | varies | about 150 s | **86.6 s** | **967** |
| Best fixed plan found | 17.8 s | 28.9 s | 47.8 s | 31.4 s | 138 s | 88.6 s | 915 |
| Real mean greens as a fixed plan | 35.5 s | 28.9 s | 47.8 s | 31.4 s | 156 s | 93.9 s | 852 |
| Webster's method | 38.0 s | 43.5 s | 55.3 s | 23.2 s | 172 s | 92.1 s | 856 |

The video itself completed 1,191 vehicles across the three recordings.

What this shows:

- **The real signal beats every fixed plan tested.** The real greens change from cycle to cycle with the traffic, and that works better than any single fixed setting.
- The best fixed plan halves arm 2's green. It improves the mean time in system by about 6% over the real mean greens used as a fixed plan.
- **The ranking among the top plans is not reliable.** In round 1, the effect of each arm's green is jagged rather than smooth; for example, doubling arm 4's green beats raising it by a quarter. Differences of 2 to 3 s are within the simulation's run-to-run sensitivity, so these plans cannot be separated.
- Two patterns hold across the whole search:
  - shorter cycles, about 135 to 150 s, do better than the real 156 s;
  - lengthening any arm beyond 1.25 times its real green makes things worse.
- **Webster's method has no valid solution here.** The arms' flow ratios add up to 1.10, meaning the junction is at or above saturation, so its cycle length is infinite. Capped at 180 s, it still does worse than the best plans.
- Round 2 started from the combined plan, which did worse than the single best change (93.6 s), and found nothing better than the round 1 winner.

### 5. Controllers over the full recordings

Each controller ran over the full length of each recording, with green limited to at most 20 s, using the calibrated profile. The table counts vehicles that crossed the junction and reached their exit road; the mean time in the system is in brackets.

| Recording (length) | Real junction | Fixed-time | Max-pressure | H-QC-MPC | H-QC-MPC + EKF |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0005_21_8 (80 s) | 137 (41.8 s) | 81 (44.7 s) | 126 (42.2 s) | 117 (42.3 s) | 103 (44.3 s) |
| 0007 (125 s) | 258 (51.3 s) | 157 (62.4 s) | 140 (62.8 s) | 147 (62.1 s) | 86 (66.8 s) |
| 003_21_8 (352 s) | 796 (104.2 s) | 478 (139.5 s) | 550 (129.1 s) | 515 (131.6 s) | 390 (154.8 s) |
| Total | 1,191 | 716 | 816 | 779 | 579 |

- Max-pressure completes the most vehicles overall, then H-QC-MPC, then fixed-time.
- H-QC-MPC beats fixed-time on two of the three recordings. With three recordings, no difference between controllers is statistically meaningful.
- The EKF model completes the fewest vehicles on every recording, in line with its slow discharge in Result 1.
- Every controller completes 49% to 69% of the real total. With the real signal replayed instead, the simulation completes 81% (967 of 1,191). So about 19 points of the gap come from the simulated drivers, and the rest from the controllers' 20 s green limit and their switching.

## Known limitations

1. **Discharge is still too slow.** Even after calibration, the simulation lets 23% fewer vehicles cross the stop line within 10 s than the video does, and 43% fewer for the EKF model. This limits every comparison above, including the best green times.
2. **Start-up surge.** The calibrated drivers move off a stop line faster than real drivers for the first few seconds.
3. **The EKF learner works against calibration.** It overrides the fitted parameters and makes drivers slower.
4. **Run-to-run sensitivity.** Small changes in the signal plan can shift outcomes by a few seconds, more than the gaps between the best plans.
5. **Few recordings.** Three recordings, 557 s in total, cover only two complete green periods for arms 4 and 6.
6. **Collisions.** Between 0 and 9 vehicle overlaps occur inside the box per full-recording run, most often on recording 0007.

## Reproducing the results

Install the dependencies and run the tests:

```bash
git clone https://github.com/Sharkyii/Hetero-Traffic-Control.git
cd Hetero-Traffic-Control
pip install -r requirements.txt
pytest -q tests/
```

Watch the simulation next to the drone recording. SPACE pauses, the right arrow steps one frame while paused, + and - change the speed, I shows vehicle IDs, and Q quits:

```bash
python3 simulation/compare_viewer.py --source flight_dji003_21_8 --model model1_h_qc_mpc --signal real \
    --profile results/gcp_run_2026-12-17/calibration/calibrated_profile.json
```

Watch one model on its own:

```bash
python3 simulation/visualizer.py --source flight_dji0005_21_8 --model model1_h_qc_mpc
```

The viewers use `calibration/profiles/universal_profile.json` unless `--profile` is given. That file is an earlier fit and is not the calibrated profile above.

Run the study step by step. Each step writes to a new folder, `results/signal_study/`:

```bash
python3 experiments/real_signal_timings.py                    # Section 1
python3 experiments/calibrate_main_sim.py --workers 8         # Section 2
python3 experiments/drift_study.py \
    --calibrated results/signal_study/calibration/calibrated_profile.json \
    --windows results/signal_study/calibration/windows.json   # Section 3
python3 experiments/green_search.py \
    --profile results/signal_study/calibration/calibrated_profile.json \
    --real-signal results/signal_study/real_signal            # Section 4
python3 experiments/run_monte_carlo.py --out-dir results/signal_study/benchmark \
    --profile results/signal_study/calibration/calibrated_profile.json   # Section 5
```

The full study took about 4 hours on a 32-core cloud machine. The scripts in `scripts/gcp/` create the machine, run every step, copy the results back, check them against their checksums, and delete the machine.

## Where the results are stored

Everything is in `results/gcp_run_2026-12-17/`:

| Folder | Contents |
| --- | --- |
| `real_signal/` | Green periods read from the video, per recording and per arm (Section 1). |
| `calibration/` | The calibrated profile, the search history and the fitting and test windows (Section 2). |
| `drift/` | Simulation against video at 1 to 10 s, per window, per horizon and per recording (Section 3). |
| `green_search/` | Every green plan tested and its result per recording (Section 4). |
| `benchmark/` | Full-recording runs of every controller (Section 5). Its summary statistics also include the duplicate recording `0003_13_5`; the table above leaves it out. |
| `logs/` | Logs of every step. |

`SHA256SUMS` lists a checksum for every file, except `logs/run_all.log`, which was still being written when the sums were taken.

## Repository layout

```
controllers/    signal controllers (fixed-time, max-pressure, H-QC-MPC, signal replay)
models/         driver behaviour (car-following model, forces, vehicle classes, EKF learner)
simulation/     junction geometry, vehicle movement, data loading, real-signal reading, viewers
calibration/    parameter definitions and fitted profiles
experiments/    calibration, accuracy study, green search, benchmark and figure scripts
data/           drone trajectories and junction geometry
scripts/gcp/    cloud run scripts
results/        saved outputs
docs/           images used in this README
tests/          automated tests
main.py         command-line entry point
```

## References

- Lioris, J., Kurzhanskiy, A. A., and Varaiya, P. (2016). Adaptive max pressure control of network of signalized intersections. IFAC-PapersOnLine, 49(22), 19-24.
- Treiber, M., Hennecke, A., and Helbing, D. (2000). Congested traffic states in empirical observations and microscopic simulations. Physical Review E, 62(2), 1805.
- Webster, F. V. (1958). Traffic signal settings. Road Research Technical Paper No. 39, Road Research Laboratory, London.
- Indian Roads Congress (IRC 106-1990). Guidelines for Capacity of Urban Roads in Plain Areas.
