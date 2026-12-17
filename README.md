# Empirical Traffic Modelling and Adaptive Signal Control

This project simulates a busy, lane-free Indian junction and tests traffic-signal controllers on it. The simulation is built from drone recordings of the real junction, in which every vehicle was tracked from above. Each simulated vehicle enters where and when the real vehicle entered, and heads for the exit it really took.

All results below come from one run on 17 December 2026. They are stored in `results/gcp_run_2026-12-17/`.

<p align="center">
  <img src="docs/real_vs_sim.png" width="100%" alt="The drone recording (left) and the simulation (right) of flight 003 at 99.5 s, side by side">
</p>

*Recording 003 at 99.5 s. Left: the real vehicles from the drone recording. Right: the simulation, with the calibrated driver settings and the real signal replayed. By this point 174 vehicles had entered the junction box in the video and 177 in the simulation. The left panel shows more vehicles because it also draws tracked vehicles further down the exit roads and outside the modelled roads; the simulation removes a vehicle once it reaches its exit.*

## Key findings

1. **The real signal follows a fixed order.** The arms get green in the order 2, 8, 6, 4, with greens of about 31 to 49 s and a cycle of about 150 s (Section 1).
2. **After calibration, the simulation follows the video closely for 10 s.** For H-QC-MPC drivers, queues, speeds and densities at 10 s are within 3% of the video. The simulation still lets 23% fewer vehicles cross the stop line (Section 3).
3. **The real signal beats every fixed green plan tested.** The best fixed plan, with arm 2's green halved, cuts the average time a vehicle spends at the junction by about 6% compared with the real greens used as a fixed plan. The gaps between the top plans are within the simulation's noise (Section 4).
4. **Max-pressure moves the most vehicles of the four controllers**, then H-QC-MPC, then fixed-time. The EKF driver learner moves the fewest (Section 5).
5. **The main weakness is slow discharge.** Simulated vehicles leave the stop line more slowly than real ones. This limits every comparison in this README (Known limitations).

## The data

There are three distinct drone recordings of the same junction:

| Recording | Length | Vehicles that entered |
| --- | ---: | ---: |
| `0005_21_8` | 80 s | 405 |
| `0007` | 125 s | 549 |
| `003_21_8` | 352 s | 1,222 |

- Every vehicle's position was recorded 4 times per second, so the simulation also moves in steps of 0.25 s.
- A fourth file, `0003_13_5`, turned out to be the first 145 s of `003_21_8`: 597 of 602 vehicle positions are identical. It is left out of every result below.
- The trajectories were rebuilt from the original annotations with pedestrians removed and every vehicle kept (`data/trajectories_v2`). The first conversion had kept pedestrians in three recordings and dropped some cars or auto-rickshaws in two.

## How the simulation works

**The junction.** Four approach roads (arms 2, 4, 6 and 8) lead to a central junction box, and four exit roads (1, 3, 5 and 7) lead away. Each arm has a stop line in front of the box. Some arms also have a free-left slip road that bypasses the box.

**Vehicles.** Each real vehicle appears in the simulation at the same moment and place as in the video, with its real speed, real size and real destination. Vehicles are grouped by their measured length:

| Class | Length | Examples | PCU used by the controllers | PCU used for measures (IRC 106) |
| --- | --- | --- | ---: | ---: |
| Small | under 2 m | motorcycles, scooters, bicycles | 0.4 | 0.5 |
| Medium | 2 to 5.5 m | auto-rickshaws, cars, small vans | 1.0 | 1.0 |
| Large | over 5.5 m | buses, trucks | 2.8 | 2.5 |

PCU (passenger car unit) is a standard way to count mixed traffic in cars: a bus counts as several cars and a scooter as part of one. The controllers use their own weights. The rush measure in Section 3 and Webster's method in Section 4 use the Indian Roads Congress values (IRC 106-1990).

**How vehicles move.** There are no lanes. Each vehicle:

- **follows the vehicle ahead** using the Intelligent Driver Model: it speeds up towards its desired speed and brakes to keep a safe gap that grows with speed;
- **is pushed sideways** by nearby vehicles and by the road edges, so vehicles squeeze past each other and fill gaps as they do in the video;
- **crosses the box on a smooth curve** from its stop line to its real exit road;
- **takes the slip road** if the real vehicle did. These vehicles never wait for the signal.

**The signal.** Only one arm has green at a time, and a red light is a hard stop at the stop line. Between greens there is an all-red period while vehicles still in the box clear it.

## The four signal controllers

| Controller | How it decides |
| --- | --- |
| Fixed-time | Each arm gets 20 s of green in turn, followed by 6 s of all-red. |
| Max-pressure | It measures each arm's "pressure": its queue in car units, minus the traffic already queued on the exits it feeds. The arm with the highest pressure gets green, for 2 to 20 s depending on the pressure. Green ends early once the queue is gone. 6 s of all-red follows. |
| H-QC-MPC (this work) | It keeps an arm green until its queue has cleared, up to 20 s. It switches earlier if another arm has 10 car units waiting while its own queue is almost empty. The waiting arm with the highest pressure gets green next. All-red ends as soon as the box is empty: at least 0.5 s, at most 8 s. |
| H-QC-MPC + EKF (this work) | The same controller. An online filter (an extended Kalman filter, EKF) adjusts each driver's headway, acceleration and minimum gap from how that real driver behaved. |

## Results

### 1. The real signal, read from the video

**Why it has to be read from the traffic.** The recordings contain no signal data. However, a vehicle only crosses its stop line into the box when its arm has green, so the box entries reveal the signal.

**How it is read** ([simulation/real_signal.py](simulation/real_signal.py)):

1. List every real vehicle that crossed its stop line into the box, with the time and its arm. Slip-road vehicles are ignored because they do not wait for the signal.
2. At each moment, the arm with the most box entries within 3 s either side is taken to have green.
3. A run of moments with the same arm is one green period. A run with fewer than 3 entries of its own is too small to be a real green and is merged into its neighbours.
4. Each green starts 2 s before its first box entry, because the first vehicle needs about 1 to 2 s to reach the box after the light turns green. It ends 1 s after the last entry.
5. A green that touches the start or end of a recording is cut off, so its length is not counted.

**Result:**

| Arm | Mean green | Range | Complete greens observed |
| --- | ---: | ---: | ---: |
| 2 | 37.1 s | 33.3 to 39.0 s | 3 |
| 8 | 31.3 s | 27.3 to 35.5 s | 4 |
| 6 | 48.5 s | 47.5 to 49.5 s | 2 |
| 4 | 32.5 s | 31.3 to 33.8 s | 2 |

- The arms always follow the same order: 2, then 8, then 6, then 4. One full cycle takes about 150 s.
- There is almost no all-red between greens: 0.16 s on average.
- About 20% of box entries come from an arm whose green has just ended, as the last vehicles of a group keep moving.
- Limitation: an arm with green but nobody waiting sends no vehicles into the box and looks red, so these greens are lower limits when traffic is light.

### 2. Calibration: fitting the driver settings

**What is tuned.** Six settings control how simulated drivers behave:

| Setting | Meaning | Before | After |
| --- | --- | ---: | ---: |
| `IDM_A` | Maximum acceleration | 1.12 m/s² | 0.62 m/s² |
| `IDM_B` | Comfortable braking | 2.33 m/s² | 1.29 m/s² |
| `IDM_T` | Time gap kept to the vehicle ahead | 1.20 s | 0.25 s |
| `IDM_S0` | Minimum gap when stopped | 0.94 m | 0.10 m |
| Road-edge force strength | How hard the road edges push vehicles back | 1094 | 117 |
| Road-edge force range | How far from the edge that push is felt | 0.91 m | 0.33 m |

These are the only settings that change the main simulator's behaviour. "Before" is an earlier fit to individual approach roads (`calibration/profiles/segment_fit_2026-12-16.json`).

**How the fit works** ([experiments/calibrate_main_sim.py](experiments/calibrate_main_sim.py)):

1. **Test windows.** Every 5 s of every recording becomes a starting point, 103 in all. At each one the simulation is started from the real state: every vehicle is placed where it really was, with its real speed and direction, and the real signal is replayed. Every second window (52) is used for fitting; the other 51 are kept aside for testing in Section 3.
2. **Score.** Each window runs for 10 s and is compared with the video. The score adds two errors, each divided by its value at the starting settings, so both count equally:
   - **position error**: how far each simulated vehicle is from the same real vehicle, averaged over 1 to 10 s;
   - **stop-line error**: the difference between the simulated and real number of vehicles that crossed the stop line.

   The starting settings score 2.0; lower is better.
3. **Search.** Each round tries 32 random variations of the current best settings and keeps the best. If a round finds an improvement, the next round searches more widely; if not, more narrowly. There were 6 rounds, so 192 settings were tested, each on all 52 windows.

Position error alone was not used as the score. Fitting to it made drivers slower: vehicles that barely move have a small position error, but then too few vehicles cross the stop line.

**Result.** The score fell from 2.00 to 1.75. The stop-line error fell by 25% (from 5.9 to 4.5 vehicles per window) while the position error stayed at 3.7 m. All settings are within their allowed ranges. The very short time gap and minimum gap fit dense traffic dominated by two-wheelers.

### 3. Result 1: how closely the simulation follows the video over 1 to 10 s

**How the test works** ([experiments/drift_study.py](experiments/drift_study.py)). The 51 test windows from Section 2, which were not used for fitting, are run again. Each starts from the real state with the real signal replayed. After 1, 2, … 10 s the simulation is compared with the video, and the results are averaged over the windows.

**What is measured** (on the approach roads):

| Measure | Meaning |
| --- | --- |
| Crossed the stop line | Vehicles that entered the box since the window started. |
| Queued vehicles | Vehicles moving slower than 0.8 m/s. |
| Mean approach speed | Average speed of all vehicles on the approach roads. |
| Density | Vehicles per 100 m of approach road. |
| Rush | Total traffic on the approach roads, in car units (PCU). |
| Position error | Average distance between each simulated vehicle and the same real vehicle. |
| Stay-still error | The position error of a simple guess that no vehicle moves. A useful model must beat it. |

<p align="center">
  <img src="results/gcp_run_2026-12-17/drift/fig_drift_1_10s.png" width="100%" alt="Simulation against video at horizons of 1 to 10 seconds for six measures">
</p>

H-QC-MPC drivers with the calibrated settings (real / simulated):

| After | Crossed the stop line | Queued vehicles | Mean approach speed | Density | Position error | Stay-still error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 s | 2.9 / 1.8 | 164 / 161 | 0.60 / 0.79 m/s | 99 / 98 | 0.5 m | 0.8 m |
| 2 s | 5.7 / 4.2 | 163 / 106 | 0.61 / 0.96 m/s | 99 / 98 | 1.2 m | 1.5 m |
| 5 s | 13.9 / 11.0 | 163 / 140 | 0.63 / 0.89 m/s | 100 / 101 | 3.4 m | 3.7 m |
| 10 s | 28.1 / 21.5 | 166 / 171 | 0.59 / 0.61 m/s | 101 / 105 | 6.5 m | 7.2 m |

Error at 10 s for each setup (difference between the simulated and real averages):

| Setup | Crossed the stop line | Queue | Speed | Density | Rush | Position error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H-QC-MPC, calibrated settings | -23% | +3% | +3% | +3% | +2% | 6.5 m |
| H-QC-MPC, earlier settings | -40% | +24% | -48% | +6% | +5% | 6.9 m |
| H-QC-MPC + EKF, calibrated settings | -43% | +18% | -33% | +6% | +5% | 6.5 m |

What this shows:

- **Calibration closes most of the gap for H-QC-MPC drivers.** At 10 s, queue, speed, density and rush are within 3% of the video, and the stop-line shortfall drops from 40% to 23%.
- **Part of that improvement is a start-up surge.** In the first 2 to 5 s, calibrated vehicles move off faster than real ones (0.96 against 0.61 m/s). The queue briefly drops well below the real one, then recovers. So the 10 s match is partly early overshoot balanced by later slowing, not a close match throughout.
- **Calibration makes almost no difference to the EKF model.** Its filter adjusts each driver's settings and overrides the fitted values. It settles on slower drivers, and the model still lets 43% fewer vehicles through than the video.
- **Every setup predicts positions better than the stay-still guess**, by 0.3 to 0.7 m at 10 s.

### 4. Result 2: the best green time for each arm

#### Three ways green time is decided in this project

| Method | What decides the green | Looks at |
| --- | --- | --- |
| Real signal (Section 1) | Whatever the real junction did, read from the video. | Nothing to compute: it is measured. |
| Fixed plan search (this section) | One fixed green per arm, chosen so that vehicles spend the least total time at the junction. | The whole recording at once. |
| Adaptive controllers (Section 5) | Max-pressure and H-QC-MPC choose the next green from the queues at that moment. | Only the current moment. |

So the best green time below is **not** "the most vehicles moved" and **not** "the shortest queue right now". It is the fixed plan that keeps the **least traffic at the junction over the whole recording**, with the extra rule that it must move at least as many vehicles as the real greens do.

#### How a green plan is scored

A plan is one green length for each arm. The arms always take turns in the real order, 2 → 8 → 6 → 4, with 3 s of all-red between greens, and the cycle repeats. The plan's first green is timed to end when the real first green ended, so the plan starts in step with the video.

1. **Run the plan** over the full length of all three recordings. Every vehicle arrives exactly when and where it arrived in the video, so every plan faces the same 2,176 vehicles.
2. **Measure each vehicle's time in the system**: from the moment it appears on its approach road until it reaches its exit road. A scooter that appears at 10 s and leaves at 40 s scores 30 s. A vehicle still waiting when the recording ends counts the time it has waited so far.
3. **Average over all 2,176 vehicles.** This mean time in the system is the plan's score; lower is better.
4. **Check the throughput rule.** The plan counts only if it gets at least as many vehicles all the way through as the real greens used as a fixed plan (852). Without this rule, a plan could look good by leaving a long queue at the end, because those waiting vehicles are only counted up to the end of the recording.

Because every plan sees the same vehicles, a lower mean time in the system also means fewer vehicles at the junction on average. For example:

| | Mean time in the system | Total vehicle-time | Vehicles at the junction, on average |
| --- | ---: | ---: | ---: |
| Real mean greens as a fixed plan | 93.9 s | 56.7 vehicle-hours | 367 |
| Best fixed plan found | 88.6 s | 53.6 vehicle-hours | 346 |

The best plan saves 3.2 vehicle-hours over the 557 s of recording: about 21 fewer vehicles at the junction at any moment.

#### Why not the other two options

- **Most vehicles moved (maximum flow).** On its own it rewards very long greens, because every switch wastes a few seconds. Meanwhile the other arms wait a long time. It is used here only as the minimum requirement in step 4.
- **Shortest queue right now (instantaneous).** This is how the adaptive controllers in Section 5 work: at each moment they serve the arm with the longest queue, weighted by vehicle size. It does not give one fixed green per arm, so it cannot answer "what green should each arm get".

#### How the search works

([experiments/green_search.py](experiments/green_search.py))

- **Starting point.** The real greens, measured as the time each arm's vehicles were actually entering the box during complete greens: arm 2 35.5 s, arm 8 28.9 s, arm 6 47.8 s and arm 4 31.4 s. These are 1 to 3 s shorter than the green lengths in Section 1. The difference is the start of each green, before the first vehicle reaches the box, and the end, after the last one has entered; the 3 s all-red covers it in the plan.
- **Round 1.** Change one arm at a time to 0.5, 0.75, 1.25, 1.5 or 2 times its real green, keeping the other three at their real values. This shows how sensitive the result is to each arm.
- **Round 2.** Combine the best change for each arm into one plan, then refine it by changing each arm again by small steps (0.85, 0.93, 1.08 and 1.15 times).
- **Result.** The best plan from both rounds that meets the throughput rule.

All plans use the H-QC-MPC drivers with the calibrated settings.

#### Webster's method, for comparison

Webster's method is the standard textbook formula for fixed signal timing. It also aims for the least total delay, but it uses a formula instead of running the simulation:

1. For each arm, measure the arrival flow `q` (vehicles per second, in car units) and the saturation flow `s`: how fast vehicles enter the box while the arm has green. Both come from the video.
2. The flow ratio of each arm is `y = q / s`: the share of the time the arm needs green just to keep up with its arrivals. Here arm 2 needs 0.26, arm 8 0.30, arm 6 0.38 and arm 4 0.16.
3. The lost time per cycle `L` is 20 s: 4 switches × (3 s all-red + 2 s for vehicles to start moving).
4. The best cycle length is `C = (1.5 L + 5) / (1 - Y)`, where `Y` is the sum of the flow ratios.
5. The usable green time, `C - L`, is shared between the arms in proportion to their flow ratios.

Here `Y = 1.10`. The arms together need more than 100% of the time just to keep up, so the junction is saturated and the formula gives an infinite cycle. The cycle was capped at 180 s to get a usable plan.

#### Results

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
- **The best fixed plan halves arm 2's green.** It improves the mean time in the system by about 6% over the real mean greens used as a fixed plan.
- **The ranking among the top plans is not reliable.** In round 1 (left panel of the figure), the effect of each arm's green is jagged rather than smooth; for example, doubling arm 4's green beats raising it by a quarter. Differences of 2 to 3 s are within the simulation's run-to-run sensitivity, so these plans cannot be told apart.
- **Two patterns hold across the whole search:**
  - shorter cycles, about 135 to 150 s, do better than the real 156 s;
  - lengthening any arm beyond 1.25 times its real green makes things worse.
- **Webster's method has no valid solution here** because the junction is saturated. Even capped at 180 s, it does worse than the best plans.
- Round 2 started from the combined plan, which did worse than the single best change (93.6 s), and found nothing better than the round 1 winner.

### 5. Controllers over the full recordings

**How it is run** ([experiments/run_monte_carlo.py](experiments/run_monte_carlo.py)). Each controller runs over the full length of each recording, starting from the real state at the beginning, with the calibrated settings. All controllers have the same 20 s maximum green. The simulation has no randomness, so each controller is run once per recording.

**What is counted.** "Completed" is the number of vehicles that crossed the junction and reached their exit road before the recording ended. The mean time in the system, in brackets, is defined as in Section 4.

| Recording (length) | Real junction | Fixed-time | Max-pressure | H-QC-MPC | H-QC-MPC + EKF |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0005_21_8 (80 s) | 137 (41.8 s) | 81 (44.7 s) | 126 (42.2 s) | 117 (42.3 s) | 103 (44.3 s) |
| 0007 (125 s) | 258 (51.3 s) | 157 (62.4 s) | 140 (62.8 s) | 147 (62.1 s) | 86 (66.8 s) |
| 003_21_8 (352 s) | 796 (104.2 s) | 478 (139.5 s) | 550 (129.1 s) | 515 (131.6 s) | 390 (154.8 s) |
| Total | 1,191 | 716 | 816 | 779 | 579 |

What this shows:

- **Max-pressure completes the most vehicles overall**, then H-QC-MPC, then fixed-time.
- **H-QC-MPC beats fixed-time on two of the three recordings.** With only three recordings, no difference between controllers is statistically meaningful.
- **The EKF model completes the fewest vehicles on every recording**, in line with its slow discharge in Section 3.
- **Where the gap to the real junction comes from.** Every controller completes 49% to 69% of the real total. With the real signal replayed instead (Section 4), the simulation completes 81% (967 of 1,191). So about 19 percentage points of the gap come from the simulated drivers. The rest comes from the controllers' 20 s green limit and their switching.

## Known limitations

1. **Discharge is still too slow.** Even after calibration, the simulation lets 23% fewer vehicles cross the stop line within 10 s than the video does, and 43% fewer for the EKF model. This limits every comparison above, including the best green times.
2. **Start-up surge.** The calibrated drivers move off a stop line faster than real drivers for the first few seconds.
3. **The EKF learner works against calibration.** It overrides the fitted settings and makes drivers slower.
4. **Run-to-run sensitivity.** Small changes in the signal plan can shift outcomes by a few seconds, more than the gaps between the best plans.
5. **Few recordings.** Three recordings, 557 s in total, include only two complete greens each for arms 4 and 6.
6. **Collisions.** Between 0 and 9 vehicle overlaps occur inside the box per full-recording run, most often on recording 0007.

## Glossary

| Term | Meaning |
| --- | --- |
| Arm | One approach road into the junction (2, 4, 6 or 8). |
| Junction box | The central area where the approach roads meet. |
| Stop line | The line in front of the box where vehicles wait on red. |
| Slip road | A free-left turn that bypasses the box and ignores the signal. |
| Green / all-red | Green lets one arm into the box. During all-red no arm may enter, so the box can clear. |
| Cycle | One full round of greens for all four arms. |
| PCU | Passenger car unit: mixed traffic counted in cars, for example a scooter as half a car and a bus as 2.5 cars. |
| Time in the system | Time from a vehicle appearing on its approach road to reaching its exit road. |
| Saturated | Demand is at or above what the junction can serve, so queues cannot fully clear. |
| Calibration | Adjusting the driver settings so the simulation matches the video. |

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

Unless `--profile` is given, the viewers use `calibration/profiles/universal_profile.json`. That file holds earlier settings, not the calibrated settings above.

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
| `calibration/` | The calibrated settings, the search history and the fitting and test windows (Section 2). |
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
calibration/    parameter definitions and fitted settings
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
