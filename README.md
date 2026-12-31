# Unitree G1 Joint Load Analysis

English | [ไทย](README_TH.md)

How much torque and power does each joint of a humanoid need when it walks, runs and jumps? I simulated a 29-DoF Unitree G1 in MuJoCo, recorded every joint at 10 kHz, and turned the results into load figures for choosing motors, power electronics and batteries for a humanoid our team is building.

![G1 walking, running at 2 m/s and jumping on one leg in simulation](docs/images/motions.gif)

**26 runs, 5 motions, 29 joints, no falls.**

## Key results

| Motion | Speed reached | Knee peak torque | Ankle pitch peak torque | Peak power returned by the whole body |
|---|---|---|---|---|
| Walk, 0.5 m/s | 0.49 m/s | 34 (39) N·m | 45 (47) N·m | 62 (68) W |
| Walk, default speed | 0.89 m/s | 48 (51) N·m | 50 (50) N·m, at limit | 140 (169) W |
| Run, 1.5 m/s command | 1.69 m/s | 105 (111) N·m | 49 (50) N·m | 1,035 (1,106) W |
| Run, 2.0 m/s command | 2.05 m/s | 126 (131) N·m | 50 (50) N·m, at limit | 1,079 (1,240) W |
| One-leg jump | - | 111 (117) N·m | 50 (50) N·m, at limit | 747 (1,231) W |

Median across seeds, with the maximum across seeds in brackets. For each joint, the more heavily loaded side is shown.

### 1. The ankle runs out of torque first

![Peak torque of each leg joint as a percentage of its limit](docs/images/peak_torque_by_joint.png)

Ankle pitch already uses 90% of its 50 N·m limit when walking at 0.5 m/s. In the jump it sits at the limit for 253 ms in total, so the real demand may be higher than the simulation can show.

### 2. The knee needs peak torque, not continuous torque

At 2.0 m/s the knee peaks at 126 N·m, above the 120 N·m Unitree lists for the G1 EDU, but its RMS is only 32 N·m. That points to a motor with good short-term overload capacity rather than a larger continuous rating.

### 3. Stopping is the hard case for the power system

![Whole-body mechanical power while running at 2 m/s](figures/fig_run20_system.png)

The largest returned power comes when the robot brakes from a run, not during steady running. It is brief: averaged over 50 ms, 1,079 W falls to 768 W.

![Returned power against averaging window](docs/images/returned_power.png)

### 4. Walking alone would undersize the waist

In the jump, waist roll reached 48 of its 50 N·m limit in the worst seed (median 26 N·m).

More plots, including torque-speed operating points for every motion, are in [`figures/`](figures). The full write-up is the [35-page report](report/G1_study_report_round1.pdf) (Thai, with an English abstract).

## How I tested it

- **Robot model:** 29-DoF G1 without hands, from NVIDIA's GR00T-WholeBodyControl.
- **Controller:** NVIDIA's pretrained GEAR-SONIC policy at 50 Hz, with PD control at every physics step.
- **Motions:** each run stands, starts, holds speed, stops and stands again, so that transitions are measured too. Walking and running use 5 random seeds each, the jump uses 6.
- **Power:** `P = τ × ω` per joint, and the whole-body figure sums all joints at the same instant instead of adding separate peaks.
- **Time step:** 0.1 ms. At 5 ms, peak power came out 2 to 3 times too high (ankle: 279 W against 92 W).

## Limits

- Simulation only. It has not been checked against a real G1.
- Mechanical power at the joints. Motor, gearbox and driver losses are not included, so returned power is not the power that reaches the battery.
- One controller. Another policy would load the joints differently.
- Impact peaks vary by about 20 to 40% with seed and time step. The 50 ms averages and energies are more reliable.
- Torque limits come from the simulation model, not from a motor datasheet.

Not done yet: stairs, sit-to-stand, and an electrical model of the motors.

## Repository

| Path | Contents |
|---|---|
| [`report/`](report) | Reports (Thai) and LaTeX source |
| [`figures/`](figures) | Plots and motion strips for all five motions |
| [`data/`](data) | Summary tables per joint and for the whole robot, load events, 10 ms envelopes |
| [`scripts/`](scripts) | Simulation runner, metrics, plots and rendering |
| [`docs/`](docs) | Notes on connecting the SONIC policy to MuJoCo |
| [`extras/explorer/`](extras/explorer) | Optional interactive viewer for the same data |

Larger data is in the releases: [1 kHz time series](https://github.com/Pond141205/g1-motor-load-analysis/releases/tag/round1-data) (66 MB) and [0.1 ms raw records](https://github.com/Pond141205/g1-motor-load-analysis/releases/tag/round1-raw) for walking and running (3.7 GB).

The CSV files in `data/` were rebuilt from the viewer's data, and the scripts were restored from the project history and have not been re-run since. File details and rebuild steps are in the [Thai README](README_TH.md). Re-running the simulation also needs GR00T-WholeBodyControl, the SONIC models and a separate recorder project, which are not included.

## Use of AI

I did this project with Claude (Anthropic) as an assistant.

- **My part:** set the question and scope, chose the motions and what to measure (peak torque and how long it lasts, returned power, a 0.1 ms time step), approved the test plan, and watched the motion in the simulator to judge whether it was usable. The first controller was dropped because its motion looked wrong, and the project moved to GEAR-SONIC.
- **AI-assisted:** detailed test planning, the simulation and analysis scripts, running the test batches, the plots, the drafts of the reports and README, and the viewer.
- **Numbers:** every result is calculated from data recorded in MuJoCo, not estimated by AI.

## Credits

Robot model and GEAR-SONIC policy: [NVlabs/GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl). Simulator: [MuJoCo](https://mujoco.org). The robot is made by Unitree. This project is not affiliated with either company.
