# Court Vision

Motion planning for an obstacle-aware ball-dribbling mobile robot, simulated in PyBullet.
RBE 550 Motion Planning term project, Worcester Polytechnic Institute — Rudy Arsenault and Tracy Yang.

A mobile robot dribbles a ball with a paddle on a fixed-length arm through a 6 × 3 m course of crates,
pillars and walls, some of which move. At every contact the planner chooses where the ball lands next and
where the chassis goes, so the ball, arm and chassis all stay clear. Two planners:

- **Offline** (`--planner offline`): space–time hybrid A* for the chassis, then a search over arm angles,
  proving a run collision-free before it starts when obstacle motion is known.
- **Live** (default, `--planner dwa`): senses roaming obstacles at every contact, predicts their bounces,
  routes with D* Lite and picks each step with a dynamic-window local planner.

The floor can also be sloped or hilly (`--terrain`), with a paddle push that aims through the floor bounce.
The final report is `project_final/project_final.pdf`.

## Setup

Needs Python 3.10 or later, NumPy and PyBullet; matplotlib only for the density figure.

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install numpy pybullet matplotlib
```

PyBullet has no prebuilt package for Apple Silicon Macs, so pip compiles it (5–10 minutes). If the build
fails in `zutil.c` on a recent macOS, install it with:

```bash
CFLAGS="-Dfdopen=fdopen" pip install --no-cache-dir pybullet
```

`--video` also needs `ffmpeg` on your PATH.

## Running

```bash
python simulation.py                          # live planner, roaming obstacles, random course
python simulation.py --seed 4                 # a fixed course
python simulation.py --planner offline        # offline planner, oscillating obstacles
python simulation.py --terrain rolling:10     # rolling hills, steepest slope 10 degrees
python simulation.py --speed 1 --video r.mp4  # real-time playback, recorded to video_runs/
python simulation.py --headless --seed 4      # no window; prints the run's metrics
```

| Option | Meaning |
| --- | --- |
| `--planner` | `dwa` (default: D* Lite + dynamic window), `dstar`, `hybrid` (hybrid A* replanned live), `offline`, `oracle` (the offline planner on the live planners' course) |
| `--motion` | `roam` (default for live planners) or `oscillate` (default for `offline`) |
| `--terrain` | `flat` (default), `decline:DEG`, `incline:DEG`, `rolling:DEG[:WAVELENGTH]` |
| `--push` | `mirror` (fixed push down; default on flat ground) or `aware` (aims through the floor bounce; default on a slope) |
| `--speed` | GUI playback as a multiple of real time (default 3; 0 = as fast as possible) |
| `--headless` | Run without a window |
| `--seed` | Course seed; solved courses are cached in `.course_cache/` |

## Experiments

Each command regenerates one results table in the report, writes raw rows to `results/`, and prints
LaTeX rows. `--workers N` sets the number of processes.

```bash
python experiments.py planners      # live planners compared
python experiments.py redirect      # redirect vs. no-redirect ablation (Objective 4)
python experiments.py robustness    # random turns on/off, two predictors
python experiments.py density       # Objective 5: 0-8 obstacles, live planner and oracle; writes figures/density.png
python experiments.py slopes        # terrain: slope-aware vs. mirror-law push on 9 terrains
python planner_benchmark.py         # offline planner benchmark
```

## Files

| File | Contents |
| --- | --- |
| `simulation.py` | Entry point: dribble loop, controllers, energy ledger, metrics |
| `planning.py` | Space–time hybrid A*, arm-angle search, no-redirect baseline |
| `live_planning.py` | Sensor, prediction, D* Lite + DWA, live hybrid A* |
| `dstar_lite.py` | D* Lite on an 8-connected grid |
| `obstacles.py` | Course generation, roaming motion, collision tests |
| `physics.py` | Ballistic timing, energy-consistent paddle impact |
| `terrain.py` | Sloped and hilly floors, flight prediction through the floor bounce, slope-aware push |
| `robot.py` | Chassis, arm, paddle |
| `evaluation.py` | Redirect events, binding-constraint analysis |
| `experiments.py` | Batch experiments behind every results table |
| `planner_benchmark.py` | Offline planner benchmark |
| `render_scene.py` | Report figures |
| `config.py` | Shared constants and limits |
