# Traffic Light Adjuster

Learn green-light timing for busy intersections so traffic flows better in every direction. Work starts in the [SUMO](https://eclipse.dev/sumo/) traffic simulator and is built so the same controller can later run against real signals.

## How it fits together

```
SUMO (now) / real intersection (later)
        |  lane queues and counts
        v
   lane state  ->  timing agent  ->  safety layer  ->  phase commands back to the signal
```

* **`sim/`** builds one four-way intersection (3 lanes per approach, protected lefts), generates synthetic demand, and wraps SUMO in an environment with `reset()` / `step(action)`. An action is "which green phase next", decided every 5 seconds.
* **`control/safety.py`** sits between any controller and the signal. It enforces a 7 s minimum green, 3 s yellow and 2 s all-red, so no controller can produce an unsafe sequence.
* **`baselines/`** holds the controllers the RL agent has to beat: fixed-time (Webster's method), SUMO's actuated control, and max pressure.
* **`agent/`** (milestone 2) will hold the TensorFlow agent. **`perception/`** (milestone 5) will hold the camera-based vehicle counter.

Moving to a real intersection means replacing only the SUMO side of the environment; lane state, agent and safety layer stay the same.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m pytest -q                      # ~5 s smoke test
python -m experiments.run_baselines      # all scenarios x controllers x 3 seeds, ~3 min
```

Results are written to `experiments/results/baselines.md` and `.csv`.

Watch a run in the SUMO GUI (needs a desktop):

```bash
python -m experiments.run_baselines --gui --scenarios ew_surge --controllers max_pressure --seeds 1
```

## Scenarios

All demand is synthetic, with random (Poisson) arrivals that differ by seed. Turns are 15% left, 75% through, 10% right.

| Scenario | Demand |
| --- | --- |
| `balanced_offpeak` | 400 veh/h on every approach |
| `ns_main_road` | 800 veh/h N/S, 250 veh/h E/W |
| `tidal_unbalanced` | N 850, S 300, E 250, W 600 veh/h |
| `ew_surge` | 400 veh/h everywhere, with a 20 minute surge to 900 veh/h on E/W |

Add your own in `sim/scenarios.py`. Each run simulates one hour of arrivals, then up to 15 more minutes for the intersection to clear.

## Baseline results (milestone 1)

Mean delay per vehicle in seconds (SUMO `timeLoss`), mean of 3 seeds. Full table in [`experiments/results/baselines.md`](experiments/results/baselines.md).

| Scenario | Fixed-time (Webster) | Actuated | Max pressure |
| --- | ---: | ---: | ---: |
| balanced_offpeak | 23.5 | 21.2 | 12.2 |
| ns_main_road | 23.9 | 21.9 | 13.6 |
| tidal_unbalanced | 26.2 | 22.9 | 13.5 |
| ew_surge | 27.3 | 22.3 | 13.7 |

Max pressure is the strongest baseline because it can choose any phase every 5 seconds instead of following a fixed cycle. It is the bar the RL agent needs to clear.

## Roadmap

1. Simulated intersection and baselines (this)
2. TensorFlow RL timing agent, compared against the baselines
3. Real road layout from OpenStreetMap, demand calibrated from public counts
4. Corridor of 2 to 4 intersections
5. Camera-based vehicle detection feeding the agent
6. Shadow mode against real data from a partner agency
