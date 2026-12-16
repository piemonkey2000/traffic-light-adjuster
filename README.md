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
* **`agent/`** is the TensorFlow (Keras 3) Double DQN timing agent: `dqn.py` (network, replay buffer, learning step) and `train.py` (training loop). The trained network is `models/dqn.keras`. **`perception/`** (milestone 5) will hold the camera-based vehicle counter.

Moving to a real intersection means replacing only the SUMO side of the environment; lane state, agent and safety layer stay the same.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m pytest -q                      # ~5 s smoke test
python -m experiments.run_baselines      # baselines: all scenarios x 3 seeds, ~3 min

python -m agent.train                    # train the RL agent: 80 episodes, ~25 min on 4 CPU cores
python -m experiments.run_baselines --controllers fixed_time actuated max_pressure dqn   # compare
```

Baseline results go to `experiments/results/baselines.md`, the full comparison to `experiments/results/comparison.md` (both with `.csv`). A trained model is already in `models/dqn.keras`, so the comparison runs without training first.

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

## The RL agent

* **Observes** (29 numbers): current green phase, how long it has been green, and for each of the 12 approach lanes the stopped and total vehicles as a share of lane capacity.
* **Acts** every 5 s by choosing one of the 4 green phases. The safety layer handles min green, yellow and all-red.
* **Reward**: minus the average number of stopped vehicles over those 5 s. Total delay is queue length summed over time, so this targets delay directly.
* **Learns** with Double DQN: two 128-unit layers, replay buffer, target network, epsilon-greedy exploration from 1.0 down to 0.05.
* **Trains** on random scenarios with demand scaled by 0.7 to 1.3 and fresh random seeds (1000+). The best model is chosen on seed 500. The results below use seeds 0 to 2, which it never trained or was selected on.

## Results (milestone 2)

Mean delay per vehicle in seconds (SUMO `timeLoss`), mean of 3 test seeds. Full tables in [`experiments/results/comparison.md`](experiments/results/comparison.md).

| Scenario | Fixed-time (Webster) | Actuated | Max pressure | RL agent (DQN) |
| --- | ---: | ---: | ---: | ---: |
| balanced_offpeak | 23.5 | 21.2 | 12.2 | **11.6** |
| ns_main_road | 23.9 | 21.9 | 13.6 | **12.6** |
| tidal_unbalanced | 26.2 | 22.9 | 13.5 | **12.5** |
| ew_surge | 27.3 | 22.3 | 13.7 | **12.9** |

The agent beats every baseline in every scenario: 5 to 8% less delay than max pressure and about 45% less than actuated control, without making the worst-served approach wait longer. Training history is in `models/dqn.log.csv`.

Caveats: this is one idealised intersection with perfect sensing (SUMO reports exact queues), no pedestrians, and synthetic demand. Milestones 3 and 5 remove those assumptions.

## Roadmap

1. Simulated intersection and baselines (done)
2. TensorFlow RL timing agent, compared against the baselines (done)
3. Real road layout from OpenStreetMap, demand calibrated from public counts
4. Corridor of 2 to 4 intersections
5. Camera-based vehicle detection feeding the agent
6. Shadow mode against real data from a partner agency
