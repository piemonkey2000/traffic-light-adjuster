# Traffic Light Adjuster

Learn green-light timing for busy intersections so traffic flows better in every direction. Work starts in the [SUMO](https://eclipse.dev/sumo/) traffic simulator and is built so the same controller can later run against real signals.

## How it fits together

```
SUMO (now) / real intersection (later)
        |  lane queues and counts
        v
   lane state  ->  timing agent  ->  safety layer  ->  phase commands back to the signal
```

* **`sim/sites/`** holds the intersections: `synthetic` (below) and `belleview_quebec` (a real one, see further down).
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

## Belleview Ave & Quebec St, Greenwood Village (milestone 3)

`--site belleview_quebec` simulates a real intersection:

* **Layout** from OpenStreetMap lane and turn-lane tags: eastbound Belleview 1 left / 4 through / 1 right, westbound 2 left / 2 through / 1 through-right, northbound Quebec 2 left / 1 through / 2 right, southbound 2 left / 1 through / 1 right. Four signal stages (Belleview lefts, Belleview through, Quebec lefts, Quebec through) with right-turn overlaps. Built in `sim/sites/belleview_quebec.py`.
* **Demand** from real 15-minute turning movement counts taken Tuesday 22 May 2012 (Arapahoe County [Belleview Avenue Corridor Study](https://files.arapahoeco.gov/Public%20Works_Development/Transportation/I-25-Belleview%20Interchange/_Belleview%20Corridor%20Study%20September%202015.pdf), Appendix A). Two scenarios: `am_peak_2012` (7 to 9 AM, about 4,700 to 5,000 veh/h) and `pm_peak_2012` (4 to 6 PM, up to 5,600 veh/h). Data in `sim/sites/data/belleview_quebec_counts_2012.csv`.

```bash
python -m experiments.run_baselines --site belleview_quebec
python -m agent.train --site belleview_quebec --episodes 50 --reward queue_fair --scale-min 0.8 --scale-max 1.15 --epsilon-decay-steps 40000   # ~45 min
python -m experiments.run_baselines --site belleview_quebec --controllers fixed_time actuated max_pressure dqn
```

Results, mean of 3 test seeds ([full tables](experiments/results/belleview_quebec_comparison.md)):

| Peak | Measure | Fixed-time | Actuated | Max pressure | RL agent |
| --- | --- | ---: | ---: | ---: | ---: |
| AM | Mean delay (s/veh) | 40.6 | 34.4 | 23.3 | **23.0** |
| AM | Worst approach (s/veh) | 80.8 | 45.2 | 56.8 | **41.0** |
| PM | Mean delay (s/veh) | 88.6 | 64.3 | 113.6 | **33.6** |
| PM | Worst approach (s/veh) | 182.7 | 98.8 | 241.3 | **42.4** |

* The PM peak is close to capacity. Max pressure breaks down there (it lets Quebec queues grow while serving Belleview), while the RL agent roughly halves delay compared with actuated control.
* The agent uses the `queue_fair` reward: queue length plus a penalty once any vehicle has waited over 90 s. Training with the plain `queue` reward reached a similar mean delay but a worse worst-approach delay in validation (log in `models/belleview_quebec_dqn_queue_reward.log.csv`).
* Model selection uses mean delay + 0.5 x worst-approach delay, so a policy that starves one direction is not chosen.

Limitations: the counts are from 2012 and there is only one day of them, so the test runs replay the same day with different random arrivals; the agent has not been tested on a day it never saw. The I-25 ramp signals about 140 m east are not modelled, the northbound slip lane is treated as signal-controlled, and there are no pedestrians. Newer counts are available from Greenwood Village through a public records request.

## Roadmap

1. Simulated intersection and baselines (done)
2. TensorFlow RL timing agent, compared against the baselines (done)
3. Real intersection (Belleview & Quebec): OSM layout, 2012 counts (done)
4. Corridor of 2 to 4 intersections
5. Camera-based vehicle detection feeding the agent
6. Shadow mode against real data from a partner agency
