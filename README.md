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

## Belleview corridor through I-25 (milestone 4)

`belleview_corridor` simulates all 8 signals on E Belleview Ave covered by the Arapahoe County study, west to east: Monaco St, Niagara St, Quebec St, the I-25 southbound ramps, the I-25 northbound ramps, DTC Pkwy / Syracuse St, Ulster St and DTC Blvd (1.9 km).

* **Layout**: signal positions and lane uses from OpenStreetMap (`sim/sites/belleview_corridor.py`, one `Junction` per signal with the OSM way ids). Through lanes feed every lane of the next block, so short blocks at the interchange don't force last-second lane changes.
* **Demand**: 15-minute turning counts at all 8 intersections (22 May 2012, `sim/sites/data/belleview_corridor_counts_2012.csv`), turned into routes with SUMO's `routeSampler` so turning volumes match the counts everywhere at once (about 97% of counted turns, GEH < 5 at about 92% of count locations). Each seed samples a different set of vehicles.
* **Agent**: one shared DQN controls all 8 signals (`agent/train_multi.py`, `sim/multi_env.py`). Each signal sees its own lane groups, how full the next blocks are, its stage and which signal it is. The reward is its own queues plus half of its neighbours' rewards (cooperative), with a long-wait penalty. A 90 s max green applies to every signal, as on real controllers.

```bash
python -m agent.train_multi --episodes 40 --neighbor-weight 0.5      # ~1 hour on 4 CPU cores
python -m experiments.run_multi --controllers fixed_time actuated max_pressure dqn
```

Results, mean of 3 test seeds ([full tables](experiments/results/belleview_corridor_comparison.md)):

| Peak | Measure | Fixed-time + green wave | Actuated | Max pressure | RL agent |
| --- | --- | ---: | ---: | ---: | ---: |
| AM | Mean delay per trip (s) | 365 | 288 | 437 | **234** |
| AM | Vehicles served / still queued | 16,535 / 2,446 | **17,932 / 1,049** | 11,320 / 7,661 | 17,469 / 1,512 |
| PM | Mean delay per trip (s) | 328 | **277** | 406 | 307 |
| PM | Vehicles served / still queued | 19,780 / 3,181 | **20,241 / 2,720** | 15,279 / 7,682 | 18,723 / 4,238 |

**Actuated control is still the best overall on the corridor.** The agent has the lowest delay per completed trip in the AM peak, but it serves about 460 fewer vehicles, so part of that gain is vehicles it left in the queue. In the PM peak it is behind actuated on every measure. A cooperative reward clearly helped: the same agent with purely local rewards scored about 10% worse in validation (`models/belleview_corridor_dqn_local_reward.log.csv`).

The modelled corridor is oversaturated in both peaks with every controller, worst around the I-25 ramps, which matches the study's description of the interchange. It is also more congested than reality would allow: delays of 4 to 6 minutes per trip are likely too high. Likely causes are the simplified ramp geometry (I-25 itself is not modelled), full-length turn bays, and SUMO's lane changing in very short blocks. Calibrating the model against observed travel times would be the next step before trusting the absolute numbers.

### Agent tuning actuated control

Here SUMO's actuated control keeps running every signal, so gap-out, yellow and all-red stay as they are. Once a minute the agent picks, for each signal, one of four sets of green limits (main-street through / cross street / left turns, in seconds):

| Preset | Max greens (`mild` set) |
| --- | --- |
| standard (plain actuated) | 60 / 60 / 30 |
| favour Belleview | 75 / 45 / 25 |
| favour cross street | 50 / 75 / 30 |
| short cycle | 45 / 45 / 25 |

```bash
python -m agent.train_multi --mode tune --presets mild --delta-t 60 --episodes 40 --neighbor-weight 0.5 \
    --epsilon-decay-steps 20000 --learning-starts 2000 --train-every 1                      # ~45 min
python -m experiments.run_multi --controllers fixed_time actuated max_pressure dqn dqn_tuned_actuated
```

Results, mean of 3 test seeds:

| Peak | Measure | Actuated | RL picks stages | RL tunes actuated |
| --- | --- | ---: | ---: | ---: |
| AM | Mean delay per trip (s) | 288 | **234** | 334 |
| AM | Vehicles served | **17,932** | 17,469 | 16,780 |
| PM | Mean delay per trip (s) | 277 | 307 | **274** |
| PM | Vehicles served | 20,241 | 18,723 | **20,305** |
| PM | Worst entry delay (s) | **692** | 866 | 812 |

**Tuning actuated control did not beat plain actuated.** In the PM peak it roughly ties: 1% less delay and 64 more vehicles served, but the worst-served entry waits about 2 minutes longer. In the AM peak it is clearly worse. The agent mostly picks "favour cross street" (about 50% of decisions) and "short cycle" (25 to 40%), and almost never "favour Belleview". A version with larger changes (`wide` presets, 90 / 30 / 20 and similar) did worse in validation, and so did deciding every 30 s instead of every 60 s (logs in `models/`). Validation scores (lower is better): plain actuated 801, `mild` tuner 854, `wide` tuner 872.

The likely reason is the one above: the modelled corridor is heavily oversaturated, so changes in green limits mostly move queues from one block to the next. Calibrating the model is still the most useful next step.

## Roadmap

1. Simulated intersection and baselines (done)
2. TensorFlow RL timing agent, compared against the baselines (done)
3. Real intersection (Belleview & Quebec): OSM layout, 2012 counts (done)
4. Belleview corridor: 8 signals through I-25 (done; agent not yet better than actuated)
5. Camera-based vehicle detection feeding the agent
6. Shadow mode against real data from a partner agency
