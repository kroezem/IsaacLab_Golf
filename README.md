# Isaac Lab Golf: Genetic Algorithm Putt Optimizer

Genetic Algorithm that optimizes a single initial velocity vector to sink a golf ball on procedurally generated greens in NVIDIA Isaac Lab. 

## Overview

- Problem: one-shot continuous control. Pick a 3D initial velocity [vx, vy, vz], apply once, then step rolling physics.
- Environment: Isaac Lab with procedurally generated heightfield greens and randomized ball-to-cup distances.
- Parallelization: thousands of putts evaluated per generation in parallel.
- Outcome: GA consistently converges to successful, realistic-speed putts.

## Requirements

- NVIDIA Isaac Sim and Isaac Lab installed and working.
- Python environment aligned with your Isaac Lab install.
- Optional: TensorBoard for metrics.

## Quick start

```bash
# Baseline GA run
python source/isaaclab_tasks/isaaclab_tasks/direct/golf_v1/genetic.py
````

Configuration lives in `config.py` and the top of `genetic.py`:

* green generation parameters
* population size and GA rates
* time horizon and step count
* logging paths

## Method

Each episode runs 3 phases:

1. SETUP: generate a smooth green, place cup, randomize ball start, freeze physics.
2. ACT: apply a single 3D velocity vector to the ball.
3. ROLL: simulate 500 steps (\~5 s) then compute fitness.

Cup success check uses radius 54 mm and an entry speed threshold.

## Genetic Algorithm

* Population: 2048 candidate velocity vectors per generation.
* Elitism: top 5 percent copied unchanged.
* Selection: parent pool from the top half of the remaining population.
* Crossover: weighted average of parent genes (continuous-friendly).
* Mutation: 10 percent of child genes receive Gaussian noise.
* Early stopping: terminate if a high quality sink is found, if no improvement for 10 generations, or at 25 generations.

## Fitness

Two-phase scoring balances finding any sink and then encouraging realistic pace.

Not sunk after 5 s:

* Up to 1,000 points based on final distance to cup; full at cup radius, steep drop-off with distance.

Sunk:

* Score increases with the reciprocal of entry speed.
* 10 m/s yields about 1,000 points; 0.5 m/s yields up to 20,000.
* Any sink under 1 m/s is considered optimal and may stop evolution early.

## Results

* Across 800 runs, GA reliably found valid putts on diverse, randomized greens, typically in 5–15 generations.
* The two-phase fitness prevented high-speed skips and pushed toward controlled entry speeds.

## Engineering notes

* Terrain mesh resolution matters. If you see jitter or phantom edge collisions, reduce mesh resolution so ball–terrain contact checks are stable.
* Logging writes CSV and TensorBoard metrics per generation. Code snapshots are saved for reproducibility.


