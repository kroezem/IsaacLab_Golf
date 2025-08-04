import secrets
import os, shutil, time, csv, json
from datetime import datetime

import numpy as np
import torch
import gymnasium as gym
from torch.utils.tensorboard import SummaryWriter

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=False)
app = app_launcher.app

import omni.usd
from isaaclab_tasks.direct.golf_v1.golf_env import GolfEnvCfg

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")  # one ID per script run

BASE_DIR = "source/isaaclab_tasks/isaaclab_tasks/direct/golf_v1"
CSV_PATH = f"{BASE_DIR}/logs/log_{RUN_ID}.csv"
SNAP_DIR = f"{BASE_DIR}/snapshots/{RUN_ID}"
TB_ROOT = f"runs/golf_ga/{RUN_ID}"  # TensorBoard root

CODE_FILES = ["config.py", "genetic.py", "golf_env.py"]  # files to snapshot

os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
os.makedirs(SNAP_DIR, exist_ok=True)
os.makedirs(TB_ROOT, exist_ok=True)

for fname in CODE_FILES:
    src = f"{BASE_DIR}/{fname}"
    dst = f"{SNAP_DIR}/{fname}"
    if os.path.isfile(src):
        shutil.copyfile(src, dst)

if not os.path.exists(CSV_PATH):
    with open(CSV_PATH, "w", newline="") as f:
        csv.writer(f).writerow([
            "generation", "distance", "seed",
            "best_fitness", "avg_fitness",
            "best_action_x", "best_action_y", "best_action_z",
            "balls_sunk", "closest_vel", "closest_dist",
        ])

# --------------------------------------------------------------------------- GA params
POP_SIZE = 2048
GENERATIONS = 25
MUT_RATE = 0.10
ELITE_COUNT = int(POP_SIZE * 0.05)
EARLY_STOP = True
PATIENCE = 10  # gens without improvement


class GolfGA:
    """Genetic Algorithm + CSV / TensorBoard logging (uses global CSV)."""

    def __init__(self, writer: SummaryWriter):
        self.writer = writer
        self.pop = np.random.uniform(low=[1, -10, -1],
                                     high=[25, 10, 10],
                                     size=(POP_SIZE, 3))

    def _csv_log(self, gen, env_cfg, fitness, best_action, env):
        best, avg = np.max(fitness), np.mean(fitness)
        row = [
            gen + 1, env_cfg.distance, env_cfg.seed,
            best, avg, best_action[0], best_action[1], best_action[2],
            env.unwrapped._ball_sunk.sum().item(),
            env.unwrapped._closest_vel.mean().item(),
            env.unwrapped._closest_dist.mean().item(),
        ]
        with open(CSV_PATH, "a", newline="") as f:
            csv.writer(f).writerow(row)

    @staticmethod
    def _evolve(pop, fitness):
        order = fitness.argsort()[::-1]
        elite = pop[order[:ELITE_COUNT]]

        pool = pop[order[:POP_SIZE // 2]]
        idx = np.random.randint(0, pool.shape[0], size=(POP_SIZE - ELITE_COUNT, 2))
        p1, p2 = pool[idx[:, 0]], pool[idx[:, 1]]

        alpha = np.random.rand(*p1.shape)
        offspring = alpha * p1 + (1 - alpha) * p2

        mask = np.random.rand(*offspring.shape) < MUT_RATE
        offspring += mask * np.random.normal(0, 1.0, offspring.shape)

        return np.concatenate([elite, offspring], axis=0)

    def run(self, env, cfg):
        device = env.unwrapped.device
        best_global, stale = -np.inf, 0
        best_actions = []
        last_action = None

        for gen in range(GENERATIONS):
            env.reset()
            acts = torch.from_numpy(self.pop).float().to(device)
            _, r, *_ = env.step(acts)
            fitness = r.cpu().numpy()

            best_idx = int(np.argmax(fitness))
            best_act = self.pop[best_idx]
            best_act_tuple = tuple(np.round(best_act, 5))  # round to avoid float noise

            if best_act_tuple != last_action:
                best_actions.append((gen + 1, best_act_tuple))
                last_action = best_act_tuple

            best, avg = float(np.max(fitness)), float(np.mean(fitness))
            balls_sunk = env.unwrapped._ball_sunk.sum().item()
            closest_vel = env.unwrapped._closest_vel[best_idx].item()
            closest_dist = env.unwrapped._closest_dist[best_idx].item()

            # ---- logging -------------------------------------------------
            self._csv_log(gen, cfg, fitness, best_act, env)
            self.writer.add_scalar("env/balls_sunk", balls_sunk, gen)
            self.writer.add_scalar("env/closest_vel", closest_vel, gen)
            self.writer.add_scalar("env/closest_dist", closest_dist, gen)
            self.writer.add_scalar("fitness/best", best, gen)
            self.writer.add_scalar("fitness/avg", avg, gen)

            print(f"Gen {gen + 1}/{GENERATIONS} | "
                  f"Best {best:.2f} | Avg {avg:.2f} | "
                  f"Action [{best_act[0]:.2f}, {best_act[1]:.2f}, {best_act[2]:.2f}]")

            # ---- early stopping -----------------------------------------

            if best > 10_000:
                break

            if best > best_global:
                best_global, stale = best, 0
            else:
                stale += 1

            if EARLY_STOP and stale >= PATIENCE:
                print(f"Early stop: {PATIENCE} gens with no improvement.")
                break

            self.pop = self._evolve(self.pop, fitness)

        return best_global, best_actions


def demo_best(cfg, actions):
    omni.usd.get_context().new_stage()
    cfg.scene.num_envs, cfg.demo = len(actions), True
    env = gym.make("Isaac-Golf-Direct-v1", cfg=cfg)
    env.reset()

    action_tensor = torch.tensor([a for _, a in actions], dtype=torch.float32).to(env.unwrapped.device)
    env.step(action_tensor)

    env.close()
    omni.usd.get_context().new_stage()


def main():
    while True:
        cfg = GolfEnvCfg()
        cfg.scene.num_envs = POP_SIZE
        cfg.seed = secrets.randbits(32)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        cfg.distance = float(np.random.uniform(1, 12))
        cfg.scene.terrain.terrain_generator.seed = cfg.seed

        env = gym.make("Isaac-Golf-Direct-v1", cfg=cfg)

        run_tag = f"dist_{cfg.distance:.1f}_seed_{cfg.seed}"
        writer = SummaryWriter(log_dir=f"{TB_ROOT}/{run_tag}")

        print(f"\nEnv → distance {cfg.distance:.2f} m | seed {cfg.seed}")

        ga = GolfGA(writer)
        best_fit, best_actions = ga.run(env, cfg)
        writer.close()

        print(f"\n✔ Evolution done | Best fitness {best_fit:.3f}")
        print(f"Best action overall: {best_actions[-1]}")
        env.close()

        omni.usd.get_context().new_stage()

        # if len(best_actions) > 4:
        #     input(">4 best actions, hit enter to visualize")
        #     demo_best(cfg, best_actions)
        #     pass


if __name__ == "__main__":
    main()
