import argparse
import time
from typing import List, Tuple

import numpy as np

from data_loader import load_and_split_trace
from entities import Job, Node
from gym_env import GPUClusterEnv
from metrics import compute_metrics, format_metrics
from simulator import Simulator


def _make_synthetic_trace(
    n_nodes: int = 100,
    n_jobs: int = 2000,
    seed: int = 42,
) -> Tuple[List[Node], List[Job], int, int]:
    rng = np.random.default_rng(seed)
    nodes: List[Node] = []
    # 3 типа GPU
    configs = [(0, 1.0, 128.0), (1, 4.0, 192.0), (2, 8.0, 128.0)]
    for i in range(n_nodes):
        m, g_cap, c_cap = configs[int(rng.integers(0, len(configs)))]
        nodes.append(Node(node_idx=i, node_id=i, gpu_model=m, gpu_capacity=g_cap, cpu_capacity=c_cap))

    jobs: List[Job] = []
    t = 0.0
    for j in range(n_jobs):
        t += float(rng.exponential(15.0))
        m = int(rng.integers(0, len(configs)))
        max_g = configs[m][1]
        j_type = "hp" if rng.random() < 0.8 else "spot"
        g_req = float(rng.choice([0.5, 1.0, min(2.0, max_g), max_g]))
        w_num = int(rng.choice([1, 1, 1, 2, 4])) if g_req <= max_g else 1
        dur = float(rng.lognormal(mean=6.5, sigma=1.2))
        jobs.append(
            Job(
                job_idx=j,
                job_id=j,
                job_type=j_type,
                gpu_model=m,
                gpu_request=min(g_req, max_g),
                cpu_request=8.0,
                worker_num=w_num,
                duration=dur,
                submit_time=t,
                org_idx=int(rng.integers(1, 10)),
            )
        )
    return nodes, jobs, 3, 10


def run_episode(env: GPUClusterEnv, policy: str, seed: int, max_steps: int = 0) -> None:
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    obs, info = env.reset(seed=seed)

    total_reward = 0.0
    steps = 0
    done = False

    while not done:
        mask = env.action_masks()
        assert env.observation_space.contains(obs), "Observation не соответствует observation_space!"
        assert mask.any(), "Пустая action mask!"

        if policy == "random":
            valid = np.where(mask)[0]
            action = int(rng.choice(valid))
        elif policy == "greedy":
            action = env.sim.greedy_best_fit_action()
        else:
            raise ValueError(f"Неизвестная политика: {policy}")

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
        done = terminated or truncated

        if max_steps > 0 and steps >= max_steps:
            print(f"[{policy}] Остановлено по лимиту --max_steps={max_steps}")
            break

    elapsed = time.perf_counter() - t0
    metrics = compute_metrics(env.sim)
    steps_per_sec = steps / max(elapsed, 1e-9)

    print(f"\n=== Policy: {policy.upper()} ===")
    print(f"Steps: {steps} | Elapsed: {elapsed:.2f}s | Speed: {steps_per_sec:.1f} steps/s | Return: {total_reward:.2f}")
    print(format_metrics(metrics))


def main() -> None:
    parser = argparse.ArgumentParser(description="Sanity-прогон GPUClusterEnv")
    parser.add_argument("--nodes_csv", type=str, default=None, help="Путь к node_info_df.csv")
    parser.add_argument("--jobs_csv", type=str, default=None, help="Путь к job_info_df.csv")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    parser.add_argument("--policy", type=str, default="both", choices=["random", "greedy", "both"])
    parser.add_argument("--max_jobs", type=int, default=5000, help="Ограничить число задач сплита (0 = все)")
    parser.add_argument("--max_steps", type=int, default=0, help="Лимит шагов эпизода (0 = без лимита)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--synthetic", action="store_true", help="Использовать синтетическую трассировку")
    args = parser.parse_args()

    if args.synthetic or (args.nodes_csv is None or args.jobs_csv is None):
        print("[run_baseline] Используется синтетическая трассировка.")
        nodes, jobs, n_models, n_orgs = _make_synthetic_trace(seed=args.seed)
    else:
        nodes, train_jobs, val_jobs, test_jobs, org2idx, model2idx = load_and_split_trace(
            nodes_csv=args.nodes_csv,
            jobs_csv=args.jobs_csv,
        )
        split_map = {"train": train_jobs, "val": val_jobs, "test": test_jobs}
        jobs = split_map[args.split]
        n_models = len(model2idx)
        n_orgs = len(org2idx)

    if args.max_jobs > 0 and len(jobs) > args.max_jobs:
        jobs = jobs[: args.max_jobs]
        print(f"[run_baseline] Срез для теста: первые {len(jobs)} задач.")

    sim = Simulator(nodes, jobs)
    env = GPUClusterEnv(sim, n_gpu_models=n_models, n_orgs=n_orgs, mode="eval")

    policies = ["random", "greedy"] if args.policy == "both" else [args.policy]
    for p in policies:
        run_episode(env, policy=p, seed=args.seed, max_steps=args.max_steps)


if __name__ == "__main__":
    main()