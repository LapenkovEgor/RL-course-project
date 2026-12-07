import argparse
import copy
import json
import time
from pathlib import Path
from typing import Dict, Optional

import torch
from sb3_contrib import MaskablePPO

from config import PROJECT_ROOT
from data_loader import load_and_split_trace
from feature_extractor import ClusterFeaturesExtractor, PointerAttentionPolicy
from gym_env import GPUClusterEnv
from metrics import compute_metrics, format_metrics
from simulator import Simulator


def run_rl_eval(
    model: MaskablePPO,
    env: GPUClusterEnv,
    deterministic: bool = True,
    max_steps: Optional[int] = None,
    force_no_delay: bool = False,
) -> Dict[str, float]:
    t0 = time.perf_counter()
    obs, _ = env.reset()
    done = False
    steps = 0
    placed_steps = 0
    delay_steps = 0

    n_jobs = len(env.sim.all_jobs)
    if max_steps is None or max_steps <= 0:
        max_steps = max(n_jobs * 4, 100_000)

    while not done and steps < max_steps:
        mask = env.action_masks()
        if force_no_delay and mask[:-1].any():
            mask = mask.copy()
            mask[-1] = False

        action, _ = model.predict(obs, deterministic=deterministic, action_masks=mask)
        act_int = int(action)
        obs, _, terminated, truncated, info = env.step(act_int)

        if info.get("placed", False):
            placed_steps += 1
        else:
            delay_steps += 1

        done = terminated or truncated
        steps += 1
        if steps % 25_000 == 0:
            print(
                f"  [eval] step {steps}/{max_steps} | queue={len(env.sim.queue)} | "
                f"done_jobs={len(env.sim.completed_hp) + len(env.sim.completed_spot)}/{n_jobs} | "
                f"delay_frac={delay_steps / steps:.1%}"
            )

    elapsed = time.perf_counter() - t0
    metrics = compute_metrics(env.sim)
    metrics["steps"] = float(steps)
    metrics["placed_steps"] = float(placed_steps)
    metrics["delay_steps"] = float(delay_steps)
    metrics["delay_frac"] = float(delay_steps / max(steps, 1))
    metrics["finished_episode"] = float(1.0 if done else 0.0)
    metrics["total_jobs_in_split"] = float(n_jobs)
    metrics["elapsed_sec"] = float(elapsed)

    if not done:
        done_cnt = int(metrics["n_completed_hp"] + metrics["n_completed_spot"] + metrics["n_failed"])
        print(
            f"  [WARNING] Достигнут лимит {max_steps} шагов! "
            f"Завершено только {done_cnt}/{n_jobs} задач (delay_frac={metrics['delay_frac']:.1%})."
        )
    return metrics


def run_greedy_eval(env: GPUClusterEnv) -> Dict[str, float]:
    t0 = time.perf_counter()
    env.reset()
    done = False
    steps = 0

    while not done:
        action = env.sim.greedy_best_fit_action()
        _, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        steps += 1

    elapsed = time.perf_counter() - t0
    metrics = compute_metrics(env.sim)
    metrics["steps"] = float(steps)
    metrics["finished_episode"] = float(1.0 if done else 0.0)
    metrics["total_jobs_in_split"] = float(len(env.sim.all_jobs))
    metrics["elapsed_sec"] = float(elapsed)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Оценка обученной модели MaskablePPO на test/val")
    parser.add_argument("--nodes_csv", type=str, default=str(PROJECT_ROOT / "node_info_df.csv"))
    parser.add_argument("--jobs_csv", type=str, default=str(PROJECT_ROOT / "job_info_df.csv"))
    parser.add_argument(
        "--model",
        type=str,
        default=str(PROJECT_ROOT / "checkpoints" / "best_model.zip"),
        help="Путь к .zip модели (например checkpoints/best_model.zip или final_model.zip)",
    )
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--max_jobs", type=int, default=15000, help="Сколько задач сплита прогнать (0 = все)")
    parser.add_argument("--max_steps", type=int, default=0, help="Лимит шагов (0 = авто: max(4*jobs, 100k))")
    parser.add_argument(
        "--out_json",
        type=str,
        default=str(PROJECT_ROOT / "results" / "test_metrics.json"),
    )
    parser.add_argument("--compare_greedy", action="store_true", help="Сравнить с greedy_best_fit")
    parser.add_argument(
        "--also_stochastic",
        action="store_true",
        help="Также протестировать RL с deterministic=False",
    )
    parser.add_argument(
        "--no_delay",
        action="store_true",
        help="Запретить delay, если есть хотя бы одна валидная нода",
    )
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    nodes, _, val_jobs, test_jobs, org2idx, model2idx = load_and_split_trace(
        nodes_csv=args.nodes_csv,
        jobs_csv=args.jobs_csv,
    )
    jobs = test_jobs if args.split == "test" else val_jobs
    if args.max_jobs > 0:
        jobs = jobs[: args.max_jobs]
    print(f"[evaluate] Сплит={args.split}, задач={len(jobs)}, устройство={device}, no_delay={args.no_delay}")

    sim = Simulator(copy.deepcopy(nodes), copy.deepcopy(jobs))
    env = GPUClusterEnv(sim, n_gpu_models=len(model2idx), n_orgs=len(org2idx), mode="eval")

    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Модель не найдена: {model_path}")

    print(f"[evaluate] Загрузка модели {model_path}...")
    model = MaskablePPO.load(str(model_path), env=env, device=device)

    rl_det = run_rl_eval(
        model,
        env,
        deterministic=True,
        max_steps=args.max_steps,
        force_no_delay=args.no_delay,
    )
    print(f"\n=== RL DETERMINISTIC ({model_path.name}) на {args.split} ===")
    print(
        f"Steps: {int(rl_det['steps'])} (delay={rl_det['delay_frac']:.1%}) | "
        f"Elapsed: {rl_det['elapsed_sec']:.2f}s | {format_metrics(rl_det)}"
    )

    output: Dict[str, object] = {
        "split": args.split,
        "n_jobs": len(jobs),
        "model_path": str(model_path),
        "no_delay": args.no_delay,
        "rl_deterministic": rl_det,
    }

    if args.also_stochastic:
        stoch_sim = Simulator(copy.deepcopy(nodes), copy.deepcopy(jobs))
        stoch_env = GPUClusterEnv(stoch_sim, n_gpu_models=len(model2idx), n_orgs=len(org2idx), mode="eval")
        rl_stoch = run_rl_eval(
            model,
            stoch_env,
            deterministic=False,
            max_steps=args.max_steps,
            force_no_delay=args.no_delay,
        )
        print(f"\n=== RL STOCHASTIC ({model_path.name}) на {args.split} ===")
        print(
            f"Steps: {int(rl_stoch['steps'])} (delay={rl_stoch['delay_frac']:.1%}) | "
            f"Elapsed: {rl_stoch['elapsed_sec']:.2f}s | {format_metrics(rl_stoch)}"
        )
        output["rl_stochastic"] = rl_stoch

    if args.compare_greedy:
        greedy_sim = Simulator(copy.deepcopy(nodes), copy.deepcopy(jobs))
        greedy_env = GPUClusterEnv(greedy_sim, n_gpu_models=len(model2idx), n_orgs=len(org2idx), mode="eval")
        greedy_metrics = run_greedy_eval(greedy_env)
        print(f"\n=== GREEDY на {args.split} ===")
        print(
            f"Steps: {int(greedy_metrics['steps'])} | "
            f"Elapsed: {greedy_metrics['elapsed_sec']:.2f}s | {format_metrics(greedy_metrics)}"
        )
        output["greedy"] = greedy_metrics

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\n[evaluate] Метрики сохранены в {out_path}")


if __name__ == "__main__":
    main()