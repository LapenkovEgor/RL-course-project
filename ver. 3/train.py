import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import torch
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor, VecNormalize

from config import ENV_CONFIG, EXTRACTOR_CONFIG, PPO_CONFIG, PROJECT_ROOT
from data_loader import load_and_split_trace
from entities import Job, Node
from feature_extractor import ClusterFeaturesExtractor, PointerAttentionPolicy
from gym_env import GPUClusterEnv
from metrics import compute_metrics, format_metrics
from simulator import Simulator


def _mask_fn(env: gym.Env) -> np.ndarray:
    return env.action_masks()

def linear_schedule(initial_value: float, final_value: float) -> Callable[[float], float]:
    """Линейно снижает lr от initial_value к final_value по ходу обучения"""
    def func(progress_remaining: float) -> float:
        p = max(0.0, min(1.0, float(progress_remaining)))
        return final_value + (initial_value - final_value) * p
    return func

class TrainWindowWrapper(gym.Wrapper):
    """
    Обёртка для train-среды: на каждом reset() выбирает случайное окно из
    (warmup_jobs + window_jobs) задач и передаёт их через options
    """

    def __init__(
        self,
        env: GPUClusterEnv,
        window_jobs: int = 4000,
        warmup_jobs: int = 3500,
        drain_timeout: float = 21600.0,
    ) -> None:
        super().__init__(env)
        self.window_jobs = int(window_jobs)
        self.warmup_jobs = int(warmup_jobs)
        self.drain_timeout = float(drain_timeout)
        self.total_jobs = len(env.sim.all_jobs)

    def action_masks(self) -> np.ndarray:
        return self.env.action_masks()

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        span = self.warmup_jobs + self.window_jobs
        if options is None and self.total_jobs > span:
            max_start = self.total_jobs - span
            start_idx = int(self.env.np_random.integers(0, max_start + 1))
            opts = {
                "start_idx": start_idx,
                "end_idx": start_idx + span,
                "warmup_jobs": self.warmup_jobs,
                "drain_timeout": self.drain_timeout,
            }
            return self.env.reset(seed=seed, options=opts)
        return self.env.reset(seed=seed, options=options)


def make_train_env_fn(
    nodes: List[Node],
    train_jobs: List[Job],
    n_gpu_models: int,
    n_orgs: int,
    window_jobs: int,
    warmup_jobs: int,
    drain_timeout: float,
) -> Callable[[], gym.Env]:
    def _init() -> gym.Env:
        local_nodes = copy.deepcopy(nodes)
        local_jobs = copy.deepcopy(train_jobs)
        sim = Simulator(local_nodes, local_jobs)
        base_env = GPUClusterEnv(
            sim,
            n_gpu_models=n_gpu_models,
            n_orgs=n_orgs,
            mode="train",
            window_jobs=window_jobs,
            warmup_jobs=warmup_jobs,
            drain_timeout=drain_timeout,
        )
        wrapped = TrainWindowWrapper(
            base_env,
            window_jobs=window_jobs,
            warmup_jobs=warmup_jobs,
            drain_timeout=drain_timeout,
        )
        return ActionMasker(wrapped, _mask_fn)

    return _init


def evaluate_on_split(
    model: MaskablePPO,
    val_env: GPUClusterEnv,
    max_steps: Optional[int] = None,
) -> Dict[str, float]:
    """Детерминированная оценка текущей политики на val/test среде с защитой от зацикливания delay."""
    obs, _ = val_env.reset()
    done = False
    steps = 0
    if max_steps is None:
        max_steps = max(len(val_env.sim.all_jobs) * 4, 50_000)

    while not done and steps < max_steps:
        mask = val_env.action_masks()
        action, _ = model.predict(obs, deterministic=True, action_masks=mask)
        obs, _, terminated, truncated, _ = val_env.step(int(action))
        done = terminated or truncated
        steps += 1
        if steps % 10_000 == 0:
            print(
                f"  [val] step {steps}, queue={len(val_env.sim.queue)}, "
                f"sim_t={val_env.sim.sim_time:.0f}s"
            )

    if not done:
        print(f"  [val] Достигнут защитный лимит {max_steps} шагов (вероятно, спам delay).")
    metrics = compute_metrics(val_env.sim)
    metrics["finished_episode"] = 1.0 if done else 0.0
    return metrics


class CheckpointAndValCallback(BaseCallback):
    """
    Периодически сохраняет чекпоинты (модель + VecNormalize + состояние) для паузы/возобновления
    и оценивает политику на val-сплите с сохранением best_model и ранней остановкой.
    """

    def __init__(
        self,
        val_env: GPUClusterEnv,
        save_dir: Path,
        vec_env: VecNormalize,
        save_freq: int = 50_000,
        eval_freq: int = 100_000,
        patience: int = 15,
        best_score: float = float("inf"),
        no_improve_evals: int = 0,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose=verbose)
        self.val_env = val_env
        self.save_dir = Path(save_dir)
        self.vec_env = vec_env
        self.save_freq = int(save_freq)
        self.eval_freq = int(eval_freq)
        self.patience = int(patience)
        self.best_score = float(best_score)
        self.no_improve_evals = int(no_improve_evals)

        self._last_save_step = 0
        self._last_eval_step = 0

    def _init_callback(self) -> None:
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self._last_save_step = self.num_timesteps
        self._last_eval_step = self.num_timesteps

    def _save_checkpoint(self, tag: str) -> None:
        model_path = self.save_dir / f"{tag}_model.zip"
        vec_path = self.save_dir / f"{tag}_vecnorm.pkl"
        self.model.save(str(model_path))
        self.vec_env.save(str(vec_path))

    def _save_state(self) -> None:
        state = {
            "num_timesteps": int(self.num_timesteps),
            "best_score": None if math.isinf(self.best_score) else float(self.best_score),
            "no_improve_evals": int(self.no_improve_evals),
        }
        (self.save_dir / "train_state.json").write_text(
            json.dumps(state, indent=2), encoding="utf-8"
        )

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_save_step >= self.save_freq:
            self._last_save_step = self.num_timesteps
            self._save_checkpoint(f"ckpt_{self.num_timesteps}")
            self._save_checkpoint("latest")
            self._save_state()
            if self.verbose:
                print(f"[ckpt] Сохранён чекпоинт на {self.num_timesteps} шагах -> {self.save_dir}")

        if self.num_timesteps - self._last_eval_step >= self.eval_freq:
            self._last_eval_step = self.num_timesteps
            t0 = time.perf_counter()
            metrics = evaluate_on_split(self.model, self.val_env)
            dt = time.perf_counter() - t0

            finished = metrics["finished_episode"] >= 0.5
            score = (
                metrics["hp_wait_mean"]
                + 0.05 * metrics["spot_jqt_mean"]
                + 200.0 * metrics["eviction_rate"]
            )

            self.logger.record("val/hp_wait_mean", metrics["hp_wait_mean"])
            self.logger.record("val/spot_jqt_mean", metrics["spot_jqt_mean"])
            self.logger.record("val/eviction_rate", metrics["eviction_rate"])
            self.logger.record("val/gpu_alloc_rate_active", metrics["gpu_alloc_rate_active"])
            self.logger.record("val/finished_episode", metrics["finished_episode"])
            self.logger.record("val/score", score)

            if self.verbose:
                print(f"\n[val @ {self.num_timesteps} steps, {dt:.1f}s] {format_metrics(metrics)}")

            if not finished:
                print("[val] Эпизод не завершён до лимита шагов — модель не сохраняется как best.")
            elif score < self.best_score:
                self.best_score = score
                self.no_improve_evals = 0
                self._save_checkpoint("best")
                if self.verbose:
                    print(f"[val] Новый лучший результат! score={score:.2f} -> best_model.zip")
            else:
                self.no_improve_evals += 1
                if self.verbose:
                    print(
                        f"[val] Без улучшения ({self.no_improve_evals}/{self.patience}), "
                        f"best_score={self.best_score:.2f}"
                    )
                if self.patience > 0 and self.no_improve_evals >= self.patience:
                    print("[val] Сработал early stopping.")
                    self._save_checkpoint("latest")
                    self._save_state()
                    return False

            self._save_checkpoint("latest")
            self._save_state()

        return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение MaskablePPO с PointerAttentionPolicy")
    parser.add_argument("--nodes_csv", type=str, default=str(PROJECT_ROOT / "node_info_df.csv"))
    parser.add_argument("--jobs_csv", type=str, default=str(PROJECT_ROOT / "job_info_df.csv"))
    parser.add_argument("--save_dir", type=str, default=str(PROJECT_ROOT / "checkpoints"))
    parser.add_argument("--tb_log", type=str, default=str(PROJECT_ROOT / "tb_logs"))

    parser.add_argument("--n_envs", type=int, default=8, help="Число параллельных CPU-сред")
    parser.add_argument("--n_steps", type=int, default=PPO_CONFIG["n_steps"], help="Шагов на среду за rollout")
    parser.add_argument("--batch_size", type=int, default=PPO_CONFIG["batch_size"], help="Размер мини-батча PPO")
    parser.add_argument("--n_epochs", type=int, default=PPO_CONFIG["n_epochs"], help="Число эпох PPO на rollout")
    parser.add_argument("--total_timesteps", type=int, default=PPO_CONFIG["total_timesteps"])
    parser.add_argument("--window_jobs", type=int, default=ENV_CONFIG["train_window_jobs"])
    parser.add_argument("--warmup_jobs", type=int, default=3500, help="Прогрев кластера до старта окна")
    parser.add_argument("--drain_timeout", type=float, default=ENV_CONFIG["train_drain_timeout"])

    parser.add_argument("--save_freq", type=int, default=50_000)
    parser.add_argument("--eval_freq", type=int, default=100_000)
    parser.add_argument("--val_max_jobs", type=int, default=15000, help="0 = весь val-сплит")
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Путь к чекпоинту .zip или 'auto' для продолжения с latest_model.zip",
    )
    args = parser.parse_args()

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
        print(f"[train] Используется GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("[train] CUDA не найдена, обучение на CPU.")

    nodes, train_jobs, val_jobs, _, org2idx, model2idx = load_and_split_trace(
        nodes_csv=args.nodes_csv,
        jobs_csv=args.jobs_csv,
    )
    n_gpu_models = len(model2idx)
    n_orgs = len(org2idx)

    vocab_info = {"org2idx": org2idx, "model2idx": model2idx}
    (save_dir / "vocab.json").write_text(json.dumps(vocab_info, indent=2), encoding="utf-8")

    env_fns = [
        make_train_env_fn(
            nodes=nodes,
            train_jobs=train_jobs,
            n_gpu_models=n_gpu_models,
            n_orgs=n_orgs,
            window_jobs=args.window_jobs,
            warmup_jobs=args.warmup_jobs,
            drain_timeout=args.drain_timeout,
        )
        for _ in range(args.n_envs)
    ]
    raw_vec_env = SubprocVecEnv(env_fns) if args.n_envs > 1 else DummyVecEnv(env_fns)
    raw_vec_env = VecMonitor(raw_vec_env)

    val_subset = val_jobs[: args.val_max_jobs] if args.val_max_jobs > 0 else val_jobs
    val_sim = Simulator(copy.deepcopy(nodes), copy.deepcopy(val_subset))
    val_env = GPUClusterEnv(
        val_sim,
        n_gpu_models=n_gpu_models,
        n_orgs=n_orgs,
        mode="eval",
    )

    resume_ckpt: Optional[Path] = None
    if args.resume == "auto":
        candidate = save_dir / "latest_model.zip"
        if candidate.exists():
            resume_ckpt = candidate
        else:
            print(f"[train] --resume auto: {candidate} не найден, старт с нуля.")
    elif args.resume is not None:
        resume_ckpt = Path(args.resume)

    best_score = float("inf")
    no_improve_evals = 0
    reset_num_timesteps = True

    if resume_ckpt is not None and resume_ckpt.exists():
        vec_candidate = resume_ckpt.with_name(resume_ckpt.stem.replace("_model", "") + "_vecnorm.pkl")
        if not vec_candidate.exists():
            vec_candidate = save_dir / "latest_vecnorm.pkl"

        if vec_candidate.exists():
            vec_env = VecNormalize.load(str(vec_candidate), raw_vec_env)
            vec_env.training = True
            vec_env.norm_reward = True
        else:
            vec_env = VecNormalize(
                raw_vec_env,
                norm_obs=False,
                norm_reward=True,
                clip_reward=10.0,
                gamma=PPO_CONFIG["gamma"],
            )

        state_file = save_dir / "train_state.json"
        if state_file.exists():
            st = json.loads(state_file.read_text(encoding="utf-8"))
            if st.get("best_score") is not None:
                best_score = float(st["best_score"])
            no_improve_evals = int(st.get("no_improve_evals", 0))

        print(f"[train] Возобновление обучения с {resume_ckpt} (best_score={best_score:.2f})")
        model = MaskablePPO.load(
            str(resume_ckpt),
            env=vec_env,
            device=device,
            tensorboard_log=args.tb_log,
        )
        reset_num_timesteps = False
    else:
        vec_env = VecNormalize(
            raw_vec_env,
            norm_obs=False,
            norm_reward=True,
            clip_reward=10.0,
            gamma=PPO_CONFIG["gamma"],
        )

        use_bf16 = bool(EXTRACTOR_CONFIG.get("use_bf16", True) and device == "cuda")
        lr_schedule = linear_schedule(
            PPO_CONFIG["learning_rate"],
            PPO_CONFIG["learning_rate_end"],
        )

        policy_kwargs = dict(
            attn_dim=EXTRACTOR_CONFIG["attn_dim"],
            use_bf16=use_bf16,
            features_extractor_class=ClusterFeaturesExtractor,
            features_extractor_kwargs=dict(
                features_dim=EXTRACTOR_CONFIG["final_dim"],
                node_emb_dim=EXTRACTOR_CONFIG["node_emb_dim"],
                job_emb_dim=EXTRACTOR_CONFIG["job_emb_dim"],
                global_emb_dim=EXTRACTOR_CONFIG["global_emb_dim"],
                gpu_emb_dim=EXTRACTOR_CONFIG["gpu_emb_dim"],
                org_emb_dim=EXTRACTOR_CONFIG["org_emb_dim"],
                n_gpu_models=n_gpu_models,
                n_orgs=n_orgs,
                use_bf16=use_bf16,
            ),
        )

        model = MaskablePPO(
            policy=PointerAttentionPolicy,
            env=vec_env,
            learning_rate=lr_schedule,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=PPO_CONFIG["gamma"],
            gae_lambda=PPO_CONFIG["gae_lambda"],
            clip_range=PPO_CONFIG["clip_range"],
            ent_coef=PPO_CONFIG["ent_coef"],
            max_grad_norm=PPO_CONFIG["max_grad_norm"],
            policy_kwargs=policy_kwargs,
            tensorboard_log=args.tb_log,
            device=device,
            seed=args.seed,
            verbose=1,
        )

    callback = CheckpointAndValCallback(
        val_env=val_env,
        save_dir=save_dir,
        vec_env=vec_env,
        save_freq=args.save_freq,
        eval_freq=args.eval_freq,
        patience=args.patience,
        best_score=best_score,
        no_improve_evals=no_improve_evals,
        verbose=1,
    )

    try:
        import rich
        import tqdm

        use_progress_bar = True
    except ImportError:
        use_progress_bar = False

    try:
        model.learn(
            total_timesteps=args.total_timesteps,
            callback=callback,
            reset_num_timesteps=reset_num_timesteps,
            progress_bar=use_progress_bar,
        )
        callback._save_checkpoint("final")
        callback._save_checkpoint("latest")
        callback._save_state()
        print("[train] Обучение успешно завершено.")
    except KeyboardInterrupt:
        print("\n[train] Получен Ctrl+C! Сохраняю чекпоинт для последующего возобновления...")
        callback._save_checkpoint("latest")
        callback._save_state()
        print(
            f"[train] Чекпоинт сохранён на {model.num_timesteps} шагах. "
            f"Для продолжения запустите с --resume auto"
        )
    finally:
        vec_env.close()


if __name__ == "__main__":
    main()