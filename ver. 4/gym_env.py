from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from config import ENV_CONFIG
from simulator import Simulator


class GPUClusterEnv(gym.Env):
    """
    Gymnasium-обёртка над Simulator для обучения и оценки RL-политик (MaskablePPO).
    Поддерживает два режима:
    - mode="train": если переданы snapshots - стартует со случайного плотного снапшота
      и крутит окно из window_jobs задач; иначе использует случайный срез + warmup_jobs.
    - mode="eval": последовательный прогон всего переданного сплита от начала до конца.
    """
    metadata = {"render_modes": []}

    def __init__(
        self,
        simulator: Simulator,
        n_gpu_models: int,
        n_orgs: int,
        mode: str = "eval",
        window_jobs: Optional[int] = None,
        warmup_jobs: Optional[int] = None,
        drain_timeout: Optional[float] = None,
        max_nodes: Optional[int] = None,
        # принимаем список готовых плотных снапшотов
        snapshots: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        super().__init__()
        if mode not in ("train", "eval"):
            raise ValueError(f"mode должен быть 'train' или 'eval', получено: {mode!r}")

        self.sim = simulator
        self.n_gpu_models = max(1, int(n_gpu_models))
        self.n_orgs = max(0, int(n_orgs))
        self.mode = mode
        self.snapshots = snapshots

        self.window_jobs = (
            int(ENV_CONFIG["train_window_jobs"])
            if window_jobs is None
            else int(window_jobs)
        )
        self.warmup_jobs = (
            int(ENV_CONFIG["train_warmup_jobs"])
            if warmup_jobs is None
            else int(warmup_jobs)
        )
        self.drain_timeout = (
            ENV_CONFIG["train_drain_timeout"]
            if (drain_timeout is None and mode == "train")
            else drain_timeout
        )

        self.max_nodes = (
            self.sim.num_nodes if max_nodes is None else int(max_nodes)
        )
        if self.max_nodes < self.sim.num_nodes:
            raise ValueError(
                f"max_nodes ({self.max_nodes}) не может быть меньше числа нод в симуляторе ({self.sim.num_nodes})"
            )

        self.obs_queue_len = self.sim.obs_queue_len
        self.delay_action_id = self.max_nodes

        self.observation_space = spaces.Dict(
            {
                "node_features": spaces.Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=(self.max_nodes, 14),
                    dtype=np.float32,
                ),
                "node_gpu_model": spaces.Box(
                    low=0,
                    high=max(self.n_gpu_models - 1, 0),
                    shape=(self.max_nodes,),
                    dtype=np.int64,
                ),
                "node_mask": spaces.Box(
                    low=0,
                    high=1,
                    shape=(self.max_nodes,),
                    dtype=np.int8,
                ),
                "job_features": spaces.Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=(self.obs_queue_len, 6),
                    dtype=np.float32,
                ),
                "job_gpu_model": spaces.Box(
                    low=0,
                    high=max(self.n_gpu_models - 1, 0),
                    shape=(self.obs_queue_len,),
                    dtype=np.int64,
                ),
                "job_org": spaces.Box(
                    low=0,
                    high=self.n_orgs,
                    shape=(self.obs_queue_len,),
                    dtype=np.int64,
                ),
                "job_mask": spaces.Box(
                    low=0,
                    high=1,
                    shape=(self.obs_queue_len,),
                    dtype=np.int8,
                ),
                "global_features": spaces.Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=(10,),
                    dtype=np.float32,
                ),
            }
        )

        self.action_space = spaces.Discrete(self.max_nodes + 1)

    def _pad_obs(self, obs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        n_sim = self.sim.num_nodes
        if n_sim == self.max_nodes:
            return obs

        node_features = np.zeros((self.max_nodes, 14), dtype=np.float32)
        node_features[:n_sim] = obs["node_features"]

        node_gpu_model = np.zeros((self.max_nodes,), dtype=np.int64)
        node_gpu_model[:n_sim] = obs["node_gpu_model"]

        node_mask = np.zeros((self.max_nodes,), dtype=np.int8)
        node_mask[:n_sim] = obs["node_mask"]

        return {
            "node_features": node_features,
            "node_gpu_model": node_gpu_model,
            "node_mask": node_mask,
            "job_features": obs["job_features"],
            "job_gpu_model": obs["job_gpu_model"],
            "job_org": obs["job_org"],
            "job_mask": obs["job_mask"],
            "global_features": obs["global_features"],
        }

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        super().reset(seed=seed)

        opts = options or {}
        total_jobs = len(self.sim.all_jobs)

        if "start_idx" in opts or "end_idx" in opts:
            start_idx = int(opts.get("start_idx", 0))
            end_idx = opts.get("end_idx", total_jobs)
            warmup = int(opts.get("warmup_jobs", 0))
            drain = opts.get("drain_timeout", None)
            raw_obs = self.sim.reset(
                start_idx=start_idx,
                end_idx=end_idx,
                warmup_jobs=warmup,
                drain_timeout=drain,
            )
        # при наличии снапшотов в train стартуем со случайного плотного снапшота
        elif self.mode == "train" and self.snapshots:
            snap_idx = int(self.np_random.integers(0, len(self.snapshots)))
            snap = self.snapshots[snap_idx]
            start_idx = int(snap["next_arrival_idx"])
            end_idx = min(start_idx + self.window_jobs, total_jobs)
            raw_obs = self.sim.load_snapshot(
                snap,
                window_jobs=self.window_jobs,
                drain_timeout=self.drain_timeout,
            )
        elif self.mode == "train" and total_jobs > self.window_jobs:
            max_start = total_jobs - self.window_jobs
            start_idx = int(self.np_random.integers(0, max_start + 1))
            end_idx = start_idx + self.window_jobs
            warmup = min(self.warmup_jobs, max(0, self.window_jobs // 4))
            drain = self.drain_timeout
            raw_obs = self.sim.reset(
                start_idx=start_idx,
                end_idx=end_idx,
                warmup_jobs=warmup,
                drain_timeout=drain,
            )
        else:
            start_idx = 0
            end_idx = total_jobs
            warmup = 0
            drain = self.drain_timeout if self.mode == "train" else None
            raw_obs = self.sim.reset(
                start_idx=start_idx,
                end_idx=end_idx,
                warmup_jobs=warmup,
                drain_timeout=drain,
            )

        obs = self._pad_obs(raw_obs)
        info = {
            "start_idx": start_idx,
            "end_idx": end_idx,
            "sim_time": self.sim.sim_time,
        }
        return obs, info

    def step(
        self, action: int
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        action_int = int(action)
        sim_action = self.sim.num_nodes if action_int == self.delay_action_id else action_int

        raw_obs, reward, done, info = self.sim.step(sim_action)
        obs = self._pad_obs(raw_obs)

        if done and len(self.sim.running_jobs) > 0:
            terminated = False
            truncated = True
        else:
            terminated = done
            truncated = False

        return obs, float(reward), terminated, truncated, info

    def action_masks(self) -> np.ndarray:
        sim_mask = self.sim.get_action_mask()
        if self.max_nodes == self.sim.num_nodes:
            return sim_mask

        full_mask = np.zeros(self.max_nodes + 1, dtype=bool)
        full_mask[: self.sim.num_nodes] = sim_mask[:-1]
        full_mask[self.delay_action_id] = sim_mask[-1]
        return full_mask