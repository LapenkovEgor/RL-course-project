from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

NODE_COLUMNS = {
    "node_id": "node_name",
    "gpu_model": "gpu_model",
    "gpu_capacity": "gpu_capacity_num",
    "cpu_capacity": "cpu_num",
}

JOB_COLUMNS = {
    "job_id": "job_name",
    "org": "organization",
    "gpu_model": "gpu_model",
    "cpu_request": "cpu_request",
    "gpu_request": "gpu_request",
    "worker_num": "worker_num",
    "submit_time": "submit_time",
    "duration": "duration",
    "job_type": "job_type",
}

HP_VALUES = {"HP", "hp", "High-priority", "high"}
SPOT_VALUES = {"Spot", "spot", "LP", "lp"}

TIME_SCALE = 1.0
EPS = 1e-6

REWARD_CONFIG = {
    "w_hp": 2.0,
    "w_spot": 1.0,
    "w_eviction": 30.0,      # 1 эвикция ≈ 30 минут ожидания (без взрыва value_loss)
    "time_unit_sec": 60.0,
    "q_mode": "count",
}

ENV_CONFIG = {
    "obs_queue_len": 128,
    "max_nodes": None,
    "train_window_jobs": 4000,
    "train_warmup_jobs": 3500,
    "train_drain_timeout": 21600.0,
    "ema_short_tau": 3600.0,
    "ema_long_tau": 86400.0,
    "snapshot_start_job": 3_000,
    "snapshot_stop_job": 30_000,
    "snapshot_step_jobs": 1_500,
    "snapshot_min_alloc": 0.30,
    "snapshot_max_alloc": 0.75,
    "snapshot_max_queue": 3_000,
    "bc_steps": 16_000,
    "bc_epochs": 0,
}

PPO_CONFIG = {
    "n_steps": 512,
    "batch_size": 512,
    "gamma": 0.995,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.0005,
    "learning_rate": 3e-4,
    "learning_rate_end": 3e-5,
    "n_epochs": 8,
    "total_timesteps": 1_500_000,
    "max_grad_norm": 0.5,
}

EXTRACTOR_CONFIG = {
    "node_emb_dim": 64,
    "job_emb_dim": 64,
    "global_emb_dim": 32,
    "gpu_emb_dim": 8,
    "org_emb_dim": 8,
    "attn_dim": 64,
    "final_dim": 256,
    "use_bf16": True,
}