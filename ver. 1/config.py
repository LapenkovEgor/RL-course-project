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
EPS = 1e-6 # допуск для float-операций с дробными GPU/CPU

REWARD_CONFIG = {
    "w_hp": 1.0,
    "w_spot": 1.0,
    "w_eviction": 5.0,       # 1 эвикция ≈ 5 минут ожидания одной задачи
    "time_unit_sec": 60.0,   # масштаб dt в минутах
    "q_mode": "count",       # 'count' (интеграл от dt * len(queue) == total wait) | 'sum_wait'
}

ENV_CONFIG = {
    "obs_queue_len": 128,          # длина окна очереди в observation
    "max_nodes": None,             # None = len(nodes)
    "train_window_jobs": 4000,     # число задач в одном train-окне
    "train_warmup_jobs": 3500,      # число задач прогрева эвристикой до старта эпизода
    "train_drain_timeout": 21600.0,  # 6 часов после последнего submit_time в train-окне
    "ema_short_tau": 3600.0,       # 1 час для краткосрочной частоты эвикций на ноде
    "ema_long_tau": 86400.0,       # 24 часа для долгосрочной частоты эвикций на ноде
}

PPO_CONFIG = {
    "n_steps": 2048,
    "batch_size": 256,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.01,
    "learning_rate": 3e-4,
    "n_epochs": 10,
    "total_timesteps": 2_000_000,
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
}