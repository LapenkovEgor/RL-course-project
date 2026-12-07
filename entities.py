from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


@dataclass
class Node:
    node_idx: int
    node_id: int
    gpu_model: int
    gpu_capacity: float
    cpu_capacity: float

    free_gpu: float = 0.0
    free_cpu: float = 0.0
    hp_gpu: float = 0.0
    hp_cpu: float = 0.0
    spot_gpu: float = 0.0
    spot_cpu: float = 0.0

    hp_jobs: Dict[int, Tuple[float, float]] = field(default_factory=dict)
    spot_jobs: Dict[int, Tuple[float, float]] = field(default_factory=dict)

    evict_ema_short: float = 0.0
    evict_ema_long: float = 0.0
    last_evict_time: float = 0.0

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.free_gpu = float(self.gpu_capacity)
        self.free_cpu = float(self.cpu_capacity)
        self.hp_gpu = 0.0
        self.hp_cpu = 0.0
        self.spot_gpu = 0.0
        self.spot_cpu = 0.0
        self.hp_jobs.clear()
        self.spot_jobs.clear()
        self.evict_ema_short = 0.0
        self.evict_ema_long = 0.0
        self.last_evict_time = 0.0

    def is_fully_hp_locked(self, eps: float = 1e-6) -> bool:
        return self.free_gpu <= eps and self.spot_gpu <= eps


@dataclass
class Job:
    job_idx: int
    job_id: int
    job_type: str
    gpu_model: int
    gpu_request: float
    cpu_request: float
    worker_num: int
    duration: float
    submit_time: float
    org_idx: int

    queue_wait_accum: float = 0.0
    enter_queue_time: Optional[float] = None
    num_evictions: int = 0
    assigned_nodes: Dict[int, int] = field(default_factory=dict)
    start_time: Optional[float] = None
    completion_time: Optional[float] = None
    is_running: bool = False
    is_done: bool = False
    is_failed: bool = False
    current_run: int = 0

    @property
    def total_gpu_request(self) -> float:
        return self.gpu_request * self.worker_num

    @property
    def total_cpu_request(self) -> float:
        return self.cpu_request * self.worker_num

    def current_queue_wait(self, now: float) -> float:
        if self.enter_queue_time is not None:
            return self.queue_wait_accum + max(0.0, now - self.enter_queue_time)
        return self.queue_wait_accum

    def runtime_so_far(self, now: float) -> float:
        if self.is_running and self.start_time is not None:
            return max(0.0, now - self.start_time)
        return 0.0

    def reset(self) -> None:
        self.queue_wait_accum = 0.0
        self.enter_queue_time = None
        self.num_evictions = 0
        self.assigned_nodes.clear()
        self.start_time = None
        self.completion_time = None
        self.is_running = False
        self.is_done = False
        self.is_failed = False
        self.current_run = 0