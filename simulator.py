import heapq
import math
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from config import ENV_CONFIG, EPS, REWARD_CONFIG
from entities import Job, Node


class Simulator:
    """
    Быстрый event-driven симулятор GPU-кластера с поддержкой:
    - гетерогенных нод и дробных GPU/CPU запросов,
    - gang-планирования с multi-worker размещением на одной ноде,
    - вытеснения Spot-задач ради HP (youngest-first),
    - NumPy-состояния нод для быстрой генерации масок и наблюдений,
    - автоматического пропуска неразместимых задач до следующей точки принятия решения,
    - O(1) счётчиков очереди и train-окон с warm-up и drain timeout.
    """

    def __init__(
        self,
        nodes: List[Node],
        jobs: List[Job],
        reward_config: Optional[Dict] = None,
        env_config: Optional[Dict] = None,
    ) -> None:
        self.nodes = nodes
        self.all_jobs = jobs
        self.num_nodes = len(nodes)

        self.reward_cfg = {**REWARD_CONFIG, **(reward_config or {})}
        self.env_cfg = {**ENV_CONFIG, **(env_config or {})}

        self.obs_queue_len = int(self.env_cfg["obs_queue_len"])
        self.ema_short_tau = float(self.env_cfg["ema_short_tau"])
        self.ema_long_tau = float(self.env_cfg["ema_long_tau"])

        # Статические NumPy-массивы нод
        self.node_gpu_model = np.array([n.gpu_model for n in nodes], dtype=np.int64)
        self.node_gpu_cap = np.array([n.gpu_capacity for n in nodes], dtype=np.float64)
        self.node_cpu_cap = np.array([n.cpu_capacity for n in nodes], dtype=np.float64)
        self.total_cluster_gpu = float(np.sum(self.node_gpu_cap))

        # Предрасчёт индексов нод по каждой GPU-модели
        self.model_node_indices: Dict[int, np.ndarray] = {}
        for m in np.unique(self.node_gpu_model):
            self.model_node_indices[int(m)] = np.where(self.node_gpu_model == m)[0]

        # Динамические NumPy-массивы нод
        self.node_free_gpu = np.zeros(self.num_nodes, dtype=np.float64)
        self.node_free_cpu = np.zeros(self.num_nodes, dtype=np.float64)
        self.node_hp_gpu = np.zeros(self.num_nodes, dtype=np.float64)
        self.node_hp_cpu = np.zeros(self.num_nodes, dtype=np.float64)
        self.node_spot_gpu = np.zeros(self.num_nodes, dtype=np.float64)
        self.node_spot_cpu = np.zeros(self.num_nodes, dtype=np.float64)
        self.node_evict_short = np.zeros(self.num_nodes, dtype=np.float64)
        self.node_evict_long = np.zeros(self.num_nodes, dtype=np.float64)
        self.node_last_evict_t = np.zeros(self.num_nodes, dtype=np.float64)

        # Состояние эпизода
        self.sim_time: float = 0.0
        self.time_offset: float = 0.0
        self.start_idx: int = 0
        self.end_idx: int = len(self.all_jobs)
        self.next_arrival_idx: int = 0
        self.drain_timeout: Optional[float] = None
        self.last_window_submit_time: float = 0.0

        self.queue: List[Job] = []
        self._q_hp_count: int = 0
        self._q_spot_count: int = 0
        self._q_hp_gpu: float = 0.0
        self._q_spot_gpu: float = 0.0
        self._delayed_this_step: Set[int] = set()

        self.running_jobs: Dict[int, Job] = {}
        self.completion_heap: List[Tuple[float, int, int]] = []  # (time, job_idx, run_id)

        self.completed_hp: List[Job] = []
        self.completed_spot: List[Job] = []
        self.failed_jobs: List[Job] = []

        self.eviction_count: int = 0
        self.total_spot_submitted: int = 0
        self.total_spot_runs: int = 0
        self.utilization_sum: float = 0.0
        self.utilization_time: float = 0.0
        self.active_utilization_sum: float = 0.0
        self.active_utilization_time: float = 0.0

        self.delays_since_placement: int = 0
        self._step_wait_penalty_hp: float = 0.0
        self._step_wait_penalty_spot: float = 0.0

        self.reset()

    def reset(
        self,
        start_idx: int = 0,
        end_idx: Optional[int] = None,
        warmup_jobs: int = 0,
        drain_timeout: Optional[float] = None,
    ) -> Dict[str, np.ndarray]:
        self.start_idx = max(0, start_idx)
        self.end_idx = len(self.all_jobs) if end_idx is None else min(end_idx, len(self.all_jobs))
        self.drain_timeout = drain_timeout

        for node in self.nodes:
            node.reset()

        for i in range(self.start_idx, self.end_idx):
            self.all_jobs[i].reset()

        self.node_free_gpu[:] = self.node_gpu_cap
        self.node_free_cpu[:] = self.node_cpu_cap
        self.node_hp_gpu.fill(0.0)
        self.node_hp_cpu.fill(0.0)
        self.node_spot_gpu.fill(0.0)
        self.node_spot_cpu.fill(0.0)
        self.node_evict_short.fill(0.0)
        self.node_evict_long.fill(0.0)
        self.node_last_evict_t.fill(0.0)

        self.sim_time = 0.0
        if self.start_idx < self.end_idx:
            self.time_offset = self.all_jobs[self.start_idx].submit_time
            self.last_window_submit_time = (
                self.all_jobs[self.end_idx - 1].submit_time - self.time_offset
            )
        else:
            self.time_offset = 0.0
            self.last_window_submit_time = 0.0

        self.next_arrival_idx = self.start_idx
        self._q_clear()
        self._delayed_this_step.clear()
        self.running_jobs.clear()
        self.completion_heap.clear()

        self._reset_episode_metrics()
        self.delays_since_placement = 0
        self._step_wait_penalty_hp = 0.0
        self._step_wait_penalty_spot = 0.0

        self._process_arrivals(0.0)
        self._advance_to_next_decision()

        # Опциональный прогрев кластера жадной best-fit эвристикой
        if warmup_jobs > 0 and self.start_idx + warmup_jobs < self.end_idx:
            warmup_end_idx = self.start_idx + warmup_jobs
            while self.next_arrival_idx < warmup_end_idx or (
                self.queue and self.next_arrival_idx <= warmup_end_idx
            ):
                if self._check_done():
                    break
                action = self.greedy_best_fit_action()
                self.step(action)
                if self.next_arrival_idx >= warmup_end_idx and not self.queue:
                    break
            # Сбрасываем статистику метрик после warm-up (ноды и running_jobs сохраняются)
            self._reset_episode_metrics()
            self.delays_since_placement = 0
            self._step_wait_penalty_hp = 0.0
            self._step_wait_penalty_spot = 0.0

        return self._make_obs()

    def _reset_episode_metrics(self) -> None:
        self.completed_hp.clear()
        self.completed_spot.clear()
        self.failed_jobs.clear()
        self.eviction_count = 0
        self.total_spot_submitted = 0
        self.total_spot_runs = 0
        self.utilization_sum = 0.0
        self.utilization_time = 0.0
        self.active_utilization_sum = 0.0
        self.active_utilization_time = 0.0

    def _rel_submit_time(self, job: Job) -> float:
        return job.submit_time - self.time_offset

    # O(1) управление счётчиками очереди


    def _q_on_add(self, job: Job) -> None:
        if job.job_type == "hp":
            self._q_hp_count += 1
            self._q_hp_gpu += job.total_gpu_request
        else:
            self._q_spot_count += 1
            self._q_spot_gpu += job.total_gpu_request

    def _q_on_remove(self, job: Job) -> None:
        if job.job_type == "hp":
            self._q_hp_count = max(0, self._q_hp_count - 1)
            self._q_hp_gpu = max(0.0, self._q_hp_gpu - job.total_gpu_request)
        else:
            self._q_spot_count = max(0, self._q_spot_count - 1)
            self._q_spot_gpu = max(0.0, self._q_spot_gpu - job.total_gpu_request)

    def _q_clear(self) -> None:
        self.queue.clear()
        self._q_hp_count = 0
        self._q_spot_count = 0
        self._q_hp_gpu = 0.0
        self._q_spot_gpu = 0.0

    # События и время

    def _process_arrivals(self, up_to_time: float) -> None:
        while self.next_arrival_idx < self.end_idx:
            job = self.all_jobs[self.next_arrival_idx]
            rel_t = self._rel_submit_time(job)
            if rel_t <= up_to_time + EPS:
                job.enter_queue_time = rel_t
                if job.job_type == "spot":
                    self.total_spot_submitted += 1
                self._enqueue(job)
                self.next_arrival_idx += 1
            else:
                break

    def _enqueue(self, job: Job) -> None:
        """
        HP вставляются после последней HP в очереди (сохраняя FIFO внутри HP,
        даже если Spot временно выдвинулась на queue[0] для backfill).
        Spot вставляются в конец.
        """
        self._q_on_add(job)
        if job.job_type == "hp":
            last_hp_idx = -1
            for idx, q_job in enumerate(self.queue):
                if q_job.job_type == "hp":
                    last_hp_idx = idx
            self.queue.insert(last_hp_idx + 1, job)
        else:
            self.queue.append(job)

    def _enqueue_evicted_spot(self, job: Job) -> None:
        """Вытесненная Spot вставляется в начало Spot-группы (сразу после последней HP)"""
        self._q_on_add(job)
        last_hp_idx = -1
        for idx, q_job in enumerate(self.queue):
            if q_job.job_type == "hp":
                last_hp_idx = idx
        self.queue.insert(last_hp_idx + 1, job)

    def _process_completions(self, at_time: float) -> None:
        while self.completion_heap and self.completion_heap[0][0] <= at_time + EPS:
            comp_t, job_idx, run_id = heapq.heappop(self.completion_heap)
            job = self.all_jobs[job_idx]
            if not job.is_running or job.current_run != run_id:
                continue  # stale guard после вытеснения
            self._free_job_resources(job)
            job.is_running = False
            job.is_done = True
            job.completion_time = comp_t
            self.running_jobs.pop(job.job_idx, None)
            if job.job_type == "hp":
                self.completed_hp.append(job)
            else:
                self.completed_spot.append(job)

    def _accumulate_step_wait(self, dt: float) -> None:
        if dt <= 0.0 or not self.queue:
            return
        time_unit = float(self.reward_cfg["time_unit_sec"])
        q_mode = self.reward_cfg.get("q_mode", "count")
        if q_mode == "sum_wait":
            q_hp = sum(j.current_queue_wait(self.sim_time) for j in self.queue if j.job_type == "hp")
            q_spot = sum(j.current_queue_wait(self.sim_time) for j in self.queue if j.job_type == "spot")
        else:
            q_hp = self._q_hp_count
            q_spot = self._q_spot_count
        self._step_wait_penalty_hp += (dt / time_unit) * q_hp
        self._step_wait_penalty_spot += (dt / time_unit) * q_spot

    def _advance_time(self) -> bool:
        """Продвигает sim_time до ближайшего события (completion или arrival)."""
        candidates: List[float] = []
        if self.completion_heap:
            candidates.append(self.completion_heap[0][0])
        if self.next_arrival_idx < self.end_idx:
            candidates.append(self._rel_submit_time(self.all_jobs[self.next_arrival_idx]))

        if not candidates:
            return False

        next_t = max(self.sim_time, min(candidates))

        # Если активен drain_timeout и все задачи уже пришли — ограничиваем прыжок по времени
        if (
            self.drain_timeout is not None
            and self.next_arrival_idx >= self.end_idx
            and not self.queue
        ):
            limit_t = self.last_window_submit_time + self.drain_timeout
            if next_t > limit_t:
                dt = limit_t - self.sim_time
                self._accumulate_step_wait(dt)
                self._update_utilization_stats(self.sim_time, limit_t)
                self.sim_time = limit_t
                return False

        dt = next_t - self.sim_time
        self._accumulate_step_wait(dt)
        self._update_utilization_stats(self.sim_time, next_t)
        self.sim_time = next_t
        self._process_completions(self.sim_time)
        self._process_arrivals(self.sim_time)
        return True

    def _update_utilization_stats(self, t_old: float, t_new: float) -> None:
        dt = t_new - t_old
        if dt <= 0.0 or self.total_cluster_gpu <= 0.0:
            return
        occupied = float(np.sum(self.node_hp_gpu) + np.sum(self.node_spot_gpu))
        alloc_ratio = max(0.0, min(1.0, occupied / self.total_cluster_gpu))
        self.utilization_sum += alloc_ratio * dt
        self.utilization_time += dt

        t_act_end = min(t_new, self.last_window_submit_time)
        if t_act_end > t_old:
            dt_act = t_act_end - t_old
            self.active_utilization_sum += alloc_ratio * dt_act
            self.active_utilization_time += dt_act

    # Ресурсы нод

    def _reserve_workers(self, node_idx: int, job: Job, n_workers: int) -> None:
        gpu_amt = job.gpu_request * n_workers
        cpu_amt = job.cpu_request * n_workers
        node = self.nodes[node_idx]

        node.free_gpu = max(0.0, node.free_gpu - gpu_amt)
        node.free_cpu = max(0.0, node.free_cpu - cpu_amt)
        self.node_free_gpu[node_idx] = node.free_gpu
        self.node_free_cpu[node_idx] = node.free_cpu

        if job.job_type == "hp":
            node.hp_gpu += gpu_amt
            node.hp_cpu += cpu_amt
            prev_g, prev_c = node.hp_jobs.get(job.job_idx, (0.0, 0.0))
            node.hp_jobs[job.job_idx] = (prev_g + gpu_amt, prev_c + cpu_amt)
            self.node_hp_gpu[node_idx] = node.hp_gpu
            self.node_hp_cpu[node_idx] = node.hp_cpu
        else:
            node.spot_gpu += gpu_amt
            node.spot_cpu += cpu_amt
            prev_g, prev_c = node.spot_jobs.get(job.job_idx, (0.0, 0.0))
            node.spot_jobs[job.job_idx] = (prev_g + gpu_amt, prev_c + cpu_amt)
            self.node_spot_gpu[node_idx] = node.spot_gpu
            self.node_spot_cpu[node_idx] = node.spot_cpu

        job.assigned_nodes[node_idx] = job.assigned_nodes.get(node_idx, 0) + n_workers

    def _free_job_resources(self, job: Job) -> None:
        for node_idx, n_workers in job.assigned_nodes.items():
            node = self.nodes[node_idx]
            if job.job_type == "hp":
                gpu_amt, cpu_amt = node.hp_jobs.pop(job.job_idx, (0.0, 0.0))
                node.hp_gpu = max(0.0, node.hp_gpu - gpu_amt)
                node.hp_cpu = max(0.0, node.hp_cpu - cpu_amt)
                self.node_hp_gpu[node_idx] = node.hp_gpu
                self.node_hp_cpu[node_idx] = node.hp_cpu
            else:
                gpu_amt, cpu_amt = node.spot_jobs.pop(job.job_idx, (0.0, 0.0))
                node.spot_gpu = max(0.0, node.spot_gpu - gpu_amt)
                node.spot_cpu = max(0.0, node.spot_cpu - cpu_amt)
                self.node_spot_gpu[node_idx] = node.spot_gpu
                self.node_spot_cpu[node_idx] = node.spot_cpu

            node.free_gpu = min(node.gpu_capacity, node.free_gpu + gpu_amt)
            node.free_cpu = min(node.cpu_capacity, node.free_cpu + cpu_amt)
            self.node_free_gpu[node_idx] = node.free_gpu
            self.node_free_cpu[node_idx] = node.free_cpu

        job.assigned_nodes.clear()

    # Feasibility и Gang-планирование

    def _worker_capacities(
        self,
        job: Job,
        allow_spot_preempt: bool,
        node_indices: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Возвращает (node_indices, max_workers_per_node) для совместимых нод."""
        idxs = self.model_node_indices.get(job.gpu_model)
        if idxs is None or len(idxs) == 0:
            empty = np.empty(0, dtype=np.int64)
            return empty, empty
        if node_indices is not None:
            idxs = node_indices

        if allow_spot_preempt:
            avail_gpu = self.node_free_gpu[idxs] + self.node_spot_gpu[idxs]
            avail_cpu = self.node_free_cpu[idxs] + self.node_spot_cpu[idxs]
        else:
            avail_gpu = self.node_free_gpu[idxs]
            avail_cpu = self.node_free_cpu[idxs]

        w_gpu = np.floor((avail_gpu + EPS) / job.gpu_request).astype(np.int64)
        if job.cpu_request > EPS:
            w_cpu = np.floor((avail_cpu + EPS) / job.cpu_request).astype(np.int64)
            w_cap = np.minimum(w_gpu, w_cpu)
        else:
            w_cap = w_gpu

        np.maximum(w_cap, 0, out=w_cap)
        return idxs, w_cap

    def _job_fits_now(self, job: Job, allow_spot_preempt: bool) -> bool:
        _, w_cap = self._worker_capacities(job, allow_spot_preempt=allow_spot_preempt)
        return int(np.sum(w_cap)) >= job.worker_num

    def _find_next_placeable_index(self) -> int:
        """
        Ищет первую неотложенную на текущем шаге задачу в очереди, которая реально
        может быть размещена прямо сейчас. Кэширует проверки по сигнатуре ресурсов.
        """
        fit_cache: Dict[Tuple[int, str, float, float, int], bool] = {}
        for idx, job in enumerate(self.queue):
            if job.job_idx in self._delayed_this_step:
                continue
            key = (job.gpu_model, job.job_type, job.gpu_request, job.cpu_request, job.worker_num)
            fits = fit_cache.get(key)
            if fits is None:
                fits = self._job_fits_now(job, allow_spot_preempt=(job.job_type == "hp"))
                fit_cache[key] = fits
            if fits:
                return idx
        return -1

    def _advance_to_next_decision(self) -> None:
        """
        Продвигает симулятор до ближайшего состояния, где:
        - либо в queue[0] стоит реально разместимая задача,
        - либо эпизод завершён (или оставшиеся задачи физически невыполнимы).
        """
        while True:
            if self._check_done():
                break
            if self.queue:
                idx = self._find_next_placeable_index()
                if idx >= 0:
                    if idx > 0:
                        job = self.queue.pop(idx)
                        self.queue.insert(0, job)
                    break

            advanced = self._advance_time()
            self._delayed_this_step.clear()
            self.delays_since_placement = 0
            if not advanced:
                if self.queue and not self.running_jobs:
                    for q_job in self.queue:
                        q_job.is_failed = True
                        self.failed_jobs.append(q_job)
                    self._q_clear()
                break

    # Очередь и delay

    def get_head_job(self) -> Optional[Job]:
        return self.queue[0] if self.queue else None

    def _delay_head(self) -> None:
        """
        Переносит отложенную голову в конец своей приоритетной группы (HP в конец HP, Spot в конец очереди).
        """
        if len(self.queue) <= 1:
            return
        head = self.queue.pop(0)
        if head.job_type == "hp":
            last_hp_idx = -1
            for idx, q_job in enumerate(self.queue):
                if q_job.job_type == "hp":
                    last_hp_idx = idx
            self.queue.insert(last_hp_idx + 1, head)
        else:
            self.queue.append(head)

    # Размещение и вытеснение
  
    def _record_node_eviction(self, node_idx: int) -> None:
        node = self.nodes[node_idx]
        dt = max(0.0, self.sim_time - node.last_evict_time)
        if dt > 0.0:
            node.evict_ema_short *= math.exp(-dt / self.ema_short_tau)
            node.evict_ema_long *= math.exp(-dt / self.ema_long_tau)
        node.evict_ema_short += 1.0
        node.evict_ema_long += 1.0
        node.last_evict_time = self.sim_time

        self.node_evict_short[node_idx] = node.evict_ema_short
        self.node_evict_long[node_idx] = node.evict_ema_long
        self.node_last_evict_t[node_idx] = self.sim_time

    def _evict_spot_job(self, spot_job: Job) -> None:
        affected_nodes = list(spot_job.assigned_nodes.keys())
        self._free_job_resources(spot_job)
        for n_idx in affected_nodes:
            self._record_node_eviction(n_idx)

        spot_job.is_running = False
        spot_job.start_time = None
        spot_job.completion_time = None
        spot_job.num_evictions += 1
        spot_job.enter_queue_time = self.sim_time
        self.running_jobs.pop(spot_job.job_idx, None)
        self.eviction_count += 1
        self._enqueue_evicted_spot(spot_job)

    def _preempt_for_hp(self, hp_job: Job, anchor_node_idx: int) -> int:
        """
        Вытесняет минимально необходимое число Spot-задач (сначала последние запущенные):
        1) На якоре - пока не освободится место хотя бы для 1 воркера.
        2) По всем совместимым нодам модели - пока sum(w_cap_free) < hp_job.worker_num.
        """
        evictions = 0

        # Шаг 1: освободить >= 1 воркер на выбранном якоре
        while True:
            _, anchor_cap = self._worker_capacities(
                hp_job,
                allow_spot_preempt=False,
                node_indices=np.array([anchor_node_idx], dtype=np.int64),
            )
            if anchor_cap[0] >= 1:
                break
            anchor_spots = [
                self.all_jobs[j_idx] for j_idx in self.nodes[anchor_node_idx].spot_jobs.keys()
            ]
            if not anchor_spots:
                break
            anchor_spots.sort(
                key=lambda j: j.current_queue_wait(self.sim_time) + j.runtime_so_far(self.sim_time)
            )
            self._evict_spot_job(anchor_spots[0])
            evictions += 1

        # Шаг 2: добрать суммарную вместимость по модели до worker_num
        while True:
            _, w_cap_free = self._worker_capacities(hp_job, allow_spot_preempt=False)
            if int(np.sum(w_cap_free)) >= hp_job.worker_num:
                break
            candidate_spots = [
                j for j in self.running_jobs.values()
                if j.job_type == "spot" and j.gpu_model == hp_job.gpu_model
            ]
            if not candidate_spots:
                break
            candidate_spots.sort(
                key=lambda j: j.current_queue_wait(self.sim_time) + j.runtime_so_far(self.sim_time)
            )
            self._evict_spot_job(candidate_spots[0])
            evictions += 1

        return evictions

    def _allocate_free(self, job: Job, anchor_node_idx: int) -> bool:
        """Размещает все worker_num воркеров на свободных ресурсах (якорь + greedy best-fit)."""
        idxs, w_cap = self._worker_capacities(job, allow_spot_preempt=False)
        anchor_pos = np.where(idxs == anchor_node_idx)[0]
        if len(anchor_pos) == 0 or w_cap[anchor_pos[0]] < 1:
            return False
        if int(np.sum(w_cap)) < job.worker_num:
            return False

        remaining = job.worker_num
        anchor_take = min(int(w_cap[anchor_pos[0]]), remaining)
        self._reserve_workers(anchor_node_idx, job, anchor_take)
        remaining -= anchor_take

        if remaining > 0:
            other_mask = (idxs != anchor_node_idx) & (w_cap > 0)
            cand_idxs = idxs[other_mask]
            cand_caps = w_cap[other_mask]

            leftover_gpu = self.node_free_gpu[cand_idxs] - cand_caps * job.gpu_request
            order = np.argsort(leftover_gpu, kind="stable")
            for pos in order:
                if remaining <= 0:
                    break
                n_idx = int(cand_idxs[pos])
                take = min(int(cand_caps[pos]), remaining)
                self._reserve_workers(n_idx, job, take)
                remaining -= take

        if remaining > 0:
            self._free_job_resources(job)
            return False

        job.queue_wait_accum = job.current_queue_wait(self.sim_time)
        job.enter_queue_time = None
        job.start_time = self.sim_time
        job.completion_time = self.sim_time + job.duration
        job.is_running = True
        job.current_run += 1

        if job.job_type == "spot":
            self.total_spot_runs += 1

        self.running_jobs[job.job_idx] = job
        heapq.heappush(self.completion_heap, (job.completion_time, job.job_idx, job.current_run))
        popped = self.queue.pop(0)
        self._q_on_remove(popped)
        return True

    def _try_place(self, job: Job, anchor_node_idx: int) -> Tuple[bool, int]:
        if anchor_node_idx < 0 or anchor_node_idx >= self.num_nodes:
            return False, 0
        if self.node_gpu_model[anchor_node_idx] != job.gpu_model:
            return False, 0

        allow_preempt = job.job_type == "hp"
        _, anchor_cap = self._worker_capacities(
            job,
            allow_spot_preempt=allow_preempt,
            node_indices=np.array([anchor_node_idx], dtype=np.int64),
        )
        if anchor_cap[0] < 1:
            return False, 0
        if not self._job_fits_now(job, allow_spot_preempt=allow_preempt):
            return False, 0

        evictions = 0
        if allow_preempt:
            _, w_free = self._worker_capacities(job, allow_spot_preempt=False)
            anchor_free_ok = False
            idxs = self.model_node_indices[job.gpu_model]
            anchor_pos = np.where(idxs == anchor_node_idx)[0]
            if len(anchor_pos) > 0 and w_free[anchor_pos[0]] >= 1:
                anchor_free_ok = True
            if not anchor_free_ok or int(np.sum(w_free)) < job.worker_num:
                evictions = self._preempt_for_hp(job, anchor_node_idx)

        success = self._allocate_free(job, anchor_node_idx)
        return success, evictions

    # маска действий, награда, наблюдение, шаг

    def get_action_mask(self) -> np.ndarray:
        mask = np.zeros(self.num_nodes + 1, dtype=bool)

        head = self.get_head_job()
        if head is None:
            mask[self.num_nodes] = True
            return mask

        allow_preempt = head.job_type == "hp"
        idxs, w_cap = self._worker_capacities(head, allow_spot_preempt=allow_preempt)
        has_valid_nodes = False
        if len(idxs) > 0 and int(np.sum(w_cap)) >= head.worker_num:
            valid_nodes = idxs[w_cap >= 1]
            if len(valid_nodes) > 0:
                mask[valid_nodes] = True
                has_valid_nodes = True

        # delay разрешается ТОЛЬКО как fallback, если ни одна нода не подходит
        if not has_valid_nodes:
            mask[self.num_nodes] = True
        return mask

    def greedy_best_fit_action(self) -> int:
        """Быстрая базовая эвристика best-fit для warm-up и sanity-прогона."""
        mask = self.get_action_mask()
        valid_nodes = np.where(mask[:-1])[0]
        if len(valid_nodes) == 0:
            return self.num_nodes

        head = self.get_head_job()
        assert head is not None
        if head.job_type == "hp":
            avail_gpu = self.node_free_gpu[valid_nodes]
            has_free = avail_gpu + EPS >= head.gpu_request
            if np.any(has_free):
                cand = valid_nodes[has_free]
                best = cand[int(np.argmin(self.node_free_gpu[cand]))]
                return int(best)
            best = valid_nodes[int(np.argmin(self.node_spot_gpu[valid_nodes]))]
            return int(best)
        else:
            best = valid_nodes[int(np.argmin(self.node_free_gpu[valid_nodes]))]
            return int(best)

    def _compute_step_reward(self, evictions_this_step: int) -> float:
        w_hp = float(self.reward_cfg["w_hp"])
        w_spot = float(self.reward_cfg["w_spot"])
        w_evict = float(self.reward_cfg["w_eviction"])
        return -(
            w_hp * self._step_wait_penalty_hp
            + w_spot * self._step_wait_penalty_spot
            + w_evict * evictions_this_step
        )

    def _check_done(self) -> bool:
        if (
            self.drain_timeout is not None
            and self.next_arrival_idx >= self.end_idx
            and not self.queue
            and self.sim_time >= self.last_window_submit_time + self.drain_timeout - EPS
        ):
            return True
        return (
            self.next_arrival_idx >= self.end_idx
            and len(self.running_jobs) == 0
            and len(self.queue) == 0
        )

    def _make_obs(self) -> Dict[str, np.ndarray]:
        t_now = self.sim_time

        gpu_cap = np.maximum(self.node_gpu_cap, EPS)
        cpu_cap = np.maximum(self.node_cpu_cap, EPS)
        dt_evict = np.maximum(0.0, t_now - self.node_last_evict_t)
        evict_short_now = self.node_evict_short * np.exp(-dt_evict / self.ema_short_tau)
        evict_long_now = self.node_evict_long * np.exp(-dt_evict / self.ema_long_tau)

        # 6 парных признаков каждой ноды относительно текущей head-задачи
        is_valid = np.zeros(self.num_nodes, dtype=np.float32)
        will_preempt = np.zeros(self.num_nodes, dtype=np.float32)
        preempt_waste_log = np.zeros(self.num_nodes, dtype=np.float32)
        leftover_gpu_ratio = np.zeros(self.num_nodes, dtype=np.float32)
        same_type_coloc = np.zeros(self.num_nodes, dtype=np.float32)
        other_type_present = np.zeros(self.num_nodes, dtype=np.float32)

        head = self.get_head_job()
        if head is not None:
            mask = self.get_action_mask()
            valid_mask = mask[:-1]
            is_valid = valid_mask.astype(np.float32)

            idxs = self.model_node_indices.get(head.gpu_model)
            if idxs is not None and len(idxs) > 0:
                is_hp = head.job_type == "hp"
                same_type_coloc[idxs] = (
                    (self.node_hp_gpu[idxs] if is_hp else self.node_spot_gpu[idxs]) / gpu_cap[idxs]
                ).astype(np.float32)
                other_gpu = self.node_spot_gpu[idxs] if is_hp else self.node_hp_gpu[idxs]
                other_type_present[idxs] = (other_gpu > EPS).astype(np.float32)

            valid_idxs = np.where(valid_mask)[0]
            if len(valid_idxs) > 0:
                _, w_free = self._worker_capacities(
                    head, allow_spot_preempt=False, node_indices=valid_idxs
                )
                need_preempt = w_free < 1
                will_preempt[valid_idxs] = need_preempt.astype(np.float32)

                # Остаток свободных GPU после посадки максимально возможного числа воркеров на ноду
                no_preempt_idxs = valid_idxs[~need_preempt]
                if len(no_preempt_idxs) > 0:
                    take_f = np.minimum(w_free[~need_preempt], head.worker_num)
                    rem_f = np.maximum(
                        0.0, self.node_free_gpu[no_preempt_idxs] - take_f * head.gpu_request
                    )
                    leftover_gpu_ratio[no_preempt_idxs] = (
                        rem_f / gpu_cap[no_preempt_idxs]
                    ).astype(np.float32)

                preempt_idxs = valid_idxs[need_preempt]
                if len(preempt_idxs) > 0:
                    _, w_all = self._worker_capacities(
                        head, allow_spot_preempt=True, node_indices=preempt_idxs
                    )
                    take_a = np.minimum(w_all, head.worker_num)
                    avail_a = self.node_free_gpu[preempt_idxs] + self.node_spot_gpu[preempt_idxs]
                    rem_a = np.maximum(0.0, avail_a - take_a * head.gpu_request)
                    leftover_gpu_ratio[preempt_idxs] = (
                        rem_a / gpu_cap[preempt_idxs]
                    ).astype(np.float32)

                    for n_idx in preempt_idxs:
                        spot_ids = self.nodes[int(n_idx)].spot_jobs.keys()
                        if spot_ids:
                            waste = sum(
                                (
                                    self.all_jobs[j_id].current_queue_wait(t_now)
                                    + self.all_jobs[j_id].runtime_so_far(t_now)
                                )
                                * self.all_jobs[j_id].total_gpu_request
                                for j_id in spot_ids
                            )
                            preempt_waste_log[int(n_idx)] = math.log1p(waste) / 18.0

        node_features = np.stack(
            [
                self.node_free_gpu / gpu_cap,
                self.node_free_cpu / cpu_cap,
                self.node_hp_gpu / gpu_cap,
                self.node_spot_gpu / gpu_cap,
                np.log1p(self.node_gpu_cap) / 3.0,
                np.log1p(self.node_cpu_cap) / 6.0,
                np.log1p(evict_short_now) / 3.0,
                np.log1p(evict_long_now) / 4.0,
                is_valid,
                will_preempt,
                preempt_waste_log,
                leftover_gpu_ratio,
                same_type_coloc,
                other_type_present,
            ],
            axis=1,
        ).astype(np.float32)

        node_mask = ((self.node_free_gpu > EPS) | (self.node_spot_gpu > EPS)).astype(np.int8)

        q_len = min(len(self.queue), self.obs_queue_len)
        job_features = np.zeros((self.obs_queue_len, 6), dtype=np.float32)
        job_gpu_model = np.zeros((self.obs_queue_len,), dtype=np.int64)
        job_org = np.zeros((self.obs_queue_len,), dtype=np.int64)
        job_mask = np.zeros((self.obs_queue_len,), dtype=np.int8)

        for i in range(q_len):
            j = self.queue[i]
            job_features[i, 0] = 1.0 if j.job_type == "hp" else 0.0
            job_features[i, 1] = math.log1p(j.gpu_request) / 3.0
            job_features[i, 2] = math.log1p(j.cpu_request) / 6.0
            job_features[i, 3] = math.log1p(j.worker_num) / 5.0
            job_features[i, 4] = math.log1p(j.current_queue_wait(t_now)) / 10.0
            job_features[i, 5] = math.log1p(j.num_evictions) / 3.0
            job_gpu_model[i] = j.gpu_model
            job_org[i] = j.org_idx
            job_mask[i] = 1

        abs_t = t_now + self.time_offset
        hour_angle = 2.0 * math.pi * ((abs_t % 86400.0) / 86400.0)
        week_angle = 2.0 * math.pi * ((abs_t % 604800.0) / 604800.0)

        tot_g = max(self.total_cluster_gpu, EPS)
        global_features = np.array(
            [
                math.sin(hour_angle),
                math.cos(hour_angle),
                math.sin(week_angle),
                math.cos(week_angle),
                math.log1p(self._q_hp_count) / 6.0,
                math.log1p(self._q_spot_count) / 6.0,
                math.log1p(self._q_hp_gpu) / 8.0,
                math.log1p(self._q_spot_gpu) / 8.0,
                float(np.sum(self.node_hp_gpu)) / tot_g,
                float(np.sum(self.node_spot_gpu)) / tot_g,
            ],
            dtype=np.float32,
        )

        return {
            "node_features": node_features,
            "node_gpu_model": self.node_gpu_model.copy(),
            "node_mask": node_mask,
            "job_features": job_features,
            "job_gpu_model": job_gpu_model,
            "job_org": job_org,
            "job_mask": job_mask,
            "global_features": global_features,
        }

    def step(self, action: int) -> Tuple[Dict[str, np.ndarray], float, bool, Dict]:
        self._step_wait_penalty_hp = 0.0
        self._step_wait_penalty_spot = 0.0
        ev_this_step = 0
        placed = False

        head = self.get_head_job()
        if head is not None:
            if 0 <= action < self.num_nodes:
                placed, ev_this_step = self._try_place(head, int(action))
                if placed:
                    self._delayed_this_step.clear()
                    self.delays_since_placement = 0
                else:
                    self._delayed_this_step.add(head.job_idx)
                    self._delay_head()
                    self.delays_since_placement += 1
            else:
                self._delayed_this_step.add(head.job_idx)
                self._delay_head()
                self.delays_since_placement += 1

        self._advance_to_next_decision()

        if (
            self.drain_timeout is not None
            and self.next_arrival_idx >= self.end_idx
            and not self.queue
            and self.running_jobs
        ):
            limit_t = self.last_window_submit_time + self.drain_timeout
            if self.sim_time < limit_t and (
                not self.completion_heap or self.completion_heap[0][0] > limit_t
            ):
                self._accumulate_step_wait(limit_t - self.sim_time)
                self._update_utilization_stats(self.sim_time, limit_t)
                self.sim_time = limit_t

        reward = self._compute_step_reward(ev_this_step)
        done = self._check_done()
        obs = self._make_obs()
        info = {
            "evictions": ev_this_step,
            "queue_len": len(self.queue),
            "sim_time": self.sim_time,
            "placed": placed,
        }
        return obs, reward, done, info