from collections import deque
import heapq
import math
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

import numpy as np

from config import ENV_CONFIG, EPS, REWARD_CONFIG
from entities import Job, Node


class Simulator:
    """
    Быстрый event-driven симулятор GPU-кластера с поддержкой:
    - гетерогенных нод и дробных GPU/CPU запросов,
    - gang-планирования с multi-worker размещением на одной ноде,
    - вытеснения Spot-задач ради HP (сначала вытесняем последние запущенные),
    - лёгких снапшотов плотного кластера (export_snapshot / load_snapshot).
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
        self._all_models: List[int] = sorted(self.model_node_indices.keys())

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

        # очереди по GPU-моделям + выбранная голова
        self._hp_queues: Dict[int, Deque[Job]] = {m: deque() for m in self._all_models}
        self._spot_queues: Dict[int, Deque[Job]] = {m: deque() for m in self._all_models}
        self._head_job: Optional[Job] = None
        self._model_dirty_hp: Dict[int, bool] = {m: True for m in self._all_models}
        self._model_dirty_spot: Dict[int, bool] = {m: True for m in self._all_models}

        self._q_hp_count: int = 0
        self._q_spot_count: int = 0
        self._q_win_hp_count: int = 0
        self._q_win_spot_count: int = 0
        self._pre_window_queue_ids: Set[int] = set()
        self._q_hp_gpu: float = 0.0
        self._q_spot_gpu: float = 0.0
        self._delayed_this_step: Set[int] = set()
        self._delayed_models: Set[int] = set()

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

    @property
    def queue(self) -> List[Job]:
        """Совместимое представление очереди (используется в логах и юнит-тестах)"""
        hps: List[Job] = []
        spots: List[Job] = []
        for m in self._all_models:
            hps.extend(self._hp_queues[m])
            spots.extend(self._spot_queues[m])
        hps.sort(key=lambda j: j.job_idx)
        spots.sort(key=lambda j: (0 if j.num_evictions > 0 else 1, j.job_idx))
        res: List[Job] = []
        if self._head_job is not None:
            res.append(self._head_job)
        res.extend(hps)
        res.extend(spots)
        return res

    @property
    def total_queue_len(self) -> int:
        return self._q_hp_count + self._q_spot_count

    def _get_top_k_queue(self, k: int) -> List[Job]:
        """Возвращает до k первых задач очереди за O(k log M) без сортировки всего хвоста"""
        res: List[Job] = []
        if self._head_job is not None:
            res.append(self._head_job)
            if len(res) >= k:
                return res

        need = k - len(res)
        hp_cands: List[Job] = []
        for m in self._all_models:
            dq = self._hp_queues[m]
            if dq:
                for idx, j in enumerate(dq):
                    if idx >= need:
                        break
                    hp_cands.append(j)
        hp_cands.sort(key=lambda j: j.job_idx)
        if len(hp_cands) >= need:
            res.extend(hp_cands[:need])
            return res

        res.extend(hp_cands)
        need = k - len(res)
        spot_cands: List[Job] = []
        for m in self._all_models:
            dq = self._spot_queues[m]
            if dq:
                for idx, j in enumerate(dq):
                    if idx >= need:
                        break
                    spot_cands.append(j)
        spot_cands.sort(key=lambda j: (0 if j.num_evictions > 0 else 1, j.job_idx))
        res.extend(spot_cands[:need])
        return res

    def _mark_all_models_dirty(self) -> None:
        for m in self._all_models:
            self._model_dirty_hp[m] = True
            self._model_dirty_spot[m] = True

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
        self._pre_window_queue_ids.clear()
        self._q_clear()
        self._delayed_this_step.clear()
        self._delayed_models.clear()
        self._mark_all_models_dirty()
        self.running_jobs.clear()
        self.completion_heap.clear()

        self._reset_episode_metrics()
        self.delays_since_placement = 0
        self._step_wait_penalty_hp = 0.0
        self._step_wait_penalty_spot = 0.0

        self._process_arrivals(0.0)
        self._advance_to_next_decision()

        if warmup_jobs > 0 and self.start_idx + warmup_jobs < self.end_idx:
            warmup_end_idx = self.start_idx + warmup_jobs
            while self.next_arrival_idx < warmup_end_idx or (
                self.total_queue_len > 0 and self.next_arrival_idx <= warmup_end_idx
            ):
                if self._check_done():
                    break
                action = self.greedy_best_fit_action()
                self.step(action, compute_obs=False)
                if self.next_arrival_idx >= warmup_end_idx and self.total_queue_len == 0:
                    break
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

    # O(1) управление счётчиками и очередями

    def _q_on_add(self, job: Job) -> None:
        is_win = job.job_idx not in self._pre_window_queue_ids
        if job.job_type == "hp":
            self._q_hp_count += 1
            self._q_hp_gpu += job.total_gpu_request
            if is_win:
                self._q_win_hp_count += 1
        else:
            self._q_spot_count += 1
            self._q_spot_gpu += job.total_gpu_request
            if is_win:
                self._q_win_spot_count += 1

    def _q_on_remove(self, job: Job) -> None:
        is_win = job.job_idx not in self._pre_window_queue_ids
        if job.job_type == "hp":
            self._q_hp_count = max(0, self._q_hp_count - 1)
            self._q_hp_gpu = max(0.0, self._q_hp_gpu - job.total_gpu_request)
            if is_win:
                self._q_win_hp_count = max(0, self._q_win_hp_count - 1)
        else:
            self._q_spot_count = max(0, self._q_spot_count - 1)
            self._q_spot_gpu = max(0.0, self._q_spot_gpu - job.total_gpu_request)
            if is_win:
                self._q_win_spot_count = max(0, self._q_win_spot_count - 1)

    def _q_clear(self) -> None:
        for m in self._all_models:
            self._hp_queues[m].clear()
            self._spot_queues[m].clear()
        self._head_job = None
        self._q_hp_count = 0
        self._q_spot_count = 0
        self._q_win_hp_count = 0
        self._q_win_spot_count = 0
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
        self._q_on_add(job)
        m = job.gpu_model
        if job.job_type == "hp":
            self._hp_queues[m].append(job)
            if not self._model_dirty_hp[m]:
                if self._job_fits_now(job, allow_spot_preempt=True):
                    self._model_dirty_hp[m] = True
        else:
            self._spot_queues[m].append(job)
            if not self._model_dirty_spot[m]:
                if self._job_fits_now(job, allow_spot_preempt=False):
                    self._model_dirty_spot[m] = True

    def _enqueue_evicted_spot(self, job: Job) -> None:
        self._q_on_add(job)
        m = job.gpu_model
        self._spot_queues[m].appendleft(job)
        self._model_dirty_spot[m] = True

    def _process_completions(self, at_time: float) -> None:
        while self.completion_heap and self.completion_heap[0][0] <= at_time + EPS:
            comp_t, job_idx, run_id = heapq.heappop(self.completion_heap)
            job = self.all_jobs[job_idx]
            if not job.is_running or job.current_run != run_id:
                continue
            self._free_job_resources(job)
            job.is_running = False
            job.is_done = True
            job.completion_time = comp_t
            self.running_jobs.pop(job.job_idx, None)
            m = job.gpu_model
            self._model_dirty_hp[m] = True
            self._model_dirty_spot[m] = True
            if job.job_type == "hp":
                self.completed_hp.append(job)
            else:
                self.completed_spot.append(job)

    def _accumulate_step_wait(self, dt: float) -> None:
        if dt <= 0.0 or (self._q_win_hp_count == 0 and self._q_win_spot_count == 0):
            return
        time_unit = float(self.reward_cfg["time_unit_sec"])
        q_mode = self.reward_cfg.get("q_mode", "count")
        if q_mode == "sum_wait":
            all_q = self.queue
            q_hp = sum(
                j.current_queue_wait(self.sim_time)
                for j in all_q
                if j.job_type == "hp" and j.job_idx not in self._pre_window_queue_ids
            )
            q_spot = sum(
                j.current_queue_wait(self.sim_time)
                for j in all_q
                if j.job_type == "spot" and j.job_idx not in self._pre_window_queue_ids
            )
        else:
            q_hp = self._q_win_hp_count
            q_spot = self._q_win_spot_count
        self._step_wait_penalty_hp += (dt / time_unit) * q_hp
        self._step_wait_penalty_spot += (dt / time_unit) * q_spot

    def _advance_time(self) -> bool:
        candidates: List[float] = []
        if self.completion_heap:
            candidates.append(self.completion_heap[0][0])
        if self.next_arrival_idx < self.end_idx:
            candidates.append(self._rel_submit_time(self.all_jobs[self.next_arrival_idx]))

        if not candidates:
            if (
                self.drain_timeout is not None
                and self.next_arrival_idx >= self.end_idx
                and self.sim_time < self.last_window_submit_time + self.drain_timeout - EPS
            ):
                limit_t = self.last_window_submit_time + self.drain_timeout
                dt = limit_t - self.sim_time
                self._accumulate_step_wait(dt)
                self._update_utilization_stats(self.sim_time, limit_t)
                self.sim_time = limit_t
            return False

        next_t = max(self.sim_time, min(candidates))

        # Закрываем train-окно строго по drain_timeout даже при наличии невлезших задач в очереди
        if self.drain_timeout is not None and self.next_arrival_idx >= self.end_idx:
            limit_t = self.last_window_submit_time + self.drain_timeout
            if next_t > limit_t:
                if self.sim_time < limit_t:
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

    # Feasibility и быстрый поиск следующей разместимой задачи O(M)

    def _worker_capacities(
        self,
        job: Job,
        allow_spot_preempt: bool,
        node_indices: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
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

    def _pop_next_placeable_job(self) -> Optional[Job]:
        """
        Ищет и извлекает первую разместимую задачу с учётом приоритета [HP - Spot],
        FIFO-порядка внутри групп и кэширования заблокированных моделей.
        """
        fit_cache: Dict[Tuple[int, str, float, float, int], bool] = {}

        # 1. Ищем среди HP по всем 6 моделям
        best_hp: Optional[Tuple[int, int, int, Job]] = None  # (job_idx, model, pos_in_dq, job)
        for m in self._all_models:
            dq = self._hp_queues[m]
            if not dq:
                continue
            if not self._model_dirty_hp[m]:
                continue
            idxs = self.model_node_indices[m]
            tot_avail = float(np.sum(self.node_free_gpu[idxs]) + np.sum(self.node_spot_gpu[idxs]))
            if tot_avail <= EPS:
                if m not in self._delayed_models:
                    self._model_dirty_hp[m] = False
                continue

            found_m = False
            for pos, job in enumerate(dq):
                if job.job_idx in self._delayed_this_step:
                    continue
                key = (m, "hp", job.gpu_request, job.cpu_request, job.worker_num)
                fits = fit_cache.get(key)
                if fits is None:
                    fits = self._job_fits_now(job, allow_spot_preempt=True)
                    fit_cache[key] = fits
                if fits:
                    if best_hp is None or job.job_idx < best_hp[0]:
                        best_hp = (job.job_idx, m, pos, job)
                    found_m = True
                    break
            if not found_m and m not in self._delayed_models:
                self._model_dirty_hp[m] = False

        if best_hp is not None:
            _, best_m, best_pos, best_job = best_hp
            dq = self._hp_queues[best_m]
            if best_pos == 0:
                dq.popleft()
            else:
                del dq[best_pos]
            return best_job

        # 2. Если HP не помещаются - ищем среди Spot
        best_spot: Optional[Tuple[int, int, int, int, Job]] = None  # (ev_prio, job_idx, m, pos, job)
        for m in self._all_models:
            dq = self._spot_queues[m]
            if not dq:
                continue
            if not self._model_dirty_spot[m]:
                continue
            idxs = self.model_node_indices[m]
            tot_avail = float(np.sum(self.node_free_gpu[idxs]))
            if tot_avail <= EPS:
                if m not in self._delayed_models:
                    self._model_dirty_spot[m] = False
                continue

            found_m = False
            for pos, job in enumerate(dq):
                if job.job_idx in self._delayed_this_step:
                    continue
                key = (m, "spot", job.gpu_request, job.cpu_request, job.worker_num)
                fits = fit_cache.get(key)
                if fits is None:
                    fits = self._job_fits_now(job, allow_spot_preempt=False)
                    fit_cache[key] = fits
                if fits:
                    ev_prio = 0 if job.num_evictions > 0 else 1
                    cand = (ev_prio, job.job_idx, m, pos, job)
                    if best_spot is None or cand < best_spot:
                        best_spot = cand
                    found_m = True
                    break
            if not found_m and m not in self._delayed_models:
                self._model_dirty_spot[m] = False

        if best_spot is not None:
            _, _, best_m, best_pos, best_job = best_spot
            dq = self._spot_queues[best_m]
            if best_pos == 0:
                dq.popleft()
            else:
                del dq[best_pos]
            return best_job

        return None

    def _advance_to_next_decision(self) -> None:
        while True:
            if self._check_done():
                break

            if self._head_job is not None:
                if self._head_job.job_idx not in self._delayed_this_step and self._job_fits_now(
                    self._head_job, allow_spot_preempt=(self._head_job.job_type == "hp")
                ):
                    break
                old_head = self._head_job
                self._head_job = None
                m = old_head.gpu_model
                if old_head.job_type == "hp":
                    self._hp_queues[m].appendleft(old_head)
                    self._model_dirty_hp[m] = True
                else:
                    self._spot_queues[m].appendleft(old_head)
                    self._model_dirty_spot[m] = True

            if self.total_queue_len > 0:
                next_job = self._pop_next_placeable_job()
                if next_job is not None:
                    self._head_job = next_job
                    break

            advanced = self._advance_time()
            self._delayed_this_step.clear()
            self._delayed_models.clear()
            self.delays_since_placement = 0
            if not advanced:
                if self.total_queue_len > 0 and not self.running_jobs:
                    for q_job in self.queue:
                        q_job.is_failed = True
                        self.failed_jobs.append(q_job)
                    self._q_clear()
                break

    # Очередь и delay

    def get_head_job(self) -> Optional[Job]:
        return self._head_job

    def _delay_head(self) -> None:
        if self._head_job is None:
            return
        head = self._head_job
        self._head_job = None
        m = head.gpu_model
        if head.job_type == "hp":
            self._hp_queues[m].append(head)
            self._model_dirty_hp[m] = True
        else:
            self._spot_queues[m].append(head)
            self._model_dirty_spot[m] = True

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
        m = spot_job.gpu_model
        self._model_dirty_hp[m] = True
        self._model_dirty_spot[m] = True
        self._enqueue_evicted_spot(spot_job)

    def _preempt_for_hp(self, hp_job: Job, anchor_node_idx: int) -> int:
        evictions = 0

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
        self._head_job = None
        self._q_on_remove(job)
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

        # delay разрешаем только как fallback, если ни одна нода не подходит
        if not has_valid_nodes:
            mask[self.num_nodes] = True
        return mask

    def greedy_best_fit_action(self) -> int:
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
            and self.sim_time >= self.last_window_submit_time + self.drain_timeout - EPS
        ):
            return True
        return (
            self.next_arrival_idx >= self.end_idx
            and len(self.running_jobs) == 0
            and self.total_queue_len == 0
        )

    def _make_obs(self) -> Dict[str, np.ndarray]:
        t_now = self.sim_time

        gpu_cap = np.maximum(self.node_gpu_cap, EPS)
        cpu_cap = np.maximum(self.node_cpu_cap, EPS)
        dt_evict = np.maximum(0.0, t_now - self.node_last_evict_t)
        evict_short_now = self.node_evict_short * np.exp(-dt_evict / self.ema_short_tau)
        evict_long_now = self.node_evict_long * np.exp(-dt_evict / self.ema_long_tau)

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

        top_q = self._get_top_k_queue(self.obs_queue_len)
        job_features = np.zeros((self.obs_queue_len, 6), dtype=np.float32)
        job_gpu_model = np.zeros((self.obs_queue_len,), dtype=np.int64)
        job_org = np.zeros((self.obs_queue_len,), dtype=np.int64)
        job_mask = np.zeros((self.obs_queue_len,), dtype=np.int8)

        for i, j in enumerate(top_q):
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

    def step(
        self, action: int, compute_obs: bool = True
    ) -> Tuple[Dict[str, np.ndarray], float, bool, Dict]:
        self._step_wait_penalty_hp = 0.0
        self._step_wait_penalty_spot = 0.0
        ev_this_step = 0
        placed = False

        head = self.get_head_job()
        if head is not None:
            if 0 <= action < self.num_nodes:
                placed, ev_this_step = self._try_place(head, int(action))
                if placed:
                    for dm in self._delayed_models:
                        self._model_dirty_hp[dm] = True
                        self._model_dirty_spot[dm] = True
                    self._delayed_this_step.clear()
                    self._delayed_models.clear()
                    self.delays_since_placement = 0
                else:
                    self._delayed_this_step.add(head.job_idx)
                    self._delayed_models.add(head.gpu_model)
                    self._delay_head()
                    self.delays_since_placement += 1
            else:
                self._delayed_this_step.add(head.job_idx)
                self._delayed_models.add(head.gpu_model)
                self._delay_head()
                self.delays_since_placement += 1

        self._advance_to_next_decision()

        reward = self._compute_step_reward(ev_this_step)
        done = self._check_done()
        obs = self._make_obs() if compute_obs else {}
        info = {
            "evictions": ev_this_step,
            "queue_len": self.total_queue_len,
            "sim_time": self.sim_time,
            "placed": placed,
        }
        return obs, reward, done, info

    # Легкие снапшоты состояния кластера

    def export_snapshot(self) -> Dict[str, Any]:
        occupied = float(np.sum(self.node_hp_gpu) + np.sum(self.node_spot_gpu))
        gpu_alloc = occupied / max(self.total_cluster_gpu, EPS)

        node_job_maps: Dict[int, Tuple[Dict[int, Tuple[float, float]], Dict[int, Tuple[float, float]]]] = {}
        for i, node in enumerate(self.nodes):
            if node.hp_jobs or node.spot_jobs:
                node_job_maps[i] = (dict(node.hp_jobs), dict(node.spot_jobs))

        all_q = self.queue
        active_jobs: List[Tuple[Any, ...]] = []
        seen_ids: Set[int] = set()
        for job in list(self.running_jobs.values()) + all_q:
            if job.job_idx in seen_ids:
                continue
            seen_ids.add(job.job_idx)
            active_jobs.append(
                (
                    job.job_idx,
                    job.queue_wait_accum,
                    job.enter_queue_time,
                    job.num_evictions,
                    dict(job.assigned_nodes),
                    job.start_time,
                    job.completion_time,
                    job.is_running,
                    job.current_run,
                )
            )

        return {
            "sim_time": self.sim_time,
            "next_arrival_idx": self.next_arrival_idx,
            "gpu_alloc": gpu_alloc,
            "queue_len": self.total_queue_len,
            "node_arrays": {
                "free_gpu": self.node_free_gpu.copy(),
                "free_cpu": self.node_free_cpu.copy(),
                "hp_gpu": self.node_hp_gpu.copy(),
                "hp_cpu": self.node_hp_cpu.copy(),
                "spot_gpu": self.node_spot_gpu.copy(),
                "spot_cpu": self.node_spot_cpu.copy(),
                "evict_short": self.node_evict_short.copy(),
                "evict_long": self.node_evict_long.copy(),
                "last_evict_t": self.node_last_evict_t.copy(),
            },
            "node_job_maps": node_job_maps,
            "active_jobs": active_jobs,
            "queue_ids": [j.job_idx for j in all_q],
            "running_ids": list(self.running_jobs.keys()),
            "completion_heap": list(self.completion_heap),
        }

    def load_snapshot(
        self,
        snapshot: Dict[str, Any],
        window_jobs: int = 4000,
        drain_timeout: Optional[float] = None,
    ) -> Dict[str, np.ndarray]:
        for j in self.running_jobs.values():
            j.reset()
        for j in self.queue:
            j.reset()
        for j in self.completed_hp:
            j.reset()
        for j in self.completed_spot:
            j.reset()
        for j in self.failed_jobs:
            j.reset()

        new_start = int(snapshot["next_arrival_idx"])
        new_end = min(new_start + int(window_jobs), len(self.all_jobs))
        for i in range(new_start, new_end):
            self.all_jobs[i].reset()

        self.start_idx = new_start
        self.end_idx = new_end
        self.next_arrival_idx = new_start
        self.drain_timeout = drain_timeout
        self.sim_time = float(snapshot["sim_time"])
        self.time_offset = 0.0
        self.last_window_submit_time = (
            self.all_jobs[self.end_idx - 1].submit_time if self.start_idx < self.end_idx else self.sim_time
        )

        arrs = snapshot["node_arrays"]
        self.node_free_gpu[:] = arrs["free_gpu"]
        self.node_free_cpu[:] = arrs["free_cpu"]
        self.node_hp_gpu[:] = arrs["hp_gpu"]
        self.node_hp_cpu[:] = arrs["hp_cpu"]
        self.node_spot_gpu[:] = arrs["spot_gpu"]
        self.node_spot_cpu[:] = arrs["spot_cpu"]
        self.node_evict_short[:] = arrs["evict_short"]
        self.node_evict_long[:] = arrs["evict_long"]
        self.node_last_evict_t[:] = arrs["last_evict_t"]

        node_job_maps = snapshot["node_job_maps"]
        for i, node in enumerate(self.nodes):
            node.reset()
            node.free_gpu = float(self.node_free_gpu[i])
            node.free_cpu = float(self.node_free_cpu[i])
            node.hp_gpu = float(self.node_hp_gpu[i])
            node.hp_cpu = float(self.node_hp_cpu[i])
            node.spot_gpu = float(self.node_spot_gpu[i])
            node.spot_cpu = float(self.node_spot_cpu[i])
            node.evict_ema_short = float(self.node_evict_short[i])
            node.evict_ema_long = float(self.node_evict_long[i])
            node.last_evict_time = float(self.node_last_evict_t[i])
            if i in node_job_maps:
                hp_m, spot_m = node_job_maps[i]
                node.hp_jobs = dict(hp_m)
                node.spot_jobs = dict(spot_m)

        for rec in snapshot["active_jobs"]:
            (
                j_idx, q_wait, ent_t, n_ev, assigned,
                st_t, comp_t, is_run, cur_run,
            ) = rec
            job = self.all_jobs[j_idx]
            job.reset()
            job.queue_wait_accum = float(q_wait)
            job.enter_queue_time = ent_t
            job.num_evictions = int(n_ev)
            job.assigned_nodes = dict(assigned)
            job.start_time = st_t
            job.completion_time = comp_t
            job.is_running = bool(is_run)
            job.current_run = int(cur_run)

        # Задачи, уже стоявшие в очереди до старта окна, не дают фонового штрафа
        self._pre_window_queue_ids = set(snapshot["queue_ids"])
        self._q_clear()
        for j_idx in snapshot["queue_ids"]:
            j = self.all_jobs[j_idx]
            self._q_on_add(j)
            m = j.gpu_model
            if j.job_type == "hp":
                self._hp_queues[m].append(j)
            else:
                self._spot_queues[m].append(j)

        self.running_jobs = {j_idx: self.all_jobs[j_idx] for j_idx in snapshot["running_ids"]}
        self.completion_heap = list(snapshot["completion_heap"])
        heapq.heapify(self.completion_heap)

        self._mark_all_models_dirty()
        self._delayed_this_step.clear()
        self._delayed_models.clear()
        self.delays_since_placement = 0
        self._step_wait_penalty_hp = 0.0
        self._step_wait_penalty_spot = 0.0
        self._reset_episode_metrics()

        self._process_arrivals(self.sim_time)
        self._advance_to_next_decision()
        return self._make_obs()


def build_dense_snapshots(
    nodes: List[Node],
    jobs: List[Job],
    start_after: int = 3_000,
    stop_after: int = 30_000,
    step_jobs: int = 1_500,
    window_jobs: int = 4000,
    min_alloc: float = 0.30,
    max_alloc: float = 0.75,
    max_queue_len: int = 3_000,
) -> List[Dict[str, Any]]:
    import copy

    print(f"[snapshots] Генерация снапшотов (до {stop_after} задач)...", flush=True)
    sim = Simulator(copy.deepcopy(nodes), copy.deepcopy(jobs))

    max_arrival = min(stop_after, max(start_after + 1, len(jobs) - window_jobs - 500))
    next_capture = start_after
    next_log = 5_000
    all_snapshots: List[Dict[str, Any]] = []

    while next_capture <= max_arrival and sim.next_arrival_idx <= max_arrival and not sim._check_done():
        action = sim.greedy_best_fit_action()
        sim.step(action, compute_obs=False)
        if sim.next_arrival_idx >= next_log:
            occ = float(np.sum(sim.node_hp_gpu) + np.sum(sim.node_spot_gpu)) / max(sim.total_cluster_gpu, EPS)
            print(
                f"  [snapshots] {sim.next_arrival_idx}/{max_arrival} задач | "
                f"queue={sim.total_queue_len} | gpu_alloc={occ*100:.1f}%",
                flush=True,
            )
            next_log += 5_000
        if sim.next_arrival_idx >= next_capture:
            snap = sim.export_snapshot()
            all_snapshots.append(snap)
            next_capture += step_jobs

    dense = [
        s for s in all_snapshots
        if min_alloc <= s["gpu_alloc"] <= max_alloc and s["queue_len"] <= max_queue_len
    ]
    if len(dense) < 5:
        dense_alloc = [s for s in all_snapshots if s["gpu_alloc"] >= min_alloc]
        pool = dense_alloc if len(dense_alloc) >= 5 else all_snapshots
        pool.sort(key=lambda s: (s["queue_len"], -s["gpu_alloc"]))
        dense = pool[: min(15, len(pool))]

    allocs = [s["gpu_alloc"] * 100.0 for s in dense]
    queues = [s["queue_len"] for s in dense]
    print(
        f"[snapshots] Собрано {len(dense)}/{len(all_snapshots)} плотных снапшотов | "
        f"GPU alloc: {min(allocs):.1f}%..{max(allocs):.1f}% (mean={np.mean(allocs):.1f}%) | "
        f"queue: {min(queues)}..{max(queues)} (mean={np.mean(queues):.0f})",
        flush=True,
    )
    return dense