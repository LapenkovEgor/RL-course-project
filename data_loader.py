import copy
import math
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from config import EPS, HP_VALUES, JOB_COLUMNS, NODE_COLUMNS, SPOT_VALUES, TIME_SCALE
from entities import Job, Node


def _validate_columns(df: pd.DataFrame, required_map: Dict[str, str], name: str) -> None:
    missing = [col for col in required_map.values() if col not in df.columns]
    if missing:
        raise KeyError(
            f"В файле {name} отсутствуют обязательные колонки: {missing}. "
            f"Найдены колонки: {list(df.columns)}"
        )


def _max_cluster_workers_for_job(
    nodes_for_model: List[Node],
    gpu_req: float,
    cpu_req: float,
) -> int:
    total_workers = 0
    for node in nodes_for_model:
        if node.gpu_capacity + EPS < gpu_req or node.cpu_capacity + EPS < cpu_req:
            continue
        w_gpu = int(math.floor((node.gpu_capacity + EPS) / gpu_req))
        if cpu_req > EPS:
            w_cpu = int(math.floor((node.cpu_capacity + EPS) / cpu_req))
            total_workers += min(w_gpu, w_cpu)
        else:
            total_workers += w_gpu
    return total_workers


def load_trace(
    nodes_csv: str,
    jobs_csv: str,
    node_cols: Dict[str, str] = NODE_COLUMNS,
    job_cols: Dict[str, str] = JOB_COLUMNS,
    hp_values: Set[str] = HP_VALUES,
    spot_values: Set[str] = SPOT_VALUES,
    org2idx: Optional[Dict[str, int]] = None,
    model2idx: Optional[Dict[str, int]] = None,
    time_scale: float = TIME_SCALE,
    fit_org_vocab: bool = True,
    verbose: bool = True,
) -> Tuple[List[Node], List[Job], Dict[str, int], Dict[str, int]]:
    """
    Загружает ноды и задачи из CSV, строит словари моделей и организаций,
    фильтрует невалидные/физически невыполнимые задачи и сортирует по submit_time.
    """
    nodes_df = pd.read_csv(nodes_csv)
    jobs_df = pd.read_csv(jobs_csv)

    _validate_columns(nodes_df, node_cols, "node_info_df.csv")
    _validate_columns(jobs_df, job_cols, "job_info_df.csv")

    if model2idx is None:
        all_models = sorted(
            set(nodes_df[node_cols["gpu_model"]].astype(str).unique())
            | set(jobs_df[job_cols["gpu_model"]].astype(str).unique())
        )
        model2idx = {m: idx for idx, m in enumerate(all_models)}

    # Загрузка нод
    nodes: List[Node] = []
    nodes_by_model: Dict[int, List[Node]] = {}
    for idx, row in enumerate(nodes_df.itertuples(index=False)):
        row_dict = row._asdict() if hasattr(row, "_asdict") else dict(zip(nodes_df.columns, row))
        g_model_str = str(row_dict[node_cols["gpu_model"]])
        g_model = model2idx[g_model_str]
        node = Node(
            node_idx=idx,
            node_id=int(row_dict[node_cols["node_id"]]),
            gpu_model=g_model,
            gpu_capacity=float(row_dict[node_cols["gpu_capacity"]]),
            cpu_capacity=float(row_dict[node_cols["cpu_capacity"]]),
        )
        nodes.append(node)
        nodes_by_model.setdefault(g_model, []).append(node)

    # Построение словаря организаций (0 - unknown)
    if org2idx is None and fit_org_vocab:
        unique_orgs = sorted(jobs_df[job_cols["org"]].astype(str).unique())
        org2idx = {org: i + 1 for i, org in enumerate(unique_orgs)}
    elif org2idx is None:
        org2idx = {}

    # Загрузка и фильтрация задач
    jobs: List[Job] = []
    filtered_reasons = {
        "bad_numeric": 0,
        "bad_type": 0,
        "unplaceable_model": 0,
        "exceeds_capacity": 0,
    }

    col_job_id = job_cols["job_id"]
    col_org = job_cols["org"]
    col_model = job_cols["gpu_model"]
    col_cpu = job_cols["cpu_request"]
    col_gpu = job_cols["gpu_request"]
    col_workers = job_cols["worker_num"]
    col_submit = job_cols["submit_time"]
    col_dur = job_cols["duration"]
    col_type = job_cols["job_type"]

    # Кэш максимальной вместимости для повторяющихся запросов (model, gpu_req, cpu_req)
    cap_cache: Dict[Tuple[int, float, float], int] = {}

    for row in jobs_df[[
        col_job_id, col_org, col_model, col_cpu, col_gpu,
        col_workers, col_submit, col_dur, col_type
    ]].itertuples(index=False, name=None):
        jid, org_val, model_val, cpu_req, gpu_req, w_num, sub_t, dur, j_type_raw = row

        dur = float(dur) * time_scale
        sub_t = float(sub_t) * time_scale
        gpu_req = float(gpu_req)
        cpu_req = float(cpu_req)
        w_num = int(w_num)

        if dur <= 0.0 or gpu_req <= 0.0 or cpu_req < 0.0 or w_num <= 0:
            filtered_reasons["bad_numeric"] += 1
            continue

        j_type_str = str(j_type_raw).strip()
        if j_type_str in hp_values:
            j_type = "hp"
        elif j_type_str in spot_values:
            j_type = "spot"
        else:
            filtered_reasons["bad_type"] += 1
            continue

        model_str = str(model_val)
        if model_str not in model2idx or model2idx[model_str] not in nodes_by_model:
            filtered_reasons["unplaceable_model"] += 1
            continue

        g_model = model2idx[model_str]
        cache_key = (g_model, gpu_req, cpu_req)
        if cache_key not in cap_cache:
            cap_cache[cache_key] = _max_cluster_workers_for_job(
                nodes_by_model[g_model], gpu_req, cpu_req
            )
        if w_num > cap_cache[cache_key]:
            filtered_reasons["exceeds_capacity"] += 1
            continue

        org_idx = org2idx.get(str(org_val), 0)
        jobs.append(
            Job(
                job_idx=0,
                job_id=int(jid),
                job_type=j_type,
                gpu_model=g_model,
                gpu_request=gpu_req,
                cpu_request=cpu_req,
                worker_num=w_num,
                duration=dur,
                submit_time=sub_t,
                org_idx=org_idx,
            )
        )

    if not jobs:
        raise ValueError("После фильтрации не осталось ни одной валидной задачи.")

    # Обязательная сортировка по submit_time и сдвиг к t0 = 0
    jobs.sort(key=lambda j: (j.submit_time, j.job_id))
    t0 = jobs[0].submit_time
    for idx, job in enumerate(jobs):
        job.job_idx = idx
        job.submit_time -= t0

    if verbose:
        summary = validate_trace(nodes, jobs, model2idx=model2idx)
        print(
            f"[data_loader] Loaded {len(nodes)} nodes, {len(jobs)} jobs "
            f"(filtered: {filtered_reasons})"
        )
        print(
            f"[data_loader] HP: {summary['hp_count']}, Spot: {summary['spot_count']}, "
            f"Time span: {summary['time_span_days']:.2f} days, "
            f"Avg duration: {summary['avg_duration_sec']:.1f} s"
        )
        print(f"[data_loader] Models: {summary['models']}")

    return nodes, jobs, org2idx, model2idx


def split_by_time(
    jobs: List[Job],
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    reset_split_time: bool = True,
) -> Tuple[List[Job], List[Job], List[Job]]:
    """
    Делит отсортированный по submit_time список задач на train / val / test.
    Для каждого сплита создаёт независимые копии Job, сбрасывает индексы и
    вычитает локальное t0 сплита.
    """
    sorted_jobs = sorted(jobs, key=lambda j: (j.submit_time, j.job_id))
    n = len(sorted_jobs)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    raw_splits = (
        sorted_jobs[:train_end],
        sorted_jobs[train_end:val_end],
        sorted_jobs[val_end:],
    )

    result: List[List[Job]] = []
    for split in raw_splits:
        copied: List[Job] = []
        t0 = split[0].submit_time if (reset_split_time and split) else 0.0
        for idx, job in enumerate(split):
            j_copy = copy.deepcopy(job)
            j_copy.job_idx = idx
            j_copy.submit_time -= t0
            j_copy.reset()
            copied.append(j_copy)
        result.append(copied)

    return result[0], result[1], result[2]


def load_and_split_trace(
    nodes_csv: str,
    jobs_csv: str,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    verbose: bool = True,
) -> Tuple[List[Node], List[Job], List[Job], List[Job], Dict[str, int], Dict[str, int]]:
    """
    1) загружает ноды и задачи,
    2) делит по времени на train / val / test,
    3) строит org2idx строго по train-сплиту
    """
    raw_jobs_df = pd.read_csv(jobs_csv, usecols=[JOB_COLUMNS["org"], JOB_COLUMNS["submit_time"], JOB_COLUMNS["job_id"]])
    raw_jobs_df = raw_jobs_df.sort_values([JOB_COLUMNS["submit_time"], JOB_COLUMNS["job_id"]])
    train_cut = int(len(raw_jobs_df) * train_frac)
    train_orgs = sorted(raw_jobs_df.iloc[:train_cut][JOB_COLUMNS["org"]].astype(str).unique())
    org2idx = {org: i + 1 for i, org in enumerate(train_orgs)}

    nodes, all_jobs, org2idx, model2idx = load_trace(
        nodes_csv=nodes_csv,
        jobs_csv=jobs_csv,
        org2idx=org2idx,
        fit_org_vocab=False,
        verbose=verbose,
    )
    train_jobs, val_jobs, test_jobs = split_by_time(
        all_jobs, train_frac=train_frac, val_frac=val_frac, reset_split_time=True
    )
    if verbose:
        print(
            f"[data_loader] Split sizes -> train: {len(train_jobs)}, "
            f"val: {len(val_jobs)}, test: {len(test_jobs)}, n_orgs(train): {len(org2idx)}"
        )
    return nodes, train_jobs, val_jobs, test_jobs, org2idx, model2idx


def validate_trace(
    nodes: List[Node],
    jobs: List[Job],
    model2idx: Optional[Dict[str, int]] = None,
) -> Dict[str, object]:
    idx2model = {v: k for k, v in model2idx.items()} if model2idx else {}

    node_caps: Dict[str, Dict[str, float]] = {}
    for node in nodes:
        m_name = idx2model.get(node.gpu_model, str(node.gpu_model))
        entry = node_caps.setdefault(m_name, {"nodes": 0, "gpus": 0.0, "cpus": 0.0})
        entry["nodes"] += 1
        entry["gpus"] += node.gpu_capacity
        entry["cpus"] += node.cpu_capacity

    job_demand: Dict[str, Dict[str, float]] = {}
    hp_count = 0
    spot_count = 0
    dur_sum = 0.0
    for job in jobs:
        if job.job_type == "hp":
            hp_count += 1
        else:
            spot_count += 1
        dur_sum += job.duration
        m_name = idx2model.get(job.gpu_model, str(job.gpu_model))
        entry = job_demand.setdefault(m_name, {"jobs": 0, "gpu_hours": 0.0})
        entry["jobs"] += 1
        entry["gpu_hours"] += job.total_gpu_request * job.duration / 3600.0

    t_min = jobs[0].submit_time if jobs else 0.0
    t_max = jobs[-1].submit_time if jobs else 0.0
    return {
        "n_nodes": len(nodes),
        "n_jobs": len(jobs),
        "hp_count": hp_count,
        "spot_count": spot_count,
        "time_span_sec": t_max - t_min,
        "time_span_days": (t_max - t_min) / 86400.0,
        "avg_duration_sec": dur_sum / max(len(jobs), 1),
        "models": {
            m: {**node_caps.get(m, {}), **job_demand.get(m, {})}
            for m in set(node_caps) | set(job_demand)
        },
    }