from typing import Dict

import numpy as np


def compute_metrics(simulator) -> Dict[str, float]:
    """Вычисляет метрики качества планирования по завершении эпизода"""
    hp_waits = [j.queue_wait_accum for j in simulator.completed_hp]
    spot_jqts = [j.queue_wait_accum for j in simulator.completed_spot]

    hp_wait_mean = float(np.mean(hp_waits)) if hp_waits else 0.0
    hp_wait_median = float(np.median(hp_waits)) if hp_waits else 0.0

    spot_jqt_mean = float(np.mean(spot_jqts)) if spot_jqts else 0.0
    spot_jqt_median = float(np.median(spot_jqts)) if spot_jqts else 0.0

    total_spot_submitted = max(simulator.total_spot_submitted, 1)
    total_spot_runs = max(simulator.total_spot_runs, 1)

    eviction_rate = float(simulator.eviction_count) / total_spot_submitted
    eviction_rate_per_run = float(simulator.eviction_count) / total_spot_runs

    gpu_alloc_rate = (
        float(simulator.utilization_sum) / simulator.utilization_time
        if simulator.utilization_time > 0.0
        else 0.0
    )
    gpu_alloc_rate_active = (
        float(simulator.active_utilization_sum) / simulator.active_utilization_time
        if simulator.active_utilization_time > 0.0
        else gpu_alloc_rate
    )

    return {
        "hp_wait_mean": hp_wait_mean,
        "hp_wait_median": hp_wait_median,
        "spot_jqt_mean": spot_jqt_mean,
        "spot_jqt_median": spot_jqt_median,
        "eviction_rate": eviction_rate,
        "eviction_rate_per_run": eviction_rate_per_run,
        "gpu_alloc_rate": gpu_alloc_rate,
        "gpu_alloc_rate_active": gpu_alloc_rate_active,
        "eviction_count": float(simulator.eviction_count),
        "n_completed_hp": float(len(simulator.completed_hp)),
        "n_completed_spot": float(len(simulator.completed_spot)),
        "n_failed": float(len(simulator.failed_jobs)),
    }


def format_metrics(metrics: Dict[str, float]) -> str:
    return (
        f"HP wait (mean/med): {metrics['hp_wait_mean']:.2f}s / {metrics['hp_wait_median']:.2f}s | "
        f"Spot JQT (mean/med): {metrics['spot_jqt_mean']:.2f}s / {metrics['spot_jqt_median']:.2f}s | "
        f"Evict rate (sub/run): {metrics['eviction_rate']*100:.2f}% / {metrics['eviction_rate_per_run']*100:.2f}% | "
        f"GPU alloc (full/active): {metrics['gpu_alloc_rate']*100:.2f}% / {metrics['gpu_alloc_rate_active']*100:.2f}% | "
        f"Done(HP/Spot/Fail): {int(metrics['n_completed_hp'])}/{int(metrics['n_completed_spot'])}/{int(metrics['n_failed'])}"
    )