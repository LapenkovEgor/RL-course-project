import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from config import PROJECT_ROOT


def find_latest_run(tb_root: Path) -> Path:
    event_files = sorted(tb_root.rglob("events.out.tfevents.*"), key=lambda p: p.stat().st_mtime)
    if not event_files:
        raise FileNotFoundError(f"Файлы TensorBoard не найдены в {tb_root}")
    return event_files[-1].parent


def load_scalars(run_dir: Path) -> Dict[str, Tuple[List[int], List[float]]]:
    acc = EventAccumulator(str(run_dir))
    acc.Reload()
    data: Dict[str, Tuple[List[int], List[float]]] = {}
    for tag in acc.Tags().get("scalars", []):
        events = acc.Scalars(tag)
        steps = [int(e.step) for e in events]
        vals = [float(e.value) for e in events]
        data[tag] = (steps, vals)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Построение графиков обучения из tb_logs")
    parser.add_argument("--tb_dir", type=str, default=str(PROJECT_ROOT / "tb_logs"))
    parser.add_argument("--out", type=str, default=str(PROJECT_ROOT / "results" / "training_curves.png"))
    args = parser.parse_args()

    run_dir = find_latest_run(Path(args.tb_dir))
    print(f"[plot] Чтение логов из {run_dir}")
    scalars = load_scalars(run_dir)
    print(f"[plot] Найдено метрик: {sorted(scalars.keys())}")

    panels = [
        ("rollout/ep_rew_mean", "Train Episode Return"),
        ("train/explained_variance", "Explained Variance"),
        ("train/entropy_loss", "Entropy Loss"),
        ("val/hp_wait_mean", "Val HP Wait Mean (s)"),
        ("val/eviction_rate", "Val Eviction Rate"),
        ("val/gpu_alloc_rate_active", "Val GPU Alloc (Active)"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (tag, title) in zip(axes.flat, panels):
        if tag in scalars and scalars[tag][0]:
            steps, vals = scalars[tag]
            ax.plot(steps, vals, linewidth=1.8)
            ax.set_title(title)
            ax.set_xlabel("Timesteps")
            ax.grid(True, alpha=0.3)
        else:
            ax.set_title(f"{title} (нет данных)")
            ax.axis("off")

    plt.tight_layout()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    print(f"[plot] График сохранён в {out_path}")


if __name__ == "__main__":
    main()