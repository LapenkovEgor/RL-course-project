import numpy as np

from entities import Job, Node
from metrics import compute_metrics
from simulator import Simulator


def _make_nodes():
    return [
        Node(node_idx=0, node_id=0, gpu_model=0, gpu_capacity=2.0, cpu_capacity=16.0),
        Node(node_idx=1, node_id=1, gpu_model=0, gpu_capacity=2.0, cpu_capacity=16.0),
    ]


def test_basic_arrival_place_completion():
    nodes = _make_nodes()
    jobs = [
        Job(0, 1, "hp", 0, 1.0, 4.0, 1, duration=10.0, submit_time=0.0, org_idx=1),
        Job(1, 2, "spot", 0, 1.0, 4.0, 2, duration=20.0, submit_time=5.0, org_idx=1),
    ]
    sim = Simulator(nodes, jobs)

    assert sim.get_head_job().job_id == 1
    mask = sim.get_action_mask()
    # В v3 при наличии доступных нод delay запрещено (последний элемент False)
    assert mask.tolist() == [True, True, False]

    # Ставим job 1 на node 0 -> авто-перемотка к t=5 (arrival job 2)
    obs, reward, done, info = sim.step(0)
    assert info["placed"]
    assert not done
    assert sim.sim_time == 5.0
    assert sim.get_head_job().job_id == 2
    assert sim.get_action_mask().tolist() == [True, True, False]

    # Ставим gang job 2 (2 воркера по 1 GPU) -> все завершаются
    obs, reward, done, info = sim.step(0)
    assert info["placed"]
    assert done
    m = compute_metrics(sim)
    assert m["n_completed_hp"] == 1
    assert m["n_completed_spot"] == 1
    assert m["hp_wait_mean"] == 0.0
    assert m["spot_jqt_mean"] == 0.0
    assert m["eviction_count"] == 0


def test_preemption_youngest_first():
    nodes = [Node(node_idx=0, node_id=0, gpu_model=0, gpu_capacity=2.0, cpu_capacity=16.0)]
    jobs = [
        Job(0, 1, "spot", 0, 1.0, 4.0, 1, duration=100.0, submit_time=0.0, org_idx=1),
        Job(1, 2, "spot", 0, 1.0, 4.0, 1, duration=100.0, submit_time=10.0, org_idx=1),
        Job(2, 3, "hp", 0, 1.0, 4.0, 1, duration=20.0, submit_time=20.0, org_idx=1),
    ]
    sim = Simulator(nodes, jobs)
    sim.step(0)  # t=0 -> place spot 1 -> advances to t=10
    sim.step(0)  # t=10 -> place spot 2 -> advances to t=20

    assert sim.sim_time == 20.0
    assert sim.get_head_job().job_id == 3

    # Приходит HP, node 0 полностью занята Spot 1 (age=20) и Spot 2 (age=10)
    obs, reward, done, info = sim.step(0)
    assert info["placed"]
    assert info["evictions"] == 1
    assert sim.eviction_count == 1
    assert jobs[0].is_running
    assert not jobs[1].is_running
    assert jobs[1].num_evictions == 1
    assert sim.get_head_job().job_id == 2
    assert nodes[0].evict_ema_short > 0.0


def test_fractional_gpu_and_multiworker_per_node():
    nodes = [
        Node(node_idx=0, node_id=0, gpu_model=0, gpu_capacity=1.0, cpu_capacity=8.0),
        Node(node_idx=1, node_id=1, gpu_model=0, gpu_capacity=1.0, cpu_capacity=8.0),
    ]
    jobs = [
        # 3 воркера по 0.5 GPU = 1.5 GPU суммарно на 2 нодах (2 на одной + 1 на другой)
        Job(0, 10, "hp", 0, 0.5, 2.0, 3, duration=10.0, submit_time=0.0, org_idx=1),
        # 5 воркеров по 0.5 GPU = 2.5 GPU (не лезет на кластер емкостью 2.0)
        Job(1, 11, "spot", 0, 0.5, 2.0, 5, duration=10.0, submit_time=1.0, org_idx=1),
    ]
    sim = Simulator(nodes, jobs)
    mask = sim.get_action_mask()
    assert mask[:2].tolist() == [True, True]

    # Ставим job 10; _advance_to_next_decision() автоматически пропустит
    # физически неразместимую job 11 до завершения job 10 в t=10 и отправит job 11 в failed
    obs, reward, done, info = sim.step(0)
    assert info["placed"]
    assert done
    assert jobs[0].is_done
    assert jobs[1].is_failed
    assert len(sim.failed_jobs) == 1


def test_delay_rotation_and_backfill():
    nodes = [Node(node_idx=0, node_id=0, gpu_model=0, gpu_capacity=1.0, cpu_capacity=8.0)]
    jobs = [
        Job(0, 1, "hp", 0, 1.0, 4.0, 1, duration=50.0, submit_time=0.0, org_idx=1),
        Job(1, 2, "spot", 0, 1.0, 4.0, 1, duration=10.0, submit_time=1.0, org_idx=1),
        Job(2, 3, "spot", 0, 1.0, 4.0, 1, duration=10.0, submit_time=1.0, org_idx=1),
    ]
    sim = Simulator(nodes, jobs)
    # Ставим job 1 до t=50 -> на t=1 ни job 2, ни job 3 не влезают,
    # поэтому симулятор автоматически проматывает время до t=50 (когда место освобождается)
    sim.step(0)
    assert sim.sim_time == 50.0
    assert sim.get_head_job().job_id == 2
    assert sim.get_action_mask().tolist() == [True, False]

    # Внутренний delay-механизм ротации очереди (при прямом вызове step(1)) продолжает работать корректно
    obs, reward, done, info = sim.step(1)
    assert not info["placed"]
    assert sim.get_head_job().job_id == 3
    assert sim.get_action_mask().tolist() == [True, False]


def test_hp_fifo_order_preserved_with_spot_backfill():
    nodes = [
        Node(node_idx=0, node_id=0, gpu_model=0, gpu_capacity=1.0, cpu_capacity=8.0),
        Node(node_idx=1, node_id=1, gpu_model=1, gpu_capacity=1.0, cpu_capacity=8.0),
    ]
    jobs = [
        Job(0, 1, "hp", 0, 1.0, 4.0, 1, duration=50.0, submit_time=0.0, org_idx=1),
        Job(1, 2, "hp", 0, 1.0, 4.0, 1, duration=10.0, submit_time=1.0, org_idx=1),
        Job(2, 3, "spot", 1, 1.0, 4.0, 1, duration=10.0, submit_time=2.0, org_idx=1),
        Job(3, 4, "hp", 0, 1.0, 4.0, 1, duration=10.0, submit_time=2.0, org_idx=1),
    ]
    sim = Simulator(nodes, jobs)
    # Ставим job 1 (model 0) -> t=2: job 2 (hp, model 0) не лезет,
    # поэтому job 3 (spot, model 1) выдвигается на queue[0] для backfill, а job 4 (hp) встаёт ПОСЛЕ job 2
    sim.step(0)
    assert sim.sim_time == 2.0
    assert sim.get_head_job().job_id == 3
    hp_ids_in_queue = [j.job_id for j in sim.queue if j.job_type == "hp"]
    assert hp_ids_in_queue == [2, 4]