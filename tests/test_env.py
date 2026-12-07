import numpy as np
from gymnasium.utils.env_checker import check_env

from entities import Job, Node
from gym_env import GPUClusterEnv
from simulator import Simulator


def _make_sample_sim(n_jobs: int = 20, long_last_job: bool = False):
    nodes = [
        Node(node_idx=0, node_id=0, gpu_model=0, gpu_capacity=4.0, cpu_capacity=32.0),
        Node(node_idx=1, node_id=1, gpu_model=0, gpu_capacity=4.0, cpu_capacity=32.0),
        Node(node_idx=2, node_id=2, gpu_model=1, gpu_capacity=1.0, cpu_capacity=16.0),
    ]
    jobs = []
    for i in range(n_jobs):
        is_long = long_last_job and (i == n_jobs - 1)
        dur = 500000.0 if is_long else 20.0
        j_type = "hp" if i % 3 == 0 else "spot"
        g_model = 1 if i % 4 == 0 else 0
        g_req = 1.0 if g_model == 1 else 0.5
        w_num = 1 if g_model == 1 else 2
        jobs.append(
            Job(
                job_idx=i,
                job_id=1000 + i,
                job_type=j_type,
                gpu_model=g_model,
                gpu_request=g_req,
                cpu_request=2.0,
                worker_num=w_num,
                duration=dur,
                submit_time=float(i * 5),
                org_idx=(i % 3) + 1,
            )
        )
    return Simulator(nodes, jobs)


def test_gym_check_env():
    sim = _make_sample_sim(n_jobs=15)
    env = GPUClusterEnv(sim, n_gpu_models=2, n_orgs=3, mode="eval")
    # check_env проверяет соответствие API Gymnasium, shapes и dtypes
    check_env(env, skip_render_check=True)


def test_env_episode_and_padding():
    sim = _make_sample_sim(n_jobs=12)
    env = GPUClusterEnv(sim, n_gpu_models=2, n_orgs=3, mode="eval", max_nodes=5)

    obs, info = env.reset(seed=42)
    assert env.observation_space.contains(obs)
    assert obs["node_features"].shape == (5, 14)
    assert obs["node_mask"].tolist() == [1, 1, 1, 0, 0]

    rng = np.random.default_rng(42)
    steps = 0
    done = False
    while not done and steps < 500:
        mask = env.action_masks()
        assert mask.shape == (6,)
        assert mask.any()  # всегда есть хотя бы одно валидное действие
        assert not mask[3] and not mask[4]  # padded ноды всегда замаскированы

        valid = np.where(mask)[0]
        action = int(rng.choice(valid))
        obs, reward, terminated, truncated, info = env.step(action)
        assert env.observation_space.contains(obs)
        assert isinstance(reward, float)
        done = terminated or truncated
        steps += 1

    assert done
    assert steps < 500


def test_train_window_warmup_and_drain_truncation():
    sim = _make_sample_sim(n_jobs=30, long_last_job=True)
    env = GPUClusterEnv(
        sim,
        n_gpu_models=2,
        n_orgs=3,
        mode="train",
        window_jobs=10,
        warmup_jobs=2,
        drain_timeout=100.0,
    )
    obs, info = env.reset(seed=123, options={"start_idx": 20, "end_idx": 30, "warmup_jobs": 2, "drain_timeout": 100.0})
    assert env.observation_space.contains(obs)

    done = False
    last_terminated, last_truncated = False, False
    steps = 0
    while not done and steps < 200:
        action = env.sim.greedy_best_fit_action()
        obs, reward, terminated, truncated, info = env.step(action)
        last_terminated, last_truncated = terminated, truncated
        done = terminated or truncated
        steps += 1

    assert done
    # Последняя задача длится 500_000s, окно обрывается по drain_timeout=100s -> truncated=True
    assert not last_terminated
    assert last_truncated