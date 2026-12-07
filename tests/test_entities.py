from entities import Job, Node


def test_node_reset_and_lock():
    node = Node(node_idx=0, node_id=101, gpu_model=0, gpu_capacity=8.0, cpu_capacity=64.0)
    assert node.free_gpu == 8.0
    assert node.free_cpu == 64.0
    assert not node.is_fully_hp_locked()

    node.free_gpu = 0.0
    node.spot_gpu = 0.0
    assert node.is_fully_hp_locked()

    node.hp_gpu = 8.0
    node.hp_jobs[1] = (8.0, 32.0)
    node.reset()
    assert node.free_gpu == 8.0
    assert node.hp_gpu == 0.0
    assert node.hp_jobs == {}


def test_job_queue_wait_and_eviction():
    job = Job(
        job_idx=0,
        job_id=500,
        job_type="spot",
        gpu_model=0,
        gpu_request=0.5,
        cpu_request=4.0,
        worker_num=2,
        duration=100.0,
        submit_time=10.0,
        org_idx=1,
    )
    assert job.total_gpu_request == 1.0
    assert job.total_cpu_request == 8.0
    assert job.current_queue_wait(50.0) == 0.0

    job.enter_queue_time = 10.0
    assert job.current_queue_wait(50.0) == 40.0

    # Симулируем запуск в t=50
    job.queue_wait_accum = job.current_queue_wait(50.0)
    job.enter_queue_time = None
    job.is_running = True
    job.start_time = 50.0
    assert job.current_queue_wait(80.0) == 40.0
    assert job.runtime_so_far(80.0) == 30.0

    # Симулируем вытеснение в t=80 и повторное ожидание до t=100
    job.is_running = False
    job.start_time = None
    job.enter_queue_time = 80.0
    assert job.current_queue_wait(100.0) == 60.0

    job.reset()
    assert job.queue_wait_accum == 0.0
    assert job.enter_queue_time is None