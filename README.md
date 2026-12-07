Проект "Онлайн-распределение GPU-задач в дата-центре методами обучения с подкреплением"

Онлайн-планировщик GPU-задач (High-Priority и прерываемых Spot-инстансов) для крупного гетерогенного дата-центра на базе MaskablePPO и кастомной Pointer-Attention архитектуры.

Постановка задачи и данные:
Датасет: Alibaba [`cluster-trace-v2026-spot-gpu`](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2026-spot-gpu)
Кластер: 4 278 узлов, 10 412 GPU, 632 636 vCPU, 6 моделей GPU (`A10`, `A100`, `H800`, `A800`, `GPU-series-1/2`).
Нагрузка: 466 867 задач за 184 дня (`415 713` HP и `51 154` Spot), поддержка дробных GPU (`< 1`) и распределённых gang-задач (`worker_num > 1`).
Метрики качества: среднее/медианное время ожидания HP (`HP Wait`), суммарное время ожидания Spot-задач (`Spot JQT`), частота вытеснений Spot-задач (`Eviction Rate`) и средняя загрузка видеокарт (`GPU Allocation Rate`).

Архитектура решения
Event-driven симулятор (`simulator.py`): векторизованное NumPy-состояние узлов, кэширование заблокированных моделей, вытеснение Spot-задач
Пространство наблюдений (`ClusterFeaturesExtractor`):
  * Per-node (`4278 × 14`): ресурсы ноды, история вытеснений (`1h`/`24h`) и 6 парных cross-признаков с текущей задачей (`is_valid`, `will_preempt`, `preempt_waste`, `leftover_gpu_ratio`, ко-локация).
  * Per-job (`128 × 6`): окно очереди с эмбеддингами GPU-модели и организации.
  * Global (`10`): циклическое время (`sin/cos` часа и дня недели), объём очередей и текущая загрузка HP/Spot.
Политика (`PointerAttentionPolicy`): энкодер для всех 4 278 нод, target-model pooling, attention (`q @ k`) + прямой per-node score (`node_score_head`), строгое маскирование невалидных действий

Быстрый старт

Тестовый прогон симулятора и baseline:
python run_baseline.py --nodes_csv node_info_df.csv --jobs_csv job_info_df.csv --split val --max_jobs 5000

Обучение:
python train.py --n_envs 8

Оценка на полном test и сравнение с greedy baseline:
python evaluate.py --model checkpoints/best_model.zip --split test --max_jobs 0 --compare_greedy

Построение графиков обучения:
python plot_training.py
