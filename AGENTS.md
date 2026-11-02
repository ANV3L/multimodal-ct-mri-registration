Task

```
================================================================================
ТЕМА №11. Сравнение feature-based и intensity-based методов регистрации
          мультимодальных медицинских изображений (КТ + МРТ)
================================================================================

АКТУАЛЬНОСТЬ:
Регистрация КТ и МРТ-снимков одного пациента критична для планирования
хирургических операций и лучевой терапии. Feature-based методы (SIFT, ORB)
быстры, но плохо работают на мультимодальных данных. Intensity-based методы
(Mutual Information) точнее, но работают медленно.

НЕРЕШЁННЫЕ ВОПРОСЫ:
  • Гибридные методы (feature-based для грубой + intensity-based для точной)
  • Обработка больших деформаций
  • Ускорение intensity-based регистрации
  • Оценка качества регистрации без ground truth

ПРАКТИЧЕСКАЯ ЗНАЧИМОСТЬ:
Планирование нейрохирургических операций, лучевая терапия в онкологии,
мультимодальная диагностика.

ЦЕЛЬ РАБОТЫ:
Сравнить feature-based, intensity-based и гибридный методы регистрации на
синтетических мультимодальных 3D-объёмах.

ЗАДАЧИ:
  1. Реализовать генерацию синтетических 3D-объёмов.
  2. Реализовать feature-based (SIFT/ORB + RANSAC).
  3. Реализовать intensity-based (Mutual Information, NCC).
  4. Реализовать гибридный метод.
  5. Оценить TRE, NCC, MI, время.

МОДУЛЬНАЯ СТРУКТУРА ПРОЕКТА:
project/
├── modules/
│   ├── synthetic_volumes.py  # генерация синтетических 3D-объёмов
│   ├── modality_simulator.py # имитация КТ и МРТ контраста
│   ├── feature_reg.py        # SIFT/ORB + RANSAC
│   ├── intensity_reg.py      # MI, NCC
│   ├── hybrid_reg.py         # гибридный метод
│   ├── transforms_3d.py      # жёсткие, аффинные, BSpline
│   ├── metrics_reg.py        # TRE, NCC, MI
│   └── visualization.py
├── data/synthetic/
├── main.py
└── report/

МЕТОДИКА ИССЛЕДОВАНИЯ:
  • Генерация синтетических 3D-объёмов: сферы, эллипсоиды, трубчатые
    структуры
  • Имитация контраста КТ (кости яркие) и МРТ (мягкие ткани яркие)
  • Применение известных преобразований (поворот, сдвиг, масштаб)
  • Сравнение 3 методов регистрации

ОЖИДАЕМЫЕ РЕЗУЛЬТАТЫ:
  • Таблицы TRE для всех методов
  • Графики зависимости точности от величины преобразования
  • Рекомендации по выбору метода

--------------------------------------------------------------------------------
```
# AGENTS.md

Инструкция для ИИ-агента и разработчика проекта. Документ обновляется при каждом значимом изменении. При расхождении с кодом приоритет у пользовательских правок, зафиксированных в журнале (раздел 12).

**Обозначения статусов:** ✅ — реализовано и проверено; ⚠️ — реализовано, но не проверено на запуске или есть известный дефект; ❓ — не проверено, нужна проверка; ❌ — не реализовано; ⬜ — опционально.

---

## 1. Тема и цель

**ТЕМА №11.** Сравнение feature-based и intensity-based методов регистрации мультимодальных медицинских изображений (КТ + МРТ).

**Актуальность.** Регистрация КТ и МРТ одного пациента критична для планирования нейрохирургических операций и лучевой терапии. Feature-based методы (SIFT, ORB) быстры, но плохо работают на мультимодальных данных. Intensity-based методы (Mutual Information) точнее, но медленны.

**Нерешённые вопросы (по ТЗ):** гибридные методы (feature-based для грубой и intensity-based для точной регистрации); большие деформации; ускорение intensity-based регистрации; оценка качества без ground truth.

**Цель:** сравнить feature-based, intensity-based и гибридный методы на синтетических мультимодальных 3D-объёмах с известным ground truth.

**Задачи:**

1. Генерация синтетических 3D-объёмов.
2. Feature-based (SIFT/ORB-аналог + RANSAC).
3. Intensity-based (Mutual Information, NCC).
4. Гибридный метод.
5. Оценка TRE, NCC, MI/NMI, времени.

**Методика:** сферы, эллипсоиды, трубчатые структуры; КТ — кости яркие, МРТ — мягкие ткани яркие; известные преобразования (поворот, сдвиг, масштаб, эластика); сравнение методов.

**Ожидаемые результаты:** таблицы TRE для всех методов; графики точности от величины преобразования; рекомендации по выбору метода.

**Метрики:** TRE, NCC, MI и NMI, время. Для анализа — E и E_adj (см. раздел 8.4).

**Эксперименты (порядок по ТЗ):**

1. Общая таблица `none / feature / intensity / hybrid`: TRE, NCC, NMI, время.
2. TRE в зависимости от `severity`, 10–20 пар на уровень.
3. Boxplot TRE по регионам.
4. Безэталонная оценка на реальных данных: NCC/NMI и шахматная доска.

---

## 2. Жёсткие правила проекта

1. **Память 16 GB RAM.** 512³ — только потоковая генерация: один сэмпл за раз, сохранение, `del` + `gc.collect()`. Для сеток — `meshgrid(..., sparse=True)`.
2. **Формат пар — только `.nii.gz`, int16, `INT16_SCALE = 10000.0`.** Float16 запрещён (NIfTI-1 не поддерживает). `.npz` — только для метаданных и лендмарков (`meta/XXXX.npz`), но не для объёмов.
3. **Пути — от корня проекта через `resources/...`.** Запрещены `../resources` и ведущий `/resources` (давал `PermissionError`).
4. **КТ и МРТ трансформируются независимо:** `rng_ct ≠ rng_mri`. Это требование к бенчмарку.
5. **Лендмарки и объём деформируются синхронно.** Деформация только объёма делает TRE неверным.
6. **Запуск только через Makefile или `.venv/bin/...` из корня проекта.** `python src/viewer_app.py` запрещён. `streamlit src/...` без `run` запрещён.
7. **Просмотрщик — цвета:**
   - «Рядом»: без перекраски, полутоновая шкала снимка, цвет вокселя/вершины = его интенсивность;
   - «Наложение»: CT — красный, MR — зелёный, перевод через `(R+G+B)/3`;
   - лендмарки — жёлтые (`rgb(255, 255, 0)`), единственный служебный цвет;
   - не использовать голубой/оранжевый и другие «дополнительные» схемы; не делать однотонную модель.
8. **Streamlit:** `use_container_width` не использовать (устарел, будет удалён после 2025-12-31). Для `st.plotly_chart` и `st.pyplot` — `width="stretch"`.
9. **Структура:** весь код в `src/`. В корне: `Makefile`, `configs/`, `.venv/`, `resources/`, `report/`, `src/`.
10. **Не переименовывать файлы и не менять публичные сигнатуры без согласования с пользователем.** Исключения, согласованные пользователем: `run_benchmark` и `load_pair` переписаны по его запросу.
11. **Раздельные выходы бенчмарка и генерации.** `resources/phantoms/<severity>/` — бенчмарк; `resources/phantoms/` — общая генерация. Не смешивать.
12. **`main.py` не генерирует данные.** Он читает их из `resources/phantoms/`. Генерация — отдельный шаг (`make generate_phantoms`).
13. **Без временных проверок и пропусков в коде.** Пример: `SANITY_REPEAT_MAX_S` и пропуск повтора sanity удалены по требованию пользователя. Прогресс выводится в терминал, а не скрывается.
14. **Тайминги всегда печатаются:** время каждого sanity-запуска, каждой пары, каждого шага (`t_<шаг>` в `info`), этапов `main.py`. Строка «нет времени» в выводе недопустима.
15. **Графики (`plot_report.py`):** палитра без голубого и оранжевого (по аналогии с правилом 7).

### 2.1. Процесс работы с пользователем

- Пользователь хочет получить готовые файлы, а не отдельные фрагменты скриптов.
- Если просят «верни целиком», «обнови <файл>», «просто исправь <файл>», «Добавь» (для файла) — выдавать полный файл.
- Если просят «исправь именно эту функцию» — выдавать только эту функцию.
- Изменения этапов, которые пользователь не просил менять, не вносить. Пример: при «Добавь» для `main.py` этапы preflight, sanity и benchmark не трогать; изменения только в анализе и отчёте.
- Перед повторной генерацией данных проверять, какой формат meta ожидает код (`META_VERSION`).

---

## 3. Окружение и команды

### 3.1. Makefile

| Команда                             | Что делает                                                                                                                                                                                                 |
| ------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `make`                               | Выполняет первую нефиктивную цель — `fetch` (то есть `init` + загрузка ресурсов). Новые цели добавлять **после** `fetch`.                                                                                |
| `make init`                          | `python3 -m venv .venv`, обновление pip, установка `configs/requirements.txt`.                                                                                                                            |
| `make fetch`                         | `init`, затем `.venv/bin/python src/scripts/fetch_resources.py`.                                                                                                                                          |
| `make generate_phantoms`             | `.venv/bin/python src/generate_dataset.py`. Требует существующего `.venv` (сначала `make init`).                                                                                                          |
| `make main`                          | `.venv/bin/python src/main.py $(ARGS)`. Полный бенчмарк или с аргументами через `ARGS="..."`.                                                                                                             |
| `make plots`                         | `.venv/bin/python src/plot_report.py`. Строит графики по `report/*.csv` в `report/figures/`. Требует результатов `make main`.                                                                             |
| `make view` / `make .__VIEWER__.`    | `.venv/bin/streamlit run src/viewer_app.py`. Адрес: http://localhost:8501                                                                                                                                 |

**Служебные цели:**

- `.__FORCE__.` — цель без рецепта. Зависящие от неё цели выполняются при каждом вызове. Поэтому `init` и `fetch` переустанавливают пакеты при каждом запуске (см. раздел 13).
- `.__INITIALIZATION__.`, `.__FETCH_RESOURCES__.`, `.__GENERATE_PHANTOMS__.`, `.__VIEWER__.` — внутренние цели с точкой в начале. Вызывать напрямую не нужно.

**Рецепты только с табуляцией.**

**Предупреждение `make: Warning: File 'Makefile' has modification time ... in the future`** — расхождение часов WSL и Windows. Игнорировать.

### 3.2. Команды бенчмарка и графиков

```
make main ARGS="--methods hybrid_bspline,hybrid_mi_gated --levels easy --n 1"   # быстрая проверка пайплайнов
make main ARGS="--quick"                                                        # сквозной быстрый прогон
make main                                                                       # полный бенчмарк: 10 пайплайнов × 3 уровня × 20 пар = 600 строк
make plots                                                                      # графики из report/ (после make main)
```

Для доступа с Windows (WSL): `.venv/bin/streamlit run src/viewer_app.py --server.address 0.0.0.0`.

Перегенерация отчёта и графиков: `make main` → `make plots`.

### 3.3. Зависимости (`configs/requirements.txt`)

`streamlit>=1.35.0`, `plotly>=5.20.0`, `matplotlib>=3.8.0`, `scikit-image`, `nibabel>=5.1.0`, `numpy`, `scipy`, `pandas`, `SimpleITK>=2.0.0`, `gdown`, `requests`.

---

## 4. Структура проекта

```
<корень>/
├── Makefile
├── configs/
│   └── requirements.txt
├── resources/
│   ├── phantoms/                     # общая генерация (CT/, MR/, labels_CT/, labels_MR/, meta/)
│   │   ├── easy/   {CT, MR, meta}    # бенчмарк ✅ (20 пар, 128³, meta v2)
│   │   ├── medium/ {CT, MR, meta}    # бенчмарк ✅
│   │   └── hard/   {CT, MR, meta}    # бенчмарк ✅
│   └── real/                         # 252 реальные пары AbdomenMRCT_XXXX_YYYY.nii.gz ⚠️ (загрузка — ❓)
├── report/
│   ├── benchmark_*.csv / .json / .md # результаты main.py ✅ (прогон 10 пайплайнов)
│   ├── quick/                        # результаты --quick
│   └── figures/                      # ✅ 8 графиков, PNG 200 dpi и PDF (создаёт make plots)
└── src/
    ├── scripts/
    │   └── fetch_resources.py        # ❓ содержимое не проверено
    ├── modules/
    │   ├── synthetic_volumes.py      # ✅ SyntheticVolumeGenerator
    │   ├── modality_simulator.py     # ✅ КТ/МРТ-модальности
    │   ├── transforms_3d.py          # ✅ misalignment + эластика (rigid/affine/BSpline здесь не реализованы)
    │   ├── io_utils.py               # ✅ NIfTI I/O, load_sample ❓ (сигнатура)
    │   ├── visualization.py          # ⚠️ только make_checkerboard
    │   ├── viewer_tools.py           # ✅ утилиты просмотрщика (без Streamlit)
    │   └── registration.py           # ⚠️ все методы регистрации и метрики (см. раздел 7)
    ├── generate_dataset.py           # ✅ генерация пар и бенчмарк-наборов
    ├── viewer_app.py                 # ✅ Streamlit-приложение
    ├── main.py                       # ⚠️ бенчмарк, sanity, анализ, отчёт
    ├── plot_report.py                # ✅ графики по report/ (8 фигур, см. раздел 8.8)
    └── preview_sample.py             # ⬜ опционально (PNG-превью)
```

**Документ с описанием графиков:** `PLOTS.md` ✅ (общие соглашения, сводная таблица, подробное описание fig01–fig08, проверки перед вставкой, ограничения, симптомы/причины). Расположение ❓ — подтвердить (корень проекта или `report/`).

**Отклонения от ТЗ (зафиксированы):**

- `data/synthetic/` заменено на `resources/phantoms/` (решение пользователя).
- `src/scripts/` добавлен для скриптов загрузки ресурсов.
- `src/main.py` вместо корневого `main.py` (вся работа в `src/`, правило 9).
- Feature-based реализован как **3D-аналог SIFT/ORB** (`blob_log` + градиентный дескриптор + ratio test + RANSAC). OpenCV SIFT/ORB 2D не применимы к 3D. Указать в диплома явно.
- `feature_reg.py`, `intensity_reg.py`, `hybrid_reg.py`, `metrics_reg.py`, `transforms_3d.py` (rigid/affine/BSpline) **не созданы отдельно**. Вся логика регистрации и метрик — в `registration.py`. Разделение отложено (см. раздел 13).

---

## 5. Генерация синтетики

### 5.1. `generate_dataset.py` ✅

- `PROJECT_ROOT = Path(__file__).resolve().parent.parent`; `PHANTOMS_ROOT = PROJECT_ROOT / "resources" / "phantoms"`; `META_VERSION = 2`.
- **Сиды (с версии meta v2):** `np.random.SeedSequence([seed, i, stream])`, где `STREAM_ANATOMY = 0`, `STREAM_CT = 1`, `STREAM_MRI = 2`. Функция `_rng(seed, i, stream)`.
  - Старые формулы `seed + i*9973`, `seed + i*31 + k` отменены: при больших `i` сиды могли совпасть.
  - Старые CSV бенчмарка и старые пары несопоставимы с новыми.
- `_resolve(base_dir)`: абсолютный путь или путь от `PROJECT_ROOT`.
- `_prepare_dirs(base, overwrite)`: при `overwrite=True` удаляет `CT, MR, meta, labels_CT, labels_MR`; без overwrite — `FileExistsError` при непустом `meta/`.
- **Сигнатура:** `generate_dataset(num_samples=252, volume_size=256, base_dir=PHANTOMS_ROOT, severity="medium", seed=42, save_labels=True, overwrite=False)`.
- **Регион:** `geo_gen.regions[i % len(geo_gen.regions)]`.
- **Трансформер:** `MisalignedPairGenerator.from_severity(severity, seed=seed + 777)`.
- **Режим:** потоковый. Каждая пара генерируется, сохраняется и освобождается до следующей.
- **Бенчмарк:** `generate_benchmark_sets(n=BENCH_N, size=BENCH_SIZE, seed=BENCH_SEED)`:
  - `BENCH_LEVELS = ("easy", "medium", "hard")`, `BENCH_N = 20`, `BENCH_SIZE = 128`, `BENCH_SEED = 42`;
  - `save_labels=False`, `overwrite=True`, `base_dir = PHANTOMS_ROOT / severity`.
- **Актуальные данные:** `resources/phantoms/{easy,medium,hard}/` по 20 пар, 128³, meta v2. Перегенерировано; preflight: «данные: OK».
- ❓ `__main__` содержит вызов бенчмарк-генерации (по состоянию на последний прогон). Подтвердить текст файла.

**Meta v2 (`meta/XXXX.npz`):** `meta_version`, `volume_size`, `seed`, `severity`, `region`, `ct_landmarks`, `mri_landmarks`, `gt_transform_ct_to_mri`. Лендмарки — массивы `(N, 3)`. Порядок осей ❓ (ожидается ZYX).

### 5.2. `SyntheticVolumeGenerator` (`synthetic_volumes.py`) ✅

- `REGIONS = ('thorax', 'pelvis', 'head', 'arm', 'leg', 'brain')`; атрибут `regions`.
- `__init__(self, shape=(256,256,256), regions=None, seed=42, volume_size=None)`. `volume_size` (int) → куб. Поддерживаются 256 и 512; для бенчмарка 128.
- `generate_one(region, srng=None)` → `(label, landmarks)`. При `srng=None` используется `self.rng`.
- Внутренние: `_ellipsoid_mask`, `_tube_mask`, `_stamp`.
- `TISSUE_LABELS` — 20 тканей (air=0 … lung=19), `NUM_LABELS = 20`.
- Все шесть регионов портированы полностью (заглушек `NotImplementedError` нет).

### 5.3. Трансформации (`transforms_3d.py`) ✅

**`SEVERITY_PRESETS`:**

| severity | поворот | сдвиг  | масштаб | shear | эластика |
| -------- | ------- | ------ | ------- | ----- | -------- |
| easy     | 3°      | 0.015  | 0.02    | 0.01  | 1.0      |
| medium   | 8°      | 0.04   | 0.04    | 0.03  | 2.5      |
| hard     | 15°     | 0.08   | 0.08    | 0.06  | 5.0      |

- `MisalignedPairGenerator.from_severity(severity, seed=123, apply_elastic=True)`.
- `misalign_single(ct, mri, landmarks, rng_ct, rng_mri, label_ct=None, label_mri=None)` → словарь: `ct`, `mri`, `ct_landmarks`, `mri_landmarks`, `ct_affine`, `mri_affine`, `gt_transform_ct_to_mri` (+ метки, если переданы).
- **Эластика:** `_apply_elastic` возвращает `(warped_volume, warped_points, warped_label)`. Смещения `disp[3, D, H, W]`, `coords = disp + grid`. Для точек: `warped_point ≈ original − map_coordinates(disp[axis], pts.T, order=1, mode='nearest')`. Инвариант: смещение для объёма и точек одно и то же.
- **Оговорка:** при эластике `gt_transform_ct_to_mri` — только аффинная аппроксимация. Точная оценка — через TRE по лендмаркам.
- **Ограничение по severity:** уровни `easy/medium/hard` — прокси величины преобразования. Непрерывная развёртка по углу и силе эластики — исследовательский вопрос (раздел 10).

### 5.4. Производительность генерации

- Интерполяция `order=1` (для 512³ `order=3` слишком медленно).
- Bias field: сетка `shape // 16` + `zoom(order=1)`.
- Эластика: сетка `ds=8` при `min(shape) >= 128`, иначе `ds=2`.

---

## 6. Данные и форматы

- **Индекс пары:** четыре цифры (`0000`, `0004`, …). Пара = одинаковый индекс в `CT/` и `MR/`.
- **`io_utils.py`:**
  - `INT16_SCALE = 10000.0`, `INT16_MIN/MAX`;
  - `save_intensity_nifti(volume_zyx, file_path, affine=None)` — масштаб в float32, округление, обрезка с `warnings.warn`; ZYX → XYZ; `Nifti1Image` + `set_data_dtype(int16)`;
  - `save_label_nifti(label_zyx, file_path, affine=None)` — ValueError при метках вне 0..255; uint8;
  - `load_intensity_nifti(file_path)` — XYZ → ZYX, float32, `/ INT16_SCALE`;
  - `load_label_nifti(file_path)` — XYZ → ZYX, uint8;
  - `load_sample(base_dir, pair_index, load_labels=True)` → словарь `ct`, `mri` (+ `ct_label`, `mri_label`). ❓ Сигнатура и поведение в текущем файле не подтверждены; `main.py` вызывает `load_sample(base, idx, load_labels=False)`.
- **Порядок осей везде в коде — (Z, Y, X)**, если не указано иное.
- **Наличие GT:** по наличию `meta/XXXX.npz`.
- **Реальные данные (`resources/real/`):** 252 пары `AbdomenMRCT_XXXX_YYYY.nii.gz`. `list_pair_indices` ожидает `XXXX.nii.gz`, поэтому через просмотрщик реальные данные пока не открываются. Нужен manifest-слой (раздел 13).

---

## 7. Регистрация (`registration.py`) ⚠️

Файл реализует все методы регистрации, метрики и цепочку преобразований. Статусы — по последнему полному прогону (10 пайплайнов). Результаты зависят от версии `registration.py`; при правках кода выводы требуют повторного прогона.

### 7.1. Соглашения

- **Вход:** `pair = {"fixed": ..., "moving": ..., "fixed_landmarks": ..., "moving_landmarks": ...}`. Объёмы ZYX float32 в [0, 1].
- **В бенчмарке:** `fixed = MRI`, `moving = CT`. Адаптер `to_reg_pair` в `main.py`.
- **Направление преобразований:** каждое `T_k` отображает точки fixed в точки moving (как в SimpleITK).
- **Лендмарки moving → fixed:** обратными преобразованиями в порядке `T_1^-1, T_2^-1, …` (`TransformChain.map_points`). Обратное для аффинных и жёстких — `GetInverse()`. Для BSpline — неподвижная точка (200 итераций, порог 1e-7).
- **Интерфейс:** `RegistrationMethods().pipeline(name)` → объект с `run(pair)` → `{"chain", "warped", "info"}`.
- **Процессуально:** класс-методы обрабатывают пару по очереди, результат возвращается в конце.

### 7.2. Публичный контракт

`RegConfig`, `PIPELINES`, `PIPELINE_STEPS`, `TransformChain`, `RegistrationMethods`.

### 7.3. Пайплайны (`PIPELINES`)

| Имя                 | Шаги                                                                  |
| ------------------- | --------------------------------------------------------------------- |
| `none`              | — (тождество)                                                         |
| `feature`           | feature                                                               |
| `intensity_mi`      | intensity_mi (rigid → affine, Mattes MI)                              |
| `intensity_mi_fast` | intensity_mi + `_FAST`                                                |
| `intensity_ncc`     | intensity_ncc (rigid → affine, корреляция)                            |
| `hybrid_mi`         | feature → intensity_mi                                                |
| `hybrid_mi_fast`    | feature → intensity_mi + `_FAST`                                      |
| `hybrid_mi_gated`   | feature_gated → intensity_mi                                          |
| `hybrid_ncc`        | feature → intensity_ncc                                               |
| `hybrid_bspline`    | feature → intensity_mi → bspline_mi ⚠️ (полнота прогона не подтверждена, см. 7.6) |

- `_FAST = {"sampling": 0.05, "shrink": (4, 2), "smooth": (2.0, 1.0), "mi_bins": 32}`.
- Примечание: `intensity_mi_fast` и `hybrid_mi_fast` дают TRE, почти совпадающий с `intensity_mi`, по конструкции `_FAST`. Разница — в тайминге.

### 7.4. `RegConfig` (значения по умолчанию)

- Общее: `seed=42`, `step_max_s=60.0` (лимит времени на вызов регистрации).
- Feature: `blob_min_sigma=2.0`, `blob_max_sigma=6.0`, `blob_num_sigma=5`, `blob_threshold=0.05`, `max_keypoints=300`, `patch_half=8`, `n_bins=16`, `ratio_thresh=0.85`, `ransac_iters=2000`, `inlier_thresh=5.0`, `min_inliers=10`.
- Гейт feature по MI: `gate_bins=32`, `gate_stride=2`.
- Intensity: `mi_bins=50`, `sampling=0.2`, `max_iter=200`, `shrink=(4,2,1)`, `smooth=(2.0,1.0,0.0)`.
- BSpline: `bspline_mesh=4`, `bspline_iter=30`, `bspline_max_fev=60`, `bspline_sampling=0.05`, `bspline_shrink=(4,2)`, `bspline_smooth=(2.0,1.0)`.

### 7.5. Шаги

- **`step_feature(st, gated)`:** `feature_transform` → при `gated` вызывает `_gate`. Пишет `info["feature_applied"] = tx is not None`.
- **Feature (`feature_transform(fixed, moving)`)** → `(tx | None, info)`:
  - `ds = max(1, min(shape)//128)` (в прогоне всегда 1);
  - `blob_log` → дескриптор (гистограмма градиентов, **не инвариантен к повороту**, это измеряемый результат);
  - матчинг `cKDTree` с ratio test;
  - RANSAC по жёсткому преобразованию (`kabsch`);
  - при `feature_ok` возвращает `_affine_from_rt(R, t, center)`;
  - info: `ds, kp_fixed, kp_moving, matches, inliers, feature_ok`.
- **Гейт (`_gate`):** MI(fixed, moving) и MI(fixed, warped) через `_gate_mi` (подвыборка `gate_stride`, маска `body_mask`, `compute_mi` с `gate_bins`). Принимает feature-трансформацию, только если MI выросла. Пишет `gate` (`accepted`/`rejected`), `gate_mi_before`, `gate_mi_after`. Эвристика, эффект не проверен.
- **Интенсивность (`_intensity`):** rigid затем affine. Метки `rigid_<metric>`, `affine_<metric>`.
- **Оптимизаторы (`_register(st, init, metric, bspline=False)`):**
  - обычные: `SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=1e-4, numberOfIterations=max_iter, relaxationFactor=0.5)` + `SetOptimizerScalesFromPhysicalShift()`;
  - BSpline: `SetOptimizerAsLBFGSB(gradientConvergenceTolerance=1e-5, numberOfIterations=bspline_iter, maximumNumberOfCorrections=5, maximumNumberOfFunctionEvaluations=bspline_max_fev, costFunctionConvergenceFactor=1e9)`;
  - **лимит времени:** callback на `sitkIterationEvent` вызывает `StopRegistration()`, если прошло больше `step_max_s`. При срабатывании `stop = "time_limit(<s>s): ..."`;
  - возвращает `(tx, {"iter", "value", "stop"})`; `_log` пишет `{label}_iter`, `{label}_value`, `{label}_stop`.
- **BSpline (`step_bspline`):** `BSplineTransformInitializer(fixed_s, [bspline_mesh]*3)`; метка `bspline_mi`.
- **Тайминги:** `_run_step` пишет `info["t_<шаг>"]`.

### 7.6. Известные проблемы регистрации

- **`hybrid_bspline`.** В прошлых прогонах sanity висел минутами. Вероятные причины, не диагностированы: L-BFGS-B без лимита вычислений (line search делает тысячи вычислений Mattes MI); составная начальная трансформация; полное обратное преобразование для каждого вокселя. Версия с `maximumNumberOfFunctionEvaluations=60` и `step_max_s=60` ограничивает время, но не устраняет причину. Последний полный прогон завершился; результаты по `easy` есть (n = 20; медиана TRE 1.2 при −1.94 относительно `none`, p_holm 0.005). Признак срабатывания лимита (`bspline_mi_stop`, `time_limit(60s)`) и полнота `medium`/`hard` — ❓. Диагностика при повторении зависания: `.venv/bin/py-spy dump --pid <PID>` (при необходимости через `sudo`).
- **Деградация NCC.** На `easy` NCC-пайплайны хуже `none` по медиане TRE: `intensity_ncc` +0.44 (p = 0.03), `hybrid_ncc` +0.48 (p = 0.02). На `easy`, pair 1: NCC −0.34 → 0.09, TRE 1.96 → 14.85. Sanity с малым сдвигом (3–4 вокселя) не выявляет проблему — проверяется только узкая область захвата. Гипотезы (не проверены): инверсия контраста кость/мягкие ткани в синтетике; дрейф аффинных параметров. Диагностика: вывод итоговых параметров аффинной трансформации для одной пары через `--dump-pair` — не реализовано, нужен доступ к `TransformChain` (атрибут `self._tx`).
- **Feature-шаг почти не влияет на TRE.** `hybrid_mi` против `intensity_mi` на ALL: медиана TRE 1.113 против 1.113; при `feature_ok=True` (19 из 60 пар) feature улучшил TRE в 1 случае, ухудшил в 2 (при |Δ| > `FEAT_TOL`). Feature-шаг занимает ~55% времени `hybrid_mi` и ~80% времени `hybrid_mi_fast`. Причина — слабый критерий `min_inliers=10` (10–15 инлайеров при 300 ключевых точках и 50–100 матчах). Гейт MI — попытка смягчить; его эффект почти нулевой: `hybrid_mi_gated` экономит feature-шаг лишь частично (feature_rate 0.18 против 0.32), время остаётся ~4.6 с.
- **Feature на `hard` в прошлом прогоне.** В раннем прогоне feature на `hard` давал улучшение (16.5 → 8.4, 16.7 → 3.4). В последнем прогоне такого эффекта не видно. Вывод зависит от версии `registration.py`.
- **Feature на мультимодальных данных.** Feature-пайплайн: success 0.05 на ALL, 0–0.17 по регионам. Гипотеза «плохо работает на мультимодальных данных» подтверждается по данным, но механизм (неинвариантность дескриптора к повороту, контраст КТ/МРТ) не разделён экспериментом.
- **`ds` константно (1.0)**, даунсемплинга нет. `kp_fixed` почти всегда 300 (`max_keypoints` ограничивает выборку). Ускорение: детекция блобов на `ds=2`.

### 7.7. Метрики (внутри `registration.py`) ✅

- `compute_tre(fixed_lm, moving_lm, chain)` → `tre_mean`, `tre_median`, `tre_max`.
- `compute_ncc`, `_entropies`, `compute_mi`, `compute_nmi`.
- `body_mask(fixed, warped, thr=0.02)`.
- ❌ `metrics_reg.py` как отдельный модуль не создан (отклонение от ТЗ, см. раздел 4).

---

## 8. Бенчмарк и анализ (`main.py`) ⚠️

### 8.1. Этапы

`[1/4]` preflight → `[2/4]` sanity → `[3/4]` benchmark → `[4/4]` analysis. Этапы 1–3 не менять без запроса пользователя.

- **Preflight (`preflight(levels, n)`):** проверяет наличие `CT/MR/meta`, ключи `META_KEYS = ("meta_version","volume_size","seed","region","ct_landmarks","mri_landmarks")`, `meta_version == 2`, `volume_size == 128`, форму лендмарков `(N, 3)`. При ошибке — `SystemExit` с подсказкой `make generate_phantoms`. При успехе печатает «данные: OK (...)».
- **Sanity:** `SANITY_REF_LEVEL = "medium"`, `SANITY_ID_TOL = 0.5`, `SANITY_SHIFT = (3.0, -2.0, 4.0)` (ZYX), `SANITY_SHIFT_TOL = 1.0`, `DETERMINISM_TOL = 1e-6`, `SANITY_TIME_WARN = 60.0`. Сдвиг: `nd_shift(fixed, shift, order=1, mode="nearest")`, лендмарки сдвигаются на `+shift`. Проверяются тождество, сдвиг и детерминизм. Статусы: `baseline` (для `none`), `OK`, `FAIL`. FAIL не останавливает прогон. Notes: `недетерм.`, `медленно`.
- **Benchmark (`run_benchmark(methods, levels, n)`):** пара загружается один раз, все методы по очереди. Печатает `[sev] пара ... (region)` и по каждому методу — время, TRE, NCC, `OK`/`--`.
- **`load_pair(base, idx)`** → `ct`, `mri`, `region`, `ct_lm`, `mri_lm` (лендмарки — `(-1, 3)` float).
- **`to_reg_pair(p)`:** `fixed = mri`, `moving = ct`, плюс `fixed_landmarks`, `moving_landmarks`. Нужен, так как `registration.py` ждёт `fixed`/`moving`.
- **`evaluate(p, out)`:** TRE, `success = tre_mean <= SUCCESS_TOL`, `ncc`, `mi`, `nmi` (по маске тела при ≥ `MIN_MASK_VOXELS`).

### 8.2. CLI

- `--n` (1..20), `--levels` (`easy,medium,hard`), `--methods` (`all` или список), `--exclude`, `--no-sanity`, `--quick`.
- `--quick`: `QUICK_METHODS = ("none","intensity_mi","hybrid_mi")`, `QUICK_N = 3`, вывод в `report/quick/`.
- `METHODS = tuple(PIPELINES)`. Проверки: неизвестные методы и уровни, `--n` в 1..20.
- `--exclude hybrid_bspline` — временный обход. Не постоянное решение (раздел 14).

### 8.3. Константы

- `PROJECT_ROOT`, `PHANTOMS_ROOT`, `REPORT_DIR`, `QUICK_DIR = REPORT_DIR/"quick"`.
- `LEVELS = ("easy","medium","hard")`, `N_PER_LEVEL = 20`, `VOLUME_SIZE = 128`, `META_VERSION = 2`.
- `METRIC_BINS = 32`, `BODY_THR = 0.02`, `MIN_MASK_VOXELS = 1000`.
- `SUCCESS_TOL = 2.0` — **произвольный порог**, отмечен в ограничениях.
- `MIN_SUCCESS_RATE = 0.8`, `TOP_N = 5`, `ALPHA = 0.05`, `EFF_EPS = 1e-3`, `FEAT_TOL = 0.5`.
- `REF_METHODS = ("none", "intensity_mi")`.
- `HYBRID_BASE = {hybrid_mi: intensity_mi, hybrid_mi_fast: intensity_mi_fast, hybrid_mi_gated: intensity_mi, hybrid_ncc: intensity_ncc}`.

### 8.4. Анализ ✅ (логика)

- **`summarize(df, by_level)`:** `n, time_med, tre_med, tre_p90, success_rate, ncc_mean, mi_mean, nmi_mean, feature_rate`.
- **`add_gain(s, by_level)`:** `gain_vs_none` (выигрыш медианы TRE относительно `none`), `gain_per_s` (то же на секунду дополнительного времени).
- **`efficiency(df, s_lvl, levels)` → E, E_adj:**
  - E — гармоническое среднее нормированных точности и скорости относительно лучших надёжных методов уровня (`success_rate ≥ 0.8`); `none` исключён из опорных значений;
  - pen — Spearman время–TRE при `p < ALPHA` и `rho > 0`, иначе 0;
  - E_adj = E·(1 − pen);
  - ненадёжный на уровне → E = 0.
  - Метрика авторская и относительная; на текущих данных pen = 0.
- **`build_ranking`:** по уровням — скорость, точность, E_adj. Для ALL — точность, E_adj (среднее), `gain_per_s`. Ранжирование для ALL по порогу 0.8 не работает (ни один метод не проходит), поэтому ALL ранжируется иначе.
- **`paired_tests`:** Wilcoxon против `none` и против `intensity_mi`; поправка Холма (`_holm`). Знак: `median_delta = TRE(метод) − TRE(ref)`.
- **`feature_effect(df)`:** `d_tre = TRE(hybrid) − TRE(base)` для пар `hybrid_X`/`intensity_X`; разбивка по `applied` (`feature_applied`); scope — по уровням и ALL. Колонки: `hybrid, base, scope, applied, n, applied_rate, median_d_tre, helped, hurt, median_d_time`. `helped/hurt` — при |Δ| > `FEAT_TOL`.
- **`by_region`, `pipelines_table`, `md_table`, `draft_conclusions`, `write_report`.**

### 8.5. Выходные файлы (`report/`)

`benchmark_results.csv`, `benchmark_summary.csv`, `benchmark_levels.csv`, `benchmark_efficiency.csv`, `benchmark_ranking.csv`, `benchmark_tests.csv`, `benchmark_feature_effect.csv`, `benchmark_by_region.csv`, `benchmark_pipelines.csv`, `benchmark_sanity.csv`, `benchmark_run.json` (config из `asdict(RegistrationMethods().cfg)` + `timings_s`), `benchmark_report.md` (разделы 1–11: сводка ALL; по уровням; эффективность; ранжирование; парные тесты; feature-эффект; по регионам; пайплайны; sanity; выводы (черновик); ограничения).

- Перезапись `report/` при каждом запуске (накопление строк отвергнуто).
- В консоль: СВОДКА (ALL), ТОП по категориям, FEATURE-ЭФФЕКТ (ALL), тайминги `preflight_s`, `sanity_s`, `benchmark_s`, `analysis_s`, `total_s`.

### 8.6. Ограничения (`LIMITATIONS` в отчёте)

Синтетика; размер 128³; 3D-аналог SIFT/ORB; время однократное; TRE для BSpline через неподвижную точку; E/E_adj — авторская конструкция; пороги произвольны; `step_max_s` может обрывать оптимизатор; гейт — эвристика; лендмарки предполагаются ZYX `(N, 3)`.

### 8.7. Последний полный прогон (10 пайплайнов) — результаты

Прогон: 10 пайплайнов, 3 уровня × 20 пар, 128³, 600 строк. Данные — `report/benchmark_summary.csv` (ALL, n = 60 на метод), `benchmark_levels.csv`, `benchmark_tests.csv`.

| Метод             | время, с (мед.) | TRE (мед.) | TRE (p90) | success | NCC (ср.) | NMI (ср.) | gain_per_s | E_adj (ALL) |
| ----------------- | --------------- | ---------- | --------- | ------- | --------- | --------- | ---------- | ----------- |
| none              | 0.005           | 7.25       | 14.78     | 0.03    | 0.159     | 1.081     | —          | —           |
| feature           | 2.42            | 5.92       | 14.45     | 0.05    | 0.170     | 1.083     | 0.55       | —           |
| intensity_mi      | 2.18            | 1.113      | 3.46      | 0.78    | 0.118     | 1.228     | 2.83       | 0.32        |
| intensity_mi_fast | 0.64            | 1.183      | 4.74      | 0.72    | 0.152     | 1.220     | 9.51       | 0.63        |
| intensity_ncc     | 1.41            | 4.10       | 15.89     | 0.12    | 0.550     | 1.138     | 2.24       | 0           |
| hybrid_mi         | 4.59            | 1.113      | 4.54      | 0.77    | 0.129     | 1.226     | 1.34       | 0.17        |
| hybrid_mi_fast    | 3.10            | 1.179      | 3.98      | 0.73    | 0.161     | 1.220     | 1.96       | 0.23        |
| hybrid_mi_gated   | 4.61            | 1.113      | 4.54      | 0.77    | 0.125     | 1.226     | 1.33       | 0.17        |
| hybrid_ncc        | 3.87            | 4.10       | 15.39     | 0.10    | 0.550     | 1.138     | 0.82       | 0           |

- `feature` и `none` в ALL: E_adj не рассчитан (ненадёжны; E = 0 на уровнях).
- Успешность по уровням (`easy`): `none` 0.10; `intensity_mi` 0.95; `intensity_mi_fast` 1.00; `hybrid_mi` 0.95; `hybrid_mi_fast` 1.00; `hybrid_mi_gated` 0.95; `intensity_ncc` 0.20; `hybrid_ncc` 0.15; `feature` 0.15.
- `easy`, медиана TRE: `hybrid_mi` 0.401, `hybrid_mi_gated` 0.418, `intensity_mi` 2.001 (время), `intensity_mi_fast` 0.462 при 0.58 с — лучший по E_adj на `easy` (0.929).
- `medium` и `hard`: значения в этом разделе не зафиксированы; сверить с `benchmark_levels.csv` (раздел 11). В предыдущем прогоне (6 пайплайнов, другая версия кода) на `hard` `intensity_mi_fast` имел 4/20 успешных, `hybrid_mi_fast` 5/20; `none` 0/20 на `medium` и `hard`. Эти числа не использовать как итог.
- **Парные тесты (`easy`, ref = `none`, Холм):** `intensity_mi_fast` −2.17 (p_holm 1.7e-5); `hybrid_mi_fast` −2.24 (p_holm 1.7e-5); `intensity_mi` −2.26 (p_holm 0.005); `hybrid_mi` −2.30 (p_holm 0.005); `hybrid_mi_gated` −2.26 (p_holm 0.005); `hybrid_bspline` −1.94 (p_holm 0.005); `intensity_ncc` +0.44 (p_holm 0.072); `hybrid_ncc` +0.48 (p_holm 0.072); `feature` 0 (p_holm 0.072).
- **Feature-эффект (ALL, `hybrid_mi` против `intensity_mi`):** `applied=True`, n = 19, медиана Δ TRE +0.004, helped 1, hurt 2, медиана Δ времени +2.58 с. `applied=False`, n = 41, медиана Δ TRE ≈ 0.
- **По регионам (`benchmark_by_region.csv`):** `feature` — success 0–0.17 во всех регионах. `hybrid_bspline` — `arm` tre_med 1.54 (success 0.67), `brain` 1.21 (0.89), `head` 1.32 (0.89). Регион назначается `geo_gen.regions[i % 6]`; `thorax` и `pelvis` по 12 пар, остальные по 9. Полнота строк `hybrid_bspline` по регионам — ❓ (раздел 11).
- **Санити (`medium`):** `none` — baseline, сдвиг TRE 5.39 (ожид. 5.39); `feature` identity 3e-14, shift 0.033, OK; `intensity_mi` identity 0.013, shift 0.004, OK, недетерминирован (Δ 1e-3); `intensity_ncc` shift 0.048, OK; `hybrid_mi` shift 0.005, OK; `hybrid_mi_gated` OK, недетерминирован (Δ 1.3e-6); `hybrid_ncc` shift 0.021, OK. `hybrid_bspline` в `benchmark_sanity.csv` — ❓ (раздел 11).
- **Время по этапам:** `hybrid_mi` ≈ feature 2.42 с (~55%) + MI 1.94 с; `hybrid_mi_fast` ≈ feature 2.41 с (~81%) + MI fast 0.55 с; `hybrid_mi_gated` (~4.6 с) тратит на feature почти столько же, сколько `hybrid_mi`.
- **Точность против `none` по времени:** время однократное; различия < 10–20% не интерпретировать.

### 8.8. Графики (`src/plot_report.py`) ✅

- **Запуск:** `make plots` (после `make main`). Вход — `report/*.csv`. Выход — `report/figures/` (PNG 200 dpi и PDF).
- **Фигуры:**
  - `fig01_pareto_time_tre` — время–TRE по уровням (3 панели), log-log, граница Парето, размер маркера ∝ success_rate;
  - `fig02_tre_vs_severity` — медиана TRE и IQR по уровням, доля успешных; пунктир для hybrid; порог 0.8 помечен как произвольный;
  - `fig03_box_methods` — boxplot TRE по всем парам, лог-шкала, порог 2.0;
  - `fig04_box_regions` — boxplot по регионам: `none`, `feature`, `intensity_mi_fast`, `hybrid_mi_fast`; без выбросов;
  - `fig05_heatmap_regions` — метод × регион (viridis_r), n в клетках; красная подпись при неполной выборке;
  - `fig06_time_breakdown` — среднее время по этапам: feature, intensity, bspline, прочее (`STAGE_COLORS`);
  - `fig07_feature_effect` — `hybrid_mi` против `intensity_mi` и `hybrid_mi_fast` против `intensity_mi_fast`; заполненный — `applied`; `FEAT_TOL = 0.5`;
  - `fig08_efficiency_eadj` — надёжные методы с E_adj > 0, по уровням.
- **Палитра (hex):** none `#8a8a8a`, feature `#7b5ea7`, intensity_mi `#1f6f50`, intensity_mi_fast `#5fb38c`, intensity_ncc `#a0a03a`, hybrid_mi `#8b1e3f`, hybrid_mi_fast `#c75c7a`, hybrid_mi_gated `#5c2a4a`, hybrid_ncc `#d9a3b3`, hybrid_bspline `#2b2b2b`. Голубой и оранжевый не использовать (правило 15).
- **Константы:** `SUCCESS_TOL = 2.0`, `MIN_SUCCESS_RATE = 0.8`, `FEAT_TOL = 0.5`, `DPI = 200`, `COMPARE_BOX = ["none", "feature", "intensity_mi_fast", "hybrid_mi_fast"]`.
- **Проверка:** скрипт печатает `[check]` — максимум |Δ| между медианами `tre_mean` (из `benchmark_results.csv`) и `summary.tre_med`. Ожидаемо ≈ 0; при расхождении — проверять данные перед вставкой.
- **Документ:** `PLOTS.md` — для каждого графика вопрос, что нарисовано, как читать, данные, на что обратить внимание, черновик подписи; также общие соглашения, сводная таблица, проверки перед вставкой, что графики не доказывают, симптомы/причины, файлы.
- **Ограничение:** TRE от `severity` — прокси величины преобразования (3 уровня), не непрерывная развёртка (раздел 10).

### 8.9. Ограничения (`LIMITATIONS` в отчёте) — дополнение

См. раздел 8.6. Для графиков дополнительно: 3 уровня severity и 20 пар на уровень дают малую выборку на регион (9–12); доверительные интервалы не строятся.

---

## 9. Просмотрщик

### 9.1. `viewer_app.py` ✅

**Запуск:** `make view`.

**Боковая панель:**

- **Данные:** текстовое поле каталога (по умолчанию `resources/phantoms`, путь от корня).
- **Пара:** кнопки ◀ Пред. / След. ▶ (`_shift`), `number_input` с `key="pair_idx"`. Ошибка, если пары нет в каталоге.
- **Режим сравнения:** `MODE_SIDE = "Рядом: CT | MR"` / `MODE_OVERLAY = "Наложение"`.
- **3D-модель:**
  - способ: `RENDER_MESH = "Поверхность (меш)"` / `RENDER_POINTS = "Точки (воксели)"`;
  - порог CT и порог MR (0–1, по умолчанию 0.15);
  - `stride` ∈ {1, 2, 4} (по умолчанию 2);
  - непрозрачность (1.0), затенение (0.0 — цвета точно как на снимке);
  - показывать лендмарки (включено).
- **Отсечение по осям:** для Z, Y, X — expander с чекбоксом, радио `KEEP_GREATER` / `KEEP_LESS` и слайдером порога.
- **Срезы 2D:** слайдеры `sl2d_z`, `sl2d_y`, `sl2d_x`.

**Основная область:**

- «3D-модель»: Plotly-сцена, границы фиксированы через `scene_ranges` (объект не «прыгает» при отсечении). `uirevision="keep"`. Статус — число треугольников или точек до и после отсечения.
- «Срезы 2D»: `plot_slices_2d`, `st.pyplot(width="stretch")`.

**Кэш:** `cached_volume` — `st.cache_resource(max_entries=4)`; `cached_surface`, `cached_points` — `st.cache_resource(max_entries=32)`; `cached_meta` — `st.cache_data(max_entries=16)`.

### 9.2. `viewer_tools.py` (без Streamlit) ✅

- **Загрузка:** `list_pair_indices`, `load_volume(base_dir, idx, modality)`, `load_meta(base_dir, idx)`.
- **Поверхность:** `build_isosurface(volume, level, stride)` → `(verts, faces, colors)`. Marching cubes по прореженному объёму, координаты × `stride`. Цвет вершины — `surface_intensity(volume, verts, normals, depth=1.5*stride)`: максимум интенсивности в точках `verts ± depth·n`. Цвет из снимка, а не из порога.
- **Точки:** `voxel_points(volume, level, stride, max_points=80000, seed=0)` → `(pts, vals)`. Случайная выборка при превышении лимита.
- **Отсечение:** `clip_keep_mask(coords, clips)`, `clip_mesh(verts, faces, clips)`. `clips = [(axis, keep_greater, thr), ...]`. Для меша оставляются треугольники, все вершины которых проходят отсечение.
- **Трейсы Plotly:** `mesh_trace` (`intensitymode="vertex"`, освещение: ambient = 1 − 0.5·shading, diffuse = 0.5·shading, specular = 0.1·shading), `points_trace` (размер маркера 2), `landmark_trace` (размер 5), `scene_ranges(shape_zyx)`.
- **Цвета:** `GRAY_SCALE` — чёрный → белый; `LANDMARK_COLOR = "rgb(255, 255, 0)"`; `tint_colorscale("CT")` — чёрный → `rgb(255,0,0)`; `tint_colorscale("MR")` — чёрный → `rgb(0,255,0)`.
- **2D:** `plot_slices_2d(ct, mri, pos_zyx, mode="side"|"overlay", grid_size=16)`. `side` — полутона CT и MR. `overlay` — RGB-наложение (R: CT, G: MR) и шахматная доска CT/MR. Курсор — голубые линии (⚠️ нарушает правило 7, см. раздел 13).

### 9.3. Известные ограничения просмотрщика

- `stride=1` на 256³ даёт миллионы треугольников. Рекомендуется 2 или 4.
- Точки ограничены 80 000 случайных вокселей. Выборка выполняется **до** отсечения, поэтому при отсечении видна лишь часть точек (см. раздел 13).
- Пустая поверхность (порог вне диапазона) выводит предупреждение с диапазоном значений.
- Лендмарки рисуются только если `np.ndim(meta[...]) == 2`. Иначе молча не отображаются (см. раздел 13).
- Открытие `resources/phantoms/easy` и т. д. ❓ не подтверждено после перегенерации.

---

## 10. Эксперименты: статус

| №  | Эксперимент                                                                                                | Статус                                                                                                                                                                                                 |
| -- | ---------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 1  | Общая таблица `none / feature / intensity / hybrid`: TRE, NCC, NMI, время                                  | ⚠️ Данные ✅ (10 пайплайнов, раздел 8.7). Полнота `medium`/`hard` и `hybrid_bspline` — ❓. Графики: fig01, fig03.                                                                                       |
| 2  | TRE от `severity`, 10–20 пар на уровень                                                                     | ⚠️ Данные ✅, график fig02 ✅. Прокси: 3 уровня severity, а не непрерывная величина преобразования (ТЗ). Непрерывная развёртка — см. исследовательские вопросы.                                          |
| 3  | Boxplot TRE по регионам                                                                                     | ⚠️ Графики fig04 (boxplot) и fig05 (heatmap) ✅. Регионы по 9–12 парам. Полнота `hybrid_bspline` по регионам — ❓.                                                                                     |
| 4  | Безэталонная оценка на реальных данных (NCC/NMI, шахматная доска)                                           | ❌ Нужен manifest для `resources/real/`. Шахматная доска реализована (`make_checkerboard`), но не применена к реальным данным.                                                                          |

**Дополнительные графики:** fig06 (разбивка времени по этапам), fig07 (эффект feature-шага), fig08 (E_adj по уровням) — ✅ созданы; в ТЗ не предусмотрены, поддерживают раздел 7.6 и раздел 8.4.

**Исследовательские вопросы (приняты к сведению, не реализованы):**

- **Гибрид:** `hybrid_mi` против `intensity_mi` по TRE и времени; доля `feature_ok`; эффект гейта. Частично есть в `benchmark_feature_effect.csv`; нужна развёртка по параметрам feature.
- **Большие деформации:** развёртка по углу поворота 0, 5, 10, 15, 20, 30, 45° и по силе эластики; порог срыва. Требует генерации новых наборов (раздел 5.3).
- **Ускорение:** развёртка `sampling` 0.05, 0.1, 0.2, 1.0 и `mi_bins` 32, 50; кривая «время–TRE»; замер времени по этапам (частично — fig06).
- **Безэталонная оценка:** корреляция прокси-метрик (NCC/NMI) с TRE на синтетике, затем применение к `resources/real/`.

---

## 11. Ближайшие шаги

1. **Подтвердить полноту прогона:** `grep -c hybrid_bspline report/*.csv`. Проверка по `head` в предыдущем обсуждении дала ложное «отсутствие» (обрезка до 10 строк). По `benchmark_tests.csv` для `easy` прогон полный (n = 20). Статус `medium`, `hard` и файлов `benchmark_summary.csv`, `benchmark_levels.csv`, `benchmark_efficiency.csv`, `benchmark_sanity.csv` — не подтверждён.
2. **Признаки зависания `hybrid_bspline`:** проверить `bspline_mi_stop` (признак `time_limit(60s)`) и `t_bspline_mi` в `benchmark_results.csv`. Если повторяется — `py-spy dump` (раздел 7.6).
3. **Графики:** `make plots`; проверить вывод `[check]` (совпадение медиан `tre_mean` и `summary.tre_med`); вставить PDF в диплом.
4. **Числа в `PLOTS.md`:** раздел «По текущим данным» сверить с `benchmark_summary.csv` и `benchmark_levels.csv` для `medium` и `hard` (в переданных фрагментах их не было).
5. **Кириллица и обрезка подписей** в PDF — визуальная проверка всех 8 фигур.
6. **Порядок координат лендмарков в `meta`:** подтвердить ZYX `(N, 3)`. При XYZ TRE неверен без явной ошибки.
7. **Сигнатура `load_sample`** в `io_utils.py`: подтвердить `load_sample(base_dir, pair_index, load_labels=False)`.
8. **Диагностика NCC:** итоговые параметры аффинной трансформации для одной пары (`easy`, pair 1) через `--dump-pair`. Нужен доступ к `TransformChain._tx`. Уточнить, не правился ли файл вручную.
9. **Чувствительность эвристик:** `SUCCESS_TOL = 2.0`, `MIN_SUCCESS_RATE = 0.8`, `FEAT_TOL = 0.5`, `min_inliers = 10`, `gate_bins = 32`, `gate_stride = 2`. Показать влияние в отчёте.
10. **Исследовательские эксперименты** (раздел 10): гибрид, большие деформации, ускорение, безэталонная оценка.
11. **Manifest-слой** для `resources/real/AbdomenMRCT_XXXX_YYYY.nii.gz` (252 шт.).
12. **Просмотрщик:** проверить открытие `resources/phantoms/easy` и т. д.; устранить голубой курсор в `plot_slices_2d` (раздел 13).
13. **Разделение `registration.py`** на `feature_reg.py`, `intensity_reg.py`, `hybrid_reg.py`, `metrics_reg.py`, `transforms_3d.py` — отложено.
14. **Ускорение feature-шага:** детекция блобов на `ds=2`.
15. **Читаемость `plot_report.py`:** заменить `save(fig := ax.figure, ...)` на `save(ax.figure, "fig03_box_methods")`.

---

## 12. Журнал изменений

- **Генерация (ранее):** лендмарки-фикс (деформация объёма и точек синхронна); портирование всех 4 регионов (`_build_pelvis/head/arm/leg`); `SyntheticVolumeGenerator` получил `regions`, `srng=None`, `volume_size`; пути через `PROJECT_ROOT`.
- **Данные (ранее):** `load_sample` в `io_utils.py`; int16 вместо float16; потоковая генерация для 512³.
- **Просмотрщик (ранее):** `viewer_tools.py` и `viewer_app.py`; цвета из реальных интенсивностей (без однотона); «Рядом» — полутона без перекраски; «Наложение» через `(R+G+B)/3`; лендмарки жёлтые; отсечение по осям; режим «Точки»; `width="stretch"`.
- **Makefile (ранее):** цели `init`, `fetch`, `generate_phantoms`, `view` / `.__VIEWER__.`; служебная `.__FORCE__.`; `fetch` вызывает `src/scripts/fetch_resources.py`.
- **AGENTS.md (ранее):** синхронизирован с кодом (Makefile, `viewer_app.py`, `viewer_tools.py`); добавлены `src/scripts/`, цели Makefile, известные ограничения.
- **Генерация (сессия регистрации):**
  - сиды переведены на `SeedSequence([seed, i, stream])` (STREAM_ANATOMY/CT/MRI); старые пары и CSV несопоставимы;
  - `meta` версии 2 (`meta_version`, `volume_size`, `seed`, `severity`, `region`, лендмарки, `gt_transform_ct_to_mri`);
  - `generate_dataset` получил `shape`, `seed`, `volume_size`, `regions`; `SyntheticVolumeGenerator` — `regions`;
  - `_apply_elastic` возвращает `(warped_volume, warped_points, warped_label)` — TRE больше не считается по неправильным точкам;
  - бенчмарк: `resources/phantoms/{easy,medium,hard}/` по 20 пар, 128³; старый `meta` без `volume_size` и `seed` пересоздан через `make generate_phantoms`.
- **Модули:**
  - `visualization.py`: `make_checkerboard`;
  - `io_utils.py`: добавлен `load_sample` (был импорт без функции);
  - `registration.py`: все пайплайны из раздела 7; `TransformChain`; `RegistrationMethods`; гейт MI (`hybrid_mi_gated`); лимит времени `step_max_s`; `feature_applied` в `info`; `t_<шаг>` тайминги; L-BFGS-B с `maximumNumberOfFunctionEvaluations` для BSpline.
- **`main.py` (сессия регистрации):**
  - этапы preflight, sanity, benchmark, analysis; все пайплайны по умолчанию; sanity с FAIL без остановки;
  - адаптер `to_reg_pair` (`fixed = MRI`, `moving = CT`) — устранена `KeyError 'fixed'`;
  - E/E_adj: опорные значения только среди надёжных методов уровня; ненадёжный → 0; `none` исключён из опорных;
  - ранжирование по уровням (ALL — точность, E_adj, `gain_per_s`);
  - `benchmark_levels.csv`, `benchmark_feature_effect.csv`, раздел «По уровням» в отчёте;
  - тайминги печатаются по всем этапам.
- **Прогон (сессия результатов):** полный прогон 10 пайплайнов × 3 уровня × 20 пар выполнен; результаты записаны в `report/` (раздел 8.7).
- **Графики и документация (сессия PLOTS):**
  - `src/plot_report.py`: 8 фигур (fig01–fig08) в `report/figures/` (PNG 200 dpi и PDF); проверка `[check]`;
  - цель `make plots` в Makefile (после блока `fetch`);
  - `PLOTS.md`: общие соглашения, сводная таблица, описание каждого графика, проверки перед вставкой, ограничения, симптомы/причины, файлы;
  - правило 15 (палитра графиков без голубого и оранжевого);
  - раздел 8.8 (графики), обновлены разделы 3, 4, 7.6, 8.7, 10, 11, 13;
  - исправлены заголовок файла (`# AGENTS.md`) и повреждённый хвост раздела 14.
- **Отклонённые правки (не возвращаться):** `SANITY_REPEAT_MAX_S` и пропуск повтора sanity; `--exclude hybrid_bspline` как постоянное решение; `(R+G+B)/3` в «Рядом».

---

## 13. Открытые вопросы и проверки

- **Цель по умолчанию:** `make` без аргументов выполняет `fetch` (загрузка ресурсов). Если неожиданно — сделать первой целью `init` или `help`.
- **`.__FORCE__.`:** `init` и `fetch` переустанавливают пакеты при каждом запуске. Если мешает — заменить на файловую цель, например `.venv/bin/activate`.
- **`src/scripts/fetch_resources.py`:** содержимое, источник и пути не проверены. Подтвердить, что файлы попадают в `resources/real/`.
- **`__main__` в `generate_dataset.py`:** подтвердить, что вызывает бенчмарк-генерацию (3 уровня × 20 пар, 128³).
- **Лендмарки в `meta/*.npz`:** подтвердить `(N, 3)` как обычные массивы, а не object-массивы. Порядок осей — ZYX (❓).
- **Порядок отсечения и выборки точек:** `voxel_points` выбирает 80 000 точек до отсечения. Вариант: применять отсечение до выборки, чтобы при отсечении показывалось больше точек.
- **Курсор в `plot_slices_2d`:** голубые линии нарушают правило 7 (не использовать голубой). Заменить на допустимый цвет.
- **Реальные данные в просмотрщике:** `list_pair_indices` не понимает `AbdomenMRCT_XXXX_YYYY.nii.gz`. Нужен manifest-слой.
- **Manifest builder:** `build_dataset_manifest(roots)` — сканирует `CT/` и `MR/` для `synthetic` и `real`, сопоставляет пары по индексу, определяет `has_gt` по `meta/XXXX.npz`. ❌ Не реализован.
- **Rigid/affine/BSpline-преобразования:** сейчас в `registration.py`. Вариант переноса в `transforms_3d.py` — отложен.
- **Разделение `registration.py`** на модули из ТЗ — отложено.
- **`.venv` при `generate_phantoms`:** цель не создаёт окружение. Возможная зависимость от `init`.
- **Порог успеха `SUCCESS_TOL = 2.0`** и `MIN_SUCCESS_RATE = 0.8` — произвольны. Показать чувствительность в отчёте и на графиках.
- **`min_inliers=10`** — слишком слабый критерий для feature-шага; пересмотреть после диагностики.
- **Расположение `PLOTS.md`:** корень проекта или `report/` — подтвердить и зафиксировать в разделе 4.
- **Вывод `[check]` в `plot_report.py`:** при расхождении медиан — остановиться и проверить данные перед вставкой графиков.
- **Числа в `PLOTS.md`** («По текущим данным» для `medium`, `hard`) — сверить с CSV (раздел 11, п. 4).

---

## 14. Отвергнутые решения (не предлагать повторно)

**Данные и генерация:**

- Float16 в NIfTI (не поддерживается).
- `.npz` для хранения объёмов пар.
- Плотная сетка `meshgrid` на 512³ (~1.5 GB).
- Интерполяция `order=3` на 512³.
- Список 100+ пар 512³ в памяти (только потоковая генерация).
- Bias field на полном 512³ (используется сетка `shape//16`).
- `save_pairs` после `generate_and_save_benchmark_streaming` (функция возвращает `None`).
- Сиды `seed + i*9973` / `seed + i*31 + k` (совпадения при больших `i`).
- Генерация данных внутри `main.py` (`ensure_dataset`, `run_benchmark` с генерацией).
- Деформация только объёма без лендмарков (TRE становится неверным).

**Просмотрщик:**

- Однотонная 3D-модель и прозрачность 0.35 с срезами.
- Срезы-плоскости в 3D (нужна крутящаяся модель).
- Перекраска КТ/МРТ в голубой/оранжевый.
- Окраска вершин по порогу (однотон): заменено на интенсивность снимка.
- Зелёный/красный по `(R+G+B)/3` в режиме «Рядом» (только для «Наложения»).
- `python src/viewer_app.py` и `streamlit src/viewer_app.py` (без `run`).
- `use_container_width`.

**Графики:**

- Голубой и оранжевый в палитре графиков.
- Построение графиков внутри `main.py` (отдельный шаг `make plots`).

**Регистрация и бенчмарк:**

- OpenCV SIFT/ORB 2D (не применимы к 3D).
- Отдельные модули `feature_reg.py`/`intensity_reg.py`/`hybrid_reg.py`/`metrics_reg.py` как обязательный шаг — отложено, не отвергнуто (см. раздел 13).
- Dataclass `_Session`, `RegistrationOutput`, `Pair` — состояние пары хранится в dict.
- Старые методы `none_registration`, `feature_registration`, `intensity_registration`, `hybrid_registration`, `pipelines()` — удалены; заменены на `pipeline(name)` и `step_*`.
- Накопление строк в CSV (`_merge_results`) — заменено на перезапись `report/`.
- Пропуск повтора sanity для медленных методов (`SANITY_REPEAT_MAX_S`).
- `--exclude hybrid_bspline` как постоянное решение (допустим только временный обход).
- Ранжирование ALL по порогу успешности 0.8 (ни один метод не проходит).
- `none` как эталон времени для E_adj (давало артефакт 0.297).
- `ds` константно 1.0 без даунсемплинга — не оставлять как есть (раздел 7.6).
- Ведущий слэш в путях (`/resources/...`) и `../resources`.