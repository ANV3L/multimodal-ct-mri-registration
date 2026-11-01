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

Инструкция для ИИ-агента и разработчика проекта. Документ обновляется при каждом значимом изменении. При расхождении с кодом приоритет у пользовательских правок, зафиксированных в журнале (раздел 10).

---

## 1. Проект и жёсткие правила

**Тема диплома «ТЕМА №11»:** сравнение feature-based (SIFT/ORB + RANSAC), intensity-based (Mutual Information, NCC) и гибридного методов регистрации КТ и МРТ на синтетических мультимодальных 3D-объёмах с известным ground truth.

**Жёсткие правила (не нарушать):**

1. **Память 16 GB RAM.** 512³ — только потоковая генерация: один сэмпл за раз, сохранение, `del` + `gc.collect()`. Для сеток — `meshgrid(..., sparse=True)`.
2. **Формат хранения пар — только `.nii.gz`, int16, `INT16_SCALE = 10000.0`.** Float16 запрещён (NIfTI-1 не поддерживает). `.npz` используется только для метаданных и лендмарков (`meta/XXXX.npz`), но не для объёмов.
3. **Пути — от корня проекта через `resources/...`.** Запрещены `../resources` и ведущий `/resources` (ведущий слэш давал `PermissionError`).
4. **КТ и МРТ трансформируются независимо:** `rng_ct` ≠ `rng_mri`. Это требование к бенчмарку, а не оптимизация.
5. **Лендмарки и объём деформируются синхронно.** Нельзя деформировать только объём: TRE становится неверным.
6. **Запуск только через Makefile или `.venv/bin/...` из корня проекта.** `python src/viewer_app.py` запрещён (даёт «голый» режим и предупреждения `missing ScriptRunContext`). `streamlit src/...` без `run` запрещён (`No such command`).
7. **Просмотрщик — цвета:**
   - режим «Рядом»: без перекраски, полутоновая шкала снимка, цвет каждого вокселя/вершины = его интенсивность;
   - режим «Наложение»: CT — красный, MR — зелёный, перевод через `(R+G+B)/3`;
   - лендмарки — жёлтые (единственный служебный цвет);
   - не использовать голубой/оранжевый и другие «дополнительные» схемы; не делать однотонную модель.
8. **Streamlit:** `use_container_width` устарел (будет удалён после 2025-12-31). Использовать `width="stretch"` для `st.plotly_chart` и `st.pyplot`.
9. **Структура:** весь код в `src/`. В корне проекта: `Makefile`, `configs/`, `.venv/`, `resources/`, `report/`, `src/`.
10. **Не переименовывать файлы и не менять публичные сигнатуры без согласования с пользователем.**

---

## 2. Окружение и команды

### 2.1. Makefile (актуальный)

| Команда | Что делает |
|---|---|
| `make` | Выполняет первую нефиктивную цель — `fetch` (см. ниже). То есть `make` = `init` + загрузка ресурсов. |
| `make init` / `make init` (цель `init`) | Создаёт `.venv` (`python3 -m venv .venv`), обновляет pip, ставит `configs/requirements.txt`. |
| `make fetch` | Выполняет `init`, затем `.venv/bin/python src/scripts/fetch_resources.py`. |
| `make generate_phantoms` | `.venv/bin/python src/generate_dataset.py`. Требует уже созданного `.venv`. |
| `make view` / `make .__VIEWER__.` | `.venv/bin/streamlit run src/viewer_app.py`. Адрес: http://localhost:8501 |

**Служебные цели:**
- `.__FORCE__.` — цель без рецепта. Все цели, которые от неё зависят, выполняются при каждом вызове. Поэтому `init` и `fetch` переустанавливают пакеты при каждом запуске (см. раздел 11).
- `.__INITIALIZATION__.`, `.__FETCH_RESOURCES__.`, `.__GENERATE_PHANTOMS__.`, `.__VIEWER__.` — внутренние цели с точкой в начале имени; вызывать напрямую не нужно.

**Важно:** `make generate_phantoms` не создаёт `.venv`. Если `.venv` отсутствует, команда упадёт. Сначала выполнить `make init`.

**Предупреждение `make: Warning: File 'Makefile' has modification time ... in the future`** — расхождение часов WSL и Windows. Игнорировать.

**Для доступа с Windows (WSL):** `.venv/bin/streamlit run src/viewer_app.py --server.address 0.0.0.0` (при необходимости).

### 2.2. Зависимости (`configs/requirements.txt`)

`streamlit>=1.35.0`, `plotly>=5.20.0`, `matplotlib>=3.8.0`, `scikit-image`, `nibabel>=5.1.0`, `numpy`, `scipy`, `pandas`, `SimpleITK>=2.0.0`, `gdown`, `requests`.

---

## 3. Структура проекта

```
<корень>/
├── Makefile
├── configs/
│   └── requirements.txt
├── resources/
│   ├── phantoms/                  # генерация (раздел 4)
│   │   ├── CT/      XXXX.nii.gz
│   │   ├── MR/      XXXX.nii.gz
│   │   ├── labels_CT/  XXXX.nii.gz   (если save_labels=True)
│   │   ├── labels_MR/  XXXX.nii.gz
│   │   └── meta/    XXXX.npz
│   └── real/                      # 252 реальных пары, источник — fetch_resources.py
├── report/
│   └── figures/                   # графики для диплома
└── src/
    ├── scripts/
    │   └── fetch_resources.py     # ❓ загрузка ресурсов; содержимое не проверено
    ├── modules/
    │   ├── synthetic_volumes.py   # ✅ SyntheticVolumeGenerator
    │   ├── modality_simulator.py  # ✅ КТ/МРТ-модальности
    │   ├── transforms_3d.py       # ✅ misalignment + эластичные (rigid/affine/BSpline — открыто, см. 11)
    │   ├── io_utils.py            # ✅ NIfTI I/O, load_sample
    │   ├── visualization.py       # ⚠️ только make_checkerboard
    │   ├── viewer_tools.py        # ✅ утилиты просмотрщика (без Streamlit)
    │   ├── feature_reg.py         # ❌ не написан
    │   ├── intensity_reg.py       # ❌ не написан
    │   ├── hybrid_reg.py          # ❌ не написан
    │   └── metrics_reg.py         # ❌ не написан
    ├── generate_dataset.py        # ✅ (в __main__ стоят тестовые 3 пары, 128³)
    ├── viewer_app.py              # ✅ Streamlit-приложение
    ├── preview_sample.py          # ⬜ опционально (PNG-превью)
    └── main.py                    # ❌ не написан
```

**Отклонения от ТЗ (зафиксированы):**
- `data/synthetic/` заменено на `resources/phantoms/` (решение пользователя).
- `src/scripts/` добавлен для скриптов загрузки ресурсов (в ТЗ не предусмотрен).

---

## 4. Генерация синтетики

### 4.1. `generate_dataset.py`

- `PROJECT_ROOT = Path(__file__).resolve().parent.parent`
- `DEFAULT_BASE_DIR = PROJECT_ROOT / "resources" / "phantoms"`
- Сигнатура: `generate_dataset(num_samples=252, volume_size=256, base_dir=DEFAULT_BASE_DIR, severity="medium", seed=42, save_labels=True)`
- **Сиды:**
  - сэмпл: `srng = seed + i * 9973`;
  - модальности и трансформации: `seed + i * 31 + k`, где `k = 1..4`.
- **Регион:** `geo_gen.regions[i % len(regions)]`.
- **Режим:** потоковый. Каждая пара генерируется, сохраняется и освобождается до перехода к следующей.
- **Ключи `meta/XXXX.npz`:** `region`, `severity`, `landmarks_gt`, `ct_landmarks`, `mri_landmarks`, `ct_affine`, `mri_affine`, `gt_transform_ct_to_mri`.
- **Текущий `__main__`:** `num_samples=3, volume_size=128` — тестовый вариант. Полный запуск — шаг 1 раздела 9.

### 4.2. `SyntheticVolumeGenerator` (`synthetic_volumes.py`)

- `REGIONS = ('thorax', 'pelvis', 'head', 'arm', 'leg', 'brain')`, атрибут `regions`.
- `__init__(self, shape=(256,256,256), regions=None, seed=42, volume_size=None)`. `volume_size` (int) → куб. Поддерживаются 256 и 512.
- `generate_one(region, srng=None)` → `(label, landmarks)`. При `srng=None` используется `self.rng`.
- Внутренние: `_ellipsoid_mask`, `_tube_mask`, `_stamp`.
- `TISSUE_LABELS` — 20 тканей (air=0 … lung=19), `NUM_LABELS = 20`.
- Все шесть регионов портированы полностью (заглушек `NotImplementedError` нет).

### 4.3. Трансформации (`transforms_3d.py`)

**`SEVERITY_PRESETS`:**

| severity | поворот | сдвиг | масштаб | сдвиг (shear) | эластика |
|---|---|---|---|---|---|
| easy | 3° | 0.015 | 0.02 | 0.01 | 1.0 |
| medium | 8° | 0.04 | 0.04 | 0.03 | 2.5 |
| hard | 15° | 0.08 | 0.08 | 0.06 | 5.0 |

- `MisalignedPairGenerator.from_severity(severity, seed=123, apply_elastic=True)`.
- `misalign_single(ct, mri, landmarks, rng_ct, rng_mri, label_ct=None, label_mri=None)` → словарь: `ct`, `mri`, `ct_landmarks`, `mri_landmarks`, `ct_affine`, `mri_affine`, `gt_transform_ct_to_mri` (+ метки, если переданы).
- **Эластичная деформация:** `_apply_elastic` возвращает `(warped_volume, warped_points, warped_label)`. Смещения `disp[3, D, H, W]`, `coords = disp + grid`. Для точек: `warped_point ≈ original_point − map_coordinates(disp[axis], pts.T, order=1, mode='nearest')`. Инвариант: смещение для объёма и точек одно и то же.
- **Оговорка:** при включённой эластике `gt_transform_ct_to_mri` — только аффинная аппроксимация. Точная оценка — по лендмаркам (TRE).

### 4.4. Производительность

- Интерполяция: `order=1` (для 512³ `order=3` слишком медленный).
- Bias field: грубая сетка `shape // 16` + `zoom(order=1)`.
- Эластика: сетка `ds=8` при `min(shape) >= 128`, иначе `ds=2`.

---

## 5. Данные и форматы

- **Индекс пары:** четыре цифры (`0000`, `0004`, …). Пара = одинаковый индекс в `CT/` и `MR/`.
- **`io_utils.py`:**
  - `INT16_SCALE = 10000.0`;
  - `save_intensity_nifti` — запись ZYX → XYZ, int16;
  - `load_intensity_nifti` — чтение XYZ → ZYX, `/ INT16_SCALE`, float32;
  - `save_label_nifti`, `load_label_nifti`;
  - `load_sample(base_dir, pair_index, load_labels=True)`.
- **Порядок осей везде в коде (Z, Y, X)**, если не указано иное.
- **Наличие GT:** определяется по наличию `meta/XXXX.npz`.
- **Реальные данные (`resources/real/`):** 252 пары. Имена вида `AbdomenMRCT_0001_0000.nii.gz`, то есть **не** `XXXX.nii.gz`. Текущий `list_pair_indices` (просмотрщик) ожидает формат `XXXX.nii.gz`, поэтому реальные данные через просмотрщик пока не открываются. Manifest builder должен учитывать этот формат имён.

---

## 6. Просмотрщик

### 6.1. `viewer_app.py`

**Запуск:** `make view`.

**Боковая панель:**
- **Данные:** текстовое поле каталога (по умолчанию `resources/phantoms`, путь от корня проекта).
- **Пара:** кнопки ◀ Пред. / След. ▶ (`_shift`), `number_input` с `key="pair_idx"`. Ошибка, если пары нет в каталоге.
- **Режим сравнения:** `MODE_SIDE = "Рядом: CT | MR"` / `MODE_OVERLAY = "Наложение"`.
- **3D-модель:**
  - способ отображения: `RENDER_MESH = "Поверхность (меш)"` / `RENDER_POINTS = "Точки (воксели)"`;
  - порог CT и порог MR (0–1, по умолчанию 0.15);
  - детализация `stride` ∈ {1, 2, 4} (по умолчанию 2);
  - непрозрачность (1.0);
  - затенение (0.0 — цвета точно как на снимке);
  - показывать лендмарки (включено).
- **Отсечение по осям:** для Z, Y, X отдельный expander с чекбоксом, радио `KEEP_GREATER` / `KEEP_LESS` и слайдером порога.
- **Срезы 2D:** слайдеры `sl2d_z`, `sl2d_y`, `sl2d_x`.

**Основная область:**
- Вкладка «3D-модель»: Plotly-сцена, границы фиксированы через `scene_ranges` (объект не «прыгает» при отсечении). `uirevision="keep"`. Под сценой — статус (число треугольников или точек до и после отсечения).
- Вкладка «Срезы 2D»: `plot_slices_2d`, `st.pyplot(width="stretch")`.

**Кэш:**
- `cached_volume` — `st.cache_resource(max_entries=4)`;
- `cached_surface`, `cached_points` — `st.cache_resource(max_entries=32)`;
- `cached_meta` — `st.cache_data(max_entries=16)`.

### 6.2. `viewer_tools.py` (без Streamlit)

- **Загрузка:** `list_pair_indices`, `load_volume(base_dir, idx, modality)`, `load_meta(base_dir, idx)`.
- **Поверхность:** `build_isosurface(volume, level, stride)` → `(verts, faces, colors)`. Marching cubes по прореженному объёму, координаты умножаются на `stride`. Цвет вершины — `surface_intensity(volume, verts, normals, depth=1.5*stride)`: максимум интенсивности в точках `verts ± depth·n`. Цвет берётся из снимка, а не из порога.
- **Точки:** `voxel_points(volume, level, stride, max_points=80000, seed=0)` → `(pts, vals)`. Случайная выборка при превышении лимита.
- **Отсечение:** `clip_keep_mask(coords, clips)`, `clip_mesh(verts, faces, clips)`. `clips = [(axis, keep_greater, thr), ...]`. Для меша оставляются треугольники, у которых все вершины проходят отсечение.
- **Трейсы Plotly:** `mesh_trace` (`intensitymode="vertex"`, освещение: ambient = 1 − 0.5·shading, diffuse = 0.5·shading, specular = 0.1·shading), `points_trace` (размер маркера 2), `landmark_trace` (размер 5), `scene_ranges(shape_zyx)`.
- **Цвета:**
  - `GRAY_SCALE` — чёрный → белый;
  - `LANDMARK_COLOR = "rgb(255, 255, 0)"`;
  - `tint_colorscale("CT")` — чёрный → `rgb(255,0,0)`; `tint_colorscale("MR")` — чёрный → `rgb(0,255,0)`.
- **2D:** `plot_slices_2d(ct, mri, pos_zyx, mode="side"|"overlay", grid_size=16)`. В `side` — полутона CT и MR. В `overlay` — RGB-наложение (R: CT, G: MR) и шахматная доска CT/MR. Курсор — голубые линии (только для навигации в 2D).

### 6.3. Известные ограничения просмотрщика

- `stride=1` на 256³ даёт миллионы треугольников — рекомендуется 2 или 4.
- Точки ограничены 80 000 случайных вокселей. Выборка выполняется **до** отсечения, поэтому при отсечении видна лишь часть точек (см. раздел 11).
- Пустая поверхность (порог вне диапазона значений) выводит предупреждение с диапазоном значений.
- Лендмарки рисуются только если `meta[...]` — 2D-массив (`np.ndim == 2`). Иначе они молча не отображаются (см. раздел 11).

---

## 7. Регистрация (план, не реализовано)

- **`feature_reg.py`:**
  - `detect_3d_keypoints` — `skimage.feature.blob_log`, работа на ~128³;
  - `extract_local_descriptor` — 16-бинная градиентная гистограмма;
  - `match_keypoints` — `scipy.spatial.cKDTree` + ratio test;
  - `kabsch_rigid_fit`;
  - `ransac_rigid_fit(n_iter=2000, inlier_thresh=5.0, min_inliers=10)`;
  - `feature_based_registration`.
  - Гипотеза для эксперимента: градиентный дескриптор плохо работает на мультимодальных данных. Это результат, который нужно измерить, а не предположение.
- **`intensity_reg.py`:** SimpleITK `ImageRegistrationMethod`, Mattes MI (`numberOfHistogramBins=50`, `RANDOM`, `SamplingPercentage=0.2`), `RegularStepGradientDescent`, пирамида `shrink_factors=(4,2,1)`, `smoothing_sigmas=(2,1,0)`. Функции: `intensity_based_registration(fixed, moving, initial_transform, transform_type)`, `bspline_deformable_refine` (BSpline + LBFGSB).
- **`hybrid_reg.py`:** feature rigid → intensity rigid → intensity affine → опционально BSpline. Функции: `numpy_rigid_to_sitk_transform`, `hybrid_registration`.
- **`metrics_reg.py`:** `compute_tre(moving_lm_zyx, fixed_lm_zyx, transform, image_for_physical_conversion)`, `compute_ncc(vol1, vol2, mask=None)`, `compute_nmi(vol1, vol2, bins=32, mask=None)`, Dice по меткам.
- **`main.py`:** `run_benchmark(manifest, methods=("none","feature","intensity","hybrid"))`. NCC и NMI считаются всегда, TRE — при наличии GT. Результат: `report/benchmark_results.csv`.
- **Manifest:** `build_dataset_manifest(roots)` сканирует `CT/` и `MR/` для источников `synthetic` и `real`, сопоставляет пары по индексу, определяет `has_gt` по `meta/XXXX.npz`.

---

## 8. Эксперименты (порядок)

1. Общая таблица `none / feature / intensity / hybrid`: TRE, NCC, NMI, время.
2. TRE в зависимости от `severity` (`SEVERITY_PRESETS`), 10–20 пар на уровень.
3. Boxplot TRE по регионам.
4. Безэталонная оценка на реальных данных: NCC/NMI и шахматная доска.

Графики — в `report/figures/`.

---

## 9. Ближайшие шаги

1. Запустить `generate_dataset(num_samples=252, volume_size=256, severity="medium")` (через `__main__` или вызовом напрямую). Открыть 2–3 пары в просмотрщике. Проверить, что лендмарки попадают в ткань.
2. Сгенерировать 10–20 пар для каждого из `["easy", "medium", "hard"]` для графика «точность vs величина деформации».
3. Написать `metrics_reg.py` (TRE, NCC, NMI, Dice). Проверить на идеальном случае без деформации: TRE должен быть 0.
4. Написать `feature_reg.py`, затем `intensity_reg.py`, затем `hybrid_reg.py`. Каждый прогнать на синтетике с известным GT.
5. Написать `main.py` и manifest builder для 252 реальных файлов.
6. Решить, где разместить rigid/affine/BSpline-преобразования (см. раздел 11).
7. Дополнить `visualization.py` графиками для диплома (TRE vs severity, boxplot по регионам) в `report/figures/`.

---

## 10. Журнал изменений

- **Генерация:** лендмарки-фикс (деформация объёма и точек синхронна); портирование всех 4 регионов (`_build_pelvis/head/arm/leg`); `SyntheticVolumeGenerator` получил `regions`, `srng=None`, `volume_size`; пути через `PROJECT_ROOT`.
- **Данные:** `load_sample` в `io_utils.py`; int16 вместо float16; потоковая генерация для 512³.
- **Просмотрщик:** `viewer_tools.py` и `viewer_app.py`; цвета из реальных интенсивностей (без однотона); режим «Рядом» — полутона без перекраски; «Наложение» через `(R+G+B)/3`; лендмарки жёлтые; отсечение по осям; режим «Точки»; `width="stretch"`.
- **Makefile:** цели `init`, `fetch`, `generate_phantoms`, `view` / `.__VIEWER__.`; служебная цель `.__FORCE__.`; `fetch` вызывает `src/scripts/fetch_resources.py`.
- **AGENTS.md:** синхронизирован с кодом пользователя (Makefile, `viewer_app.py`, `viewer_tools.py`). Добавлены `src/scripts/`, описание целей Makefile и известные ограничения.

---

## 11. Открытые вопросы и проверки

- **Цель по умолчанию:** `make` без аргументов выполняет `fetch`, то есть скачивает ресурсы. Если это неожиданно, можно сделать первой целью `init` или `help`.
- **`.__FORCE__.`:** `init` и `fetch` переустанавливают пакеты при каждом запуске. Если это мешает, заменить на файловую цель, например `.venv/bin/activate`.
- **`src/scripts/fetch_resources.py`:** содержимое, источник и пути не проверены. Нужно подтвердить, что он кладёт файлы в `resources/real/`, а не в другое место.
- **`__main__` в `generate_dataset.py`:** сейчас 3 пары и 128³. Перед полным запуском вернуть 252 и 256.
- **Лендмарки в `meta/*.npz`:** подтвердить, что `ct_landmarks` и `mri_landmarks` сохраняются как 2D-массивы (N, 3), а не как object-массивы. Иначе просмотрщик их не рисует.
- **Порядок отсечения и выборки точек:** сейчас `voxel_points` выбирает 80 000 точек до отсечения. Вариант: применять отсечение до выборки, чтобы при отсечении показывалось больше точек.
- **Реальные данные в просмотрщике:** `list_pair_indices` не понимает имена `AbdomenMRCT_XXXX_YYYY.nii.gz`. Нужна отдельная логика либо manifest-слой.
- **Rigid/affine/BSpline-преобразования:** где разместить — в `transforms_3d.py` (сейчас там только misalignment) или в отдельном модуле.
- **`.venv` при `generate_phantoms`:** цель не создаёт окружение. Если `.venv` нет, команда падает. Возможная зависимость от `init`.

---

## 12. Отвергнутые решения (не предлагать повторно)

- Float16 в NIfTI (не поддерживается).
- `.npz` для хранения объёмов пар.
- Плотная сетка `meshgrid` на 512³ (~1.5 GB).
- Интерполяция `order=3` на 512³.
- Список 100+ пар 512³ в памяти (только потоковая генерация).
- Однотонная 3D-модель и прозрачность 0.35 с срезами.
- Срезы-плоскости в 3D (нужна крутящаяся модель).
- Перекраска КТ/МРТ в голубой/оранжевый.
- Окраска вершин по порогу (однотон): заменено на интенсивность снимка.
- Зелёный/красный по `(R+G+B)/3` в режиме «Рядом» (только для «Наложения»).
- `python src/viewer_app.py` и `streamlit src/viewer_app.py` (без `run`).
- Ведущий слэш в путях (`/resources/...`) и `../resources`.
- Вызов `save_pairs` после `generate_and_save_benchmark_streaming` (функция возвращает `None`).