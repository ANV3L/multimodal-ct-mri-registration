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


```markdown
# AGENTS.md

Этот файл описывает структуру проекта, назначение модулей и их текущий статус для любого агента (человека или LLM), который продолжает работу над генератором синтетических фантомов КТ/МРТ и пайплайном регистрации.

Тема диплома: **ТЕМА №11 — Сравнение feature-based и intensity-based методов регистрации мультимодальных медицинских изображений (КТ + МРТ)**.

---

## Общая структура проекта

```
src/
├── modules/
│   ├── synthetic_volumes.py   # генерация геометрии фантомов -> label map + landmarks
│   ├── modality_simulator.py  # label map -> интенсивности КТ/МРТ (текстуры, артефакты)
│   ├── transforms_3d.py       # аффинные + эластичные деформации (affine + elastic warp)
│   ├── io_utils.py            # сохранение/загрузка .nii.gz (int16 интенсивности, uint8 лейблы)
│   ├── visualization.py       # show_* функции для визуальной проверки пар
│   ├── feature_reg.py         # [ПЛАНИРУЕТСЯ] feature-based регистрация (3D blob + RANSAC)
│   ├── intensity_reg.py       # [ПЛАНИРУЕТСЯ] intensity-based регистрация (SimpleITK, Mattes MI)
│   ├── hybrid_reg.py          # [ПЛАНИРУЕТСЯ] гибридный метод (feature init -> intensity refine)
│   └── metrics_reg.py         # [ПЛАНИРУЕТСЯ] TRE / NCC / NMI метрики
├── generate_dataset.py        # orchestrator генерации датасета (готов)
├── main.py                    # [ПЛАНИРУЕТСЯ] orchestrator бенчмарка регистрации
└── report/                    # [ПЛАНИРУЕТСЯ] итоговые таблицы/графики для диплома
```
!!! src является каталогом в файле проекта, но вся логика заключена внутри него
Путь к данным "../resources"
!!!
---

## Модули: назначение и статус

### `modules/synthetic_volumes.py` — ✅ полностью реализован
Отвечает **только за геометрию**: строит бинарные/мультилейбловые 3D-маски анатомических структур и возвращает:
```python
return label, np.array(landmarks, dtype=np.float32)
```
вместо старого `return ct, mri, landmarks`.

Класс: `SyntheticVolumeGenerator`.

Статус методов построения регионов:
- `_build_thorax_phantom` — ✅ портирован полностью (образец для остальных).
- `_build_brain_phantom` — ✅ портирован полностью (образец для остальных).
- `_build_pelvis_phantom` — ❌ **заглушка**, `raise NotImplementedError`. Требуется ручной перенос из старого класса `Data`.
- `_build_head_phantom` — ❌ **заглушка**, то же самое.
- `_build_arm_phantom` — ❌ **заглушка**, то же самое.
- `_build_leg_phantom` — ❌ **заглушка**, то же самое.

**Как портировать оставшиеся методы:** геометрия (координаты эллипсоидов/труб, форма структур) не меняется. Единственное изменение — тело `paint(mask, key)` заменяется на `self._stamp(label, mask, L[key])`, где `L = TISSUE_LABELS`. В конце функция возвращает `label, landmarks`, а не `ct, mri, landmarks`.

Использует общий словарь `TISSUE_LABELS` (единая кодировка ткань → int), вспомогательные `_ellipsoid_mask`, `_tube_mask`, `_stamp`.

```python
TISSUE_LABELS = {
    'air': 0, 'skin': 1, 'fat': 2, 'muscle': 3, 'blood': 4, 'heart': 5,
    'disc': 6, 'cord': 7, 'bone': 8, 'nodule_dense': 9, 'nodule_lucent': 10,
    'brain': 11, 'csf': 12, 'organ': 13, 'white_matter': 14, 'gray_matter': 15,
    'thalamus': 16, 'cerebellum': 17, 'brainstem': 18, 'lung': 19,
}
NUM_LABELS = max(TISSUE_LABELS.values()) + 1
```

---

### `modules/modality_simulator.py` — ✅ реализован
Берёт label map (из `synthetic_volumes.py`) и превращает её в реалистичные интенсивности КТ и МРТ + текстуры/артефакты/шум.

Класс: `ModalitySimulator`, методы `simulate_ct(label_map, rng)`, `simulate_mri(label_map, rng)`.

Конвертация выполняется векторизованно через LUT (`_CT_LUT[label_map]`, `_MRI_LUT[label_map]`) — быстрее, чем старый по-масочный подход.

Содержит словари интенсивностей (значения не менялись при переносе из старого кода):
```python
TISSUE_CT = {...}   # см. полный словарь в истории
TISSUE_MRI = {...}  # см. полный словарь в истории
```

---

### `modules/transforms_3d.py` — ✅ реализован, содержит **критический багфикс**
Отвечает за независимые аффинные + эластичные "расфиксировки" (misalignment) пары КТ/МРТ, имитирующие разные сессии сканирования.

Класс: `MisalignedPairGenerator`, фабрика `MisalignedPairGenerator.from_severity(severity, seed=123, apply_elastic=True)` на основе `SEVERITY_PRESETS`.

```python
SEVERITY_PRESETS = {
    "easy":   dict(max_rotation_deg=3.0,  max_translation_frac=0.015, max_scale_delta=0.02, max_shear=0.01, elastic_alpha=1.0),
    "medium": dict(max_rotation_deg=8.0,  max_translation_frac=0.04,  max_scale_delta=0.04, max_shear=0.03, elastic_alpha=2.5),
    "hard":   dict(max_rotation_deg=15.0, max_translation_frac=0.08,  max_scale_delta=0.08, max_shear=0.06, elastic_alpha=5.0),
}
```

**БАГ (был исправлен в этом модуле):** `_apply_elastic` применялся к объёму `ct_out`/`mri_out` после аффинного преобразования лендмарков, но сами лендмарки эластичную деформацию не проходили — рассинхронизация вокселей и координат, ломающая TRE при `apply_elastic=True` (дефолт).

**Исправление:** `_apply_elastic` теперь возвращает `(warped_volume, warped_points, warped_label)`:
```python
disp   = ...                      # displacement field [3, D, H, W]
coords = disp + grid               # координаты сэмплирования для map_coordinates(volume)
# для точек:
warped_point ≈ original_point - disp_sampled_at_point
# disp_sampled_at_point = map_coordinates(disp[axis], pts.T, order=1, mode='nearest')
```
Любые будущие правки `transforms_3d.py` обязаны сохранять эту синхронизацию displacement field между объёмом и точками.

`misalign_single` дополнительно умеет варпить `label_ct`/`label_mri` (nearest-neighbor, `order=0`) тем же полем — нужно для Dice-метрики без ground truth.

**Важная оговорка:** при `apply_elastic=True` истинное преобразование CT→MRI перестаёт быть чистой матрицей. `gt_transform_ct_to_mri` (`mri_m4 @ inv(ct_m4)`) — лишь аффинная аппроксимация. Для точного TRE при эластичной деформации нужно считать TRE напрямую по `ct_landmarks` vs `mri_landmarks` (теперь корректно синхронизированным), а не по матрице.

---

### `modules/io_utils.py` — ✅ реализован
Сохранение/загрузка `.nii.gz`. Формат хранения — **int16** (2 байта/воксель), т.к. `float16` не поддерживается NIfTI-1/nibabel (`HeaderDataError`).

```python
INT16_SCALE = 10000.0

def save_intensity_nifti(volume_zyx, file_path, affine=None): ...
    # [0,1] -> int16 [0,10000], транспонирование ZYX -> XYZ

def save_label_nifti(label_zyx, file_path, affine=None): ...
    # uint8, транспонирование ZYX -> XYZ

def load_intensity_nifti(file_path): ...
    # XYZ -> ZYX, деление на INT16_SCALE -> float32 [0,1]

def load_label_nifti(file_path): ...
    # XYZ -> ZYX -> uint8
```

---

### `modules/visualization.py` — ⚠️ не перенесён физически в файл
Логика существует (`show_misaligned_pair`, `show_misaligned_pair_overlay`, `show_misaligned_pair_3d`) из старого монолитного кода, но ещё **не вынесена** в `modules/visualization.py`. Нужно перенести без изменений логики.

---

### `generate_dataset.py` — ✅ реализован (orchestrator генерации)
```python
def generate_dataset(num_samples=252, volume_size=256,
                      base_dir="../resources/phantoms",
                      severity="medium", seed=42, save_labels=True):
    # создаёт CT/, MR/, labels_CT/, labels_MR/, meta/
    # на каждый сэмпл:
    #   geo_gen.generate_one(region, srng)              -> label_map, landmarks
    #   modality.simulate_ct/simulate_mri(label_map, rng) -> ct_base, mri_base
    #   transformer.misalign_single(ct_base, mri_base, landmarks, rng_ct, rng_mri,
    #                                label_ct=label_map, label_mri=label_map)
    #   save_intensity_nifti + save_label_nifti + meta .npz (region, landmarks, gt matrix, severity)

if __name__ == "__main__":
    generate_dataset(num_samples=252, volume_size=256, severity="medium")
```

---

### Модули регистрации — ❌ ещё не написаны (только архитектурный план)

#### `modules/feature_reg.py` (план)
3D детектор ключевых точек + дескрипторы + RANSAC:
- `detect_3d_keypoints` — `skimage.feature.blob_log` на даунсэмпленном объёме (~128³).
- `extract_local_descriptor` — локальная гистограмма градиентов (16 бинов).
- `match_keypoints` — nearest-neighbor + ratio test через `scipy.spatial.cKDTree`.
- `kabsch_rigid_fit` — жёсткая подгонка (Kabsch).
- `ransac_rigid_fit` — кастомный RANSAC (`n_iter=2000`, `inlier_thresh=5.0`, `min_inliers=10`).
- `feature_based_registration` — связывает всё вместе.

#### `modules/intensity_reg.py` (план)
SimpleITK `ImageRegistrationMethod`:
- Mattes MI (`numberOfHistogramBins=50`), `MetricSamplingStrategy=RANDOM`, `SamplingPercentage=0.2`.
- `OptimizerAsRegularStepGradientDescent`.
- Мультиразрешение: `shrink_factors=(4,2,1)`, `smoothing_sigmas=(2,1,0)`.
- `intensity_based_registration(fixed, moving, initial_transform, transform_type="rigid"/"affine", ...)`.
- `bspline_deformable_refine(...)` — `BSplineTransformInitializer` + LBFGSB, для деформируемой доводки.

#### `modules/hybrid_reg.py` (план)
Feature-based грубая инициализация → intensity-based rigid refine → intensity-based affine refine → опционально BSpline deformable refine.
- `numpy_rigid_to_sitk_transform`, `hybrid_registration`.

#### `modules/metrics_reg.py` (план)
- `compute_tre(moving_landmarks_zyx, fixed_landmarks_zyx, transform, image_for_physical_conversion)`
- `compute_ncc(vol1, vol2, mask=None)`
- `compute_nmi(vol1, vol2, bins=32, mask=None)`

#### `main.py` (план)
```python
def run_benchmark(manifest, methods=("none","feature","intensity","hybrid")):
    # загрузка ct/mri через SimpleITK
    # прогон каждого метода, ресэмпл moving на сетку fixed
    # NCC/NMI — всегда; TRE — только если есть meta (has_gt)
    # аппенд в DataFrame -> report/benchmark_results.csv
```

Также нужен **dataset manifest builder** для 252 реальных `.nii.gz` файлов — `build_dataset_manifest(roots: dict)`, сканирует `CT/`/`MR/` по источнику (`synthetic` / `real`), сопоставляет по числовому индексу в имени файла, помечает `has_gt` по наличию `meta/{idx}.npz`.

---

## Ограничения и инженерные решения (обязательны к сохранению)

- **16 GB RAM**, объёмы до 512³, до 252 сэмплов → потоковая генерация: один сэмпл за раз, сохранение на диск, `del` + `gc.collect()` перед следующим.
- `np.meshgrid(..., sparse=True)` вместо dense (экономия ~1.5 ГБ на 512³).
- Bias-field и elastic displacement считаются на **грубой сетке** (`shape // 16` для bias, `ds=8` для elastic при `min(shape) >= 128`, иначе `ds=2`), затем апсемплятся через `scipy.ndimage.zoom(order=1)`.
- Интерполяция только `order=1` (трилинейная) — `order=3` слишком медленный/затратный на 512³.
- Финальный формат хранения — **`.nii.gz`**, НЕ `.npz`. Интенсивности — int16 со шкалой `[0,1] -> [0,10000]` (`INT16_SCALE=10000.0`), лейблы — uint8.
- КТ и МРТ **всегда получают независимые случайные трансформации** (`rng_ct` ≠ `rng_mri`), никогда не равны — жёсткое требование ТЗ (имитация разных сессий сканирования).
- `volume_size` — одно целое число → кубический объём `(N, N, N)`.

---

## Что нужно сделать дальше (приоритет)

1. **[БЛОКЕР]** Вручную перенести `_build_pelvis_phantom`, `_build_head_phantom`, `_build_arm_phantom`, `_build_leg_phantom` в `SyntheticVolumeGenerator` (см. инструкцию выше) — без этого `generate_dataset()` не сможет генерировать эти 4 региона.
2. Прогнать `generate_dataset()` с `severity="medium"` для основного датасета из 252 пар.
3. Отдельно сгенерировать 10–20 сэмплов с `severity in ["easy","medium","hard"]` для графика "точность vs величина деформации".
4. Использовать `labels_CT`/`labels_MR` для Dice-метрики (безэталонная оценка регистрации).
5. Написать `feature_reg.py`, `intensity_reg.py`, `hybrid_reg.py`, `metrics_reg.py`, `main.py`, manifest builder для реальных данных — по планам выше.
6. Перенести `visualization.py` из notebook-кода в отдельный модуль.

## Как проверять корректность фикса эластичной деформации

```python
idx = 3
lm = sample['ct_landmarks'][idx].astype(int)
z, y, x = lm
intensity_at_landmark = sample['ct'][z, y, x]
print(intensity_at_landmark)
assert intensity_at_landmark > 0.05, "Landmark указывает в фон — деформация не учтена!"
```
```