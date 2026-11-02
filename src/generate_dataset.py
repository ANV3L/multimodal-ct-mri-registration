"""Генерация синтетических мультимодальных пар КТ/МРТ.

Запуск из корня проекта:
    make generate_phantoms

Результат:
    resources/phantoms/{easy,medium,hard}/{CT,MR,meta}/  (+ labels_CT, labels_MR при save_labels)
"""
import gc
import shutil
from pathlib import Path

import numpy as np

from modules.synthetic_volumes import SyntheticVolumeGenerator
from modules.modality_simulator import ModalitySimulator
from modules.transforms_3d import MisalignedPairGenerator
from modules.io_utils import save_intensity_nifti, save_label_nifti


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PHANTOMS_ROOT = PROJECT_ROOT / "resources" / "phantoms"

META_VERSION = 2
STREAM_ANATOMY, STREAM_CT, STREAM_MRI = 0, 1, 2

BENCH_LEVELS = ("easy", "medium", "hard")
BENCH_N = 20
BENCH_SIZE = 128
BENCH_SEED = 42

DATA_SUBDIRS = ("CT", "MR", "meta", "labels_CT", "labels_MR")


def _rng(seed, index, stream):
    """Независимый генератор для (пара, поток). Не пересекается между парами."""
    return np.random.default_rng(np.random.SeedSequence([seed, index, stream]))


def _resolve(base_dir):
    """Относительные пути считаются от корня проекта, а не от текущей папки."""
    p = Path(base_dir)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


def _prepare_dirs(base, overwrite):
    """Создаёт подкаталоги. При overwrite удаляет только данные, не сам base."""
    if overwrite:
        for name in DATA_SUBDIRS:
            d = base / name
            if d.exists():
                shutil.rmtree(d)
    elif (base / "meta").is_dir() and any((base / "meta").iterdir()):
        raise FileExistsError(
            f"В {base} уже есть данные. Используйте overwrite=True "
            f"или make generate_phantoms."
        )
    for name in DATA_SUBDIRS:
        (base / name).mkdir(parents=True, exist_ok=True)


def generate_dataset(num_samples=252, volume_size=256,
                     base_dir=PHANTOMS_ROOT, severity="medium",
                     seed=42, save_labels=True, overwrite=False):
    base = _resolve(base_dir)
    _prepare_dirs(base, overwrite)

    ct_dir = base / "CT"
    mr_dir = base / "MR"
    meta_dir = base / "meta"
    label_ct_dir = base / "labels_CT"
    label_mr_dir = base / "labels_MR"

    shape = (volume_size, volume_size, volume_size)
    geo_gen = SyntheticVolumeGenerator(shape=shape, seed=seed)
    modality = ModalitySimulator()
    transformer = MisalignedPairGenerator.from_severity(severity, seed=seed + 777)

    for i in range(num_samples):
        name = f"{i:04d}"
        region = geo_gen.regions[i % len(geo_gen.regions)]

        rng_anat = _rng(seed, i, STREAM_ANATOMY)
        rng_ct = _rng(seed, i, STREAM_CT)
        rng_mri = _rng(seed, i, STREAM_MRI)

        label_map, landmarks = geo_gen.generate_one(region, rng_anat)
        ct_base = modality.simulate_ct(label_map, rng_ct)
        mri_base = modality.simulate_mri(label_map, rng_mri)

        sample = transformer.misalign_single(
            ct_base, mri_base, landmarks, rng_ct, rng_mri,
            label_ct=label_map if save_labels else None,
            label_mri=label_map if save_labels else None,
        )

        save_intensity_nifti(sample["ct"], ct_dir / f"{name}.nii.gz")
        save_intensity_nifti(sample["mri"], mr_dir / f"{name}.nii.gz")
        if save_labels:
            save_label_nifti(sample["ct_label"], label_ct_dir / f"{name}.nii.gz")
            save_label_nifti(sample["mri_label"], label_mr_dir / f"{name}.nii.gz")

        np.savez_compressed(
            meta_dir / f"{name}.npz",
            meta_version=np.int64(META_VERSION),
            volume_size=np.int64(volume_size),
            seed=np.int64(seed),
            severity=np.str_(severity),
            region=np.str_(region),
            ct_landmarks=np.asarray(sample["ct_landmarks"], dtype=np.float64),
            mri_landmarks=np.asarray(sample["mri_landmarks"], dtype=np.float64),
            gt_transform_ct_to_mri=np.asarray(sample["gt_transform_ct_to_mri"], dtype=np.float64),
        )

        del label_map, ct_base, mri_base, sample
        gc.collect()
        print(f"✓ [{i + 1}/{num_samples}] {region} ({severity}, {volume_size}^3)")


def generate_benchmark_sets(n=BENCH_N, size=BENCH_SIZE, seed=BENCH_SEED):
    """Три уровня сложности с одинаковой анатомией (один seed).

    Различаются только величины трансформаций, поэтому пары
    между уровнями сопоставимы.
    """
    for sev in BENCH_LEVELS:
        print(f"== набор '{sev}': {n} пар, {size}^3 ==")
        generate_dataset(
            num_samples=n,
            volume_size=size,
            base_dir=PHANTOMS_ROOT / sev,
            severity=sev,
            seed=seed,
            save_labels=False,
            overwrite=True,
        )


if __name__ == "__main__":
    generate_benchmark_sets()