"""Чтение и запись NIfTI для пар КТ/МРТ.

Соглашения:
- в памяти объёмы ZYX (float);
- в файлах XYZ (порядок осей NIfTI);
- интенсивности хранятся как int16 с масштабом INT16_SCALE;
- метки хранятся как uint8.
"""
import warnings
from pathlib import Path

import nibabel as nib
import numpy as np

INT16_SCALE = 10000.0
INT16_MIN = int(np.iinfo(np.int16).min)
INT16_MAX = int(np.iinfo(np.int16).max)


def _affine(affine):
    if affine is None:
        return np.eye(4, dtype=np.float64)
    return np.asarray(affine, dtype=np.float64)


def save_intensity_nifti(volume_zyx, file_path, affine=None):
    """ZYX float -> XYZ int16. Значения вне диапазона int16 обрезаются с предупреждением."""
    scaled = np.asarray(volume_zyx, dtype=np.float32) * np.float32(INT16_SCALE)
    scaled = np.round(scaled)
    clipped = int(np.count_nonzero((scaled < INT16_MIN) | (scaled > INT16_MAX)))
    if clipped:
        warnings.warn(f"{file_path}: {clipped} вокселей вне int16 обрезаны")
    vol_i16 = np.clip(scaled, INT16_MIN, INT16_MAX).astype(np.int16)
    vol_xyz = np.ascontiguousarray(np.transpose(vol_i16, (2, 1, 0)))

    img = nib.Nifti1Image(vol_xyz, affine=_affine(affine))
    img.set_data_dtype(np.int16)
    nib.save(img, str(file_path))


def save_label_nifti(label_zyx, file_path, affine=None):
    """ZYX метки -> XYZ uint8. Метки должны укладываться в 0..255."""
    label = np.asarray(label_zyx)
    if label.size and (label.min() < 0 or label.max() > 255):
        raise ValueError(f"{file_path}: метки вне диапазона uint8: "
                         f"[{label.min()}, {label.max()}]")
    vol_xyz = np.ascontiguousarray(np.transpose(label.astype(np.uint8), (2, 1, 0)))

    img = nib.Nifti1Image(vol_xyz, affine=_affine(affine))
    img.set_data_dtype(np.uint8)
    nib.save(img, str(file_path))


def load_intensity_nifti(file_path):
    """XYZ int16 -> ZYX float32, значения делятся на INT16_SCALE."""
    img = nib.load(str(file_path))
    data = np.asanyarray(img.dataobj)
    vol = np.ascontiguousarray(np.transpose(data, (2, 1, 0))).astype(np.float32)
    vol /= np.float32(INT16_SCALE)
    return vol


def load_label_nifti(file_path):
    """XYZ uint8 -> ZYX uint8."""
    img = nib.load(str(file_path))
    data = np.asanyarray(img.dataobj)
    return np.ascontiguousarray(np.transpose(data, (2, 1, 0))).astype(np.uint8)


def load_sample(base_dir, pair_index, load_labels=True):
    """Загружает пару из каталога набора: CT/, MR/, labels_CT/, labels_MR/.

    Возвращает словарь с ключами 'ct' и 'mri' (ZYX, float32).
    При load_labels=True добавляет 'ct_label' и 'mri_label' (ZYX, uint8).
    """
    base = Path(base_dir)
    name = f"{int(pair_index):04d}.nii.gz"
    sample = {
        "ct": load_intensity_nifti(base / "CT" / name),
        "mri": load_intensity_nifti(base / "MR" / name),
    }
    if load_labels:
        sample["ct_label"] = load_label_nifti(base / "labels_CT" / name)
        sample["mri_label"] = load_label_nifti(base / "labels_MR" / name)
    return sample