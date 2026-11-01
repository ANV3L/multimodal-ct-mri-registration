import os
import numpy as np
import nibabel as nib

INT16_SCALE = 10000.0


def save_intensity_nifti(volume_zyx: np.ndarray, file_path: str, affine=None):
    if affine is None:
        affine = np.eye(4, dtype=np.float64)
    vol_i16 = np.round(volume_zyx * INT16_SCALE).astype(np.int16)
    vol_xyz = np.transpose(vol_i16, (2, 1, 0))
    img = nib.Nifti1Image(vol_xyz, affine=affine)
    img.set_data_dtype(np.int16)
    nib.save(img, file_path)


def save_label_nifti(label_zyx: np.ndarray, file_path: str, affine=None):
    if affine is None:
        affine = np.eye(4, dtype=np.float64)
    vol_xyz = np.transpose(label_zyx.astype(np.uint8), (2, 1, 0))
    img = nib.Nifti1Image(vol_xyz, affine=affine)
    img.set_data_dtype(np.uint8)
    nib.save(img, file_path)


def load_intensity_nifti(file_path: str) -> np.ndarray:
    img = nib.load(file_path)
    return np.transpose(np.asarray(img.dataobj, dtype=np.float32), (2, 1, 0)) / INT16_SCALE


def load_label_nifti(file_path: str) -> np.ndarray:
    img = nib.load(file_path)
    return np.transpose(np.asarray(img.dataobj, dtype=np.uint8), (2, 1, 0))
