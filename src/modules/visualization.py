# src/modules/visualization.py
import numpy as np


def make_checkerboard(img1: np.ndarray, img2: np.ndarray, grid_size: int = 16) -> np.ndarray:
    """Шахматная доска из двух 2D-срезов для визуальной оценки совмещения."""
    h, w = img1.shape
    yy = np.arange(h) // grid_size
    xx = np.arange(w) // grid_size
    mask = (yy[:, None] + xx[None, :]) % 2 == 0
    return np.where(mask, img1, img2)
