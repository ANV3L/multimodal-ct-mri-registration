# src/modules/viewer_tools.py
"""
Утилиты приложения просмотра пар КТ/МРТ (без зависимости от Streamlit).

- загрузка томов, метаданных и лендмарков;
- 3D-модель: изоповерхность (marching cubes) или облако вокселей;
- отсечение по осям: оставить вершины/точки, у которых координата >= или <= порога;
- 2D-срезы (matplotlib).

Все координаты хранятся в порядке (Z, Y, X), в полном разрешении вокселей.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from skimage.measure import marching_cubes

from modules.io_utils import load_intensity_nifti
from modules.visualization import make_checkerboard
from scipy.ndimage import map_coordinates

AXIS_NAMES = {"Z": 0, "Y": 1, "X": 2}
KEEP_GREATER = "больше порога (>=)"
KEEP_LESS = "меньше порога (<=)"


# ----------------------------------------------------------------------
# Загрузка данных
# ----------------------------------------------------------------------
def list_pair_indices(base_dir) -> list[int]:
    ct_dir = Path(base_dir) / "CT"
    if not ct_dir.is_dir():
        return []
    indices = []
    for p in ct_dir.glob("*.nii.gz"):
        stem = p.name.removesuffix(".nii.gz")
        if stem.isdigit():
            indices.append(int(stem))
    return sorted(indices)


def load_volume(base_dir, idx: int, modality: str) -> np.ndarray:
    """Объём float32 [0,1] в порядке (Z, Y, X). modality: 'CT' или 'MR'."""
    path = Path(base_dir) / modality / f"{idx:04d}.nii.gz"
    return load_intensity_nifti(str(path))


def load_meta(base_dir, idx: int) -> dict:
    path = Path(base_dir) / "meta" / f"{idx:04d}.npz"
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=True) as data:
        return {k: data[k] for k in data.files}


def surface_intensity(volume: np.ndarray, verts: np.ndarray, normals: np.ndarray, depth: float) -> np.ndarray:
    """
    Интенсивность исходного снимка для каждой вершины поверхности.
    Берётся максимум из двух точек на расстоянии depth вокселей по обе стороны от вершины.
    Внутри ткани значение выше порога, поэтому максимум попадает в ткань, а не в фон.
    """
    if len(verts) == 0:
        return np.zeros(0, dtype=np.float32)
    n = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-6)
    plus = map_coordinates(volume, (verts + depth * n).T, order=1, mode="nearest")
    minus = map_coordinates(volume, (verts - depth * n).T, order=1, mode="nearest")
    return np.maximum(plus, minus).astype(np.float32)


def build_isosurface(volume: np.ndarray, level: float, stride: int = 2):
    """
    Marching cubes по прореженному объёму.
    Возвращает:
      verts  (N, 3) float32, координаты (z, y, x) в полном разрешении
      faces  (M, 3) int32
      colors (N,)   float32 в [0, 1], исходная интенсивность снимка рядом с вершиной
    """
    sub = np.ascontiguousarray(volume[::stride, ::stride, ::stride])
    empty = (np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32), np.zeros(0, np.float32))
    if sub.size == 0 or not (sub.min() < level < sub.max()):
        return empty
    verts_sub, faces, normals, _ = marching_cubes(sub, level=level)
    verts = (verts_sub * stride).astype(np.float32)
    colors = surface_intensity(volume, verts, normals, depth=1.5 * stride)
    return verts, faces.astype(np.int32), colors


def voxel_points(volume: np.ndarray, level: float, stride: int = 2,
                 max_points: int = 80000, seed: int = 0):
    """
    Воксели с интенсивностью >= level.
    Возвращает pts (N, 3) в координатах (z, y, x) и vals (N,) — собственная интенсивность каждого вокселя.
    """
    sub = volume[::stride, ::stride, ::stride]
    idx = np.argwhere(sub >= level)
    pts = idx.astype(np.float32) * stride
    vals = sub[idx[:, 0], idx[:, 1], idx[:, 2]].astype(np.float32)
    if len(pts) > max_points:
        rng = np.random.default_rng(seed)
        sel = rng.choice(len(pts), max_points, replace=False)
        pts, vals = pts[sel], vals[sel]
    return pts, vals

# ----------------------------------------------------------------------
# Отсечение по осям
# clips: список (axis, keep_greater: bool, threshold: float)
# ----------------------------------------------------------------------
def clip_keep_mask(coords_zyx: np.ndarray, clips) -> np.ndarray:
    """Булева маска точек, которые проходят все условия отсечения."""
    keep = np.ones(len(coords_zyx), dtype=bool)
    for axis, keep_greater, thr in clips:
        c = coords_zyx[:, axis]
        keep &= (c >= thr) if keep_greater else (c <= thr)
    return keep


def clip_mesh(verts: np.ndarray, faces: np.ndarray, clips) -> np.ndarray:
    """Оставляет только треугольники, все вершины которых проходят отсечение."""
    if len(faces) == 0 or not clips:
        return faces
    vert_keep = clip_keep_mask(verts, clips)
    return faces[np.all(vert_keep[faces], axis=1)]


def mesh_trace(verts, faces, colors, colorscale, opacity: float, shading: float, name: str):
    """shading = 0 — исходные цвета снимка, 1 — полное объёмное освещение."""
    if len(faces) == 0:
        return None
    return go.Mesh3d(
        x=verts[:, 2], y=verts[:, 1], z=verts[:, 0],   # plotly: x=X, y=Y, z=Z
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        intensity=colors,
        intensitymode="vertex",
        colorscale=colorscale,
        cmin=0.0, cmax=1.0,
        showscale=False,
        opacity=opacity,
        flatshading=False,
        lighting=dict(
            ambient=1.0 - 0.5 * shading,
            diffuse=0.5 * shading,
            specular=0.1 * shading,
            roughness=0.8,
            fresnel=0.0,
        ),
        name=name,
        hoverinfo="skip",
    )


def points_trace(pts, vals, colorscale, opacity: float, name: str):
    if pts is None or len(pts) == 0:
        return None
    return go.Scatter3d(
        x=pts[:, 2], y=pts[:, 1], z=pts[:, 0],
        mode="markers",
        marker=dict(
            size=2,
            color=vals,
            colorscale=colorscale,
            cmin=0.0, cmax=1.0,
            showscale=False,
            opacity=opacity,
        ),
        name=name,
        hoverinfo="skip",
    )


def landmark_trace(lms, color: str, name: str):
    if lms is None or len(lms) == 0:
        return None
    lms = np.asarray(lms)
    return go.Scatter3d(
        x=lms[:, 2], y=lms[:, 1], z=lms[:, 0],
        mode="markers",
        marker=dict(size=5, color=color),
        name=name,
        hoverinfo="skip",
    )


def scene_ranges(shape_zyx) -> dict:
    """Фиксированные границы сцены, чтобы объект не «прыгал» при отсечении."""
    D, H, W = shape_zyx
    return dict(
        xaxis=dict(range=[0, W], title="X"),
        yaxis=dict(range=[0, H], title="Y"),
        zaxis=dict(range=[0, D], title="Z"),
        aspectmode="data",
    )


# ----------------------------------------------------------------------
# 2D-срезы (matplotlib)
# ----------------------------------------------------------------------
def _views(vol: np.ndarray, pos_zyx):
    z, y, x = pos_zyx
    return {
        "Axial (Z)": (vol[z, :, :], x, y),
        "Coronal (Y)": (vol[:, y, :], x, z),
        "Sagittal (X)": (vol[:, :, x], y, z),
    }


def plot_slices_2d(ct: np.ndarray, mri: np.ndarray, pos_zyx, mode: str = "side", grid_size: int = 16):
    """
    mode="side":    строки = ориентации, колонки = CT | MR
    mode="overlay": колонки = RGB-наложение (R: CT, G: MR) | шахматная доска CT/MR
    """
    ct_v = _views(ct, pos_zyx)
    mr_v = _views(mri, pos_zyx)

    fig, axes = plt.subplots(3, 2, figsize=(11, 14))
    for r, name in enumerate(ct_v):
        c_img, h, v = ct_v[name]
        m_img, _, _ = mr_v[name]
        c_img = np.clip(c_img, 0.0, 1.0)
        m_img = np.clip(m_img, 0.0, 1.0)

        if mode == "side":
            axes[r, 0].imshow(c_img, cmap="gray", vmin=0, vmax=1, origin="lower")
            axes[r, 1].imshow(m_img, cmap="gray", vmin=0, vmax=1, origin="lower")
            t0, t1 = f"CT — {name}", f"MR — {name}"
        else:
            rgb = np.stack([c_img, m_img, np.zeros_like(c_img)], axis=-1)
            axes[r, 0].imshow(rgb, origin="lower")
            axes[r, 1].imshow(
                make_checkerboard(c_img, m_img, grid_size=grid_size),
                cmap="gray", vmin=0, vmax=1, origin="lower",
            )
            t0 = f"Наложение RGB (R: CT, G: MR) — {name}"
            t1 = f"Шахматная доска — {name}"

        axes[r, 0].set_title(t0)
        axes[r, 1].set_title(t1)
        for ax in (axes[r, 0], axes[r, 1]):
            ax.axvline(h, color="cyan", lw=0.8, alpha=0.7)
            ax.axhline(v, color="cyan", lw=0.8, alpha=0.7)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.tight_layout()
    return fig

# ----------------------------------------------------------------------
# Цвета
# ----------------------------------------------------------------------
# Снимки КТ и МРТ полутоновые: цвет вокселя = его интенсивность (чёрный -> белый), как на снимке
GRAY_SCALE = [[0.0, "rgb(0, 0, 0)"], [1.0, "rgb(255, 255, 255)"]]

# Лендмарки — единственный служебный цвет, чтобы их было видно на сером фоне
LANDMARK_COLOR = "rgb(255, 255, 0)"


def tint_colorscale(name: str):
    """
    Режим «Наложение»: интенсивность переводится в один канал.
    Для серого пикселя R = G = B = t, поэтому (R + G + B) / 3 = t,
    и канал равен интенсивности вокселя. CT -> красный, MR -> зелёный.
    """
    if name == "CT":
        return [[0.0, "rgb(0, 0, 0)"], [1.0, "rgb(255, 0, 0)"]]
    if name == "MR":
        return [[0.0, "rgb(0, 0, 0)"], [1.0, "rgb(0, 255, 0)"]]
    raise ValueError(f"Неизвестная модальность: {name}")