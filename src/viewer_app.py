# src/viewer_app.py
"""
Просмотр пар КТ/МРТ.

Запуск (из корня проекта):
    .venv/bin/streamlit run src/viewer_app.py
Открыть: http://localhost:8501
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from modules.viewer_tools import (
    AXIS_NAMES,
    GRAY_SCALE,
    KEEP_GREATER,
    KEEP_LESS,
    LANDMARK_COLOR,
    build_isosurface,
    clip_keep_mask,
    clip_mesh,
    landmark_trace,
    list_pair_indices,
    load_meta,
    load_volume,
    mesh_trace,
    plot_slices_2d,
    points_trace,
    scene_ranges,
    tint_colorscale,
    voxel_points,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODE_SIDE = "Рядом: CT | MR"
MODE_OVERLAY = "Наложение"
RENDER_MESH = "Поверхность (меш)"
RENDER_POINTS = "Точки (воксели)"

st.set_page_config(page_title="Просмотр пар КТ/МРТ", layout="wide")


# ----------------------------------------------------------------------
# Кэширование
# ----------------------------------------------------------------------
@st.cache_resource(max_entries=4, show_spinner="Загрузка объёма...")
def cached_volume(base_dir: str, idx: int, modality: str):
    return load_volume(base_dir, idx, modality)


@st.cache_resource(max_entries=32, show_spinner="Построение модели...")
def cached_surface(base_dir: str, idx: int, modality: str, level: float, stride: int):
    vol = cached_volume(base_dir, idx, modality)
    return build_isosurface(vol, level, stride)


@st.cache_resource(max_entries=32, show_spinner=False)
def cached_points(base_dir: str, idx: int, modality: str, level: float, stride: int):
    vol = cached_volume(base_dir, idx, modality)
    return voxel_points(vol, level, stride)


@st.cache_data(max_entries=16, show_spinner=False)
def cached_meta(base_dir: str, idx: int):
    return load_meta(base_dir, idx)


# ----------------------------------------------------------------------
# Боковая панель: данные и выбор пары
# ----------------------------------------------------------------------
st.sidebar.header("Данные")
rel_dir = st.sidebar.text_input("Каталог фантомов (от корня проекта)", value="resources/phantoms/medium")
base_dir = (PROJECT_ROOT / rel_dir).resolve()
base_dir_str = str(base_dir)

indices = list_pair_indices(base_dir)
if not indices:
    st.error(f"Не найдено файлов CT/*.nii.gz в каталоге: {base_dir}")
    st.stop()

lo, hi = indices[0], indices[-1]
if "pair_idx" not in st.session_state or not (lo <= st.session_state.pair_idx <= hi):
    st.session_state.pair_idx = lo


def _shift(delta: int):
    st.session_state.pair_idx = min(max(st.session_state.pair_idx + delta, lo), hi)


st.sidebar.header("Пара")
c1, c2 = st.sidebar.columns(2)
c1.button("◀ Пред.", on_click=_shift, args=(-1,))
c2.button("След. ▶", on_click=_shift, args=(1,))
idx = st.sidebar.number_input("Номер пары", min_value=lo, max_value=hi, step=1, key="pair_idx")
st.sidebar.caption(f"Файл: {idx:04d}.nii.gz (доступно {lo:04d}–{hi:04d})")

if idx not in indices:
    st.warning(f"Пара {idx:04d} отсутствует в {base_dir}. Выберите другой номер.")
    st.stop()

mode = st.sidebar.radio("Режим сравнения", [MODE_SIDE, MODE_OVERLAY])

# ----------------------------------------------------------------------
# Данные пары
# ----------------------------------------------------------------------
ct = cached_volume(base_dir_str, idx, "CT")
mri = cached_volume(base_dir_str, idx, "MR")
meta = cached_meta(base_dir_str, idx)
D, H, W = ct.shape
shape_zyx = (D, H, W)
region = str(meta.get("region", "unknown"))
severity = str(meta.get("severity", "unknown"))
lm_ct = meta.get("ct_landmarks")
lm_mr = meta.get("mri_landmarks")

# ----------------------------------------------------------------------
# Боковая панель: 3D-модель
# ----------------------------------------------------------------------
st.sidebar.header("3D-модель")
render = st.sidebar.radio("Способ отображения", [RENDER_MESH, RENDER_POINTS])
level_ct = st.sidebar.slider("Порог CT", 0.0, 1.0, 0.15, 0.01,
                             help="Интенсивность, по которой строится поверхность или выбираются точки.")
level_mr = st.sidebar.slider("Порог MR", 0.0, 1.0, 0.15, 0.01)
stride = st.sidebar.select_slider(
    "Детализация (шаг вокселей)",
    options=[1, 2, 4],
    value=2,
    help="1 — максимум деталей, но медленно и тяжело. 2 — компромисс. 4 — быстро.",
)
opacity = st.sidebar.slider("Непрозрачность", 0.05, 1.0, 1.0, 0.05)
shading = st.sidebar.slider(
    "Затенение (0 = исходные цвета снимка)", 0.0, 1.0, 0.0, 0.05,
    help="0 — цвета точно как на снимке. Больше — объёмное освещение поверх цветов.",
)
show_lm = st.sidebar.checkbox("Показывать лендмарки", value=True)

# ----------------------------------------------------------------------
# Боковая панель: отсечение по осям
# ----------------------------------------------------------------------
st.sidebar.header("Отсечение по осям")
st.sidebar.caption("Оставляет только части модели, у которых координата больше или меньше порога.")

clips = []
for axis_name, axis in AXIS_NAMES.items():
    n = shape_zyx[axis]
    with st.sidebar.expander(f"Ось {axis_name}", expanded=False):
        on = st.checkbox("Отсекать по этой оси", key=f"clip_on_{axis_name}")
        keep_mode = st.radio("Оставить", [KEEP_GREATER, KEEP_LESS], key=f"clip_mode_{axis_name}")
        thr = st.slider(f"Порог по {axis_name}", 0, n - 1, n // 2, key=f"clip_thr_{axis_name}")
        if on:
            clips.append((axis, keep_mode == KEEP_GREATER, float(thr)))

# ----------------------------------------------------------------------
# Боковая панель: позиции 2D-срезов
# ----------------------------------------------------------------------
st.sidebar.header("Срезы 2D")
z = st.sidebar.slider("Z (аксиальный)", 0, D - 1, D // 2, key="sl2d_z")
y = st.sidebar.slider("Y (корональный)", 0, H - 1, H // 2, key="sl2d_y")
x = st.sidebar.slider("X (сагиттальный)", 0, W - 1, W // 2, key="sl2d_x")
pos = (z, y, x)

# ----------------------------------------------------------------------
# Основная область
# ----------------------------------------------------------------------
st.subheader(f"Пара {idx:04d} · регион: {region} · деформация: {severity} · размер {D}×{H}×{W}")
tab3d, tab2d = st.tabs(["3D-модель", "Срезы 2D"])


def modality_traces(name: str, vol: np.ndarray, level: float, colorscale, lm):
    """Трейсы одной модальности с учётом отсечения. Возвращает (трейсы, строка статуса)."""
    traces = []
    if render == RENDER_MESH:
        verts, faces, colors = cached_surface(base_dir_str, idx, name, level, stride)
        if len(faces) == 0:
            st.warning(
                f"{name}: поверхность пуста. Порог {level:.2f} вне диапазона значений "
                f"[{vol.min():.2f}; {vol.max():.2f}]. Подвиньте порог."
            )
        faces_v = clip_mesh(verts, faces, clips)
        traces.append(mesh_trace(verts, faces_v, colors, colorscale, opacity, shading, f"{name} модель"))
        status = f"{name}: треугольников {len(faces_v)} из {len(faces)}"
    else:
        pts, vals = cached_points(base_dir_str, idx, name, level, stride)
        if len(pts):
            keep = clip_keep_mask(pts, clips)
            pts_v, vals_v = pts[keep], vals[keep]
        else:
            pts_v, vals_v = pts, vals
        traces.append(points_trace(pts_v, vals_v, colorscale, opacity, f"{name} воксели"))
        status = f"{name}: точек {len(pts_v)} из {len(pts)}"

    if show_lm and lm is not None and np.ndim(lm) == 2 and len(lm) > 0:
        lm_v = lm[clip_keep_mask(lm, clips)]
        traces.append(landmark_trace(lm_v, LANDMARK_COLOR, f"{name} лендмарки"))

    return [t for t in traces if t is not None], status


with tab3d:
    statuses = []
    if mode == MODE_SIDE:
        # Режим «Рядом»: исходная полутоновая шкала каждой модальности
        fig = make_subplots(
            rows=1, cols=2,
            specs=[[{"type": "scene"}, {"type": "scene"}]],
            subplot_titles=("CT", "MR"),
        )
        panels = [
            (1, "CT", ct, level_ct, GRAY_SCALE, lm_ct),
            (2, "MR", mri, level_mr, GRAY_SCALE, lm_mr),
        ]
        for col, name, vol, level, cs, lm in panels:
            traces, status = modality_traces(name, vol, level, cs, lm)
            statuses.append(status)
            for t in traces:
                fig.add_trace(t, row=1, col=col)
    else:
        # Режим «Наложение»: CT в красном канале, MR в зелёном
        fig = go.Figure()
        panels = [
            ("CT", ct, level_ct, tint_colorscale("CT"), lm_ct),
            ("MR", mri, level_mr, tint_colorscale("MR"), lm_mr),
        ]
        for name, vol, level, cs, lm in panels:
            traces, status = modality_traces(name, vol, level, cs, lm)
            statuses.append(status)
            for t in traces:
                fig.add_trace(t)

    fig.update_scenes(**scene_ranges(shape_zyx))
    fig.update_layout(
        height=800,
        margin=dict(l=0, r=0, t=40, b=0),
        legend=dict(orientation="h"),
        uirevision="keep",
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(" · ".join(statuses))
    st.caption(
        "Вращение: ЛКМ. Масштаб: колесо. Сдвиг: ПКМ. Отсечение — в боковой панели «Отсечение по осям». "
        "Цвета поверхности берутся из интенсивностей снимка рядом с каждой вершиной."
    )

with tab2d:
    fig2d = plot_slices_2d(ct, mri, pos, mode="side" if mode == MODE_SIDE else "overlay")
    st.pyplot(fig2d, width="stretch")
    plt.close(fig2d)