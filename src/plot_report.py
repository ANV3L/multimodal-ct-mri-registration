#!/usr/bin/env python3
"""Графики для диплома по результатам бенчмарка.

Вход:  report/benchmark_results.csv, benchmark_levels.csv, benchmark_summary.csv,
       benchmark_by_region.csv, benchmark_efficiency.csv
Выход: report/figures/*.png и *.pdf

Запуск из корня проекта: make plots

Палитра: семейства методов (none — серый, feature — фиолетовый,
intensity — зелёный, hybrid — бордовый). Голубой и оранжевый не используются.
TRE — в вокселях, время — в секундах.
"""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_ROOT / "report"
FIG_DIR = REPORT_DIR / "figures"

FORMATS = ("png", "pdf")
DPI = 200

LEVELS = ["easy", "medium", "hard"]
SEVERITY_LABEL = {
    "easy": "easy\n(поворот 3°)",
    "medium": "medium\n(поворот 8°)",
    "hard": "hard\n(поворот 15°)",
}
REGIONS = ["thorax", "pelvis", "head", "arm", "leg", "brain"]
REGION_RU = {"thorax": "грудь", "pelvis": "таз", "head": "голова",
             "arm": "рука", "leg": "нога", "brain": "мозг"}

PIPELINE_ORDER = [
    "none", "feature", "intensity_mi", "intensity_mi_fast", "intensity_ncc",
    "hybrid_mi", "hybrid_mi_fast", "hybrid_mi_gated", "hybrid_ncc", "hybrid_bspline",
]
# Для многолинейных графиков. hybrid_mi_gated почти совпадает с hybrid_mi,
# hybrid_bspline — неполный прогон; оба остаются в боксплотах и таблицах.
MAIN = ["none", "feature", "intensity_mi", "intensity_mi_fast", "intensity_ncc",
        "hybrid_mi", "hybrid_mi_fast", "hybrid_ncc"]
COMPARE_BOX = ["none", "feature", "intensity_mi_fast", "hybrid_mi_fast"]

PALETTE = {
    "none": "#8a8a8a",
    "feature": "#7b5ea7",
    "intensity_mi": "#1f6f50",
    "intensity_mi_fast": "#5fb38c",
    "intensity_ncc": "#a0a03a",
    "hybrid_mi": "#8b1e3f",
    "hybrid_mi_fast": "#c75c7a",
    "hybrid_mi_gated": "#5c2a4a",
    "hybrid_ncc": "#d9a3b3",
    "hybrid_bspline": "#2b2b2b",
}
LABELS = {
    "none": "без регистрации",
    "feature": "feature",
    "intensity_mi": "MI",
    "intensity_mi_fast": "MI (fast)",
    "intensity_ncc": "NCC",
    "hybrid_mi": "feature→MI",
    "hybrid_mi_fast": "feature→MI (fast)",
    "hybrid_mi_gated": "gate→MI",
    "hybrid_ncc": "feature→NCC",
    "hybrid_bspline": "feature→MI→BSpline",
}

FEAT_TOL = 0.5        # совпадает с FEAT_TOL в main.py
SUCCESS_TOL = 2.0     # совпадает с SUCCESS_TOL в main.py (произвольный порог)
MIN_SUCCESS_RATE = 0.8

STAGE_COLORS = {
    "feature": "#7b5ea7",
    "intensity": "#1f6f50",
    "bspline": "#2b2b2b",
    "прочее": "#cfcfcf",
}


# ---------------------------------------------------------------- утилиты

def style() -> None:
    plt.rcParams.update({
        "figure.dpi": 100,
        "savefig.dpi": DPI,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "semibold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e2e2e2",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    })


def load(name: str) -> pd.DataFrame:
    path = REPORT_DIR / name
    if not path.exists():
        raise SystemExit(f"нет файла {path}; сначала запустите make main")
    df = pd.read_csv(path)
    print(f"  загружено {name}: {len(df)} строк")
    return df


def to_bool(v) -> bool:
    return str(v).strip().lower() in ("true", "1")


def num(df: pd.DataFrame, col: str) -> pd.Series:
    """Числовая колонка; если её нет в CSV — нули."""
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return pd.Series(0.0, index=df.index)


def methods_present(df: pd.DataFrame) -> list[str]:
    seen = list(dict.fromkeys(df["method"]))
    ordered = [m for m in PIPELINE_ORDER if m in seen]
    return ordered + [m for m in seen if m not in ordered]


def color(m: str) -> str:
    return PALETTE.get(m, "#444444")


def label(m: str) -> str:
    return LABELS.get(m, m)


def save(fig, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in FORMATS:
        fig.savefig(FIG_DIR / f"{name}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  -> report/figures/{name}.png (+ .pdf)")


def run(name: str, fn, *args) -> None:
    t = time.perf_counter()
    fn(*args)
    print(f"[plot] {name}: {time.perf_counter() - t:.2f} с")


def check_consistency(res: pd.DataFrame, summary: pd.DataFrame) -> None:
    """Медианы tre_mean из результатов должны совпасть с summary.tre_med."""
    med = res.groupby("method")["tre_mean"].median()
    ref = summary.set_index("method")["tre_med"]
    common = med.index.intersection(ref.index)
    diff = float((med[common] - ref[common]).abs().max())
    status = "совпадает" if diff < 1e-3 else "РАСХОЖДЕНИЕ: проверь, что tre_med считается по tre_mean"
    print(f"[check] медиана tre_mean (results) vs summary.tre_med: max |Δ| = {diff:.2g} ({status})")


# ------------------------------------------------------------ фигуры

def fig_pareto(levels: pd.DataFrame) -> None:
    """Скорость против точности по уровням; граница Парето."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), sharey=True)
    for ax, lvl in zip(axes, LEVELS):
        d = levels[levels["level"] == lvl].sort_values("time_med")
        front, best = [], np.inf
        for r in d.itertuples():
            if r.tre_med < best:
                front.append(r)
                best = r.tre_med
        front_names = {f.method for f in front}
        if len(front) > 1:
            ax.step([f.time_med for f in front], [f.tre_med for f in front],
                    where="post", ls="--", lw=1, color="#555555", zorder=2)
        for r in d.itertuples():
            ax.scatter(r.time_med, r.tre_med, s=60 + 220 * r.success_rate,
                       color=color(r.method), edgecolor="white", linewidth=0.9,
                       alpha=0.9, zorder=3)
            on_front = r.method in front_names
            ax.annotate(label(r.method), (r.time_med, r.tre_med),
                        xytext=(6, 5), textcoords="offset points", fontsize=8,
                        color="#222222" if on_front else "#808080",
                        fontweight="semibold" if on_front else "normal")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"уровень {lvl}")
        ax.set_xlabel("время регистрации, с (медиана, лог.)")
    axes[0].set_ylabel("TRE, вокс. (медиана, лог.)")

    methods = methods_present(levels)
    handles = [Patch(facecolor=color(m), label=label(m)) for m in methods]
    handles.append(Line2D([], [], ls="--", color="#555555", label="граница Парето"))
    fig.legend(handles=handles, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Скорость и точность методов по уровням сложности", fontsize=13, fontweight="semibold")
    fig.text(0.5, -0.09, "размер точки ∝ доля успешных (TRE ≤ 2.0 вокс.); "
             "жирные подписи — на границе Парето", ha="center", fontsize=8, color="#555555")
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    save(fig, "fig01_pareto_time_tre")


def fig_severity(res: pd.DataFrame, levels: pd.DataFrame) -> None:
    """TRE и доля успешных в зависимости от величины деформации."""
    methods = [m for m in MAIN if m in set(res["method"])]
    x = np.arange(len(LEVELS))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.4),
                                   gridspec_kw={"width_ratios": [1.5, 1]})
    k = len(methods)
    for i, m in enumerate(methods):
        dx = (i - (k - 1) / 2) * 0.035
        ls = "--" if m.startswith("hybrid") else "-"
        g = res[res["method"] == m].groupby("level")["tre_mean"]
        med = g.median().reindex(LEVELS)
        q1 = g.quantile(0.25).reindex(LEVELS)
        q3 = g.quantile(0.75).reindex(LEVELS)
        ax1.errorbar(x + dx, med, yerr=[med - q1, q3 - med], color=color(m), ls=ls,
                     marker="o", ms=6, lw=1.6, capsize=3, elinewidth=1,
                     label=label(m), zorder=3)
        sr = levels[levels["method"] == m].set_index("level")["success_rate"].reindex(LEVELS)
        ax2.plot(x + dx, sr, color=color(m), ls=ls, marker="o", ms=5, lw=1.6, zorder=3)

    for ax in (ax1, ax2):
        ax.set_xticks(x, [SEVERITY_LABEL[lv] for lv in LEVELS])
    ax1.set_yscale("log")
    ax1.set_ylabel("TRE, вокс. (медиана, IQR)")
    ax1.set_title("Точность от величины деформации")
    ax2.set_ylim(-0.02, 1.05)
    ax2.axhline(MIN_SUCCESS_RATE, ls=":", lw=1, color="#333333")
    ax2.text(len(LEVELS) - 0.55, MIN_SUCCESS_RATE + 0.02, f"{MIN_SUCCESS_RATE} (произвольный порог)",
             fontsize=8, color="#333333", ha="right")
    ax2.set_ylabel("доля успешных (TRE ≤ 2.0 вокс.)")
    ax2.set_title("Доля успешных регистраций")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(methods), 4),
               bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Зависимость точности от величины деформации (20 пар на уровень)",
                 fontsize=13, fontweight="semibold")
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    save(fig, "fig02_tre_vs_severity")


def fig_box_methods(res: pd.DataFrame) -> None:
    """Распределение TRE по методам (все пары)."""
    order = res.groupby("method")["tre_mean"].median().sort_values().index.tolist()
    data = [res.loc[res["method"] == m, "tre_mean"].dropna().to_numpy() for m in order]

    fig, ax = plt.subplots(figsize=(12, 5.6))
    bp = ax.boxplot(
        data, patch_artist=True, widths=0.6,
        medianprops=dict(color="#111111", lw=1.6),
        whiskerprops=dict(color="#666666", lw=0.9),
        capprops=dict(color="#666666", lw=0.9),
        boxprops=dict(edgecolor="#333333", lw=0.9),
        flierprops=dict(marker="o", ms=3, markerfacecolor="none",
                        markeredgecolor="#888888", alpha=0.7),
    )
    for box, m in zip(bp["boxes"], order):
        box.set_facecolor(color(m))
        box.set_alpha(0.85)
    ax.set_yscale("log")
    ax.axhline(SUCCESS_TOL, ls=":", lw=1.1, color="#333333")
    ax.text(0.99, SUCCESS_TOL, f"порог {SUCCESS_TOL} вокс. (произвольный)",
            transform=ax.get_yaxis_transform(), ha="right", va="bottom",
            fontsize=8, color="#333333")
    ax.set_xticks(range(1, len(order) + 1))
    ax.set_xticklabels([f"{label(m)}\nn={len(d)}" for m, d in zip(order, data)],
                       rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("TRE, вокс. (лог. шкала)")
    ax.set_title("Распределение TRE по методам (все пары, 3 уровня)")
    save(fig := ax.figure, "fig03_box_methods")


def fig_box_regions(res: pd.DataFrame) -> None:
    """Boxplot TRE по регионам для ключевых методов."""
    sel = [m for m in COMPARE_BOX if m in set(res["method"])]
    regions = [r for r in REGIONS if r in set(res["region"])]
    width = 0.8 / max(len(sel), 1)

    fig, ax = plt.subplots(figsize=(12.5, 5.6))
    for i, m in enumerate(sel):
        data = []
        for r in regions:
            v = res.loc[(res["method"] == m) & (res["region"] == r), "tre_mean"].dropna().to_numpy()
            data.append(v if len(v) else np.array([np.nan]))
        pos = np.arange(len(regions)) + (i - (len(sel) - 1) / 2) * width
        bp = ax.boxplot(
            data, positions=pos, widths=width * 0.85, patch_artist=True, showfliers=False,
            medianprops=dict(color="#111111", lw=1.4),
            whiskerprops=dict(color="#666666", lw=0.9),
            capprops=dict(color="#666666", lw=0.9),
            boxprops=dict(edgecolor="#333333", lw=0.8),
        )
        for box in bp["boxes"]:
            box.set_facecolor(color(m))
            box.set_alpha(0.85)

    ax.set_xticks(range(len(regions)))
    ax.set_xticklabels([REGION_RU[r] for r in regions])
    ax.set_yscale("log")
    ax.axhline(SUCCESS_TOL, ls=":", lw=1.1, color="#333333")
    ax.set_ylabel("TRE, вокс. (лог. шкала)")
    ax.set_title("Распределение TRE по регионам тела")
    ax.legend(handles=[Patch(facecolor=color(m), label=label(m)) for m in sel],
              ncol=len(sel), loc="upper right")
    ax.text(0.0, -0.13, "усы — 1.5 IQR; выбросы не показаны; 20 пар на уровень, все уровни вместе",
            transform=ax.transAxes, fontsize=8, color="#555555")
    save(fig, "fig04_box_regions")


def fig_heatmap(byreg: pd.DataFrame) -> None:
    """Медианный TRE: метод × регион, с размером выборки в каждой ячейке."""
    tre = byreg.pivot(index="method", columns="region", values="tre_med")
    n = byreg.pivot(index="method", columns="region", values="n")
    rows = [m for m in methods_present(byreg) if m in tre.index]
    cols = [r for r in REGIONS if r in tre.columns]
    tre, n = tre.loc[rows, cols], n.loc[rows, cols]

    vals = tre.to_numpy(dtype=float)
    nvals = n.to_numpy(dtype=float)
    vmin, vmax = np.nanmin(vals), np.nanmax(vals)
    mid = (vmin + vmax) / 2
    full = int(np.nanmax(nvals))
    incomplete = [m for m in rows if np.nanmin(n.loc[m].to_numpy(dtype=float)) < full]

    fig, ax = plt.subplots(figsize=(9.8, 0.62 * len(rows) + 1.8))
    im = ax.imshow(vals, cmap="viridis_r", aspect="auto", vmin=vmin, vmax=vmax)
    for i in range(len(rows)):
        for j in range(len(cols)):
            v, k = vals[i, j], nvals[i, j]
            if np.isnan(v):
                continue
            ax.text(j, i, f"{v:.2f}\nn={int(k)}", ha="center", va="center", fontsize=8,
                    color="white" if v > mid else "#111111")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([REGION_RU[c] for c in cols])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([label(m) for m in rows])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("медиана TRE, вокс.")
    ax.set_title("Медианный TRE по регионам и методам")
    if incomplete:
        fig.text(0.01, -0.02,
                 f"Неполная выборка (n < {full}): {', '.join(label(m) for m in incomplete)}. "
                 "Прогон не завершён; результаты для этих методов предварительные.",
                 fontsize=8, color="#8b1e3f")
    save(fig, "fig05_heatmap_regions")


def fig_time(res: pd.DataFrame) -> None:
    """Где уходит время: средние по парам, по этапам конвейера."""
    feat = num(res, "t_feature") + num(res, "t_feature_gated")
    inten = num(res, "t_intensity_mi") + num(res, "t_intensity_ncc")
    bspl = num(res, "t_bspline_mi")
    total_row = num(res, "time_s")
    other = (total_row - feat - inten - bspl).clip(lower=0)

    parts = pd.DataFrame({
        "method": res["method"],
        "feature": feat,
        "intensity": inten,
        "bspline": bspl,
        "прочее": other,
    }).groupby("method").mean()
    total = res.assign(time_s=total_row).groupby("method")["time_s"].mean()
    order = total.sort_values().index.tolist()[::-1]  # самый быстрый сверху

    fig, ax = plt.subplots(figsize=(11, 0.55 * len(order) + 1.8))
    y = np.arange(len(order))
    left = np.zeros(len(order))
    stage_names = {"feature": "feature (вкл. гейт)", "intensity": "интенсивность (MI/NCC)",
                   "bspline": "BSpline", "прочее": "прочее (загрузка, инициализация)"}
    for stage in ["feature", "intensity", "bspline", "прочее"]:
        vals = parts.loc[order, stage].to_numpy()
        ax.barh(y, vals, left=left, color=STAGE_COLORS[stage], edgecolor="white",
                linewidth=0.5, height=0.66, label=stage_names[stage])
        left += vals
    for yi, m in zip(y, order):
        ax.text(total[m] + 0.06, yi, f"{total[m]:.2f} с", va="center", fontsize=8, color="#222222")
    ax.set_yticks(y)
    ax.set_yticklabels([label(m) for m in order])
    ax.set_xlabel("среднее время на пару, с")
    ax.set_xlim(0, total.max() * 1.18)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", ncol=2)
    ax.set_title("Структура времени регистрации по этапам")
    save(fig, "fig06_time_breakdown")


def fig_feature_effect(res: pd.DataFrame) -> None:
    """Попарный эффект feature-шага: TRE гибрида против TRE без feature."""
    present = set(res["method"])
    pairs = [(h, b) for h, b in [("hybrid_mi", "intensity_mi"),
                                 ("hybrid_mi_fast", "intensity_mi_fast")]
             if h in present and b in present]
    key = ["level", "pair"]
    fig, axes = plt.subplots(1, len(pairs), figsize=(6.2 * len(pairs) + 0.8, 5.8), squeeze=False)

    for ax, (h, b) in zip(axes[0], pairs):
        base = res[res["method"] == b][key + ["tre_mean"]].rename(columns={"tre_mean": "base"})
        hyb = res[res["method"] == h][key + ["tre_mean", "feature_applied"]].rename(columns={"tre_mean": "hyb"})
        M = base.merge(hyb, on=key)
        M["applied"] = M["feature_applied"].map(to_bool)
        d = M["hyb"] - M["base"]
        helped = int((d < -FEAT_TOL).sum())
        hurt = int((d > FEAT_TOL).sum())
        same = len(M) - helped - hurt

        for mask, filled in [(M["applied"], True), (~M["applied"], False)]:
            ax.scatter(M.loc[mask, "base"], M.loc[mask, "hyb"], s=48,
                       facecolor=color(h) if filled else "white",
                       edgecolor=color(h), linewidth=1.2, alpha=0.85, zorder=3)
        lo = min(M["base"].min(), M["hyb"].min()) * 0.8
        hi = max(M["base"].max(), M["hyb"].max()) * 1.25
        ax.plot([lo, hi], [lo, hi], ls="--", lw=1, color="#555555", zorder=2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(f"TRE, {label(b)} (без feature), вокс.")
        ax.set_ylabel(f"TRE, {label(h)}, вокс.")
        ax.set_title(f"{label(h)} против {label(b)}\n"
                     f"совпало: {same}, лучше: {helped}, хуже: {hurt} (порог {FEAT_TOL} вокс.)",
                     fontsize=11)
        ax.legend(handles=[
            Line2D([], [], marker="o", ls="", markersize=7, markerfacecolor=color(h),
                   markeredgecolor=color(h), label="feature применён"),
            Line2D([], [], marker="o", ls="", markersize=7, markerfacecolor="white",
                   markeredgecolor=color(h), label="feature не применён / отклонён"),
        ], loc="upper left", fontsize=8)

    fig.suptitle("Эффект feature-шага на уровне отдельных пар (диагональ — без изменений)",
                 fontsize=13, fontweight="semibold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save(fig, "fig07_feature_effect")


def fig_efficiency(eff: pd.DataFrame) -> None:
    """Коэффициент эффективности E_adj по уровням (только надёжные методы)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), sharex=True)
    for ax, lvl in zip(axes, LEVELS):
        d = eff[eff["level"] == lvl]
        reliable = d["reliable"].map(to_bool)
        ok = d[reliable & (d["E_adj"] > 0)].sort_values("E_adj")
        bad = [label(m) for m in d.loc[~reliable, "method"] if m != "none"]
        bars = ax.barh([label(m) for m in ok["method"]], ok["E_adj"],
                       color=[color(m) for m in ok["method"]], height=0.65)
        ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=8)
        ax.set_xlim(0, 1.15)
        ax.set_title(f"уровень {lvl}")
        ax.set_xlabel("E_adj")
        ax.grid(axis="y", visible=False)
        if bad:
            ax.text(0.0, -0.22, "не показаны (ненадёжны, E = 0): " + ", ".join(bad),
                    transform=ax.transAxes, fontsize=8, color="#555555", wrap=True)
    fig.suptitle("Коэффициент эффективности E_adj по уровням сложности",
                 fontsize=13, fontweight="semibold")
    fig.tight_layout(rect=[0, 0.02, 1, 0.94])
    save(fig, "fig08_efficiency_eadj")


# ----------------------------------------------------------- точка входа

def main() -> None:
    t0 = time.perf_counter()
    style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[plots] вход: {REPORT_DIR}; выход: {FIG_DIR}")

    res = load("benchmark_results.csv")
    levels = load("benchmark_levels.csv")
    summary = load("benchmark_summary.csv")
    byreg = load("benchmark_by_region.csv")
    eff = load("benchmark_efficiency.csv")
    check_consistency(res, summary)

    run("fig01_pareto", fig_pareto, levels)
    run("fig02_severity", fig_severity, res, levels)
    run("fig03_box_methods", fig_box_methods, res)
    run("fig04_box_regions", fig_box_regions, res)
    run("fig05_heatmap_regions", fig_heatmap, byreg)
    run("fig06_time_breakdown", fig_time, res)
    run("fig07_feature_effect", fig_feature_effect, res)
    run("fig08_efficiency", fig_efficiency, eff)

    print(f"[plots] готово за {time.perf_counter() - t0:.2f} с")


if __name__ == "__main__":
    main()
