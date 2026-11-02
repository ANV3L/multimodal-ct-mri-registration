"""Бенчмарк методов регистрации КТ (moving) на МРТ (fixed), ТЕМА №11.

Этапы:
  [1/4] preflight — данные в resources/phantoms/<severity>/ (meta v2, размер, лендмарки)
  [2/4] sanity    — тождество и известный сдвиг для каждого метода, детерминизм
  [3/4] benchmark — все пайплайны на каждой паре; пара загружается один раз
  [4/4] analysis  — сводки, эффективность, ранжирование, тесты, feature-эффект, отчёт

Запуск из корня проекта:
  make main                                   # все пайплайны из PIPELINES
  make main ARGS="--quick"                    # быстрый прогон
  make main ARGS="--methods hybrid_bspline --levels easy --n 1 --no-sanity"
"""
import argparse
import json
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import shift as nd_shift

from modules.io_utils import load_sample
from modules.registration import PIPELINE_STEPS, PIPELINES, RegistrationMethods

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PHANTOMS_ROOT = PROJECT_ROOT / "resources" / "phantoms"
REPORT_DIR = PROJECT_ROOT / "report"
QUICK_DIR = REPORT_DIR / "quick"

LEVELS = ("easy", "medium", "hard")
N_PER_LEVEL = 20
VOLUME_SIZE = 128
META_VERSION = 2
META_KEYS = ("meta_version", "volume_size", "seed", "region",
             "ct_landmarks", "mri_landmarks")
METHODS = tuple(PIPELINES)
QUICK_METHODS = ("none", "intensity_mi", "hybrid_mi")
QUICK_N = 3

METRIC_BINS = 32
BODY_THR = 0.02
MIN_MASK_VOXELS = 1000
SUCCESS_TOL = 2.0          # вокселей; порог «успеха» пары — произвольный (см. LIMITATIONS)
MIN_SUCCESS_RATE = 0.8     # доля успешных пар для «надёжного» метода на уровне
TOP_N = 5
ALPHA = 0.05
EFF_EPS = 1e-3
FEAT_TOL = 0.5             # вокселей; порог «помог / навредил» для feature-эффекта
REF_METHODS = ("none", "intensity_mi")
HYBRID_BASE = {
    "hybrid_mi": "intensity_mi",
    "hybrid_mi_fast": "intensity_mi_fast",
    "hybrid_mi_gated": "intensity_mi",
    "hybrid_ncc": "intensity_ncc",
}

SANITY_REF_LEVEL = "medium"
SANITY_ID_TOL = 0.5
SANITY_SHIFT = (3.0, -2.0, 4.0)   # ZYX, вокселей
SANITY_SHIFT_TOL = 1.0
DETERMINISM_TOL = 1e-6
SANITY_TIME_WARN = 60.0

LIMITATIONS = [
    "Синтетические данные: геометрия и контраст смоделированы, не равны клиническим.",
    f"Размер {VOLUME_SIZE}³ (бенчмарк); результаты не переносятся напрямую на 256/512.",
    "Feature-based — 3D-аналог SIFT/ORB (blob_log + градиентный дескриптор), не оригинальный SIFT.",
    "Время измерено однократно на пару, на одной машине; разброс времени не оценён.",
    "BSpline: TRE считается через обратное преобразование (неподвижная точка), возможно смещение.",
    "E и E_adj — авторская конструкция; ненадёжный на уровне метод получает E = 0.",
    f"Порог успеха SUCCESS_TOL = {SUCCESS_TOL:g} вокс. и MIN_SUCCESS_RATE = {MIN_SUCCESS_RATE} произвольны.",
    "Ограничение step_max_s может обрывать оптимизатор; такие случаи помечены time_limit в *_stop.",
    "Гейт feature-шага по MI — эвристика; сравнивается с негейтованным вариантом.",
    "Лендмарки в meta предполагаются в порядке ZYX (N, 3).",
]


# ----------------------------------------------------------------- аргументы

def parse_args():
    ap = argparse.ArgumentParser(description="Бенчмарк регистрации КТ -> МРТ")
    ap.add_argument("--n", type=int, default=None, help=f"пар на уровень (1..{N_PER_LEVEL})")
    ap.add_argument("--levels", default=",".join(LEVELS), help="уровни через запятую")
    ap.add_argument("--methods", default=None, help="'all' или список через запятую")
    ap.add_argument("--exclude", default="", help="исключить методы через запятую")
    ap.add_argument("--no-sanity", action="store_true", help="пропустить sanity")
    ap.add_argument("--quick", action="store_true", help="быстрый прогон в report/quick/")
    return ap.parse_args()


def resolve_methods(spec, exclude):
    names = list(PIPELINES) if spec.strip().lower() == "all" else \
        [x.strip() for x in spec.split(",") if x.strip()]
    unknown = [m for m in names if m not in PIPELINES]
    if unknown:
        raise SystemExit(f"неизвестные методы: {unknown}; доступны: {list(PIPELINES)}")
    ex = {x.strip() for x in exclude.split(",") if x.strip()}
    methods = tuple(m for m in names if m not in ex)
    if not methods:
        raise SystemExit("список методов пуст")
    return methods


# ----------------------------------------------------------------- данные

def _load_meta(path):
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def preflight(levels, n):
    problems = []
    for sev in levels:
        base = PHANTOMS_ROOT / sev
        for i in range(n):
            name = f"{i:04d}.nii.gz"
            for sub in ("CT", "MR"):
                if not (base / sub / name).exists():
                    problems.append(f"{sev}: нет {sub}/{name}")
            mp = base / "meta" / f"{i:04d}.npz"
            if not mp.exists():
                problems.append(f"{sev}: нет meta/{i:04d}.npz")
                continue
            meta = _load_meta(mp)
            missing = [k for k in META_KEYS if k not in meta]
            if missing:
                problems.append(f"{sev}/{i:04d}: нет ключей {missing}")
                continue
            if int(meta["meta_version"]) != META_VERSION:
                problems.append(f"{sev}/{i:04d}: meta_version != {META_VERSION}")
            if int(meta["volume_size"]) != VOLUME_SIZE:
                problems.append(f"{sev}/{i:04d}: volume_size != {VOLUME_SIZE}")
            for k in ("ct_landmarks", "mri_landmarks"):
                a = np.asarray(meta[k])
                if a.ndim != 2 or a.shape[1] != 3:
                    problems.append(f"{sev}/{i:04d}: {k} имеет форму {a.shape}, ожидалось (N, 3)")
    if problems:
        head = "\n  ".join(problems[:10])
        more = f"\n  ... ещё {len(problems) - 10}" if len(problems) > 10 else ""
        raise SystemExit(f"данные не готовы:\n  {head}{more}\n"
                         f"Сгенерируйте заново: make generate_phantoms")
    s = load_sample(PHANTOMS_ROOT / levels[0], 0, load_labels=False)
    shape = (VOLUME_SIZE,) * 3
    if s["ct"].shape != shape or s["mri"].shape != shape:
        raise SystemExit(f"форма томов {s['ct'].shape}/{s['mri'].shape}, ожидалось {shape}")
    print(f"данные: OK ({n} пар на уровень, {VOLUME_SIZE}³, уровни: {', '.join(levels)})")


def load_pair(base, idx):
    s = load_sample(base, idx, load_labels=False)
    meta = _load_meta(base / "meta" / f"{idx:04d}.npz")
    return {
        "ct": s["ct"],
        "mri": s["mri"],
        "region": str(meta["region"]),
        "ct_lm": np.asarray(meta["ct_landmarks"], float).reshape(-1, 3),
        "mri_lm": np.asarray(meta["mri_landmarks"], float).reshape(-1, 3),
    }


def to_reg_pair(p):
    """fixed = МРТ, moving = КТ."""
    return {"fixed": p["mri"], "moving": p["ct"],
            "fixed_landmarks": p["mri_lm"], "moving_landmarks": p["ct_lm"]}


def evaluate(p, out):
    fixed, warped = p["mri"], out["warped"]
    tre = RegistrationMethods.compute_tre(p["mri_lm"], p["ct_lm"], out["chain"])
    mask = RegistrationMethods.body_mask(fixed, warped, BODY_THR)
    mask = mask if mask.sum() >= MIN_MASK_VOXELS else None
    return {
        **tre,
        "success": bool(tre["tre_mean"] <= SUCCESS_TOL),
        "ncc": RegistrationMethods.compute_ncc(fixed, warped, mask),
        "mi": RegistrationMethods.compute_mi(fixed, warped, METRIC_BINS, mask),
        "nmi": RegistrationMethods.compute_nmi(fixed, warped, METRIC_BINS, mask),
    }


# ----------------------------------------------------------------- sanity

def run_sanity(methods, levels):
    sev = SANITY_REF_LEVEL if SANITY_REF_LEVEL in levels else levels[0]
    p = load_pair(PHANTOMS_ROOT / sev, 0)
    fixed, lm = p["mri"], p["mri_lm"]
    shift = np.asarray(SANITY_SHIFT, float)
    moved = nd_shift(fixed, shift, order=1, mode="nearest").astype(np.float32)
    ident = {"fixed": fixed, "moving": fixed,
             "fixed_landmarks": lm, "moving_landmarks": lm}
    shifted = {"fixed": fixed, "moving": moved,
               "fixed_landmarks": lm, "moving_landmarks": lm + shift}
    print(f"уровень {sev}, пара 0000, сдвиг ZYX {SANITY_SHIFT}, |s| = {np.linalg.norm(shift):.3f}")

    engine = RegistrationMethods()
    rows = []
    for m in methods:
        run = engine.pipeline(m)
        t0 = time.perf_counter()
        o_id = run(ident)
        t_id = time.perf_counter() - t0
        tre_id = RegistrationMethods.compute_tre(lm, lm, o_id["chain"])["tre_mean"]

        t0 = time.perf_counter()
        o_s1 = run(shifted)
        t_s = time.perf_counter() - t0
        o_s2 = run(shifted)
        tre_s = RegistrationMethods.compute_tre(lm, lm + shift, o_s1["chain"])["tre_mean"]
        ncc_s = RegistrationMethods.compute_ncc(fixed, o_s1["warped"])
        det = float(np.max(np.abs(o_s1["warped"] - o_s2["warped"])))

        if m == "none":
            status = "baseline"
        else:
            status = "OK" if (tre_id <= SANITY_ID_TOL and tre_s <= SANITY_SHIFT_TOL) else "FAIL"
        notes = []
        if det > DETERMINISM_TOL:
            notes.append("недетерм.")
        if t_s > SANITY_TIME_WARN:
            notes.append("медленно")

        rows.append({"method": m, "level": sev,
                     "tre_identity": tre_id, "t_identity_s": round(t_id, 3),
                     "tre_shift": tre_s, "t_shift_s": round(t_s, 3),
                     "ncc_shift": ncc_s, "det_maxdiff": det,
                     "status": status, "notes": " ".join(notes)})
        print(f"    {m:<18} id: TRE={tre_id:6.3f} ({t_id:6.2f} с) | "
              f"shift: TRE={tre_s:6.3f} NCC={ncc_s:6.3f} ({t_s:6.2f} с) | "
              f"det={det:.1e} | {status} {' '.join(notes)}")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- benchmark

def run_benchmark(methods, levels, n):
    engine = RegistrationMethods()
    runners = {m: engine.pipeline(m) for m in methods}
    rows = []
    for sev in levels:
        base = PHANTOMS_ROOT / sev
        for i in range(n):
            p = load_pair(base, i)
            reg_pair = to_reg_pair(p)
            print(f"[{sev}] пара {i:04d} ({p['region']})")
            for m in methods:
                t0 = time.perf_counter()
                out = runners[m](reg_pair)
                dt = time.perf_counter() - t0
                ev = evaluate(p, out)
                row = {"method": m, "level": sev, "pair": i, "region": p["region"],
                       "time_s": round(dt, 4), **ev, **out["info"]}
                rows.append(row)
                mark = "OK" if ev["success"] else "--"
                print(f"    {m:<18} {dt:8.2f} с  TRE={ev['tre_mean']:7.3f}  "
                      f"NCC={ev['ncc']:7.3f}  {mark}")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- анализ: сводки

def _spearman(sub):
    x = sub["time_s"].to_numpy(float)
    y = sub["tre_mean"].to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return 0.0, 1.0
    rho, p = stats.spearmanr(x[ok], y[ok])
    return float(rho), float(p)


def _holm(ps):
    p = np.asarray(ps, float)
    out = np.full(len(p), np.nan)
    idx = np.where(~np.isnan(p))[0]
    if idx.size == 0:
        return list(out)
    order = idx[np.argsort(p[idx])]
    m = len(order)
    running = 0.0
    for k, j in enumerate(order):
        running = max(running, min(1.0, (m - k) * p[j]))
        out[j] = running
    return list(out)


def summarize(df, by_level):
    keys = ["level", "method"] if by_level else ["method"]
    d = df.copy()
    fa = d["feature_applied"] if "feature_applied" in d.columns \
        else pd.Series(False, index=d.index)
    d["_fa"] = fa.fillna(False).astype(float)
    s = d.groupby(keys, sort=False).agg(
        n=("tre_mean", "size"),
        time_med=("time_s", "median"),
        tre_med=("tre_mean", "median"),
        tre_p90=("tre_mean", lambda x: float(np.nanpercentile(x, 90))),
        success_rate=("success", "mean"),
        ncc_mean=("ncc", "mean"),
        mi_mean=("mi", "mean"),
        nmi_mean=("nmi", "mean"),
        feature_rate=("_fa", "mean"),
    ).reset_index()
    has_feat = s["method"].map(
        lambda m: any(x.startswith("feature") for x in PIPELINE_STEPS.get(m, ())))
    s.loc[~has_feat, "feature_rate"] = np.nan
    return s


def add_gain(s, by_level):
    """gain_vs_none: выигрыш медианы TRE относительно none;
    gain_per_s: этот выигрыш на секунду дополнительного времени относительно none."""
    s = s.copy()
    s["gain_vs_none"] = np.nan
    s["gain_per_s"] = np.nan
    none = s[s["method"] == "none"]
    for idx in s.index:
        if s.at[idx, "method"] == "none":
            continue
        q = none
        if by_level:
            q = q[q["level"] == s.at[idx, "level"]]
        if q.empty:
            continue
        gain = float(q["tre_med"].iloc[0] - s.at[idx, "tre_med"])
        s.at[idx, "gain_vs_none"] = gain
        extra_t = float(s.at[idx, "time_med"] - q["time_med"].iloc[0])
        if extra_t > 0:
            s.at[idx, "gain_per_s"] = gain / extra_t
    return s


def efficiency(df, s_lvl, levels_present):
    """E = гармоническое среднее acc и spd относительно лучших НАДЁЖНЫХ методов уровня.
    acc = (ref_tre + EPS)/(tre + EPS), spd = (ref_time + EPS)/(time + EPS).
    pen = rho Спирмена (время–TRE), если p < ALPHA и rho > 0; E_adj = E·(1 − pen).
    Ненадёжный на уровне метод: E = 0."""
    rows = []
    for lvl in levels_present:
        sub = s_lvl[s_lvl["level"] == lvl]
        rel = sub[(sub["method"] != "none") & (sub["success_rate"] >= MIN_SUCCESS_RATE)]
        ref_tre = float(rel["tre_med"].min()) if len(rel) else np.nan
        ref_t = float(rel["time_med"].min()) if len(rel) else np.nan
        rel_set = set(rel["method"])
        for _, r in sub.iterrows():
            m = r["method"]
            if m in rel_set:
                acc = (ref_tre + EFF_EPS) / (r["tre_med"] + EFF_EPS)
                spd = (ref_t + EFF_EPS) / (r["time_med"] + EFF_EPS)
                E = 2 * acc * spd / (acc + spd)
                rho, p = _spearman(df[(df["level"] == lvl) & (df["method"] == m)])
                pen = rho if (p < ALPHA and rho > 0) else 0.0
                reliable = True
            else:
                acc = spd = np.nan
                E = 0.0
                pen = 0.0
                reliable = False
            rows.append({"level": lvl, "method": m, "reliable": reliable,
                         "acc": acc, "spd": spd, "E": E, "pen": pen,
                         "E_adj": E * (1 - pen)})
    return pd.DataFrame(rows)


def build_ranking(s_lvl, eff, s_all, levels_present):
    rows = []

    def add(scope, cat, sub, col):
        for k, (_, r) in enumerate(sub.head(TOP_N).iterrows(), 1):
            rows.append({"scope": scope, "category": cat, "rank": k,
                         "method": r["method"], "value": float(r[col])})

    for lvl in levels_present:
        rel = s_lvl[(s_lvl["level"] == lvl) & (s_lvl["method"] != "none")
                    & (s_lvl["success_rate"] >= MIN_SUCCESS_RATE)]
        add(lvl, "скорость (time_med, с)", rel.sort_values("time_med"), "time_med")
        add(lvl, "точность (tre_med, вокс.)", rel.sort_values("tre_med"), "tre_med")
        e = eff[(eff["level"] == lvl) & (eff["reliable"])]
        add(lvl, "E_adj", e.sort_values("E_adj", ascending=False), "E_adj")

    cand = s_all[s_all["method"] != "none"]
    add("ALL", "точность (tre_med, вокс.)", cand.sort_values("tre_med"), "tre_med")
    add("ALL", "E_adj (среднее по уровням)",
        cand.dropna(subset=["E_adj"]).sort_values("E_adj", ascending=False), "E_adj")
    add("ALL", "выигрыш TRE на доп. секунду",
        cand.dropna(subset=["gain_per_s"]).sort_values("gain_per_s", ascending=False),
        "gain_per_s")
    return pd.DataFrame(rows)


def paired_tests(df, levels_present):
    rows = []
    scopes = [(lvl, df[df["level"] == lvl]) for lvl in levels_present] + [("ALL", df)]
    for scope, sub in scopes:
        piv = sub.pivot_table(index=["level", "pair"], columns="method",
                              values="tre_mean", aggfunc="first")
        for ref in REF_METHODS:
            if ref not in piv.columns:
                continue
            fam = []
            for m in piv.columns:
                if m == ref:
                    continue
                d = piv[[m, ref]].dropna()
                md, p = np.nan, np.nan
                if len(d) >= 5:
                    diff = d[m] - d[ref]
                    md = float(np.median(diff))
                    if np.any(diff.to_numpy() != 0):
                        try:
                            p = float(stats.wilcoxon(d[m], d[ref]).pvalue)
                        except ValueError:
                            p = np.nan
                fam.append({"scope": scope, "ref": ref, "method": m,
                            "n": len(d), "median_delta": md, "p": p})
            for r, q in zip(fam, _holm([r["p"] for r in fam])):
                r["p_holm"] = q
                rows.append(r)
    return pd.DataFrame(rows)


def feature_effect(df):
    rows = []
    present = set(df["method"])
    for hyb, base in HYBRID_BASE.items():
        if hyb not in present or base not in present:
            continue
        h = df[df["method"] == hyb][["level", "pair", "tre_mean", "time_s", "feature_applied"]]
        b = df[df["method"] == base][["level", "pair", "tre_mean", "time_s"]].rename(
            columns={"tre_mean": "tre_base", "time_s": "time_base"})
        j = h.merge(b, on=["level", "pair"], how="inner")
        j["d_tre"] = j["tre_mean"] - j["tre_base"]
        j["d_time"] = j["time_s"] - j["time_base"]
        j["applied"] = j["feature_applied"].fillna(False).astype(bool)
        scopes = [(lvl, j[j["level"] == lvl]) for lvl in LEVELS if lvl in set(j["level"])]
        scopes.append(("ALL", j))
        for scope, sub in scopes:
            for app in (True, False):
                g = sub[sub["applied"] == app]
                if g.empty:
                    continue
                rows.append({
                    "hybrid": hyb, "base": base, "scope": scope, "applied": app,
                    "n": len(g), "applied_rate": float(sub["applied"].mean()),
                    "median_d_tre": float(g["d_tre"].median()),
                    "helped": int((g["d_tre"] < -FEAT_TOL).sum()),
                    "hurt": int((g["d_tre"] > FEAT_TOL).sum()),
                    "median_d_time": float(g["d_time"].median()),
                })
    return pd.DataFrame(rows)


def by_region(df):
    return df.groupby(["method", "region"]).agg(
        n=("tre_mean", "size"),
        tre_med=("tre_mean", "median"),
        success_rate=("success", "mean"),
        time_med=("time_s", "median"),
    ).reset_index()


def pipelines_table(methods):
    rows = []
    for m in PIPELINES:
        ov = PIPELINES[m][1]
        rows.append({"pipeline": m,
                     "steps": " → ".join(PIPELINE_STEPS[m]) or "—",
                     "overrides": "; ".join(f"{k}={v}" for k, v in ov.items()) or "—",
                     "in_run": m in methods})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- отчёт

def md_table(df, floatfmt=".3f"):
    if df.empty:
        return "_нет данных_"
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("—" if not np.isfinite(v) else format(v, floatfmt))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def draft_conclusions(s_all, s_lvl, levels_present, feat):
    out = []
    cand = s_all[s_all["method"] != "none"].sort_values("tre_med")
    if len(cand):
        b = cand.iloc[0]
        out.append(f"- Наибольшая точность на всём наборе: `{b['method']}` — медиана TRE "
                   f"{b['tre_med']:.2f} вокс., успешность {b['success_rate']:.0%}.")
    for lvl in levels_present:
        rel = s_lvl[(s_lvl["level"] == lvl) & (s_lvl["method"] != "none")
                    & (s_lvl["success_rate"] >= MIN_SUCCESS_RATE)]
        if rel.empty:
            out.append(f"- Уровень `{lvl}`: ни один метод не достигает надёжности "
                       f"{MIN_SUCCESS_RATE:.0%} при пороге {SUCCESS_TOL:g} вокс.")
            continue
        a = rel.sort_values("tre_med").iloc[0]
        f = rel.sort_values("time_med").iloc[0]
        out.append(f"- Уровень `{lvl}`: точнее всех `{a['method']}` (TRE {a['tre_med']:.2f}), "
                   f"быстрее всех надёжных `{f['method']}` ({f['time_med']:.2f} с).")
    if not feat.empty:
        for _, r in feat[(feat["scope"] == "ALL") & (feat["applied"])].iterrows():
            out.append(f"- Feature-шаг в `{r['hybrid']}` применён ({r['n']} пар): медиана "
                       f"ΔTRE {r['median_d_tre']:+.2f} вокс.; улучшил {r['helped']}, "
                       f"ухудшил {r['hurt']}.")
    out.append("- Причины расхождений (например, проигрыш NCC на КТ–МРТ) требуют отдельной "
               "проверки; этот черновик их не доказывает.")
    return out


def write_report(out_dir, tables, run_info, sanity_df):
    t = tables
    lines = [
        "# Отчёт бенчмарка регистрации КТ → МРТ (ТЕМА №11)",
        "",
        f"Сгенерировано: {datetime.now():%Y-%m-%d %H:%M:%S}",
        f"Уровни: {', '.join(run_info['levels'])}; пар на уровень: {run_info['n']}; "
        f"размер: {VOLUME_SIZE}³; методов: {len(run_info['methods'])}.",
        "",
        "## 1. Сводка по всем парам (ALL)", "",
        md_table(t["all_view"]), "",
        "## 2. По уровням", "",
        md_table(t["levels_view"]), "",
        "## 3. Эффективность", "",
        "E — гармоническое среднее точности и скорости относительно лучших надёжных методов уровня; "
        "E_adj = E·(1 − pen). Ненадёжный на уровне: E = 0.", "",
        md_table(t["eff"]), "",
        "## 4. Ранжирование", "",
        md_table(t["ranking"]), "",
        "## 5. Парные тесты (Wilcoxon, поправка Холма)", "",
        md_table(t["tests"]), "",
        "## 6. Эффект feature-шага на гибрид", "",
        "Δ = TRE(hybrid) − TRE(intensity) на той же паре. `applied` — feature-трансформация принята.", "",
        md_table(t["feat"]), "",
        "## 7. По регионам", "",
        md_table(t["region"]), "",
        "## 8. Пайплайны", "",
        md_table(t["pipelines"]), "",
    ]
    if sanity_df is not None:
        lines += ["## 9. Санити-проверка", "", md_table(sanity_df, floatfmt=".4g"), ""]
    lines += ["## 10. Выводы (черновик)", ""] + t["conclusions"] + [
        "", "## 11. Ограничения", ""] + [f"- {x}" for x in LIMITATIONS] + [""]
    (out_dir / "benchmark_report.md").write_text("\n".join(lines), encoding="utf-8")


def analyze(df, methods, levels, out_dir, sanity_df, run_info):
    levels_present = [lvl for lvl in levels if lvl in set(df["level"])]

    s_all = add_gain(summarize(df, by_level=False), by_level=False)
    s_lvl = add_gain(summarize(df, by_level=True), by_level=True)
    eff = efficiency(df, s_lvl, levels_present)
    eff_all = eff.groupby("method", sort=False).agg(
        E=("E", "mean"), E_adj=("E_adj", "mean")).reset_index()
    s_all = s_all.merge(eff_all, on="method", how="left")
    s_lvl = s_lvl.merge(eff[["level", "method", "E", "E_adj"]], on=["level", "method"], how="left")
    ranking = build_ranking(s_lvl, eff, s_all, levels_present)
    tests = paired_tests(df, levels_present)
    feat = feature_effect(df)
    region = by_region(df)
    pipes = pipelines_table(methods)
    conclusions = draft_conclusions(s_all, s_lvl, levels_present, feat)

    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "benchmark_results.csv", index=False, float_format="%.6g")
    s_all.to_csv(out_dir / "benchmark_summary.csv", index=False, float_format="%.6g")
    s_lvl.to_csv(out_dir / "benchmark_levels.csv", index=False, float_format="%.6g")
    eff.to_csv(out_dir / "benchmark_efficiency.csv", index=False, float_format="%.6g")
    ranking.to_csv(out_dir / "benchmark_ranking.csv", index=False, float_format="%.6g")
    tests.to_csv(out_dir / "benchmark_tests.csv", index=False, float_format="%.6g")
    feat.to_csv(out_dir / "benchmark_feature_effect.csv", index=False, float_format="%.6g")
    region.to_csv(out_dir / "benchmark_by_region.csv", index=False, float_format="%.6g")
    pipes.to_csv(out_dir / "benchmark_pipelines.csv", index=False)
    if sanity_df is not None:
        sanity_df.to_csv(out_dir / "benchmark_sanity.csv", index=False, float_format="%.6g")
    (out_dir / "benchmark_run.json").write_text(
        json.dumps(run_info, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    view_cols = ["method", "n", "time_med", "tre_med", "tre_p90", "success_rate",
                 "ncc_mean", "feature_rate", "gain_per_s", "E_adj"]
    tables = {
        "all_view": s_all[[c for c in view_cols if c in s_all.columns]],
        "levels_view": s_lvl[["level", "method", "n", "time_med", "tre_med",
                              "success_rate", "E_adj"]],
        "eff": eff,
        "ranking": ranking,
        "tests": tests,
        "feat": feat,
        "region": region,
        "pipelines": pipes,
        "conclusions": conclusions,
    }
    write_report(out_dir, tables, run_info, sanity_df)

    print("\nСВОДКА (ALL):")
    print(tables["all_view"].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nТОП по категориям:")
    for (scope, cat), g in ranking.groupby(["scope", "category"], sort=False):
        names = ", ".join(f"{r['method']} ({r['value']:.3f})" for _, r in g.iterrows())
        print(f"  [{scope}] {cat}: {names}")
    if not feat.empty:
        print("\nFEATURE-ЭФФЕКТ (ALL):")
        print(feat[feat["scope"] == "ALL"].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nОтчёт: {out_dir / 'benchmark_report.md'}")


# ----------------------------------------------------------------- main

def main():
    args = parse_args()
    quick = args.quick
    out_dir = QUICK_DIR if quick else REPORT_DIR
    levels = tuple(x.strip() for x in args.levels.split(",") if x.strip())
    bad_levels = [x for x in levels if x not in LEVELS]
    if bad_levels:
        raise SystemExit(f"неизвестные уровни: {bad_levels}; доступны: {LEVELS}")
    n = args.n if args.n is not None else (QUICK_N if quick else N_PER_LEVEL)
    if not 1 <= n <= N_PER_LEVEL:
        raise SystemExit(f"--n должен быть в диапазоне 1..{N_PER_LEVEL}")
    spec = args.methods or (",".join(QUICK_METHODS) if quick else "all")
    methods = resolve_methods(spec, args.exclude)
    print(f"методы ({len(methods)}): {', '.join(methods)}")

    timings = {}
    t_total = time.perf_counter()

    print("\n[1/4] preflight")
    t = time.perf_counter()
    preflight(levels, n)
    timings["preflight_s"] = round(time.perf_counter() - t, 2)

    sanity_df = None
    print("\n[2/4] sanity")
    if args.no_sanity:
        print("пропущен (--no-sanity)")
    else:
        t = time.perf_counter()
        sanity_df = run_sanity(methods, levels)
        timings["sanity_s"] = round(time.perf_counter() - t, 2)
        n_fail = int((sanity_df["status"] == "FAIL").sum())
        print(f"sanity: {len(sanity_df) - n_fail} OK/baseline, FAIL: {n_fail}; "
              f"время {timings['sanity_s']:.1f} с")

    print("\n[3/4] benchmark")
    t = time.perf_counter()
    df = run_benchmark(methods, levels, n)
    timings["benchmark_s"] = round(time.perf_counter() - t, 2)
    print(f"строк: {len(df)}; время бенчмарка {timings['benchmark_s']:.1f} с")

    print("\n[4/4] analysis")
    t = time.perf_counter()
    run_info = {
        "levels": list(levels), "n": n, "methods": list(methods), "quick": quick,
        "volume_size": VOLUME_SIZE, "success_tol": SUCCESS_TOL,
        "min_success_rate": MIN_SUCCESS_RATE, "config": asdict(RegistrationMethods().cfg),
    }
    analyze(df, methods, levels, out_dir, sanity_df, run_info)
    timings["analysis_s"] = round(time.perf_counter() - t, 2)
    timings["total_s"] = round(time.perf_counter() - t_total, 2)
    run_info["timings_s"] = timings
    (out_dir / "benchmark_run.json").write_text(
        json.dumps(run_info, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\nвсего: {timings['total_s']:.1f} с")


if __name__ == "__main__":
    main()