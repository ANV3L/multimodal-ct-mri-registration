"""Методы регистрации КТ (moving) на МРТ (fixed) для ТЕМА №11.

Соглашение о направлении (от него зависит TRE):
  * Каждое преобразование T_k отображает точки ФИКСИРОВАННОГО объёма в точки
    ПОДВИЖНОГО (как в SimpleITK): x_moving = T_k(x_fixed).
  * Цепочка [T_1, ..., T_k] даёт fixed -> moving как T_1 o ... o T_k.
    Лендмарки moving -> fixed отображаются обратными преобразованиями
    в порядке T_1^-1, затем T_2^-1, ... (см. TransformChain.map_points).
  * Внутри модуля координаты XYZ; TransformChain.map_points принимает и отдаёт ZYX.

Пайплайн: RegistrationMethods.pipeline(name) -> run(pair) -> {"chain", "warped", "info"}.
  pair: {"fixed", "moving"} — ZYX float32 в [0, 1].

Ограничения по стоимости:
  * BSpline: лимиты итераций и вычислений функции (bspline_iter, bspline_max_fev).
  * Любой вызов SimpleITK-регистрации: step_max_s секунд. По превышении оптимизатор
    останавливается (StopRegistration); причина пишется в *_stop с префиксом time_limit.

Гейт feature-шага (пайплайн hybrid_mi_gated, шаг feature_gated):
  трансформация принимается, только если MI(fixed, warped) выше MI(fixed, moving)
  на маске тела; иначе feature-шаг откатывается (info["gate"] = "rejected").
"""
from dataclasses import dataclass, replace
import time

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from skimage.feature import blob_log


@dataclass
class RegConfig:
    seed: int = 42
    # feature-based (3D-аналог SIFT/ORB)
    blob_min_sigma: float = 2.0
    blob_max_sigma: float = 6.0
    blob_num_sigma: int = 5
    blob_threshold: float = 0.05
    max_keypoints: int = 300
    patch_half: int = 8
    n_bins: int = 16
    ratio_thresh: float = 0.85
    ransac_iters: int = 2000
    inlier_thresh: float = 5.0      # вокселей
    min_inliers: int = 10
    # гейт feature-шага по MI
    gate_bins: int = 32
    gate_stride: int = 2            # подвыборка вокселей для MI гейта
    # intensity-based (rigid + affine)
    mi_bins: int = 50
    sampling: float = 0.2
    max_iter: int = 200
    shrink: tuple = (4, 2, 1)
    smooth: tuple = (2.0, 1.0, 0.0)
    # BSpline (жёстко ограничен по стоимости)
    bspline_mesh: int = 4           # узлов на ось = mesh + 3
    bspline_iter: int = 30          # итераций L-BFGS-B на уровень
    bspline_max_fev: int = 60       # вычислений функции на уровень
    bspline_sampling: float = 0.05  # доля вокселей для метрики
    bspline_shrink: tuple = (4, 2)  # без полного разрешения
    bspline_smooth: tuple = (2.0, 1.0)
    # ограничение времени одного вызова регистрации, сек.
    step_max_s: float = 60.0


_FAST = {"sampling": 0.05, "shrink": (4, 2), "smooth": (2.0, 1.0), "mi_bins": 32}

# name -> (шаги, переопределения RegConfig)
PIPELINES = {
    "none": ((), {}),
    "feature": (("feature",), {}),
    "intensity_mi": (("intensity_mi",), {}),
    "intensity_mi_fast": (("intensity_mi",), _FAST),
    "intensity_ncc": (("intensity_ncc",), {}),
    "hybrid_mi": (("feature", "intensity_mi"), {}),
    "hybrid_mi_fast": (("feature", "intensity_mi"), _FAST),
    "hybrid_mi_gated": (("feature_gated", "intensity_mi"), {}),
    "hybrid_ncc": (("feature", "intensity_ncc"), {}),
    "hybrid_bspline": (("feature", "intensity_mi", "bspline_mi"), {}),
}
PIPELINE_STEPS = {k: v[0] for k, v in PIPELINES.items()}


# ----------------------------------------------------------------- преобразования

def _inverse_fn(tx):
    """Функция x -> p, для которой tx(p) = x. Точная, если доступна GetInverse."""
    try:
        inv = tx.GetInverse()
    except (RuntimeError, AttributeError, TypeError):
        inv = None
    if inv is not None:
        return lambda x: np.asarray(inv.TransformPoint(tuple(map(float, x))), float)

    def iterate(x):  # неподвижная точка: p <- p + (x - tx(p)); для BSpline и др.
        x = np.asarray(x, float)
        p = x.copy()
        for _ in range(200):
            err = x - np.asarray(tx.TransformPoint(tuple(map(float, p))), float)
            p = p + err
            if np.linalg.norm(err) < 1e-7:
                break
        return p
    return iterate


class TransformChain:
    """Цепочка преобразований fixed -> moving. map_points: лендмарки moving -> fixed."""

    def __init__(self):
        self._tx = []

    def append(self, tx):
        self._tx.append(tx)

    def __len__(self):
        return len(self._tx)

    def map_points(self, pts_zyx):
        pts = np.asarray(pts_zyx, dtype=float).reshape(-1, 3)
        xyz = pts[:, ::-1].copy()
        for tx in self._tx:
            inv = _inverse_fn(tx)
            xyz = np.array([inv(p) for p in xyz], dtype=float).reshape(-1, 3)
        return xyz[:, ::-1].copy()


# ----------------------------------------------------------------- служебные

def _to_sitk(arr):
    return sitk.GetImageFromArray(np.ascontiguousarray(arr, dtype=np.float32))


def _center_xyz(shape_zyx):
    return (np.asarray(shape_zyx[::-1], float) - 1.0) / 2.0


def _identity_tx(kind, center):
    if kind == "rigid":
        tx = sitk.VersorRigid3DTransform()
    elif kind == "affine":
        tx = sitk.AffineTransform(3)
    else:
        raise ValueError(f"неизвестный тип преобразования: {kind!r}")
    tx.SetCenter([float(v) for v in center])
    return tx


def _affine_from_rt(R, t, center):
    """Аффинное преобразование y = R x + t, заданное через центр c: y = A(x - c) + c + t_p."""
    R = np.asarray(R, float)
    c = np.asarray(center, float)
    tp = np.asarray(t, float) + R @ c - c
    tx = sitk.AffineTransform(3)
    tx.SetMatrix([float(v) for v in R.ravel()])
    tx.SetTranslation([float(v) for v in tp])
    tx.SetCenter([float(v) for v in c])
    return tx


def _downsample(vol, ds):
    if ds <= 1:
        return vol
    v = gaussian_filter(vol, sigma=ds / 2.0)
    return np.ascontiguousarray(v[::ds, ::ds, ::ds])


def _gradient(vol):
    s = gaussian_filter(vol.astype(np.float32), sigma=1.0)
    return np.stack(np.gradient(s), axis=-1).astype(np.float32)  # (Z, Y, X, 3)


def _sphere_dirs(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi),
                     np.sin(theta) * np.sin(phi),
                     np.cos(phi)], axis=1)


def _flat(a, b, mask=None):
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    if mask is not None:
        m = np.asarray(mask, bool).ravel()
        a, b = a[m], b[m]
    return a, b


def _entropy(p):
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


# ----------------------------------------------------------------- класс методов

class RegistrationMethods:
    def __init__(self, cfg=None):
        self.cfg = cfg or RegConfig()

    # ---- пайплайны

    def pipeline(self, name):
        if name not in PIPELINES:
            raise KeyError(f"неизвестный пайплайн {name!r}; доступны: {list(PIPELINES)}")
        steps, overrides = PIPELINES[name]
        engine = RegistrationMethods(replace(self.cfg, **overrides)) if overrides else self

        def run(pair):
            st = engine._init_state(pair)
            for s in steps:
                engine._run_step(s, st)
            return engine.finalize(st)

        run.__name__ = f"pipeline_{name}"
        return run

    def _init_state(self, pair):
        fixed = np.ascontiguousarray(pair["fixed"], dtype=np.float32)
        moving = np.ascontiguousarray(pair["moving"], dtype=np.float32)
        return {**pair,
                "fixed": fixed,
                "moving": moving,
                "fixed_s": _to_sitk(fixed),
                "moving_cur": _to_sitk(moving),
                "chain": TransformChain(),
                "info": {}}

    def _run_step(self, name, st):
        t0 = time.perf_counter()
        if name == "feature":
            self.step_feature(st, gated=False)
        elif name == "feature_gated":
            self.step_feature(st, gated=True)
        elif name == "intensity_mi":
            self.step_intensity_mi(st)
        elif name == "intensity_ncc":
            self.step_intensity_ncc(st)
        elif name == "bspline_mi":
            self.step_bspline(st, "mi")
        else:
            raise KeyError(f"неизвестный шаг: {name!r}")
        st["info"][f"t_{name}"] = round(time.perf_counter() - t0, 4)

    def finalize(self, st):
        warped = sitk.GetArrayFromImage(st["moving_cur"]).astype(np.float32)
        return {"chain": st["chain"], "warped": warped, "info": dict(st["info"])}

    @staticmethod
    def _apply(st, tx):
        st["moving_cur"] = sitk.Resample(st["moving_cur"], st["fixed_s"], tx,
                                         sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        st["chain"].append(tx)

    @staticmethod
    def _log(st, label, inf):
        st["info"][f"{label}_iter"] = inf["iter"]
        st["info"][f"{label}_value"] = inf["value"]
        st["info"][f"{label}_stop"] = inf["stop"]

    # ---- шаги

    def step_feature(self, st, gated=False):
        moving_now = sitk.GetArrayFromImage(st["moving_cur"])
        tx, info = self.feature_transform(st["fixed"], moving_now)
        if tx is not None and gated:
            tx = self._gate(st, tx, moving_now, info)
        info["feature_applied"] = tx is not None
        st["info"].update(info)
        if tx is not None:
            self._apply(st, tx)

    def _gate(self, st, tx, moving_now, info):
        """Принять трансформацию, только если MI на маске тела вырос."""
        before = self._gate_mi(st["fixed"], moving_now)
        warped = sitk.Resample(st["moving_cur"], st["fixed_s"], tx,
                               sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        after = self._gate_mi(st["fixed"], sitk.GetArrayFromImage(warped))
        info["gate_mi_before"] = round(before, 5)
        info["gate_mi_after"] = round(after, 5)
        if after > before:
            info["gate"] = "accepted"
            return tx
        info["gate"] = "rejected"
        return None

    def _gate_mi(self, fixed, moving):
        s = self.cfg.gate_stride
        f = fixed[::s, ::s, ::s]
        m = moving[::s, ::s, ::s]
        mask = self.body_mask(f, m)
        return self.compute_mi(f, m, bins=self.cfg.gate_bins, mask=mask)

    def step_intensity_mi(self, st):
        self._intensity(st, "mi")

    def step_intensity_ncc(self, st):
        self._intensity(st, "ncc")

    def step_bspline(self, st, metric="mi"):
        init = sitk.BSplineTransformInitializer(st["fixed_s"], [int(self.cfg.bspline_mesh)] * 3)
        tx, inf = self._register(st, init, metric, bspline=True)
        self._apply(st, tx)
        self._log(st, f"bspline_{metric}", inf)

    def _intensity(self, st, metric):
        center = _center_xyz(st["fixed"].shape)
        for kind in ("rigid", "affine"):
            tx, inf = self._register(st, _identity_tx(kind, center), metric)
            self._apply(st, tx)
            self._log(st, f"{kind}_{metric}", inf)

    def _register(self, st, init, metric, bspline=False):
        cfg = self.cfg
        reg = sitk.ImageRegistrationMethod()
        if metric == "mi":
            reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=cfg.mi_bins)
        elif metric == "ncc":
            reg.SetMetricAsCorrelation()
        else:
            raise ValueError(f"неизвестная метрика: {metric!r}")

        sampling = cfg.bspline_sampling if bspline else cfg.sampling
        reg.SetMetricSamplingStrategy(reg.RANDOM)
        reg.SetMetricSamplingPercentage(sampling, cfg.seed)
        reg.SetInterpolator(sitk.sitkLinear)

        if bspline:
            # Лимиты по итерациям И по вычислениям функции: иначе line search
            # внутри L-BFGS-B может занять тысячи вычислений метрики.
            reg.SetOptimizerAsLBFGSB(
                gradientConvergenceTolerance=1e-5,
                numberOfIterations=int(cfg.bspline_iter),
                maximumNumberOfCorrections=5,
                maximumNumberOfFunctionEvaluations=int(cfg.bspline_max_fev),
                costFunctionConvergenceFactor=1e9,
            )
            shrink, smooth = cfg.bspline_shrink, cfg.bspline_smooth
        else:
            reg.SetOptimizerAsRegularStepGradientDescent(
                learningRate=1.0, minStep=1e-4, numberOfIterations=cfg.max_iter,
                relaxationFactor=0.5)
            reg.SetOptimizerScalesFromPhysicalShift()
            shrink, smooth = cfg.shrink, cfg.smooth

        reg.SetShrinkFactorsPerLevel([int(s) for s in shrink])
        reg.SetSmoothingSigmasPerLevel([float(s) for s in smooth])
        reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOff()
        reg.SetInitialTransform(init, inPlace=False)

        # Ограничение времени: по превышении оптимизатор останавливается на текущей итерации.
        limit = {"hit": False}
        t_start = time.perf_counter()

        def _guard():
            if time.perf_counter() - t_start > cfg.step_max_s:
                limit["hit"] = True
                reg.StopRegistration()

        reg.AddCommand(sitk.sitkIterationEvent, _guard)

        tx = reg.Execute(st["fixed_s"], st["moving_cur"])
        stop = reg.GetOptimizerStopConditionDescription()
        if limit["hit"]:
            stop = f"time_limit({cfg.step_max_s:g}s): {stop}"
        return tx, {
            "iter": reg.GetOptimizerIteration(),
            "value": reg.GetMetricValue(),
            "stop": stop,
        }

    # ---- feature-based

    def feature_transform(self, fixed, moving):
        """Жёсткая оценка fixed -> moving по ключевым точкам. Возвращает (tx | None, info)."""
        cfg = self.cfg
        ds = max(1, min(fixed.shape) // 128)
        f = _downsample(fixed, ds)
        m = _downsample(moving, ds)
        info = {"ds": ds, "kp_fixed": 0, "kp_moving": 0,
                "matches": 0, "inliers": 0, "feature_ok": False}

        kf = self.detect_keypoints(f)
        km = self.detect_keypoints(m)
        info["kp_fixed"], info["kp_moving"] = int(len(kf)), int(len(km))
        if len(kf) < 4 or len(km) < 4:
            return None, info

        df = self.extract_descriptors(_gradient(f), kf)
        dm = self.extract_descriptors(_gradient(m), km)
        pairs = self.match_descriptors(df, dm)
        info["matches"] = int(len(pairs))
        if len(pairs) < cfg.min_inliers:
            return None, info

        src = kf[pairs[:, 0]][:, ::-1].astype(float) * ds   # fixed, XYZ
        dst = km[pairs[:, 1]][:, ::-1].astype(float) * ds   # moving, XYZ
        R, t, mask = self.ransac_rigid(src, dst)
        info["inliers"] = int(mask.sum())
        if R is None:
            return None, info
        info["feature_ok"] = True
        return _affine_from_rt(R, t, _center_xyz(fixed.shape)), info

    def detect_keypoints(self, vol):
        """Центры блобов (ZYX, int), с отсечением краёв и подвыборкой."""
        cfg = self.cfg
        blobs = blob_log(np.asarray(vol, np.float32),
                         min_sigma=cfg.blob_min_sigma, max_sigma=cfg.blob_max_sigma,
                         num_sigma=cfg.blob_num_sigma, threshold=cfg.blob_threshold)
        blobs = np.asarray(blobs, float).reshape(-1, 4)
        if len(blobs) == 0:
            return np.zeros((0, 3), dtype=int)
        pts = np.round(blobs[:, :3]).astype(int)
        h = cfg.patch_half
        shape = np.asarray(vol.shape)
        inside = np.all((pts >= h) & (pts < shape - h), axis=1)
        pts = pts[inside]
        if len(pts) > cfg.max_keypoints:
            rng = np.random.default_rng(cfg.seed)
            pts = pts[np.sort(rng.choice(len(pts), cfg.max_keypoints, replace=False))]
        return pts

    def extract_descriptors(self, grad, pts):
        """Гистограмма направлений градиента в окрестности точки.

        Не инвариантна к повороту: деградация при больших углах — результат эксперимента.
        """
        cfg = self.cfg
        h = cfg.patch_half
        dirs = _sphere_dirs(cfg.n_bins)
        ax = np.arange(-h, h + 1)
        offs = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), axis=-1).reshape(-1, 3)
        w = np.exp(-0.5 * (np.linalg.norm(offs, axis=1) / (h / 2.0)) ** 2)
        desc = np.zeros((len(pts), cfg.n_bins), dtype=np.float64)
        for k, p in enumerate(pts):
            idx = offs + p
            g = grad[idx[:, 0], idx[:, 1], idx[:, 2]]
            mag = np.linalg.norm(g, axis=1)
            unit = g / np.maximum(mag, 1e-12)[:, None]
            b = np.argmax(np.abs(unit @ dirs.T), axis=1)
            hist = np.bincount(b, weights=mag * w, minlength=cfg.n_bins)
            nrm = np.linalg.norm(hist)
            desc[k] = hist / nrm if nrm > 0 else hist
        return desc

    def match_descriptors(self, df, dm):
        """Ratio test: пары (i в df, j в dm)."""
        if len(df) == 0 or len(dm) < 2:
            return np.zeros((0, 2), dtype=int)
        tree = cKDTree(dm)
        dist, nn = tree.query(df, k=2)
        ok = dist[:, 0] < self.cfg.ratio_thresh * dist[:, 1]
        i = np.nonzero(ok)[0]
        return np.stack([i, nn[ok, 0]], axis=1)

    @staticmethod
    def kabsch(src, dst):
        """R, t такие, что dst ≈ R·src + t."""
        src = np.asarray(src, float)
        dst = np.asarray(dst, float)
        sc, dc = src.mean(axis=0), dst.mean(axis=0)
        H = (src - sc).T @ (dst - dc)
        U, _, Vt = np.linalg.svd(H)
        d = np.sign(np.linalg.det(Vt.T @ U.T))
        D = np.diag([1.0, 1.0, d if d != 0 else 1.0])
        R = Vt.T @ D @ U.T
        t = dc - R @ sc
        return R, t

    def ransac_rigid(self, src, dst):
        """(R, t, mask) или (None, None, mask), если инлаеров меньше min_inliers."""
        cfg = self.cfg
        n = len(src)
        best = np.zeros(n, dtype=bool)
        if n < 3:
            return None, None, best
        rng = np.random.default_rng(cfg.seed)
        for _ in range(cfg.ransac_iters):
            s = rng.choice(n, 3, replace=False)
            R, t = self.kabsch(src[s], dst[s])
            res = np.linalg.norm(src @ R.T + t - dst, axis=1)
            mask = res < cfg.inlier_thresh
            if mask.sum() > best.sum():
                best = mask
        if best.sum() < cfg.min_inliers:
            return None, None, best
        R, t = self.kabsch(src[best], dst[best])
        res = np.linalg.norm(src @ R.T + t - dst, axis=1)
        return R, t, res < cfg.inlier_thresh

    # ---- метрики

    @staticmethod
    def compute_tre(fixed_lm, moving_lm, chain):
        fixed_lm = np.asarray(fixed_lm, float).reshape(-1, 3)
        if len(fixed_lm) == 0:
            return {"tre_mean": np.nan, "tre_median": np.nan, "tre_max": np.nan}
        mapped = chain.map_points(moving_lm)
        d = np.linalg.norm(mapped - fixed_lm, axis=1)
        return {"tre_mean": float(d.mean()),
                "tre_median": float(np.median(d)),
                "tre_max": float(d.max())}

    @staticmethod
    def compute_ncc(a, b, mask=None):
        x, y = _flat(a, b, mask)
        if x.size == 0:
            return 0.0
        x = x - x.mean()
        y = y - y.mean()
        den = np.sqrt(np.sum(x * x) * np.sum(y * y))
        return float(np.sum(x * y) / den) if den > 0 else 0.0

    @staticmethod
    def _entropies(a, b, bins, mask=None):
        x, y = _flat(a, b, mask)
        if x.size == 0:
            return 0.0, 0.0, 0.0
        h, _, _ = np.histogram2d(np.clip(x, 0, 1), np.clip(y, 0, 1),
                                 bins=bins, range=[[0, 1], [0, 1]])
        p = h / h.sum()
        return _entropy(p.sum(axis=1)), _entropy(p.sum(axis=0)), _entropy(p.ravel())

    @staticmethod
    def compute_mi(a, b, bins=32, mask=None):
        hx, hy, hxy = RegistrationMethods._entropies(a, b, bins, mask)
        return float(hx + hy - hxy)

    @staticmethod
    def compute_nmi(a, b, bins=32, mask=None):
        hx, hy, hxy = RegistrationMethods._entropies(a, b, bins, mask)
        return float((hx + hy) / hxy) if hxy > 0 else 0.0

    @staticmethod
    def body_mask(fixed, warped, thr=0.02):
        return (np.asarray(fixed) > thr) | (np.asarray(warped) > thr)