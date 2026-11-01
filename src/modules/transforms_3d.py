import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter, map_coordinates, zoom


SEVERITY_PRESETS = {
    "easy":   dict(max_rotation_deg=3.0, max_translation_frac=0.015, max_scale_delta=0.02, max_shear=0.01, elastic_alpha=1.0),
    "medium": dict(max_rotation_deg=8.0, max_translation_frac=0.04,  max_scale_delta=0.04, max_shear=0.03, elastic_alpha=2.5),
    "hard":   dict(max_rotation_deg=15.0, max_translation_frac=0.08, max_scale_delta=0.08, max_shear=0.06, elastic_alpha=5.0),
}


def _upsample_field(coarse: np.ndarray, target_shape: tuple) -> np.ndarray:
    factors = tuple(t / c for t, c in zip(target_shape, coarse.shape))
    up = zoom(coarse, zoom=factors, order=1)
    if up.shape == target_shape:
        return up.astype(np.float32, copy=False)
    out = np.zeros(target_shape, dtype=np.float32)
    slices = tuple(slice(0, min(u, t)) for u, t in zip(up.shape, target_shape))
    out[slices] = up[slices]
    return out


class MisalignedPairGenerator:
    def __init__(self, max_rotation_deg=8.0, max_translation_frac=0.04,
                 max_scale_delta=0.04, max_shear=0.03,
                 apply_elastic=True, elastic_alpha=2.5, elastic_sigma_frac=0.04,
                 interp_order=1, seed=123):
        self.max_rotation_deg = max_rotation_deg
        self.max_translation_frac = max_translation_frac
        self.max_scale_delta = max_scale_delta
        self.max_shear = max_shear
        self.apply_elastic = apply_elastic
        self.elastic_alpha = elastic_alpha
        self.elastic_sigma_frac = elastic_sigma_frac
        self.interp_order = interp_order
        self.seed = seed

    @classmethod
    def from_severity(cls, severity: str, seed=123, apply_elastic=True):
        params = SEVERITY_PRESETS[severity]
        return cls(apply_elastic=apply_elastic, seed=seed, **params)

    @staticmethod
    def _rot_matrices(ax, ay, az):
        cx, sx = np.cos(ax), np.sin(ax)
        cy, sy = np.cos(ay), np.sin(ay)
        cz, sz = np.cos(az), np.sin(az)
        Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        return Rz @ Ry @ Rx

    def _random_affine_matrix(self, shape, rng):
        angles = np.radians(rng.uniform(-self.max_rotation_deg, self.max_rotation_deg, size=3))
        R = self._rot_matrices(*angles)
        S = np.diag(1.0 + rng.uniform(-self.max_scale_delta, self.max_scale_delta, size=3))
        shear = rng.uniform(-self.max_shear, self.max_shear, size=6)
        Sh = np.eye(3)
        Sh[0, 1], Sh[0, 2] = shear[0], shear[1]
        Sh[1, 0], Sh[1, 2] = shear[2], shear[3]
        Sh[2, 0], Sh[2, 1] = shear[4], shear[5]
        linear = Sh @ R @ S
        translation = rng.uniform(-self.max_translation_frac, self.max_translation_frac, size=3) * shape
        return linear, translation

    @staticmethod
    def _matrix4(linear, translation, center):
        M = np.eye(4, dtype=np.float64)
        M[:3, :3] = linear
        M[:3, 3] = center - linear @ center + translation
        return M

    def _apply_affine_to_volume(self, volume, linear, translation, center, order=None, cval=0.0):
        order = self.interp_order if order is None else order
        inv_linear = np.linalg.inv(linear)
        offset = center - inv_linear @ (center + translation)
        out = affine_transform(
            volume, matrix=inv_linear, offset=offset,
            output_shape=volume.shape, order=order, mode='constant', cval=cval,
        )
        return out

    @staticmethod
    def _apply_affine_to_points(points, linear, translation, center):
        if points is None or len(points) == 0:
            return points
        pts = np.asarray(points, dtype=np.float64)
        return (linear @ (pts - center).T).T + center + translation

    def _apply_elastic(self, volume, rng, points=None, label_volume=None):
        """
        ИСПРАВЛЕНО: теперь возвращает (warped_volume, warped_points, warped_label).
        Поле смещений используется ОДИНАКОВО для вокселей, точек и карты меток —
        это устраняет рассогласование landmark'ов с фактической деформацией.
        """
        D, H, W = volume.shape
        ds = 8 if min(D, H, W) >= 128 else 2
        coarse_shape = (max(8, D // ds), max(8, H // ds), max(8, W // ds))
        coarse_sigma = max(1.0, (min(D, H, W) * self.elastic_sigma_frac) / ds)

        disp = np.empty((3, D, H, W), dtype=np.float32)   # чистое поле смещений (без сетки)
        coords = np.empty((3, D, H, W), dtype=np.float32)  # coords = disp + grid (для map_coordinates)
        axes_grids = [
            np.arange(D, dtype=np.float32)[:, None, None],
            np.arange(H, dtype=np.float32)[None, :, None],
            np.arange(W, dtype=np.float32)[None, None, :],
        ]

        for ax in range(3):
            raw_c = rng.standard_normal(coarse_shape, dtype=np.float32)
            smooth_c = gaussian_filter(raw_c, sigma=coarse_sigma)
            smooth_c *= (self.elastic_alpha / (np.abs(smooth_c).max() + 1e-6))
            disp[ax] = _upsample_field(smooth_c, (D, H, W))
            coords[ax] = disp[ax] + axes_grids[ax]

        warped = map_coordinates(volume, coords, order=self.interp_order, mode='constant', cval=0.0)
        warped = warped.astype(np.float32, copy=False)

        warped_label = None
        if label_volume is not None:
            warped_label = map_coordinates(label_volume, coords, order=0, mode='constant', cval=0)
            warped_label = warped_label.astype(label_volume.dtype, copy=False)

        warped_points = None
        if points is not None and len(points) > 0:
            pts = np.asarray(points, dtype=np.float64)
            # output(p) = input(p + disp(p))  =>  для точки q (координата ДО варпа)
            # приближённо: p ≈ q - disp(q)  (справедливо для гладких/малых смещений)
            sample_coords = pts.T  # shape (3, N)
            disp_at_pts = np.stack([
                map_coordinates(disp[ax], sample_coords, order=1, mode='nearest')
                for ax in range(3)
            ], axis=1)  # (N, 3)
            warped_points = pts - disp_at_pts

        del disp, coords
        return warped, warped_points, warped_label

    def misalign_single(self, ct, mri, landmarks, rng_ct, rng_mri,
                         label_ct=None, label_mri=None):
        shape = np.array(ct.shape, dtype=np.float64)
        center = (shape - 1) / 2.0

        ct_lin, ct_t = self._random_affine_matrix(shape, rng_ct)
        mri_lin, mri_t = self._random_affine_matrix(shape, rng_mri)

        # --- CT ветка ---
        ct_out = self._apply_affine_to_volume(ct, ct_lin, ct_t, center)
        ct_lm = self._apply_affine_to_points(landmarks, ct_lin, ct_t, center)
        ct_label_out = None
        if label_ct is not None:
            ct_label_out = self._apply_affine_to_volume(
                label_ct.astype(np.float32), ct_lin, ct_t, center, order=0, cval=0.0
            ).astype(label_ct.dtype)

        if self.apply_elastic:
            ct_out, ct_lm, ct_label_out = self._apply_elastic(
                ct_out, rng_ct, points=ct_lm, label_volume=ct_label_out
            )
        np.clip(ct_out, 0.0, 1.0, out=ct_out)

        # --- MRI ветка (НЕЗАВИСИМЫЙ transform!) ---
        mri_out = self._apply_affine_to_volume(mri, mri_lin, mri_t, center)
        mri_lm = self._apply_affine_to_points(landmarks, mri_lin, mri_t, center)
        mri_label_out = None
        if label_mri is not None:
            mri_label_out = self._apply_affine_to_volume(
                label_mri.astype(np.float32), mri_lin, mri_t, center, order=0, cval=0.0
            ).astype(label_mri.dtype)

        if self.apply_elastic:
            mri_out, mri_lm, mri_label_out = self._apply_elastic(
                mri_out, rng_mri, points=mri_lm, label_volume=mri_label_out
            )
        np.clip(mri_out, 0.0, 1.0, out=mri_out)

        ct_m4 = self._matrix4(ct_lin, ct_t, center)
        mri_m4 = self._matrix4(mri_lin, mri_t, center)
        gt_ct_to_mri = mri_m4 @ np.linalg.inv(ct_m4)  # ВНИМАНИЕ: это только аффинная часть,
        # elastic-компонента нелинейна и не выражается матрицей -- см. примечание ниже.

        return {
            'ct': ct_out, 'mri': mri_out,
            'ct_landmarks': ct_lm, 'mri_landmarks': mri_lm,
            'ct_label': ct_label_out, 'mri_label': mri_label_out,
            'gt_transform_ct_to_mri': gt_ct_to_mri,
        }
