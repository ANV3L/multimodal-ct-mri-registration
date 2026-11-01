import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from .synthetic_volumes import TISSUE_LABELS, NUM_LABELS

TISSUE_CT = {
    'air': 0.0, 'lung': 0.15, 'fat': 0.22, 'muscle': 0.40, 'blood': 0.60,
    'heart': 0.55, 'disc': 0.35, 'cord': 0.38, 'bone': 1.00,
    'nodule_dense': 0.95, 'nodule_lucent': 0.20, 'skin': 0.25, 'brain': 0.40,
    'csf': 0.15, 'organ': 0.50, 'white_matter': 0.42, 'gray_matter': 0.38,
    'thalamus': 0.44, 'cerebellum': 0.39, 'brainstem': 0.43,
}

TISSUE_MRI = {
    'air': 0.0, 'lung': 0.15, 'fat': 0.75, 'muscle': 0.50, 'blood': 0.65,
    'heart': 0.70, 'disc': 0.85, 'cord': 0.60, 'bone': 0.10,
    'nodule_dense': 0.30, 'nodule_lucent': 0.85, 'skin': 0.35, 'brain': 0.60,
    'csf': 1.00, 'organ': 0.65, 'white_matter': 0.70, 'gray_matter': 0.52,
    'thalamus': 0.58, 'cerebellum': 0.56, 'brainstem': 0.62,
}


def _build_lut(tissue_dict: dict) -> np.ndarray:
    lut = np.zeros(NUM_LABELS, dtype=np.float32)
    for name, code in TISSUE_LABELS.items():
        lut[code] = tissue_dict.get(name, 0.0)
    return lut


_CT_LUT = _build_lut(TISSUE_CT)
_MRI_LUT = _build_lut(TISSUE_MRI)


def _upsample_field(coarse: np.ndarray, target_shape: tuple) -> np.ndarray:
    factors = tuple(t / c for t, c in zip(target_shape, coarse.shape))
    up = zoom(coarse, zoom=factors, order=1)
    if up.shape == target_shape:
        return up.astype(np.float32, copy=False)
    out = np.zeros(target_shape, dtype=np.float32)
    slices = tuple(slice(0, min(u, t)) for u, t in zip(up.shape, target_shape))
    out[slices] = up[slices]
    return out


class ModalitySimulator:
    """label_map (uint8) -> CT/MRI интенсивности + независимые текстуры/артефакты."""

    def __init__(self, texture_ct_sigma=0.025, texture_mri_sigma=0.035,
                 bias_field_strength=0.18, smooth_sigma_ct=0.6, smooth_sigma_mri=0.7):
        self.texture_ct_sigma = texture_ct_sigma
        self.texture_mri_sigma = texture_mri_sigma
        self.bias_field_strength = bias_field_strength
        self.smooth_sigma_ct = smooth_sigma_ct
        self.smooth_sigma_mri = smooth_sigma_mri

    def simulate_ct(self, label_map: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        ct = _CT_LUT[label_map]  # векторизованный gather, заменяет десятки paint()-вызовов
        body_mask = label_map != TISSUE_LABELS['air']

        noise = rng.standard_normal(ct.shape, dtype=np.float32)
        gaussian_filter(noise, sigma=1.4, output=noise)
        noise *= self.texture_ct_sigma
        noise *= body_mask
        ct += noise

        gaussian_filter(ct, sigma=self.smooth_sigma_ct, output=ct)
        np.clip(ct, 0.0, 1.0, out=ct)
        return ct

    def simulate_mri(self, label_map: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        mri = _MRI_LUT[label_map]
        body_mask = label_map != TISSUE_LABELS['air']
        shape = mri.shape

        noise = rng.standard_normal(shape, dtype=np.float32)
        gaussian_filter(noise, sigma=1.4, output=noise)
        noise *= self.texture_mri_sigma
        noise *= body_mask
        mri += noise
        del noise

        # Bias-field считаем на грубой сетке -> апсемплим (быстро, мало памяти даже на 512^3)
        coarse_shape = tuple(max(16, s // 16) for s in shape)
        bias_coarse = rng.standard_normal(coarse_shape, dtype=np.float32)
        bias_coarse = gaussian_filter(bias_coarse, sigma=max(coarse_shape) / 3.5)
        bias_coarse = 1.0 + self.bias_field_strength * (bias_coarse / (np.abs(bias_coarse).max() + 1e-6))
        bias_field = _upsample_field(bias_coarse, shape)
        mri *= bias_field
        del bias_field, bias_coarse

        gaussian_filter(mri, sigma=self.smooth_sigma_mri, output=mri)
        np.clip(mri, 0.0, 1.0, out=mri)
        return mri
