import os
import gc
import numpy as np

from modules.synthetic_volumes import SyntheticVolumeGenerator
from modules.modality_simulator import ModalitySimulator
from modules.transforms_3d import MisalignedPairGenerator
from modules.io_utils import save_intensity_nifti, save_label_nifti


def generate_dataset(num_samples=252, volume_size=256,
                      base_dir="resources/phantoms",
                      severity="medium", seed=42, save_labels=True):
    ct_dir = os.path.join(base_dir, "CT")
    mr_dir = os.path.join(base_dir, "MR")
    label_ct_dir = os.path.join(base_dir, "labels_CT")
    label_mr_dir = os.path.join(base_dir, "labels_MR")
    meta_dir = os.path.join(base_dir, "meta")
    for d in (ct_dir, mr_dir, label_ct_dir, label_mr_dir, meta_dir):
        os.makedirs(d, exist_ok=True)

    shape = (volume_size, volume_size, volume_size)
    geo_gen = SyntheticVolumeGenerator(shape=shape, seed=seed)
    modality = ModalitySimulator()
    transformer = MisalignedPairGenerator.from_severity(severity, seed=seed + 777)

    for i in range(num_samples):
        region = geo_gen.regions[i % len(geo_gen.regions)]
        srng = np.random.default_rng(seed + i * 997)

        label_map, landmarks = geo_gen.generate_one(region, srng)

        rng_ct = np.random.default_rng(seed + i * 1009 + 1)
        rng_mri = np.random.default_rng(seed + i * 1009 + 2)

        ct_base = modality.simulate_ct(label_map, rng_ct)
        mri_base = modality.simulate_mri(label_map, rng_mri)

        sample = transformer.misalign_single(
            ct_base, mri_base, landmarks, rng_ct, rng_mri,
            label_ct=label_map if save_labels else None,
            label_mri=label_map if save_labels else None,
        )

        save_intensity_nifti(sample['ct'], os.path.join(ct_dir, f"{i:04d}.nii.gz"))
        save_intensity_nifti(sample['mri'], os.path.join(mr_dir, f"{i:04d}.nii.gz"))
        if save_labels:
            save_label_nifti(sample['ct_label'], os.path.join(label_ct_dir, f"{i:04d}.nii.gz"))
            save_label_nifti(sample['mri_label'], os.path.join(label_mr_dir, f"{i:04d}.nii.gz"))

        np.savez_compressed(
            os.path.join(meta_dir, f"{i:04d}.npz"),
            region=region,
            ct_landmarks=sample['ct_landmarks'],
            mri_landmarks=sample['mri_landmarks'],
            gt_transform_ct_to_mri=sample['gt_transform_ct_to_mri'],
            severity=severity,
        )

        del label_map, ct_base, mri_base, sample
        gc.collect()
        print(f"✓ [{i + 1}/{num_samples}] {region} ({severity}) saved")


if __name__ == "__main__":
    generate_dataset(num_samples=10, volume_size=256, severity="medium")
