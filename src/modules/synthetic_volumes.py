# src/modules/synthetic_volumes.py
import numpy as np

TISSUE_LABELS = {
    'air': 0,
    'skin': 1,
    'fat': 2,
    'muscle': 3,
    'blood': 4,
    'heart': 5,
    'disc': 6,
    'cord': 7,
    'bone': 8,
    'nodule_dense': 9,
    'nodule_lucent': 10,
    'brain': 11,
    'csf': 12,
    'organ': 13,
    'white_matter': 14,
    'gray_matter': 15,
    'thalamus': 16,
    'cerebellum': 17,
    'brainstem': 18,
    'lung': 19,
}
NUM_LABELS = max(TISSUE_LABELS.values()) + 1


class SyntheticVolumeGenerator:
    """
    Генератор 3D анатомических фантомов.
    Возвращает только геометрию: (label_map [uint8], landmarks [float32, Nx3]).
    """

    REGIONS = ('thorax', 'pelvis', 'head', 'arm', 'leg', 'brain')
    regions = REGIONS

    def __init__(self, shape=(256, 256, 256), seed: int = 42, volume_size: int | None = None):
        if volume_size is not None:
            self.shape = (volume_size, volume_size, volume_size)
        elif isinstance(shape, int):
            self.shape = (shape, shape, shape)
        else:
            self.shape = tuple(shape)
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # Базовые геометрические примитивы (sparse-grid friendly)
    # ------------------------------------------------------------------
    @staticmethod
    def _ellipsoid_mask(zz, yy, xx, center, radii):
        cz, cy, cx = center
        rz, ry, rx = radii
        rz = max(float(rz), 1e-6)
        ry = max(float(ry), 1e-6)
        rx = max(float(rx), 1e-6)
        return (
            ((zz - cz) / rz) ** 2
            + ((yy - cy) / ry) ** 2
            + ((xx - cx) / rx) ** 2
        ) <= 1.0

    @staticmethod
    def _tube_mask(zz, yy, xx, z_range, center_yx_fn, radii_yx):
        z_min, z_max = z_range
        cy, cx = center_yx_fn(zz)
        ry, rx = radii_yx
        ry = max(float(ry), 1e-6)
        rx = max(float(rx), 1e-6)
        in_z = (zz >= z_min) & (zz <= z_max)
        in_yx = (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2) <= 1.0
        return in_z & in_yx

    @staticmethod
    def _stamp(label_vol: np.ndarray, mask: np.ndarray, code: int):
        label_vol[mask] = np.uint8(code)

    # ------------------------------------------------------------------
    # Точка входа
    # ------------------------------------------------------------------
    def generate_one(self, region: str, srng: np.random.Generator):
        if srng is None:
            srng = self.rng

        D, H, W = self.shape
        zz, yy, xx = np.meshgrid(
            np.arange(D, dtype=np.float32),
            np.arange(H, dtype=np.float32),
            np.arange(W, dtype=np.float32),
            indexing='ij',
            sparse=True,
        )

        builders = {
            'thorax': self._build_thorax,
            'pelvis': self._build_pelvis,
            'head': self._build_head,
            'arm': self._build_arm,
            'leg': self._build_leg,
            'brain': self._build_brain,
        }
        if region not in builders:
            raise ValueError(f"Unknown region '{region}'. Choose from {self.REGIONS}")

        return builders[region](D, H, W, zz, yy, xx, srng)

    # ------------------------------------------------------------------
    # 1. THORAX
    # ------------------------------------------------------------------
    def _build_thorax(self, D, H, W, zz, yy, xx, srng):
        label = np.zeros((D, H, W), dtype=np.uint8)
        L = TISSUE_LABELS
        landmarks = []

        def paint(mask, key):
            self._stamp(label, mask, L[key])

        cy = H * (0.50 + srng.uniform(-0.02, 0.02))
        cx = W * (0.50 + srng.uniform(-0.02, 0.02))
        body_ry = H * srng.uniform(0.34, 0.38)
        body_rx = W * srng.uniform(0.41, 0.45)

        skin_mask = self._ellipsoid_mask(zz, yy, xx, (D * 0.5, cy, cx), (D * 0.48, body_ry, body_rx))
        fat_mask = self._ellipsoid_mask(zz, yy, xx, (D * 0.5, cy, cx), (D * 0.47, body_ry * 0.96, body_rx * 0.96))
        muscle_mask = self._ellipsoid_mask(zz, yy, xx, (D * 0.5, cy, cx), (D * 0.46, body_ry * 0.89, body_rx * 0.89))

        paint(skin_mask, 'skin')
        paint(fat_mask, 'fat')
        paint(muscle_mask, 'muscle')

        # Лёгкие
        lung_z = D * 0.48
        for side in (-1.0, 1.0):
            l_cy = cy - H * 0.02
            l_cx = cx + side * W * srng.uniform(0.15, 0.17)
            l_rz = D * srng.uniform(0.34, 0.38)
            l_ry = H * srng.uniform(0.21, 0.24)
            l_rx = W * srng.uniform(0.13, 0.15)
            lung_mask = self._ellipsoid_mask(zz, yy, xx, (lung_z, l_cy, l_cx), (l_rz, l_ry, l_rx))
            paint(lung_mask, 'lung')
            landmarks.append([lung_z, l_cy, l_cx])

        # Сердце
        heart_c = (
            D * srng.uniform(0.48, 0.54),
            cy - H * srng.uniform(0.05, 0.08),
            cx + W * srng.uniform(-0.04, 0.03),
        )
        heart_r = (D * 0.16, H * 0.13, W * 0.12)
        paint(self._ellipsoid_mask(zz, yy, xx, heart_c, heart_r), 'heart')
        landmarks.append(list(heart_c))

        # Аорта
        aorta_y = cy + H * 0.08
        aorta_x = cx - W * 0.04
        aorta_mask = self._tube_mask(
            zz, yy, xx,
            (D * 0.08, D * 0.92),
            lambda z: (aorta_y + 0.01 * H * np.sin(z / max(D, 1) * 6.0), aorta_x),
            (H * 0.03, W * 0.03),
        )
        paint(aorta_mask, 'blood')
        landmarks.append([D * 0.5, aorta_y, aorta_x])

        # Позвоночник + диски + спинной мозг
        spine_y = cy + H * 0.22
        spine_x = cx
        n_vert = 8
        z_positions = np.linspace(D * 0.12, D * 0.88, n_vert)
        vert_half_h = (D * 0.76) / (n_vert * 2.6)
        for zv in z_positions:
            v_mask = self._ellipsoid_mask(
                zz, yy, xx, (zv, spine_y, spine_x), (vert_half_h, H * 0.055, W * 0.06)
            )
            paint(v_mask, 'bone')
            d_mask = self._ellipsoid_mask(
                zz, yy, xx, (zv + vert_half_h * 1.25, spine_y, spine_x), (vert_half_h * 0.45, H * 0.05, W * 0.055)
            )
            paint(d_mask, 'disc')

        cord_mask = self._tube_mask(
            zz, yy, xx,
            (D * 0.08, D * 0.92),
            lambda z: (spine_y + H * 0.045, spine_x),
            (H * 0.022, W * 0.022),
        )
        paint(cord_mask, 'cord')
        landmarks.append([D * 0.5, spine_y, spine_x])

        # Рёбра
        for zr in np.linspace(D * 0.18, D * 0.82, 6):
            rib_outer = self._ellipsoid_mask(zz, yy, xx, (zr, cy, cx), (D * 0.022, body_ry * 0.91, body_rx * 0.91))
            rib_inner = self._ellipsoid_mask(zz, yy, xx, (zr, cy, cx), (D * 0.025, body_ry * 0.84, body_rx * 0.84))
            paint(rib_outer & (~rib_inner), 'bone')

        # Очаговые образования (узлы)
        for _ in range(3):
            nod_c = (
                D * srng.uniform(0.28, 0.72),
                cy + H * srng.uniform(-0.14, 0.10),
                cx + W * srng.uniform(-0.22, 0.22),
            )
            nod_r = (D * srng.uniform(0.025, 0.045),) * 3
            nod_type = 'nodule_dense' if srng.random() < 0.5 else 'nodule_lucent'
            paint(self._ellipsoid_mask(zz, yy, xx, nod_c, nod_r), nod_type)
            landmarks.append(list(nod_c))

        return label, np.array(landmarks, dtype=np.float32)

    # ------------------------------------------------------------------
    # 2. PELVIS
    # ------------------------------------------------------------------
    def _build_pelvis(self, D, H, W, zz, yy, xx, srng):
        label = np.zeros((D, H, W), dtype=np.uint8)
        L = TISSUE_LABELS
        landmarks = []

        def paint(mask, key):
            self._stamp(label, mask, L[key])

        cy = H * (0.50 + srng.uniform(-0.02, 0.02))
        cx = W * (0.50 + srng.uniform(-0.02, 0.02))
        body_ry = H * srng.uniform(0.33, 0.37)
        body_rx = W * srng.uniform(0.40, 0.44)

        paint(self._ellipsoid_mask(zz, yy, xx, (D * 0.5, cy, cx), (D * 0.48, body_ry, body_rx)), 'skin')
        paint(self._ellipsoid_mask(zz, yy, xx, (D * 0.5, cy, cx), (D * 0.47, body_ry * 0.95, body_rx * 0.95)), 'fat')
        paint(self._ellipsoid_mask(zz, yy, xx, (D * 0.5, cy, cx), (D * 0.45, body_ry * 0.86, body_rx * 0.86)), 'muscle')

        # Крылья подвздошных костей (левое и правое)
        for side in (-1.0, 1.0):
            il_c = (D * 0.42, cy + H * 0.05, cx + side * W * 0.22)
            il_outer = self._ellipsoid_mask(zz, yy, xx, il_c, (D * 0.26, H * 0.20, W * 0.12))
            il_inner = self._ellipsoid_mask(zz, yy, xx, (il_c[0], il_c[1] - H * 0.02, il_c[2] - side * W * 0.03),
                                            (D * 0.22, H * 0.16, W * 0.09))
            paint(il_outer & (~il_inner), 'bone')
            landmarks.append(list(il_c))

        # Крестец и нижние поясничные позвонки
        sac_y = cy + H * 0.20
        sac_x = cx
        for zv in np.linspace(D * 0.15, D * 0.65, 5):
            paint(self._ellipsoid_mask(zz, yy, xx, (zv, sac_y, sac_x), (D * 0.045, H * 0.055, W * 0.075)), 'bone')
            paint(self._ellipsoid_mask(zz, yy, xx, (zv + D * 0.05, sac_y, sac_x), (D * 0.02, H * 0.045, W * 0.06)), 'disc')
        landmarks.append([D * 0.40, sac_y, sac_x])

        # Головки и верхние трети бедренных костей
        for side in (-1.0, 1.0):
            fh_c = (D * 0.68, cy + H * 0.02, cx + side * W * 0.20)
            paint(self._ellipsoid_mask(zz, yy, xx, fh_c, (D * 0.075, H * 0.075, W * 0.075)), 'bone')
            landmarks.append(list(fh_c))
            shaft_mask = self._tube_mask(
                zz, yy, xx,
                (D * 0.68, D * 0.94),
                lambda z, s=side: (cy + H * 0.02, cx + s * W * 0.22),
                (H * 0.055, W * 0.055),
            )
            paint(shaft_mask, 'bone')

        # Мочевой пузырь (жидкостной -> csf) и тазовые органы
        bladder_c = (D * 0.56, cy - H * 0.10, cx)
        bladder_r = (D * srng.uniform(0.10, 0.13), H * srng.uniform(0.09, 0.12), W * srng.uniform(0.10, 0.13))
        paint(self._ellipsoid_mask(zz, yy, xx, bladder_c, bladder_r), 'csf')
        landmarks.append(list(bladder_c))

        organ_c = (D * 0.66, cy - H * 0.02, cx)
        paint(self._ellipsoid_mask(zz, yy, xx, organ_c, (D * 0.065, H * 0.06, W * 0.065)), 'organ')
        landmarks.append(list(organ_c))

        # Прямая кишка / петли кишечника с газом
        rect_c = (D * 0.55, cy + H * 0.09, cx)
        paint(self._ellipsoid_mask(zz, yy, xx, rect_c, (D * 0.18, H * 0.045, W * 0.045)), 'organ')
        paint(self._ellipsoid_mask(zz, yy, xx, rect_c, (D * 0.12, H * 0.022, W * 0.022)), 'air')

        # Подвздошные сосуды
        for side in (-1.0, 1.0):
            v_mask = self._tube_mask(
                zz, yy, xx,
                (D * 0.15, D * 0.88),
                lambda z, s=side: (cy + H * 0.04, cx + s * W * (0.04 + 0.12 * (z / max(D, 1)))),
                (H * 0.022, W * 0.022),
            )
            paint(v_mask, 'blood')

        # Очаговые образования
        for _ in range(2):
            nod_c = (
                D * srng.uniform(0.35, 0.70),
                cy + H * srng.uniform(-0.14, 0.12),
                cx + W * srng.uniform(-0.18, 0.18),
            )
            nod_r = (D * srng.uniform(0.025, 0.04),) * 3
            nod_type = 'nodule_dense' if srng.random() < 0.5 else 'nodule_lucent'
            paint(self._ellipsoid_mask(zz, yy, xx, nod_c, nod_r), nod_type)
            landmarks.append(list(nod_c))

        return label, np.array(landmarks, dtype=np.float32)

    # ------------------------------------------------------------------
    # 3. HEAD
    # ------------------------------------------------------------------
    def _build_head(self, D, H, W, zz, yy, xx, srng):
        label = np.zeros((D, H, W), dtype=np.uint8)
        L = TISSUE_LABELS
        landmarks = []

        def paint(mask, key):
            self._stamp(label, mask, L[key])

        cy = H * (0.50 + srng.uniform(-0.02, 0.02))
        cx = W * (0.50 + srng.uniform(-0.02, 0.02))
        head_ry = H * srng.uniform(0.36, 0.40)
        head_rx = W * srng.uniform(0.32, 0.36)

        # Покровы и черепная коробка
        paint(self._ellipsoid_mask(zz, yy, xx, (D * 0.46, cy, cx), (D * 0.42, head_ry, head_rx)), 'skin')
        paint(self._ellipsoid_mask(zz, yy, xx, (D * 0.46, cy, cx), (D * 0.40, head_ry * 0.96, head_rx * 0.96)), 'fat')
        paint(self._ellipsoid_mask(zz, yy, xx, (D * 0.44, cy, cx), (D * 0.38, head_ry * 0.92, head_rx * 0.92)), 'bone')
        paint(self._ellipsoid_mask(zz, yy, xx, (D * 0.43, cy, cx), (D * 0.34, head_ry * 0.84, head_rx * 0.84)), 'csf')
        paint(self._ellipsoid_mask(zz, yy, xx, (D * 0.43, cy, cx), (D * 0.32, head_ry * 0.80, head_rx * 0.80)), 'brain')
        landmarks.append([D * 0.43, cy, cx])

        # Желудочки
        for side in (-1.0, 1.0):
            vc = (D * 0.42, cy - H * 0.02, cx + side * W * 0.05)
            paint(self._ellipsoid_mask(zz, yy, xx, vc, (D * 0.09, H * 0.06, W * 0.035)), 'csf')
            landmarks.append(list(vc))

        # Глазницы и глазные яблоки
        for side in (-1.0, 1.0):
            eye_c = (D * 0.58, cy - head_ry * 0.72, cx + side * W * 0.10)
            paint(self._ellipsoid_mask(zz, yy, xx, eye_c, (D * 0.055, H * 0.055, W * 0.055)), 'bone')
            paint(self._ellipsoid_mask(zz, yy, xx, eye_c, (D * 0.042, H * 0.042, W * 0.042)), 'csf')
            landmarks.append(list(eye_c))

        # Носовая полость и пазухи (воздух)
        sinus_c = (D * 0.64, cy - head_ry * 0.55, cx)
        paint(self._ellipsoid_mask(zz, yy, xx, sinus_c, (D * 0.09, H * 0.09, W * 0.07)), 'air')
        landmarks.append(list(sinus_c))

        # Нижняя челюсть и шея
        jaw_c = (D * 0.76, cy - head_ry * 0.25, cx)
        jaw_outer = self._ellipsoid_mask(zz, yy, xx, jaw_c, (D * 0.10, H * 0.22, W * 0.22))
        jaw_inner = self._ellipsoid_mask(zz, yy, xx, jaw_c, (D * 0.09, H * 0.16, W * 0.16))
        paint(jaw_outer & (~jaw_inner), 'bone')

        # Шейный отдел позвоночника и спинной мозг
        neck_c = (D * 0.82, cy + H * 0.06, cx)
        paint(self._ellipsoid_mask(zz, yy, xx, neck_c, (D * 0.16, H * 0.18, W * 0.18)), 'muscle')
        for zv in np.linspace(D * 0.72, D * 0.92, 4):
            paint(self._ellipsoid_mask(zz, yy, xx, (zv, cy + H * 0.10, cx), (D * 0.025, H * 0.045, W * 0.05)), 'bone')
        cord_mask = self._tube_mask(
            zz, yy, xx,
            (D * 0.65, D * 0.95),
            lambda z: (cy + H * 0.12, cx),
            (H * 0.022, W * 0.022),
        )
        paint(cord_mask, 'cord')
        landmarks.append([D * 0.80, cy + H * 0.10, cx])

        # Сонные артерии
        for side in (-1.0, 1.0):
            car_mask = self._tube_mask(
                zz, yy, xx,
                (D * 0.35, D * 0.95),
                lambda z, s=side: (cy + H * 0.02, cx + s * W * 0.09),
                (H * 0.018, W * 0.018),
            )
            paint(car_mask, 'blood')

        # Очаги
        for _ in range(2):
            nod_c = (
                D * srng.uniform(0.30, 0.55),
                cy + H * srng.uniform(-0.12, 0.12),
                cx + W * srng.uniform(-0.12, 0.12),
            )
            nod_r = (D * srng.uniform(0.022, 0.038),) * 3
            nod_type = 'nodule_dense' if srng.random() < 0.5 else 'nodule_lucent'
            paint(self._ellipsoid_mask(zz, yy, xx, nod_c, nod_r), nod_type)
            landmarks.append(list(nod_c))

        return label, np.array(landmarks, dtype=np.float32)

    # ------------------------------------------------------------------
    # 4. ARM
    # ------------------------------------------------------------------
    def _build_arm(self, D, H, W, zz, yy, xx, srng):
        label = np.zeros((D, H, W), dtype=np.uint8)
        L = TISSUE_LABELS
        landmarks = []

        def paint(mask, key):
            self._stamp(label, mask, L[key])

        cy = H * (0.50 + srng.uniform(-0.02, 0.02))
        cx = W * (0.50 + srng.uniform(-0.02, 0.02))
        arm_ry = H * srng.uniform(0.22, 0.26)
        arm_rx = W * srng.uniform(0.22, 0.26)

        # Цилиндр конечности
        skin_cyl = self._tube_mask(zz, yy, xx, (D * 0.04, D * 0.96), lambda z: (cy, cx), (arm_ry, arm_rx))
        fat_cyl = self._tube_mask(zz, yy, xx, (D * 0.04, D * 0.96), lambda z: (cy, cx), (arm_ry * 0.93, arm_rx * 0.93))
        mus_cyl = self._tube_mask(zz, yy, xx, (D * 0.04, D * 0.96), lambda z: (cy, cx), (arm_ry * 0.82, arm_rx * 0.82))
        paint(skin_cyl, 'skin')
        paint(fat_cyl, 'fat')
        paint(mus_cyl, 'muscle')

        # Плечевая кость (верхняя половина) -> локтевой сустав -> лучевая и локтевая (нижняя половина)
        joint_z = D * srng.uniform(0.46, 0.54)
        hum_outer = self._tube_mask(zz, yy, xx, (D * 0.06, joint_z), lambda z: (cy, cx), (H * 0.055, W * 0.055))
        hum_marrow = self._tube_mask(zz, yy, xx, (D * 0.08, joint_z - D * 0.03), lambda z: (cy, cx), (H * 0.028, W * 0.028))
        paint(hum_outer, 'bone')
        paint(hum_marrow, 'fat')
        landmarks.append([D * 0.25, cy, cx])

        # Суставная капсула / хрящ
        paint(self._ellipsoid_mask(zz, yy, xx, (joint_z, cy, cx), (D * 0.045, H * 0.075, W * 0.085)), 'disc')
        paint(self._ellipsoid_mask(zz, yy, xx, (joint_z, cy, cx), (D * 0.030, H * 0.065, W * 0.075)), 'bone')
        landmarks.append([joint_z, cy, cx])

        # Лучевая и локтевая кости
        for side in (-1.0, 1.0):
            b_outer = self._tube_mask(
                zz, yy, xx,
                (joint_z, D * 0.94),
                lambda z, s=side: (cy + s * H * 0.01, cx + s * W * 0.045),
                (H * 0.036, W * 0.036),
            )
            b_marrow = self._tube_mask(
                zz, yy, xx,
                (joint_z + D * 0.03, D * 0.92),
                lambda z, s=side: (cy + s * H * 0.01, cx + s * W * 0.045),
                (H * 0.018, W * 0.018),
            )
            paint(b_outer, 'bone')
            paint(b_marrow, 'fat')
            landmarks.append([D * 0.75, cy + side * H * 0.01, cx + side * W * 0.045])

        # Сосудисто-нервный пучок
        vessel_mask = self._tube_mask(
            zz, yy, xx,
            (D * 0.05, D * 0.95),
            lambda z: (cy - H * 0.08, cx + W * 0.05),
            (H * 0.018, W * 0.018),
        )
        nerve_mask = self._tube_mask(
            zz, yy, xx,
            (D * 0.05, D * 0.95),
            lambda z: (cy - H * 0.06, cx - W * 0.05),
            (H * 0.015, W * 0.015),
        )
        paint(vessel_mask, 'blood')
        paint(nerve_mask, 'cord')
        landmarks.append([D * 0.50, cy - H * 0.08, cx + W * 0.05])

        # Очаговые образования в мягких тканях
        for _ in range(2):
            nod_c = (
                D * srng.uniform(0.25, 0.75),
                cy + H * srng.uniform(-0.10, 0.10),
                cx + W * srng.uniform(-0.10, 0.10),
            )
            nod_r = (D * srng.uniform(0.022, 0.038),) * 3
            nod_type = 'nodule_dense' if srng.random() < 0.5 else 'nodule_lucent'
            paint(self._ellipsoid_mask(zz, yy, xx, nod_c, nod_r), nod_type)
            landmarks.append(list(nod_c))

        return label, np.array(landmarks, dtype=np.float32)

    # ------------------------------------------------------------------
    # 5. LEG
    # ------------------------------------------------------------------
    def _build_leg(self, D, H, W, zz, yy, xx, srng):
        label = np.zeros((D, H, W), dtype=np.uint8)
        L = TISSUE_LABELS
        landmarks = []

        def paint(mask, key):
            self._stamp(label, mask, L[key])

        cy = H * (0.50 + srng.uniform(-0.02, 0.02))
        cx = W * (0.50 + srng.uniform(-0.02, 0.02))
        leg_ry = H * srng.uniform(0.28, 0.32)
        leg_rx = W * srng.uniform(0.28, 0.32)

        # Цилиндр ноги
        paint(self._tube_mask(zz, yy, xx, (D * 0.04, D * 0.96), lambda z: (cy, cx), (leg_ry, leg_rx)), 'skin')
        paint(self._tube_mask(zz, yy, xx, (D * 0.04, D * 0.96), lambda z: (cy, cx), (leg_ry * 0.93, leg_rx * 0.93)), 'fat')
        paint(self._tube_mask(zz, yy, xx, (D * 0.04, D * 0.96), lambda z: (cy, cx), (leg_ry * 0.82, leg_rx * 0.82)), 'muscle')

        joint_z = D * srng.uniform(0.47, 0.53)

        # Бедренная кость (верхняя половина)
        fem_outer = self._tube_mask(zz, yy, xx, (D * 0.05, joint_z), lambda z: (cy, cx), (H * 0.075, W * 0.075))
        fem_marrow = self._tube_mask(zz, yy, xx, (D * 0.07, joint_z - D * 0.03), lambda z: (cy, cx), (H * 0.040, W * 0.040))
        paint(fem_outer, 'bone')
        paint(fem_marrow, 'fat')
        landmarks.append([D * 0.25, cy, cx])

        # Коленный сустав, мениски и надколенник
        paint(self._ellipsoid_mask(zz, yy, xx, (joint_z, cy, cx), (D * 0.04, H * 0.095, W * 0.105)), 'disc')
        patella_c = (joint_z - D * 0.01, cy - H * 0.12, cx)
        paint(self._ellipsoid_mask(zz, yy, xx, patella_c, (D * 0.045, H * 0.030, W * 0.050)), 'bone')
        landmarks.append(list(patella_c))
        landmarks.append([joint_z, cy, cx])

        # Большеберцовая и малоберцовая кости (нижняя половина)
        tib_outer = self._tube_mask(zz, yy, xx, (joint_z, D * 0.94), lambda z: (cy - H * 0.01, cx - W * 0.015), (H * 0.065, W * 0.065))
        tib_marrow = self._tube_mask(zz, yy, xx, (joint_z + D * 0.03, D * 0.92), lambda z: (cy - H * 0.01, cx - W * 0.015), (H * 0.034, W * 0.034))
        paint(tib_outer, 'bone')
        paint(tib_marrow, 'fat')
        landmarks.append([D * 0.75, cy - H * 0.01, cx - W * 0.015])

        fib_outer = self._tube_mask(zz, yy, xx, (joint_z + D * 0.03, D * 0.94), lambda z: (cy + H * 0.05, cx + W * 0.075), (H * 0.028, W * 0.028))
        paint(fib_outer, 'bone')
        landmarks.append([D * 0.75, cy + H * 0.05, cx + W * 0.075])

        # Подколенные/бедренные сосуды и седалищный нерв
        vessel_mask = self._tube_mask(
            zz, yy, xx,
            (D * 0.05, D * 0.95),
            lambda z: (cy + H * 0.11, cx - W * 0.03),
            (H * 0.024, W * 0.024),
        )
        nerve_mask = self._tube_mask(
            zz, yy, xx,
            (D * 0.05, D * 0.95),
            lambda z: (cy + H * 0.13, cx + W * 0.03),
            (H * 0.018, W * 0.018),
        )
        paint(vessel_mask, 'blood')
        paint(nerve_mask, 'cord')

        # Очаговые образования
        for _ in range(2):
            nod_c = (
                D * srng.uniform(0.22, 0.78),
                cy + H * srng.uniform(-0.14, 0.14),
                cx + W * srng.uniform(-0.14, 0.14),
            )
            nod_r = (D * srng.uniform(0.025, 0.042),) * 3
            nod_type = 'nodule_dense' if srng.random() < 0.5 else 'nodule_lucent'
            paint(self._ellipsoid_mask(zz, yy, xx, nod_c, nod_r), nod_type)
            landmarks.append(list(nod_c))

        return label, np.array(landmarks, dtype=np.float32)

    # ------------------------------------------------------------------
    # 6. BRAIN
    # ------------------------------------------------------------------
    def _build_brain(self, D, H, W, zz, yy, xx, srng):
        label = np.zeros((D, H, W), dtype=np.uint8)
        L = TISSUE_LABELS
        landmarks = []

        def paint(mask, key):
            self._stamp(label, mask, L[key])

        cz = D * (0.50 + srng.uniform(-0.02, 0.02))
        cy = H * (0.50 + srng.uniform(-0.02, 0.02))
        cx = W * (0.50 + srng.uniform(-0.02, 0.02))

        rz = D * srng.uniform(0.38, 0.42)
        ry = H * srng.uniform(0.40, 0.44)
        rx = W * srng.uniform(0.34, 0.38)

        # Скальп, череп, субарахноидальное пространство (CSF)
        paint(self._ellipsoid_mask(zz, yy, xx, (cz, cy, cx), (rz, ry, rx)), 'skin')
        paint(self._ellipsoid_mask(zz, yy, xx, (cz, cy, cx), (rz * 0.96, ry * 0.96, rx * 0.96)), 'bone')
        paint(self._ellipsoid_mask(zz, yy, xx, (cz, cy, cx), (rz * 0.89, ry * 0.89, rx * 0.89)), 'csf')

        # Полушария: кора (gray_matter) и белое вещество (white_matter)
        for side in (-1.0, 1.0):
            hem_c = (cz - D * 0.02, cy, cx + side * rx * 0.38)
            hem_r = (rz * 0.78, ry * 0.82, rx * 0.48)
            paint(self._ellipsoid_mask(zz, yy, xx, hem_c, hem_r), 'gray_matter')
            wm_r = (hem_r[0] * 0.86, hem_r[1] * 0.86, hem_r[2] * 0.84)
            paint(self._ellipsoid_mask(zz, yy, xx, hem_c, wm_r), 'white_matter')
            landmarks.append(list(hem_c))

        # Мозолистое тело
        cc_c = (cz - D * 0.04, cy - H * 0.02, cx)
        paint(self._ellipsoid_mask(zz, yy, xx, cc_c, (rz * 0.18, ry * 0.36, rx * 0.25)), 'white_matter')
        landmarks.append(list(cc_c))

        # Боковые и третий желудочки
        for side in (-1.0, 1.0):
            lv_c = (cz - D * 0.02, cy - H * 0.02, cx + side * W * 0.055)
            paint(self._ellipsoid_mask(zz, yy, xx, lv_c, (D * 0.08, H * 0.14, W * 0.038)), 'csf')
            landmarks.append(list(lv_c))
        v3_c = (cz + D * 0.03, cy, cx)
        paint(self._ellipsoid_mask(zz, yy, xx, v3_c, (D * 0.05, H * 0.06, W * 0.018)), 'csf')

        # Таламус и базальные ганглии
        for side in (-1.0, 1.0):
            th_c = (cz + D * 0.03, cy + H * 0.01, cx + side * W * 0.065)
            paint(self._ellipsoid_mask(zz, yy, xx, th_c, (D * 0.065, H * 0.075, W * 0.048)), 'thalamus')
            landmarks.append(list(th_c))

        # Мозжечок и ствол мозга
        cb_c = (cz + D * 0.22, cy + H * 0.13, cx)
        paint(self._ellipsoid_mask(zz, yy, xx, cb_c, (D * 0.13, H * 0.14, W * 0.22)), 'cerebellum')
        landmarks.append(list(cb_c))

        bs_c = (cz + D * 0.22, cy + H * 0.02, cx)
        paint(self._ellipsoid_mask(zz, yy, xx, bs_c, (D * 0.16, H * 0.065, W * 0.065)), 'brainstem')
        landmarks.append(list(bs_c))

        # Очаговые глиозные/опухолевые образования
        for _ in range(3):
            nod_c = (
                cz + D * srng.uniform(-0.18, 0.12),
                cy + H * srng.uniform(-0.18, 0.16),
                cx + W * srng.uniform(-0.16, 0.16),
            )
            nod_r = (D * srng.uniform(0.022, 0.042),) * 3
            nod_type = 'nodule_dense' if srng.random() < 0.5 else 'nodule_lucent'
            paint(self._ellipsoid_mask(zz, yy, xx, nod_c, nod_r), nod_type)
            landmarks.append(list(nod_c))

        return label, np.array(landmarks, dtype=np.float32)