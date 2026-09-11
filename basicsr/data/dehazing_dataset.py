# ------------------------------------------------------------------------
# Improved Synthetic Dehazing Dataset
# Generates hazy/foggy images on-the-fly using the atmospheric scattering
# model:  I(x) = J(x)*t(x) + A*(1 - t(x))
#
# Improvements over v1:
#   • Multiple depth map styles (smooth, layered, gradient, satellite)
#   • Colour-shifted atmospheric light (realistic fog tint)
#   • Noise + JPEG artefacts on hazy image
#   • Recursive image scanning
#   • Dataset enlargement via virtual indexing
#   • Stronger augmentation (colour jitter, multi-scale crop)
# ------------------------------------------------------------------------
import os
import random
import numpy as np
import cv2
from pathlib import Path
from torch.utils import data as data
from basicsr.utils import img2tensor
from basicsr.utils.img_util import padding
from basicsr.data.transforms import augment, paired_random_crop


_IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def _scan_images(folder):
    """Recursively collect all image paths."""
    paths = []
    for root, _, files in os.walk(folder):
        for f in files:
            if Path(f).suffix.lower() in _IMG_EXTS:
                paths.append(os.path.join(root, f))
    return sorted(paths)


# ── Depth map generators ──────────────────────────────────────────────────────

def _depth_smooth(h, w):
    """Smooth random depth — natural outdoor fog."""
    noise = np.random.rand(h // 8 + 1, w // 8 + 1).astype(np.float32)
    depth = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    sigma = max(h, w) * random.uniform(0.04, 0.12)
    depth = cv2.GaussianBlur(depth, (0, 0), sigmaX=sigma)
    depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
    return depth


def _depth_gradient(h, w):
    """Vertical gradient depth — ground fog / low-lying haze."""
    y = np.linspace(0, 1, h, dtype=np.float32)
    depth = np.tile(y[:, None], (1, w))
    # add slight noise
    depth += np.random.randn(h, w).astype(np.float32) * 0.05
    return np.clip(depth, 0, 1)


def _depth_layered(h, w):
    """Horizontal band of haze — mountain/valley fog."""
    depth = np.zeros((h, w), dtype=np.float32)
    band_y = random.randint(h // 4, 3 * h // 4)
    band_h = random.randint(h // 6, h // 2)
    depth[band_y:band_y + band_h, :] = random.uniform(0.6, 1.0)
    depth = cv2.GaussianBlur(depth, (0, 0), sigmaX=h * 0.08)
    return np.clip(depth, 0, 1)


def _depth_satellite(h, w):
    """Nearly uniform thin layer — satellite / aerial haze."""
    base = random.uniform(0.4, 0.85)
    depth = np.full((h, w), base, dtype=np.float32)
    # slight gradient from one side
    grad = np.linspace(0, random.uniform(0.1, 0.25), w, dtype=np.float32)
    depth += grad[None, :]
    depth += np.random.randn(h, w).astype(np.float32) * 0.03
    return np.clip(depth, 0, 1)


def _random_depth(h, w, satellite=False):
    if satellite:
        return _depth_satellite(h, w)
    r = random.random()
    if r < 0.45:
        return _depth_smooth(h, w)
    elif r < 0.70:
        return _depth_gradient(h, w)
    else:
        return _depth_layered(h, w)


# ── Atmospheric light ─────────────────────────────────────────────────────────

def _random_A(A_range, colour_shift=True):
    """
    Sample atmospheric light A.
    colour_shift=True: slight colour tint (warm/cool fog).
    Returns shape (3,) float32.
    """
    base = random.uniform(*A_range)
    if colour_shift and random.random() < 0.5:
        # warm (yellowish) or cool (bluish) tint
        if random.random() < 0.5:
            A = np.array([base + 0.05, base, base - 0.05], dtype=np.float32)  # warm
        else:
            A = np.array([base - 0.05, base, base + 0.05], dtype=np.float32)  # cool
    else:
        A = np.array([base, base, base], dtype=np.float32)
    return np.clip(A, 0, 1)


# ── Core synthesis ────────────────────────────────────────────────────────────

def synthesize_haze(clean: np.ndarray,
                    beta_range=(0.4, 2.8),
                    A_range=(0.6, 1.0),
                    satellite=False,
                    add_noise=True,
                    add_jpeg=True) -> np.ndarray:
    """
    Apply atmospheric scattering to a clean float32 HWC [0,1] RGB image.

    I(x) = J(x)*t(x) + A*(1 - t(x))
    t(x) = exp(-beta * d(x))
    """
    h, w = clean.shape[:2]
    beta  = random.uniform(*beta_range)
    A     = _random_A(A_range, colour_shift=not satellite)

    depth = _random_depth(h, w, satellite)
    t = np.exp(-beta * depth).astype(np.float32)[:, :, None]   # HW1

    hazy = clean * t + A[None, None, :] * (1.0 - t)
    hazy = np.clip(hazy, 0, 1).astype(np.float32)

    # mild Gaussian noise on hazy image
    if add_noise and random.random() < 0.5:
        sigma = random.uniform(0.003, 0.015)
        hazy = np.clip(hazy + np.random.randn(h, w, 3).astype(np.float32) * sigma, 0, 1)

    # JPEG compression artefacts
    if add_jpeg and random.random() < 0.35:
        quality = random.randint(55, 92)
        hazy_u8 = (hazy * 255).clip(0, 255).astype(np.uint8)
        # convert to BGR for imencode
        hazy_bgr = cv2.cvtColor(hazy_u8, cv2.COLOR_RGB2BGR)
        _, enc = cv2.imencode('.jpg', hazy_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        hazy = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR),
                            cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    return hazy.astype(np.float32)


# ── Colour augmentation ───────────────────────────────────────────────────────

def _color_jitter(img, brightness=0.15, contrast=0.15):
    """Mild brightness/contrast jitter applied to GT."""
    if random.random() < 0.5:
        img = np.clip(img + random.uniform(-brightness, brightness), 0, 1)
    if random.random() < 0.5:
        mean = img.mean()
        img = np.clip((img - mean) * random.uniform(1 - contrast, 1 + contrast) + mean, 0, 1)
    return img.astype(np.float32)


# ── Dataset ───────────────────────────────────────────────────────────────────

class DehazingDataset(data.Dataset):
    """
    Reads clean images from a folder (recursively) and synthesizes hazy
    counterparts on-the-fly using the improved atmospheric scattering model.

    opt keys:
        dataroot_gt          : folder of clean (GT) images
        gt_size              : crop size for training patches (e.g. 256)
        use_flip             : bool
        use_rot              : bool
        beta_range           : [min, max] haze density  (default [0.4, 2.8])
        A_range              : [min, max] atmospheric light (default [0.6, 1.0])
        satellite            : bool — use satellite-style flat haze
        use_color_jitter     : bool (default True for train)
        dataset_enlarge_ratio: int  (default 1)
        phase                : 'train' or 'val'
    """

    def __init__(self, opt):
        super().__init__()
        self.opt        = opt
        self.gt_folder  = opt['dataroot_gt']
        self.beta_range = tuple(opt.get('beta_range', [0.4, 2.8]))
        self.A_range    = tuple(opt.get('A_range',    [0.6, 1.0]))
        self.satellite  = opt.get('satellite', False)
        self.is_train   = opt.get('phase', 'train') == 'train'

        self.paths = _scan_images(self.gt_folder)
        if len(self.paths) == 0:
            raise RuntimeError(f"No images found in {self.gt_folder}")

        enlarge = int(opt.get('dataset_enlarge_ratio', 1))
        self._real_len    = len(self.paths)
        self._virtual_len = self._real_len * enlarge

        print(f'[DehazingDataset] {self._real_len} images '
              f'(virtual {self._virtual_len}) from {self.gt_folder}')

    def __len__(self):
        return self._virtual_len

    def __getitem__(self, index):
        gt_path = self.paths[index % self._real_len]

        img = cv2.imread(gt_path, cv2.IMREAD_COLOR)
        if img is None:
            # fallback to a random valid image
            gt_path = random.choice(self.paths)
            img = cv2.imread(gt_path, cv2.IMREAD_COLOR)
        img_gt = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # colour jitter on GT before haze synthesis
        if self.is_train and self.opt.get('use_color_jitter', True):
            img_gt = _color_jitter(img_gt)

        # synthesize hazy LQ
        img_lq = synthesize_haze(
            img_gt,
            beta_range=self.beta_range,
            A_range=self.A_range,
            satellite=self.satellite,
            add_noise=self.is_train,
            add_jpeg=self.is_train,
        )

        if self.is_train:
            gt_size = self.opt['gt_size']
            img_gt, img_lq = padding(img_gt, img_lq, gt_size)
            img_gt, img_lq = paired_random_crop(img_gt, img_lq, gt_size, 1, gt_path)
            img_gt, img_lq = augment([img_gt, img_lq],
                                     self.opt.get('use_flip', True),
                                     self.opt.get('use_rot',  True))

        img_gt, img_lq = img2tensor([img_gt, img_lq], bgr2rgb=False, float32=True)
        return {'lq': img_lq, 'gt': img_gt, 'lq_path': gt_path, 'gt_path': gt_path}
