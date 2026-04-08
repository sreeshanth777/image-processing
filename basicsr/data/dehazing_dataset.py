# ------------------------------------------------------------------------
# Synthetic Dehazing Dataset
# Generates hazy/foggy images on-the-fly from clean images using the
# atmospheric scattering model:  I(x) = J(x)*t(x) + A*(1 - t(x))
# where t(x) = exp(-beta * d(x)) is the transmission map.
# Works for both natural fog and satellite haze.
# ------------------------------------------------------------------------
import os
import random
import numpy as np
import cv2
from torch.utils import data as data
from basicsr.utils import img2tensor
from basicsr.utils.img_util import padding
from basicsr.data.transforms import augment, paired_random_crop


def _random_depth_map(h, w):
    """Smooth random depth map via Gaussian-blurred noise."""
    noise = np.random.rand(h // 8, w // 8).astype(np.float32)
    depth = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    depth = cv2.GaussianBlur(depth, (0, 0), sigmaX=max(h, w) * 0.05)
    depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
    return depth  # [0, 1]


def synthesize_haze(clean: np.ndarray, beta_range=(0.5, 2.5),
                    A_range=(0.7, 1.0), satellite=False) -> np.ndarray:
    """
    Apply atmospheric scattering to a clean float32 HWC [0,1] image.
    satellite=True uses a flatter depth map (uniform haze layer).
    """
    h, w = clean.shape[:2]
    beta = random.uniform(*beta_range)
    A    = random.uniform(*A_range)

    if satellite:
        # satellite haze: nearly uniform thin layer + slight gradient
        depth = np.ones((h, w), dtype=np.float32) * random.uniform(0.3, 0.8)
        depth += np.random.randn(h, w).astype(np.float32) * 0.05
        depth = np.clip(depth, 0, 1)
    else:
        depth = _random_depth_map(h, w)

    t = np.exp(-beta * depth).astype(np.float32)          # transmission
    t = t[:, :, np.newaxis]                                # HW1
    hazy = clean * t + A * (1 - t)
    return np.clip(hazy, 0, 1).astype(np.float32)


class DehazingDataset(data.Dataset):
    """
    Reads clean images from a folder and synthesizes hazy counterparts
    on-the-fly. No pre-built lmdb needed.

    opt keys:
        dataroot_gt   : folder of clean (GT) images
        gt_size       : crop size for training patches (e.g. 256)
        use_flip      : bool
        use_rot       : bool
        beta_range    : [min, max] haze density  (default [0.5, 2.5])
        A_range       : [min, max] atmospheric light (default [0.7, 1.0])
        satellite     : bool — use satellite-style flat haze
        phase         : 'train' or 'val'
    """

    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.gt_folder = opt['dataroot_gt']
        self.beta_range = tuple(opt.get('beta_range', [0.5, 2.5]))
        self.A_range    = tuple(opt.get('A_range',    [0.7, 1.0]))
        self.satellite  = opt.get('satellite', False)

        exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
        self.paths = sorted([
            os.path.join(self.gt_folder, f)
            for f in os.listdir(self.gt_folder)
            if os.path.splitext(f)[1].lower() in exts
        ])
        if len(self.paths) == 0:
            raise RuntimeError(f"No images found in {self.gt_folder}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        gt_path = self.paths[index]
        img_gt  = cv2.imread(gt_path, cv2.IMREAD_COLOR)
        if img_gt is None:
            raise RuntimeError(f"Cannot read {gt_path}")
        img_gt = cv2.cvtColor(img_gt, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # synthesize hazy version
        img_lq = synthesize_haze(img_gt, self.beta_range, self.A_range,
                                 self.satellite)

        if self.opt['phase'] == 'train':
            gt_size = self.opt['gt_size']
            img_gt, img_lq = padding(img_gt, img_lq, gt_size)
            img_gt, img_lq = paired_random_crop(img_gt, img_lq, gt_size, 1, gt_path)
            img_gt, img_lq = augment([img_gt, img_lq],
                                     self.opt.get('use_flip', True),
                                     self.opt.get('use_rot', True))

        img_gt, img_lq = img2tensor([img_gt, img_lq], bgr2rgb=False, float32=True)
        return {'lq': img_lq, 'gt': img_gt, 'lq_path': gt_path, 'gt_path': gt_path}
