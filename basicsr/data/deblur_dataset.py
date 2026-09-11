# ------------------------------------------------------------------------
# DeblurAugDataset — enhanced paired deblurring dataset with:
#   • Rich augmentation (color jitter, cutout, scale crop, LQ noise/JPEG)
#   • Random unpaired images with synthetic blur as extra training data
#   • MixUp between samples
# ------------------------------------------------------------------------
import os
import random
import glob
import cv2
import numpy as np
import torch
from torch.utils import data as data
from torchvision.transforms.functional import normalize
from pathlib import Path

from basicsr.data.data_util import (paired_paths_from_folder,
                                    paired_paths_from_lmdb,
                                    paired_paths_from_meta_info_file)
from basicsr.data.transforms import paired_random_crop
from basicsr.data.deblur_augmentations import deblur_augment, synthesize_blur, mixup_pair
from basicsr.utils import FileClient, imfrombytes, img2tensor, padding


_IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}


def _scan_images(folder):
    """Recursively collect all image paths under folder."""
    paths = []
    for root, _, files in os.walk(folder):
        for f in files:
            if Path(f).suffix.lower() in _IMG_EXTS:
                paths.append(os.path.join(root, f))
    return sorted(paths)


def _load_img(path):
    """Load image as float32 BGR [0,1]."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return None
    return img.astype(np.float32) / 255.0


class DeblurAugDataset(data.Dataset):
    """
    Enhanced deblurring dataset.

    Supports all original PairedImageDataset modes (lmdb / meta_info / folder)
    plus an optional `dataroot_random` folder of unpaired sharp images that
    get synthetic blur applied on-the-fly.

    New opt keys:
        dataroot_random   (str | None): folder of random sharp images
        random_ratio      (float, 0.3): fraction of each batch from random imgs
        use_mixup         (bool, False): MixUp between samples
        mixup_prob        (float, 0.2): probability of applying MixUp
        use_color_jitter  (bool, True)
        use_cutout        (bool, True)
        use_lq_noise      (bool, True)
        use_lq_jpeg       (bool, True)
        use_scale_crop    (bool, False)
    """

    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.file_client = None
        self.io_backend_opt = opt['io_backend']
        self.mean = opt.get('mean', None)
        self.std  = opt.get('std',  None)

        self.gt_folder = opt['dataroot_gt']
        self.lq_folder = opt['dataroot_lq']
        self.filename_tmpl = opt.get('filename_tmpl', '{}')

        # ── paired paths ──────────────────────────────────────────────────
        if self.io_backend_opt['type'] == 'lmdb':
            self.io_backend_opt['db_paths']    = [self.lq_folder, self.gt_folder]
            self.io_backend_opt['client_keys'] = ['lq', 'gt']
            self.paths = paired_paths_from_lmdb(
                [self.lq_folder, self.gt_folder], ['lq', 'gt'])
        elif opt.get('meta_info_file'):
            self.paths = paired_paths_from_meta_info_file(
                [self.lq_folder, self.gt_folder], ['lq', 'gt'],
                opt['meta_info_file'], self.filename_tmpl)
        else:
            self.paths = paired_paths_from_folder(
                [self.lq_folder, self.gt_folder], ['lq', 'gt'],
                self.filename_tmpl)

        # ── random unpaired images ────────────────────────────────────────
        self.random_paths = []
        random_root = opt.get('dataroot_random', None)
        if random_root and os.path.isdir(random_root):
            self.random_paths = _scan_images(random_root)
            print(f'[DeblurAugDataset] Found {len(self.random_paths)} random images in {random_root}')

        self.random_ratio = float(opt.get('random_ratio', 0.3))
        self.use_mixup    = opt.get('use_mixup', False)
        self.mixup_prob   = float(opt.get('mixup_prob', 0.2))

        # virtual length: enlarge by dataset_enlarge_ratio
        self._real_len = len(self.paths)
        enlarge = int(opt.get('dataset_enlarge_ratio', 1))
        self._virtual_len = self._real_len * enlarge

    # ── helpers ───────────────────────────────────────────────────────────

    def _get_paired(self, index):
        """Load one paired (lq, gt) sample from the main dataset."""
        if self.file_client is None:
            self.file_client = FileClient(
                self.io_backend_opt.pop('type'), **self.io_backend_opt)

        real_idx = index % self._real_len
        gt_path  = self.paths[real_idx]['gt_path']
        lq_path  = self.paths[real_idx]['lq_path']

        img_gt = imfrombytes(self.file_client.get(gt_path, 'gt'), float32=True)
        img_lq = imfrombytes(self.file_client.get(lq_path, 'lq'), float32=True)
        return img_gt, img_lq, gt_path, lq_path

    def _get_random_synthetic(self):
        """Load a random sharp image and synthesize a blurry LQ version."""
        path = random.choice(self.random_paths)
        img_gt = _load_img(path)
        if img_gt is None:
            # fallback to paired
            return None, None, path, path
        img_lq = synthesize_blur(img_gt)
        return img_gt, img_lq, path, path

    # ── __getitem__ ───────────────────────────────────────────────────────

    def __getitem__(self, index):
        is_train = self.opt.get('phase', 'train') == 'train'

        # decide source: paired vs synthetic random
        use_random = (is_train
                      and len(self.random_paths) > 0
                      and random.random() < self.random_ratio)

        if use_random:
            img_gt, img_lq, gt_path, lq_path = self._get_random_synthetic()
            if img_gt is None:
                use_random = False

        if not use_random:
            img_gt, img_lq, gt_path, lq_path = self._get_paired(index)

        # ── training augmentation ─────────────────────────────────────────
        if is_train:
            gt_size = self.opt['gt_size']

            # ensure minimum size
            img_gt, img_lq = padding(img_gt, img_lq, gt_size)

            # paired random crop
            img_gt, img_lq = paired_random_crop(
                img_gt, img_lq, gt_size, self.opt['scale'], gt_path)

            # rich augmentation
            img_gt, img_lq = deblur_augment(img_gt, img_lq, self.opt)

            # MixUp with another random sample
            if self.use_mixup and random.random() < self.mixup_prob:
                idx2 = random.randint(0, self._real_len - 1)
                gt2, lq2, _, _ = self._get_paired(idx2)
                gt2, lq2 = padding(gt2, lq2, gt_size)
                gt2, lq2 = paired_random_crop(gt2, lq2, gt_size, self.opt['scale'], gt_path)
                gt2, lq2 = deblur_augment(gt2, lq2, self.opt)
                img_gt, img_lq = mixup_pair(img_gt, img_lq, gt2, lq2)

        # ── to tensor ─────────────────────────────────────────────────────
        img_gt, img_lq = img2tensor([img_gt, img_lq], bgr2rgb=True, float32=True)

        if self.mean is not None or self.std is not None:
            normalize(img_lq, self.mean, self.std, inplace=True)
            normalize(img_gt, self.mean, self.std, inplace=True)

        return {'lq': img_lq, 'gt': img_gt, 'lq_path': lq_path, 'gt_path': gt_path}

    def __len__(self):
        return self._virtual_len
