# ------------------------------------------------------------------------
# Enhanced augmentations for deblurring training.
# Adds: color jitter, cutout, JPEG degradation on LQ, multi-scale crops,
#       synthetic motion/gaussian blur generation, and MixUp.
# ------------------------------------------------------------------------
import cv2
import numpy as np
import random
import math


# ── Geometric ────────────────────────────────────────────────────────────────

def random_rotate_90(imgs):
    """Randomly rotate by 0/90/180/270 degrees (applied identically to all)."""
    k = random.randint(0, 3)
    return [np.rot90(img, k).copy() for img in imgs]


def random_scale_crop(img_gt, img_lq, gt_size, min_scale=0.75, max_scale=1.25):
    """
    Random scale then crop: zooms in/out before the fixed-size crop.
    Helps the model generalise to different blur magnitudes.
    """
    scale = random.uniform(min_scale, max_scale)
    h, w = img_gt.shape[:2]
    new_h, new_w = max(gt_size, int(h * scale)), max(gt_size, int(w * scale))
    img_gt  = cv2.resize(img_gt,  (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    img_lq  = cv2.resize(img_lq,  (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    # random crop to gt_size
    top  = random.randint(0, new_h - gt_size)
    left = random.randint(0, new_w - gt_size)
    img_gt = img_gt[top:top+gt_size, left:left+gt_size]
    img_lq = img_lq[top:top+gt_size, left:left+gt_size]
    return img_gt, img_lq


# ── Colour ────────────────────────────────────────────────────────────────────

def color_jitter(img, brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05):
    """
    Apply random brightness/contrast/saturation/hue shift.
    Applied to GT only so the model learns colour-invariant restoration.
    img: float32 BGR [0,1]
    """
    # brightness
    if random.random() < 0.5:
        delta = random.uniform(-brightness, brightness)
        img = np.clip(img + delta, 0, 1)
    # contrast
    if random.random() < 0.5:
        factor = random.uniform(1 - contrast, 1 + contrast)
        mean = img.mean()
        img = np.clip((img - mean) * factor + mean, 0, 1)
    # saturation + hue via HSV
    if random.random() < 0.5:
        img_u8 = (img * 255).astype(np.uint8)
        hsv = cv2.cvtColor(img_u8, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] *= random.uniform(1 - saturation, 1 + saturation)  # sat
        hsv[:, :, 0] += random.uniform(-hue * 180, hue * 180)           # hue
        hsv = np.clip(hsv, 0, [179, 255, 255])
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32) / 255.0
    return img.astype(np.float32)


def channel_shuffle(img):
    """Randomly permute RGB channels — forces colour-agnostic features."""
    if random.random() < 0.3:
        idx = list(range(img.shape[2]))
        random.shuffle(idx)
        img = img[:, :, idx]
    return img


# ── Cutout / CutMix ──────────────────────────────────────────────────────────

def cutout(img_gt, img_lq, n_holes=1, max_size_ratio=0.2):
    """
    Zero out random rectangular regions on BOTH gt and lq identically.
    Forces the model to use context rather than memorising local patches.
    """
    h, w = img_gt.shape[:2]
    for _ in range(n_holes):
        cut_h = random.randint(1, max(1, int(h * max_size_ratio)))
        cut_w = random.randint(1, max(1, int(w * max_size_ratio)))
        y = random.randint(0, h - cut_h)
        x = random.randint(0, w - cut_w)
        img_gt[y:y+cut_h, x:x+cut_w] = 0.0
        img_lq[y:y+cut_h, x:x+cut_w] = 0.0
    return img_gt, img_lq


# ── Synthetic blur (applied to GT to create synthetic LQ) ────────────────────

def _motion_blur_kernel(size, angle):
    """Create a linear motion blur kernel."""
    kernel = np.zeros((size, size), dtype=np.float32)
    cx, cy = size // 2, size // 2
    rad = math.radians(angle)
    for i in range(size):
        t = i - cx
        x = int(round(cx + t * math.cos(rad)))
        y = int(round(cy + t * math.sin(rad)))
        if 0 <= x < size and 0 <= y < size:
            kernel[y, x] = 1.0
    s = kernel.sum()
    return kernel / s if s > 0 else kernel


def apply_motion_blur(img, max_kernel=21):
    """Apply random-direction motion blur to simulate camera shake."""
    ksize = random.choice([7, 9, 11, 15, 19, 21])
    ksize = min(ksize, max_kernel)
    angle = random.uniform(0, 360)
    kernel = _motion_blur_kernel(ksize, angle)
    blurred = cv2.filter2D(img, -1, kernel)
    return np.clip(blurred, 0, 1).astype(np.float32)


def apply_gaussian_blur(img):
    """Apply random Gaussian blur."""
    sigma = random.uniform(0.5, 3.0)
    ksize = int(2 * math.ceil(2 * sigma) + 1)
    blurred = cv2.GaussianBlur(img, (ksize, ksize), sigma)
    return np.clip(blurred, 0, 1).astype(np.float32)


def apply_defocus_blur(img):
    """Simulate lens defocus with a disk kernel."""
    radius = random.randint(3, 10)
    ksize = 2 * radius + 1
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    cv2.circle(kernel, (radius, radius), radius, 1.0, -1)
    kernel /= kernel.sum()
    blurred = cv2.filter2D(img, -1, kernel)
    return np.clip(blurred, 0, 1).astype(np.float32)


def synthesize_blur(img_gt):
    """
    Given a sharp GT image, synthesize a blurry LQ version using a
    randomly chosen blur type. Used when training on random/unpaired images.
    """
    choice = random.random()
    if choice < 0.45:
        return apply_motion_blur(img_gt)
    elif choice < 0.75:
        return apply_gaussian_blur(img_gt)
    else:
        return apply_defocus_blur(img_gt)


# ── LQ-only degradations (realistic noise on the blurry input) ───────────────

def add_gaussian_noise(img, max_sigma=0.03):
    """Add mild Gaussian noise to LQ only."""
    if random.random() < 0.4:
        sigma = random.uniform(0.005, max_sigma)
        noise = np.random.randn(*img.shape).astype(np.float32) * sigma
        img = np.clip(img + noise, 0, 1)
    return img


def add_jpeg_compression(img, min_quality=50, max_quality=95):
    """Simulate JPEG compression artefacts on LQ."""
    if random.random() < 0.3:
        quality = random.randint(min_quality, max_quality)
        img_u8 = (img * 255).clip(0, 255).astype(np.uint8)
        _, enc = cv2.imencode('.jpg', img_u8, [cv2.IMWRITE_JPEG_QUALITY, quality])
        img = cv2.imdecode(enc, cv2.IMREAD_COLOR).astype(np.float32) / 255.0
    return img


# ── MixUp ────────────────────────────────────────────────────────────────────

def mixup_pair(gt_a, lq_a, gt_b, lq_b, alpha=0.4):
    """
    MixUp between two training pairs.
    Blends both GT and LQ with the same lambda so the mapping stays valid.
    """
    lam = np.random.beta(alpha, alpha)
    gt_mix = lam * gt_a + (1 - lam) * gt_b
    lq_mix = lam * lq_a + (1 - lam) * lq_b
    return gt_mix.astype(np.float32), lq_mix.astype(np.float32)


# ── Master augment pipeline ───────────────────────────────────────────────────

def deblur_augment(img_gt, img_lq, opt):
    """
    Full augmentation pipeline for deblurring training.

    opt keys (all optional, with defaults):
        use_flip        (bool, True)
        use_rot         (bool, True)
        use_color_jitter(bool, True)
        use_cutout      (bool, True)
        use_lq_noise    (bool, True)
        use_lq_jpeg     (bool, True)
        use_scale_crop  (bool, False)  — needs gt_size
        gt_size         (int,  256)
    """
    use_flip         = opt.get('use_flip', True)
    use_rot          = opt.get('use_rot', True)
    use_color_jitter = opt.get('use_color_jitter', True)
    use_cutout       = opt.get('use_cutout', True)
    use_lq_noise     = opt.get('use_lq_noise', True)
    use_lq_jpeg      = opt.get('use_lq_jpeg', True)
    use_scale_crop   = opt.get('use_scale_crop', False)
    gt_size          = opt.get('gt_size', 256)

    # 1. Geometric: flip
    if use_flip and random.random() < 0.5:
        img_gt = cv2.flip(img_gt, 1)
        img_lq = cv2.flip(img_lq, 1)
    if use_flip and random.random() < 0.5:
        img_gt = cv2.flip(img_gt, 0)
        img_lq = cv2.flip(img_lq, 0)

    # 2. Geometric: 90° rotation
    if use_rot:
        k = random.randint(0, 3)
        if k:
            img_gt = np.rot90(img_gt, k).copy()
            img_lq = np.rot90(img_lq, k).copy()

    # 3. Random scale crop (optional)
    if use_scale_crop and img_gt.shape[0] >= gt_size and img_gt.shape[1] >= gt_size:
        img_gt, img_lq = random_scale_crop(img_gt, img_lq, gt_size)

    # 4. Colour jitter on GT (and copy to LQ to keep pair consistent)
    if use_color_jitter and random.random() < 0.6:
        img_gt = color_jitter(img_gt)
        # apply same brightness/contrast shift to LQ so pair stays valid
        img_lq = np.clip(img_lq + (img_gt.mean() - img_lq.mean()) * 0.3, 0, 1).astype(np.float32)

    # 5. Cutout
    if use_cutout and random.random() < 0.3:
        img_gt, img_lq = cutout(img_gt, img_lq)

    # 6. LQ-only degradations (make blurry input more realistic)
    if use_lq_noise:
        img_lq = add_gaussian_noise(img_lq)
    if use_lq_jpeg:
        img_lq = add_jpeg_compression(img_lq)

    return img_gt.astype(np.float32), img_lq.astype(np.float32)
