"""
prepare_and_train.py
====================
1. Downloads multiple free clean image datasets:
   - BSD500 (500 images, ~70 MB)
   - DIV2K (800 high-res images, ~5 GB) - optional, high quality
   - COCO subset (1000 images, ~500 MB)
2. Splits them into train / val.
3. Launches NAFNet training for fog dehazing.

Usage:
    python prepare_and_train.py                        # fog model, BSD500 only
    python prepare_and_train.py --full                 # all datasets (~6 GB)
    python prepare_and_train.py --satellite --full     # satellite haze, all data
    python prepare_and_train.py --data_dir /my/images  # use your own images
    python prepare_and_train.py --iters 20000          # quick test run
"""
import argparse
import os
import shutil
import subprocess
import sys
import urllib.request
import tarfile
import zipfile
import random
from pathlib import Path

TRAIN_DIR = "datasets/dehazing/train/clean"
VAL_DIR   = "datasets/dehazing/val/clean"

# Dataset URLs
BSD_URL   = "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz"
BSD_CACHE = "datasets/BSR_bsds500.tgz"

# DIV2K - high quality 2K resolution images (training set only, ~5GB)
DIV2K_URL = "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip"
DIV2K_CACHE = "datasets/DIV2K_train_HR.zip"

# COCO 2017 validation (5000 images, but we'll use 1000)
COCO_URL = "http://images.cocodataset.org/zips/val2017.zip"
COCO_CACHE = "datasets/coco_val2017.zip"


def download_with_progress(url, dst):
    """Download with progress bar."""
    def reporthook(count, block_size, total_size):
        percent = min(int(count * block_size * 100 / total_size), 100)
        sys.stdout.write(f"\r  Progress: {percent}% ({count*block_size//1024//1024} MB)")
        sys.stdout.flush()
    
    print(f"Downloading {os.path.basename(dst)} from {url}")
    urllib.request.urlretrieve(url, dst, reporthook)
    print()  # newline after progress


def download_bsd500():
    """Download and extract BSD500 dataset."""
    os.makedirs("datasets", exist_ok=True)
    if not os.path.exists(BSD_CACHE):
        download_with_progress(BSD_URL, BSD_CACHE)
    else:
        print("BSD500 archive already cached.")

    extract_dir = "datasets/BSR"
    if not os.path.exists(extract_dir):
        print("Extracting BSD500 …")
        with tarfile.open(BSD_CACHE, "r:gz") as tar:
            tar.extractall("datasets/")

    img_root = os.path.join(extract_dir, "BSDS500", "data", "images")
    all_imgs = []
    for split in ("train", "test", "val"):
        split_dir = os.path.join(img_root, split)
        if os.path.isdir(split_dir):
            for f in os.listdir(split_dir):
                if f.lower().endswith(".jpg"):
                    all_imgs.append(os.path.join(split_dir, f))

    print(f"[OK] BSD500: {len(all_imgs)} images")
    return all_imgs


def download_div2k():
    """Download and extract DIV2K training set (800 high-res images, ~5GB)."""
    os.makedirs("datasets", exist_ok=True)
    if not os.path.exists(DIV2K_CACHE):
        print("\nDownloading DIV2K is ~5 GB. This will take a while ...")
        download_with_progress(DIV2K_URL, DIV2K_CACHE)
    else:
        print("DIV2K archive already cached.")

    extract_dir = "datasets/DIV2K_train_HR"
    if not os.path.exists(extract_dir):
        print("Extracting DIV2K …")
        with zipfile.ZipFile(DIV2K_CACHE, 'r') as z:
            z.extractall("datasets/")

    all_imgs = [
        os.path.join(extract_dir, f)
        for f in os.listdir(extract_dir)
        if f.lower().endswith(('.png', '.jpg'))
    ]
    print(f"[OK] DIV2K: {len(all_imgs)} images")
    return all_imgs


def download_coco_subset(n=1000):
    """Download COCO val2017 and use a subset."""
    os.makedirs("datasets", exist_ok=True)
    if not os.path.exists(COCO_CACHE):
        print("\nCOCO val2017 is ~1 GB ...")
        download_with_progress(COCO_URL, COCO_CACHE)
    else:
        print("COCO archive already cached.")

    extract_dir = "datasets/val2017"
    if not os.path.exists(extract_dir):
        print("Extracting COCO …")
        with zipfile.ZipFile(COCO_CACHE, 'r') as z:
            z.extractall("datasets/")

    all_imgs = [
        os.path.join(extract_dir, f)
        for f in os.listdir(extract_dir)
        if f.lower().endswith(('.jpg', '.png'))
    ]
    random.shuffle(all_imgs)
    subset = all_imgs[:n]
    print(f"[OK] COCO: {len(subset)} images (subset of {len(all_imgs)})")
    return subset


def populate_dirs(images, val_ratio=0.1, max_val=20):
    """Copy images to train/val directories."""
    os.makedirs(TRAIN_DIR, exist_ok=True)
    os.makedirs(VAL_DIR,   exist_ok=True)

    # skip if already populated
    existing = len(os.listdir(TRAIN_DIR)) + len(os.listdir(VAL_DIR))
    if existing >= len(images) * 0.9:  # allow 10% tolerance
        print(f"Directories already populated ({existing} images). Skipping copy.")
        return

    print(f"\nCopying {len(images)} images to train/val directories ...")
    random.shuffle(images)
    n_val = min(max_val, max(1, int(len(images) * val_ratio)))
    val_imgs   = images[:n_val]
    train_imgs = images[n_val:]

    for i, src in enumerate(train_imgs):
        if i % 100 == 0:
            print(f"  Train: {i}/{len(train_imgs)}", end='\r', flush=True)
        dst = os.path.join(TRAIN_DIR, f"{Path(src).stem}_{i}{Path(src).suffix}")
        shutil.copy(src, dst)

    for i, src in enumerate(val_imgs):
        dst = os.path.join(VAL_DIR, f"{Path(src).stem}_{i}{Path(src).suffix}")
        shutil.copy(src, dst)

    print(f"\n[OK] Copied {len(train_imgs)} train / {len(val_imgs)} val images.")


def patch_yml_iters(yml_path, iters):
    """Override total_iter in the yml for quick runs."""
    with open(yml_path) as f:
        content = f.read()
    import re
    content = re.sub(r"total_iter:\s*\d+", f"total_iter: {iters}", content)
    content = re.sub(r"T_max:\s*\d+",      f"T_max: {iters}",      content)
    tmp = yml_path.replace(".yml", "_tmp.yml")
    with open(tmp, "w") as f:
        f.write(content)
    return tmp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",  default=None,
                        help="Path to your own clean image folder. "
                             "If not set, datasets are downloaded automatically.")
    parser.add_argument("--full",      action="store_true",
                        help="Download all datasets (BSD500 + DIV2K + COCO, ~6 GB total).")
    parser.add_argument("--satellite", action="store_true",
                        help="Train satellite haze model instead of fog model.")
    parser.add_argument("--iters",     type=int, default=100000,
                        help="Total training iterations (default 100000).")
    parser.add_argument("--quick",     action="store_true",
                        help="Quick test run: 2000 iterations (for testing the pipeline).")
    args = parser.parse_args()

    print("="*70)
    print("NAFNet Dehazing Training Setup")
    print("="*70)

    # ── 1. prepare data ───────────────────────────────────────────────────────
    if args.data_dir:
        if not os.path.exists(args.data_dir):
            print(f"\n[ERROR] Error: Path not found: {args.data_dir}")
            print("\nOptions:")
            print("  1. Run without --data_dir to auto-download datasets:")
            print("     python prepare_and_train.py")
            print("\n  2. Provide a valid FOLDER path containing images:")
            print("     python prepare_and_train.py --data_dir C:\\Users\\srees\\Downloads\\MyImageFolder")
            sys.exit(1)
        
        if os.path.isfile(args.data_dir):
            print(f"\n[ERROR] You provided a single file, not a folder:")
            print(f"  {args.data_dir}")
            print("\nThe script needs a FOLDER containing multiple images.")
            print("\nOptions:")
            print("  1. Put your images in a folder and provide the folder path:")
            folder_path = os.path.dirname(args.data_dir)
            print(f"     python prepare_and_train.py --data_dir \"{folder_path}\"")
            print("\n  2. Or run without --data_dir to auto-download datasets:")
            print("     python prepare_and_train.py")
            sys.exit(1)
        
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
        images = [
            os.path.join(args.data_dir, f)
            for f in os.listdir(args.data_dir)
            if os.path.isfile(os.path.join(args.data_dir, f)) and 
               os.path.splitext(f)[1].lower() in exts
        ]
        if not images:
            print(f"\n[ERROR] No images found in {args.data_dir}")
            print("\nSupported formats: .jpg, .jpeg, .png, .bmp, .tif, .tiff, .webp")
            print(f"\nFiles in directory: {os.listdir(args.data_dir)[:10]}")
            sys.exit(1)
        print(f"Using {len(images)} images from {args.data_dir}")
        populate_dirs(images)
    else:
        all_images = []
        
        # Always download BSD500 (small, fast)
        all_images.extend(download_bsd500())
        
        if args.full:
            # Download larger datasets
            all_images.extend(download_div2k())
            all_images.extend(download_coco_subset(1000))
        
        print(f"\nTotal images collected: {len(all_images)}")
        populate_dirs(all_images)

    # ── 2. pick config ────────────────────────────────────────────────────────
    if args.satellite:
        yml = "options/train/Dehazing/NAFNet-Satellite-width32.yml"
        out_model = "experiments/pretrained_models/NAFNet-Dehazing-width32.pth"
        exp_name  = "NAFNet-Satellite-Dehazing-width32"
    else:
        yml = "options/train/Dehazing/NAFNet-width32-improved.yml"
        out_model = "experiments/pretrained_models/NAFNet-Dehazing-width32.pth"
        exp_name  = "NAFNet-Dehazing-width32-improved"

    if args.iters != 100000:
        yml = patch_yml_iters(yml, args.iters)
        print(f"[OK] Patched total_iter -> {args.iters}")
    elif args.quick:
        yml = patch_yml_iters(yml, 2000)
        print("[OK] Quick mode: total_iter -> 2000")

    # ── 3. launch training ────────────────────────────────────────────────────
    cmd = [sys.executable, "-m", "basicsr.train", "-opt", yml]
    print("\n" + "="*70)
    print("Starting training ...")
    print("="*70)
    print(f"Command: {' '.join(cmd)}")
    print(f"Config:  {yml}")
    print(f"Iterations: {args.iters}")
    print(f"Model: {'Satellite haze' if args.satellite else 'Natural fog/haze'}")
    print("="*70 + "\n")
    
    try:
        subprocess.run(cmd, check=True)
        print("\n[OK] Training complete!")
        print("="*70)

        # auto-copy checkpoint to pretrained_models
        import shutil
        src = f"experiments/{exp_name}/models/net_g_latest.pth"
        os.makedirs("experiments/pretrained_models", exist_ok=True)
        if os.path.exists(src):
            shutil.copy(src, out_model)
            print(f"\n[OK] Model saved to: {out_model}")
            print("\nRestart the app to use the dehazing model:")
            print("   python app.py")
        else:
            print(f"\n[WARN] Checkpoint not found at {src}")
            print(f"Manually copy it to: {out_model}")
        print("="*70)
    except subprocess.CalledProcessError as e:
        print(f"\n[ERROR] Training failed with error code {e.returncode}")
        sys.exit(1)


if __name__ == "__main__":
    main()
