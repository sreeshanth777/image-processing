"""
Download random sharp images for synthetic deblurring training.
Sources: DIV2K (high-res), BSD500, and Unsplash-Lite (random photos).

Usage:
    python download_random_images.py              # default: 500 images
    python download_random_images.py --n 1000     # download 1000 images
    python download_random_images.py --source div2k bsd  # specific sources
"""
import argparse
import os
import sys
import urllib.request
import zipfile
import tarfile
import shutil
from pathlib import Path

OUT_DIR = Path("datasets/random_sharp")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Source definitions ────────────────────────────────────────────────────────

SOURCES = {
    "div2k": {
        "desc": "DIV2K validation set — 100 high-res sharp images",
        "url": "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip",
        "filename": "DIV2K_valid_HR.zip",
        "extract_subdir": "DIV2K_valid_HR",
    },
    "bsd": {
        "desc": "BSD500 — 500 natural images",
        "url": "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz",
        "filename": "BSR_bsds500.tgz",
        "extract_subdir": None,   # handled manually
    },
    "unsplash": {
        "desc": "Unsplash-Lite — random high-quality photos via direct download",
        "url": None,              # fetched individually below
    },
}

UNSPLASH_IDS = [
    # curated list of Unsplash photo IDs (landscape, indoor, street, nature)
    "photo-1506905925346-21bda4d32df4",
    "photo-1501854140801-50d01698950b",
    "photo-1470770841072-f978cf4d019e",
    "photo-1441974231531-c6227db76b6e",
    "photo-1518173946687-a4c8892bbd9f",
    "photo-1469474968028-56623f02e42e",
    "photo-1447752875215-b2761acb3c5d",
    "photo-1433086966358-54859d0ed716",
    "photo-1426604966848-d7adac402bff",
    "photo-1472214103451-9374bd1c798e",
    "photo-1475924156734-496f6cac6ec1",
    "photo-1504701954957-2010ec3bcec1",
    "photo-1500534314209-a25ddb2bd429",
    "photo-1490730141103-6cac27aaab94",
    "photo-1465146344425-f00d5f5c8f07",
]


def _progress(block_num, block_size, total_size):
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(100, downloaded * 100 / total_size)
        bar = int(pct / 2)
        sys.stdout.write(f'\r  [{"#"*bar}{" "*(50-bar)}] {pct:.1f}%')
        sys.stdout.flush()


def download_file(url, dest):
    print(f"  Downloading {Path(dest).name} …")
    try:
        urllib.request.urlretrieve(url, dest, reporthook=_progress)
        print()
    except Exception as e:
        print(f"\n  Warning: failed to download {url}: {e}")
        return False
    return True


def extract_images(archive, target_dir, exts={'.png', '.jpg', '.jpeg'}):
    """Extract only image files from archive into target_dir."""
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    try:
        if archive.endswith('.zip'):
            with zipfile.ZipFile(archive) as zf:
                for member in zf.namelist():
                    if Path(member).suffix.lower() in exts:
                        data = zf.read(member)
                        out = target_dir / Path(member).name
                        out.write_bytes(data)
                        count += 1
        elif archive.endswith(('.tgz', '.tar.gz')):
            with tarfile.open(archive) as tf:
                for member in tf.getmembers():
                    if Path(member.name).suffix.lower() in exts:
                        f = tf.extractfile(member)
                        if f:
                            out = target_dir / Path(member.name).name
                            out.write_bytes(f.read())
                            count += 1
    except Exception as e:
        print(f"  Warning: extraction error: {e}")
    return count


def download_div2k(tmp_dir):
    cfg = SOURCES["div2k"]
    print(f"\n[DIV2K] {cfg['desc']}")
    archive = tmp_dir / cfg["filename"]
    if not archive.exists():
        ok = download_file(cfg["url"], str(archive))
        if not ok:
            return 0
    print("  Extracting …")
    n = extract_images(str(archive), str(OUT_DIR))
    print(f"  Extracted {n} images.")
    return n


def download_bsd(tmp_dir):
    cfg = SOURCES["bsd"]
    print(f"\n[BSD500] {cfg['desc']}")
    archive = tmp_dir / cfg["filename"]
    if not archive.exists():
        ok = download_file(cfg["url"], str(archive))
        if not ok:
            return 0
    print("  Extracting …")
    n = extract_images(str(archive), str(OUT_DIR))
    print(f"  Extracted {n} images.")
    return n


def download_unsplash(n_images=200):
    """Download random images from Unsplash via their CDN."""
    print(f"\n[Unsplash] Downloading {n_images} random photos …")
    count = 0
    # Use Unsplash random endpoint (no API key needed for small batches)
    base = "https://source.unsplash.com/random/1280x960"
    for i in range(n_images):
        dest = OUT_DIR / f"unsplash_{i:04d}.jpg"
        if dest.exists():
            count += 1
            continue
        try:
            urllib.request.urlretrieve(f"{base}?sig={i}", str(dest))
            count += 1
            if (i + 1) % 20 == 0:
                print(f"  {i+1}/{n_images} downloaded …")
        except Exception as e:
            print(f"  Warning: {e}")
    print(f"  Downloaded {count} Unsplash images.")
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=500,
                        help='Total target number of random images')
    parser.add_argument('--source', nargs='+',
                        choices=['div2k', 'bsd', 'unsplash'],
                        default=['div2k', 'unsplash'],
                        help='Which sources to use')
    args = parser.parse_args()

    tmp_dir = Path("datasets/_tmp_downloads")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    if 'div2k' in args.source:
        total += download_div2k(tmp_dir)
    if 'bsd' in args.source:
        total += download_bsd(tmp_dir)
    if 'unsplash' in args.source:
        # fill remaining quota with Unsplash
        remaining = max(50, args.n - total)
        total += download_unsplash(remaining)

    print(f"\nDone. {total} random sharp images saved to: {OUT_DIR}")
    print("Now run training with:")
    print("  python -m basicsr.train -opt options/train/GoPro/NAFNet-width64-augmented.yml")


if __name__ == '__main__':
    main()
