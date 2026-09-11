"""
train_dehazing_now.py
=====================
Trains the dehazing model on the existing dataset immediately.
Uses the improved config: width=32, combined loss, 200k iters.

For a quick test run (~30-60 min on CPU):
    python train_dehazing_now.py --iters 10000

For a full quality run (several hours on CPU, best on GPU):
    python train_dehazing_now.py --iters 200000

After training, the model is auto-copied and the app will use it.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

TRAIN_DIR = Path("datasets/dehazing/train/clean")
VAL_DIR   = Path("datasets/dehazing/val/clean")
BASE_YML  = "options/train/Dehazing/NAFNet-CPU-fast.yml"
OUT_MODEL = "experiments/pretrained_models/NAFNet-Dehazing-CPU.pth"
EXP_NAME  = "NAFNet-Dehazing-CPU-fast"


def count_images(folder):
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
    if not folder.exists():
        return 0
    return sum(1 for f in folder.rglob('*') if f.suffix.lower() in exts)


def patch_yml(iters, batch_size, num_workers):
    with open(BASE_YML) as f:
        content = f.read()
    content = re.sub(r'total_iter:\s*\d+',         f'total_iter: {iters}',       content)
    content = re.sub(r'T_max:\s*\d+',              f'T_max: {iters}',            content)
    content = re.sub(r'warmup_iter:\s*\d+',        f'warmup_iter: {min(500, iters//20)}', content)
    content = re.sub(r'batch_size_per_gpu:\s*\d+', f'batch_size_per_gpu: {batch_size}', content)
    content = re.sub(r'num_worker_per_gpu:\s*\d+', f'num_worker_per_gpu: {num_workers}', content)
    val_freq = max(500, iters // 10)
    content = re.sub(r'val_freq:.*',               f'val_freq: !!float {val_freq}', content)
    content = re.sub(r'save_checkpoint_freq:.*',   f'save_checkpoint_freq: !!float 500', content)

    # auto-resume from latest training state if one exists
    states_dir = Path(f"experiments/{EXP_NAME}/training_states")
    if states_dir.exists():
        states = sorted(states_dir.glob("*.state"))
        if states:
            latest = states[-1]
            resume_iter = latest.stem  # filename is the iter number
            print(f"  Resuming from iter {resume_iter} ({latest.name})")
            content = re.sub(r'resume_state:\s*~',
                             f'resume_state: experiments/{EXP_NAME}/training_states/{latest.name}',
                             content)

    tmp = BASE_YML.replace('.yml', '_run.yml')
    with open(tmp, 'w') as f:
        f.write(content)
    return tmp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--iters',      type=int, default=50000,
                        help='Training iterations (default 50000, ~1-2h on CPU)')
    parser.add_argument('--batch',      type=int, default=4)
    parser.add_argument('--workers',    type=int, default=0)
    parser.add_argument('--satellite',  action='store_true',
                        help='Train satellite/aerial haze variant')
    args = parser.parse_args()

    n_train = count_images(TRAIN_DIR)
    n_val   = count_images(VAL_DIR)

    print("=" * 65)
    print("  NAFNet Dehazing — Improved Training")
    print("=" * 65)
    print(f"  Train images : {n_train}")
    print(f"  Val images   : {n_val}")
    print(f"  Iterations   : {args.iters}")
    print(f"  Batch size   : {args.batch}")
    print(f"  Mode         : {'Satellite/Aerial' if args.satellite else 'Natural Fog'}")
    print("=" * 65)

    if n_train == 0:
        print("\n[ERROR] No training images found in", TRAIN_DIR)
        print("Run:  python prepare_and_train.py  to download data first.")
        sys.exit(1)

    # patch yml
    yml = patch_yml(args.iters, args.batch, args.workers)

    # if satellite mode, patch the yml to enable satellite haze
    if args.satellite:
        with open(yml) as f:
            c = f.read()
        c = c.replace('satellite:  false', 'satellite:  true')
        with open(yml, 'w') as f:
            f.write(c)

    # clean up old experiment dir only if NOT resuming
    states_dir = Path(f"experiments/{EXP_NAME}/training_states")
    resuming = states_dir.exists() and any(states_dir.glob("*.state"))
    if not resuming:
        import shutil
        exp_dir = Path(f"experiments/{EXP_NAME}")
        if exp_dir.exists():
            shutil.rmtree(exp_dir, ignore_errors=True)

    cmd = [sys.executable, '-m', 'basicsr.train', '-opt', yml]
    print(f"\nRunning: {' '.join(cmd)}\n")

    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"\n[ERROR] Training failed (code {e.returncode})")
        sys.exit(1)

    # auto-copy checkpoint
    os.makedirs("experiments/pretrained_models", exist_ok=True)
    src = f"experiments/{EXP_NAME}/models/net_g_latest.pth"
    if os.path.exists(src):
        shutil.copy(src, OUT_MODEL)
        print(f"\n[OK] Model saved → {OUT_MODEL}")
        print("\nRestart the app to use the dehazing model:")
        print("    python app.py")
    else:
        print(f"\n[WARN] Checkpoint not found at {src}")
        # try any checkpoint
        exp_dir = Path(f"experiments/{EXP_NAME}/models")
        if exp_dir.exists():
            ckpts = sorted(exp_dir.glob("net_g_*.pth"))
            if ckpts:
                shutil.copy(str(ckpts[-1]), OUT_MODEL)
                print(f"[OK] Copied {ckpts[-1].name} → {OUT_MODEL}")

    # clean up tmp yml
    if os.path.exists(yml):
        os.remove(yml)

    print("\nDone.")


if __name__ == '__main__':
    main()
