"""
quick_train.py
==============
Quick training script for testing — trains for 2000 iterations (~10-15 min on GPU).
Uses only BSD500 (500 images, fast download).

This creates a working model quickly so you can test the dehazing feature.
For production use, run the full training with more data:
    python prepare_and_train.py --full --iters 100000

Usage:
    python quick_train.py              # natural fog
    python quick_train.py --satellite  # satellite haze
"""
import subprocess
import sys

if __name__ == "__main__":
    satellite = "--satellite" in sys.argv
    
    cmd = [
        sys.executable,
        "prepare_and_train.py",
        "--iters", "2000",
    ]
    if satellite:
        cmd.append("--satellite")
    
    print("="*70)
    print("Quick Training Mode")
    print("="*70)
    print("Dataset: BSD500 (500 images, ~70 MB)")
    print("Iterations: 2000 (~10-15 minutes on GPU)")
    print("Model: " + ("Satellite haze" if satellite else "Natural fog"))
    print("\nThis is a minimal training for testing only.")
    print("For production, run: python prepare_and_train.py --full")
    print("="*70 + "\n")
    
    subprocess.run(cmd, check=True)
