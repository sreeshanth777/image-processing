"""
test_dehazing.py
================
Run the trained dehazing model on any image and save the result.

Usage:
    python test_dehazing.py --input demo/foggy.jpg
    python test_dehazing.py --input demo/foggy.jpg --output result.png
"""
import argparse
import os
import sys
import numpy as np
import cv2
import torch
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
from basicsr.models.archs.NAFNet_arch import NAFNet

MODEL_PATH = "experiments/pretrained_models/NAFNet-Dehazing-width32.pth"

# model arch must match the trained config
MODEL_CFG = dict(
    width=32,
    enc_blk_nums=[2, 2, 4, 8],
    middle_blk_num=12,
    dec_blk_nums=[2, 2, 2, 2],
)


def load_model(path):
    net = NAFNet(**MODEL_CFG)
    state = torch.load(path, map_location='cpu')
    weights = state.get('params_ema') or state.get('params') or state
    net.load_state_dict(weights, strict=True)
    net.eval()
    return net


def dehaze(net, img_path, out_path):
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if img is None:
        print(f"[ERROR] Cannot read {img_path}")
        sys.exit(1)

    orig_h, orig_w = img.shape[:2]
    img_f = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    tensor = torch.from_numpy(img_f).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        out = net(tensor)
    out_np = out.squeeze(0).permute(1, 2, 0).clamp(0, 1).numpy()
    out_np = cv2.resize(out_np, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    out_u8 = (out_np * 255).round().astype(np.uint8)
    out_bgr = cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR)
    cv2.imwrite(out_path, out_bgr)
    print(f"[OK] Saved dehazed image → {out_path}")

    # quick PSNR estimate (input vs output — higher = more change)
    diff = np.abs(img_f - out_np).mean()
    print(f"     Mean pixel change: {diff:.4f}  (0=no change, >0.05=significant dehazing)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input',  required=True, help='Path to foggy input image')
    parser.add_argument('--output', default=None,  help='Output path (default: <input>_dehazed.png)')
    parser.add_argument('--model',  default=MODEL_PATH)
    args = parser.parse_args()

    if not os.path.exists(args.model):
        print(f"[ERROR] Model not found: {args.model}")
        print("Train it first:  python train_dehazing_now.py --iters 50000")
        sys.exit(1)

    out = args.output or str(Path(args.input).stem) + '_dehazed.png'

    print(f"Loading model from {args.model} …")
    net = load_model(args.model)
    print(f"Running inference on {args.input} …")
    dehaze(net, args.input, out)


if __name__ == '__main__':
    main()
