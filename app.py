"""
NAFNet + Restormer Image Restoration App
with Quality Metrics panel, bar chart, noise histogram, change map, and metrics table.
"""
import io
import os
import sys
import urllib.request
from pathlib import Path

import cv2
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch
from PIL import Image as PILImage
from scipy.ndimage import uniform_filter1d

sys.path.insert(0, os.path.dirname(__file__))

from basicsr.models.archs.NAFNet_arch import NAFNet, NAFNetLocal
from basicsr.models.archs.Restormer_arch import Restormer

# ── model registry ────────────────────────────────────────────────────────────
MODELS_DIR = os.path.join(os.path.dirname(__file__), "experiments", "pretrained_models")
os.makedirs(MODELS_DIR, exist_ok=True)

MODEL_URLS = {
    "Denoising (SIDD) — NAFNet": {
        "url": "https://huggingface.co/mikestealth/nafnet-models/resolve/main/NAFNet-SIDD-width64.pth",
        "filename": "NAFNet-SIDD-width64.pth",
        "arch": "NAFNet",
        "width": 64, "enc_blk_nums": [2,2,4,8], "middle_blk_num": 12, "dec_blk_nums": [2,2,2,2],
    },
    "Deblurring (GoPro) — NAFNet": {
        "url": "https://huggingface.co/mikestealth/nafnet-models/resolve/main/NAFNet-GoPro-width64.pth",
        "filename": "NAFNet-GoPro-width64.pth",
        "arch": "NAFNetLocal",
        "width": 64, "enc_blk_nums": [1,1,1,28], "middle_blk_num": 1, "dec_blk_nums": [1,1,1,1],
    },
    "Denoising (Real) — Restormer 🤖": {
        "url": "https://huggingface.co/deepinv/Restormer/resolve/main/real_denoising.pth",
        "filename": "Restormer-real_denoising.pth", "arch": "Restormer",
    },
    "Denoising (Gaussian blind) — Restormer 🤖": {
        "url": "https://huggingface.co/deepinv/Restormer/resolve/main/gaussian_color_denoising_blind.pth",
        "filename": "Restormer-gaussian_blind.pth", "arch": "Restormer",
    },
    "Dehazing (Fog/Satellite) — NAFNet 🌫️": {
        "url": None,   # locally trained — no public download
        # try CPU-trained small model first, fall back to full model
        "filename": "NAFNet-Dehazing-CPU.pth",
        "filename_fallback": "NAFNet-Dehazing-width32.pth",
        "arch": "NAFNet",
        "width": 16,
        "enc_blk_nums": [1, 1, 2, 2],
        "middle_blk_num": 4,
        "dec_blk_nums": [1, 1, 1, 1],
        "width_fallback": 32,
        "enc_blk_nums_fallback": [2, 2, 4, 8],
        "middle_blk_num_fallback": 12,
        "dec_blk_nums_fallback": [2, 2, 2, 2],
    },
}

_loaded_models: dict = {}

def download_model(cfg):
    path = os.path.join(MODELS_DIR, cfg["filename"])
    if cfg.get("url") is None:
        return path   # locally trained — caller checks existence
    if not os.path.exists(path):
        print(f"Downloading {cfg['filename']} …")
        urllib.request.urlretrieve(cfg["url"], path)
    return path

def load_model(task):
    if task in _loaded_models:
        return _loaded_models[task]
    cfg = MODEL_URLS[task]
    pth = download_model(cfg)

    # for locally-trained models, try primary filename then fallback
    if not os.path.exists(pth) and cfg.get("filename_fallback"):
        pth_fb = os.path.join(MODELS_DIR, cfg["filename_fallback"])
        if os.path.exists(pth_fb):
            pth = pth_fb
            # use fallback arch params
            cfg = dict(cfg)
            cfg["width"]         = cfg["width_fallback"]
            cfg["enc_blk_nums"]  = cfg["enc_blk_nums_fallback"]
            cfg["middle_blk_num"]= cfg["middle_blk_num_fallback"]
            cfg["dec_blk_nums"]  = cfg["dec_blk_nums_fallback"]

    if not os.path.exists(pth):
        raise gr.Error(
            f"Model not trained yet. Run:\n\n"
            f"  python prepare_and_train.py\n\n"
            f"Then restart the app."
        )

    if cfg["arch"] == "Restormer":
        net = Restormer()
    elif cfg["arch"] == "NAFNet":
        net = NAFNet(width=cfg["width"], enc_blk_nums=cfg["enc_blk_nums"],
                     middle_blk_num=cfg["middle_blk_num"], dec_blk_nums=cfg["dec_blk_nums"])
    else:
        net = NAFNetLocal(width=cfg["width"], enc_blk_nums=cfg["enc_blk_nums"],
                          middle_blk_num=cfg["middle_blk_num"], dec_blk_nums=cfg["dec_blk_nums"])
    state = torch.load(pth, map_location="cpu")
    weights = state.get("params_ema") or state.get("params") or state
    net.load_state_dict(weights, strict=True)
    net.eval()
    _loaded_models[task] = net
    return net

# ── image helpers ─────────────────────────────────────────────────────────────
def to_rgb_float32(image) -> np.ndarray:
    if isinstance(image, (str, Path)):
        image = PILImage.open(str(image))
    if isinstance(image, PILImage.Image):
        image = np.array(image.convert("RGB"))
    if not isinstance(image, np.ndarray):
        raise ValueError(f"Unsupported image type: {type(image)}")
    if image.ndim == 2:
        image = np.stack([image]*3, axis=-1)
    elif image.shape[2] == 1:
        image = np.concatenate([image]*3, axis=-1)
    elif image.shape[2] == 4:
        alpha = image[:,:,3:4].astype(np.float32)/255.0
        rgb   = image[:,:,:3].astype(np.float32)
        image = (rgb*alpha + np.ones_like(rgb)*255*(1-alpha)).astype(np.uint8)
    img = image.astype(np.float32)
    if img.max() > 1.0:
        img /= 255.0 if img.max() <= 255.0 else 65535.0
    return np.clip(img, 0.0, 1.0)


# ── quality metrics ───────────────────────────────────────────────────────────
def compute_psnr(inp: np.ndarray, out: np.ndarray) -> float:
    """PSNR between input and output (both float32 [0,1])."""
    mse = np.mean((inp - out) ** 2)
    if mse < 1e-10:
        return 100.0
    return float(10 * np.log10(1.0 / mse))

def compute_ssim(inp: np.ndarray, out: np.ndarray) -> float:
    """Mean SSIM across RGB channels."""
    C1, C2 = (0.01**2), (0.03**2)
    scores = []
    for c in range(3):
        x, y = inp[:,:,c], out[:,:,c]
        mu_x, mu_y = x.mean(), y.mean()
        sig_x  = x.var()
        sig_y  = y.var()
        sig_xy = np.mean((x - mu_x)*(y - mu_y))
        num = (2*mu_x*mu_y + C1)*(2*sig_xy + C2)
        den = (mu_x**2 + mu_y**2 + C1)*(sig_x + sig_y + C2)
        scores.append(num/den)
    return float(np.mean(scores))

def compute_noise_reduction(inp: np.ndarray, out: np.ndarray) -> float:
    """
    Estimate % noise removed.
    Noise in input  = std of high-frequency residual (input - blurred input).
    Noise removed   = std of (input - output), which captures what the model cleaned.
    Reduction %     = noise_removed / noise_in * 100, capped at 100.
    """
    blurred = cv2.medianBlur((inp * 255).astype(np.uint8), 5).astype(np.float32) / 255.0
    noise_in      = float(np.std(inp - blurred)) + 1e-8
    noise_removed = float(np.std(inp - out))
    reduction = noise_removed / noise_in * 100.0
    return float(np.clip(reduction, 0.0, 100.0))

def compute_sharpness(img: np.ndarray) -> float:
    """Laplacian variance as sharpness proxy, normalised to [0,1]."""
    gray = cv2.cvtColor((img*255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    lap  = cv2.Laplacian(gray, cv2.CV_64F).var()
    # normalise: 0 = blurry, 1 = very sharp (cap at 3000)
    return float(np.clip(lap / 3000.0, 0.0, 1.0))

def compute_metrics(inp: np.ndarray, out: np.ndarray) -> dict:
    """All metrics. inp/out are float32 HWC [0,1], same spatial size."""
    if inp.shape != out.shape:
        out = cv2.resize(out, (inp.shape[1], inp.shape[0]), interpolation=cv2.INTER_LINEAR)

    noise_red  = compute_noise_reduction(inp, out)
    psnr       = compute_psnr(inp, out)
    ssim       = compute_ssim(inp, out)
    sharp_in   = compute_sharpness(inp)
    sharp_out  = compute_sharpness(out)
    sharp_ret  = (sharp_out / sharp_in * 100.0) if sharp_in > 1e-6 else 100.0
    sharp_ret  = float(np.clip(sharp_ret, 0.0, 100.0))

    # Quality score: weighted blend of noise reduction + SSIM + PSNR
    # PSNR contribution: normalise 0–45 dB range to 0–1
    psnr_norm  = float(np.clip(psnr / 45.0, 0.0, 1.0))
    # SSIM is already 0–1
    ssim_norm  = float(np.clip(ssim, 0.0, 1.0))
    # noise reduction 0–100 → 0–1
    nr_norm    = noise_red / 100.0
    # weighted: noise reduction matters most for denoising tasks
    quality    = (0.45 * nr_norm + 0.35 * ssim_norm + 0.20 * psnr_norm) * 100.0
    quality    = float(np.clip(quality, 0.0, 100.0))

    return {
        "noise_reduction": round(noise_red, 1),
        "psnr":            round(psnr, 2),
        "ssim":            round(ssim, 4),
        "sharpness_ret":   round(sharp_ret, 1),
        "quality_score":   round(quality, 1),
    }


# ── chart helpers ─────────────────────────────────────────────────────────────
_DARK_BG   = "#0f172a"
_SURFACE   = "#1e293b"
_ACCENT    = "#38bdf8"
_GREEN     = "#22c55e"
_AMBER     = "#f59e0b"
_RED       = "#ef4444"
_TEXT      = "#e2e8f0"
_MUTED     = "#94a3b8"

def _bar_color(value, low=40, high=70):
    if value >= high: return _GREEN
    if value >= low:  return _AMBER
    return _RED


def make_noise_profile_chart(inp: np.ndarray, out: np.ndarray) -> np.ndarray:
    """
    Side-by-side pixel intensity histograms (line graphs) for R, G, B channels.
    Left panel = input (before), Right panel = output (after).
    Clearly shows noise reduction: noisy images have wide/spiky distributions,
    clean images have smooth/narrow peaks.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=False)
    fig.patch.set_facecolor(_DARK_BG)

    channel_colors = ["#f87171", "#4ade80", "#60a5fa"]   # red, green, blue
    channel_names  = ["R", "G", "B"]
    bins = 256

    titles = ["Before Restoration (Input)", "After Restoration (Output)"]
    images = [inp, out]

    for ax, img, title in zip(axes, images, titles):
        ax.set_facecolor(_SURFACE)
        ax.set_title(title, color=_TEXT, fontsize=14, pad=10)
        ax.set_xlabel("Pixel Intensity (0–255)", color=_MUTED, fontsize=11)
        ax.set_ylabel("Frequency", color=_MUTED, fontsize=11)
        ax.tick_params(colors=_TEXT, labelsize=10)
        for spine in ax.spines.values():
            spine.set_edgecolor("#334155")
        ax.grid(color="#334155", linewidth=0.5, alpha=0.7)

        for c, (col, name) in enumerate(zip(channel_colors, channel_names)):
            channel = (img[:, :, c] * 255).astype(np.uint8).ravel()
            hist, edges = np.histogram(channel, bins=bins, range=(0, 255))
            centers = (edges[:-1] + edges[1:]) / 2
            # smooth slightly for readability
            hist_smooth = uniform_filter1d(hist.astype(float), size=4)
            ax.plot(centers, hist_smooth, color=col, linewidth=2.5,
                    label=name, alpha=0.9)
            ax.fill_between(centers, hist_smooth, alpha=0.15, color=col)

        ax.legend(fontsize=11, facecolor=_SURFACE, edgecolor="#334155",
                  labelcolor=_TEXT, loc="upper right")
        ax.set_xlim(0, 255)

    # annotation arrow showing improvement
    fig.text(0.5, 0.97, "Noise Profile: Before vs After",
             ha="center", va="top", color=_TEXT, fontsize=14, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.93], pad=1.5)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, facecolor=_DARK_BG)
    plt.close(fig)
    buf.seek(0)
    return np.array(PILImage.open(buf))


def make_diff_heatmap(inp: np.ndarray, out: np.ndarray) -> np.ndarray:
    """
    Difference heatmap: shows exactly WHERE the model made changes.
    Bright = large change (noise removed), dark = unchanged area.
    """
    diff = np.abs(inp.astype(np.float32) - out.astype(np.float32))
    diff_gray = diff.mean(axis=2)   # average across channels
    diff_norm = (diff_gray / (diff_gray.max() + 1e-8) * 255).astype(np.uint8)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    fig.patch.set_facecolor(_DARK_BG)

    panels = [
        (inp,       "Input",       None),
        (out,       "Output",      None),
        (diff_norm, "Change Map",  "hot"),
    ]

    for ax, (img, label, cmap) in zip(axes, panels):
        ax.set_facecolor(_SURFACE)
        ax.set_title(label, color=_TEXT, fontsize=11, pad=6)
        ax.axis("off")
        if cmap:
            im = ax.imshow(img, cmap=cmap, vmin=0, vmax=255)
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.ax.tick_params(colors=_MUTED, labelsize=7)
            cbar.outline.set_edgecolor("#334155")
        else:
            ax.imshow(img)

    fig.text(0.5, 0.97, "Restoration Change Map (brighter = more correction)",
             ha="center", va="top", color=_TEXT, fontsize=11, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.92], pad=1.2)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, facecolor=_DARK_BG)
    plt.close(fig)
    buf.seek(0)
    return np.array(PILImage.open(buf))


def make_bar_chart(m: dict) -> np.ndarray:
    """Horizontal bar chart of all 5 metrics normalised to 0-100."""
    labels = ["Noise\nReduction", "PSNR\n(norm)", "SSIM\n(norm)", "Sharpness\nRetained", "Quality\nScore"]
    psnr_norm  = min(m["psnr"] / 45.0 * 100, 100)
    ssim_norm  = m["ssim"] * 100
    values = [m["noise_reduction"], psnr_norm, ssim_norm, m["sharpness_ret"], m["quality_score"]]
    colors = [_bar_color(v) for v in values]

    fig, ax = plt.subplots(figsize=(7, 3.6))
    fig.patch.set_facecolor(_DARK_BG)
    ax.set_facecolor(_SURFACE)

    bars = ax.barh(labels, values, color=colors, height=0.55, zorder=3)
    ax.set_xlim(0, 110)
    ax.set_xlabel("Score (0 – 100)", color=_MUTED, fontsize=9)
    ax.set_title("Metrics Overview", color=_TEXT, fontsize=11, pad=10)

    ax.tick_params(colors=_TEXT, labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor(_SURFACE)
    ax.xaxis.label.set_color(_MUTED)
    ax.grid(axis="x", color="#334155", linewidth=0.6, zorder=0)

    # value labels
    for bar, val in zip(bars, values):
        ax.text(val + 1.5, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}", va="center", ha="left", color=_TEXT, fontsize=8.5)

    # legend
    patches = [
        mpatches.Patch(color=_GREEN, label="Good (≥70)"),
        mpatches.Patch(color=_AMBER, label="Fair (40–70)"),
        mpatches.Patch(color=_RED,   label="Low (<40)"),
    ]
    ax.legend(handles=patches, loc="lower right", fontsize=7.5,
              facecolor=_SURFACE, edgecolor="#334155", labelcolor=_TEXT)

    plt.tight_layout(pad=1.2)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, facecolor=_DARK_BG)
    plt.close(fig)
    buf.seek(0)
    return np.array(PILImage.open(buf))


def make_metrics_table_html(m: dict) -> str:
    """HTML table with metric name, raw value, normalised score, and rating."""
    psnr_norm = min(m["psnr"] / 45.0 * 100, 100)
    ssim_norm = m["ssim"] * 100

    def rating(v):
        if v >= 70: return f'<span style="color:{_GREEN};font-weight:600">Good</span>'
        if v >= 40: return f'<span style="color:{_AMBER};font-weight:600">Fair</span>'
        return f'<span style="color:{_RED};font-weight:600">Low</span>'

    rows = [
        ("Noise Reduction",   f'{m["noise_reduction"]}%',  f'{m["noise_reduction"]:.1f}/100', m["noise_reduction"]),
        ("PSNR",              f'{m["psnr"]} dB',            f'{psnr_norm:.1f}/100',            psnr_norm),
        ("SSIM",              f'{m["ssim"]}',               f'{ssim_norm:.1f}/100',            ssim_norm),
        ("Sharpness Retained",f'{m["sharpness_ret"]}%',     f'{m["sharpness_ret"]:.1f}/100',   m["sharpness_ret"]),
        ("Quality Score",     f'{m["quality_score"]}/100',  f'{m["quality_score"]:.1f}/100',   m["quality_score"]),
    ]

    row_html = ""
    for name, raw, norm, val in rows:
        bar_w = int(val)
        bar_c = _GREEN if val >= 70 else (_AMBER if val >= 40 else _RED)
        row_html += f"""
        <tr style="border-bottom:1px solid #334155">
          <td style="padding:10px 14px;color:{_TEXT};font-weight:500">{name}</td>
          <td style="padding:10px 14px;color:{_ACCENT};font-family:monospace">{raw}</td>
          <td style="padding:10px 14px;color:{_MUTED}">{norm}</td>
          <td style="padding:10px 14px;min-width:120px">
            <div style="background:#334155;border-radius:999px;height:8px">
              <div style="width:{bar_w}%;background:{bar_c};height:8px;border-radius:999px"></div>
            </div>
          </td>
          <td style="padding:10px 14px">{rating(val)}</td>
        </tr>"""

    return f"""
<div style="background:{_DARK_BG};border-radius:12px;padding:20px;
            font-family:'Inter',sans-serif;border:1px solid #334155;margin-top:8px">
  <h3 style="color:{_TEXT};margin:0 0 14px;font-size:15px">Metrics Table</h3>
  <table style="width:100%;border-collapse:collapse;font-size:13px">
    <thead>
      <tr style="border-bottom:2px solid #334155">
        <th style="padding:8px 14px;color:{_MUTED};text-align:left;font-weight:600">Metric</th>
        <th style="padding:8px 14px;color:{_MUTED};text-align:left;font-weight:600">Raw Value</th>
        <th style="padding:8px 14px;color:{_MUTED};text-align:left;font-weight:600">Score</th>
        <th style="padding:8px 14px;color:{_MUTED};text-align:left;font-weight:600">Bar</th>
        <th style="padding:8px 14px;color:{_MUTED};text-align:left;font-weight:600">Rating</th>
      </tr>
    </thead>
    <tbody>{row_html}</tbody>
  </table>
</div>"""

def metrics_html(m: dict) -> str:
    nr   = m["noise_reduction"]
    psnr = m["psnr"]
    ssim = m["ssim"]
    sr   = m["sharpness_ret"]
    qs   = m["quality_score"]

    if nr >= 70:
        bar_color = _GREEN; nr_label = "Excellent — significant noise removed"; nr_icon = "✅"
    elif nr >= 40:
        bar_color = _AMBER; nr_label = "Moderate noise reduction";              nr_icon = "🟡"
    else:
        bar_color = _RED;   nr_label = "Low noise reduction";                   nr_icon = "⚠️"

    qs_color = _GREEN if qs >= 70 else (_AMBER if qs >= 40 else _RED)

    def card(label, value, unit, color=_ACCENT):
        return f"""
        <div style="background:{_SURFACE};border:1px solid #334155;border-radius:10px;
                    padding:16px;text-align:center;">
          <div style="font-size:12px;color:{_MUTED};margin-bottom:6px;letter-spacing:.5px;
                      text-transform:uppercase">{label}</div>
          <div style="font-size:30px;font-weight:700;color:{color}">{value}</div>
          <div style="font-size:11px;color:{_MUTED};margin-top:2px">{unit}</div>
        </div>"""

    return f"""
<div style="background:{_DARK_BG};border-radius:14px;padding:24px;font-family:'Inter',sans-serif;
            border:1px solid #334155">

  <h2 style="text-align:center;color:{_TEXT};margin:0 0 4px;font-size:18px;letter-spacing:.3px">
    📊 Quality Metrics
  </h2>
  <p style="text-align:center;color:{_MUTED};font-size:12px;margin:0 0 20px;
            background:#1e3a5f;display:inline-block;padding:3px 12px;border-radius:999px;
            width:100%;box-sizing:border-box">
    Estimated Metrics (no ground truth)
  </p>

  <div style="background:{_SURFACE};border:1px solid #334155;border-radius:10px;
              padding:18px 22px;margin-bottom:14px">
    <div style="display:flex;align-items:center;gap:12px;margin-bottom:10px">
      <span style="font-size:28px;font-weight:700;color:{bar_color}">{nr}%</span>
      <span style="color:{_TEXT};font-size:14px;font-weight:600">Noise Reduction</span>
    </div>
    <div style="background:#334155;border-radius:999px;height:12px">
      <div style="width:{nr}%;background:linear-gradient(90deg,#0ea5e9,{bar_color});
                  height:12px;border-radius:999px"></div>
    </div>
    <div style="display:flex;justify-content:space-between;font-size:11px;
                color:{_MUTED};margin-top:5px">
      <span>0%</span><span>50%</span><span>100%</span>
    </div>
    <p style="margin:8px 0 0;font-size:13px;color:{_MUTED}">{nr_icon} {nr_label}</p>
  </div>

  <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:14px">
    {card("Quality Score", qs,   "/ 100", qs_color)}
    {card("PSNR",          psnr, "dB")}
    {card("SSIM",          ssim, "/ 1.0")}
    {card("Sharpness Retained", sr, "%")}
  </div>

  <div style="background:{_SURFACE};border:1px solid #334155;border-radius:10px;
              padding:14px 18px;font-size:12px;color:{_MUTED};line-height:1.9">
    <b style="color:{_TEXT}">Noise Reduction:</b> % of noise removed via median-residual analysis<br>
    <b style="color:{_TEXT}">PSNR:</b> Peak Signal-to-Noise Ratio in dB — higher is better (&gt;30 dB = good)<br>
    <b style="color:{_TEXT}">SSIM:</b> Structural Similarity Index — texture/structure preservation (1.0 = perfect)<br>
    <b style="color:{_TEXT}">Quality Score:</b> Weighted blend of noise reduction, SSIM and PSNR (0–100)<br>
    <b style="color:{_TEXT}">Sharpness Retained:</b> Edge clarity preserved after restoration — 100% = no blurring
  </div>
</div>
{make_metrics_table_html(m)}
"""


# ── inference + metrics ───────────────────────────────────────────────────────
MAX_RESTORMER_PX = 512

def run_inference(task: str, image):
    if image is None:
        raise gr.Error("Please upload an image first.")

    net = load_model(task)
    inp_f32 = to_rgb_float32(image)

    img = inp_f32.copy()
    if "Restormer" in task:
        h, w = img.shape[:2]
        longest = max(h, w)
        if longest > MAX_RESTORMER_PX:
            scale = MAX_RESTORMER_PX / longest
            nh, nw = max(1, int(h*scale)), max(1, int(w*scale))
            img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)

    tensor = torch.from_numpy(img).permute(2,0,1).unsqueeze(0)
    with torch.no_grad():
        out_t = net(tensor)
    out_f32 = out_t.squeeze(0).permute(1,2,0).clamp(0,1).numpy()

    inp_for_metrics = cv2.resize(inp_f32, (out_f32.shape[1], out_f32.shape[0]),
                                 interpolation=cv2.INTER_AREA) if inp_f32.shape != out_f32.shape else inp_f32
    m = compute_metrics(inp_for_metrics, out_f32)

    out_uint8    = (out_f32 * 255).round().astype(np.uint8)
    bar_chart    = make_bar_chart(m)
    noise_chart  = make_noise_profile_chart(inp_for_metrics, out_f32)
    diff_chart   = make_diff_heatmap(inp_for_metrics, out_f32)
    html         = metrics_html(m)
    return out_uint8, bar_chart, noise_chart, diff_chart, html


# ── Gradio UI ─────────────────────────────────────────────────────────────────
theme = gr.themes.Base(
    primary_hue=gr.themes.colors.sky,
    secondary_hue=gr.themes.colors.slate,
    neutral_hue=gr.themes.colors.slate,
    font=gr.themes.GoogleFont("Inter"),
).set(
    body_background_fill="#0f172a",
    body_background_fill_dark="#0f172a",
    block_background_fill="#1e293b",
    block_background_fill_dark="#1e293b",
    block_border_color="#334155",
    block_border_color_dark="#334155",
    block_label_text_color="#94a3b8",
    block_title_text_color="#e2e8f0",
    input_background_fill="#0f172a",
    input_background_fill_dark="#0f172a",
    input_border_color="#334155",
    button_primary_background_fill="#0ea5e9",
    button_primary_background_fill_hover="#38bdf8",
    button_primary_text_color="#0f172a",
    body_text_color="#e2e8f0",
    body_text_color_subdued="#94a3b8",
)

with gr.Blocks(title="NAFNet + Restormer Image Restoration") as demo:
    gr.Markdown("""
# Image Restoration — NAFNet (CNN) vs Restormer (Transformer)
Choose a model and upload any image. Quality metrics are computed automatically after restoration.

| Model | Architecture | Task |
|---|---|---|
| NAFNet | Pure CNN, no activations | Denoising / Deblurring / Dehazing |
| Restormer 🤖 | Transformer (channel-wise MDTA) | Real & Gaussian Denoising |

> **Note:** Restormer images are auto-resized to ≤512px on the longest side for CPU speed.
""")

    with gr.Accordion("📖 Model Selection Guide — Which model for which images?", open=False):
        gr.Markdown("""
### Quick Reference

| Your Image Type | Use This Model | Why |
|----------------|----------------|-----|
| 📱 Indoor photos, phone camera noise | **Denoising (SIDD) — NAFNet** | Trained on real smartphone noise |
| 🌙 Low-light / night photos | **Denoising (Real) — Restormer 🤖** | Best for extreme low-light |
| 🔬 Scientific images, synthetic noise | **Denoising (Gaussian blind) — Restormer 🤖** | Handles artificial Gaussian noise |
| 🏃 Motion blur, camera shake | **Deblurring (GoPro) — NAFNet** | Trained on action camera blur |
| 🌫️ Foggy landscapes, hazy photos | **Dehazing (Fog/Satellite) — NAFNet 🌫️** | Atmospheric scattering model ⚠️ needs training |
| 🛰️ Satellite/aerial imagery | **Dehazing (Fog/Satellite) — NAFNet 🌫️** | Flat haze layer ⚠️ needs training |
| 📜 Old scanned photos | **Denoising (Real) — Restormer 🤖** | Handles film grain + artifacts |

### Common Mistakes to Avoid

❌ Using denoising on blurry images → Use deblurring instead  
❌ Using deblurring on noisy images → Use denoising instead  
❌ Using SIDD on extreme low-light → Use Restormer "Real" instead  
❌ Expecting dehazing to work without training → Train it first (see below)

### Training the Dehazing Model

The dehazing model needs to be trained on your machine first.

**Quick test (10-15 min on GPU):**
```bash
python quick_train.py
```

**Full training (4-6 hours on GPU, recommended):**
```bash
python prepare_and_train.py --full
```

This auto-downloads ~2300 clean images (BSD500 + DIV2K + COCO, ~6 GB total) and trains the model.

**After training:**
```bash
# Copy the checkpoint
cp experiments/NAFNet-Dehazing-width32/models/net_g_latest.pth \\
   experiments/pretrained_models/NAFNet-Dehazing-width32.pth

# Restart the app
python app.py
```

📄 **Full guide:** See `DEHAZING_TRAINING.md` for detailed instructions, cloud GPU setup, troubleshooting, and more options.
📄 **Quick reference:** See `TRAINING_QUICKSTART.md` for one-command training.
""")

    with gr.Row():
        task = gr.Radio(
            choices=list(MODEL_URLS.keys()),
            value="Deblurring (GoPro) — NAFNet",
            label="Model / Task",
        )

    with gr.Row():
        inp = gr.Image(type="numpy", label="Input image",
                       sources=["upload", "webcam", "clipboard"])
        out_img = gr.Image(type="numpy", label="Restored image")

    btn = gr.Button("Restore", variant="primary")

    metrics_panel = gr.HTML(label="Quality Metrics")

    with gr.Row():
        bar_img   = gr.Image(type="numpy", label="Metrics Bar Chart")

    with gr.Row():
        noise_img = gr.Image(type="numpy", label="Noise Profile: Before vs After (Histogram)")
        diff_img  = gr.Image(type="numpy", label="Change Map: Where the model corrected")

    btn.click(fn=run_inference, inputs=[task, inp],
              outputs=[out_img, bar_img, noise_img, diff_img, metrics_panel])

    gr.Examples(
        examples=[
            ["Deblurring (GoPro) — NAFNet",               "demo/blurry.jpg"],
            ["Denoising (SIDD) — NAFNet",                 "demo/noisy.png"],
            ["Denoising (Real) — Restormer 🤖",           "demo/noisy.png"],
            ["Denoising (Gaussian blind) — Restormer 🤖", "demo/noisy.png"],
        ],
        inputs=[task, inp],
        outputs=[out_img, bar_img, noise_img, diff_img, metrics_panel],
        fn=run_inference,
        cache_examples=False,
    )

    # ── System Architecture diagram ───────────────────────────────────────────
    with gr.Accordion("🏗️ System Architecture Diagram", open=False):
        _arch_path = os.path.join(os.path.dirname(__file__), "system_architecture.png")
        if os.path.exists(_arch_path):
            gr.Image(value=_arch_path, type="filepath", label="System Architecture",
                     show_label=False, interactive=False)
        else:
            gr.Markdown("_Architecture diagram not found. Run `python generate_architecture.py` to create it._")
if __name__ == "__main__":
    demo.launch(theme=theme, share=True)
