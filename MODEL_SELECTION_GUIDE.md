# Model Selection Guide

## Quick Reference Table

| Image Type | Recommended Model | Why |
|------------|------------------|-----|
| **Indoor photos with sensor noise** | Denoising (SIDD) — NAFNet | Trained on real smartphone camera noise |
| **Low-light / night photos** | Denoising (Real) — Restormer 🤖 | Best for real-world noise patterns |
| **Synthetic/artificial noise** | Denoising (Gaussian blind) — Restormer 🤖 | Handles Gaussian noise at any level |
| **Motion blur / camera shake** | Deblurring (GoPro) — NAFNet | Trained on action camera motion blur |
| **Out-of-focus / defocus blur** | Deblurring (GoPro) — NAFNet | Works for general blur types |
| **Foggy morning photos** | Dehazing (Fog/Satellite) — NAFNet 🌫️ | Atmospheric scattering model (needs training) |
| **Satellite/aerial imagery with haze** | Dehazing (Fog/Satellite) — NAFNet 🌫️ | Flat haze layer model (needs training) |
| **Old scanned photos** | Denoising (Real) — Restormer 🤖 | Handles film grain + scanner artifacts |
| **Video frames (compressed)** | Denoising (SIDD) — NAFNet | Good for compression artifacts |

---

## Detailed Breakdown

### 1. Denoising (SIDD) — NAFNet
**Best for:** Indoor photos, smartphone camera noise, low ISO noise

**Training data:** SIDD (Smartphone Image Denoising Dataset)
- Real noise from 5 smartphone cameras (iPhone 7, Pixel, S6 Edge, N6, G4)
- Indoor scenes with varying lighting
- ISO 100–3200 noise patterns

**When to use:**
- ✅ Photos from phone cameras or DSLRs
- ✅ Indoor/artificial lighting
- ✅ Moderate noise levels
- ❌ Not ideal for extreme low-light
- ❌ Not for motion blur

**Example scenarios:**
- Family photos taken indoors
- Product photography with high ISO
- Security camera footage

---

### 2. Deblurring (GoPro) — NAFNet
**Best for:** Motion blur, camera shake, action shots

**Training data:** GoPro dataset
- Real motion blur from GoPro cameras
- Dynamic scenes (people, objects in motion)
- Camera shake + subject motion

**When to use:**
- ✅ Blurry action shots
- ✅ Handheld camera shake
- ✅ Moving subjects
- ✅ Out-of-focus images (works reasonably)
- ❌ Not for noise removal
- ❌ Not for haze/fog

**Example scenarios:**
- Sports photography
- Street photography with motion
- Accidental camera shake
- Kids/pets in motion

---

### 3. Denoising (Real) — Restormer 🤖
**Best for:** Real-world noise, low-light, mixed degradation

**Training data:** Multiple real-world datasets
- Low-light photos
- Mixed noise patterns
- Real camera sensor noise

**When to use:**
- ✅ Extreme low-light / night photos
- ✅ Old photos with film grain
- ✅ Scanned documents/photos
- ✅ Unknown noise type
- ✅ When SIDD model doesn't work well
- ❌ Not for blur
- ❌ Slower than NAFNet (Transformer-based)

**Example scenarios:**
- Astrophotography
- Concert/event photography (dark venues)
- Vintage photo restoration
- Surveillance footage at night

---

### 4. Denoising (Gaussian blind) — Restormer 🤖
**Best for:** Synthetic noise, scientific images, controlled noise

**Training data:** Synthetic Gaussian noise at various levels
- Blind model (works at any noise level)
- Clean + artificially added noise

**When to use:**
- ✅ Medical imaging (MRI, CT scans)
- ✅ Scientific/microscopy images
- ✅ Artificially degraded images
- ✅ When you know the noise is Gaussian
- ❌ Not for real camera noise (use "Real" instead)
- ❌ Not for blur or haze

**Example scenarios:**
- Research images
- Synthetic test data
- Compressed/downsampled images
- Graphics/rendering noise

---

### 5. Dehazing (Fog/Satellite) — NAFNet 🌫️
**Best for:** Atmospheric haze, fog, satellite imagery

**Training approach:** Synthetic haze using atmospheric scattering model
- `I(x) = J(x)·t(x) + A·(1 - t(x))`
- Configurable haze density and atmospheric light

**When to use:**
- ✅ Foggy/misty outdoor photos
- ✅ Hazy landscape photography
- ✅ Satellite/aerial imagery
- ✅ Underwater images (similar physics)
- ❌ Not for noise or blur
- ⚠️ **Requires training first** (see below)

**Example scenarios:**
- Morning fog in landscapes
- Smoggy city photos
- Satellite earth observation
- Drone footage through haze
- Underwater photography

**Training instructions:**
```bash
# For natural fog/haze
python prepare_and_train.py

# For satellite imagery (flat haze layer)
python prepare_and_train.py --satellite

# Use your own clean images
python prepare_and_train.py --data_dir /path/to/images

# Quick test (2000 iterations, ~30 min on GPU)
python prepare_and_train.py --iters 2000
```

After training, copy the checkpoint:
```bash
cp experiments/NAFNet-Dehazing-width32/models/net_g_latest.pth \
   experiments/pretrained_models/NAFNet-Dehazing-width32.pth
```

---

## Architecture Comparison

### NAFNet (CNN)
- **Speed:** ⚡ Fast (pure convolutions)
- **Memory:** Low
- **Quality:** Excellent for trained tasks
- **Best for:** Denoising, deblurring, dehazing
- **Limitation:** Needs task-specific training

### Restormer (Transformer)
- **Speed:** 🐢 Slower (attention mechanism)
- **Memory:** Higher
- **Quality:** State-of-the-art for denoising
- **Best for:** Complex real-world noise
- **Limitation:** CPU inference is slow (auto-resized to 512px)

---

## Common Mistakes

❌ **Using denoising model on blurry images**
→ Won't work. Use deblurring model instead.

❌ **Using deblurring model on noisy images**
→ Won't work. Use denoising model instead.

❌ **Using SIDD model on extreme low-light**
→ Use Restormer "Real" instead.

❌ **Using Gaussian model on real camera noise**
→ Use SIDD or Restormer "Real" instead.

❌ **Expecting dehazing to work without training**
→ You must train the model first on clean images.

---

## Tips for Best Results

1. **Match the degradation type** — noise vs blur vs haze
2. **Try both NAFNet and Restormer** for denoising — one may work better
3. **Check the metrics panel** — Quality Score > 70 = good restoration
4. **For mixed degradation** (noise + blur), run denoising first, then deblurring
5. **Satellite images** — train with `--satellite` flag for better results
6. **If unsure** — try Restormer "Real" first (most general-purpose)

---

## Training Your Own Model

You can train NAFNet on any paired dataset (degraded + clean):

1. Organize your data:
   ```
   datasets/custom/train/clean/    ← clean images
   datasets/custom/train/degraded/ ← degraded images
   datasets/custom/val/clean/
   datasets/custom/val/degraded/
   ```

2. Copy and modify a config:
   ```bash
   cp options/train/SIDD/NAFNet-width32.yml \
      options/train/Custom/NAFNet-width32.yml
   ```

3. Update paths in the yml:
   ```yaml
   dataroot_gt: ./datasets/custom/train/clean
   dataroot_lq: ./datasets/custom/train/degraded
   ```

4. Train:
   ```bash
   python basicsr/train.py -opt options/train/Custom/NAFNet-width32.yml
   ```

---

## Performance Notes

- **NAFNet models:** ~270–460 MB, fast on CPU
- **Restormer models:** ~99 MB, slow on CPU (auto-resized to 512px)
- **Training:** Requires GPU, ~4–6 hours for 100k iterations
- **Inference:** CPU works but slow for large images (>1024px)
