# Dehazing Model Training Guide

## Quick Start (10-15 minutes)

For immediate testing, run the quick training script:

```bash
# Natural fog/haze model
python quick_train.py

# Satellite haze model
python quick_train.py --satellite
```

This trains for 2000 iterations on BSD500 (500 images). Good enough to test the feature.

---

## Full Training (Recommended)

For production-quality results, train with more data and iterations:

```bash
# Download all datasets (BSD500 + DIV2K + COCO = ~2300 images, ~6 GB)
python prepare_and_train.py --full

# Satellite haze with full data
python prepare_and_train.py --full --satellite

# Custom iteration count
python prepare_and_train.py --full --iters 50000
```

### What Gets Downloaded

| Dataset | Images | Size | Quality | Download Time |
|---------|--------|------|---------|---------------|
| BSD500 | 500 | 70 MB | Good | ~1 min |
| DIV2K | 800 | 5 GB | Excellent (2K resolution) | ~10-30 min |
| COCO (subset) | 1000 | 500 MB | Good (diverse scenes) | ~5 min |

**Total with `--full`:** ~2300 images, ~6 GB

---

## Training Options

```bash
# Use your own clean images
python prepare_and_train.py --data_dir /path/to/your/images

# Quick test (2000 iterations, ~15 min on GPU)
python prepare_and_train.py --iters 2000

# Medium training (50k iterations, ~2 hours on GPU)
python prepare_and_train.py --full --iters 50000

# Full training (100k iterations, ~4-6 hours on GPU)
python prepare_and_train.py --full --iters 100000
```

---

## After Training

1. **Find the checkpoint:**
   ```
   experiments/NAFNet-Dehazing-width32/models/net_g_latest.pth
   ```

2. **Copy to pretrained models folder:**
   ```bash
   cp experiments/NAFNet-Dehazing-width32/models/net_g_latest.pth \
      experiments/pretrained_models/NAFNet-Dehazing-width32.pth
   ```

3. **Restart the app:**
   ```bash
   python app.py
   ```

4. **Test it:**
   - Select "Dehazing (Fog/Satellite) — NAFNet 🌫️"
   - Upload a foggy/hazy image
   - Click "Restore"

---

## Training Performance

### GPU (Recommended)

| GPU | Batch Size | Time (2k iters) | Time (100k iters) |
|-----|------------|-----------------|-------------------|
| RTX 3060 | 8 | ~10 min | ~8 hours |
| RTX 3080 | 8 | ~7 min | ~6 hours |
| RTX 4090 | 16 | ~4 min | ~3 hours |

### CPU (Not Recommended)

Training on CPU is **extremely slow** (days for 100k iterations). Use GPU or cloud GPU (Colab, Kaggle, etc.).

---

## Monitoring Training

Training logs are saved to:
```
experiments/NAFNet-Dehazing-width32/
├── models/              ← checkpoints every 5000 iterations
├── training_states/     ← optimizer states for resuming
└── NAFNet-Dehazing-width32.log  ← training log
```

Watch the log:
```bash
tail -f experiments/NAFNet-Dehazing-width32/*.log
```

Key metrics to watch:
- **l_pix** (pixel loss) — should decrease over time
- **psnr** (validation PSNR) — should increase over time (>25 dB = good)

---

## Resuming Training

Training auto-resumes from the latest checkpoint if interrupted. Just run the same command again:

```bash
python prepare_and_train.py --full
```

It will detect existing checkpoints and continue from where it stopped.

---

## Using Your Own Dataset

### Option 1: Clean Images Only (Synthetic Haze)

Place clean images in a folder and let the script generate hazy versions:

```bash
python prepare_and_train.py --data_dir /path/to/clean/images
```

The script will:
1. Copy images to `datasets/dehazing/train/clean/`
2. Generate hazy versions on-the-fly during training
3. Train the model

### Option 2: Paired Clean + Hazy Images

If you have real hazy/clean pairs:

1. Organize your data:
   ```
   datasets/custom/
   ├── train/
   │   ├── clean/     ← clean images
   │   └── hazy/      ← corresponding hazy images (same filenames)
   └── val/
       ├── clean/
       └── hazy/
   ```

2. Copy a config:
   ```bash
   cp options/train/SIDD/NAFNet-width32.yml \
      options/train/Custom/NAFNet-width32.yml
   ```

3. Edit the yml:
   ```yaml
   name: NAFNet-Custom-Dehazing
   datasets:
     train:
       type: PairedImageDataset  # use real pairs
       dataroot_gt: ./datasets/custom/train/clean
       dataroot_lq: ./datasets/custom/train/hazy
   ```

4. Train:
   ```bash
   python basicsr/train.py -opt options/train/Custom/NAFNet-width32.yml
   ```

---

## Haze Synthesis Parameters

The synthetic haze model uses atmospheric scattering:

```
I(x) = J(x) · t(x) + A · (1 - t(x))
```

Where:
- `J(x)` = clean image
- `t(x) = exp(-β · d(x))` = transmission map
- `β` = haze density (beta_range in config)
- `A` = atmospheric light (A_range in config)
- `d(x)` = depth map (random smooth field)

### Tuning for Your Use Case

Edit `options/train/Dehazing/NAFNet-width32.yml`:

```yaml
# Light fog
beta_range: [0.3, 1.0]
A_range:    [0.8, 0.95]

# Heavy fog
beta_range: [1.5, 3.5]
A_range:    [0.6, 0.85]

# Satellite haze (flat layer)
satellite: true
beta_range: [0.3, 1.2]
A_range:    [0.75, 0.95]
```

---

## Troubleshooting

### "CUDA out of memory"

Reduce batch size in the yml:
```yaml
batch_size_per_gpu: 4  # was 8
```

### Training is very slow

- Check you're using GPU: `num_gpu: 1` in yml
- Reduce image size: `gt_size: 128` (was 256)
- Use fewer workers: `num_worker_per_gpu: 0`

### Loss is NaN or exploding

- Lower learning rate: `lr: !!float 5e-4` (was 1e-3)
- Check your images aren't corrupted
- Try a smaller model (width: 16 instead of 32)

### Model doesn't improve after 10k iterations

- You may need more data — use `--full`
- Try longer training — 100k iterations
- Check validation PSNR is increasing

---

## Cloud Training (Free GPU)

### Google Colab

1. Upload the NAFNet folder to Google Drive
2. Open a Colab notebook
3. Mount Drive and run:

```python
!cd /content/drive/MyDrive/NAFNet-main
!python prepare_and_train.py --full --iters 50000
```

### Kaggle

1. Create a new notebook
2. Add the NAFNet folder as a dataset
3. Enable GPU in settings
4. Run the training script

---

## Advanced: Multi-GPU Training

For faster training with multiple GPUs:

```bash
# 2 GPUs
python -m torch.distributed.launch --nproc_per_node=2 \
    basicsr/train.py -opt options/train/Dehazing/NAFNet-width32.yml \
    --launcher pytorch

# 4 GPUs
python -m torch.distributed.launch --nproc_per_node=4 \
    basicsr/train.py -opt options/train/Dehazing/NAFNet-width32.yml \
    --launcher pytorch
```

Update the yml:
```yaml
num_gpu: 2  # or 4
batch_size_per_gpu: 4  # per GPU
```

---

## FAQ

**Q: How many images do I need?**  
A: Minimum 200, recommended 1000+. The `--full` option gives you ~2300.

**Q: How long should I train?**  
A: 50k iterations is usually enough. 100k for best quality.

**Q: Can I train on CPU?**  
A: Technically yes, but it will take days. Use GPU or cloud GPU.

**Q: My images are very large (4K+). Will it work?**  
A: Yes, training crops 256×256 patches automatically. Inference handles any size.

**Q: Can I fine-tune a pretrained model?**  
A: Yes! Set `pretrain_network_g: path/to/checkpoint.pth` in the yml.

**Q: How do I know when training is done?**  
A: When validation PSNR stops improving (plateaus for 20k+ iterations).

---

## Next Steps

After training:
1. Test on your own foggy images
2. Compare with other models in the app
3. Check the quality metrics panel
4. Share your results!

For questions or issues, see the main README or open an issue on GitHub.
