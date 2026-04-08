# Training Quickstart

## I want to test the dehazing feature NOW (10-15 minutes)

```bash
python quick_train.py
```

This downloads BSD500 (500 images, 70 MB) and trains for 2000 iterations.  
Good enough to test the feature. Requires GPU.

---

## I want production-quality results (4-6 hours)

```bash
python prepare_and_train.py --full
```

This downloads:
- BSD500 (500 images, 70 MB)
- DIV2K (800 images, 5 GB)
- COCO subset (1000 images, 500 MB)

Total: ~2300 images, trains for 100k iterations.

---

## After training

```bash
# Copy the checkpoint
cp experiments/NAFNet-Dehazing-width32/models/net_g_latest.pth \
   experiments/pretrained_models/NAFNet-Dehazing-width32.pth

# Restart the app
python app.py
```

The "Dehazing (Fog/Satellite)" option will now work.

---

## More options

```bash
# Satellite haze model
python prepare_and_train.py --full --satellite

# Use your own images
python prepare_and_train.py --data_dir /path/to/images

# Custom iteration count
python prepare_and_train.py --full --iters 50000
```

---

## Full documentation

See [DEHAZING_TRAINING.md](DEHAZING_TRAINING.md) for:
- Detailed training guide
- Performance benchmarks
- Troubleshooting
- Cloud GPU setup (Colab, Kaggle)
- Advanced options
