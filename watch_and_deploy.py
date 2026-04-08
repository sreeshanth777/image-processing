"""
Watches training progress and auto-copies the final checkpoint
to experiments/pretrained_models/NAFNet-Dehazing-CPU.pth
when training completes.

Run in a separate terminal:
    python watch_and_deploy.py
"""
import os, shutil, time, sys

SRC  = "experiments/NAFNet-Dehazing-CPU/models/net_g_latest.pth"
DST  = "experiments/pretrained_models/NAFNet-Dehazing-CPU.pth"
LOG  = "experiments/NAFNet-Dehazing-CPU/train_NAFNet-Dehazing-CPU.log"

print("Watching training... (Ctrl+C to stop)")
last_iter = 0

while True:
    # read last logged iteration from log file
    if os.path.exists(LOG):
        try:
            with open(LOG, "r", encoding="utf-8", errors="ignore") as f:
                lines = f.readlines()
            for line in reversed(lines):
                if "iter:" in line and "loss" in line.lower():
                    parts = line.split("iter:")
                    if len(parts) > 1:
                        it = int(parts[1].strip().split()[0].replace(",",""))
                        if it != last_iter:
                            last_iter = it
                            pct = last_iter / 5000 * 100
                            bar = "#" * int(pct // 5) + "-" * (20 - int(pct // 5))
                            print(f"\r  [{bar}] {last_iter}/5000  ({pct:.1f}%)", end="", flush=True)
                    break
        except Exception:
            pass

    # check if training finished (latest.pth exists and log says End of training)
    if os.path.exists(LOG):
        try:
            with open(LOG, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
            if "End of training" in content and os.path.exists(SRC):
                print("\n\nTraining complete! Copying model...")
                os.makedirs(os.path.dirname(DST), exist_ok=True)
                shutil.copy(SRC, DST)
                print(f"[OK] Model saved to: {DST}")
                print("\nRestart the app to activate the dehazing model:")
                print("   python app.py")
                sys.exit(0)
        except Exception:
            pass

    time.sleep(10)
