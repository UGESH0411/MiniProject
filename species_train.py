import os
import csv
import shutil
import time
import argparse
import sys
import signal
from pathlib import Path
from datetime import datetime

import torch
from ultralytics import YOLO
from ultralytics.utils import LOGGER

# ── Base Paths ─────────────────────────────────────────────
BASE_DIR    = Path(__file__).resolve().parent
YAML        = BASE_DIR / "dataset_yolov8_obb/data.yaml"
PROJECT_DIR = BASE_DIR / "runs"
RUN_NAME    = "yolo11n_obb"
RUN_DIR     = PROJECT_DIR / RUN_NAME
METRICS_DIR = BASE_DIR / "metrics"
METRICS_DIR.mkdir(exist_ok=True)

# ── Hyper-parameters ───────────────────────────────────────
MODEL_WEIGHTS = "yolo11n-obb.pt"
IMAGE_SIZE    = 640
EPOCHS        = 150
PATIENCE      = 10        # Early stopping
BATCH         = -1
WORKERS       = 4
DEVICE        = 0
AMP           = True
OPTIMIZER     = "AdamW"
LR0           = 0.001
LRF           = 0.01
WARMUP_EPOCHS = 3
WEIGHT_DECAY  = 0.0005
MOSAIC        = 1.0
CLOSE_MOSAIC  = 10
SEED          = 42

CSV_LOG = METRICS_DIR / "training_log.csv"

_TRAIN_START = 0.0


# ── CSV Logging ────────────────────────────────────────────
CSV_FIELDS = [
    "epoch", "time_elapsed_s",
    "train/box_loss", "train/cls_loss", "train/dfl_loss",
    "val/box_loss",   "val/cls_loss",   "val/dfl_loss",
    "metrics/precision(B)", "metrics/recall(B)",
    "metrics/mAP50(B)",     "metrics/mAP50-95(B)",
]

def init_csv():
    with open(CSV_LOG, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()

def on_fit_epoch_end(trainer):
    metrics = trainer.metrics
    row = {
        "epoch": trainer.epoch + 1,
        "time_elapsed_s": round(time.time() - _TRAIN_START, 1),
    }

    for key, val in metrics.items():
        if key in CSV_FIELDS:
            try:
                row[key] = round(float(val), 6)
            except:
                row[key] = val

    with open(CSV_LOG, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=CSV_FIELDS).writerow(row)


# ── Device Selection ───────────────────────────────────────
def choose_device(cli_device):
    if cli_device:
        return cli_device
    if torch.cuda.is_available():
        return "0"
    print("CUDA not available. Using CPU.")
    return "cpu"


# ── Main ───────────────────────────────────────────────────
def main():
    global _TRAIN_START

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = choose_device(args.device)

    last_ckpt = RUN_DIR / "weights" / "last.pt"
    best_ckpt = RUN_DIR / "weights" / "best.pt"

    # Resume Logic
    if last_ckpt.exists():
        print(f"Resuming training from {last_ckpt}")
        model = YOLO(str(last_ckpt))
        resume = True
    else:
        print(f"Starting new training with {MODEL_WEIGHTS}")
        model = YOLO(MODEL_WEIGHTS)
        resume = False

    # Interrupt handler
    def handle_interrupt(sig, frame):
        print("\nTraining interrupted. Exiting safely...")
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_interrupt)

    # Register CSV callback
    init_csv()
    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

    print("=" * 60)
    print(f"YOLOv11n OBB Training | patience={PATIENCE}")
    print("=" * 60)

    _TRAIN_START = time.time()

    # ── Train (Early stopping included via patience) ──
    model.train(
        data          = str(YAML),
        task          = "obb",
        epochs        = EPOCHS,
        patience      = PATIENCE,   # Early stopping
        imgsz         = IMAGE_SIZE,
        batch         = BATCH,
        device        = device,
        workers       = WORKERS,
        amp           = AMP,
        optimizer     = OPTIMIZER,
        lr0           = LR0,
        lrf           = LRF,
        warmup_epochs = WARMUP_EPOCHS,
        weight_decay  = WEIGHT_DECAY,
        mosaic        = MOSAIC,
        close_mosaic  = CLOSE_MOSAIC,
        seed          = SEED,
        project       = str(PROJECT_DIR),
        name          = RUN_NAME,
        resume        = resume,      # Resume support
        exist_ok      = True,
        plots         = True,
        save          = True,
        save_period   = 10,
        verbose       = True,
    )

    elapsed = time.time() - _TRAIN_START
    print(f"\nTraining completed in {elapsed/60:.1f} minutes")

    if best_ckpt.exists():
        print(f"Best weights saved at: {best_ckpt}")
    else:
        print("Best weights not found.")


if __name__ == "__main__":
    main()