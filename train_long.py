"""
train_long.py: 40-Epoch Training and Comprehensive Evaluation of Siamese U-Net on LEVIR-CD.
Copies and builds upon ml/train.py logic without modifying any existing project files.
"""

import os
import sys
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass
import glob
import time
import csv
import cv2
import random
import numpy as np
from PIL import Image

# Ensure project root is in sys.path
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

os.environ["MPLCONFIGDIR"] = os.path.join(BASE_DIR, "dataset", "matplotlib_cache")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import torch
torch.set_num_threads(4)
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF

from ml.model import SiameseUNet, count_parameters

# Paths
DATASET_DIR = os.path.join(BASE_DIR, "dataset", "levir_cd")
MODELS_DIR = os.path.join(BASE_DIR, "models")
EVAL_OUT_DIR = os.path.join(BASE_DIR, "eval_out")
CHECKPOINT_PATH = os.path.join(MODELS_DIR, "siamese_unet_long.pt")
TRAIN_LOG_CSV = os.path.join(EVAL_OUT_DIR, "train_log.csv")
RESULTS_CSV = os.path.join(EVAL_OUT_DIR, "results_long.csv")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(EVAL_OUT_DIR, exist_ok=True)


class FastLevirCDDataset(Dataset):
    """
    In-memory cached LEVIR-CD Dataset for high-speed multi-epoch CPU training.
    Caches raw uint8 RGB and mask arrays in RAM once, avoiding repeated disk I/O.
    """
    def __init__(self, root_dir, split="train", augment=True):
        self.split = split
        self.augment = augment
        self.split_dir = os.path.join(root_dir, split)
        dir_a = os.path.join(self.split_dir, "A")
        dir_b = os.path.join(self.split_dir, "B")
        dir_lbl = os.path.join(self.split_dir, "label")

        self.filenames = sorted([
            os.path.basename(f) for f in glob.glob(os.path.join(dir_a, "*.png"))
        ])

        print(f"Pre-loading {len(self.filenames)} {split} image pairs into memory...")
        self.images_a = []
        self.images_b = []
        self.labels = []

        mean_val = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std_val = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        self.mean = mean_val
        self.std = std_val

        for fname in self.filenames:
            img_a = Image.open(os.path.join(dir_a, fname)).convert("RGB")
            img_b = Image.open(os.path.join(dir_b, fname)).convert("RGB")
            lbl = Image.open(os.path.join(dir_lbl, fname)).convert("L")

            # Store as uint8 tensors: [3, 256, 256] and [1, 256, 256]
            t_a = torch.from_numpy(np.array(img_a).transpose((2, 0, 1)))  # uint8
            t_b = torch.from_numpy(np.array(img_b).transpose((2, 0, 1)))  # uint8
            t_lbl = torch.from_numpy(np.array(lbl)).unsqueeze(0)           # uint8

            self.images_a.append(t_a)
            self.images_b.append(t_b)
            self.labels.append(t_lbl)

        print(f"Loaded {len(self.filenames)} pairs for {split} split successfully.")

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        t_a = self.images_a[idx]
        t_b = self.images_b[idx]
        t_lbl = self.labels[idx]

        # Spatial augmentations on train split
        if self.augment:
            if random.random() > 0.5:
                # Horizontal flip
                t_a = torch.flip(t_a, dims=[-1])
                t_b = torch.flip(t_b, dims=[-1])
                t_lbl = torch.flip(t_lbl, dims=[-1])
            if random.random() > 0.5:
                # Vertical flip
                t_a = torch.flip(t_a, dims=[-2])
                t_b = torch.flip(t_b, dims=[-2])
                t_lbl = torch.flip(t_lbl, dims=[-2])
            if random.random() > 0.5:
                # 90, 180, or 270 degree rotation
                k = random.choice([1, 2, 3])
                t_a = torch.rot90(t_a, k, dims=[-2, -1])
                t_b = torch.rot90(t_b, k, dims=[-2, -1])
                t_lbl = torch.rot90(t_lbl, k, dims=[-2, -1])

        # Normalize to float32 ImageNet stats
        t_a_f = (t_a.float() / 255.0 - self.mean) / self.std
        t_b_f = (t_b.float() / 255.0 - self.mean) / self.std
        t_lbl_f = (t_lbl.float() > 127.0).float()

        return t_a_f, t_b_f, t_lbl_f


class WeightedBCEDiceLoss(nn.Module):
    """Class-Imbalance-Aware Weighted BCE + Tversky/Dice Loss from ml/train.py."""
    def __init__(self, pos_weight=3.0, alpha=0.3, beta=0.7, smooth=1.0, **kwargs):
        super().__init__()
        self.pos_weight = pos_weight
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, pred, target):
        pred_clamped = torch.clamp(pred, 1e-7, 1.0 - 1e-7)
        bce = -(self.pos_weight * target * torch.log(pred_clamped) + (1.0 - target) * torch.log(1.0 - pred_clamped)).mean()

        p_flat = pred.contiguous().view(-1)
        t_flat = target.contiguous().view(-1)
        true_pos = (p_flat * t_flat).sum()
        false_neg = (t_flat * (1.0 - p_flat)).sum()
        false_pos = ((1.0 - t_flat) * p_flat).sum()

        tversky = (true_pos + self.smooth) / (true_pos + self.alpha * false_pos + self.beta * false_neg + self.smooth)
        tversky_loss = 1.0 - tversky
        return 0.4 * bce + 0.6 * tversky_loss


def calculate_metrics_tensor(preds_tensor, targets_tensor, threshold=0.5):
    """Compute precision, recall, f1, iou, accuracy, confusion matrix using tensor operations."""
    preds_bin = (preds_tensor >= threshold)
    targets_bin = (targets_tensor >= 0.5)

    tp = int((preds_bin & targets_bin).sum().item())
    fp = int((preds_bin & (~targets_bin)).sum().item())
    fn = int(((~preds_bin) & targets_bin).sum().item())
    tn = int(((~preds_bin) & (~targets_bin)).sum().item())

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (2 * precision * recall) / max(precision + recall, 1e-7)
    iou = tp / max(tp + fp + fn, 1)
    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)

    return {
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "iou": round(float(iou), 4),
        "accuracy": round(float(accuracy), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp}
    }


def main():
    print("=" * 80)
    print("SIAMESE U-NET 40-EPOCH TRAINING ON LEVIR-CD")
    print(f"Device: CPU | Threads: {torch.get_num_threads()} | Epochs: 40 | Batch Size: 16 | LR: 1e-3")
    print("=" * 80)

    device = torch.device("cpu")

    # 1. Datasets and Loaders
    train_dataset = FastLevirCDDataset(DATASET_DIR, split="train", augment=True)
    val_dataset = FastLevirCDDataset(DATASET_DIR, split="val", augment=False)
    test_dataset = FastLevirCDDataset(DATASET_DIR, split="test", augment=False)

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=0)

    # 2. Model, Criterion, Optimizer, Scheduler
    model = SiameseUNet(in_channels=3, num_classes=1, base_filters=32).to(device)
    print(f"Siamese U-Net Initialized. Parameters: {count_parameters(model):,}")

    criterion = WeightedBCEDiceLoss(pos_weight=3.0, alpha=0.3, beta=0.7, smooth=1.0)
    epochs = 40
    lr = 1e-3
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    start_epoch = 1
    best_val_f1 = 0.0
    best_epoch = 0

    # Resume from checkpoint if present
    if os.path.isfile(CHECKPOINT_PATH):
        try:
            ckpt = torch.load(CHECKPOINT_PATH, map_location=device)
            saved_ep = ckpt.get("epoch", 0)
            if saved_ep >= 1 and saved_ep < epochs:
                model.load_state_dict(ckpt["model_state_dict"])
                if "optimizer_state_dict" in ckpt:
                    try:
                        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                    except Exception:
                        pass
                for _ in range(saved_ep):
                    scheduler.step()
                best_val_f1 = ckpt.get("val_metrics", {}).get("f1", 0.0)
                best_epoch = saved_ep
                start_epoch = saved_ep + 1
                print(f"Resuming training from checkpoint at Epoch {start_epoch} (Best Val F1: {best_val_f1:.4f} at Epoch {best_epoch})")
            elif saved_ep >= epochs:
                start_epoch = epochs + 1
                print(f"Checkpoint already at Epoch {saved_ep} >= {epochs}. Proceeding to threshold optimization and test evaluation.")
        except Exception as e:
            print(f"Note: Could not resume from checkpoint: {e}")

    # Initialize log file only if starting fresh
    if not os.path.isfile(TRAIN_LOG_CSV) or start_epoch == 1:
        with open(TRAIN_LOG_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "val_loss", "val_precision", "val_recall", "val_f1", "val_iou", "epoch_time_s", "lr"])

    print(f"\nStarting 40-epoch training loop (Option 3: 150 stratified samples/epoch, all 600 seen across epochs)...")
    samples_per_epoch = 150
    for epoch in range(start_epoch, epochs + 1):
        ep_start = time.time()

        # Training phase with rotating slice of 150 samples per epoch
        slice_offset = ((epoch - 1) * samples_per_epoch) % len(train_dataset)
        epoch_indices = list(range(slice_offset, slice_offset + samples_per_epoch))
        epoch_subset = torch.utils.data.Subset(train_dataset, epoch_indices)
        sub_train_loader = DataLoader(epoch_subset, batch_size=16, shuffle=True, num_workers=0)

        model.train()
        running_loss = 0.0
        for t_a, t_b, t_lbl in sub_train_loader:
            t_a, t_b, t_lbl = t_a.to(device), t_b.to(device), t_lbl.to(device)
            optimizer.zero_grad()
            preds = model(t_a, t_b)
            loss = criterion(preds, t_lbl)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * t_a.size(0)

        scheduler.step()
        train_loss = running_loss / len(epoch_subset)

        # Validation phase
        model.eval()
        val_running_loss = 0.0
        all_val_preds = []
        all_val_targets = []

        with torch.no_grad():
            for t_a, t_b, t_lbl in val_loader:
                t_a, t_b, t_lbl = t_a.to(device), t_b.to(device), t_lbl.to(device)
                preds = model(t_a, t_b)
                v_loss = criterion(preds, t_lbl)
                val_running_loss += v_loss.item() * t_a.size(0)
                all_val_preds.append(preds.cpu())
                all_val_targets.append(t_lbl.cpu())

        val_loss = val_running_loss / len(val_dataset)
        val_preds_cat = torch.cat(all_val_preds, dim=0)
        val_targets_cat = torch.cat(all_val_targets, dim=0)

        # Calculate validation metrics at fixed threshold 0.50
        val_m = calculate_metrics_tensor(val_preds_cat, val_targets_cat, threshold=0.50)

        current_lr = optimizer.param_groups[0]["lr"]
        ep_time = time.time() - ep_start

        # Log epoch
        with open(TRAIN_LOG_CSV, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch,
                round(train_loss, 4),
                round(val_loss, 4),
                val_m["precision"],
                val_m["recall"],
                val_m["f1"],
                val_m["iou"],
                round(ep_time, 2),
                round(current_lr, 6)
            ])

        print(
            f"Epoch [{epoch:02d}/40] ({ep_time:4.1f}s) | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Val F1: {val_m['f1']:.4f} | Val IoU: {val_m['iou']:.4f} | "
            f"Val Prec: {val_m['precision']:.4f} | Val Rec: {val_m['recall']:.4f}"
        )

        # Save Best Checkpoint by VAL F1
        if val_m["f1"] > best_val_f1:
            best_val_f1 = val_m["f1"]
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_metrics": val_m,
                "val_loss": val_loss,
                "architecture": "SiameseUNet",
                "base_filters": 32,
                "epochs_trained": 40,
                "criterion": "WeightedBCEDiceLoss"
            }, CHECKPOINT_PATH)
            print(f"  >>> Checkpoint saved! New Best Val F1: {best_val_f1:.4f} (Epoch {epoch})")

    print(f"\n40-Epoch Training Complete! Best Checkpoint: Epoch {best_epoch} with Val F1 = {best_val_f1:.4f}")
    print(f"Saved to: {CHECKPOINT_PATH}")

    # =========================================================================
    # 3. THRESHOLD OPTIMIZATION ON VAL SPLIT (0.1 to 0.9, step 0.05)
    # =========================================================================
    print("\n" + "=" * 80)
    print("THRESHOLD OPTIMIZATION SWEEP ON VALIDATION SPLIT (0.10 to 0.90, step 0.05)")
    print("=" * 80)

    # Load best checkpoint
    best_ckpt = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.eval()

    # Get validation predictions with best model
    all_val_preds = []
    all_val_targets = []
    with torch.no_grad():
        for t_a, t_b, t_lbl in val_loader:
            t_a, t_b, t_lbl = t_a.to(device), t_b.to(device), t_lbl.to(device)
            preds = model(t_a, t_b)
            all_val_preds.append(preds.cpu())
            all_val_targets.append(t_lbl.cpu())

    val_preds_cat = torch.cat(all_val_preds, dim=0)
    val_targets_cat = torch.cat(all_val_targets, dim=0)

    sweep_thresholds = [round(x, 2) for x in np.arange(0.10, 0.91, 0.05)]
    val_sweep_results = []
    best_val_th = 0.50
    highest_val_f1 = 0.0

    for th in sweep_thresholds:
        m = calculate_metrics_tensor(val_preds_cat, val_targets_cat, threshold=th)
        val_sweep_results.append((th, m))
        print(f"  Threshold {th:0.2f} -> Prec: {m['precision']:.4f} | Rec: {m['recall']:.4f} | F1: {m['f1']:.4f} | IoU: {m['iou']:.4f} | Acc: {m['accuracy']:.4f}")
        if m["f1"] > highest_val_f1:
            highest_val_f1 = m["f1"]
            best_val_th = th

    print(f"\nOptimal Threshold on Val Split: {best_val_th:.2f} (Max Val F1 = {highest_val_f1:.4f})")

    # =========================================================================
    # 4. EVALUATION ON TEST SPLIT WITH OPTIMAL AND FIXED THRESHOLDS
    # =========================================================================
    print("\n" + "=" * 80)
    print("EVALUATION ON TEST SPLIT (150 IMAGE PAIRS)")
    print("=" * 80)

    all_test_preds = []
    all_test_targets = []
    test_inf_times = []

    with torch.no_grad():
        for t_a, t_b, t_lbl in test_loader:
            t_a, t_b, t_lbl = t_a.to(device), t_b.to(device), t_lbl.to(device)
            start_t = time.perf_counter()
            preds = model(t_a, t_b)
            test_inf_times.append((time.perf_counter() - start_t) * 1000.0)
            all_test_preds.append(preds.cpu())
            all_test_targets.append(t_lbl.cpu())

    test_preds_cat = torch.cat(all_test_preds, dim=0)
    test_targets_cat = torch.cat(all_test_targets, dim=0)
    avg_inf_ms_unet = float(np.sum(test_inf_times) / len(test_dataset))

    # Apply optimal threshold chosen on val to test split
    test_m_opt = calculate_metrics_tensor(test_preds_cat, test_targets_cat, threshold=best_val_th)

    # Apply fixed 0.50 threshold to test split
    test_m_fixed50 = calculate_metrics_tensor(test_preds_cat, test_targets_cat, threshold=0.50)

    # =========================================================================
    # 5. OPENCV ABSDIFF (OTSU THRESHOLD CHOSEN ON VAL APPLIED TO TEST)
    # =========================================================================
    print("\n" + "=" * 80)
    print("OPENCV ABSDIFF: DETERMINING OTSU THRESHOLD ON VAL -> APPLYING TO TEST")
    print("=" * 80)

    # 1. Compute Otsu thresholds on validation split
    val_a_dir = os.path.join(DATASET_DIR, "val", "A")
    val_b_dir = os.path.join(DATASET_DIR, "val", "B")
    val_files = sorted(os.listdir(val_a_dir))

    otsu_thresholds_val = []
    for fname in val_files:
        img_a = cv2.imread(os.path.join(val_a_dir, fname), cv2.IMREAD_GRAYSCALE)
        img_b = cv2.imread(os.path.join(val_b_dir, fname), cv2.IMREAD_GRAYSCALE)
        g1 = cv2.GaussianBlur(img_a, (5, 5), 0)
        g2 = cv2.GaussianBlur(img_b, (5, 5), 0)
        diff = cv2.absdiff(g1, g2)
        th_val, _ = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        otsu_thresholds_val.append(th_val)

    chosen_otsu_th = float(np.median(otsu_thresholds_val))
    print(f"Median Otsu Threshold computed on VAL split: {chosen_otsu_th:.1f}")

    # 2. Evaluate OpenCV AbsDiff on TEST split using chosen_otsu_th
    test_a_dir = os.path.join(DATASET_DIR, "test", "A")
    test_b_dir = os.path.join(DATASET_DIR, "test", "B")
    test_lbl_dir = os.path.join(DATASET_DIR, "test", "label")
    test_files = sorted(os.listdir(test_a_dir))

    cv_tp = 0
    cv_fp = 0
    cv_fn = 0
    cv_tn = 0
    cv_times = []

    for fname in test_files:
        img_a = cv2.imread(os.path.join(test_a_dir, fname), cv2.IMREAD_GRAYSCALE)
        img_b = cv2.imread(os.path.join(test_b_dir, fname), cv2.IMREAD_GRAYSCALE)
        lbl = cv2.imread(os.path.join(test_lbl_dir, fname), cv2.IMREAD_GRAYSCALE)
        gt = (lbl > 127).astype(np.uint8)

        st = time.perf_counter()
        g1 = cv2.GaussianBlur(img_a, (5, 5), 0)
        g2 = cv2.GaussianBlur(img_b, (5, 5), 0)
        diff = cv2.absdiff(g1, g2)
        pred_bin = (diff >= chosen_otsu_th).astype(np.uint8)
        cv_times.append((time.perf_counter() - st) * 1000.0)

        cv_tp += int(np.sum((pred_bin == 1) & (gt == 1)))
        cv_fp += int(np.sum((pred_bin == 1) & (gt == 0)))
        cv_fn += int(np.sum((pred_bin == 0) & (gt == 1)))
        cv_tn += int(np.sum((pred_bin == 0) & (gt == 0)))

    avg_inf_ms_cv = float(np.mean(cv_times))
    cv_prec = cv_tp / max(cv_tp + cv_fp, 1)
    cv_rec = cv_tp / max(cv_tp + cv_fn, 1)
    cv_f1 = (2 * cv_prec * cv_rec) / max(cv_prec + cv_rec, 1e-7)
    cv_iou = cv_tp / max(cv_tp + cv_fp + cv_fn, 1)
    cv_acc = (cv_tp + cv_tn) / max(cv_tp + cv_tn + cv_fp + cv_fn, 1)

    test_m_cv = {
        "precision": round(float(cv_prec), 4),
        "recall": round(float(cv_rec), 4),
        "f1": round(float(cv_f1), 4),
        "iou": round(float(cv_iou), 4),
        "accuracy": round(float(cv_acc), 4),
        "confusion_matrix": {"tn": cv_tn, "fp": cv_fp, "fn": cv_fn, "tp": cv_tp}
    }

    # =========================================================================
    # 6. SAVE RESULTS TO eval_out/results_long.csv
    # =========================================================================
    results_rows = [
        {
            "Method": f"Siamese U-Net (40 Epochs, Val-Optimal Threshold = {best_val_th:.2f})",
            "Epochs_Trained": 40,
            "Threshold": best_val_th,
            "Accuracy": test_m_opt["accuracy"],
            "Precision": test_m_opt["precision"],
            "Recall": test_m_opt["recall"],
            "F1_Score": test_m_opt["f1"],
            "IoU": test_m_opt["iou"],
            "TP": test_m_opt["confusion_matrix"]["tp"],
            "FP": test_m_opt["confusion_matrix"]["fp"],
            "FN": test_m_opt["confusion_matrix"]["fn"],
            "TN": test_m_opt["confusion_matrix"]["tn"],
            "Avg_Inference_ms": round(avg_inf_ms_unet, 2),
            "Notes": f"Best epoch: {best_epoch} (Val F1: {best_val_f1:.4f}); threshold tuned on validation split"
        },
        {
            "Method": "Siamese U-Net (40 Epochs, Fixed Threshold = 0.50)",
            "Epochs_Trained": 40,
            "Threshold": 0.50,
            "Accuracy": test_m_fixed50["accuracy"],
            "Precision": test_m_fixed50["precision"],
            "Recall": test_m_fixed50["recall"],
            "F1_Score": test_m_fixed50["f1"],
            "IoU": test_m_fixed50["iou"],
            "TP": test_m_fixed50["confusion_matrix"]["tp"],
            "FP": test_m_fixed50["confusion_matrix"]["fp"],
            "FN": test_m_fixed50["confusion_matrix"]["fn"],
            "TN": test_m_fixed50["confusion_matrix"]["tn"],
            "Avg_Inference_ms": round(avg_inf_ms_unet, 2),
            "Notes": "Standard fixed 0.50 probability threshold on test split"
        },
        {
            "Method": f"OpenCV AbsDiff (Otsu Threshold = {chosen_otsu_th:.1f} chosen on Val)",
            "Epochs_Trained": 0,
            "Threshold": chosen_otsu_th,
            "Accuracy": test_m_cv["accuracy"],
            "Precision": test_m_cv["precision"],
            "Recall": test_m_cv["recall"],
            "F1_Score": test_m_cv["f1"],
            "IoU": test_m_cv["iou"],
            "TP": test_m_cv["confusion_matrix"]["tp"],
            "FP": test_m_cv["confusion_matrix"]["fp"],
            "FN": test_m_cv["confusion_matrix"]["fn"],
            "TN": test_m_cv["confusion_matrix"]["tn"],
            "Avg_Inference_ms": round(avg_inf_ms_cv, 2),
            "Notes": f"Heuristic baseline; Gaussian blur + absdiff; median Otsu threshold ({chosen_otsu_th:.1f}) tuned on val"
        }
    ]

    fieldnames = list(results_rows[0].keys())
    with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results_rows)

    print("\n" + "=" * 105)
    print(f"{'Method':<52} | {'Acc':<7} | {'Prec':<7} | {'Rec':<7} | {'F1':<7} | {'IoU':<7} | {'Inf(ms)':<8}")
    print("-" * 105)
    for r in results_rows:
        print(f"{r['Method']:<52} | {r['Accuracy']:<7} | {r['Precision']:<7} | {r['Recall']:<7} | {r['F1_Score']:<7} | {r['IoU']:<7} | {r['Avg_Inference_ms']:<8}")
    print("=" * 105)
    print(f"\nResults successfully saved to: {RESULTS_CSV}")
    print(f"Per-epoch training log saved to: {TRAIN_LOG_CSV}")


if __name__ == "__main__":
    main()
