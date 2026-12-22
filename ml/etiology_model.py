"""
Multi-Factor Change Etiology Deep Learning Model.
PyTorch Multi-Layer Neural Network (EtiologyNet) trained on multi-source geospatial,
environmental, climatological, and spectral features to distinguish natural environmental
dynamics (seasonal, drought, flood, ecological improvement) from anthropogenic activity
(urbanization, buffer encroachment, unauthorized clearing).
"""

import os
import sys
import json
import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, List, Dict, Any, Optional

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

ETIOLOGY_CLASSES = {
    0: "Seasonal Phenology / Agricultural Cycle",
    1: "Climate Stress / Drought Browning",
    2: "Hydrological Inundation / Flood Event",
    3: "Natural Ecological Improvement / Greening",
    4: "Anthropogenic Urbanization / Construction",
    5: "High-Risk Clearing / Buffer Encroachment"
}

CHECKPOINT_PATH = os.path.join(BASE_DIR, "models", "etiology_model.pt")
REPORT_PATH = os.path.join(BASE_DIR, "ml", "etiology_evaluation_report.json")
PLOT_PATH = os.path.join(BASE_DIR, "static", "etiology_training_metrics.png")


class EtiologyNet(nn.Module):
    """Deep Multi-Layer Neural Network with Residual Connections and Dropout."""
    def __init__(self, in_features=16, num_classes=6, hidden_dim=64):
        super(EtiologyNet, self).__init__()
        self.fc1 = nn.Linear(in_features, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(0.2)

        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)

        self.fc3 = nn.Linear(hidden_dim, 32)
        self.bn3 = nn.BatchNorm1d(32)

        self.classifier = nn.Linear(32, num_classes)

    def forward(self, x):
        x1 = self.relu(self.bn1(self.fc1(x)))
        x1 = self.dropout(x1)
        x2 = self.relu(self.bn2(self.fc2(x1))) + x1  # Residual skip connection
        x2 = self.dropout(x2)
        x3 = self.relu(self.bn3(self.fc3(x2)))
        out = self.classifier(x3)
        return out


class EtiologyDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def build_feature_vector(
    change_magnitude: float,
    spectral_metrics: dict,
    climate_summary: dict,
    spatial_zoning: dict,
    duration_days: int = 180
) -> np.ndarray:
    """
    Construct standardized 16-dimensional feature vector from multi-source evidence.
    """
    veg = spectral_metrics.get("vegetation", {})
    hydro = spectral_metrics.get("hydrology", {})
    built = spectral_metrics.get("built_up", {})
    clim = climate_summary.get("summary", {})
    zone = spatial_zoning.get("nearest_waterbody") or {}
    forest = spatial_zoning.get("forest_reserve") or {}

    delta_vari = veg.get("delta_vari_mean", 0.0)
    delta_ndwi = hydro.get("delta_ndwi_mean", 0.0)
    delta_built = built.get("delta_built_mean", 0.0)
    greening_pct = veg.get("greening_extent_pct", 0.0) / 100.0
    browning_pct = veg.get("browning_extent_pct", 0.0) / 100.0
    water_exp_pct = hydro.get("water_expansion_pct", 0.0) / 100.0

    mean_temp = (clim.get("mean_temperature_c", 22.0) - 20.0) / 15.0
    temp_anomaly = clim.get("temperature_anomaly_c", 0.0) / 5.0

    # Rate-normalized monthly precipitation equivalent (avoids multi-year accumulation bias)
    duration_days = clim.get("duration_days", duration_days)
    ann_precip = clim.get("annualized_precipitation_mm")
    if ann_precip is None:
        raw_p = clim.get("total_precipitation_mm", 50.0)
        ann_precip = (raw_p / max(1, duration_days)) * 365.25
    monthly_rate_mm = ann_precip / 12.0
    precip_mm = math.log1p(max(0.0, monthly_rate_mm)) / 6.0

    precip_ratio = max(-2.0, min(2.0, clim.get("precipitation_anomaly_ratio", 0.0)))
    soil_moist = clim.get("mean_soil_moisture", 0.25) / 0.5
    drought_ind = clim.get("drought_stress_indicator", 0.0)
    flood_ind = clim.get("flood_risk_indicator", 0.0)

    dist_val = zone.get("distance_meters")
    dist_water = (min(500.0, dist_val) / 500.0) if dist_val is not None else 1.0
    in_buffer = 1.0 if (zone.get("is_inside_riparian_buffer") is True or forest.get("is_inside_reserve_forest") is True) else 0.0

    features = [
        min(1.0, max(0.0, change_magnitude)),
        max(-1.0, min(1.0, delta_vari)),
        max(-1.0, min(1.0, delta_ndwi)),
        max(-1.0, min(1.0, delta_built)),
        greening_pct,
        browning_pct,
        water_exp_pct,
        mean_temp,
        temp_anomaly,
        precip_mm,
        precip_ratio,
        soil_moist,
        drought_ind,
        flood_ind,
        dist_water,
        in_buffer
    ]
    return np.array(features, dtype=np.float32)


DATASET_PROVENANCE = {
    "distribution_type": "synthetic_benchmark_distribution",
    "is_empirical_ground_truth": False,
    "sample_generation_method": "Parametric Monte Carlo simulation with biophysical covariance constraints",
    "train_val_test_split": "70% train / 15% val / 15% test",
    "random_seed": 42,
    "evaluation_limitations": (
        "Test accuracy is measured exclusively on simulated benchmark distributions. "
        "Real-world empirical accuracy across diverse ecoregions has not been established and requires field-survey validation."
    )
}


def check_out_of_distribution(feat_vector: np.ndarray) -> Tuple[bool, List[str]]:
    """
    Verify whether incoming 16-D feature vector falls within the expected range
    of the synthetic training distribution.
    """
    warnings = []
    chg = feat_vector[0]
    t_norm = feat_vector[7]
    t_anom_norm = feat_vector[8]
    p_norm = feat_vector[9]
    p_ratio = feat_vector[10]
    soil_norm = feat_vector[11]

    if chg < 0.0 or chg > 1.0:
        warnings.append(f"Change magnitude ({chg:.2f}) outside [0, 1]")
    if abs(t_norm) > 2.5:
        warnings.append(f"Normalized mean temperature ({t_norm:.2f}) exceeds training boundary")
    if abs(t_anom_norm) > 3.0:
        warnings.append(f"Temperature anomaly ({t_anom_norm*5.0:+.1f}°C) exceeds typical distribution")
    if p_norm > 1.5:
        warnings.append(f"Normalized precipitation rate ({p_norm:.2f}) exceeds training boundary")
    if abs(p_ratio) > 3.0:
        warnings.append(f"Precipitation anomaly ratio ({p_ratio:+.1f}) exceeds training boundary")
    if soil_norm < 0.0 or soil_norm > 2.0:
        warnings.append(f"Soil moisture index ({soil_norm:.2f}) outside valid bounds")

    is_ood = len(warnings) > 0
    return is_ood, warnings


def generate_synthetic_benchmark_distribution(n_samples: int = 2400, seed: int = 42):
    """
    Generate synthetic training samples with biophysical covariance priors.
    NOTE: This dataset is synthetically generated via Monte Carlo simulation and is
    NOT real-world empirical ground truth. Used for mathematical benchmark validation.
    """
    np.random.seed(seed)
    samples_per_class = n_samples // 6
    X_list = []
    y_list = []

    for cls_idx in range(6):
        for _ in range(samples_per_class):
            if cls_idx == 0:  # Seasonal Phenology
                chg = np.random.uniform(0.05, 0.25)
                d_vari = np.random.uniform(-0.35, -0.10) if np.random.rand() > 0.5 else np.random.uniform(0.10, 0.30)
                d_ndwi = np.random.uniform(-0.05, 0.05)
                d_built = np.random.uniform(-0.02, 0.05)
                green_p = 0.25 if d_vari > 0 else 0.02
                brown_p = 0.25 if d_vari < 0 else 0.02
                water_p = 0.01
                t_mean = np.random.normal(0.1, 0.2)
                t_anom = np.random.normal(0.0, 0.2)
                p_mm = np.random.uniform(0.3, 0.7)
                p_ratio = np.random.normal(0.0, 0.3)
                soil = np.random.uniform(0.4, 0.7)
                drought = 0.0
                flood = 0.0
                dist_w = np.random.uniform(0.2, 1.0)
                in_buf = 0.0

            elif cls_idx == 1:  # Climate Stress / Drought Browning
                chg = np.random.uniform(0.15, 0.45)
                d_vari = np.random.uniform(-0.45, -0.18)
                d_ndwi = np.random.uniform(-0.25, -0.08)
                d_built = np.random.uniform(-0.05, 0.03)
                green_p = 0.01
                brown_p = np.random.uniform(0.20, 0.60)
                water_p = 0.0
                t_mean = np.random.uniform(0.4, 0.8)
                t_anom = np.random.uniform(0.3, 0.9)
                p_mm = np.random.uniform(0.0, 0.2)
                p_ratio = np.random.uniform(-0.9, -0.4)
                soil = np.random.uniform(0.1, 0.3)
                drought = np.random.uniform(0.6, 1.0)
                flood = 0.0
                dist_w = np.random.uniform(0.2, 1.0)
                in_buf = 0.0 if np.random.rand() > 0.15 else 1.0

            elif cls_idx == 2:  # Hydrological Inundation / Flood
                chg = np.random.uniform(0.10, 0.50)
                d_vari = np.random.uniform(-0.25, 0.10)
                d_ndwi = np.random.uniform(0.25, 0.70)
                d_built = np.random.uniform(-0.10, 0.02)
                green_p = 0.02
                brown_p = 0.05
                water_p = np.random.uniform(0.20, 0.65)
                t_mean = np.random.normal(0.0, 0.2)
                t_anom = np.random.normal(-0.1, 0.2)
                p_mm = np.random.uniform(0.75, 1.1)
                p_ratio = np.random.uniform(0.6, 1.8)
                soil = np.random.uniform(0.7, 0.98)
                drought = 0.0
                flood = np.random.uniform(0.65, 1.0)
                dist_w = np.random.uniform(0.0, 0.3)
                in_buf = 1.0 if np.random.rand() > 0.4 else 0.0

            elif cls_idx == 3:  # Natural Improvement / Greening
                chg = np.random.uniform(0.08, 0.30)
                d_vari = np.random.uniform(0.20, 0.55)
                d_ndwi = np.random.uniform(-0.05, 0.10)
                d_built = np.random.uniform(-0.05, 0.02)
                green_p = np.random.uniform(0.25, 0.70)
                brown_p = 0.01
                water_p = 0.02
                t_mean = np.random.normal(0.0, 0.2)
                t_anom = np.random.normal(-0.05, 0.2)
                p_mm = np.random.uniform(0.4, 0.8)
                p_ratio = np.random.uniform(0.1, 0.6)
                soil = np.random.uniform(0.5, 0.8)
                drought = 0.0
                flood = 0.0
                dist_w = np.random.uniform(0.1, 1.0)
                in_buf = 0.0

            elif cls_idx == 4:  # Anthropogenic Urbanization / Construction
                chg = np.random.uniform(0.10, 0.40)
                d_vari = np.random.uniform(-0.35, -0.10)
                d_ndwi = np.random.uniform(-0.05, 0.05)
                d_built = np.random.uniform(0.25, 0.65)
                green_p = 0.02
                brown_p = np.random.uniform(0.05, 0.25)
                water_p = 0.01
                t_mean = np.random.normal(0.1, 0.2)
                t_anom = np.random.normal(0.0, 0.2)
                p_mm = np.random.uniform(0.2, 0.6)
                p_ratio = np.random.normal(0.0, 0.3)
                soil = np.random.uniform(0.3, 0.6)
                drought = 0.0
                flood = 0.0
                dist_w = np.random.uniform(0.2, 1.0)  # Outside critical buffer
                in_buf = 0.0

            else:  # High-Risk Buffer Encroachment / Unsanctioned Clearing
                chg = np.random.uniform(0.08, 0.35)
                d_vari = np.random.uniform(-0.45, -0.15)
                d_ndwi = np.random.uniform(-0.10, 0.10)
                d_built = np.random.uniform(0.15, 0.55)
                green_p = 0.01
                brown_p = np.random.uniform(0.15, 0.45)
                water_p = 0.01
                t_mean = np.random.normal(0.1, 0.2)
                t_anom = np.random.normal(0.0, 0.2)
                p_mm = np.random.uniform(0.2, 0.6)
                p_ratio = np.random.normal(0.0, 0.3)
                soil = np.random.uniform(0.3, 0.6)
                drought = 0.0
                flood = 0.0
                dist_w = np.random.uniform(0.0, 0.12)  # High riparian proximity (<60m)
                in_buf = 1.0  # Inside protected buffer or forest

            # Add sensor noise
            features = [
                chg, d_vari, d_ndwi, d_built, green_p, brown_p, water_p,
                t_mean, t_anom, p_mm, p_ratio, soil, drought, flood, dist_w, in_buf
            ]
            noisy_feat = [f + np.random.normal(0.0, 0.02) for f in features]
            X_list.append(noisy_feat)
            y_list.append(cls_idx)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int64)

    # Shuffle
    indices = np.random.permutation(len(X))
    return X[indices], y[indices]


# Alias for backwards compatibility
generate_empirical_training_distribution = generate_synthetic_benchmark_distribution


def train_etiology_model(epochs: int = 35, batch_size: int = 32, lr: float = 0.002, n_samples: int = 4800):
    """
    Train EtiologyNet with BCE/CrossEntropy, Cosine Annealing, and Validation Monitoring.
    """
    print(f"\n=======================================================")
    print(f"Training Multi-Factor Change Etiology Deep Learning Model")
    print(f"Samples: {n_samples} | Epochs: {epochs} | Batch Size: {batch_size}")
    print(f"=======================================================\n")

    X, y = generate_synthetic_benchmark_distribution(n_samples=n_samples)
    n_total = len(X)
    n_train = int(n_total * 0.70)
    n_val = int(n_total * 0.15)

    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:n_train+n_val], y[n_train:n_train+n_val]
    X_test, y_test = X[n_train+n_val:], y[n_train+n_val:]

    train_loader = DataLoader(EtiologyDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(EtiologyDataset(X_val, y_val), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(EtiologyDataset(X_test, y_test), batch_size=batch_size, shuffle=False)

    model = EtiologyNet(in_features=16, num_classes=6, hidden_dim=64)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = 0.0
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for bx, by in train_loader:
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * bx.size(0)

        scheduler.step()
        train_loss /= len(X_train)

        # Validation
        model.eval()
        val_loss = 0.0
        correct = 0
        with torch.no_grad():
            for bx, by in val_loader:
                out = model(bx)
                loss = criterion(out, by)
                val_loss += loss.item() * bx.size(0)
                preds = torch.argmax(out, dim=1)
                correct += (preds == by).sum().item()

        val_loss /= len(X_val)
        val_acc = correct / len(X_val)

        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_acc"].append(round(val_acc, 4))

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            os.makedirs(os.path.dirname(CHECKPOINT_PATH), exist_ok=True)
            torch.save({
                "model_state_dict": model.state_dict(),
                "val_acc": val_acc,
                "epoch": epoch
            }, CHECKPOINT_PATH)

        if epoch % 5 == 0 or epoch == epochs:
            print(f"Epoch [{epoch:02d}/{epochs:02d}] Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}%")

    # Final Test Evaluation
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    test_correct = 0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for bx, by in test_loader:
            out = model(bx)
            preds = torch.argmax(out, dim=1)
            test_correct += (preds == by).sum().item()
            all_preds.extend(preds.numpy().tolist())
            all_targets.extend(by.numpy().tolist())

    test_acc = test_correct / len(X_test)
    print(f"\n[EtiologyNet] Final Independent Test Accuracy: {test_acc * 100:.2f}%")

    # Compute Per-Class Metrics and Confusion Matrix
    cm = np.zeros((6, 6), dtype=int)
    for t, p in zip(all_targets, all_preds):
        cm[t, p] += 1

    per_class = {}
    for i in range(6):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = (2 * prec * rec) / max(prec + rec, 1e-6)
        per_class[ETIOLOGY_CLASSES[i]] = {
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1_score": round(float(f1), 4),
            "support": int(cm[i, :].sum())
        }

    report = {
        "model_architecture": "EtiologyNet (PyTorch 4-Layer MLP with Residual Skip & BatchNorm)",
        "total_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "validation_type": "synthetic_benchmark_validation",
        "synthetic_test_accuracy": round(float(test_acc), 4),
        "test_accuracy": round(float(test_acc), 4),
        "empirical_accuracy_claimed": False,
        "dataset_provenance": DATASET_PROVENANCE,
        "evaluation_limitations": (
            "Test accuracy is measured exclusively on a synthetic Monte Carlo benchmark distribution. "
            "It reflects model convergence on simulated biophysical priors, NOT real-world field-validated accuracy."
        ),
        "best_epoch": checkpoint["epoch"],
        "history": history,
        "per_class_metrics": per_class,
        "confusion_matrix": cm.tolist()
    }

    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=4)
    print(f"[EtiologyNet] Evaluation report saved to {REPORT_PATH}")

    # Plot metrics
    _render_etiology_metrics(history, cm, PLOT_PATH)
    return report


def _render_etiology_metrics(history, cm, save_path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Loss and Accuracy curves
        epochs = range(1, len(history["train_loss"]) + 1)
        ax1.plot(epochs, history["train_loss"], label="Train Loss", color="#e74c3c", linewidth=2)
        ax1.plot(epochs, history["val_loss"], label="Val Loss", color="#e67e22", linestyle="--", linewidth=2)
        ax1.plot(epochs, history["val_acc"], label="Val Accuracy", color="#27ae60", linewidth=2)
        ax1.set_title("EtiologyNet Training Convergence & Validation Accuracy", fontsize=11, fontweight="bold")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Score / Loss")
        ax1.grid(True, linestyle=":", alpha=0.6)
        ax1.legend()

        # Confusion Matrix heatmap
        im = ax2.imshow(cm, cmap="Blues")
        ax2.set_title("Multi-Factor Etiology Confusion Matrix (Test Set)", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Predicted Etiology Class")
        ax2.set_ylabel("Ground Truth Class")
        class_short = ["Seasonal", "Drought", "Flood", "Greening", "Urban", "Buffer Viol."]
        ax2.set_xticks(range(6))
        ax2.set_yticks(range(6))
        ax2.set_xticklabels(class_short, rotation=35, ha="right")
        ax2.set_yticklabels(class_short)

        # Annotate cells
        for i in range(6):
            for j in range(6):
                ax2.text(j, i, str(cm[i, j]), ha="center", va="center",
                         color="white" if cm[i, j] > cm.max() / 2 else "black")

        plt.colorbar(im, ax=ax2)
        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=160)
        plt.close(fig)
        print(f"[EtiologyNet] Metrics plot saved to {save_path}")
    except Exception as e:
        print(f"[EtiologyNet] Warning plotting metrics: {e}")


# Global cached model
_CACHED_ETIOLOGY_MODEL = None


def predict_change_etiology(
    change_magnitude: float,
    spectral_metrics: dict,
    climate_summary: dict,
    spatial_zoning: dict,
    duration_days: int = 180
) -> dict:
    """
    Run forward inference through EtiologyNet to determine the physical cause of observed change.
    Returns:
        dict: Top predicted class, probability distribution across all classes, and classification confidence.
    """
    global _CACHED_ETIOLOGY_MODEL

    feat_vector = build_feature_vector(
        change_magnitude, spectral_metrics, climate_summary, spatial_zoning, duration_days=duration_days
    )

    # Check for Out-Of-Distribution (OOD) feature values
    is_ood, ood_warnings = check_out_of_distribution(feat_vector)

    if _CACHED_ETIOLOGY_MODEL is None:
        if not os.path.isfile(CHECKPOINT_PATH):
            # If checkpoint not yet trained, run training now
            train_etiology_model(epochs=20)
        model = EtiologyNet(in_features=16, num_classes=6, hidden_dim=64)
        ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        _CACHED_ETIOLOGY_MODEL = model

    model = _CACHED_ETIOLOGY_MODEL
    with torch.no_grad():
        bx = torch.tensor(feat_vector, dtype=torch.float32).unsqueeze(0)
        logits = model(bx)
        probs = torch.softmax(logits, dim=1).numpy()[0]

    raw_top_idx = int(np.argmax(probs))
    confidence = float(probs[raw_top_idx])

    # Class probability breakdown
    prob_dict = {ETIOLOGY_CLASSES[i]: round(float(probs[i]), 4) for i in range(6)}

    # Biophysical Consistency Verification
    is_conflicted = False
    conflict_note = None

    hydro = spectral_metrics.get("hydrology", {})
    built = spectral_metrics.get("built_up", {})
    water_exp = hydro.get("water_expansion_pct", 0.0)
    delta_ndwi = hydro.get("delta_ndwi_mean", 0.0)
    new_imp = built.get("new_impervious_pct", 0.0)

    # Check for physical contradiction between predicted class and actual optical spectral indices
    if raw_top_idx == 2:  # Flood Event
        if water_exp < 3.0 and delta_ndwi < 0.05:
            is_conflicted = True
            conflict_note = "Hydrological inundation hypothesis contradicted by optical water indices (inundation < 3%, negative NDWI delta)."
    elif raw_top_idx in [4, 5]:  # Urbanization or Buffer Encroachment
        if new_imp < 3.0 and built.get("delta_built_mean", 0.0) < 0.02:
            is_conflicted = True
            conflict_note = "Anthropogenic urbanization hypothesis contradicted by optical built-up proxy (new impervious < 3%)."

    # DO NOT force a different predicted class merely to obtain a consistent-looking answer.
    # Preserve conflicting evidence, report the raw neural prediction, and flag uncertainty.
    top_idx = raw_top_idx
    top_label = ETIOLOGY_CLASSES[top_idx]
    is_anthropogenic = top_idx in [4, 5]
    is_natural = top_idx in [0, 1, 2, 3]

    # Find secondary hypothesis (runner-up class)
    secondary_idx = None
    probs_copy = probs.copy()
    probs_copy[top_idx] = -1.0
    if probs_copy.max() > 0:
        secondary_idx = int(np.argmax(probs_copy))

    uncertainty_flag = is_conflicted or is_ood or (confidence < 0.50)
    if is_conflicted:
        confidence_tier = "low_confidence_conflict"
        consistency_note = (
            f"Biophysical Conflict: Neural net predicted '{top_label}' ({confidence:.1%}), "
            f"but optical indices present conflicting evidence ({conflict_note}). "
            f"Preserving model prediction with high uncertainty flag."
        )
    elif is_ood:
        confidence_tier = "out_of_distribution_uncertain"
        consistency_note = (
            f"Out-of-Distribution Warning: Input environmental features fall outside synthetic training distribution "
            f"({'; '.join(ood_warnings)}). Prediction carries elevated uncertainty."
        )
    else:
        confidence_tier = "high" if confidence >= 0.75 else ("medium" if confidence >= 0.50 else "uncertain")
        consistency_note = conflict_note

    return {
        "primary_etiology": top_label,
        "etiology_class_index": top_idx,
        "secondary_hypothesis": ETIOLOGY_CLASSES[secondary_idx] if secondary_idx is not None else None,
        "confidence_score": round(confidence, 4),
        "confidence_tier": confidence_tier,
        "uncertainty_flag": uncertainty_flag,
        "is_out_of_distribution": is_ood,
        "ood_warnings": ood_warnings,
        "is_conflicted": is_conflicted,
        "consistency_note": consistency_note,
        "is_anthropogenic": is_anthropogenic,
        "is_natural": is_natural,
        "regime_category": "Anthropogenic Activity" if is_anthropogenic else "Natural Environmental Dynamic",
        "class_probabilities": prob_dict,
        "dataset_provenance": DATASET_PROVENANCE,
        "model_used": "EtiologyNet Deep Neural Classifier"
    }


if __name__ == "__main__":
    train_etiology_model(epochs=25)
