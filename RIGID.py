#!/usr/bin/env python
# coding: utf-8

import os
import random
import numpy as np
from sklearn import metrics

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms, datasets


# =========================
# Reproducibility
# =========================
seed = 100
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
np.random.seed(seed)
random.seed(seed)


# =========================
# Config
# =========================
DEFAULT_MEAN = (0.485, 0.456, 0.406)
DEFAULT_STD = (0.229, 0.224, 0.225)

DATA_ROOT = "./gen_images"   # gen_images/
BATCH_SIZE = 64              # giảm cho an toàn trên máy cá nhân
NOISE_INTENSITY = 0.05
MAX_IMAGES = 1000            # None nếu muốn chạy toàn bộ
NUM_WORKERS = 0              # Windows: để 0 cho ổn định


# =========================
# Metrics
# =========================
def calculate_auc_metrics(real_scores, fake_scores):
    """
    real_scores: similarity scores for real images
    fake_scores: similarity scores for fake/AI images
    """
    all_scores = np.concatenate([real_scores, fake_scores])
    labels = np.concatenate([
        np.ones(len(real_scores)),   # real = positive
        np.zeros(len(fake_scores))   # fake = negative
    ])

    fpr, tpr, _ = metrics.roc_curve(labels, all_scores)
    auroc = metrics.auc(fpr, tpr)

    tpr_threshold = 0.95
    valid_indices = np.where(tpr >= tpr_threshold)[0]
    if len(valid_indices) > 0:
        fpr_at_95 = fpr[valid_indices[0]]
    else:
        fpr_at_95 = fpr[-1]
        print(f"Warning: 95% TPR not achievable. Max TPR: {tpr[-1]:.4f}")

    return auroc, fpr_at_95


def calculate_average_precision(real_scores, fake_scores):
    all_scores = np.concatenate([real_scores, fake_scores])
    labels = np.concatenate([
        np.ones(len(real_scores)),   # real = positive
        np.zeros(len(fake_scores))   # fake = negative
    ])
    ap = metrics.average_precision_score(labels, all_scores)
    return ap


def calculate_threshold_metrics(real_scores, fake_scores):
    """
    Dùng threshold tối ưu theo Youden's J statistic để suy ra
    Accuracy / Precision / Recall / F1.
    """
    all_scores = np.concatenate([real_scores, fake_scores])
    labels = np.concatenate([
        np.ones(len(real_scores)),
        np.zeros(len(fake_scores))
    ])

    fpr, tpr, thresholds = metrics.roc_curve(labels, all_scores)
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    best_threshold = thresholds[best_idx]

    preds = (all_scores >= best_threshold).astype(int)

    acc = metrics.accuracy_score(labels, preds)
    prec = metrics.precision_score(labels, preds, zero_division=0)
    rec = metrics.recall_score(labels, preds, zero_division=0)
    f1 = metrics.f1_score(labels, preds, zero_division=0)

    return best_threshold, acc, prec, rec, f1


# =========================
# RIGID Detector
# =========================
class RIGID_Detector:
    def __init__(self, lamb=0.05):
        self.lamb = lamb
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        self.model = torch.hub.load(
            "facebookresearch/dinov2",
            "dinov2_vitl14"
        ).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def calculate_sim(self, data):
        features = self.model(data)
        noise = torch.randn_like(data).to(self.device)
        trans_data = data + noise * self.lamb
        trans_features = self.model(trans_data)
        sim_feat = F.cosine_similarity(features, trans_features, dim=-1)
        return sim_feat


# =========================
# Main
# =========================
def main():
    if not os.path.exists(DATA_ROOT):
        raise FileNotFoundError(f"Cannot find dataset folder: {DATA_ROOT}")

    transform_rigid = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=DEFAULT_MEAN, std=DEFAULT_STD),
    ])

    dataset_folder = datasets.ImageFolder(
        root=DATA_ROOT,
        transform=transform_rigid
    )

    print("Class mapping:", dataset_folder.class_to_idx)

    # Tự nhận folder real/fake
    class_to_idx = dataset_folder.class_to_idx

    real_idx = None
    fake_idx = None

    for class_name, idx in class_to_idx.items():
        name = class_name.lower()
        if name in ["real", "anh_that", "anhthat", "that"]:
            real_idx = idx
        elif name in ["fake", "ai", "anh_ai", "anhai"]:
            fake_idx = idx

    if real_idx is None or fake_idx is None:
        raise ValueError(
            "Không nhận diện được class real/fake.\n"
            f"Class hiện có: {class_to_idx}\n"
            "Hãy đổi tên folder thành real và fake, hoặc sửa mapping trong code."
        )

    data_loader = DataLoader(
        dataset_folder,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=False
    )

    rigid_detector = RIGID_Detector(lamb=NOISE_INTENSITY)

    sim_scores = []
    labels = []
    total_num = 0

    with torch.no_grad():
        for i, (samples, batch_labels) in enumerate(data_loader):
            samples = samples.to(rigid_detector.device)
            sim = rigid_detector.calculate_sim(samples)

            sim_scores.append(sim.cpu())
            labels.append(batch_labels.cpu())

            total_num += len(samples)
            print(f"Processed {total_num} images")

            if MAX_IMAGES is not None and total_num >= MAX_IMAGES:
                break

    sim_scores = torch.cat(sim_scores, dim=0).numpy()
    labels = torch.cat(labels, dim=0).numpy()

    # Nếu batch cuối vượt MAX_IMAGES thì cắt gọn
    if MAX_IMAGES is not None and len(sim_scores) > MAX_IMAGES:
        sim_scores = sim_scores[:MAX_IMAGES]
        labels = labels[:MAX_IMAGES]

    real_scores = sim_scores[labels == real_idx]
    fake_scores = sim_scores[labels == fake_idx]

    if len(real_scores) == 0 or len(fake_scores) == 0:
        raise ValueError(
            f"Thiếu mẫu real hoặc fake. real={len(real_scores)}, fake={len(fake_scores)}"
        )

    print("\n========== SUMMARY ==========")
    print(f"Total images used: {len(sim_scores)}")
    print(f"Real images: {len(real_scores)}")
    print(f"Fake images: {len(fake_scores)}")
    print(f"Mean similarity (real): {real_scores.mean():.6f}")
    print(f"Mean similarity (fake): {fake_scores.mean():.6f}")

    auroc, fpr95 = calculate_auc_metrics(real_scores, fake_scores)
    ap = calculate_average_precision(real_scores, fake_scores)
    threshold, acc, prec, rec, f1 = calculate_threshold_metrics(real_scores, fake_scores)

    print("\n========== RIGID RESULTS ==========")
    print(f"AUROC   : {auroc:.4f}")
    print(f"FPR95   : {fpr95:.4f}")
    print(f"AP      : {ap:.4f}")
    print(f"Threshold (Youden): {threshold:.6f}")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall  : {rec:.4f}")
    print(f"F1-score: {f1:.4f}")


if __name__ == "__main__":
    main()