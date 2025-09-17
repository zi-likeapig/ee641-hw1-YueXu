# train.py
import os, json
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset import KeypointDataset
from model import HeatmapNet, RegressionNet

import matplotlib.pyplot as plt

def plot_heatmaps(heatmaps, save_path):
    import matplotlib.pyplot as plt
    num_kpts = heatmaps.shape[0]
    fig, axes = plt.subplots(1, num_kpts, figsize=(3*num_kpts, 3), dpi=100)
    if num_kpts == 1:
        axes = [axes]
    for i, ax in enumerate(axes):
        ax.imshow(heatmaps[i], cmap="magma")
        ax.set_title(f"kpt {i}")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, format="png")   # 指定保存格式
    plt.close(fig)                         # 关闭，避免文件不完整


@torch.no_grad()
def _evaluate(model, loader, criterion, device):
    model.eval()
    total, n = 0.0, 0
    for imgs, targets in loader:
        imgs, targets = imgs.to(device), targets.to(device)
        preds = model(imgs)
        loss = criterion(preds, targets)
        bsz = imgs.size(0)
        total += loss.item() * bsz
        n += bsz
    return total / max(1, n)


def train_heatmap_model(model, train_loader, val_loader, num_epochs=30):
    """
    Train the heatmap-based model.
    Uses MSE loss between predicted and target heatmaps.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    best_val = float("inf")
    log = {"train_loss": [], "val_loss": []}
    save_path = Path("results/heatmap_model.pth")
    save_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, num_epochs + 1):
        model.train()
        total, n = 0.0, 0
        for imgs, targets in train_loader:
            imgs, targets = imgs.to(device), targets.to(device)
            preds = model(imgs)
            loss = criterion(preds, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            bsz = imgs.size(0)
            total += loss.item() * bsz
            n += bsz

        train_loss = total / max(1, n)
        val_loss = _evaluate(model, val_loader, criterion, device)
        log["train_loss"].append(train_loss)
        log["val_loss"].append(val_loss)
        print(f"[Heatmap] Epoch {epoch:02d}/30 | train {train_loss:.4f} | val {val_loss:.4f}")
        
        if epoch in [1, 5, 10, 20, 30]:
            sample_img, _ = val_loader.dataset[0]  # 直接从 DataLoader 的 dataset 拿
            sample_img = sample_img.unsqueeze(0).to(device)
            with torch.no_grad():
                pred = model(sample_img)   # [1, num_kpts, H, W]
            save_imag_path = f"results/visualizations/heatmap_epoch{epoch}.png"
            plot_heatmaps(pred[0].cpu(), save_imag_path)

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), save_path)

    return log, best_val


def train_regression_model(model, train_loader, val_loader, num_epochs=30):
    """
    Train the direct regression model.
    Uses MSE loss between predicted and target coordinates.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    best_val = float("inf")
    log = {"train_loss": [], "val_loss": []}
    save_path = Path("results/regression_model.pth")
    save_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, num_epochs + 1):
        model.train()
        total, n = 0.0, 0
        for imgs, targets in train_loader:
            imgs, targets = imgs.to(device), targets.to(device)
            preds = model(imgs)
            loss = criterion(preds, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            bsz = imgs.size(0)
            total += loss.item() * bsz
            n += bsz

        train_loss = total / max(1, n)
        val_loss = _evaluate(model, val_loader, criterion, device)
        log["train_loss"].append(train_loss)
        log["val_loss"].append(val_loss)
        print(f"[Regress] Epoch {epoch:02d}/30 | train {train_loss:.4f} | val {val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), save_path)

    return log, best_val


def main():
    train_images = "../datasets/keypoints/train"
    train_ann    = "../datasets/keypoints/train_annotations.json"
    val_images   = "../datasets/keypoints/val"
    val_ann      = "../datasets/keypoints/val_annotations.json"

    num_epochs = 30
    batch_size = 32
    heatmap_size = 64
    sigma = 2.0

    heatmap_train = KeypointDataset(train_images, train_ann, output_type="heatmap",
                                    heatmap_size=heatmap_size, sigma=sigma)
    heatmap_val = KeypointDataset(val_images,   val_ann,   output_type="heatmap",
                                  heatmap_size=heatmap_size, sigma=sigma)
    reg_train = KeypointDataset(train_images, train_ann, output_type="regression",
                                heatmap_size=heatmap_size, sigma=sigma)
    reg_val = KeypointDataset(val_images,   val_ann,   output_type="regression",
                              heatmap_size=heatmap_size, sigma=sigma)

    heatmap_train_loader = DataLoader(heatmap_train, batch_size=batch_size, shuffle=True,  num_workers=2, pin_memory=True)
    heatmap_val_loader = DataLoader(heatmap_val, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    reg_train_loader = DataLoader(reg_train, batch_size=batch_size, shuffle=True,  num_workers=2, pin_memory=True)
    reg_val_loader = DataLoader(reg_val, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    heatmap_model = HeatmapNet(num_keypoints=5)
    regression_model = RegressionNet(num_keypoints=5)

    results_dir = Path("results"); results_dir.mkdir(parents=True, exist_ok=True)
    logs = {}

    h_log, h_best = train_heatmap_model(heatmap_model, heatmap_train_loader, heatmap_val_loader, num_epochs)
    # r_log, r_best = train_regression_model(regression_model, reg_train_loader, reg_val_loader, num_epochs)

    # logs["config"] = {
    #     "epochs": num_epochs,
    #     "batch_size": batch_size,
    #     "optimizer": "Adam",
    #     "lr": 0.001,
    #     "heatmap_size": heatmap_size,
    #     "sigma": sigma,
    # }
    # logs["curves"] = {"heatmap": h_log, "regression": r_log}
    # logs["best_val"] = {"heatmap": h_best, "regression": r_best}

    # with open(results_dir / "training_log.json", "w", encoding="utf-8") as f:
    #     json.dump(logs, f, indent=2)
    # print(f"Done. Logs -> {results_dir / 'training_log.json'}")


if __name__ == '__main__':
    main()
