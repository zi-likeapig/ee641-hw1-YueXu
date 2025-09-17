# baseline.py
import os, json, math
from pathlib import Path
from typing import Dict, List, Tuple
import torch.nn.functional as F

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset import KeypointDataset
from model import HeatmapNet, RegressionNet, SimpleEncoder  # SimpleEncoder 来自你之前的 model.py
from evaluate import (
    extract_keypoints_from_heatmaps,
    compute_pck,
    visualize_predictions,
    save_heatmaps_grid,
    find_failure_cases,
)

class HeatmapNetNoSkip(nn.Module):
    def __init__(self, num_keypoints=5):
        super().__init__()
        self.enc = SimpleEncoder()
        self.deconv4 = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
        )  # 8->16
        self.deconv3 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        )  # 16->32
        self.deconv2 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
        )  # 32->64
        self.final = nn.Conv2d(32, num_keypoints, kernel_size=1)

    def forward(self, x):
        _, f2, f3, f4 = self.enc(x)  # only do upsampling in f4
        u4 = self.deconv4(f4)        # 16x16
        u3 = self.deconv3(u4)        # 32x32
        u2 = self.deconv2(u3)        # 64x64
        out = self.final(u2)         # [B,K,64,64]
        return out


def quick_train_heatmap(
    train_loader, val_loader, model, device, epochs=5, lr=1e-3
) -> Tuple[float, Dict]:
    crit = nn.MSELoss()
    opt = optim.Adam(model.parameters(), lr=lr)
    model.to(device)
    best = math.inf
    log = {"train": [], "val": []}

    @torch.no_grad()
    def eval_loss():
        model.eval()
        tot, n = 0.0, 0
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            p = model(x)  # [B, 5, 64, 64]
            if p.shape[-2:] != y.shape[-2:]:
                p = F.interpolate(p, size=y.shape[-2:], mode="bilinear", align_corners=False)
            loss = crit(p, y)
            b = x.size(0); tot += loss.item() * b; n += b
        return tot / max(1, n)

    for ep in range(1, epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            p = model(x)  # [B, 5, 64, 64]
            if p.shape[-2:] != y.shape[-2:]:
                p = F.interpolate(p, size=y.shape[-2:], mode="bilinear", align_corners=False)
            loss = crit(p, y)
            opt.zero_grad(); loss.backward(); opt.step()
            b = x.size(0); tot += loss.item() * b; n += b
        tr = tot / max(1, n); va = eval_loss()
        log["train"].append(tr); log["val"].append(va)
        if va < best: best = va
        print(f"[quick] epoch {ep}/{epochs}  train {tr:.4f}  val {va:.4f}")
    return best, log


@torch.no_grad()
def eval_pck_for_heatmap(model, loader, device, thresholds) -> Dict[float,float]:
    model.eval()
    preds, gts = [], []
    for imgs, targets in loader:
        imgs = imgs.to(device)
        hm = model(imgs)                         # [B,K,64,64]
        coords = extract_keypoints_from_heatmaps(hm).cpu()
        preds.append(coords)
        raise_if_heatmap = isinstance(targets, torch.Tensor) and targets.dim()==4
        if raise_if_heatmap:
            raise RuntimeError("请传入 output_type='regression' 的 DataLoader 以便直接拿到 GT 坐标。")
        gt = targets.view(-1,5,2).cpu()
        gts.append(gt)
    preds = torch.cat(preds,0); gts = torch.cat(gts,0)
    return compute_pck(preds, gts, thresholds)


def ablation_study(dataset_root: str = "../datasets/keypoints", results_dir: str = "results"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vis_dir = Path(results_dir) / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    def make_loaders(hm_size, sigma, output_type):
        train_set = KeypointDataset(
            image_dir=f"{dataset_root}/train",
            annotation_file=f"{dataset_root}/train_annotations.json",
            output_type=output_type, heatmap_size=hm_size, sigma=sigma)
        val_set = KeypointDataset(
            image_dir=f"{dataset_root}/val",
            annotation_file=f"{dataset_root}/val_annotations.json",
            output_type=output_type, heatmap_size=hm_size, sigma=sigma)
        tr = DataLoader(train_set, batch_size=32, shuffle=True,  num_workers=2, pin_memory=True)
        va = DataLoader(val_set,   batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
        return tr, va

    thresholds = [0.05, 0.10, 0.15, 0.20]
    report = {"resolution": {}, "sigma": {}, "skip": {}}

    for hm_size in [32, 64, 128]:
        sigma = 2.0
        tr_hm, va_hm = make_loaders(hm_size, sigma, output_type="heatmap")
        _, va_reg = make_loaders(hm_size, sigma, output_type="regression")
        model = HeatmapNet(num_keypoints=5)
        print(f"\n[Ablation-Res] heatmap_size={hm_size}, sigma={sigma}")
        best, _ = quick_train_heatmap(tr_hm, va_hm, model, device, epochs=5)
        
        pck = eval_pck_for_heatmap(model, DataLoader(va_reg.dataset, batch_size=32, shuffle=False), device, thresholds)
        report["resolution"][str(hm_size)] = {"best_val_loss": best, "pck": pck}
        
        with torch.no_grad():
            x,_ = next(iter(va_hm))
            x = x.to(device)
            hm = model(x)
            save_heatmaps_grid(hm, str(vis_dir / f"ablation_res_hm{hm_size}.png"))

    for sigma in [1.0, 2.0, 3.0, 4.0]:
        hm_size = 64
        tr_hm, va_hm = make_loaders(hm_size, sigma, output_type="heatmap")
        _, va_reg = make_loaders(hm_size, sigma, output_type="regression")
        model = HeatmapNet(num_keypoints=5)
        print(f"\n[Ablation-Sigma] heatmap_size={hm_size}, sigma={sigma}")
        best, _ = quick_train_heatmap(tr_hm, va_hm, model, device, epochs=5)
        pck = eval_pck_for_heatmap(model, DataLoader(va_reg.dataset, batch_size=32, shuffle=False), device, thresholds)
        report["sigma"][str(sigma)] = {"best_val_loss": best, "pck": pck}

    hm_size, sigma = 64, 2.0
    tr_hm, va_hm = make_loaders(hm_size, sigma, output_type="heatmap")
    _, va_reg = make_loaders(hm_size, sigma, output_type="regression")

    print(f"\n[Ablation-Skip] WITH skip connections")
    model_with = HeatmapNet(num_keypoints=5)
    best_w, _ = quick_train_heatmap(tr_hm, va_hm, model_with, device, epochs=5)
    pck_w = eval_pck_for_heatmap(model_with, DataLoader(va_reg.dataset, batch_size=32, shuffle=False), device, thresholds)

    print(f"\n[Ablation-Skip] WITHOUT skip connections")
    model_no = HeatmapNetNoSkip(num_keypoints=5)
    best_n, _ = quick_train_heatmap(tr_hm, va_hm, model_no, device, epochs=5)
    pck_n = eval_pck_for_heatmap(model_no, DataLoader(va_reg.dataset, batch_size=32, shuffle=False), device, thresholds)

    report["skip"] = {
        "with_skip": {"best_val_loss": best_w, "pck": pck_w},
        "no_skip":   {"best_val_loss": best_n, "pck": pck_n},
    }

    out_json = Path(results_dir) / "ablation_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nAblation results saved to: {out_json}")


@torch.no_grad()
def analyze_failure_cases(
    results_dir: str = "results",
    dataset_root: str = "../datasets/keypoints",
    thresholds: List[float] = [0.10],
    max_save_each: int = 5,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vis_fail = Path(results_dir) / "visualizations" / "failures"
    vis_fail.mkdir(parents=True, exist_ok=True)

    val_hm = KeypointDataset(f"{dataset_root}/val", f"{dataset_root}/val_annotations.json",
                             output_type="heatmap", heatmap_size=64, sigma=2.0)
    val_reg = KeypointDataset(f"{dataset_root}/val", f"{dataset_root}/val_annotations.json",
                              output_type="regression", heatmap_size=64, sigma=2.0)
    loader_hm  = DataLoader(val_hm,  batch_size=32, shuffle=False)
    loader_reg = DataLoader(val_reg, batch_size=32, shuffle=False)

    hm_model = HeatmapNet(num_keypoints=5).to(device)
    hm_model.load_state_dict(torch.load(Path(results_dir)/"heatmap_model.pth", map_location=device))
    hm_model.eval()

    reg_model = RegressionNet(num_keypoints=5).to(device)
    reg_model.load_state_dict(torch.load(Path(results_dir)/"regression_model.pth", map_location=device))
    reg_model.eval()

    preds_h_list, preds_r_list, gts_list, imgs_list = [], [], [], []

    for (img_reg, tgt_reg), (img_hm, _) in zip(loader_reg, loader_hm):
        imgs = img_reg.to(device)
        hm_out = hm_model(imgs)                              # [B,K,64,64]
        hm_coords = extract_keypoints_from_heatmaps(hm_out)  # [B,K,2] (norm)
        reg_coords = reg_model(imgs).view(-1,5,2)            # [B,K,2] (norm)
        preds_h_list.append(hm_coords.cpu())
        preds_r_list.append(reg_coords.cpu())
        gts_list.append(tgt_reg.view(-1,5,2).cpu())
        imgs_list.append(img_reg.cpu())

    preds_h = torch.cat(preds_h_list, 0)
    preds_r = torch.cat(preds_r_list, 0)
    gts     = torch.cat(gts_list,     0)
    imgs    = torch.cat(imgs_list,    0).numpy()  # [N,1,128,128]

    thr = thresholds[0]
    fail_h_only = find_failure_cases(preds_h, gts, thr) & (~find_failure_cases(preds_r, gts, thr))
    fail_r_only = find_failure_cases(preds_r, gts, thr) & (~find_failure_cases(preds_h, gts, thr))
    fail_both   = find_failure_cases(preds_r, gts, thr) & find_failure_cases(preds_h, gts, thr)

    def save_some(mask: torch.Tensor, tag: str):
        idxs = torch.nonzero(mask).flatten().tolist()[:max_save_each]
        for i, idx in enumerate(idxs):
            img = imgs[idx,0]  # [128,128]
            visualize_predictions(
                image=img,
                pred_keypoints=preds_r[idx].numpy(),
                gt_keypoints=gts[idx].numpy(),
                save_path=str(vis_fail / f"{tag}_{i:02d}.png"),
            )

    save_some(fail_h_only, "heatmap_success_regression_fail")
    save_some(fail_r_only, "regression_success_heatmap_fail")
    save_some(fail_both,   "both_fail")
    print(f"Failure cases saved to: {vis_fail}")


def main():
    ablation_study(dataset_root="../datasets/keypoints", results_dir="results")
    analyze_failure_cases(results_dir="results", dataset_root="../datasets/keypoints")

if __name__ == "__main__":
    main()
