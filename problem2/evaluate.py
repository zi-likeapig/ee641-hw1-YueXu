# evaluate.py
import os
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import matplotlib.pyplot as plt

import matplotlib
matplotlib.use("Agg")


@torch.no_grad()
def extract_keypoints_from_heatmaps(heatmaps: torch.Tensor) -> torch.Tensor:
    """
    Args:
        heatmaps: [B, K, H, W]
    Returns:
        coords: [B, K, 2] in normalized [0,1] coordinates (x,y)
    """
    assert heatmaps.dim() == 4, "heatmaps must be [B,K,H,W]"
    B, K, H, W = heatmaps.shape
    # Flatten each heatmap to find argmax per keypoint
    flat = heatmaps.view(B, K, -1)                  # [B,K,H*W]
    idx = flat.argmax(dim=-1)                       # [B,K]
    ys = (idx // W).float()                         # row
    xs = (idx %  W).float()                         # col
    # Normalize to [0,1] (no +0.5, keep argmax at pixel center)
    xs = xs / (W - 1 + 1e-8)
    ys = ys / (H - 1 + 1e-8)
    coords = torch.stack([xs, ys], dim=-1)          # [B,K,2]
    return coords


@torch.no_grad()
def compute_pck(
    predictions: torch.Tensor,
    ground_truths: torch.Tensor,
    thresholds: List[float],
    normalize_by: str = "bbox",
) -> Dict[float, float]:
    """
    Args:
        predictions: [N, K, 2] normalized [0,1]
        ground_truths: [N, K, 2] normalized [0,1]
        thresholds: list like [0.05, 0.10, 0.15, 0.20]
        normalize_by: 'bbox' (use full-image diagonal in normalized space) or 'torso'
                      ('torso' falls back to full-image diagonal as we have no torso here)
    Returns:
        dict {thr: accuracy}
    """
    assert predictions.shape == ground_truths.shape
    # distance in normalized space
    diff = predictions - ground_truths                     # [N,K,2]
    dist = torch.linalg.norm(diff, dim=-1)                # [N,K]

    # Normalization length:
    # Using whole-image diagonal in normalized coords -> sqrt(1^2 + 1^2) = sqrt(2)
    # This matches the "fraction of normalization" idea without needing per-sample bbox.
    norm_len = np.sqrt(2.0)

    pck = {}
    total = dist.numel()
    for thr in thresholds:
        tol = thr * norm_len
        correct = (dist <= tol).sum().item()
        pck[float(thr)] = correct / total if total > 0 else 0.0
    return pck


def plot_pck_curves(
    pck_heatmap: Dict[float, float],
    pck_regression: Dict[float, float],
    save_path: str,
):
    """
    Plot PCK curves comparing both methods and save.
    """
    Path(os.path.dirname(save_path)).mkdir(parents=True, exist_ok=True)
    thrs_h = sorted(pck_heatmap.keys())
    thrs_r = sorted(pck_regression.keys())
    y_h = [pck_heatmap[t] for t in thrs_h]
    y_r = [pck_regression[t] for t in thrs_r]

    plt.figure(figsize=(5, 4))
    plt.plot(thrs_h, y_h, marker="o", label="Heatmap")
    plt.plot(thrs_r, y_r, marker="s", label="Regression")
    plt.xlabel("Threshold (fraction of image diagonal)")
    plt.ylabel("PCK")
    plt.title("PCK Curves: Heatmap vs Regression")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def visualize_predictions(
    image: np.ndarray,
    pred_keypoints: np.ndarray,
    gt_keypoints: np.ndarray,
    save_path: str,
    img_size: int = 128,
):
    """
    Draw GT (green) and Pred (red) on the image and save.
    Args:
        image: [H,W] grayscale or [H,W,3] uint8/float, expected 128x128
        pred_keypoints: [K,2] normalized [0,1]
        gt_keypoints:   [K,2] normalized [0,1]
    """
    Path(os.path.dirname(save_path)).mkdir(parents=True, exist_ok=True)
    if image.ndim == 2:
        show_img = image
        cmap = "gray"
    else:
        show_img = image
        cmap = None

    K = pred_keypoints.shape[0]
    px_pred = pred_keypoints.copy()
    px_gt = gt_keypoints.copy()
    px_pred[:, 0] = px_pred[:, 0] * (img_size - 1)
    px_pred[:, 1] = px_pred[:, 1] * (img_size - 1)
    px_gt[:, 0] = px_gt[:, 0] * (img_size - 1)
    px_gt[:, 1] = px_gt[:, 1] * (img_size - 1)

    plt.figure(figsize=(4, 4))
    plt.imshow(show_img, cmap=cmap, vmin=0, vmax=1 if show_img.dtype!=np.uint8 else 255)
    # GT green
    plt.scatter(px_gt[:, 0], px_gt[:, 1], s=30, c="lime", marker="o", label="GT")
    # Pred red
    plt.scatter(px_pred[:, 0], px_pred[:, 1], s=30, c="red", marker="x", label="Pred")
    for i in range(K):
        plt.plot([px_gt[i, 0], px_pred[i, 0]], [px_gt[i, 1], px_pred[i, 1]], "y-", alpha=0.4, linewidth=1)

    plt.axis("off")
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close()


def save_heatmaps_grid(heatmaps: torch.Tensor, save_path: str, max_cols: int = 5):
    """
    Save a grid of heatmaps for the first sample in the batch.
    Args:
        heatmaps: [B,K,H,W] (values 0~1)
    """
    Path(os.path.dirname(save_path)).mkdir(parents=True, exist_ok=True)
    assert heatmaps.dim() == 4
    hm = heatmaps[0].detach().cpu().numpy()  # [K,H,W]
    K, H, W = hm.shape
    cols = min(max_cols, K)
    rows = int(np.ceil(K / cols))

    plt.figure(figsize=(cols * 2, rows * 2))
    for i in range(K):
        plt.subplot(rows, cols, i + 1)
        plt.imshow(hm[i], vmin=0, vmax=1, cmap="magma")
        plt.axis("off")
        plt.title(f"kpt {i}")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


@torch.no_grad()
def find_failure_cases(
    predictions: torch.Tensor,
    ground_truths: torch.Tensor,
    threshold: float,
    normalize_by: str = "bbox",
) -> torch.Tensor:
    """
    Return a boolean mask [N] where a sample is True if ANY keypoint fails PCK@threshold.
    """
    diff = predictions - ground_truths                  # [N,K,2]
    dist = torch.linalg.norm(diff, dim=-1)             # [N,K]
    norm_len = np.sqrt(2.0)                            # whole-image diagonal in normalized space
    tol = threshold * norm_len
    fail_any = (dist > tol).any(dim=1)                 # [N]
    return fail_any



def main():
    import torch
    from dataset import KeypointDataset
    from model import HeatmapNet, RegressionNet
    from torch.utils.data import DataLoader
    import os

    val_images = "../datasets/keypoints/val"
    val_ann    = "../datasets/keypoints/val_annotations.json"

    results_dir = "results/visualizations"
    os.makedirs(results_dir, exist_ok=True)

    val_set_hm  = KeypointDataset(val_images, val_ann, output_type="heatmap")
    val_set_reg = KeypointDataset(val_images, val_ann, output_type="regression")

    val_loader_hm  = DataLoader(val_set_hm,  batch_size=32, shuffle=False, num_workers=2, pin_memory=torch.cuda.is_available())
    val_loader_reg = DataLoader(val_set_reg, batch_size=32, shuffle=False, num_workers=2, pin_memory=torch.cuda.is_available())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hm_model = HeatmapNet(num_keypoints=5).to(device)
    hm_model.load_state_dict(torch.load("results/heatmap_model.pth", map_location=device))
    hm_model.eval()

    reg_model = RegressionNet(num_keypoints=5).to(device)
    reg_model.load_state_dict(torch.load("results/regression_model.pth", map_location=device))
    reg_model.eval()

    preds_hm, preds_reg, gts = [], [], []

    with torch.no_grad():
        for (imgs_hm, _), (imgs_reg, tgt_reg) in zip(val_loader_hm, val_loader_reg):
            imgs = imgs_hm.to(device)
            hm_out    = hm_model(imgs)                # [B,5,64,64]
            hm_coords = extract_keypoints_from_heatmaps(hm_out).cpu()
            reg_out   = reg_model(imgs).view(-1, 5, 2).cpu()
            gt_coords = tgt_reg.view(-1, 5, 2).cpu()

            preds_hm.append(hm_coords)
            preds_reg.append(reg_out)
            gts.append(gt_coords)

    preds_hm = torch.cat(preds_hm, dim=0)
    preds_reg = torch.cat(preds_reg, dim=0)
    gts = torch.cat(gts, dim=0)

    thresholds = [0.05, 0.10, 0.15, 0.20]
    pck_h = compute_pck(preds_hm,  gts, thresholds)
    pck_r = compute_pck(preds_reg, gts, thresholds)
    print("Heatmap PCK:", pck_h)
    print("Regression PCK:", pck_r)

    plot_pck_curves(pck_h, pck_r, os.path.join(results_dir, "pck_curve.png"))

    img0, _ = val_set_hm[0]
    visualize_predictions(
        img0.squeeze(0).numpy(),
        preds_reg[0].numpy(),
        gts[0].numpy(),
        os.path.join(results_dir, "sample_pred.png"),
    )


if __name__ == "__main__":
    main()
