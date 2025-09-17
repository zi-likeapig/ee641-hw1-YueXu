import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import json
import os
from pathlib import Path

from model import MultiScaleDetector
from dataset import ShapeDetectionDataset
from loss import DetectionLoss
from utils import generate_anchors, ANCHOR_SCALES

@torch.no_grad()
def build_anchors_for_model(model: torch.nn.Module, device: torch.device, image_size: int = 224):
    model.eval()
    dummy = torch.zeros(1, 3, image_size, image_size, device=device)
    preds = model(dummy)
    fms = [(p.shape[2], p.shape[3]) for p in preds]  # [(H,W), (H,W), (H,W)]
    anchors = generate_anchors(fms, ANCHOR_SCALES, image_size=image_size, device=device)
    return anchors, fms


def train_epoch(model, dataloader, criterion, optimizer, device, anchors):
    """Train for one epoch."""
    model.train()
    # Training loop
    sum_obj = sum_cls = sum_loc = sum_total = 0.0
    nb = 0

    for images, targets in dataloader:
        images = images.to(device, non_blocking=True).float()
        preds = model(images)   # List[[B, A*(5+C), H, W], ...]

        loss_dict = criterion(preds, targets, anchors)
        loss = loss_dict["loss_total"]

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        sum_obj   += loss_dict["loss_obj"].item()
        sum_cls   += loss_dict["loss_cls"].item()
        sum_loc   += loss_dict["loss_loc"].item()
        sum_total += loss.item()
        nb += 1

    return {
        "loss_obj":   sum_obj / max(nb, 1),
        "loss_cls":   sum_cls / max(nb, 1),
        "loss_loc":   sum_loc / max(nb, 1),
        "loss_total": sum_total / max(nb, 1),
    }


@torch.no_grad()
def validate(model, dataloader, criterion, device, anchors):
    """Validate the model."""
    model.eval()
    # Validation loop
    sum_obj = sum_cls = sum_loc = sum_total = 0.0
    nb = 0

    for images, targets in dataloader:
        images = images.to(device, non_blocking=True).float()
        preds = model(images)

        loss_dict = criterion(preds, targets, anchors)
        loss = loss_dict["loss_total"]

        sum_obj   += loss_dict["loss_obj"].item()
        sum_cls   += loss_dict["loss_cls"].item()
        sum_loc   += loss_dict["loss_loc"].item()
        sum_total += loss.item()
        nb += 1

    return {
        "loss_obj":   sum_obj / max(nb, 1),
        "loss_cls":   sum_cls / max(nb, 1),
        "loss_loc":   sum_loc / max(nb, 1),
        "loss_total": sum_total / max(nb, 1),
    }



def main():
    # Configuration
    batch_size = 16
    learning_rate = 0.001
    num_epochs = 50
    image_size = 224
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Initialize dataset, model, loss, optimizer
    # Training loop with logging
    # Save best model and training log
    
    ROOT = Path(__file__).resolve().parents[1]  # 指到 ee641-hw1-username/
    train_img_dir = ROOT / "datasets" / "detection" / "train"
    train_ann     = ROOT / "datasets" / "detection" / "train_annotations.json"
    val_img_dir   = ROOT / "datasets" / "detection" / "val"
    val_ann       = ROOT / "datasets" / "detection" / "val_annotations.json"

    results_dir   = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = results_dir / "best_model.pth"
    log_path        = results_dir / "training_log.json"

    assert train_img_dir.is_dir() and train_ann.is_file(), "check training set path"
    assert val_img_dir.is_dir() and val_ann.is_file(),     "check validation set path"

    # load data
    train_ds = ShapeDetectionDataset(str(train_img_dir), str(train_ann), transform=None)
    val_ds   = ShapeDetectionDataset(str(val_img_dir),   str(val_ann),   transform=None)

    def collate_fn(batch):
        images, targets = zip(*batch)
        return torch.stack(images, 0), list(targets)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              collate_fn=collate_fn, num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              collate_fn=collate_fn, num_workers=0, pin_memory=True)

    num_classes = 3
    num_anchors_per_location = 3
    model = MultiScaleDetector(num_classes=num_classes, num_anchors=num_anchors_per_location).to(device)
    criterion = DetectionLoss(num_classes=num_classes).to(device)

    optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=5e-4)

    # generate anchors
    anchors, fms = build_anchors_for_model(model, device, image_size=image_size)
    print("Feature maps:", fms)
    print("Anchors per scale:", [a.shape for a in anchors])

    # train
    best_val = float('inf')
    log = []

    for epoch in range(1, num_epochs + 1):
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device, anchors)
        val_metrics   = validate(model, val_loader, criterion, device, anchors)

        row = {
            "epoch": epoch,
            "train": train_metrics,
            "val":   val_metrics,
        }
        log.append(row)
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(log, f, indent=2)

        t = train_metrics; v = val_metrics
        print(f"[Epoch {epoch:03d}/{num_epochs}] "
              f"train: total={t['loss_total']:.4f} (obj={t['loss_obj']:.4f} cls={t['loss_cls']:.4f} loc={t['loss_loc']:.4f}) | "
              f"val: total={v['loss_total']:.4f} (obj={v['loss_obj']:.4f} cls={v['loss_cls']:.4f} loc={v['loss_loc']:.4f})")

        if v["loss_total"] < best_val:
            best_val = v["loss_total"]
            torch.save({
                "model_state": model.state_dict(),
                "epoch": epoch,
                "val_loss": best_val,
                "feature_maps": fms,
            }, best_model_path)
            print(f"   New best! model saved to: {best_model_path}")

    print("Training finished. Best val loss:", best_val)
    print(f"Training log saved to: {log_path}")

if __name__ == '__main__':
    main()