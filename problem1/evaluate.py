import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from utils import compute_iou, decode_boxes, generate_anchors, ANCHOR_SCALES
from model import MultiScaleDetector
from dataset import ShapeDetectionDataset

def compute_ap(predictions, ground_truths, iou_threshold=0.5):
    """Compute Average Precision for a single class."""
    npos = sum(len(ground_truths.get(i, [])) for i in ground_truths.keys())
    if npos == 0:
        return 0.0, np.array([0.0]), np.array([0.0])

    predictions = sorted(predictions, key=lambda x: x["score"], reverse=True)
    used = {img_id: np.zeros(len(gts), dtype=bool) for img_id, gts in ground_truths.items()}
    tp = np.zeros(len(predictions), dtype=np.float32)
    fp = np.zeros(len(predictions), dtype=np.float32)

    for i, pred in enumerate(predictions):
        img_id = pred["image_id"]
        gts = ground_truths.get(img_id, [])
        if len(gts) == 0:
            fp[i] = 1.0
            continue
        p_box = torch.tensor(pred["box"], dtype=torch.float32).view(1, 4)
        g_box = torch.tensor(gts, dtype=torch.float32)
        ious = compute_iou(p_box, g_box).squeeze(0).cpu().numpy()
        j = int(np.argmax(ious))
        if ious[j] >= iou_threshold and not used[img_id][j]:
            tp[i] = 1.0
            used[img_id][j] = True
        else:
            fp[i] = 1.0

    tp_cum = np.cumsum(tp); fp_cum = np.cumsum(fp)
    recall = tp_cum / (npos + 1e-12)
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for k in range(mpre.size - 1, 0, -1):
        mpre[k - 1] = max(mpre[k - 1], mpre[k])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return ap, precision, recall



def visualize_detections(image, predictions, ground_truths, save_path):
    """Visualize predictions and ground truth boxes."""
    if isinstance(image, (str, Path)):
        img = Image.open(image).convert("RGB")
    else:
        img = image.copy()
    draw = ImageDraw.Draw(img)

    for g in ground_truths:
        x1, y1, x2, y2 = map(float, g["box"])
        draw.rectangle([x1, y1, x2, y2], outline=(0, 200, 0), width=2)

    for p in predictions:
        x1, y1, x2, y2 = map(float, p["box"])
        draw.rectangle([x1, y1, x2, y2], outline=(220, 30, 30), width=3)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    img.save(save_path)




def analyze_scale_performance(model, dataloader, anchors):
    """Analyze which scales detect which object sizes."""
    # Generate statistics on detection performance per scale
    # Create visualizations showing scale specialization
    # problem1/evaluate.py
    device = next(model.parameters()).device
    model.eval()
    counts = {0:[0,0,0], 1:[0,0,0], 2:[0,0,0]}  # [S,M,L]

    with torch.no_grad():
        for images, targets in dataloader:
            images = images.to(device).float()
            outputs = model(images)  # List[[B, A*(5+C), H, W], ...]
            B = images.size(0)

            for b in range(B):
                preds = _predict_one(outputs, anchors, score_th=args.score_th) 
                preds = [p for p in preds if p["image_local"] == b] 

                gt_boxes  = targets[b]["boxes"].cpu().numpy() if targets[b]["boxes"].numel() > 0 else np.zeros((0,4))
                gt_labels = targets[b]["labels"].cpu().numpy() if targets[b]["labels"].numel() > 0 else np.zeros((0,), dtype=np.int64)

                for j, g in enumerate(gt_boxes):
                    w = float(g[2]-g[0]); h = float(g[3]-g[1])
                    size_bin = 0 if max(w,h) <= 32 else (1 if max(w,h) <= 96 else 2)
                    c = int(gt_labels[j])
                    cand = [p for p in preds if p["class"] == c]
                    if not cand: continue
                    boxes_p = torch.tensor([p["box"] for p in cand], dtype=torch.float32)
                    ious = compute_iou(torch.tensor(g, dtype=torch.float32)[None, :], boxes_p).squeeze(0).cpu().numpy()
                    k = int(np.argmax(ious))
                    if ious[k] >= 0.5:
                        counts[cand[k]["scale"]][size_bin] += 1

    out_dir = Path(__file__).resolve().parent / "results" / "visualizations"
    out_dir.mkdir(parents=True, exist_ok=True)
    txt = (f"Scale 0 (56x56): S/M/L = {counts[0]}\n"
           f"Scale 1 (28x28): S/M/L = {counts[1]}\n"
           f"Scale 2 (14x14): S/M/L = {counts[2]}\n")
    (out_dir / "scale_analysis.txt").write_text(txt, encoding="utf-8")
    print(txt.strip())


def _nms_np(boxes, scores, iou_th=0.5, top_k=200):
    if len(boxes) == 0: return []
    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    x1,y1,x2,y2 = boxes[:,0], boxes[:,1], boxes[:,2], boxes[:,3]
    areas = np.clip(x2-x1,0,None) * np.clip(y2-y1,0,None)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0 and len(keep) < top_k:
        i = order[0]; keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.clip(xx2-xx1, 0, None)
        h = np.clip(yy2-yy1, 0, None)
        inter = w*h
        iou = inter / np.maximum(areas[i] + areas[order[1:]] - inter, 1e-12)
        inds = np.where(iou <= iou_th)[0]
        order = order[inds+1]
    return keep

def _predict_one(outputs, anchors, score_th, nms_iou=0.5):
    preds_all = []
    B = outputs[0].shape[0]
    for b in range(B):
        for s_idx, out in enumerate(outputs):
            C_ = out.shape[1]; H, W = out.shape[2], out.shape[3]
            N = anchors[s_idx].shape[0]; A = N // (H*W); C = (C_ // A) - 5
            p = out[b].permute(1,2,0).contiguous().view(H*W*A, 5+C)
            txywh, obj_log, cls_log = p[:,0:4], p[:,4], p[:,5:]
            boxes = decode_boxes(txywh, anchors[s_idx]).cpu().numpy()
            scores = (torch.sigmoid(obj_log)[:,None] * F.softmax(cls_log, dim=-1)).cpu().numpy()
            for c in range(C):
                m = scores[:,c] >= score_th
                if not np.any(m): continue
                b_c, s_c = boxes[m], scores[m, c]
                keep = _nms_np(b_c, s_c, iou_th=nms_iou, top_k=100)
                for k in keep:
                    preds_all.append({
                        "image_local": b, "class": c, "score": float(s_c[k]),
                        "box": b_c[k].tolist(), "scale": s_idx
                    })
    return preds_all

def _draw_anchor_coverage(base_img_pil, anchors_tensor, sample_k=100, color=(30,144,255)):
    img = base_img_pil.copy()
    draw = ImageDraw.Draw(img)
    n = anchors_tensor.shape[0]
    idx = np.linspace(0, n-1, num=min(sample_k, n), dtype=int)  # 均匀抽样
    for i in idx:
        x1,y1,x2,y2 = anchors_tensor[i].tolist()
        draw.rectangle([x1,y1,x2,y2], outline=color, width=1)
    return img


def _one_click_outputs():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ROOT = Path(__file__).resolve().parents[1]
    val_img = ROOT / "datasets" / "detection" / "val"
    val_ann = ROOT / "datasets" / "detection" / "val_annotations.json"

    out_dir = Path(__file__).resolve().parent / "results" / "visualizations"
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = ShapeDetectionDataset(str(val_img), str(val_ann), transform=None)

    def collate_fn(batch):
        images, targets = zip(*batch)
        return torch.stack(images, 0), list(targets)
    
    loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate_fn, num_workers=0)

    model = MultiScaleDetector(num_classes=3, num_anchors=3).to(device)
    ckpt = Path(__file__).resolve().parent / "results" / "best_model.pth"
    assert ckpt.is_file(), f"best model not found: {ckpt}"
    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state["model_state"])
    model.eval()

    with torch.no_grad():
        dummy = torch.zeros(1,3,224,224, device=device)
        outs = model(dummy)
        fms = [(o.shape[2], o.shape[3]) for o in outs]
    anchors = generate_anchors(fms, ANCHOR_SCALES, image_size=224, device=device)

    saved = 0
    for i, (images, targets) in enumerate(loader):
        if saved >= 10: break
        images = images.to(device).float()
        with torch.no_grad():
            outs = model(images)
        preds_all = _predict_one(outs, anchors, score_th=args.score_th, nms_iou=0.5)
        preds_one = [p for p in preds_all if p["image_local"] == 0]
        gts = [{"box": b.cpu().tolist(), "class": int(l.item())}
               for b, l in zip(targets[0]["boxes"], targets[0]["labels"])]

        img_np = (images[0].clamp(0,1) * 255).to(torch.uint8).permute(1,2,0).cpu().numpy()
        img_pil = Image.fromarray(img_np)
        visualize_detections(img_pil, preds_one, gts, out_dir / f"det_{i:02d}.png")
        saved += 1
    print(f"Saved {saved} detection images to {out_dir}")

    _base = next(iter(loader))[0][0]  # [3, H, W], float in [0,1]
    base_img_np = (_base.clamp(0,1) * 255).to(torch.uint8).permute(1,2,0).cpu().numpy()
    base = Image.fromarray(base_img_np)
    names = ["scale0_56x56", "scale1_28x28", "scale2_14x14"]
    colors = [(30,144,255), (255,165,0), (50,205,50)]
    for s in range(3):
        im = _draw_anchor_coverage(base, anchors[s].cpu(), sample_k=100, color=colors[s])
        im.save(out_dir / f"anchors_{names[s]}.png")
    print(f"Saved anchor coverage images to {out_dir}")

    analyze_scale_performance(model, loader, anchors)  # 会写 scale_analysis.txt


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--score_th", type=float, default=0.35,
                        help="confidence threshold for visualization")
    args = parser.parse_args()
    _one_click_outputs()