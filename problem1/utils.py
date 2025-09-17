import torch
import numpy as np

ANCHOR_SCALES: list[list[float]] = [
    [16.0, 24.0, 32.0],
    [48.0, 64.0, 96.0],
    [96.0, 128.0, 192.0],
]

def encode_boxes(gt_boxes: torch.Tensor, anchors: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    把 GT 绝对框编码为相对 anchor 的偏移量 (tx, ty, tw, th)
    公式（常见稳定参数化）:
      tx=(gx-ax)/aw,  ty=(gy-ay)/ah,  tw=log(gw/aw),  th=log(gh/ah)
    """
    ax = (anchors[:, 0] + anchors[:, 2]) * 0.5
    ay = (anchors[:, 1] + anchors[:, 3]) * 0.5
    aw = (anchors[:, 2] - anchors[:, 0]).clamp(min=eps)
    ah = (anchors[:, 3] - anchors[:, 1]).clamp(min=eps)

    gx = (gt_boxes[:, 0] + gt_boxes[:, 2]) * 0.5
    gy = (gt_boxes[:, 1] + gt_boxes[:, 3]) * 0.5
    gw = (gt_boxes[:, 2] - gt_boxes[:, 0]).clamp(min=eps)
    gh = (gt_boxes[:, 3] - gt_boxes[:, 1]).clamp(min=eps)

    tx = (gx - ax) / aw
    ty = (gy - ay) / ah
    tw = torch.log(gw / aw)
    th = torch.log(gh / ah)
    return torch.stack([tx, ty, tw, th], dim=1)


def decode_boxes(pred_t: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
    """
    把网络预测的偏移量解码回绝对框 [x1,y1,x2,y2]
    公式：
      bx=ax+aw*tx,  by=ay+ah*ty,  bw=aw*exp(tw),  bh=ah*exp(th)
    """
    ax = (anchors[:, 0] + anchors[:, 2]) * 0.5
    ay = (anchors[:, 1] + anchors[:, 3]) * 0.5
    aw = (anchors[:, 2] - anchors[:, 0])
    ah = (anchors[:, 3] - anchors[:, 1])

    bx = ax + aw * pred_t[:, 0]
    by = ay + ah * pred_t[:, 1]
    bw = aw * torch.exp(pred_t[:, 2])
    bh = ah * torch.exp(pred_t[:, 3])

    x1 = bx - bw * 0.5
    y1 = by - bh * 0.5
    x2 = bx + bw * 0.5
    y2 = by + bh * 0.5
    return torch.stack([x1, y1, x2, y2], dim=1)


def generate_anchors(feature_map_sizes, anchor_scales, image_size=224, device=None):
    """
    Generate anchors for multiple feature maps.
    
    Args:
        feature_map_sizes: List of (H, W) tuples for each feature map
        anchor_scales: List of lists, scales for each feature map
        image_size: Input image size
        
    Returns:
        anchors: List of tensors, each of shape [num_anchors, 4]
                 in [x1, y1, x2, y2] format
    """
    anchors_per_scale: list[torch.Tensor] = []

    # For each feature map:
    for (H, W), scales in zip(feature_map_sizes, anchor_scales):
        # 1. Create grid of anchor centers
        stride_y = image_size / float(H) 
        stride_x = image_size / float(W)
        ys = (torch.arange(H, dtype=torch.float32, device=device) + 0.5) * stride_y # [0.5*S, 1.5*S, ..., (H-1).5*S]
        xs = (torch.arange(W, dtype=torch.float32, device=device) + 0.5) * stride_x
        cy, cx = torch.meshgrid(ys, xs, indexing="ij") # [H, W] e.g. cy[0,0]=2, cy[0,1]=2, ...；cx[0,0]=2, cx[0,1]=6, ...
        
        # 2. Generate anchors with specified scales and ratios
        scales_t = torch.as_tensor(scales, dtype=torch.float32, device=device)  # [3] (zero copy)
        half = scales_t / 2.0     # [3]
        cx_e = cx[..., None]   # use broadcast [H, W, 1]
        cy_e = cy[..., None]
        x1 = cx_e - half    # [H, W, 1] - [1, 1, A] = [H, W, A]
        y1 = cy_e - half
        x2 = cx_e + half
        y2 = cy_e + half

        # 3. Convert to absolute coordinates
        boxes = torch.stack([x1, y1, x2, y2], dim=-1).reshape(-1, 4)    # [H*W*A,4]
        boxes = boxes.clamp(min=0.0, max=float(image_size - 1))
        
        anchors_per_scale.append(boxes)

    return anchors_per_scale
    

def compute_iou(boxes1, boxes2):
    """
    Compute IoU between two sets of boxes.
    
    Args:
        boxes1: Tensor of shape [N, 4]
        boxes2: Tensor of shape [M, 4]
        
    Returns:
        iou: Tensor of shape [N, M]
    """
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return boxes1.new_zeros((boxes1.size(0), boxes2.size(0)))

    b1 = boxes1[:, None, :]  # [N,1,4]
    b2 = boxes2[None, :, :]  # [1,M,4]

    # compute intersection
    inter_x1 = torch.maximum(b1[..., 0], b2[..., 0])
    inter_y1 = torch.maximum(b1[..., 1], b2[..., 1])
    inter_x2 = torch.minimum(b1[..., 2], b2[..., 2])
    inter_y2 = torch.minimum(b1[..., 3], b2[..., 3])
    inter_w = (inter_x2 - inter_x1).clamp(min=0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    inter   = inter_w * inter_h

    # compute union
    area1 = ((boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) *
             (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0))  # [N]
    area2 = ((boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) *
             (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0))  # [M]
    
    union = area1[:, None] + area2[None, :] - inter
    return inter / union.clamp(min=1e-6)


def match_anchors_to_targets(anchors, target_boxes, target_labels, 
                            pos_threshold=0.5, neg_threshold=0.3):
    """
    Match anchors to ground truth boxes.
    
    Args:
        anchors: Tensor of shape [num_anchors, 4]
        target_boxes: Tensor of shape [num_targets, 4]
        target_labels: Tensor of shape [num_targets]
        pos_threshold: IoU threshold for positive anchors
        neg_threshold: IoU threshold for negative anchors
        
    Returns:
        matched_labels: Tensor of shape [num_anchors]
                       (0: background, 1-N: classes)
        matched_boxes: Tensor of shape [num_anchors, 4]
        pos_mask: Boolean tensor indicating positive anchors
        neg_mask: Boolean tensor indicating negative anchors
    """
    K = anchors.size(0)
    device = anchors.device
    matched_labels = torch.zeros(K, dtype=torch.long, device=device)          # 0 = 背景
    matched_boxes  = torch.zeros(K, 4, dtype=torch.float32, device=device)
    pos_mask = torch.zeros(K, dtype=torch.bool, device=device)
    neg_mask = torch.zeros(K, dtype=torch.bool, device=device)

    # if do not have GT -> neg
    if target_boxes.numel() == 0:
        neg_mask[:] = True
        return matched_labels, matched_boxes, pos_mask, neg_mask

    # IoU [K, T]
    iou = compute_iou(anchors, target_boxes)
    best_iou_per_anchor, best_gt_idx = iou.max(dim=1)    # best GT for each anchor

    pos_mask = best_iou_per_anchor >= pos_threshold
    neg_mask = best_iou_per_anchor <= neg_threshold

    # make sure each GT must have at least one anchor is marked pos
    _, best_anchor_per_gt = iou.max(dim=0)  # best anchor for each GT
    pos_mask[best_anchor_per_gt] = True
    neg_mask[best_anchor_per_gt] = False

    if pos_mask.any():
        pos_idx = torch.nonzero(pos_mask, as_tuple=False).squeeze(1)
        gt_idx  = best_gt_idx[pos_idx]
        matched_boxes[pos_idx]  = target_boxes[gt_idx]
        matched_labels[pos_idx] = (target_labels[gt_idx].to(torch.long) + 1)

    return matched_labels, matched_boxes, pos_mask, neg_mask


if __name__ == "__main__":
    b1 = torch.tensor([[0.,0.,10.,10.], [5.,5.,15.,15.]])
    b2 = torch.tensor([[0.,0.,10.,10.], [10.,10.,20.,20.]])
    print("IoU:\n", compute_iou(b1, b2))

    anchors = torch.tensor([[0.,0.,10.,10.], [8.,8.,18.,18.], [100.,100.,120.,120.]])
    gt_boxes = torch.tensor([[1.,1.,9.,9.], [9.,9.,19.,19.]])
    gt_labels = torch.tensor([0, 2])  

    ml, mb, pm, nm = match_anchors_to_targets(anchors, gt_boxes, gt_labels)
    print("matched_labels:", ml)
    print("pos_mask:", pm, "neg_mask:", nm)
    print("matched_boxes:\n", mb[pm])

    t = encode_boxes(mb[pm], anchors[pm])
    rec = decode_boxes(t, anchors[pm])
    print("reconstruct L1:", (rec - mb[pm]).abs().max().item())
