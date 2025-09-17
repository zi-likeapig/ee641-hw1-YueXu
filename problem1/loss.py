import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import match_anchors_to_targets, encode_boxes

class DetectionLoss(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.num_classes = num_classes

        self.bce = nn.BCEWithLogitsLoss(reduction='none')
        self.ce  = nn.CrossEntropyLoss(reduction='none')
        self.smooth_l1 = nn.SmoothL1Loss(reduction='none')  # beta=1.0

        self.w_obj = 1.0
        self.w_cls = 1.0
        self.w_loc = 2.0
        

    def forward(self, predictions, targets, anchors):
        """
        Compute multi-task loss.
        
        Args:
            predictions: List of tensors from each scale
            targets: List of dicts with 'boxes' and 'labels' for each image
            anchors: List of anchor tensors for each scale
            
        Returns:
            loss_dict: Dict containing:
                - loss_obj: Objectness loss
                - loss_cls: Classification loss  
                - loss_loc: Localization loss
                - loss_total: Weighted sum
        """
        device = predictions[0].device
        B = predictions[0].shape[0]

        total_obj_loss = 0.0
        total_cls_loss = 0.0
        total_loc_loss = 0.0

        total_obj_count = 0  # pos + selected neg (for ojb)
        total_pos_count = 0  # pos (for cls/loc)

        # For each prediction scale:
        for scale_idx, pred in enumerate(predictions):
            # reshape pred: [B, A*(5+C), H, W] -> [B, H*W*A, 5+C]
            B, C_, H, W = pred.shape
            A = anchors[scale_idx].shape[0] // (H * W)
            pred = pred.permute(0, 2, 3, 1).contiguous()  # [B, H, W, A*(5+C)]
            pred = pred.view(B, H * W * A, 5 + self.num_classes)  # [B, N, 5+C]
            box_pred = pred[..., 0:4]                     # [B, N, 4]  tx,ty,tw,th（logits直接回归）
            obj_logit = pred[..., 4]                      # [B, N]
            cls_logit = pred[..., 5:]                     # [B, N, C]
            N = box_pred.size(1)

            anchors_scale = anchors[scale_idx].to(device)  # [N, 4]

            for b in range(B):
                t = targets[b]
                
                gt_boxes  = t["boxes"].to(device) if t["boxes"].numel() > 0 else torch.empty((0,4), device=device)
                gt_labels = t["labels"].to(device) if t["labels"].numel() > 0 else torch.empty((0,), dtype=torch.long, device=device)

                # 1. Match anchors to targets
                matched_labels, matched_boxes, pos_mask, neg_mask = match_anchors_to_targets(
                    anchors_scale, gt_boxes, gt_labels, pos_threshold=0.5, neg_threshold=0.3
                )

                # 2. Compute objectness loss (BCE) (include hard negative mining) 
                #   pos: target=1, neg: target=0
                pos_idx = pos_mask
                neg_idx = neg_mask

                obj_pos_loss = self.bce(obj_logit[b][pos_idx], torch.ones_like(obj_logit[b][pos_idx]))
                obj_neg_all = self.bce(obj_logit[b][neg_idx], torch.zeros_like(obj_logit[b][neg_idx]))
                
                # 5. Select neg to apply hard negative mining (3:1 ratio)
                selected_neg_mask = self.hard_negative_mining(
                    obj_neg_all, pos_mask, neg_mask, ratio=3
                )
                obj_neg_loss = self.bce(obj_logit[b][selected_neg_mask], torch.zeros_like(obj_logit[b][selected_neg_mask]))

                obj_loss_sum = obj_pos_loss.sum() + obj_neg_loss.sum()
                obj_count = int(pos_idx.sum().item() + selected_neg_mask.sum().item())

                # 3. Compute classification loss (CE) for positive anchors label: 1..C → 0..C-1
                if pos_idx.any():
                    cls_target = (matched_labels[pos_idx] - 1).clamp(min=0)  # [P]
                    cls_loss = self.ce(cls_logit[b][pos_idx], cls_target).sum()

                    # 4. Compute localization loss (Smooth L1) for positive anchors
                    enc_tgt = encode_boxes(matched_boxes[pos_idx], anchors_scale[pos_idx])  # [P,4]
                    loc_loss = self.smooth_l1(box_pred[b][pos_idx], enc_tgt).sum(dim=1).sum()  # 先对4维求和，再对样本求和
                    pos_count = int(pos_idx.sum().item())
                else:
                    cls_loss = torch.tensor(0.0, device=device)
                    loc_loss = torch.tensor(0.0, device=device)
                    pos_count = 0

                total_obj_loss += obj_loss_sum
                total_cls_loss += cls_loss
                total_loc_loss += loc_loss

                total_obj_count += max(obj_count, 1)
                total_pos_count += max(pos_count, 1)

        loss_obj = total_obj_loss / total_obj_count
        loss_cls = total_cls_loss / total_pos_count
        loss_loc = total_loc_loss / total_pos_count

        loss_total = self.w_obj * loss_obj + self.w_cls * loss_cls + self.w_loc * loss_loc

        return {
            "loss_obj": loss_obj,
            "loss_cls": loss_cls,
            "loss_loc": loss_loc,
            "loss_total": loss_total,
        }
    

    
    def hard_negative_mining(self, loss, pos_mask, neg_mask, ratio=3):
        """
        Select hard negative examples.
        
        Args:
            loss: Loss values for all anchors
            pos_mask: Boolean mask for positive anchors
            neg_mask: Boolean mask for negative anchors
            ratio: Negative to positive ratio
            
        Returns:
            selected_neg_mask: Boolean mask for selected negatives
        """
        neg_idx_all = torch.nonzero(neg_mask, as_tuple=False).squeeze(1)  # [num_neg]
        if loss.dim() != 1 or loss.numel() != neg_idx_all.numel():
            loss_all = torch.zeros_like(neg_mask, dtype=loss.dtype, device=loss.device)
            loss_all[neg_mask] = loss if loss.numel() == neg_idx_all.numel() else loss_all[neg_mask]
            loss = loss_all[neg_mask]

        num_pos = int(pos_mask.sum().item())
        num_neg = int(neg_mask.sum().item())

        if num_neg == 0:
            return torch.zeros_like(neg_mask, dtype=torch.bool)

        if num_pos > 0:
            k = min(num_neg, ratio * num_pos)
        else:
            # no pos: select small set of neg
            k = min(num_neg, 100)

        if k == 0:
            return torch.zeros_like(neg_mask, dtype=torch.bool)

        # top_k loss neg
        topk_idx_in_neg = torch.topk(loss, k, largest=True, sorted=False).indices
        chosen = neg_idx_all[topk_idx_in_neg]

        selected_neg_mask = torch.zeros_like(neg_mask, dtype=torch.bool)
        selected_neg_mask[chosen] = True
        return selected_neg_mask