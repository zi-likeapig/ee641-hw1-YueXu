# dataset.py
import os, json
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

KPT_ORDER = ["head", "left_hand", "right_hand", "left_foot", "right_foot"]
NUM_KPTS = len(KPT_ORDER)


class KeypointDataset(Dataset):
    def __init__(
        self,
        image_dir: str,
        annotation_file: str,
        output_type: str = "heatmap",
        heatmap_size: int = 64,
        sigma: float = 2.0,
        force_size: Tuple[int, int] = (128, 128),
        normalize: bool = True,
    ):
        """
        Initialize the keypoint dataset.
        
        Args:
            image_dir: Path to directory containing images
            annotation_file: Path to JSON annotations
            output_type: 'heatmap' or 'regression'
            heatmap_size: Size of output heatmaps (for heatmap mode)
            sigma: Gaussian sigma for heatmap generation
        """
        assert output_type in ("heatmap", "regression")
        self.image_dir = Path(image_dir)
        self.output_type = output_type
        self.heatmap_size = int(heatmap_size)
        self.sigma = float(sigma)
        self.force_w, self.force_h = int(force_size[0]), int(force_size[1])
        self.normalize = normalize

        with open(annotation_file, "r", encoding="utf-8") as f:
            ann = json.load(f)

        self.samples = self._parse_annotations(ann)

    def _parse_annotations(self, ann_obj) -> List[Dict]:
        if not (isinstance(ann_obj, dict) and "images" in ann_obj):
            raise ValueError("Annotation JSON must contain 'images' list.")

        samples = []
        for img in ann_obj["images"]:
            fname = img.get("file_name")
            kpts  = img.get("keypoints")
            if not fname or not isinstance(kpts, (list, tuple)) or len(kpts) != 5:
                continue
            
            karr = np.array(kpts, dtype=np.float32)  # [5,2]
            if karr.shape != (NUM_KPTS, 2):
                continue
            samples.append({"file_name": fname, "keypoints": karr})

        if len(samples) == 0:
            raise ValueError("No valid samples found in 'images'.")
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _load_gray_resize(img_path: Path, size_hw: Tuple[int, int]) -> np.ndarray:
        H, W = size_hw[1], size_hw[0]  # 注意 PIL resize 接受的是 (W,H)
        with Image.open(img_path) as im:
            im = im.convert("L")  # 灰度
            im = im.resize((W, H), Image.BILINEAR)
            arr = np.asarray(im, dtype=np.float32)
        return arr  # [H, W], 0~255

    def generate_heatmap(self, keypoints: np.ndarray, height: int, width: int) -> torch.Tensor:
        """
        Generate gaussian heatmaps for keypoints.
        
        Args:
            keypoints: Array of shape [num_keypoints, 2] in (x, y) format
            height, width: Dimensions of the heatmap
            
        Returns:
            heatmaps: Tensor of shape [num_keypoints, height, width]
        """
        # For each keypoint:
        # 1. Create 2D gaussian centered at keypoint location
        # 2. Handle boundary cases
        assert keypoints.shape == (NUM_KPTS, 2)

        scale_x = width / float(self.force_w)
        scale_y = height / float(self.force_h)
        kpts_hm = keypoints.copy().astype(np.float32)
        
        valid_mask = (kpts_hm[:, 0] >= 0) & (kpts_hm[:, 1] >= 0)
        kpts_hm[valid_mask, 0] *= scale_x
        kpts_hm[valid_mask, 1] *= scale_y

        ys = np.arange(height, dtype=np.float32)[:, None]
        xs = np.arange(width, dtype=np.float32)[None, :]
        heatmaps = np.zeros((NUM_KPTS, height, width), dtype=np.float32)

        # exp(-(dx^2+dy^2) / (2*sigma^2))
        s2 = 2.0 * (self.sigma ** 2)

        for i in range(NUM_KPTS):
            x, y = kpts_hm[i]
            if x < 0 or y < 0:
                continue 
            
            x0 = max(int(np.floor(x - 3 * self.sigma)), 0)
            x1 = min(int(np.ceil(x + 3 * self.sigma)) + 1, width)
            y0 = max(int(np.floor(y - 3 * self.sigma)), 0)
            y1 = min(int(np.ceil(y + 3 * self.sigma)) + 1, height)
            if x0 >= x1 or y0 >= y1:
                continue

            patch_xs = xs[0, x0:x1]
            patch_ys = ys[y0:y1, 0]
            dx2 = (patch_xs - x) ** 2
            dy2 = (patch_ys - y) ** 2
            g = np.exp(-(dy2[:, None] + dx2[None, :]) / s2)
            
            heatmaps[i, y0:y1, x0:x1] = np.maximum(heatmaps[i, y0:y1, x0:x1], g.astype(np.float32))

        return torch.from_numpy(heatmaps)  # [K, H, W]

    def __getitem__(self, idx: int):
        """
        Return a sample from the dataset.
        
        Returns:
            image: Tensor of shape [1, 128, 128] (grayscale)
            If output_type == 'heatmap':
                targets: Tensor of shape [5, 64, 64] (5 heatmaps)
            If output_type == 'regression':
                targets: Tensor of shape [10] (x,y for 5 keypoints, normalized to [0,1])
        """
        rec = self.samples[idx]
        img_path = self.image_dir / rec["file_name"]
        kpts = rec["keypoints"].astype(np.float32)  # [5,2]，原图坐标（像素）

        img = self._load_gray_resize(img_path, (self.force_w, self.force_h))  # [H,W]
        if self.normalize:
            img = img / 255.0  # 0~1

        img_t = torch.from_numpy(img).unsqueeze(0)  # [1,128,128]

        if self.output_type == "heatmap":
            target = self.generate_heatmap(kpts, self.heatmap_size, self.heatmap_size)  # [5,64,64]
        else:
            targ = kpts.copy()
            valid = (targ[:, 0] >= 0) & (targ[:, 1] >= 0)
            if np.any(valid):
                targ[valid, 0] = targ[valid, 0] / float(self.force_w)
                targ[valid, 1] = targ[valid, 1] / float(self.force_h)
            target = torch.from_numpy(targ.reshape(-1))  # [10]

        return img_t.float(), target.float()
