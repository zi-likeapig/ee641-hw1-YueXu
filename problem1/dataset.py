import torch
from torch.utils.data import Dataset
from PIL import Image
import json, os
import numpy as np

class ShapeDetectionDataset(Dataset):
    def __init__(self, image_dir, annotation_file, transform=None):
        """
        Initialize the dataset.
        
        Args:
            image_dir: Path to directory containing images
            annotation_file: Path to COCO-style JSON annotations
            transform: Optional transform to apply to images
        """
        self.image_dir = image_dir
        self.transform = transform
        
        # Load and parse annotations
        with open(annotation_file, "r") as f:
            coco_data = json.load(f)

        # Store image paths and corresponding annotations
        # image_id: file_name
        self.image_name = {img['id']: img['file_name'] for img in coco_data['images']}

        # image_id
        #   boxes: []
        #   label: []
        self.annotations = {}
        for ann in coco_data['annotations']:
            img_id = ann['image_id']
            if img_id not in self.annotations:
                self.annotations[img_id] = {'boxes': [], 'labels': []}
            self.annotations[img_id]['boxes'].append(ann['bbox'])
            self.annotations[img_id]['labels'].append(ann['category_id'])

        # start numbering from zero
        self.image_idx = list(self.image_name.keys())
    
    def __len__(self):
        """Return the total number of samples."""
        return len(self.image_name)
    
    def __getitem__(self, idx):
        """
        Return a sample from the dataset.
        
        Returns:
            image: Tensor of shape [3, H, W]
            targets: Dict containing:
                - boxes: Tensor of shape [N, 4] in [x1, y1, x2, y2] format
                - labels: Tensor of shape [N] with class indices (0, 1, 2)
        """
        image_id = self.image_idx[idx]
        image_name = self.image_name[image_id]
        image_path = os.path.join(self.image_dir, image_name)

        image = Image.open(image_path).convert('RGB')
        image = torch.tensor(np.array(image), dtype=torch.float32).permute(2, 0, 1)
        image = image / 255.0

        ann = self.annotations.get(image_id)
        if ann is not None:
            boxes_xyxy = []
            for box in ann['boxes']:
                x, y, w, h = box 
                boxes_xyxy.append([x, y, x + w, y + h])
            boxes = torch.tensor(boxes_xyxy, dtype=torch.float32)
            labels = torch.tensor(ann['labels'], dtype=torch.long)
        else:
            boxes = torch.zeros((0,4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.long)

        target = {
            "boxes": boxes,
            "labels": labels,
        }

        return image, target


if __name__ == "__main__":
    dataset = ShapeDetectionDataset(
        image_dir=r"ee641-hw1-YueXu\datasets\detection\train",
        annotation_file=r"ee641-hw1-YueXu\datasets\detection\train_annotations.json"
    )
    img, target = dataset[0]
    print("Image shape:", img.shape)  # [3, 224, 224]
    print("Boxes:", target["boxes"])
    print("Labels:", target["labels"])