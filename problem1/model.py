import torch
import torch.nn as nn

def stride2_conv_block(C_in: int, C_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(C_in, C_out, kernel_size=3, stride=2, padding=1),
        nn.BatchNorm2d(C_out),
        nn.ReLU(inplace=True)
    )


class Stem(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)  # down sampling
        self.bn2 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        return out


class DetectionHead(nn.Module):
    def __init__(self, C_in, num_anchors=3, num_classes=3):
        super().__init__()
        self.conv1 = nn.Conv2d(C_in, C_in, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(C_in, num_anchors * (5 + num_classes), kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2(out)
        return out


class MultiScaleDetector(nn.Module):
    def __init__(self, num_classes=3, num_anchors=3):
        """
        Initialize the multi-scale detector.
        
        Args:
            num_classes: Number of object classes (not including background)
            num_anchors: Number of anchors per spatial location
        """
        super().__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors
        
        self.b1 = Stem()
        self.b2 = stride2_conv_block(64, 128)
        self.b3 = stride2_conv_block(128, 256)
        self.b4 = stride2_conv_block(256, 512)

        self.h1 = DetectionHead(128, num_anchors, num_classes)
        self.h2 = DetectionHead(256, num_anchors, num_classes)
        self.h3 = DetectionHead(512, num_anchors, num_classes)

    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape [batch, 3, 224, 224]
            
        Returns:
            List of 3 tensors (one per scale), each containing predictions
            Shape: [batch, num_anchors * (5 + num_classes), H, W]
            where 5 = 4 bbox coords + 1 objectness score
        """
        x = self.b1(x)      # [B, 64, 112, 112]
        s1 = self.b2(x)     # [B,128, 56, 56]
        s2 = self.b3(s1)    # [B,256, 28, 28]
        s3 = self.b4(s2)    # [B,512, 14, 14]
        return [self.h1(s1), self.h2(s2), self.h3(s3)]
    


# test
# import os

# # ===== 1) test model（random input） =====
# def test_model_random():
#     from model import MultiScaleDetector
#     A, C = 3, 3
#     model = MultiScaleDetector(num_classes=C, num_anchors=A)
#     model.eval()

#     x = torch.randn(2, 3, 224, 224)  # batch=2
#     with torch.no_grad():
#         outs = model(x)

#     print("== Random input check ==")
#     for i, y in enumerate(outs, 1):
#         print(f"scale{i} shape:", tuple(y.shape))  # 期望: (2, 24, 56,56), (2, 24, 28,28), (2, 24, 14,14)
#     total_params = sum(p.numel() for p in model.parameters())
#     print(f"Param count: {total_params:,}")

#     model.train()
#     x = torch.randn(2, 3, 224, 224)
#     outs = model(x)
#     loss = sum(o.mean() for o in outs)
#     loss.backward()
#     print("Backward OK.\n")


# # ===== 2) use real data batch =====
# def test_with_dataset():
#     from dataset import ShapeDetectionDataset
#     
#     IMG_DIR = r"D:\xy\master\semester3-25fall\EE641_DeepLearningSystems\HW\HW1\ee641-hw1-YueXu\datasets\detection\train"
#     ANN_FILE = r"D:\xy\master\semester3-25fall\EE641_DeepLearningSystems\HW\HW1\ee641-hw1-YueXu\datasets\detection\train_annotations.json"

#     if not (os.path.isdir(IMG_DIR) and os.path.isfile(ANN_FILE)):
#         print("Dataset not found, skip real-data test.")
#         return

#     ds = ShapeDetectionDataset(IMG_DIR, ANN_FILE, transform=None)
#     from torch.utils.data import DataLoader
#     loader = DataLoader(ds, batch_size=2, shuffle=False)

#     from model import MultiScaleDetector
#     A, C = 3, 3
#     model = MultiScaleDetector(num_classes=C, num_anchors=A)

#     print("== Real data check ==")
#     images, targets = next(iter(loader))  # get one batch
#     print("boxes[0] shape:", targets["boxes"][0].shape)
#     print("labels[0] shape:", targets["labels"][0].shape)

#     outs = model(images.float())
#     for i, y in enumerate(outs, 1):
#         print(f"scale{i} shape:", tuple(y.shape))

#     loss = sum(o.mean() for o in outs)
#     loss.backward()
#     print("Backward on real batch OK.")


# if __name__ == "__main__":
#     torch.manual_seed(0)
#     test_model_random()
#     test_with_dataset()
