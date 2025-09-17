# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F

# Encoder (downsampling path, progressively downsample to extract features)
# Input: [batch, 1, 128, 128]
# Conv1: Conv(1→32) + BN + ReLU + MaxPool  (128→64)
# Conv2: Conv(32→64) + BN + ReLU + MaxPool (64→32)
# Conv3: Conv(64→128)+ BN + ReLU + MaxPool (32→16)
# Conv4: Conv(128→256)+ BN + ReLU + MaxPool (16→8)
class SimpleEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2)  # 128 -> 64
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2)  # 64 -> 32
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2)  # 32 -> 16
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.MaxPool2d(2)  # 16 -> 8
        )

    def forward(self, x):
        f1 = self.conv1(x)   # [B, 32, 64, 64]
        f2 = self.conv2(f1)  # [B, 64, 32, 32]
        f3 = self.conv3(f2)  # [B,128, 16, 16]
        f4 = self.conv4(f3)  # [B,256,  8,  8]
        return f1, f2, f3, f4


# Deconv4: ConvTranspose(256→128) BN ReLU (8→16) + concat Conv3
# Deconv3: ConvTranspose(256→64)  BN ReLU (16→32) + concat Conv2
# Deconv2: ConvTranspose(128→32)  BN ReLU (32→64)
# Final: Conv(32→num_keypoints)
class HeatmapNet(nn.Module):
    def __init__(self, num_keypoints=5):
        """
        Initialize the heatmap regression network.
        
        Args:
            num_keypoints: Number of keypoints to detect
        """
        super().__init__()
        self.num_keypoints = num_keypoints

        # Encoder (downsampling path)
        self.enc = SimpleEncoder()

        # Decoder (upsampling path)
        # Skip connections between encoder and decoder
        self.deconv4 = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2, bias=False),  # 8->16
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
        )
        # concat with Conv3 (128) => 128+128=256
        self.deconv3 = nn.Sequential(
            nn.ConvTranspose2d(256, 64, kernel_size=2, stride=2, bias=False),   # 16->32
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        )
        # concat with Conv2 (64) => 64+64=128
        self.deconv2 = nn.Sequential(
            nn.ConvTranspose2d(128, 32, kernel_size=2, stride=2, bias=False),   # 32->64
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
        )
        self.final = nn.Conv2d(32, num_keypoints, kernel_size=1)  # 输出 [B,K,64,64]

    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape [batch, 1, 128, 128]
            
        Returns:
            heatmaps: Tensor of shape [batch, num_keypoints, 64, 64]
        """
        f1, f2, f3, f4 = self.enc(x)               # f1:32x64x64, f2:64x32x32, f3:128x16x16, f4:256x8x8
        u4 = self.deconv4(f4)                      # [B,128,16,16]
        u4 = torch.cat([u4, f3], dim=1)            # [B,256,16,16]
        u3 = self.deconv3(u4)                      # [B, 64,32,32]
        u3 = torch.cat([u3, f2], dim=1)            # [B,128,32,32]
        u2 = self.deconv2(u3)                      # [B, 32,64,64]
        out = self.final(u2)                       # [B, K,64,64]
        return out


# GAP → FC1(256→128)+ReLU+Dropout(0.5)
#      → FC2(128→64)+ReLU+Dropout(0.5)
#      → FC3(64→num_keypoints*2) + Sigmoid
class RegressionNet(nn.Module):
    def __init__(self, num_keypoints=5):
        """
        Initialize the direct regression network.
        
        Args:
            num_keypoints: Number of keypoints to detect
        """
        super().__init__()
        self.num_keypoints = num_keypoints
        
        # Use same encoder architecture as HeatmapNet
        # But add global pooling and fully connected layers
        # Output: [batch, num_keypoints * 2]
        self.enc = SimpleEncoder()
        self.gap = nn.AdaptiveAvgPool2d(1)  # [B,256,8,8] -> [B,256,1,1]
        self.fc1 = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(inplace=True), nn.Dropout(p=0.5)
        )
        self.fc2 = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(inplace=True), nn.Dropout(p=0.5)
        )
        self.fc3 = nn.Linear(64, num_keypoints * 2)
        self.act = nn.Sigmoid()

    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape [batch, 1, 128, 128]
            
        Returns:
            coords: Tensor of shape [batch, num_keypoints * 2]
                   Values in range [0, 1] (normalized coordinates)
        """
        _, _, _, f4 = self.enc(x)          # [B,256,8,8]
        v = self.gap(f4).flatten(1)        # [B,256]
        v = self.fc1(v)                    # [B,128]
        v = self.fc2(v)                    # [B, 64]
        coords = self.fc3(v)               # [B, 2K]
        coords = self.act(coords)          # 归一化到 [0,1]
        return coords
