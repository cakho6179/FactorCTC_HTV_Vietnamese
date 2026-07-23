import torch
import torch.nn as nn
import torchvision.models as models

class ResNet18MultiScale(nn.Module):
    """
    Modified ResNet-18 Feature Extractor for Sequence Recognition & Multi-Scale Routing.
    - Preserves height dimension (height downsampling is 4x instead of 32x).
    - Outputs both shallow high-resolution features (F_shallow) and deep features (F_deep).
    """
    def __init__(self, d_model=512):
        super().__init__()
        resnet = models.resnet18(weights=None)
        
        # 1-channel input for grayscale text line images
        resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        
        self.layer1 = resnet.layer1  # 64 channels, H/4, W/4
        self.layer2 = resnet.layer2  # 128 channels, H/8, W/8 -> Modified stride for H
        
        # Modify layer2 stride: (1, 2) to prevent excessive vertical collapse
        self.layer2[0].conv1 = nn.Conv2d(64, 128, 3, stride=(1, 2), padding=1, bias=False)
        self.layer2[0].downsample[0] = nn.Conv2d(64, 128, 1, stride=(1, 2), bias=False)
        
        self.layer3 = resnet.layer3  # 256 channels
        self.layer3[0].conv1 = nn.Conv2d(128, 256, 3, stride=(1, 2), padding=1, bias=False)
        self.layer3[0].downsample[0] = nn.Conv2d(128, 256, 1, stride=(1, 2), bias=False)
        
        self.layer4 = resnet.layer4  # 512 channels
        self.layer4[0].conv1 = nn.Conv2d(256, 512, 3, stride=(1, 1), padding=1, bias=False)
        self.layer4[0].downsample[0] = nn.Conv2d(256, 512, 1, stride=(1, 1), bias=False)

        # Projections
        self.proj_shallow = nn.Conv2d(128, d_model // 2, 1)
        self.proj_deep = nn.Conv2d(512, d_model, 1)
        
        self.pool_h = nn.AdaptiveMaxPool2d((1, None))

    def forward(self, x):
        # x: [B, 1, H, W]
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        
        l1 = self.layer1(x)
        l2 = self.layer2(l1)  # Shallow high-resolution features
        l3 = self.layer3(l2)
        l4 = self.layer4(l3)  # Deep semantic features
        
        # Shallow sequence representation (high diacritic detail)
        f_shallow = self.proj_shallow(l2)           # [B, d_model//2, H/4, W/4]
        s_shallow = self.pool_h(f_shallow).squeeze(2).permute(0, 2, 1)  # [B, T, d_model//2]
        
        # Deep sequence representation (global character context)
        f_deep = self.proj_deep(l4)                 # [B, d_model, H/4, W/16]
        s_deep = self.pool_h(f_deep).squeeze(2).permute(0, 2, 1)        # [B, T, d_model]
        
        return s_deep, s_shallow
