# 本文件写 U-Net++（改进版，带 SE 注意力 + ResNet50 编码器）
# models/unetpp_se.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

# --------- 通道注意力：SEBlock ----------
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

# --------- 基础卷积块（Conv-BN-ReLU） ----------
def CBR(in_ch, out_ch, k=3, s=1, p=1):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, k, s, p, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True)
    )

# --------- U-Net++ 解码的一个“节点” ----------
class DecNode(nn.Module):
    """
    一个解码节点：把若干上采样特征 + 若干跳跃特征 拼接后，做两次卷积。
    """
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            CBR(in_ch, out_ch),
            CBR(out_ch, out_ch)
        )
    def forward(self, *xs):
        x = torch.cat(xs, dim=1)
        return self.conv(x)

class UNetPP_Res50_SE(nn.Module):
    """
    改进 U-Net++：
      - 编码器：ResNet50（ImageNet 预训练）
      - 跳跃连接加 SE 注意力
      - 解码：简化版 U-Net++ 密集连接（来自更深层的 dec 也参与更浅层融合）
      - 输出：二分类 logits（通道=1），外部再做 sigmoid
    """
    def __init__(self, num_classes=1, in_channels=3, se_reduction=16):
        super().__init__()
        # ----- ResNet50 编码器 -----
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        if in_channels != 3:
            # 替换第一层以支持 SAR/多光谱（例如4通道）
            w = resnet.conv1.weight
            resnet.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
            # 简单复制/均值初始化
            with torch.no_grad():
                if in_channels > 3:
                    resnet.conv1.weight[:, :3] = w
                    if in_channels > 3:
                        resnet.conv1.weight[:, 3:] = w[:, :1].repeat(1, in_channels-3, 1, 1)
                else:
                    resnet.conv1.weight[:, :in_channels] = w[:, :in_channels]

        self.conv1 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)   # 1/2, 64
        self.pool  = resnet.maxpool                                           # 1/4
        self.enc1  = resnet.layer1  # 256, 1/4
        self.enc2  = resnet.layer2  # 512, 1/8
        self.enc3  = resnet.layer3  # 1024,1/16
        self.enc4  = resnet.layer4  # 2048,1/32

        # ----- SE 注意力用于跳跃连接 -----
        self.se0 = SEBlock(64, se_reduction)
        self.se1 = SEBlock(256, se_reduction)
        self.se2 = SEBlock(512, se_reduction)
        self.se3 = SEBlock(1024, se_reduction)

        # ----- 解码（简化 U-Net++ 密集连接）-----
        # 尺度： 1/32 -> 1/16
        self.dec4 = DecNode(2048 + 1024, 1024)
        # 1/16 -> 1/8
        self.dec3 = DecNode(1024 + 512, 512)
        # 1/8 -> 1/4  （密集：来自 dec3、dec4、一并拼）
        self.dec2 = DecNode(512 + 1024 + 256, 256)
        # 1/4 -> 1/2  （密集：来自 dec2、dec3、dec4 + 最浅层 x0）
        self.dec1 = DecNode(256 + 512 + 1024 + 64, 128)

        # 最后再上采样一倍 -> 回到原始尺寸
        self.out_conv = nn.ConvTranspose2d(128, num_classes, kernel_size=2, stride=2)

    def up(self, x, size_like):
        return F.interpolate(x, size=size_like, mode='bilinear', align_corners=True)

    def forward(self, x):
        # 编码
        x0 = self.conv1(x)        # 1/2, 64
        p0 = self.pool(x0)        # 1/4
        x1 = self.enc1(p0)        # 1/4, 256
        x2 = self.enc2(x1)        # 1/8, 512
        x3 = self.enc3(x2)        # 1/16,1024
        x4 = self.enc4(x3)        # 1/32,2048

        # 跳跃加注意力
        x0 = self.se0(x0)
        x1 = self.se1(x1)
        x2 = self.se2(x2)
        x3 = self.se3(x3)

        # 解码（U-Net++ 风格的密集连接）
        # 1/32 -> 1/16
        d4 = self.dec4(self.up(x4, x3.shape[2:]), x3)               # 1024, 1/16
        # 1/16 -> 1/8
        d3 = self.dec3(self.up(d4, x2.shape[2:]), x2)               # 512, 1/8
        # 1/8 -> 1/4 （把更深层 d3、d4 也上来拼）
        d2 = self.dec2(self.up(d3, x1.shape[2:]), self.up(d4, x1.shape[2:]), x1)  # 256, 1/4
        # 1/4 -> 1/2 （把 d2、d3、d4 全部上来 + 最浅层 x0）
        d1 = self.dec1(self.up(d2, x0.shape[2:]), self.up(d3, x0.shape[2:]), self.up(d4, x0.shape[2:]), x0)  # 128, 1/2

        out = self.out_conv(d1)  # 回到原图大小（再上采样一倍）
        return out  # logits（未 sigmoid）
