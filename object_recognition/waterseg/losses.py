# losses.py
# 本文件用于写损失函数
import torch
import torch.nn as nn

class DiceLoss(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps
    def forward(self, logits, targets):
        # logits: [B,1,H,W] (未Sigmoid), targets: [B,1,H,W] 0/1
        probs = torch.sigmoid(logits)
        num = 2 * (probs * targets).sum(dim=(2,3)) + self.eps
        den = (probs**2).sum(dim=(2,3)) + (targets**2).sum(dim=(2,3)) + self.eps
        dice = num / den
        return 1 - dice.mean()

class BCEDiceLoss(nn.Module):
    def __init__(self, pos_weight=None, dice_weight=1.0, bce_weight=1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        self.dice = DiceLoss()
        self.dw = dice_weight
        self.bw = bce_weight
    def forward(self, logits, targets):
        return self.bw * self.bce(logits, targets) + self.dw * self.dice(logits, targets)
