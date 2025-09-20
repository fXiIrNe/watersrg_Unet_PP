# dataset.py
import os
import glob
import random
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

# ---- 更稳的读图：支持中文/空格路径 ----
def imread_any(path, flags=cv2.IMREAD_COLOR):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, flags)

class WaterSegDataset(Dataset):
    """
    JPG/PNG/TIF 等影像 + PNG/JPG/TIF 等掩膜（同名不同后缀）
    输出：
      - image: float32, (3, H, W), [0,1]
      - mask : float32, (1, H, W), {0,1}
    """
    IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
    MSK_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")

    def __init__(self, img_dir, msk_dir, image_size=512, augment=True):
        self.img_dir = img_dir
        self.msk_dir = msk_dir
        self.image_size = int(image_size)
        self.augment = augment

        # 收集所有图片文件
        img_files = []
        for ext in self.IMG_EXTS:
            img_files.extend(glob.glob(os.path.join(img_dir, f"*{ext}")))
        img_files = sorted(img_files)

        # 为每张图片自动匹配同名掩膜（支持多后缀）
        self.pairs = []
        miss = []
        for ip in img_files:
            base = os.path.splitext(os.path.basename(ip))[0]
            mask_path = None
            for me in self.MSK_EXTS:
                cand = os.path.join(msk_dir, base + me)
                if os.path.exists(cand):
                    mask_path = cand
                    break
            if mask_path is None:
                miss.append(base)
            else:
                self.pairs.append((ip, mask_path))

        if len(self.pairs) == 0:
            raise RuntimeError(
                f"在 {img_dir} 未找到可匹配的图像/掩膜对。检查文件命名是否同名、扩展名是否在 {self.IMG_EXTS} / {self.MSK_EXTS} 中。"
            )
        if miss:
            print(f"[警告] 有 {len(miss)} 张影像未找到同名掩膜，例如: {miss[:5]} ...")

    def __len__(self):
        return len(self.pairs)

    # ---- 简单增强：水平/垂直翻转 + 旋转90的倍数（可按需扩展）----
    def _augment(self, img, msk):
        # 随机翻转
        if random.random() < 0.5:
            img = cv2.flip(img, 1)
            msk = cv2.flip(msk, 1)
        if random.random() < 0.5:
            img = cv2.flip(img, 0)
            msk = cv2.flip(msk, 0)
        # 随机旋转 0/90/180/270
        k = random.randint(0, 3)
        if k:
            img = np.rot90(img, k).copy()
            msk = np.rot90(msk, k).copy()
        return img, msk

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]

        # 读图（BGR）
        img = imread_any(img_path, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"影像读取失败：{img_path}")

        # 读掩膜（单通道或多通道皆可）
        msk = imread_any(mask_path, cv2.IMREAD_UNCHANGED)
        if msk is None:
            raise ValueError(f"掩膜读取失败：{mask_path}")

        # 如果掩膜是三通道，取任意一个通道
        if msk.ndim == 3:
            msk = msk[:, :, 0]

        # 二值化（>127 为前景 = 1）
        msk = (msk > 127).astype(np.uint8)

        # 可选数据增强（对图像与掩膜同步）
        if self.augment:
            img, msk = self._augment(img, msk)

        # 统一尺寸到 image_size
        img = cv2.resize(img, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        msk = cv2.resize(msk, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)

        # BGR -> RGB，归一化到 [0,1]，转为 (C,H,W)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))  # (3,H,W)

        # 掩膜 -> (1,H,W) float32 (0/1)
        msk = msk.astype(np.float32)[None, :, :]  # (1,H,W)

        # 转 torch tensor
        img = torch.from_numpy(img).float()
        msk = torch.from_numpy(msk).float()

        return img, msk
