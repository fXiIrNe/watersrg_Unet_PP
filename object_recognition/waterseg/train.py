# 本文件用于训练模型（改进版，支持进度条/中断保存）
# train.py
import os
import csv
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, random_split
from torch import optim
from tqdm import tqdm   # 新增

from models.unetpp_se import UNetPP_Res50_SE
from dataset import WaterSegDataset
from losses import BCEDiceLoss
from utils import iou_score, save_ckpt


def main():
    # ========= 可调参数 =========
    img_dir = r'C:\Users\fireXIN\Desktop\GLH-water\train\img'
    msk_dir = r'C:\Users\fireXIN\Desktop\GLH-water\train\label'

    image_size = 512
    batch_size = 4
    lr = 1e-4
    num_epochs = 50
    num_workers = 2
    val_ratio = 0.2
    seed = 42

    ckpt_load = r'checkpoints\unetpp_res50_se.pth'
    ckpt_save = r'checkpoints\unetpp_res50_se_finetune.pth'

    pos_weight_value = 3.0
    early_stop_patience = 10
    # ===========================

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device)

    # -------- 数据集 --------
    full_set = WaterSegDataset(img_dir, msk_dir, image_size=image_size, augment=True)
    val_len = max(1, int(len(full_set) * val_ratio))
    train_len = len(full_set) - val_len
    g = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(full_set, [train_len, val_len], generator=g)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin)
    val_loader   = DataLoader(val_set,   batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=pin)

    # -------- 模型与损失 --------
    model = UNetPP_Res50_SE(num_classes=1, in_channels=3).to(device)
    if ckpt_load and os.path.exists(ckpt_load):
        model.load_state_dict(torch.load(ckpt_load, map_location=device))
        print("已加载预训练权重：", ckpt_load)

    pos_w = torch.tensor([float(pos_weight_value)]).to(device) if pos_weight_value else None
    criterion = BCEDiceLoss(pos_weight=pos_w, dice_weight=1.0, bce_weight=1.0)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    history = {"epoch": [], "train_loss": [], "train_iou": [], "val_loss": [], "val_iou": []}
    best_iou, best_epoch, bad_epochs = 0.0, 0, 0
    best_path = ckpt_save

    # ========= 训练循环 =========
    try:
        for epoch in range(1, num_epochs + 1):
            # ---- 训练 ----
            model.train()
            tr_loss, tr_iou, n = 0.0, 0.0, 0

            for imgs, masks in tqdm(train_loader, desc=f"Train {epoch:02d}"):
                imgs = imgs.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)

                optimizer.zero_grad()
                logits = model(imgs)
                loss = criterion(logits, masks)
                loss.backward()
                optimizer.step()

                tr_loss += loss.item() * imgs.size(0)
                tr_iou  += iou_score(logits.detach(), masks)
                n += imgs.size(0)

            tr_loss /= max(1, n)
            tr_iou  /= max(1, len(train_loader))

            # ---- 验证 ----
            model.eval()
            va_loss, va_iou, n2 = 0.0, 0.0, 0
            with torch.no_grad():
                for imgs, masks in tqdm(val_loader, desc=f"Val   {epoch:02d}"):
                    imgs = imgs.to(device, non_blocking=True)
                    masks = masks.to(device, non_blocking=True)
                    logits = model(imgs)
                    loss = criterion(logits, masks)
                    va_loss += loss.item() * imgs.size(0)
                    va_iou  += iou_score(logits, masks)
                    n2 += imgs.size(0)

            va_loss /= max(1, n2)
            va_iou  /= max(1, len(val_loader))
            scheduler.step()

            print(f"[Epoch {epoch:02d}] train_loss={tr_loss:.4f} train_iou={tr_iou:.4f} | "
                  f"val_loss={va_loss:.4f} val_iou={va_iou:.4f}")

            # 记录
            history["epoch"].append(epoch)
            history["train_loss"].append(tr_loss)
            history["train_iou"].append(tr_iou)
            history["val_loss"].append(va_loss)
            history["val_iou"].append(va_iou)

            # 保存最优
            if va_iou > best_iou:
                best_iou, best_epoch, bad_epochs = va_iou, epoch, 0
                save_ckpt(model, ckpt_save)
                best_path = ckpt_save
                print(f"  >> 保存最佳模型到: {ckpt_save}")
            else:
                bad_epochs += 1

            # 早停
            if early_stop_patience and bad_epochs >= early_stop_patience:
                print(f"早停：验证 IoU 已 {bad_epochs} 个 epoch 未提升。")
                break

    except KeyboardInterrupt:
        snap_path = ckpt_save.replace(".pth", "_interrupt.pth")
        save_ckpt(model, snap_path)
        print(f"\n[中断] 已保存中断快照: {snap_path}")

    print(f"训练结束。最佳验证 IoU: {best_iou:.4f}（epoch {best_epoch}），最优权重: {best_path}")

    # ========= 保存曲线与 CSV =========
    os.makedirs("logs", exist_ok=True)
    csv_path = os.path.join("logs", "metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "train_iou", "val_loss", "val_iou"])
        for i in range(len(history["epoch"])):
            w.writerow([
                history["epoch"][i],
                f"{history['train_loss'][i]:.6f}",
                f"{history['train_iou'][i]:.6f}",
                f"{history['val_loss'][i]:.6f}",
                f"{history['val_iou'][i]:.6f}",
            ])
    print("已保存训练指标CSV：", csv_path)

    # 画图
    png_path = os.path.join("logs", "metrics.png")
    plt.figure(figsize=(10, 5))
    ax = plt.gca()
    ax2 = ax.twinx()

    ax.plot(history["epoch"], history["train_loss"], label="train_loss")
    ax.plot(history["epoch"], history["val_loss"],   label="val_loss")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")

    ax2.plot(history["epoch"], history["train_iou"],  label="train_iou", color="tab:green")
    ax2.plot(history["epoch"], history["val_iou"],    label="val_iou",   color="tab:red")
    ax2.set_ylabel("IoU")

    lines = ax.get_lines() + ax2.get_lines()
    labels = [l.get_label() for l in lines]
    plt.legend(lines, labels, loc="center right")
    plt.tight_layout(); plt.savefig(png_path, dpi=150); plt.close()
    print("已保存训练曲线：", png_path)


if __name__ == "__main__":
    main()
