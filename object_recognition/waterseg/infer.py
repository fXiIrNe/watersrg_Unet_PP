# infer.py  —— 推理 + 评估（自动匹配标签，计算 IoU/Prec/Rec/F1）
import os
import glob
import cv2
import numpy as np
import torch
from typing import Tuple, Optional, List
from models.unetpp_se import UNetPP_Res50_SE

# -------- 稳健读图（支持中文/空格路径） --------
def imread_any(path, flags=cv2.IMREAD_COLOR):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, flags)

def imwrite_any(path, img, ext=".png"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imencode(ext, img)[1].tofile(path)

# -------- 预处理/后处理 --------
def load_image(path: str, size: int = 512) -> Tuple[np.ndarray, torch.Tensor]:
    img_bgr = imread_any(path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError(f"无法读取图片：{path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_res = cv2.resize(img_rgb, (size, size))
    x = (img_res.astype(np.float32) / 255.0).transpose(2, 0, 1)  # (3,H,W)
    return img_rgb, torch.from_numpy(x).unsqueeze(0)  # 原图RGB, 模型输入

def predict_one(model, img_tensor, device, thr=0.5):
    model.eval()
    with torch.no_grad():
        img_tensor = img_tensor.to(device)
        logits = model(img_tensor)
        prob = torch.sigmoid(logits)[0, 0].cpu().numpy()         # 0~1
        mask = (prob > thr).astype(np.uint8)                      # 0/1
    return prob, mask  # 注意：mask 为 0/1（非 0/255）

def binarize_mask(msk: np.ndarray) -> np.ndarray:
    """将任意读取到的标签图统一成 0/1 单通道"""
    if msk.ndim == 3:
        msk = msk[:, :, 0]
    return (msk > 127).astype(np.uint8)

def resize_like(src: np.ndarray, target_hw: Tuple[int, int], is_mask=False) -> np.ndarray:
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR
    return cv2.resize(src, (target_hw[1], target_hw[0]), interpolation=interp)

# -------- 指标计算 --------
def metrics_binary(pred01: np.ndarray, gt01: np.ndarray):
    """输入均为 0/1。返回 IoU, Prec, Rec, F1 及 TP/FP/FN/TN"""
    pred = pred01.astype(np.uint8)
    gt   = gt01.astype(np.uint8)
    tp = int(((pred == 1) & (gt == 1)).sum())
    fp = int(((pred == 1) & (gt == 0)).sum())
    fn = int(((pred == 0) & (gt == 1)).sum())
    tn = int(((pred == 0) & (gt == 0)).sum())
    iou = tp / (tp + fp + fn + 1e-7)
    prec = tp / (tp + fp + 1e-7)
    rec  = tp / (tp + fn + 1e-7)
    f1   = 2 * prec * rec / (prec + rec + 1e-7)
    return iou, prec, rec, f1, tp, fp, fn, tn

# -------- 保存可视化 --------
def save_result(orig_rgb, pred01_512, save_dir, base, gt01_orig: Optional[np.ndarray] = None):
    os.makedirs(save_dir, exist_ok=True)

    # 预测掩膜放回原图尺寸（0/1）
    pred01_orig = resize_like(pred01_512, orig_rgb.shape[:2], is_mask=True)

    # 叠加图（绿色表示预测为水体）
    overlay = orig_rgb.copy()
    mask_color = np.zeros_like(orig_rgb)
    mask_color[..., 1] = (pred01_orig * 255).astype(np.uint8)
    overlay = cv2.addWeighted(overlay, 0.7, mask_color, 0.3, 0)

    # 保存预测掩膜（0/255）与叠加图
    imwrite_any(os.path.join(save_dir, f"{base}_mask.png"), (pred01_orig * 255).astype(np.uint8))
    imwrite_any(os.path.join(save_dir, f"{base}_overlay.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    # 若有 GT：保存对齐后的 gt 与比较图
    if gt01_orig is not None:
        imwrite_any(os.path.join(save_dir, f"{base}_gt.png"), (gt01_orig * 255).astype(np.uint8))

        # 简易对比图：红(漏检 FN)、绿(正确 TP)、蓝(误检 FP)
        tp = (pred01_orig == 1) & (gt01_orig == 1)
        fp = (pred01_orig == 1) & (gt01_orig == 0)
        fn = (pred01_orig == 0) & (gt01_orig == 1)
        compare = np.zeros_like(orig_rgb)
        compare[..., 1][tp] = 255   # G
        compare[..., 2][fp] = 255   # R: BGR? 我们现在用 RGB 空间可直接按颜色赋值
        compare[..., 0][fn] = 255   # B （注意：这里是 RGB，B 通道在[...,0]）
        # 为了让底图也可见，叠加到原图上
        comp_overlay = cv2.addWeighted(orig_rgb, 0.6, compare, 0.4, 0)
        imwrite_any(os.path.join(save_dir, f"{base}_compare.png"), cv2.cvtColor(comp_overlay, cv2.COLOR_RGB2BGR))

# -------- 标签匹配 --------
MSK_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
def find_mask_for(img_path: str, label_dir: Optional[str]) -> Optional[str]:
    base = os.path.splitext(os.path.basename(img_path))[0]
    if label_dir is None:
        # 尝试在同级目录寻找
        d = os.path.dirname(img_path)
        for e in MSK_EXTS:
            p = os.path.join(d, base + e)
            if os.path.exists(p):
                return p
        return None
    else:
        for e in MSK_EXTS:
            p = os.path.join(label_dir, base + e)
            if os.path.exists(p):
                return p
        return None

def main():
    # ====== 配置区 ======
    ckpt = r"checkpoints\unetpp_res50_se_finetune.pth"   # 你最新训练的权重
    test_path = r"C:\Users\fireXIN\Desktop\GLH-water\test"  # 可以是根目录 / img 目录 / 单张图片
    img_size = 512
    thr = 0.5
    # ====================

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNetPP_Res50_SE(num_classes=1, in_channels=3).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    print("设备：", device)

    # -------- 准备待测图片列表与标签目录 --------
    label_dir = None
    files: List[str] = []

    if os.path.isdir(test_path):
        # 如果包含 img/ 与 label/ 子目录，优先采用
        cand_img_dir = os.path.join(test_path, "img")
        cand_lbl_dir = os.path.join(test_path, "label")
        if os.path.isdir(cand_img_dir) and os.path.isdir(cand_lbl_dir):
            label_dir = cand_lbl_dir
            for ext in ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff", "*.bmp"):
                files.extend(glob.glob(os.path.join(cand_img_dir, ext)))
        else:
            # 否则把该目录下所有图片都当作测试图
            for ext in ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff", "*.bmp"):
                files.extend(glob.glob(os.path.join(test_path, ext)))
        files = sorted(files)
        if not files:
            print("在该文件夹下未找到图片：", test_path)
            return
        print(f"共发现 {len(files)} 张图片，开始批量推理与评估…")
    else:
        # 单张图片
        if not os.path.exists(test_path):
            raise FileNotFoundError(f"找不到输入：{test_path}")
        files = [test_path]
        # 尝试推断标签目录
        par = os.path.dirname(test_path)
        if os.path.isdir(os.path.join(par, "label")):
            label_dir = os.path.join(par, "label")

    # -------- 批量推理 + 评估 --------
    has_any_gt = False
    metrics_rows = [ ["name","IoU","Precision","Recall","F1","TP","FP","FN","TN"] ]
    iou_list, prec_list, rec_list, f1_list = [], [], [], []

    for idx, fp in enumerate(files, 1):
        base = os.path.splitext(os.path.basename(fp))[0]
        save_dir = os.path.join(os.path.dirname(fp), f"{base}_output")

        try:
            # 预测
            orig, xin = load_image(fp, size=img_size)
            _, pred01_512 = predict_one(model, xin, device, thr=thr)

            # 若存在同名 GT，则评估
            gt_path = find_mask_for(fp, label_dir)
            if gt_path is not None:
                gt = imread_any(gt_path, cv2.IMREAD_UNCHANGED)
                if gt is None:
                    raise ValueError(f"无法读取标签：{gt_path}")
                gt01 = binarize_mask(gt)
                # 将 GT 对齐原图尺寸（与保存/可视化一致）
                gt01_orig = resize_like(gt01, orig.shape[:2], is_mask=True)

                # 保存与评估
                save_result(orig, pred01_512, save_dir, base, gt01_orig)
                iou, prec, rec, f1, tp, fp_cnt, fn, tn = metrics_binary(
                    resize_like(pred01_512, orig.shape[:2], is_mask=True),
                    gt01_orig
                )
                has_any_gt = True
                metrics_rows.append([base, f"{iou:.4f}", f"{prec:.4f}", f"{rec:.4f}", f"{f1:.4f}", tp, fp_cnt, fn, tn])
                iou_list.append(iou); prec_list.append(prec); rec_list.append(rec); f1_list.append(f1)
            else:
                # 无 GT：只保存预测
                save_result(orig, pred01_512, save_dir, base, gt01_orig=None)
                metrics_rows.append([base, "", "", "", "", "", "", "", ""])

            print(f"[{idx}/{len(files)}] 已保存 -> {save_dir}")

        except Exception as e:
            print(f"[跳过] {fp} 出错：{e}")

    # -------- 汇总指标到 CSV --------
    # 如果是批量模式，CSV 写到根目录（test_path 若为单图，就写到该图所在目录）
    out_root = test_path if os.path.isdir(test_path) else os.path.dirname(test_path)
    csv_path = os.path.join(out_root, "metrics.csv")

    try:
        import csv
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            for row in metrics_rows:
                w.writerow(row)
        print("已保存指标表：", csv_path)
    except Exception as e:
        print("保存 CSV 失败：", e)

    # 打印平均指标
    if has_any_gt and len(iou_list) > 0:
        print("—— 评估（仅统计有标签的样本）——")
        print(f"Mean IoU = {np.mean(iou_list):.4f}")
        print(f"Mean Precision = {np.mean(prec_list):.4f}")
        print(f"Mean Recall = {np.mean(rec_list):.4f}")
        print(f"Mean F1 = {np.mean(f1_list):.4f}")
    else:
        print("未找到可用的标签文件，已仅保存预测结果。")

if __name__ == "__main__":
    main()
