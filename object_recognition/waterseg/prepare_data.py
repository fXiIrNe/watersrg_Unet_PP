# prepare_data_v2.py
from pathlib import Path
import os, glob, sys, traceback
import numpy as np
from PIL import Image
import rasterio
from rasterio.features import rasterize
import fiona

# ===【必改】你的 Kaggle 数据解压目录（里面有 poland_*_rgb_nir.tif / *.geojson）===
# 建议写绝对路径，Windows 路径用 r"..." 或双反斜杠
SRC_DIR =r"D:\XIN\华师\学习与学校活动\大二上\学长项目\Unet++\训练数据\kaggle\archive\water-body-segmentation-from-satellite-images"

# === 输出目录（和你原训练脚本一致）===
OUT_IMG_DIR = "data/images"
OUT_MSK_DIR = "data/masks"

# === 切片参数 ===
TILE   = 512
STRIDE = 512   # 想要重叠可改 256

# === 是否过滤“几乎全背景”的小块（新手建议先关掉，确保一定有输出）===
FILTER_EMPTY = False
MIN_WATER_PIXELS = 50

def log(s):
    print(s, flush=True)

def stretch_to_uint8(x):
    x = x.astype(np.float32)
    lo, hi = np.percentile(x, 2), np.percentile(x, 98)
    if hi - lo < 1e-6:
        # 通道几乎是常数，直接归一到 0
        return np.zeros_like(x, dtype=np.uint8)
    x = np.clip((x - lo) / (hi - lo), 0, 1)
    return (x * 255).astype(np.uint8)

def make_dirs():
    Path(OUT_IMG_DIR).mkdir(parents=True, exist_ok=True)
    Path(OUT_MSK_DIR).mkdir(parents=True, exist_ok=True)

def find_pairs(src_dir):
    rgbnirs = sorted(glob.glob(os.path.join(src_dir, "*_rgb_nir.tif")))
    pairs = []
    for p in rgbnirs:
        stem = os.path.basename(p).replace("_rgb_nir.tif", "")
        gj = os.path.join(src_dir, f"{stem}_json.geojson")
        if os.path.exists(gj):
            pairs.append((p, gj, stem))
        else:
            log(f"[跳过] 未找到标注文件：{gj}")
    return pairs

def process_one(rgbnir_path, geojson_path, prefix):
    log(f"→ 打开影像：{rgbnir_path}")
    with rasterio.open(rgbnir_path) as src:
        arr = src.read()              # (C,H,W)，通常 C=4 (RGB+NIR)
        transform = src.transform
        H, W = src.height, src.width
        log(f"  影像尺寸：C={arr.shape[0]}, H={H}, W={W}")

    log(f"→ 打开标注：{geojson_path}")
    with fiona.open(geojson_path, 'r') as shp:
        geoms = [feat["geometry"] for feat in shp]
        log(f"  多边形数量：{len(geoms)}")

    log("→ 栅格化为二值掩膜（1=水体, 0=背景）")
    mask = rasterize(
        geoms,
        out_shape=(H, W),
        transform=transform,
        fill=0, default_value=1,
        dtype=np.uint8
    )

    # 仅用 RGB 三通道入门
    if arr.shape[0] < 3:
        raise RuntimeError("读取到的通道数 < 3，检查 *_rgb_nir.tif 是否正确")
    rgb = arr[0:3]  # (3,H,W)
    rgb_u8 = np.stack([stretch_to_uint8(rgb[i]) for i in range(3)], axis=0)  # (3,H,W)
    rgb_u8 = np.transpose(rgb_u8, (1,2,0))  # (H,W,3)

    log("→ 开始切片保存")
    saved = 0
    idx = 0
    for y in range(0, H - TILE + 1, STRIDE):
        for x in range(0, W - TILE + 1, STRIDE):
            img_tile = rgb_u8[y:y+TILE, x:x+TILE, :]
            msk_tile = mask[y:y+TILE, x:x+TILE]

            if FILTER_EMPTY and msk_tile.sum() < MIN_WATER_PIXELS:
                idx += 1
                continue

            Image.fromarray(img_tile).save(os.path.join(OUT_IMG_DIR, f"{prefix}_{idx}.png"))
            Image.fromarray(msk_tile * 255).save(os.path.join(OUT_MSK_DIR, f"{prefix}_{idx}.png"))
            saved += 1
            idx += 1

    log(f"→ 完成：{prefix} | 切片总数={idx}，保存数量={saved}（FILTER_EMPTY={FILTER_EMPTY}）")
    if saved == 0:
        log("  [提示] 没有保存任何切片：可能是影像尺寸小于 TILE，或 FILTER_EMPTY 过滤掉了全部小块。")

def main():
    log("=== 准备数据（Kaggle GeoTIFF + GeoJSON → PNG tiles）===")
    src_dir = Path(SRC_DIR).resolve()
    log(f"SRC_DIR = {src_dir}")
    if not src_dir.exists():
        log("[错误] SRC_DIR 路径不存在，请修改脚本顶部的 SRC_DIR"); sys.exit(1)

    make_dirs()
    pairs = find_pairs(str(src_dir))
    log(f"在 {src_dir} 里找到 {len(pairs)} 组 (tif + geojson)")
    for p, gj, stem in pairs[:5]:
        log(f"  示例：{Path(p).name}  <->  {Path(gj).name}")
    if len(pairs) == 0:
        log("[错误] 没有匹配到任何 *_rgb_nir.tif + *_json.geojson，请检查文件名或路径"); sys.exit(1)

    for p, gj, stem in pairs:
        try:
            process_one(p, gj, prefix=stem)
        except Exception as e:
            log(f"[失败] {stem}: {e}")
            traceback.print_exc()

    log("=== 全部完成。请查看 data/images 与 data/masks 目录 ===")

if __name__ == "__main__":
    main()
