# 水体识别分割 (U-Net++ 改进版)

本项目基于 **PyTorch** 实现改进的 U-Net++（带 SE 模块与 ResNet-50 编码器），支持 **多源遥感影像水体分割**（卫星、无人机、SAR 等），并提供 **训练 / 推理 / 评估** 全流程代码。

---

## 🚀 环境配置

推荐 Python 版本 **3.9+**，CUDA 用户需确保 GPU 驱动支持。

### 1. 创建虚拟环境
```bash
python -m venv venv
```

### 2. 激活环境

Windows PowerShell:
```bash
venv\Scripts\activate
```

### 3. 安装依赖
项目已经提供 requirements.txt，可直接安装：
```
python -m pip install --upgrade pip
pip install -r requirements.txt
```
主要依赖：

torch, torchvision

opencv-python

numpy

matplotlib

tqdm

rasterio, fiona （处理遥感数据时可选）

📂 数据准备

数据集目录结构示例（以 GLH-Water 为例）：
```
dataset_root/
  ├─ train/
  │   ├─ img/
  │   │    01.jpg
  │   │    02.jpg
  │   │    ...
  │   └─ label/
  │        01.png
  │        02.png
  │        ...
  └─ test/
      ├─ img/
      └─ label/
```
要求：

img/ 存放原始影像（支持 .jpg/.png/.tif 等）。

label/ 存放同名掩膜（黑白二值，支持 .png/.jpg/.tif 等）。

文件名需一致，例如：110.jpg ↔ 110.png。



## 🏋️‍♂️ 模型训练

编辑 train.py 配置区，指定训练数据路径和参数

```python 
img_dir = r"C:\path\to\dataset\train\img"
msk_dir = r"C:\path\to\dataset\train\label"

batch_size = 4
num_epochs = 50
ckpt_load = r"checkpoints\unetpp_res50_se.pth"       # 初始权重（可留空）
ckpt_save = r"checkpoints\unetpp_res50_se_finetune.pth"

```
### 运行训练：
python train.py<br><br>
输出：

- checkpoints/ ：保存的模型权重（自动保存验证 IoU 最优模型，支持中断保存 _interrupt.pth）。

- logs/ ：训练曲线 metrics.png 和指标表 metrics.csv。
<br><br>




## 🔍 模型推理与评估

编辑 infer.py 配置区，指定测试数据路径和权重：
```commandline
ckpt = r"checkpoints\unetpp_res50_se_finetune.pth"
test_path = r"C:\path\to\dataset\test"
```
### 运行推理：
python infer.py<br>


### 功能：

如果 test_path 指向 文件夹：

- 若存在 img/ 与 label/ 子目录 → 自动批量推理并评估。

- 否则将文件夹内所有图片当作测试集。

如果 test_path 指向 单张图片：

- 预测结果会保存在 <name>_output/ 文件夹中。

- 若存在 label/ 文件夹并包含同名掩膜 → 自动评估。


## 📑 文件说明
```commandline
waterseg_UNET_PP/
  ├─ object_recognition/
  │   └─ waterseg/
  │       ├─ models/
  │       │   └─ unetpp_se.py      # 模型定义（U-Net++ + ResNet50 + SE）
  │       ├─ dataset.py            # 数据加载 & 增强（自动匹配 img/label）
  │       ├─ losses.py             # 损失函数（BCE + Dice）
  │       ├─ utils.py              # 工具函数（IoU 计算、保存模型等）
  │       ├─ train.py              # 训练脚本（带日志、早停、快照）
  │       └─ infer.py              # 推理 + 评估脚本
  ├─ checkpoints/                  # 模型权重保存目录
  └─ logs/                         # 日志与训练曲线
```


## 📊 指标定义

IoU：交并比 = TP / (TP + FP + FN)

Precision：查准率 = TP / (TP + FP)

Recall：查全率 = TP / (TP + FN)

F1 Score：调和平均 = 2PR / (P + R)


## ⚡ 常见问题

训练时 DataLoader 报错
→ 设置 num_workers=0，确认路径是否有中文/空格。

显存不足
→ 将 batch_size 减小为 2 或 1，或将 image_size 调小。

继续训练
→ 在 train.py 中设置 ckpt_load 为已有模型路径。

## ✨ TODO

 增加多尺度预测。

 增加数据增强策略（随机裁剪、颜色扰动）。

 导出 ONNX / TorchScript 以部署。
 
## 🙌 致谢

数据集来源：GLH-Water, LandCover.ai, Kaggle

模型参考：U-Net++、ResNet、Squeeze-and-Excitation