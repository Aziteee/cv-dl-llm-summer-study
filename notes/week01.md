# 第 1 周学习笔记：Python 与图像基础

## 本周目标

- 用 NumPy 理解图像本质上是一个数组（灰度图为 `H x W`，彩色图通常为 `H x W x 3`）。
- 用 OpenCV 完成图像读取、显示前的颜色转换、保存和缩放。
- 区分 OpenCV 的 BGR 顺序、常见资料中的 RGB 顺序，以及 HSV 的色调/饱和度/明度表示。
- 能从图像数组中读取尺寸、通道数、数据类型和像素值范围。

## 代码实践

运行：

```powershell
conda run -n torch python image_processing/week01_image_io.py
```

脚本默认生成 `image_processing/data/week01_inputs/` 下的三张可复现示例图：

- `gradient.png`：连续渐变，观察像素值和缩放效果。
- `shapes.png`：几何形状和文字，观察不同颜色通道。
- `color_blocks.png`：四个纯色块，对比 BGR、RGB 和 HSV。

每张图会生成：灰度图、色调通道伪彩色 HSV 可视化图、原始 HSV 数组（`.npy`）、缩放图和四联预览图。`results/week01/summary.csv` 记录统计信息。

## 核心概念

### 像素、分辨率与通道

像素是图像的最小采样单元。图像尺寸写作宽 `W`、高 `H` 时，OpenCV 数组的形状通常是 `(H, W, C)`，因此访问坐标时先写行（`y`）再写列（`x`）。8 位图像的单通道像素通常在 `[0, 255]`，`0` 表示黑，`255` 表示白。

### 灰度图

灰度图只有一个强度通道，形状从 `(H, W, 3)` 变为 `(H, W)`。OpenCV 的 `cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)` 会按感知亮度加权合并三个颜色通道，而不是简单取平均。

### RGB 与 BGR

OpenCV 默认以 BGR 读取和保存彩色图；Matplotlib 默认按 RGB 解释数组。直接把 OpenCV 数组交给 Matplotlib 显示，红蓝通道会互换，常见修复方式是 `cv2.cvtColor(image, cv2.COLOR_BGR2RGB)`。

### HSV

HSV 将颜色拆成 Hue（色调）、Saturation（饱和度）和 Value（明度），对按颜色筛选目标通常比直接使用 BGR 更直观。OpenCV 的 8 位 HSV 中，Hue 范围为 `[0, 179]`，Saturation 和 Value 范围为 `[0, 255]`。脚本同时保存 HSV 原数组和可查看的 HSV 预览图。

### 缩放

缩小图像会减少空间采样点。脚本使用 `INTER_AREA`，它适合缩小并能减轻混叠；放大或最近邻缩放的选择要根据任务决定。

## 本次结果与观察

- 三张输入图都被成功读取，输出包含尺寸、3 个颜色通道、`uint8` 类型和像素范围。
- 灰度图丢失颜色信息，但保留了主要亮度结构；纯色块会变成不同灰度值。
- HSV 预览用伪彩色突出色调通道，原始 `.npy` 文件则保留完整的 H/S/V 数值，适合作为后续颜色分割的基础。
- OpenCV 的坐标顺序是 `image[y, x]`，这是后续边缘检测、轮廓和 CNN 张量处理时需要持续注意的细节。

## 遇到的问题与解决

本机默认 Python 环境没有 OpenCV，因此使用已配置好的 `torch` conda 环境运行。依赖版本和运行命令记录在仓库根目录的 `README.md` 与 `requirements.txt` 中。

## 下周计划

学习亮度/对比度、直方图均衡、滤波、Sobel/Canny、腐蚀/膨胀、开闭运算和轮廓提取，并完成一个传统图像处理小实验。
