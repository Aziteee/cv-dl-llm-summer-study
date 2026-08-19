# cv-dl-llm-summer-study

计算机视觉、深度学习与大模型入门学习记录。

## 当前进度

已完成第 1-4 周：

- **第 1 周**：Python 与图像基础。`image_processing/week01_image_io.py` 读取图片并输出灰度图、HSV 图、缩放图和统计信息。
- **第 2 周**：增强、边缘与传统图像处理实验。`image_processing/week02_cv_demo.py` 完成亮度/对比度、均衡化、滤波、Sobel/Canny、形态学和轮廓形状识别。
- **第 3 周**：深度学习训练流程。`deep_learning/week03_dl_basics.py` 包含张量热身、线性回归从零实现（手写 SGD），以及学习率/batch size 对比实验。
- **第 4 周**：MLP 与训练技巧。`deep_learning/week04_mlp_classification.py` 用 MLP 在 Fashion-MNIST 上分类，对比了 Dropout、权重衰减、学习率和网络深度。

## 环境与运行

使用 `torch` conda 环境（Python 3.11、PyTorch、OpenCV、NumPy、Matplotlib）：

```powershell
conda run -n torch python image_processing/week01_image_io.py

# 第二周：增强、边缘与形状识别
conda run -n torch python image_processing/week02_cv_demo.py

# 第三周：张量与线性回归训练流程（含学习率/batch对比）
conda run -n torch python deep_learning/week03_dl_basics.py

# 第四周：MLP 在 Fashion-MNIST 上分类（含参数对比）
conda run -n torch python deep_learning/week04_mlp_classification.py
```。

## 仓库结构

```text
docs/                 学习计划
notes/                周学习笔记（week01.md ~ week04.md）
image_processing/     图像处理代码与输入样例
deep_learning/        深度学习代码（第 3-7 周，逐步补充）
results/              运行产生的图像、训练曲线和统计表
```

## 阶段成果

- 第 1-2 周：图像读写、增强、边缘检测、形态学、形状识别小实验 → `notes/week02.md`
- 第 3 周：线性回归训练流程 + loss 曲线 + 学习率/batch 对比 → `notes/week03.md`
- 第 4 周：MLP 分类 Fashion-MNIST + 参数对比（准确率表格、验证曲线）→ `notes/week04.md`
