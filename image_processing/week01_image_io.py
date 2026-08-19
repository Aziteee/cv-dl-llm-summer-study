# -*- coding: utf-8 -*-
"""
第1周作业：图片的读取、灰度化、HSV转换、缩放和统计
这次主要练习OpenCV的读写，顺便把每张图的基本信息
（尺寸、通道数、像素范围、均值）统计出来存成csv。

运行：python image_processing/week01_image_io.py
（要在仓库根目录下运行，路径都是写死的）
"""

# import matplotlib.pyplot as plt
# 用plt显示的话窗口一闪就没了，还是直接保存成图片方便

import os
import csv

import cv2
import numpy as np


def make_demo_images():
    # 网上的素材还没找好，先自己画三张图练习
    # 反正都是自己画的，方便对照像素值看结果
    h, w = 240, 320

    # 图1：渐变图，横着竖着都在变，方便看像素值
    gradient = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            gradient[y, x, 0] = x * 255 // w   # B通道从左到右变亮
            gradient[y, x, 1] = y * 255 // h   # G通道从上到下变亮
            gradient[y, x, 2] = 128            # R通道先固定一个值

    # 图2：画点图形，看看不同通道下它们的区别
    shapes = np.full((h, w, 3), 40, dtype=np.uint8)
    cv2.rectangle(shapes, (24, 28), (142, 190), (240, 180, 40), -1)
    cv2.circle(shapes, (230, 92), 52, (70, 70, 220), -1)
    cv2.line(shapes, (22, 218), (295, 205), (110, 220, 70), 8)
    cv2.putText(shapes, "CV", (126, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)

    # 图3：四个纯色块，用来对比BGR和HSV
    blocks = np.zeros((h, w, 3), dtype=np.uint8)
    colors = [(30, 30, 220), (40, 190, 40), (220, 80, 40), (220, 220, 220)]
    for i in range(4):
        row = i // 2
        col = i % 2
        blocks[row * h // 2:(row + 1) * h // 2, col * w // 2:(col + 1) * w // 2] = colors[i]

    demo_images = {"gradient.png": gradient, "shapes.png": shapes, "color_blocks.png": blocks}
    for name, img in demo_images.items():
        path = os.path.join(input_dir, name)
        if not os.path.exists(path):
            cv2.imwrite(path, img)
            print("生成测试图：" + path)


def add_label(img, text):
    # 在图片顶部加一行黑色的说明文字，拼图的时候好区分
    res = img.copy()
    cv2.rectangle(res, (0, 0), (res.shape[1], 28), (20, 20, 20), -1)
    cv2.putText(res, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1)
    return res


def make_overview(ori, gray, hsv_show, resized):
    # 四张图缩放到同样大小再拼成2x2，一眼看完全部结果
    ori = cv2.resize(ori, (320, 240))
    gray = cv2.resize(gray, (320, 240))
    gray = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)  # 灰度图只有一个通道，要转成3通道才能拼接
    hsv_show = cv2.resize(hsv_show, (320, 240))
    resized = cv2.resize(resized, (320, 240))

    up = cv2.hconcat([add_label(ori, "原图 BGR"), add_label(gray, "灰度图")])
    down = cv2.hconcat([add_label(hsv_show, "HSV可视化"), add_label(resized, "缩放图")])
    return cv2.vconcat([up, down])


def process_one(img_path, out_dir):
    name = os.path.basename(img_path)
    print("处理：" + name)

    img = cv2.imread(img_path)
    if img is None:
        print("  读不出来这张图，跳过")
        return None

    # 转灰度图
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 转HSV，h通道的值范围是0-179，直接显示会太暗
    # 先乘个系数变到0-255，再用颜色映射显示出来
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h_channel = hsv[:, :, 0].astype(np.float32) * 255.0 / 179.0
    hsv_show = cv2.applyColorMap(np.uint8(h_channel), cv2.COLORMAP_HSV)

    # 缩放成原来的一半
    h1, w1 = img.shape[:2]
    resized = cv2.resize(img, (w1 // 2, h1 // 2))

    # 保存结果
    stem = name.split(".")[0]
    cv2.imwrite(os.path.join(out_dir, stem + "_gray.png"), gray)
    cv2.imwrite(os.path.join(out_dir, stem + "_hsv.png"), hsv_show)
    np.save(os.path.join(out_dir, stem + "_hsv.npy"), hsv)  # 原始的HSV数据也存一份，后面做颜色分割用
    cv2.imwrite(os.path.join(out_dir, stem + "_resized.png"), resized)
    cv2.imwrite(os.path.join(out_dir, stem + "_overview.png"), make_overview(img, gray, hsv_show, resized))

    # 统计一下基本信息
    h, w = img.shape[:2]
    ch = img.shape[2] if len(img.shape) == 3 else 1
    row = [name, w, h, ch, str(img.dtype), int(img.min()), int(img.max()),
           round(float(img.mean()), 3), int(gray.min()), int(gray.max()),
           int(hsv.min()), int(hsv.max())]
    return row


# ================= 主程序 =================
input_dir = "image_processing/data/week01_inputs"
out_dir = "results/week01"

if not os.path.exists(input_dir):
    os.makedirs(input_dir)
if not os.path.exists(out_dir):
    os.makedirs(out_dir)

# 支持这些格式的图片
exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

# 如果文件夹里图片不够3张，就自动生成三张测试图
image_paths = [os.path.join(input_dir, f) for f in os.listdir(input_dir)
               if f.lower().endswith(exts)]
if len(image_paths) < 3:
    make_demo_images()
    image_paths = [os.path.join(input_dir, f) for f in os.listdir(input_dir)
                   if f.lower().endswith(exts)]
if len(image_paths) < 3:
    print("输入目录里的图片不够，至少要3张，请把图片放到 " + input_dir)
    exit(1)

rows = []
for p in image_paths:
    r = process_one(p, out_dir)
    if r is not None:
        rows.append(r)

# 统计信息写到csv
csv_path = os.path.join(out_dir, "summary.csv")
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["file", "width", "height", "channels", "dtype",
                     "min", "max", "mean", "gray_min", "gray_max", "hsv_min", "hsv_max"])
    for r in rows:
        writer.writerow(r)

print("完成，共处理", len(rows), "张图片")
for r in rows:
    print("  " + r[0] + "：" + str(r[1]) + "x" + str(r[2]) + "，通道数" + str(r[3])
          + "，像素范围[" + str(r[5]) + ", " + str(r[6]) + "]，均值" + str(r[7]))
print("结果目录：", out_dir)
print("统计表：", csv_path)
