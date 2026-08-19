# -*- coding: utf-8 -*-
"""
第2周作业：图像增强、边缘检测、形态学，最后做一个形状识别小实验
对两张场景图（成功样例/失败样例）走一遍完整流程：
灰度 -> 对比度调整 -> 直方图均衡 -> 高斯滤波 -> Sobel -> Canny
-> 二值化 -> 形态学 -> 轮廓提取 -> 按顶点数和圆度分类
每一步的结果都保存成图片，方便回看是哪里出了问题。

运行：python image_processing/week02_cv_demo.py
"""

import os
import csv
import math

import cv2
import numpy as np


def draw_scene(kind):
    # 自己画的两张测试场景图
    # success：四个图形分得比较开；failure：图形粘在一起还有噪点
    h, w = 360, 480
    scene = np.full((h, w, 3), 45, dtype=np.uint8)
    # 背景加个从左到右的亮度渐变，模拟光照不均匀
    for x in range(w):
        scene[:, x] = np.uint8(45 + x * 28 // w)

    if kind == "success":
        triangle = np.array([[55, 210], [110, 72], [165, 210]], dtype=np.int32)
        cv2.fillPoly(scene, [triangle], (225, 225, 225))
        cv2.rectangle(scene, (220, 72), (340, 190), (190, 190, 190), -1)
        cv2.circle(scene, (115, 290), 46, (235, 235, 235), -1)
        pentagon = np.array([[275, 245], [315, 220], [357, 245], [342, 300], [290, 300]], dtype=np.int32)
        cv2.fillPoly(scene, [pentagon], (205, 205, 205))
    else:
        # 矩形和圆形故意粘在一起，还有一个干扰线，看看能不能识别对
        cv2.rectangle(scene, (65, 80), (215, 215), (215, 215, 215), -1)
        cv2.circle(scene, (215, 148), 70, (215, 215, 215), -1)
        triangle = np.array([[310, 250], [365, 175], [420, 250]], dtype=np.int32)
        cv2.fillPoly(scene, [triangle], (225, 225, 225))
        for center in [(35, 35), (450, 50), (440, 320), (24, 320)]:
            cv2.circle(scene, center, 4, (190, 190, 190), -1)
        cv2.line(scene, (280, 66), (430, 66), (125, 125, 125), 3)

    # 加点高斯噪声，不然处理流程太顺利了没意思
    # 固定随机种子，保证每次跑出来结果一样
    seed = 20260805 if kind == "success" else 20260806
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 2.5, (h, w)).astype(np.float32)
    scene = np.clip(scene.astype(np.float32) + noise[:, :, None], 0, 255).astype(np.uint8)
    return scene


def label_img(img, text):
    # 顶部加一行文字说明
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    res = img.copy()
    cv2.rectangle(res, (0, 0), (res.shape[1], 28), (18, 18, 18), -1)
    cv2.putText(res, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1)
    return res


def make_grid(stages):
    # 把每一步的中间结果拼成一张大图，3个一行
    cells = []
    for title, img in stages:
        img = cv2.resize(img, (320, 240))
        cells.append(label_img(img, title))
    while len(cells) % 3 != 0:
        cells.append(np.zeros_like(cells[0]))
    grid_rows = []
    for i in range(0, len(cells), 3):
        grid_rows.append(cv2.hconcat(cells[i:i + 3]))
    return cv2.vconcat(grid_rows)


def classify_contour(contour):
    # 用顶点数和圆度来判断形状
    # 圆度 = 4*pi*面积 / 周长^2，圆形的圆度最接近1
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    if perimeter == 0:
        return "unknown", 0
    approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
    vertices = len(approx)
    circularity = 4.0 * math.pi * area / (perimeter * perimeter)

    if vertices == 3:
        label = "triangle"
    elif vertices == 4:
        x, y, w, h = cv2.boundingRect(approx)
        # 宽高比在1附近才认为是矩形，不然就是一般四边形
        if 0.65 <= w / max(h, 1) <= 1.55:
            label = "rectangle"
        else:
            label = "quadrilateral"
    elif 5 <= vertices <= 7:
        label = "polygon_" + str(vertices)
    elif circularity >= 0.78:
        label = "circle"
    else:
        label = "unknown"
    return label, vertices


def find_shapes(mask, src):
    # 找轮廓，按面积从大到小排
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = list(contours)
    contours.sort(key=cv2.contourArea, reverse=True)

    annotated = src.copy()
    detections = []
    idx = 0
    for c in contours:
        area = cv2.contourArea(c)
        if area < 1000:  # 太小的都是噪声，过滤掉
            continue
        idx += 1
        perimeter = cv2.arcLength(c, True)
        label, vertices = classify_contour(c)
        x, y, w, h = cv2.boundingRect(c)

        cv2.drawContours(annotated, [c], -1, (30, 220, 80), 2)
        cv2.putText(annotated, label + " " + str(idx), (x, max(y - 8, 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 30, 230), 2)
        detections.append([idx, label, round(area, 2), round(perimeter, 2),
                           vertices, x, y, w, h])
    return annotated, detections


# ================= 主程序 =================
input_dir = "image_processing/data/week02_inputs"
out_dir = "results/week02"

if not os.path.exists(input_dir):
    os.makedirs(input_dir)
if not os.path.exists(out_dir):
    os.makedirs(out_dir)

all_rows = []
for kind in ["success", "failure"]:
    print("========= 处理场景：" + kind + " =========")
    scene_path = os.path.join(input_dir, kind + "_scene.png")
    if not os.path.exists(scene_path):
        cv2.imwrite(scene_path, draw_scene(kind))
        print("生成场景图：" + scene_path)

    src = cv2.imread(scene_path)

    # 1. 灰度化
    gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    # 2. 亮度/对比度调整，alpha拉大对比度，beta整体压暗一点
    contrast = cv2.convertScaleAbs(gray, alpha=1.45, beta=-35)
    # 3. 直方图均衡化，让亮的地方更亮暗的地方更暗（这里只是看看效果）
    equalized = cv2.equalizeHist(contrast)
    # 4. 高斯滤波去噪
    blur = cv2.GaussianBlur(contrast, (5, 5), 0)
    # 5. Sobel边缘（x和y方向的梯度合成）
    sobel_x = cv2.Sobel(blur, cv2.CV_32F, 1, 0)
    sobel_y = cv2.Sobel(blur, cv2.CV_32F, 0, 1)
    sobel = cv2.convertScaleAbs(cv2.magnitude(sobel_x, sobel_y))
    # 6. Canny边缘
    canny = cv2.Canny(blur, 55, 145)
    # 7. 二值化。固定阈值110，因为这个场景背景暗前景亮
    #    （试过Otsu，背景的光照渐变会被误判成前景，所以还是用固定阈值）
    _, thresh = cv2.threshold(blur, 110, 255, cv2.THRESH_BINARY)
    # 8. 形态学：先开运算去掉小白点，再闭运算把目标里的洞补上
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opened = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    morph = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=2)
    # 9. 轮廓提取 + 形状分类
    annotated, detections = find_shapes(morph, src)

    # 保存每一步的中间结果
    scene_out = os.path.join(out_dir, kind)
    if not os.path.exists(scene_out):
        os.makedirs(scene_out)
    cv2.imwrite(os.path.join(scene_out, "gray_result.png"), gray)
    cv2.imwrite(os.path.join(scene_out, "contrast_result.png"), contrast)
    cv2.imwrite(os.path.join(scene_out, "equalized_result.png"), equalized)
    cv2.imwrite(os.path.join(scene_out, "blur_result.png"), blur)
    cv2.imwrite(os.path.join(scene_out, "sobel_result.png"), sobel)
    cv2.imwrite(os.path.join(scene_out, "canny_result.png"), canny)
    cv2.imwrite(os.path.join(scene_out, "threshold_result.png"), thresh)
    cv2.imwrite(os.path.join(scene_out, "morphology_result.png"), morph)
    cv2.imwrite(os.path.join(scene_out, "detections_result.png"), annotated)
    # 拼一张总览图
    stages = [("灰度", gray), ("对比度", contrast), ("均衡化", equalized),
              ("高斯滤波", blur), ("Sobel", sobel), ("Canny", canny),
              ("二值化", thresh), ("形态学", morph), ("识别结果", annotated)]
    cv2.imwrite(os.path.join(scene_out, "pipeline_overview.png"), make_grid(stages))
    cv2.imwrite(os.path.join(scene_out, kind + "_detection.png"), annotated)

    # 打印检测结果
    for d in detections:
        print("  检测到：" + d[1] + "，面积=" + str(d[2]))
        all_rows.append([kind] + d)

# 检测结果写到csv
csv_path = os.path.join(out_dir, "detections.csv")
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["scene", "contour_id", "label", "area", "perimeter",
                     "vertices", "x", "y", "width", "height"])
    for r in all_rows:
        writer.writerow(r)

print("完成，检测结果：", csv_path)
