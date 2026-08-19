# -*- coding: utf-8 -*-
"""
第3周作业：深度学习训练流程入门
照着《动手学深度学习》第3章做的：
1. 先简单玩一下张量（创建、形状、广播、自动求梯度）
2. 线性回归从零实现：自己造数据、自己写随机梯度下降
3. 改学习率和batch size，对比loss下降速度

运行：python deep_learning/week03_dl_basics.py
（要在仓库根目录下运行，路径都是写死的）
"""

import os
import csv
import time

import torch
import matplotlib
matplotlib.use("Agg")  # 不弹窗口，直接保存图片
import matplotlib.pyplot as plt

# 让图里的中文能正常显示（Windows下的黑体）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def tensor_warmup():
    # 张量就是多维数组，后面所有数据都用它表示
    x = torch.arange(12)
    print("创建张量：", x)
    print("形状：", x.shape, "，元素个数：", x.numel())
    a = torch.tensor([1.0, 2.0])
    b = torch.tensor([3.0, 4.0])
    print("加法：", a + b)
    c = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    print("矩阵乘法：\n", c @ c)
    # 自动求梯度：y = 2w^2，w=3 时导数应该是 12
    w = torch.tensor(3.0, requires_grad=True)
    y = w * w * 2
    y.backward()
    print("y=2w^2 在 w=3 处的梯度：", w.grad.item())


# ========== 线性回归从零实现（d2l 3.2） ==========

def synthetic_data(w, b, num_examples):
    # 生成数据集：y = Xw + b + 噪声，噪声模拟真实数据里的误差
    X = torch.normal(0, 1, (num_examples, len(w)))
    y = torch.matmul(X, w) + b
    y += torch.normal(0, 0.01, y.shape)
    return X, y.reshape((-1, 1))


def data_iter(batch_size, features, labels):
    # 打乱数据，一次取batch_size个样本，供一个batch的训练用
    num_examples = len(features)
    indices = torch.randperm(num_examples)
    for i in range(0, num_examples, batch_size):
        batch_indices = indices[i: min(i + batch_size, num_examples)]
        yield features[batch_indices], labels[batch_indices]


def linreg(X, w, b):
    # 线性回归模型：y = Xw + b
    return torch.matmul(X, w) + b


def squared_loss(y_hat, y):
    # 平方损失，除以2是为了求导后好算（书本上也是这样写的）
    return (y_hat - y.reshape(y_hat.shape)) ** 2 / 2


def sgd(params, lr, batch_size):
    # 随机梯度下降：参数 = 参数 - 学习率 * 梯度 / batch大小
    # 除batch_size是因为我们用的是小批量损失的平均梯度
    with torch.no_grad():
        for param in params:
            param -= lr * param.grad / batch_size
            param.grad.zero_()


def train_linear_regression(lr, batch_size, num_epochs=30, seed=42):
    # 完整跑一遍训练流程，返回每个epoch的平均loss
    # 每次固定随机种子，保证不同参数组合的起点一样，方便对比
    torch.manual_seed(seed)
    true_w = torch.tensor([2.0, -3.4])
    true_b = 4.2
    features, labels = synthetic_data(true_w, true_b, 1000)

    w = torch.normal(0, 0.01, size=(2, 1), requires_grad=True)
    b = torch.zeros(1, requires_grad=True)

    epoch_losses = []
    for epoch in range(num_epochs):
        for X, y in data_iter(batch_size, features, labels):
            l = squared_loss(linreg(X, w, b), y)
            l.sum().backward()      # 反向传播，自动算梯度
            sgd([w, b], lr, batch_size)  # 更新参数
        with torch.no_grad():
            train_l = squared_loss(linreg(features, w, b), labels)
            epoch_losses.append(float(train_l.mean()))
    return epoch_losses, w, b, true_w, true_b


# ================= 主程序 =================
out_dir = "results/week03"
if not os.path.exists(out_dir):
    os.makedirs(out_dir)

# ---------- 1. 张量热身 ----------
print("========== 1. 张量热身 ==========")
tensor_warmup()
print()

# ---------- 2. 线性回归从零实现 ----------
print("========== 2. 线性回归从零实现 ==========")
t0 = time.time()
losses, w, b, true_w, true_b = train_linear_regression(lr=0.03, batch_size=10, num_epochs=10)
print("训练耗时：%.2f 秒" % (time.time() - t0))
print("学到的 w：", w.reshape(-1).detach().numpy(), " 真实 w：", true_w.numpy())
print("学到的 b：%.4f  真实 b：%.4f" % (b.item(), true_b))

# 画loss下降曲线
plt.figure(figsize=(6, 4))
plt.plot(range(1, len(losses) + 1), losses, marker="o")
plt.xlabel("epoch")
plt.ylabel("loss")
plt.title("线性回归训练loss曲线（lr=0.03, batch_size=10）")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "linear_regression_loss.png"), dpi=150)
plt.close()
print("loss曲线已保存：", os.path.join(out_dir, "linear_regression_loss.png"))
print()

# ---------- 3. 学习率和batch size对比 ----------
print("========== 3. 学习率和batch size对比 ==========")
configs = [
    ("lr=0.01, bs=8", 0.01, 8),
    ("lr=0.03, bs=8", 0.03, 8),
    ("lr=0.01, bs=64", 0.01, 64),
    ("lr=2.00, bs=8", 2.00, 8),   # 学习率故意调很大，看会不会发散
]
num_epochs = 30
all_curves = {}
rows = []
for name, lr, bs in configs:
    print("训练：" + name)
    curves, _, _, _, _ = train_linear_regression(lr, bs, num_epochs=num_epochs)
    all_curves[name] = curves
    rows.append([name, lr, bs, round(curves[-1], 4)])

# 画对比图
plt.figure(figsize=(8, 5))
for name, curves in all_curves.items():
    plt.plot(range(1, num_epochs + 1), curves, label=name, linewidth=1.5)
plt.xlabel("epoch")
plt.ylabel("loss")
plt.title("不同学习率和batch size的loss下降对比")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "lr_batch_compare.png"), dpi=150)
plt.close()

# 结果写csv：每组的最终loss + 每轮loss明细
summary_path = os.path.join(out_dir, "lr_batch_compare.csv")
with open(summary_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["config", "lr", "batch_size", "final_loss"])
    for r in rows:
        writer.writerow(r)
    writer.writerow([])
    writer.writerow(["epoch"] + list(all_curves.keys()))
    for e in range(num_epochs):
        writer.writerow([e + 1] + [round(c[e], 4) for c in all_curves.values()])

print("对比图已保存：", os.path.join(out_dir, "lr_batch_compare.png"))
print("对比表已保存：", summary_path)
for r in rows:
    print("  %s -> 最终loss %.4f" % (r[0], r[3]))
