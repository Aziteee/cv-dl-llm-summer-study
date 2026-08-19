# -*- coding: utf-8 -*-
"""
第4周作业：MLP在Fashion-MNIST上做分类
照着《动手学深度学习》第4章做的：
1. 看一眼Fashion-MNIST数据集长什么样（顺便画9张样例）
2. 搭一个MLP（输入784 -> 隐藏层256 -> 输出10），加ReLU和Dropout
3. 对比几组参数：有没有Dropout、有没有权重衰减、学习率大小、网络层数
4. 画训练/验证曲线，把每组结果写进csv

运行：python deep_learning/week04_mlp_classification.py
（要在仓库根目录下运行，第一次跑会自动下载数据集到 deep_learning/data/）
"""

import os
import csv
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

DATA_DIR = "deep_learning/data"
OUT_DIR = "results/week04"

NUM_CLASSES = 10
CLASS_NAMES = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']


def load_data(batch_size=256, num_workers=0):
    # Fashion-MNIST是28x28的灰度图，先转成Tensor并归一化到0-1
    # 注意：这里只做归一化不做别的增强，第7周再学数据增强
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    train_set = torchvision.datasets.FashionMNIST(
        root=DATA_DIR, train=True, download=True, transform=transform)
    test_set = torchvision.datasets.FashionMNIST(
        root=DATA_DIR, train=False, download=True, transform=transform)
    # 从训练集里再切出10%当验证集，val集用来调超参数，test集最后才用
    n_val = int(len(train_set) * 0.1)
    train_set, val_set = torch.utils.data.random_split(
        train_set, [len(train_set) - n_val, n_val])
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader


class MLP(nn.Module):
    # 一层隐藏层的MLP，可以开关Dropout和权重衰减（权重衰减在优化器里设置）
    def __init__(self, hidden=256, dropout=0.0, num_layers=1):
        super().__init__()
        self.flatten = nn.Flatten()
        layers = []
        for i in range(num_layers):
            in_features = 28 * 28 if i == 0 else hidden
            layers.append(nn.Linear(in_features, hidden))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden, NUM_CLASSES))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(self.flatten(x))


def train_one_epoch(model, train_loader, loss_fn, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for X, y in train_loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(X)
        loss = loss_fn(out, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
        correct += (out.argmax(dim=1) == y).sum().item()
        total += len(y)
    return total_loss / total, correct / total


def evaluate(model, loader, loss_fn, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            out = model(X)
            loss = loss_fn(out, y)
            total_loss += loss.item() * len(y)
            correct += (out.argmax(dim=1) == y).sum().item()
            total += len(y)
    return total_loss / total, correct / total


def train_model(name, hidden=256, dropout=0.0, wd=0.0, lr=0.1, epochs=10, batch_size=256, num_layers=1):
    # 完整训练流程，返回各组曲线和测试集准确率
    torch.manual_seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, test_loader = load_data(batch_size=batch_size)

    model = MLP(hidden=hidden, dropout=dropout, num_layers=num_layers).to(device)
    loss_fn = nn.CrossEntropyLoss()
    # 权重衰减（L2正则化）在优化器里用 weight_decay 参数打开
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=wd)

    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    for epoch in range(epochs):
        t_loss, t_acc = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        v_loss, v_acc = evaluate(model, val_loader, loss_fn, device)
        hist["train_loss"].append(t_loss)
        hist["val_loss"].append(v_loss)
        hist["train_acc"].append(t_acc)
        hist["val_acc"].append(v_acc)
        print("  [%s] epoch %2d  train_loss %.4f train_acc %.4f | val_loss %.4f val_acc %.4f"
              % (name, epoch + 1, t_loss, t_acc, v_loss, v_acc))

    test_acc = evaluate(model, test_loader, loss_fn, device)[1]
    return hist, test_acc, model


def draw_curves(histories, out_path):
    # 把各组实验的验证loss画在一张图上对比
    plt.figure(figsize=(8, 5))
    for name, hist, _ in histories:
        epochs = range(1, len(hist["val_loss"]) + 1)
        plt.plot(epochs, hist["val_loss"], label=name, linewidth=1.5)
    plt.xlabel("epoch")
    plt.ylabel("val loss")
    plt.title("不同参数设置的验证loss曲线对比")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def show_samples():
    # 随机画9张图看看数据集长什么样，图片上面标类别名
    transform = transforms.ToTensor()
    ds = torchvision.datasets.FashionMNIST(root=DATA_DIR, train=True, download=True, transform=transform)
    torch.manual_seed(7)
    idxs = torch.randint(0, len(ds), (9,)).tolist()
    fig, axes = plt.subplots(3, 3, figsize=(6, 6))
    for ax, idx in zip(axes.flat, idxs):
        img, label = ds[idx]
        ax.imshow(img.squeeze(), cmap="gray")
        ax.set_title(CLASS_NAMES[label], fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fashion_mnist_samples.png"), dpi=150)
    plt.close()


# ================= 主程序 =================
os.makedirs(OUT_DIR, exist_ok=True)

print("========== 1. 数据集样例 ==========")
show_samples()
print("样例图已保存：", os.path.join(OUT_DIR, "fashion_mnist_samples.png"))
print()

print("========== 2. 参数对比实验 ==========")
configs = [
    # (名字, 隐藏层, dropout, 权重衰减, 学习率, 层数)
    ("base(drop=0, wd=0, lr=0.1)", 256, 0.0, 0.0, 0.1, 1),
    ("dropout=0.5", 256, 0.5, 0.0, 0.1, 1),
    ("weight_decay=0.01", 256, 0.0, 0.01, 0.1, 1),
    ("lr=1.0(偏大)", 256, 0.0, 0.0, 1.0, 1),
    ("2层隐藏层", 256, 0.0, 0.0, 0.1, 2),
]

results = []
for name, hidden, dropout, wd, lr, num_layers in configs:
    print("训练：" + name)
    t0 = time.time()
    hist, test_acc, _ = train_model(name, hidden=hidden, dropout=dropout, wd=wd,
                                    lr=lr, epochs=10, batch_size=256, num_layers=num_layers)
    print("  %s 测试集准确率：%.4f（耗时 %.1f 秒）" % (name, test_acc, time.time() - t0))
    results.append((name, hist, test_acc))

draw_curves(results, os.path.join(OUT_DIR, "mlp_compare_curves.png"))
print("验证loss对比图已保存：", os.path.join(OUT_DIR, "mlp_compare_curves.png"))

# 结果汇总到csv
summary_path = os.path.join(OUT_DIR, "mlp_results.csv")
with open(summary_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["config", "final_train_loss", "final_val_loss",
                     "final_train_acc", "final_val_acc", "test_acc"])
    for name, hist, test_acc in results:
        writer.writerow([name,
                         round(hist["train_loss"][-1], 4), round(hist["val_loss"][-1], 4),
                         round(hist["train_acc"][-1], 4), round(hist["val_acc"][-1], 4),
                         round(test_acc, 4)])
print("结果表已保存：", summary_path)
