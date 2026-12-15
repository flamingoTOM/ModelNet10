"""生成技术报告所需的插图。

用法：
    python scripts/make_figures.py --config config/default.yaml

所有图片保存到 pic/ 目录。
"""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 不打开窗口，直接保存图片
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.dataset import (
    PointCloudDataset,
    normalize_points,
    read_off,
    rotate_z,
    sample_points_from_mesh,
)
from src.evaluate import load_trained_model
from src.utils import (
    ensure_dir,
    load_class_mapping,
    load_config,
    resolve_data_root,
    resolve_path,
)

# 统一配色，报告看起来更整齐
COLORS = [
    "#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3",
    "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD",
]
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130


def _style_3d(ax, title=None):
    ax.set_axis_off()
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=20, azim=-60)
    if title:
        ax.set_title(title, fontsize=10, pad=2)


def plot_class_distribution(train_labels, val_labels, class_names, out_path):
    """各类别训练/验证样本数。"""
    train_counts = np.bincount(train_labels, minlength=len(class_names))
    val_counts = np.bincount(val_labels, minlength=len(class_names))
    x = np.arange(len(class_names))
    width = 0.38

    fig, ax = plt.subplots(figsize=(10, 4.6))
    b1 = ax.bar(x - width / 2, train_counts, width, label="训练集", color="#4C72B0")
    b2 = ax.bar(x + width / 2, val_counts, width, label="验证集", color="#DD8452")
    for bars in (b1, b2):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                "{}".format(int(height)),
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=25, ha="right")
    ax.set_ylabel("样本数")
    ax.set_title("ModelNet10 各类别样本分布（训练集 3589 / 验证集 816）")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_dataset_examples(points, labels, class_names, out_path):
    """每个类别展示 2 个点云样例。"""
    rng = np.random.default_rng(0)
    indices = []
    for class_id in range(len(class_names)):
        candidates = np.where(labels == class_id)[0]
        chosen = rng.choice(candidates, size=min(2, len(candidates)), replace=False)
        indices.append(chosen)

    fig = plt.figure(figsize=(12, 14))
    # 每一行放 2 个类别，每个类别 2 个样例，共 5 行 × 4 列
    for row in range(5):
        for pair in range(2):
            class_id = row * 2 + pair
            if class_id >= len(class_names):
                continue
            for col in range(2):
                ax = fig.add_subplot(5, 4, row * 4 + pair * 2 + col + 1, projection="3d")
                idx = indices[class_id][col]
                pts = points[idx]
                ax.scatter(
                    pts[:, 0], pts[:, 1], pts[:, 2],
                    s=1.2, c=pts[:, 2], cmap="viridis", alpha=0.85, linewidths=0,
                )
                _style_3d(ax)
                if col == 0:
                    ax.text2D(0.02, 0.92, class_names[class_id], transform=ax.transAxes,
                              fontsize=11, fontweight="bold")
    fig.suptitle("预处理后的点云样例（每类 2 个，颜色表示高度 z）", fontsize=14, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_sampling_demo(data_root, num_points, out_path):
    """展示 OFF 网格 -> 表面采样 -> 归一化的过程。"""
    file_path = data_root / "data" / "chair" / "train" / "chair_0001.off"
    vertices, faces = read_off(file_path)
    rng = np.random.default_rng(42)
    raw_points = sample_points_from_mesh(vertices, faces, num_points, rng)
    norm_points = normalize_points(raw_points)

    # 网格也做同样的居中缩放，方便并排展示
    center = (vertices.min(axis=0) + vertices.max(axis=0)) * 0.5
    mesh = vertices - center
    mesh = mesh / max(np.max(np.linalg.norm(mesh, axis=1)), 1e-8)

    fig = plt.figure(figsize=(13, 4.2))
    ax1 = fig.add_subplot(131, projection="3d")
    triangles = mesh[faces]
    poly = Poly3DCollection(
        triangles, facecolors="#DCE6F1", edgecolors="#8FA8C8",
        linewidths=0.15, alpha=0.95,
    )
    ax1.add_collection3d(poly)
    ax1.set_xlim(-1, 1)
    ax1.set_ylim(-1, 1)
    ax1.set_zlim(-1, 1)
    _style_3d(ax1, "(a) 原始 OFF 三角网格\n{} 顶点 / {} 面".format(len(vertices), len(faces)))

    ax2 = fig.add_subplot(132, projection="3d")
    ax2.scatter(raw_points[:, 0], raw_points[:, 1], raw_points[:, 2],
                s=2, c="#4C72B0", alpha=0.8, linewidths=0)
    _style_3d(ax2, "(b) 表面均匀采样\n{} 个点".format(num_points))

    ax3 = fig.add_subplot(133, projection="3d")
    ax3.scatter(norm_points[:, 0], norm_points[:, 1], norm_points[:, 2],
                s=2, c=norm_points[:, 2], cmap="viridis", alpha=0.8, linewidths=0)
    _style_3d(ax3, "(c) 归一化\n中心在原点，最大半径为 1")

    fig.suptitle("数据预处理：从三角网格到单位球内的点云", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_augmentation(points, out_path):
    """展示训练时使用的几何增强。"""
    rng = np.random.default_rng(7)
    rotated = rotate_z(points, np.deg2rad(60))
    scaled = rotate_z(points, np.deg2rad(-25)) * 0.8
    scaled = scaled + np.array([0.08, -0.05, 0.02], dtype=np.float32)
    jittered = points + np.clip(rng.normal(0, 0.02, size=points.shape), -0.05, 0.05)
    panels = [
        (points, "(a) 原始点云"),
        (rotated, "(b) 绕 z 轴旋转 60°"),
        (scaled, "(c) 缩放 0.8 + 平移"),
        (jittered, "(d) 高斯抖动 σ=0.02"),
    ]
    fig = plt.figure(figsize=(13, 3.6))
    for i, (pts, title) in enumerate(panels, start=1):
        ax = fig.add_subplot(1, 4, i, projection="3d")
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=2,
                   c=pts[:, 2], cmap="viridis", alpha=0.85, linewidths=0)
        _style_3d(ax, title)
    fig.suptitle("训练数据增强示例（chair）", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _add_box(ax, x, y, w, h, title, body="", color="#E8F0FE", edge="#4C72B0"):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.03,rounding_size=0.12",
        linewidth=1.4, edgecolor=edge, facecolor=color,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center",
            fontsize=10, fontweight="bold")
    if body:
        ax.text(x + w / 2, y + h * 0.27, body, ha="center", va="center", fontsize=8.2)


def _arrow(ax, start, end, style="-|>", color="#555555", linestyle="-", rad=0.0):
    arrow = FancyArrowPatch(
        start, end, arrowstyle=style, mutation_scale=12,
        linewidth=1.4, color=color, linestyle=linestyle,
        connectionstyle="arc3,rad={}".format(rad),
    )
    ax.add_patch(arrow)


def plot_architecture(out_path):
    """画 PointNet 分类网络结构示意图。"""
    fig, ax = plt.subplots(figsize=(15, 6.5))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 6.5)
    ax.axis("off")

    y, h = 2.55, 1.25
    boxes = [
        (0.15, 1.55, "输入", "(B, 3, 1024)\nxyz 点云"),
        (2.15, 1.75, "逐点 MLP 1", "3 → 64\nBN + ReLU"),
        (4.55, 2.05, "逐点 MLP 2", "64 → 128 → 1024\nBN + ReLU"),
        (7.25, 1.45, "Max Pool", "沿 N 取最大\n(B, 1024)"),
        (9.35, 1.85, "分类头", "FC 1024→512→256\nDropout 0.3"),
        (11.9, 1.45, "输出", "FC 256→10\nSoftmax"),
    ]
    for x, w, title, body in boxes:
        _add_box(ax, x, y, w, h, title, body)

    # 主干箭头
    for i in range(len(boxes) - 1):
        x1 = boxes[i][0] + boxes[i][1]
        x2 = boxes[i + 1][0]
        _arrow(ax, (x1 + 0.03, y + h / 2), (x2 - 0.03, y + h / 2))

    # 上方两个 T-Net
    _add_box(ax, 2.0, 4.65, 2.0, 1.05,
             "T-Net (3×3)", "学习点云对齐矩阵", color="#FFF3E0", edge="#DD8452")
    _add_box(ax, 4.45, 4.65, 2.2, 1.05,
             "T-Net (64×64)", "学习特征对齐矩阵", color="#FFF3E0", edge="#DD8452")
    _arrow(ax, (1.25, y + h), (2.5, 4.65), linestyle="--", color="#DD8452")
    _arrow(ax, (3.0, 4.65), (2.8, y + h), linestyle="--", color="#DD8452")
    _arrow(ax, (3.9, y + h), (5.0, 4.65), linestyle="--", color="#DD8452")
    _arrow(ax, (5.5, 4.65), (5.1, y + h), linestyle="--", color="#DD8452")

    # 正交正则
    ax.text(3.1, 4.05, "正交正则  ||AA^T - I||^2", ha="center", fontsize=8.5, color="#B35A1F")
    ax.text(5.6, 4.05, "正交正则  ||AA^T - I||^2", ha="center", fontsize=8.5, color="#B35A1F")

    # 底部公式与说明
    ax.text(0.2, 1.45,
            "逐点共享 MLP：h(x_i) 对每个点独立计算；Max Pool 保证置换不变性：f({x_i}) = gamma( max_i h(x_i) )",
            fontsize=10, color="#333333")
    ax.text(0.2, 0.85,
            "T-Net 让网络自己学习旋转/对齐；64×64 特征变换让不同点的局部特征更规范；"
            "两个变换矩阵都加正交约束。",
            fontsize=9.2, color="#555555")
    ax.text(0.2, 0.3,
            "参数量约 3.46M；输入 1024 个点；输出 10 类（bathtub, bed, chair, desk, dresser, monitor, night, sofa, table, toilet）。",
            fontsize=9.2, color="#555555")

    ax.set_title("PointNet 分类网络结构", fontsize=15, pad=8)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(history_path, out_path):
    """训练/验证 loss 与 accuracy 曲线。"""
    epochs, train_loss, val_loss, train_acc, val_acc = [], [], [], [], []
    with open(history_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            epochs.append(int(row["epoch"]))
            train_loss.append(float(row["train_loss"]))
            val_loss.append(float(row["val_loss"]))
            train_acc.append(float(row["train_acc"]) * 100)
            val_acc.append(float(row["val_acc"]) * 100)

    best_idx = int(np.argmax(val_acc))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].plot(epochs, train_loss, label="训练 loss", color="#4C72B0")
    axes[0].plot(epochs, val_loss, label="验证 loss", color="#DD8452")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross Entropy Loss")
    axes[0].set_title("损失曲线")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(epochs, train_acc, label="训练准确率", color="#4C72B0")
    axes[1].plot(epochs, val_acc, label="验证准确率", color="#DD8452")
    axes[1].scatter([epochs[best_idx]], [val_acc[best_idx]], color="#C44E52", zorder=5)
    axes[1].annotate(
        "best {:.2f}% @ epoch {}".format(val_acc[best_idx], epochs[best_idx]),
        xy=(epochs[best_idx], val_acc[best_idx]),
        xytext=(max(1, epochs[best_idx] - 35), max(50, val_acc[best_idx] - 8)),
        arrowprops=dict(arrowstyle="->", color="#C44E52"),
        color="#C44E52", fontsize=9,
    )
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title("准确率曲线")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(cm, class_names, out_path):
    """归一化混淆矩阵（按真实类别归一化）。"""
    row_sum = cm.sum(axis=1, keepdims=True)
    cm_norm = cm / np.maximum(row_sum, 1)
    fig, ax = plt.subplots(figsize=(8.2, 7.2))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=35, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title("验证集混淆矩阵（按真实类别归一化）")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] > 0:
                ax.text(
                    j, i, "{}\n{:.0%}".format(cm[i, j], cm_norm[i, j]),
                    ha="center", va="center", fontsize=7.5,
                    color="white" if cm_norm[i, j] > 0.55 else "#222222",
                )
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_per_class(report, class_names, out_path):
    """每类 precision / recall / F1。"""
    precision = [report[name]["precision"] for name in class_names]
    recall = [report[name]["recall"] for name in class_names]
    f1 = [report[name]["f1-score"] for name in class_names]
    x = np.arange(len(class_names))
    width = 0.26

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(x - width, precision, width, label="Precision", color="#4C72B0")
    ax.bar(x, recall, width, label="Recall", color="#DD8452")
    ax.bar(x + width, f1, width, label="F1", color="#55A868")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=25, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("各类别 Precision / Recall / F1")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def _extract_global_features(model, loader, device):
    """用 forward hook 取出 max pooling 后的 1024 维全局特征。"""
    features = []

    def hook(module, inputs, output):
        features.append(inputs[0].detach().cpu())

    handle = model.fc1.register_forward_hook(hook)
    for points, _ in loader:
        points = points.to(device)
        model(points)
    handle.remove()
    return torch.cat(features).float().numpy()


def plot_tsne(model, val_set, class_names, device, out_path):
    """把 1024 维全局特征降维到 2D，观察类别是否分开。"""
    loader = DataLoader(val_set, batch_size=64, shuffle=False)
    features = _extract_global_features(model, loader, device)
    labels = val_set.labels
    embedding = TSNE(
        n_components=2, perplexity=30, init="pca",
        learning_rate="auto", random_state=42, n_iter=1000,
    ).fit_transform(features)

    fig, ax = plt.subplots(figsize=(8.2, 6.5))
    for class_id, name in enumerate(class_names):
        mask = labels == class_id
        ax.scatter(
            embedding[mask, 0], embedding[mask, 1],
            s=18, alpha=0.75, color=COLORS[class_id], label=name, linewidths=0,
        )
    ax.set_title("验证集全局特征 t-SNE 可视化（1024 维 → 2 维）")
    ax.set_xlabel("t-SNE 维度 1")
    ax.set_ylabel("t-SNE 维度 2")
    ax.legend(markerscale=2, fontsize=8, ncol=2, loc="best")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_error_examples(val_points, val_ids, pred_rows, class_names, out_path):
    """展示置信度最高的 8 个错误样本。"""
    id_to_index = {file_id: i for i, file_id in enumerate(val_ids)}
    errors = [row for row in pred_rows if row["true_id"] != row["pred_id"]]
    errors.sort(key=lambda r: float(r["confidence"]), reverse=True)
    errors = errors[:8]
    if not errors:
        return

    fig = plt.figure(figsize=(13, 6.2))
    for i, row in enumerate(errors, start=1):
        ax = fig.add_subplot(2, 4, i, projection="3d")
        pts = val_points[id_to_index[row["id"]]]
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=2,
                   c=pts[:, 2], cmap="viridis", alpha=0.85, linewidths=0)
        _style_3d(ax)
        ax.set_title(
            "真实: {}\n预测: {} ({:.0%})".format(
                row["true_name"], row["pred_name"], float(row["confidence"])
            ),
            fontsize=8.5, color="#C44E52",
        )
    fig.suptitle("验证集中置信度最高的错误样例", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_submission_distribution(pred_csv, class_names, out_path):
    """494 个测试文件的预测类别分布。"""
    counts = np.zeros(len(class_names), dtype=int)
    with open(pred_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            counts[int(row["pred_id"])] += 1

    fig, ax = plt.subplots(figsize=(10, 4.2))
    bars = ax.bar(range(len(class_names)), counts, color=COLORS)
    for bar, count in zip(bars, counts):
        ax.annotate(str(count), xy=(bar.get_x() + bar.get_width() / 2, count),
                    xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=25, ha="right")
    ax.set_ylabel("预测数量")
    ax.set_title("494 个无标签测试样本的预测类别分布")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--data-root", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_root = resolve_data_root(cfg, args.data_root)
    class_names, _ = load_class_mapping(data_root / cfg["data"]["mapping"])
    preprocessed_dir = resolve_path(cfg["data"]["preprocessed_dir"])
    pic_dir = ensure_dir(resolve_path("pic"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("读取预处理数据 ...")
    train_data = np.load(preprocessed_dir / "train.npz", allow_pickle=True)
    val_data = np.load(preprocessed_dir / "val.npz", allow_pickle=True)
    train_points, train_labels = train_data["points"], train_data["labels"]
    val_points, val_labels = val_data["points"], val_data["labels"]

    print("[1/9] 类别分布 ...")
    plot_class_distribution(train_labels, val_labels, class_names,
                            pic_dir / "fig_class_distribution.png")

    print("[2/9] 点云样例 ...")
    plot_dataset_examples(train_points, train_labels, class_names,
                          pic_dir / "fig_dataset_examples.png")

    print("[3/9] 预处理流程 ...")
    plot_sampling_demo(data_root, int(cfg["data"]["num_points"]),
                       pic_dir / "fig_preprocessing.png")

    print("[4/9] 数据增强 ...")
    chair_idx = int(np.where(train_labels == class_names.index("chair"))[0][0])
    plot_augmentation(train_points[chair_idx], pic_dir / "fig_augmentation.png")

    print("[5/9] 网络结构图 ...")
    plot_architecture(pic_dir / "fig_architecture.png")

    print("[6/9] 训练曲线 ...")
    plot_training_curves(
        resolve_path(cfg["output"]["log_dir"]) / "history.csv",
        pic_dir / "fig_training_curves.png",
    )

    print("[7/9] 混淆矩阵与每类指标 ...")
    metrics_path = resolve_path(cfg["output"]["log_dir"]) / "eval_metrics.json"
    import json
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    cm = np.asarray(metrics["confusion_matrix"])
    report = metrics["classification_report"]
    plot_confusion_matrix(cm, class_names, pic_dir / "fig_confusion_matrix.png")
    plot_per_class(report, class_names, pic_dir / "fig_per_class_metrics.png")

    print("[8/9] t-SNE 特征可视化 ...")
    checkpoint_path = resolve_path(cfg["output"]["checkpoint_dir"]) / "best_model.pth"
    model, _ = load_trained_model(checkpoint_path, cfg, device)
    val_set = PointCloudDataset(preprocessed_dir / "val.npz", train=False)
    plot_tsne(model, val_set, class_names, device, pic_dir / "fig_tsne.png")

    print("[9/9] 错误样例与预测分布 ...")
    pred_rows = []
    with open(resolve_path(cfg["output"]["prediction_dir"]) / "val_predictions.csv",
              "r", encoding="utf-8") as f:
        pred_rows = list(csv.DictReader(f))
    plot_error_examples(val_points, val_data["ids"].astype(str), pred_rows,
                        class_names, pic_dir / "fig_error_examples.png")
    plot_submission_distribution(
        resolve_path(cfg["output"]["prediction_dir"]) / "test_predictions.csv",
        class_names, pic_dir / "fig_submission_distribution.png",
    )

    print("\n图片已保存到:", pic_dir)


if __name__ == "__main__":
    main()
