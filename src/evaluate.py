"""在官方验证集（data/*/test）上评估最佳模型，并保存逐样本预测与指标。

用法：
    python scripts/evaluate.py --config config/default.yaml
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.dataset import PointCloudDataset
from src.model import PointNetClassifier
from src.utils import (
    ensure_dir,
    load_class_mapping,
    load_config,
    resolve_data_root,
    resolve_path,
)


def load_trained_model(checkpoint_path, cfg, device):
    """根据配置重建网络并加载权重。"""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = PointNetClassifier(
        num_classes=int(cfg["model"]["num_classes"]),
        dropout=float(cfg["model"]["dropout"]),
        use_feature_transform=bool(cfg["model"]["use_feature_transform"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


@torch.no_grad()
def predict_loader(model, loader, device):
    """返回概率、预测标签、真实标签。"""
    all_probs = []
    all_preds = []
    all_labels = []
    for points, labels in loader:
        points = points.to(device)
        logits, _, _ = model(points)
        probs = torch.softmax(logits, dim=1)
        all_probs.append(probs.cpu().numpy())
        all_preds.append(probs.argmax(dim=1).cpu().numpy())
        all_labels.append(labels.numpy())
    return (
        np.concatenate(all_probs),
        np.concatenate(all_preds),
        np.concatenate(all_labels),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument(
        "--checkpoint", default=None, help="默认使用 outputs/checkpoints/best_model.pth"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = resolve_data_root(cfg, args.data_root)
    class_names, _ = load_class_mapping(data_root / cfg["data"]["mapping"])

    checkpoint_path = (
        Path(args.checkpoint)
        if args.checkpoint
        else resolve_path(cfg["output"]["checkpoint_dir"]) / "best_model.pth"
    )
    model, checkpoint = load_trained_model(checkpoint_path, cfg, device)
    print("加载模型:", checkpoint_path)
    print("训练时最佳验证准确率: {:.2%}".format(checkpoint.get("best_val_acc", 0.0)))

    val_set = PointCloudDataset(
        resolve_path(cfg["data"]["preprocessed_dir"]) / "val.npz", train=False
    )
    loader = DataLoader(
        val_set,
        batch_size=64,
        shuffle=False,
        num_workers=int(cfg["data"]["num_workers"]),
        pin_memory=device.type == "cuda",
    )

    probs, preds, labels = predict_loader(model, loader, device)
    accuracy = float((preds == labels).mean())

    labels_all = list(range(len(class_names)))
    cm = confusion_matrix(labels, preds, labels=labels_all)
    report = classification_report(
        labels,
        preds,
        labels=labels_all,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    print("\n验证集准确率: {:.2%} ({}/{})".format(
        accuracy, int((preds == labels).sum()), len(labels)
    ))
    print("\n各类别指标:")
    print(
        "{:<10s} {:>8s} {:>8s} {:>8s} {:>8s}".format(
            "类别", "precision", "recall", "f1", "support"
        )
    )
    for name in class_names:
        row = report[name]
        print(
            "{:<10s} {:>8.3f} {:>8.3f} {:>8.3f} {:>8d}".format(
                name, row["precision"], row["recall"], row["f1-score"], int(row["support"])
            )
        )

    # 保存逐样本结果，方便做错误分析
    pred_dir = ensure_dir(resolve_path(cfg["output"]["prediction_dir"]))
    pred_path = pred_dir / "val_predictions.csv"
    with open(pred_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "true_id", "pred_id", "true_name", "pred_name", "confidence"])
        for i in range(len(labels)):
            writer.writerow(
                [
                    val_set.ids[i],
                    int(labels[i]),
                    int(preds[i]),
                    class_names[int(labels[i])],
                    class_names[int(preds[i])],
                    "{:.6f}".format(float(probs[i, preds[i]])),
                ]
            )

    # 保存指标和混淆矩阵
    log_dir = ensure_dir(resolve_path(cfg["output"]["log_dir"]))
    metrics = {
        "accuracy": accuracy,
        "num_samples": int(len(labels)),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
    }
    with open(log_dir / "eval_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    np.save(log_dir / "confusion_matrix.npy", cm)
    np.save(pred_dir / "val_probabilities.npy", probs)

    print("\n逐样本预测:", pred_path)
    print("评估指标:", log_dir / "eval_metrics.json")


if __name__ == "__main__":
    main()
