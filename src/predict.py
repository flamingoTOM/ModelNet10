"""对 test/test_pointcloud 下的 494 个无标签点云进行分类，生成 submission.csv。

用法：
    python scripts/predict.py --config config/default.yaml

输出：
    outputs/predictions/submission.csv   提交文件（id,class_id）
    outputs/predictions/test_predictions.csv  带类别名和置信度的详细结果
"""

import argparse
import csv
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.dataset import PointCloudDataset
from src.evaluate import load_trained_model
from src.utils import (
    ensure_dir,
    load_class_mapping,
    load_config,
    resolve_data_root,
    resolve_path,
)


@torch.no_grad()
def predict_test(model, loader, device):
    """返回每个样本的类别概率。"""
    all_probs = []
    for points, _ in loader:
        points = points.to(device)
        logits, _, _ = model(points)
        all_probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(all_probs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--checkpoint", default=None)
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
    model, _ = load_trained_model(checkpoint_path, cfg, device)
    print("加载模型:", checkpoint_path)

    test_set = PointCloudDataset(
        resolve_path(cfg["data"]["preprocessed_dir"]) / "test.npz", train=False
    )
    loader = DataLoader(
        test_set,
        batch_size=64,
        shuffle=False,
        num_workers=int(cfg["data"]["num_workers"]),
        pin_memory=device.type == "cuda",
    )
    probs = predict_test(model, loader, device)
    preds = probs.argmax(axis=1)
    confidences = probs[np.arange(len(preds)), preds]

    pred_dir = ensure_dir(resolve_path(cfg["output"]["prediction_dir"]))

    # -------- 1. 生成提交文件：id,class_id --------
    submission_path = pred_dir / "submission.csv"
    with open(submission_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "class_id"])
        for file_id, pred in zip(test_set.ids, preds):
            writer.writerow([file_id, int(pred)])

    # -------- 2. 保存详细结果，便于检查 --------
    detail_path = pred_dir / "test_predictions.csv"
    with open(detail_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "pred_id", "pred_name", "confidence"])
        for file_id, pred, conf in zip(test_set.ids, preds, confidences):
            writer.writerow(
                [file_id, int(pred), class_names[int(pred)], "{:.6f}".format(float(conf))]
            )

    np.save(pred_dir / "test_probabilities.npy", probs)

    # -------- 3. 简单校验：数量和样例提交文件一致 --------
    sample_path = data_root / "sample_submission.csv"
    if sample_path.exists():
        with open(sample_path, "r", encoding="utf-8") as f:
            sample_ids = [row["id"] for row in csv.DictReader(f)]
        if set(sample_ids) != set(test_set.ids):
            print("警告：提交文件 ID 与 sample_submission.csv 不完全一致！")
        else:
            print("校验通过：{} 个测试文件 ID 与样例提交文件一致。".format(len(sample_ids)))

    print("\n预测类别分布:")
    counts = Counter(preds.tolist())
    for class_id, name in enumerate(class_names):
        print("  {:>2} {:<10s} {:>4d}".format(class_id, name, counts.get(class_id, 0)))
    print("平均置信度: {:.2%}".format(float(confidences.mean())))

    # 同时在项目根目录放一份 submission.csv，符合比赛“根目录提交”的习惯
    root_submission = resolve_path("submission.csv")
    shutil.copyfile(submission_path, root_submission)

    print("\n提交文件:", submission_path)
    print("根目录副本:", root_submission)
    print("详细结果:", detail_path)


if __name__ == "__main__":
    main()
