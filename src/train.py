"""训练 PointNet 分类模型。

用法（在项目根目录执行）：
    python scripts/train.py --config config/default.yaml

如果原始数据不在项目根目录：
    python scripts/train.py --data-root "D:/path/to/ModelNet10"

训练日志写入 outputs/logs/history.csv，
最佳模型写入 outputs/checkpoints/best_model.pth。
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.dataset import PointCloudDataset
from src.model import PointNetClassifier, count_parameters, orthogonal_loss
from src.utils import (
    AverageMeter,
    ensure_dir,
    load_class_mapping,
    load_config,
    resolve_data_root,
    resolve_path,
    set_seed,
)


def build_loaders(cfg):
    """从预处理好的 npz 构建训练/验证 DataLoader。"""
    preprocessed_dir = resolve_path(cfg["data"]["preprocessed_dir"])
    train_set = PointCloudDataset(preprocessed_dir / "train.npz", train=True)
    val_set = PointCloudDataset(preprocessed_dir / "val.npz", train=False)

    num_workers = int(cfg["data"]["num_workers"])
    batch_size = int(cfg["train"]["batch_size"])
    generator = torch.Generator()
    generator.manual_seed(int(cfg["project"]["seed"]))

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        generator=generator,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    return train_loader, val_loader


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, cfg):
    """训练一个 epoch，返回平均 loss 和准确率。"""
    model.train()
    loss_meter = AverageMeter()
    correct = 0
    total = 0
    amp = bool(cfg["train"]["amp"]) and device.type == "cuda"
    orth_weight = float(cfg["train"]["orthogonal_weight"])
    grad_clip = float(cfg["train"]["grad_clip"])

    for step, (points, labels) in enumerate(loader):
        points = points.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp):
            logits, trans_input, trans_feature = model(points)
            loss = criterion(logits, labels)
            # T-Net 正交正则，让变换矩阵不要过度扭曲点云
            reg = orthogonal_loss(trans_input)
            if trans_feature is not None:
                reg = reg + orthogonal_loss(trans_feature)
            loss = loss + orth_weight * reg

        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        loss_meter.update(loss.item(), points.size(0))
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return loss_meter.avg, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """在验证集上计算 loss 和准确率。"""
    model.eval()
    loss_meter = AverageMeter()
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    amp = device.type == "cuda"

    for points, labels in loader:
        points = points.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=amp):
            logits, _, _ = model(points)
            loss = criterion(logits, labels)

        loss_meter.update(loss.item(), points.size(0))
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        all_preds.append(preds.cpu())
        all_labels.append(labels.cpu())

    all_preds = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()
    return loss_meter.avg, correct / total, all_preds, all_labels


def save_checkpoint(path, model, optimizer, epoch, best_val_acc, cfg, class_names):
    """保存模型与训练状态，方便之后复现或继续训练。"""
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_acc": best_val_acc,
            "config": cfg,
            "class_names": class_names,
        },
        path,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--data-root", default=None, help="原始数据根目录（可选）")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("使用设备:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    data_root = resolve_data_root(cfg, args.data_root)
    class_names, _ = load_class_mapping(data_root / cfg["data"]["mapping"])
    print("类别:", class_names)

    train_loader, val_loader = build_loaders(cfg)
    print("训练样本:", len(train_loader.dataset), "验证样本:", len(val_loader.dataset))

    model = PointNetClassifier(
        num_classes=int(cfg["model"]["num_classes"]),
        dropout=float(cfg["model"]["dropout"]),
        use_feature_transform=bool(cfg["model"]["use_feature_transform"]),
    ).to(device)
    print("模型参数量: {:,}".format(count_parameters(model)))

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(cfg["train"]["learning_rate"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=cfg["train"]["lr_milestones"],
        gamma=float(cfg["train"]["lr_gamma"]),
    )
    use_amp = bool(cfg["train"]["amp"]) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    checkpoint_dir = ensure_dir(resolve_path(cfg["output"]["checkpoint_dir"]))
    log_dir = ensure_dir(resolve_path(cfg["output"]["log_dir"]))
    history_path = log_dir / "history.csv"
    best_path = checkpoint_dir / "best_model.pth"

    # 写 CSV 表头
    with open(history_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "epoch",
                "lr",
                "train_loss",
                "train_acc",
                "val_loss",
                "val_acc",
                "epoch_time_sec",
            ]
        )

    best_val_acc = 0.0
    best_epoch = 0
    start_time = time.time()
    epochs = int(cfg["train"]["epochs"])

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        lr = optimizer.param_groups[0]["lr"]

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, cfg
        )
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            save_checkpoint(
                best_path, model, optimizer, epoch, best_val_acc, cfg, class_names
            )

        elapsed = time.time() - epoch_start
        with open(history_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    epoch,
                    "{:.6f}".format(lr),
                    "{:.6f}".format(train_loss),
                    "{:.6f}".format(train_acc),
                    "{:.6f}".format(val_loss),
                    "{:.6f}".format(val_acc),
                    "{:.2f}".format(elapsed),
                ]
            )

        print(
            "Epoch {:3d}/{} | lr {:.2e} | train loss {:.4f} acc {:.2%} | "
            "val loss {:.4f} acc {:.2%} | {:.1f}s | best {:.2%} (epoch {})".format(
                epoch,
                epochs,
                lr,
                train_loss,
                train_acc,
                val_loss,
                val_acc,
                elapsed,
                best_val_acc,
                best_epoch,
            )
        )

    save_checkpoint(
        checkpoint_dir / "last_model.pth",
        model,
        optimizer,
        epochs,
        best_val_acc,
        cfg,
        class_names,
    )

    summary = {
        "best_val_acc": best_val_acc,
        "best_epoch": best_epoch,
        "total_epochs": epochs,
        "total_time_sec": round(time.time() - start_time, 1),
        "num_parameters": count_parameters(model),
        "class_names": class_names,
        "device": str(device),
    }
    with open(log_dir / "train_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n训练完成，最佳验证准确率: {:.2%} (epoch {})".format(best_val_acc, best_epoch))
    print("最佳模型:", best_path)
    print("训练日志:", history_path)


if __name__ == "__main__":
    main()
