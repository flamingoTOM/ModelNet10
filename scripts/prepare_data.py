"""把原始 OFF 网格预处理成固定点数的 .npz 点云文件。

用法（在项目根目录执行）：
    python scripts/prepare_data.py --config config/default.yaml

如果原始数据不在项目根目录，例如开发时数据放在别处：
    python scripts/prepare_data.py --data-root "D:/path/to/ModelNet10"

输出：
    outputs/preprocessed/train.npz   训练集（3589 个）
    outputs/preprocessed/val.npz     官方测试集，作为验证集（816 个）
    outputs/preprocessed/test.npz    494 个无标签测试文件

每个 npz 包含 points (N,1024,3)、labels (N,)、ids (N,)。
"""

import argparse
import csv
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

# 让脚本可以直接运行，而不需要先安装成包
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.dataset import load_and_sample
from src.utils import (
    ensure_dir,
    load_class_mapping,
    load_config,
    resolve_data_root,
    resolve_path,
    set_seed,
)


def _sample_one(task):
    """子进程任务：采样一个 OFF 文件。"""
    file_path, num_points, seed = task
    rng = np.random.default_rng(seed)
    return load_and_sample(file_path, num_points, rng)


def read_metadata(metadata_path):
    """读取 metadata_remaining.csv，返回 [(object_path, class_name, split), ...]。"""
    rows = []
    with open(metadata_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append((row["object_path"], row["class"], row["split"]))
    return rows


def sample_dataset(file_paths, ids, labels, num_points, workers, seed, split_name):
    """并行采样一个数据集，并返回 numpy 数组。"""
    tasks = [
        (str(path), num_points, seed + i) for i, path in enumerate(file_paths)
    ]
    points_list = [None] * len(tasks)
    start = time.time()

    if workers <= 1:
        for i, task in enumerate(tasks):
            points_list[i] = _sample_one(task)
            if (i + 1) % 200 == 0:
                print("  {}: {}/{}".format(split_name, i + 1, len(tasks)))
    else:
        with Pool(processes=workers) as pool:
            # imap 保持顺序，chunksize 减少进程间通信开销
            for i, points in enumerate(
                pool.imap(_sample_one, tasks, chunksize=8)
            ):
                points_list[i] = points
                if (i + 1) % 200 == 0:
                    print("  {}: {}/{}".format(split_name, i + 1, len(tasks)))

    points = np.stack(points_list).astype(np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    ids = np.asarray(ids)
    print(
        "  {} 完成: {} 个样本, 形状 {}, 用时 {:.1f}s".format(
            split_name, len(points), points.shape, time.time() - start
        )
    )
    return points, labels, ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--data-root", default=None, help="原始数据根目录（可选）")
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 个（调试用）")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["project"]["seed"])
    data_root = resolve_data_root(cfg, args.data_root)
    preprocessed_dir = ensure_dir(resolve_path(cfg["data"]["preprocessed_dir"]))

    print("原始数据目录:", data_root)
    class_names, name_to_id = load_class_mapping(data_root / cfg["data"]["mapping"])
    print("类别映射:", {name: i for i, name in enumerate(class_names)})

    # ---------------- 有标签数据：训练集 / 验证集 ----------------
    rows = read_metadata(data_root / cfg["data"]["metadata"])
    split_rows = {"train": [], "test": []}
    for object_path, class_name, split in rows:
        if split not in split_rows:
            continue
        file_path = data_root / "data" / object_path
        split_rows[split].append((file_path, class_name, Path(object_path).stem))

    num_points = int(cfg["data"]["num_points"])
    workers = int(cfg["data"]["sampling_workers"])
    seed = int(cfg["project"]["seed"])

    for split, out_name in [("train", "train"), ("test", "val")]:
        items = split_rows[split]
        if args.limit:
            items = items[: args.limit]
        file_paths = [x[0] for x in items]
        labels = [name_to_id[x[1]] for x in items]
        ids = [x[2] for x in items]

        counts = np.bincount(labels, minlength=len(class_names))
        print("\n[{}] 样本数: {}".format(split, len(items)))
        for i, name in enumerate(class_names):
            print("  {:>2} {:<10s} {:>4d}".format(i, name, counts[i]))

        points, labels_arr, ids_arr = sample_dataset(
            file_paths, ids, labels, num_points, workers, seed, split
        )
        out_path = preprocessed_dir / "{}.npz".format(out_name)
        np.savez_compressed(
            out_path, points=points, labels=labels_arr, ids=ids_arr
        )
        print("  已保存:", out_path)

    # ---------------- 无标签测试集 ----------------
    unlabeled_dir = data_root / cfg["data"]["unlabeled_dir"]
    test_files = sorted(unlabeled_dir.glob("*.off"))
    if args.limit:
        test_files = test_files[: args.limit]
    print("\n[unlabeled] 样本数: {}".format(len(test_files)))
    points, labels_arr, ids_arr = sample_dataset(
        test_files,
        [p.name for p in test_files],
        [-1] * len(test_files),
        num_points,
        workers,
        seed + 10000,
        "unlabeled",
    )
    out_path = preprocessed_dir / "test.npz"
    np.savez_compressed(out_path, points=points, labels=labels_arr, ids=ids_arr)
    print("  已保存:", out_path)

    print("\n预处理完成。")


if __name__ == "__main__":
    main()
