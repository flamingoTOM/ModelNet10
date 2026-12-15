"""通用工具：配置读取、路径解析、随机种子、类别映射。"""

import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml

# 项目根目录：src/ 的上一级
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(config_path):
    """读取 YAML 配置，返回 Python 字典。"""
    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def resolve_path(path):
    """把配置中的相对路径转成绝对路径（相对于项目根目录）。"""
    path = Path(path)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def resolve_data_root(cfg, data_root=None):
    """返回原始数据根目录。

    默认使用配置里的 data.root（通常是项目根目录）；
    如果命令行传了 --data-root，则优先使用命令行参数。
    """
    if data_root:
        return Path(data_root).resolve()
    return resolve_path(cfg["data"]["root"])


def set_seed(seed):
    """固定所有随机种子，保证结果尽量可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 下面两项会让 cudnn 使用确定性算法，速度略慢但结果更稳定
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def load_class_mapping(mapping_path):
    """读取 class_id_mapping.txt。

    返回:
        class_names: 按类别 ID 排列的类别名列表，例如 ["bathtub", "bed", ...]
        name_to_id: 类别名 -> ID 的字典
    """
    mapping_path = Path(mapping_path)
    class_names = []
    name_to_id = {}
    with open(mapping_path, "r", encoding="utf-8") as f:
        header = f.readline()  # 跳过表头 class_id,original_class
        for line in f:
            line = line.strip()
            if not line:
                continue
            class_id, class_name = line.split(",")
            class_id = int(class_id)
            class_names.append((class_id, class_name))
            name_to_id[class_name] = class_id
    class_names.sort(key=lambda x: x[0])
    return [name for _, name in class_names], name_to_id


def ensure_dir(path):
    """确保目录存在。"""
    Path(path).mkdir(parents=True, exist_ok=True)
    return Path(path)


class AverageMeter:
    """记录损失/准确率的滑动平均，方便打印训练日志。"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.count = 0

    def update(self, value, n=1):
        self.sum += float(value) * n
        self.count += n

    @property
    def avg(self):
        return self.sum / max(self.count, 1)
