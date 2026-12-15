"""ModelNet10 点云数据集：OFF 读取、表面采样、数据增强、PyTorch Dataset。"""

import numpy as np
import torch
from torch.utils.data import Dataset


# ----------------------------------------------------------------------
# 1. 读取 OFF 三角网格
# ----------------------------------------------------------------------
def read_off(file_path):
    """读取 OFF 文件，返回 (vertices, faces)。

    OFF 是 ASCII 格式，结构如下：
        OFF
        顶点数 面数 边数
        x y z                （重复“顶点数”行）
        3 i j k              （重复“面数”行，3 表示三角形）
    大多数 ModelNet10 文件都是三角网格，因此这里用 NumPy 一次性解析，
    比逐行 Python 循环快很多。
    """
    with open(file_path, "rb") as f:
        first_line = f.readline().strip()
        if not first_line.startswith(b"OFF"):
            raise ValueError("不是合法的 OFF 文件: {}".format(file_path))

        # 兼容 "OFF" 单独一行和 "OFF 100 200 0" 同一行两种写法
        if first_line == b"OFF":
            counts = f.readline().split()
        else:
            counts = first_line[3:].split()
            if len(counts) < 2:
                counts = f.readline().split()

        num_vertices = int(counts[0])
        num_faces = int(counts[1])
        has_color = len(counts) >= 3 and int(counts[2]) != 0

        # 把剩余内容一次性读成浮点数组
        raw = f.read().decode("ascii", errors="ignore")
        values = np.fromstring(raw, sep=" ", dtype=np.float64)

    # 顶点：每个顶点 3 个坐标（若带颜色则每行还有 4 个颜色值，本数据集没有）
    vertex_stride = 3 + (4 if has_color else 0)
    vertices = values[: num_vertices * vertex_stride].reshape(num_vertices, vertex_stride)
    vertices = vertices[:, :3]

    # 面：正常情况下每个面是 "3 i j k"，共 4 个整数
    face_values = values[num_vertices * vertex_stride :]
    if face_values.size >= num_faces * 4:
        candidate = face_values[: num_faces * 4].reshape(num_faces, 4)
        if np.all(candidate[:, 0] == 3):
            faces = candidate[:, 1:].astype(np.int64)
        else:
            faces = _parse_faces(face_values, num_faces)
    else:
        faces = _parse_faces(face_values, num_faces)

    return vertices, faces


def _parse_faces(face_values, num_faces):
    """处理四边形/多边形面的兜底函数：统一扇形三角化。"""
    faces = []
    pos = 0
    for _ in range(num_faces):
        if pos >= len(face_values):
            break
        k = int(face_values[pos])
        idx = face_values[pos + 1 : pos + 1 + k].astype(np.int64)
        pos += 1 + k
        for i in range(1, k - 1):  # 多边形 -> 三角形扇
            faces.append([idx[0], idx[i], idx[i + 1]])
    return np.asarray(faces, dtype=np.int64)


# ----------------------------------------------------------------------
# 2. 在三角网格表面均匀采样点
# ----------------------------------------------------------------------
def sample_points_from_mesh(vertices, faces, num_points, rng):
    """按三角形面积加权，在 mesh 表面均匀采样 num_points 个点。

    面积越大的三角形被选中的概率越高，这样采样点在整个表面上分布均匀，
    而不是在顶点密集的地方扎堆。
    """
    if len(faces) == 0:
        if len(vertices) == 0:
            raise ValueError("空网格，无法采样")
        idx = rng.choice(len(vertices), size=num_points, replace=True)
        return vertices[idx].astype(np.float32)

    triangles = vertices[faces]                 # (F, 3, 3)
    v0, v1, v2 = triangles[:, 0], triangles[:, 1], triangles[:, 2]

    # 三角形面积 = 0.5 * |(v1-v0) x (v2-v0)|
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    areas = np.maximum(areas, 0.0)

    # 去掉退化三角形（面积为 0）
    valid = areas > 1e-12
    if not np.any(valid):
        idx = rng.choice(len(vertices), size=num_points, replace=True)
        return vertices[idx].astype(np.float32)
    triangles, areas = triangles[valid], areas[valid]

    # 按面积构造累积分布，再用 searchsorted 采样（比 np.random.choice 快）
    cdf = np.cumsum(areas)
    cdf /= cdf[-1]
    face_idx = np.searchsorted(cdf, rng.random(num_points), side="right")
    face_idx = np.clip(face_idx, 0, len(triangles) - 1)

    chosen = triangles[face_idx]                # (N, 3, 3)
    # 三角形内均匀采样的重心坐标
    r1 = np.sqrt(rng.random(num_points))
    r2 = rng.random(num_points)
    points = (
        (1 - r1)[:, None] * chosen[:, 0]
        + (r1 * (1 - r2))[:, None] * chosen[:, 1]
        + (r1 * r2)[:, None] * chosen[:, 2]
    )
    return points.astype(np.float32)


def normalize_points(points):
    """把点云平移到包围盒中心，并缩放到单位球内。

    PointNet 关心形状而不是绝对位置/尺度，归一化后模型更容易训练。
    """
    points = points.astype(np.float32)
    center = (points.min(axis=0) + points.max(axis=0)) * 0.5
    points = points - center
    scale = np.max(np.linalg.norm(points, axis=1))
    points = points / max(float(scale), 1e-8)
    return points


def load_and_sample(file_path, num_points, rng):
    """读取一个 OFF 文件 -> 表面采样 -> 归一化。"""
    vertices, faces = read_off(file_path)
    points = sample_points_from_mesh(vertices, faces, num_points, rng)
    return normalize_points(points)


# ----------------------------------------------------------------------
# 3. 数据增强
# ----------------------------------------------------------------------
def rotate_z(points, angle):
    """绕竖直方向（z 轴）旋转。ModelNet10 的物体是竖直摆放的，绕 z 旋转合理。"""
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    rotation = np.array(
        [[cos_a, -sin_a, 0.0], [sin_a, cos_a, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    return points @ rotation.T


def augment_points(points, rng):
    """训练时的随机增强：旋转、缩放、平移、抖动、打乱点顺序。"""
    points = rotate_z(points, rng.uniform(-np.pi, np.pi))
    points = points * rng.uniform(0.85, 1.15)
    points = points + rng.uniform(-0.05, 0.05, size=3).astype(np.float32)
    jitter = rng.normal(0.0, 0.01, size=points.shape).astype(np.float32)
    points = points + np.clip(jitter, -0.03, 0.03)
    points = points[rng.permutation(len(points))]
    return points.astype(np.float32)


# ----------------------------------------------------------------------
# 4. PyTorch Dataset
# ----------------------------------------------------------------------
class PointCloudDataset(Dataset):
    """读取 prepare_data.py 生成的 .npz 文件。

    npz 中包含:
        points: (N, num_points, 3) float32
        labels: (N,) int64
        ids:    (N,) 字符串（文件名/对象名）
    """

    def __init__(self, npz_path, train=False):
        data = np.load(npz_path, allow_pickle=True)
        self.points = data["points"].astype(np.float32)
        self.labels = data["labels"].astype(np.int64)
        self.ids = data["ids"].astype(str)
        self.train = train

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        points = self.points[index].copy()
        if self.train:
            points = augment_points(points, np.random)

        # PyTorch 的 Conv1d 需要 (C, N)，所以这里转置
        points = torch.from_numpy(points.T)
        label = torch.tensor(self.labels[index], dtype=torch.long)
        return points, label
