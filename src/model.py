"""PointNet 分类模型（Qi et al., CVPR 2017）的简洁 PyTorch 实现。

核心思想：
1. 每个点单独经过共享 MLP 提特征（Conv1d 卷积核大小 1 等价于逐点 MLP）；
2. 用 max pooling 聚合成一个全局特征，因此对点的输入顺序不敏感；
3. 用 T-Net 学习一个变换矩阵，把点云/特征对齐到更规范的空间。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TransformNet(nn.Module):
    """T-Net：输入 (B, k, N) 的点/特征，输出 (B, k, k) 的变换矩阵。"""

    def __init__(self, k):
        super().__init__()
        self.k = k
        self.conv1 = nn.Conv1d(k, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, k * k)
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)

    def forward(self, x):
        batch_size = x.size(0)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = torch.max(x, dim=2)[0]              # (B, 1024)
        x = F.relu(self.bn4(self.fc1(x)))
        x = F.relu(self.bn5(self.fc2(x)))
        x = self.fc3(x).view(batch_size, self.k, self.k)
        # 加上单位矩阵：fc3 初始为 0 时变换矩阵就是 I，训练更稳定
        identity = torch.eye(self.k, device=x.device).unsqueeze(0)
        return x + identity


class PointNetClassifier(nn.Module):
    """PointNet 分类网络。"""

    def __init__(self, num_classes=10, dropout=0.3, use_feature_transform=True):
        super().__init__()
        self.use_feature_transform = use_feature_transform

        # 输入 T-Net：学习 3x3 的旋转/对齐矩阵
        self.input_transform = TransformNet(k=3)

        # 逐点 MLP：3 -> 64 -> 128 -> 1024
        self.conv1 = nn.Conv1d(3, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)

        # 特征 T-Net：对 64 维逐点特征做 64x64 对齐
        self.feature_transform = TransformNet(k=64) if use_feature_transform else None

        # 全局特征之后的分类头
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, num_classes)
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)
        self.dropout = nn.Dropout(dropout)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

        # T-Net 最后一层初始化为 0，使初始变换矩阵 = 单位矩阵（更稳定）
        for net in [self.input_transform] + (
            [self.feature_transform] if self.feature_transform is not None else []
        ):
            nn.init.zeros_(net.fc3.weight)
            nn.init.zeros_(net.fc3.bias)

    def forward(self, x):
        """x: (B, 3, N)，返回 logits, 输入变换矩阵, 特征变换矩阵。"""
        trans_input = self.input_transform(x)           # (B, 3, 3)
        x = torch.bmm(trans_input, x)                   # 对每个点做 3x3 变换

        x = F.relu(self.bn1(self.conv1(x)))             # (B, 64, N)
        trans_feature = None
        if self.feature_transform is not None:
            trans_feature = self.feature_transform(x)   # (B, 64, 64)
            x = torch.bmm(trans_feature, x)

        x = F.relu(self.bn2(self.conv2(x)))             # (B, 128, N)
        x = F.relu(self.bn3(self.conv3(x)))             # (B, 1024, N)

        x = torch.max(x, dim=2)[0]                      # 全局 max pooling -> (B, 1024)

        x = F.relu(self.bn4(self.fc1(x)))
        x = self.dropout(x)
        x = F.relu(self.bn5(self.fc2(x)))
        x = self.dropout(x)
        x = self.fc3(x)
        return x, trans_input, trans_feature


def orthogonal_loss(transform_matrix):
    """正交正则：让 T-Net 输出的矩阵 A 满足 A A^T ≈ I。

    这样变换不会把点云过度拉伸/压扁，能提升泛化能力。
    """
    if transform_matrix is None:
        return torch.tensor(0.0, device="cpu")
    k = transform_matrix.size(1)
    identity = torch.eye(k, device=transform_matrix.device).unsqueeze(0)
    product = torch.bmm(transform_matrix, transform_matrix.transpose(1, 2))
    return ((product - identity) ** 2).sum(dim=(1, 2)).mean()


def count_parameters(model):
    """统计可训练参数数量。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
