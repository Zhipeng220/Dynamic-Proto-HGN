import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable


def import_class(name):
    components = name.split('.')
    mod = __import__(components[0])
    for comp in components[1:]:
        mod = getattr(mod, comp)
    return mod


def conv_branch_init(conv, branches):
    weight = conv.weight
    n = weight.size(0)
    k1 = weight.size(1)
    k2 = weight.size(2)
    nn.init.normal_(weight, 0, math.sqrt(2. / (n * k1 * k2 * branches)))
    nn.init.constant_(conv.bias, 0)


def conv_init(conv):
    if conv.weight is not None:
        nn.init.kaiming_normal_(conv.weight, mode='fan_out')
    if conv.bias is not None:
        nn.init.constant_(conv.bias, 0)


def bn_init(bn, scale):
    nn.init.constant_(bn.weight, scale)
    nn.init.constant_(bn.bias, 0)


def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        if hasattr(m, 'weight'):
            nn.init.kaiming_normal_(m.weight, mode='fan_out')
        if hasattr(m, 'bias') and m.bias is not None and isinstance(m.bias, torch.Tensor):
            nn.init.constant_(m.bias, 0)
    elif classname.find('BatchNorm') != -1:
        if hasattr(m, 'weight') and m.weight is not None:
            m.weight.data.normal_(1.0, 0.02)
        if hasattr(m, 'bias') and m.bias is not None:
            m.bias.data.fill_(0)


# =============================================================================
# Basic Modules (TCN, GCN)
# =============================================================================

class TemporalConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dilation=1):
        super(TemporalConv, self).__init__()
        pad = (kernel_size + (kernel_size - 1) * (dilation - 1) - 1) // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(kernel_size, 1),
            padding=(pad, 0),
            stride=(stride, 1),
            dilation=(dilation, 1))

        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return x


class MultiScale_TemporalConv(nn.Module):
    """
    [Refactored for DSA-HGN V7.5]
    Implements a robust Fast-Slow Continuum mechanism (Nested Learning):
    - Fast Stream (Gamma): Dilated Convs + MaxPool (75% channels)
    - Slow Stream (Delta): Low-freq downsampled modeling (25% channels) with Bilinear Upsampling
    - Interaction: 1x1 Fusion Convolution
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size=3,
                 stride=1,
                 dilations=[1, 2, 3, 4],
                 residual=True,
                 residual_kernel_size=1,
                 slow_rate=4):  # 保持 V7.4 配置，默认 slow_rate=4

        super(MultiScale_TemporalConv, self).__init__()

        # 1. 动态通道分配：强制预留约 25% 给 Slow Stream
        self.num_fast_branches = len(dilations) + 2  # dilated_branches + maxpool + 1x1_conv

        slow_channels = out_channels // 4
        fast_total_channels = out_channels - slow_channels

        # 平均分配给 Fast Stream 的各个分支
        per_fast_branch = fast_total_channels // self.num_fast_branches

        # 记录每个 Fast 分支的通道数
        self.split_channels = [per_fast_branch] * self.num_fast_branches
        # 将剩余的通道补给最后一个 Fast 分支，确保总和等于 fast_total_channels
        self.split_channels[-1] += (fast_total_channels - sum(self.split_channels))

        self.branches = nn.ModuleList()

        # ============================================================
        # 2. Fast Stream (Gamma Waves) - High Frequency
        # ============================================================

        # 2.1 Dilated Convolutions Branches (细节捕捉)
        for idx, dilation in enumerate(dilations):
            self.branches.append(nn.Sequential(
                nn.Conv2d(in_channels, self.split_channels[idx], kernel_size=1, padding=0),
                nn.BatchNorm2d(self.split_channels[idx]),
                nn.ReLU(inplace=True),
                TemporalConv(self.split_channels[idx], self.split_channels[idx],
                             kernel_size=kernel_size, stride=stride, dilation=dilation),
            ))

        # 2.2 MaxPool Branch (显著特征捕捉)
        # 使用倒数第二个 split_channels
        self.branches.append(nn.Sequential(
            nn.Conv2d(in_channels, self.split_channels[-2], kernel_size=1, padding=0),
            nn.BatchNorm2d(self.split_channels[-2]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(3, 1), stride=(stride, 1), padding=(1, 0)),
            nn.BatchNorm2d(self.split_channels[-2])
        ))

        # 2.3 1x1 Conv Branch (变换/直通分支)
        # 使用最后一个 split_channels
        self.branches.append(nn.Sequential(
            nn.Conv2d(in_channels, self.split_channels[-1], kernel_size=1, padding=0, stride=(stride, 1)),
            nn.BatchNorm2d(self.split_channels[-1])
        ))

        # ============================================================
        # 3. Slow Stream (Delta Waves) - Low Frequency (Continuum Memory)
        # ============================================================
        self.slow_branch = nn.Sequential(
            nn.Conv2d(in_channels, slow_channels, kernel_size=1, padding=0),
            nn.BatchNorm2d(slow_channels),
            nn.ReLU(inplace=True),
            # Downsample: T -> T/slow_rate (降采样提取长时序上下文)
            nn.AvgPool2d(kernel_size=(slow_rate, 1), stride=(slow_rate, 1)),
            # Context Modeling
            TemporalConv(slow_channels, slow_channels, kernel_size=3, stride=1, dilation=1),
        )
        self.slow_rate = slow_rate

        # ============================================================
        # 4. Interaction & Residual
        # ============================================================
        # [Refactor] 学习快慢流的融合权重 (Interaction / Gating)
        self.fusion_conv = nn.Conv2d(out_channels, out_channels, 1)

        if not residual:
            self.residual = lambda x: 0
        elif (in_channels == out_channels) and (stride == 1):
            self.residual = lambda x: x
        else:
            self.residual = TemporalConv(in_channels, out_channels, kernel_size=residual_kernel_size, stride=stride)

        # 初始化权重
        self.apply(weights_init)

    def forward(self, x):
        # 计算残差 (Residual)
        res = self.residual(x)

        # 1. 执行 Fast Stream 分支
        fast_outs = []
        for branch in self.branches:
            fast_outs.append(branch(x))

        # 2. 执行 Slow Stream 分支
        z_slow = self.slow_branch(x)

        # 3. 对齐 (Continuum Alignment)
        # 获取 Fast Stream 的时间维度 T (因为 stride 可能导致 T 变小)
        target_h = fast_outs[0].size(2)

        if z_slow.size(2) != target_h:
            # [CRITICAL IMPROVEMENT] 使用双线性插值代替最近邻，减少锯齿和噪声，实现平滑调制
            z_slow = F.interpolate(z_slow, size=(target_h, z_slow.size(3)),
                                   mode='bilinear', align_corners=False)

        # 4. 拼接 (Concat)
        out = torch.cat(fast_outs + [z_slow], dim=1)

        # 5. 融合 (Interaction)
        # 允许快慢特征进行加权组合
        out = self.fusion_conv(out)

        # 6. 输出
        # [CRITICAL FIX] 移除 ReLU。
        # 原理：DSA-HGN 的 TCN_GCN_unit 结构是 ReLU(TCN(x) + Residual(x))。
        # 如果这里加了 ReLU，TCN_GCN_unit 就会变成 ReLU(ReLU(x) + x)，导致梯度传播受阻和特征截断。
        return out + res


class CTRGC(nn.Module):
    def __init__(self, in_channels, out_channels, rel_reduction=8, mid_reduction=1):
        super(CTRGC, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        if in_channels == 3 or in_channels == 9:
            self.rel_channels = 8
            self.mid_channels = 16
        else:
            self.rel_channels = in_channels // rel_reduction
            self.mid_channels = in_channels // mid_reduction
        self.conv1 = nn.Conv2d(self.in_channels, self.rel_channels, kernel_size=1)
        self.conv2 = nn.Conv2d(self.in_channels, self.rel_channels, kernel_size=1)
        self.conv3 = nn.Conv2d(self.in_channels, self.out_channels, kernel_size=1)
        self.conv4 = nn.Conv2d(self.rel_channels, self.out_channels, kernel_size=1)
        self.tanh = nn.Tanh()
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                conv_init(m)
            elif isinstance(m, nn.BatchNorm2d):
                bn_init(m, 1)

    def forward(self, x, A=None, alpha=1):
        x1, x2, x3 = self.conv1(x).mean(-2), self.conv2(x).mean(-2), self.conv3(x)
        x1 = self.tanh(x1.unsqueeze(-1) - x2.unsqueeze(-2))
        x1 = self.conv4(x1) * alpha + (A.unsqueeze(0).unsqueeze(0) if A is not None else 0)
        x1 = torch.einsum('ncuv,nctv->nctu', x1, x3)
        return x1


class unit_tcn(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=9, stride=1):
        super(unit_tcn, self).__init__()
        pad = int((kernel_size - 1) / 2)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=(kernel_size, 1), padding=(pad, 0),
                              stride=(stride, 1))

        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=False)
        conv_init(self.conv)
        bn_init(self.bn, 1)

    def forward(self, x):
        x = self.bn(self.conv(x))
        return x


class unit_gcn(nn.Module):
    def __init__(self, in_channels, out_channels, A, coff_embedding=4, adaptive=True, residual=True):
        super(unit_gcn, self).__init__()
        inter_channels = out_channels // coff_embedding
        self.inter_c = inter_channels
        self.out_c = out_channels
        self.in_c = in_channels
        self.adaptive = adaptive
        self.num_subset = A.shape[0]
        self.convs = nn.ModuleList()
        for i in range(self.num_subset):
            self.convs.append(CTRGC(in_channels, out_channels))

        if residual:
            if in_channels != out_channels:
                self.down = nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, 1),
                    nn.BatchNorm2d(out_channels)
                )
            else:
                self.down = lambda x: x
        else:
            self.down = lambda x: 0
        if self.adaptive:
            self.PA = nn.Parameter(torch.from_numpy(A.astype(np.float32)))
        else:
            self.A = Variable(torch.from_numpy(A.astype(np.float32)), requires_grad=False)
        self.alpha = nn.Parameter(torch.zeros(1))
        self.bn = nn.BatchNorm2d(out_channels)
        self.soft = nn.Softmax(-2)
        self.relu = nn.ReLU(inplace=False)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                conv_init(m)
            elif isinstance(m, nn.BatchNorm2d):
                bn_init(m, 1)

        bn_init(self.bn, 1e-5)

    def forward(self, x):
        y = None
        if self.adaptive:
            A = self.PA
        else:
            A = self.A.cuda(x.get_device())
        for i in range(self.num_subset):
            z = self.convs[i](x, A[i], self.alpha)
            y = z + y if y is not None else z
        y = self.bn(y)
        y = y + self.down(x)
        y = self.relu(y)

        return y