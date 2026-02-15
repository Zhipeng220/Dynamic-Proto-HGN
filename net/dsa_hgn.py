import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F  # <--- [必须加上这一行]
from .basic_modules import unit_tcn, unit_gcn, weights_init, bn_init, MultiScale_TemporalConv, import_class
from .hypergraph_modules import unit_hypergcn


# 1. 在 imports 之后插入这个新类
class FrequencyChannelFilter(nn.Module):
    """
    [NEW] Frequency-aware Filtering Module
    Uses FFT to learn a low-pass filter to suppress high-frequency noise
    before it enters the Muon optimizer.
    """

    def __init__(self, channels, n_fft=180):
        super(FrequencyChannelFilter, self).__init__()
        # 只处理一半频谱 (Real FFT)
        self.freq_len = n_fft // 2 + 1
        # 可学习的频谱权重，初始化为全1 (允许所有频率通过，让模型自己学)
        # shape: (1, C, F, 1) 用于广播 (N, C, F, V)
        self.spectrum_weight = nn.Parameter(torch.ones(1, channels, self.freq_len, 1), requires_grad=True)

    def forward(self, x):
        # x: (N, C, T, V)
        N, C, T, V = x.size()

        # 1. 转到频域 (Real FFT), dim=2 是时间维度
        # x_fft shape: (N, C, freq_len, V) 复数
        x_fft = torch.fft.rfft(x, dim=2)

        # 2. 准备滤波器权重
        weight = torch.sigmoid(self.spectrum_weight)

        # 动态插值：如果输入的时间长度 T 变化导致 freq_len 不匹配，进行插值
        curr_freq_len = x_fft.size(2)
        if weight.size(2) != curr_freq_len:
            # Permute to (1, 1, C, F_old) for interpolation
            w_in = weight.permute(0, 3, 1, 2)
            w_out = F.interpolate(w_in, size=(C, curr_freq_len), mode='bilinear', align_corners=False)
            # Permute back to (1, C, F_new, 1)
            weight = w_out.permute(0, 2, 3, 1)

        # 3. 频域滤波 (Hadamard product)
        x_fft_filtered = x_fft * weight

        # 4. 转回时域 (Inverse Real FFT)
        x_filtered = torch.fft.irfft(x_fft_filtered, n=T, dim=2)

        # 残差连接：原始信号 + 滤波后的高频抑制信号
        return x + x_filtered


# 2. 找到 class Model(nn.Module): 并完整替换为以下内容：

class Model(nn.Module):
    """
    DSA-HGN V7.5 Backbone (Enhanced)
    Features:
    1. Frequency-aware Filtering (Anti-Aliasing for Muon)
    2. Semantic Prompting Head (Feature Regularization)
    3. Dynamic DropGraph (Overfitting Prevention)
    """

    def __init__(self, num_class=60, num_point=25, num_person=2, graph=None,
                 graph_args=dict(), in_channels=3, drop_out=0, adaptive=True,
                 num_hyperedges=16, use_physical=False,
                 slow_rate=4,
                 base_channels=64, num_stages=10, inflate_stages=[5, 8],
                 down_stages=[5, 8], pretrained=None, data_bn_type='VC',
                 ch_ratio=2, **kwargs):
        super(Model, self).__init__()

        if graph is None:
            raise ValueError('Graph must be specified')
        else:
            Graph = import_class(graph)
            self.graph = Graph(**graph_args)

        A = self.graph.A
        self.num_class = num_class
        self.num_point = num_point

        # Data Batch Normalization
        self.data_bn = nn.BatchNorm1d(num_person * in_channels * num_point)

        # [NEW 1] Frequency Filter
        # 假设 window_size 约为 180 (根据 config)，这只是初始值，代码里有动态插值
        self.freq_filter = FrequencyChannelFilter(in_channels, n_fft=180)

        base_channel = base_channels

        # [NEW 2] Semantic Prompting Head
        # 将视觉特征映射到语义空间，解决特征坍塌
        self.semantic_head = nn.Linear(base_channel * 4, 128)
        # 可学习的语义锚点 (Label Embeddings), 对应 num_class 个类别
        self.semantic_anchors = nn.Parameter(torch.randn(num_class, 128))
        nn.init.orthogonal_(self.semantic_anchors)  # 正交初始化，保证类别间有区分度

        # [FIX] 共享参数字典, 传递 drop_prob
        shared_kwargs = {
            'adaptive': adaptive,
            'num_hyperedges': num_hyperedges,
            'use_physical': use_physical,
            'num_joints': num_point,
            'slow_rate': slow_rate,
            'drop_prob': 0.0,  # [NEW] 开启 20% 的超边 Dropout
            **kwargs
        }

        # 10层网络
        self.l1 = TCN_GCN_unit(in_channels, base_channel, A, residual=False, **shared_kwargs)
        self.l2 = TCN_GCN_unit(base_channel, base_channel, A, **shared_kwargs)
        self.l3 = TCN_GCN_unit(base_channel, base_channel, A, **shared_kwargs)
        self.l4 = TCN_GCN_unit(base_channel, base_channel, A, **shared_kwargs)
        self.l5 = TCN_GCN_unit(base_channel, base_channel * 2, A, stride=2, **shared_kwargs)
        self.l6 = TCN_GCN_unit(base_channel * 2, base_channel * 2, A, **shared_kwargs)
        self.l7 = TCN_GCN_unit(base_channel * 2, base_channel * 2, A, **shared_kwargs)
        self.l8 = TCN_GCN_unit(base_channel * 2, base_channel * 4, A, stride=2, **shared_kwargs)
        self.l9 = TCN_GCN_unit(base_channel * 4, base_channel * 4, A, **shared_kwargs)
        self.l10 = TCN_GCN_unit(base_channel * 4, base_channel * 4, A, **shared_kwargs)

        # Classification Head
        self.fc = nn.Linear(base_channel * 4, num_class)
        nn.init.normal_(self.fc.weight, 0, math.sqrt(2. / num_class))

        bn_init(self.data_bn, 1)

        if drop_out:
            self.drop_out = nn.Dropout(drop_out)
        else:
            self.drop_out = lambda x: x

    def forward(self, x, drop=False, return_features=False):
        # 仅替换NaN,不截断数值范围
        x = torch.nan_to_num(x, nan=0.0)

        # 兼容性处理
        if len(x.shape) == 3:
            N, T, VC = x.shape
            x = x.view(N, T, self.num_point, -1).permute(0, 3, 1, 2).contiguous().unsqueeze(-1)

        N, C, T, V, M = x.size()

        # 数据预处理与归一化
        x = x.permute(0, 4, 3, 1, 2).contiguous().view(N, M * V * C, T)
        x = self.data_bn(x)
        x = x.view(N, M, V, C, T).permute(0, 1, 3, 4, 2).contiguous().view(N * M, C, T, V)

        # [NEW 1] Apply Frequency Filtering
        # 在进入深层网络前滤除高频噪声
        x = self.freq_filter(x)

        # 通过 10 层 TCN-GCN 单元
        x = self.l1(x)
        x = self.l2(x)
        x = self.l3(x)
        x = self.l4(x)
        x = self.l5(x)
        x = self.l6(x)
        x = self.l7(x)
        x = self.l8(x)
        x = self.l9(x)
        z = self.l10(x)

        # 全局平均池化
        c_new = z.size(1)
        x_gap = z.view(N, M, c_new, -1)
        x_gap = x_gap.mean(3).mean(1)

        # Dropout
        features_before_drop = x_gap
        x_out = self.drop_out(x_gap)

        # [NEW 2] Semantic Logic
        # 仅在训练且非 return_features 模式下计算语义 Logits
        semantic_logits = None
        if self.training and not return_features:
            # 投影到语义空间 (N, 128)
            vis_sem = self.semantic_head(features_before_drop)
            vis_sem = F.normalize(vis_sem, p=2, dim=1)

            # 获取语义锚点 (num_class, 128)
            anchors = F.normalize(self.semantic_anchors, p=2, dim=1)

            # 计算相似度 (N, num_class)
            semantic_logits = torch.matmul(vis_sem, anchors.T)

        if return_features:
            return x_out, z

        if drop:
            return features_before_drop, x_out
        else:
            # 正常训练/推理流程
            cls_out = self.fc(x_out)

            # [关键检查点] 必须有这个判断
            if self.training:
                # 训练模式：必须返回 tuple
                return cls_out, semantic_logits
            else:
                # 测试模式：只返回 logits
                return cls_out

class TCN_GCN_unit(nn.Module):
    """
    TCN-GCN融合单元
    [V5修复] 正确传递use_physical和num_joints参数到超图模块
    [V7.3 Update] Reduced slow_rate default from 8 to 4 for better dynamic response
    """

    def __init__(self, in_channels, out_channels, A, stride=1, residual=True,
                 adaptive=True, kernel_size=5, dilations=[1, 2],
                 num_hyperedges=16, use_physical=False, num_joints=None,
                 slow_rate=4, # [FIX 3] Changed from 8 to 4
                 **kwargs):
        super(TCN_GCN_unit, self).__init__()

        # 1. 标准GCN分支
        self.gcn1 = unit_gcn(in_channels, out_channels, A, adaptive=adaptive)

        # 2. 超图GCN分支
        self.hypergcn1 = unit_hypergcn(
            in_channels, out_channels,
            num_hyperedges=num_hyperedges,
            use_physical=use_physical,
            num_joints=num_joints,
            **kwargs
        )

        # 3. 自适应门控融合
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(in_channels, 1, 1),
            nn.Sigmoid()
        )

        # 4. 多尺度时间卷积 [Modified]
        self.tcn1 = MultiScale_TemporalConv(
            out_channels, out_channels,
            kernel_size=kernel_size, stride=stride,
            dilations=dilations, residual=False,
            slow_rate=slow_rate # [NEW] Pass slow_rate to TCN
        )

        self.relu = nn.ReLU(inplace=False)

        # 5. 残差连接
        if not residual:
            self.residual = lambda x: 0
        elif (in_channels == out_channels) and (stride == 1):
            self.residual = lambda x: x
        else:
            self.residual = unit_tcn(in_channels, out_channels, kernel_size=1, stride=stride)

    def forward(self, x):
        z_gcn = self.gcn1(x)
        z_hyp = self.hypergcn1(x)

        # 自适应融合
        alpha = self.gate(x)
        z_fused = alpha * z_gcn + (1 - alpha) * z_hyp

        y = self.relu(self.tcn1(z_fused) + self.residual(x))
        return y


# 文件: net/dsa_hgn.py

class Model(nn.Module):
    """
    DSA-HGN V7.5 Backbone (Final Fix)
    Features:
    1. Frequency-aware Filtering (Anti-Aliasing for Muon)
    2. Semantic Prompting Head (Feature Regularization)
    3. Dynamic DropGraph (Overfitting Prevention)
    """

    def __init__(self, num_class=60, num_point=25, num_person=2, graph=None,
                 graph_args=dict(), in_channels=3, drop_out=0, adaptive=True,
                 num_hyperedges=16, use_physical=False,
                 slow_rate=4,
                 base_channels=64, num_stages=10, inflate_stages=[5, 8],
                 down_stages=[5, 8], pretrained=None, data_bn_type='VC',
                 ch_ratio=2, **kwargs):
        super(Model, self).__init__()

        if graph is None:
            raise ValueError('Graph must be specified')
        else:
            Graph = import_class(graph)
            self.graph = Graph(**graph_args)

        A = self.graph.A
        self.num_class = num_class
        self.num_point = num_point

        # Data Batch Normalization
        self.data_bn = nn.BatchNorm1d(num_person * in_channels * num_point)

        # [NEW 1] Frequency Filter (这就是之前报错缺失的部分)
        # 假设 window_size 约为 180
        self.freq_filter = FrequencyChannelFilter(in_channels, n_fft=180)

        base_channel = base_channels

        # [NEW 2] Semantic Prompting Head
        # 将视觉特征映射到语义空间
        self.semantic_head = nn.Linear(base_channel * 4, 128)
        # 可学习的语义锚点
        self.semantic_anchors = nn.Parameter(torch.randn(num_class, 128))
        nn.init.orthogonal_(self.semantic_anchors)

        # [FIX] 共享参数字典, 传递 drop_prob
        shared_kwargs = {
            'adaptive': adaptive,
            'num_hyperedges': num_hyperedges,
            'use_physical': use_physical,
            'num_joints': num_point,
            'slow_rate': slow_rate,
            'drop_prob': 0.2,  # [NEW] 开启 20% 的超边 Dropout
            **kwargs
        }

        # 10层网络
        self.l1 = TCN_GCN_unit(in_channels, base_channel, A, residual=False, **shared_kwargs)
        self.l2 = TCN_GCN_unit(base_channel, base_channel, A, **shared_kwargs)
        self.l3 = TCN_GCN_unit(base_channel, base_channel, A, **shared_kwargs)
        self.l4 = TCN_GCN_unit(base_channel, base_channel, A, **shared_kwargs)
        self.l5 = TCN_GCN_unit(base_channel, base_channel * 2, A, stride=2, **shared_kwargs)
        self.l6 = TCN_GCN_unit(base_channel * 2, base_channel * 2, A, **shared_kwargs)
        self.l7 = TCN_GCN_unit(base_channel * 2, base_channel * 2, A, **shared_kwargs)
        self.l8 = TCN_GCN_unit(base_channel * 2, base_channel * 4, A, stride=2, **shared_kwargs)
        self.l9 = TCN_GCN_unit(base_channel * 4, base_channel * 4, A, **shared_kwargs)
        self.l10 = TCN_GCN_unit(base_channel * 4, base_channel * 4, A, **shared_kwargs)

        # Classification Head
        self.fc = nn.Linear(base_channel * 4, num_class)
        nn.init.normal_(self.fc.weight, 0, math.sqrt(2. / num_class))

        bn_init(self.data_bn, 1)

        if drop_out:
            self.drop_out = nn.Dropout(drop_out)
        else:
            self.drop_out = lambda x: x

    def forward(self, x, drop=False, return_features=False):
        # 仅替换NaN,不截断数值范围
        x = torch.nan_to_num(x, nan=0.0)

        # 兼容性处理
        if len(x.shape) == 3:
            N, T, VC = x.shape
            x = x.view(N, T, self.num_point, -1).permute(0, 3, 1, 2).contiguous().unsqueeze(-1)

        N, C, T, V, M = x.size()

        # 数据预处理与归一化
        x = x.permute(0, 4, 3, 1, 2).contiguous().view(N, M * V * C, T)
        x = self.data_bn(x)
        x = x.view(N, M, V, C, T).permute(0, 1, 3, 4, 2).contiguous().view(N * M, C, T, V)

        # [NEW 1] Apply Frequency Filtering (现在 __init__ 里有了，这里就不会报错了)
        x = self.freq_filter(x)

        # 通过 10 层 TCN-GCN 单元
        x = self.l1(x)
        x = self.l2(x)
        x = self.l3(x)
        x = self.l4(x)
        x = self.l5(x)
        x = self.l6(x)
        x = self.l7(x)
        x = self.l8(x)
        x = self.l9(x)
        z = self.l10(x)

        # 全局平均池化
        c_new = z.size(1)
        x_gap = z.view(N, M, c_new, -1)
        x_gap = x_gap.mean(3).mean(1)

        # Dropout
        features_before_drop = x_gap
        x_out = self.drop_out(x_gap)

        # =======================================================
        # [NEW 2] Semantic Logic (语义计算逻辑)
        # =======================================================
        semantic_logits = None
        if self.training and not return_features:
            # 1. 投影
            vis_sem = self.semantic_head(features_before_drop)
            vis_sem = F.normalize(vis_sem, p=2, dim=1)
            # 2. 锚点
            anchors = F.normalize(self.semantic_anchors, p=2, dim=1)
            # 3. 相似度
            semantic_logits = torch.matmul(vis_sem, anchors.T)

        if return_features:
            return x_out, z

        if drop:
            return features_before_drop, x_out
        else:
            # 正常训练/推理流程
            cls_out = self.fc(x_out)

            # 训练模式下返回 Tuple
            if self.training:
                return cls_out, semantic_logits
            else:
                return cls_out

class ChannelDifferentialBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.diff_conv = nn.Sequential(
            nn.Conv2d(in_channels - 1, in_channels, kernel_size=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x_diff = x[:, 1:, :, :] - x[:, :-1, :, :]
        out = self.diff_conv(x_diff)
        return out


class DualBranchDSA_HGN(nn.Module):
    def __init__(self, num_class=60, num_point=25, num_person=2, graph=None,
                 graph_args=dict(), in_channels=3, **kwargs):
        super().__init__()

        self.st_branch = Model(
            num_class=num_class, num_point=num_point, num_person=num_person,
            graph=graph, graph_args=graph_args, in_channels=in_channels, **kwargs
        )

        self.diff_prep = ChannelDifferentialBlock(in_channels)
        self.diff_branch = Model(
            num_class=num_class, num_point=num_point, num_person=num_person,
            graph=graph, graph_args=graph_args, in_channels=in_channels, **kwargs
        )

        base_channel = kwargs.get('base_channels', 64)
        feature_dim = base_channel * 4

        self.fusion_fc = nn.Linear(feature_dim * 2, num_class)

    def forward(self, x, drop=False, return_features=False):
        x_st = x

        N, C, T, V, M = x.shape
        x_reshaped = x.permute(0, 4, 1, 2, 3).contiguous().view(N * M, C, T, V)
        x_diff = self.diff_prep(x_reshaped)
        x_diff = x_diff.view(N, M, C, T, V).permute(0, 2, 3, 4, 1).contiguous()

        feat_st, z_st = self.st_branch(x_st, return_features=True)
        feat_diff, z_diff = self.diff_branch(x_diff, return_features=True)

        feat_fused = torch.cat([feat_st, feat_diff], dim=1)

        if return_features:
            return feat_fused, z_st

        out = self.fusion_fc(feat_fused)
        return out


class HypergraphAttentionFusion(nn.Module):
    def __init__(self, in_channels, num_streams=4):
        super().__init__()
        self.num_streams = num_streams

        self.attn_conv = nn.Sequential(
            nn.Linear(in_channels * num_streams, in_channels * num_streams // 2),
            nn.ReLU(),
            nn.Linear(in_channels * num_streams // 2, num_streams),
            nn.Softmax(dim=1)
        )

    def forward(self, features_list):
        features_stack = torch.stack(features_list, dim=1)
        features_cat = torch.cat(features_list, dim=1)

        attn_weights = self.attn_conv(features_cat)

        attn_weights = attn_weights.unsqueeze(-1)
        fused_feature = (features_stack * attn_weights).sum(dim=1)

        return fused_feature, attn_weights


class MultiStreamDSA_HGN(nn.Module):
    def __init__(self, model_args, num_class=14, streams=['joint', 'bone', 'joint_motion', 'bone_motion']):
        super().__init__()
        self.streams = streams
        self.num_streams = len(streams)

        self.backbones = nn.ModuleList([
            DualBranchDSA_HGN(num_class=num_class, **model_args)
            for _ in range(self.num_streams)
        ])

        base_channel = model_args.get('base_channels', 64)
        feature_dim = base_channel * 4 * 2

        self.hafm = HypergraphAttentionFusion(feature_dim, num_streams=self.num_streams)
        self.fc = nn.Linear(feature_dim, num_class)

        self.bone_pairs = []
        if 'graph' in model_args:
            Graph = import_class(model_args['graph'])
            graph_args = model_args.get('graph_args', {})
            graph = Graph(**graph_args)
            if hasattr(graph, 'inward'):
                self.bone_pairs = graph.inward
            else:
                print("Warning: Graph does not have 'inward' attribute. Bone stream will be zero.")

    def forward(self, x_joint):
        inputs = []
        inputs.append(x_joint)

        x_bone = None
        if self.num_streams > 1:
            x_bone = torch.zeros_like(x_joint)
            if self.bone_pairs:
                for v1, v2 in self.bone_pairs:
                    x_bone[:, :, :, v1, :] = x_joint[:, :, :, v1, :] - x_joint[:, :, :, v2, :]
            inputs.append(x_bone)

        if self.num_streams > 2:
            x_jm = torch.zeros_like(x_joint)
            x_jm[:, :, :-1, :, :] = x_joint[:, :, 1:, :, :] - x_joint[:, :, :-1, :, :]
            inputs.append(x_jm)

        if self.num_streams > 3:
            if x_bone is None:
                x_bone = torch.zeros_like(x_joint)
                if self.bone_pairs:
                    for v1, v2 in self.bone_pairs:
                        x_bone[:, :, :, v1, :] = x_joint[:, :, :, v1, :] - x_joint[:, :, :, v2, :]

            x_bm = torch.zeros_like(x_bone)
            x_bm[:, :, :-1, :, :] = x_bone[:, :, 1:, :, :] - x_bone[:, :, :-1, :, :]
            inputs.append(x_bm)

        features = []
        for i, backbone in enumerate(self.backbones):
            if i < len(inputs):
                feat, _ = backbone(inputs[i], return_features=True)
                features.append(feat)

        fused_feat, attn = self.hafm(features)
        out = self.fc(fused_feat)

        return out