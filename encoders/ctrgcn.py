"""CTR-GCN skeleton encoder: a port of the official CTR-GCN implementation.

Original work: the official CTR-GCN code, https://github.com/Uason-Chen/CTR-GCN
(files model/ctrgcn.py, graph/ntu_rgb_d.py and graph/tools.py), accompanying
Y. Chen, Z. Zhang, C. Yuan, B. Li, Y. Deng and W. Hu, "Channel-wise Topology
Refinement Graph Convolution for Skeleton-Based Action Recognition", ICCV 2021.
The original work is licensed under the Creative Commons Attribution-NonCommercial
4.0 International License (CC BY-NC 4.0, https://creativecommons.org/licenses/by-nc/4.0/).
This port is a modified version of it and is distributed under the same licence,
without warranties of any kind.

Changes made to the original code (the computation of the network is unchanged):

* the NTU RGB+D graph with 25 joints (self links, inward and outward links, each
  normalised by in-degree as in graph/tools.py) is built in this file instead of
  being imported from the graph package;
* the ten TCN-GCN blocks are kept in an ``nn.ModuleList`` named ``layers``
  (parameters ``layers.0`` to ``layers.9``) instead of the attributes ``l1`` to
  ``l10``; the released weights use these names;
* ``features()`` returns the 256-dimensional representation: the output of the
  last block averaged over time and joints, then over persons (the input of the
  classification layer ``fc``); ``forward()`` applies dropout and ``fc`` to it;
* ``torch.autograd.Variable`` and the hard-coded ``.cuda()`` call for the
  non-adaptive graph are replaced by a registered buffer, unused attributes and
  helper functions are removed, and a few in-place additions are written as
  ordinary additions.

Input: a tensor of shape (N, C=3, T, V=25, M=2).
"""
import math

import numpy as np
import torch
import torch.nn as nn

FEATURE_DIM = 256

# NTU RGB+D joint graph (1-based joint pairs of the official code)
NUM_NODE = 25
SELF_LINK = [(i, i) for i in range(NUM_NODE)]
INWARD_ORI = [(1, 2), (2, 21), (3, 21), (4, 3), (5, 21), (6, 5), (7, 6),
              (8, 7), (9, 21), (10, 9), (11, 10), (12, 11), (13, 1), (14, 13),
              (15, 14), (16, 15), (17, 1), (18, 17), (19, 18), (20, 19),
              (22, 23), (23, 8), (24, 25), (25, 12)]
INWARD = [(i - 1, j - 1) for (i, j) in INWARD_ORI]
OUTWARD = [(j, i) for (i, j) in INWARD]


def edge2mat(link, n):
    A = np.zeros((n, n))
    for i, j in link:
        A[j, i] = 1
    return A


def normalize_digraph(A):
    Dl = A.sum(0)
    Dn = np.zeros_like(A)
    for i in range(A.shape[0]):
        if Dl[i] > 0:
            Dn[i, i] = Dl[i] ** -1
    return A @ Dn


def ntu_spatial_graph():
    """(3, 25, 25): identity, normalised inward links, normalised outward links."""
    I = edge2mat(SELF_LINK, NUM_NODE)
    In = normalize_digraph(edge2mat(INWARD, NUM_NODE))
    Out = normalize_digraph(edge2mat(OUTWARD, NUM_NODE))
    return np.stack((I, In, Out))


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


class TemporalConv(nn.Module):
    def __init__(self, c_in, c_out, kernel_size, stride=1, dilation=1):
        super().__init__()
        pad = (kernel_size + (kernel_size - 1) * (dilation - 1) - 1) // 2
        self.conv = nn.Conv2d(c_in, c_out, (kernel_size, 1), (stride, 1),
                              (pad, 0), dilation=(dilation, 1))
        self.bn = nn.BatchNorm2d(c_out)

    def forward(self, x):
        return self.bn(self.conv(x))


class MultiScale_TemporalConv(nn.Module):
    def __init__(self, c_in, c_out, kernel_size=5, stride=1, dilations=(1, 2),
                 residual=False, residual_kernel_size=1):
        super().__init__()
        assert c_out % (len(dilations) + 2) == 0
        self.num_branches = len(dilations) + 2
        bc = c_out // self.num_branches
        ks = [kernel_size] * len(dilations)
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c_in, bc, 1), nn.BatchNorm2d(bc), nn.ReLU(inplace=True),
                TemporalConv(bc, bc, k, stride, d))
            for k, d in zip(ks, dilations)])
        self.branches.append(nn.Sequential(
            nn.Conv2d(c_in, bc, 1), nn.BatchNorm2d(bc), nn.ReLU(inplace=True),
            nn.MaxPool2d((3, 1), (stride, 1), (1, 0)), nn.BatchNorm2d(bc)))
        self.branches.append(nn.Sequential(
            nn.Conv2d(c_in, bc, 1, (stride, 1)), nn.BatchNorm2d(bc)))
        if not residual:
            self.residual = lambda x: 0
        elif c_in == c_out and stride == 1:
            self.residual = lambda x: x
        else:
            self.residual = TemporalConv(c_in, c_out, residual_kernel_size, stride)
        self.apply(weights_init)

    def forward(self, x):
        res = self.residual(x)
        out = torch.cat([b(x) for b in self.branches], dim=1)
        return out + res


class CTRGC(nn.Module):
    def __init__(self, c_in, c_out, rel_reduction=8):
        super().__init__()
        if c_in in (3, 9):
            self.rel_channels = 8
        else:
            self.rel_channels = c_in // rel_reduction
        self.conv1 = nn.Conv2d(c_in, self.rel_channels, 1)
        self.conv2 = nn.Conv2d(c_in, self.rel_channels, 1)
        self.conv3 = nn.Conv2d(c_in, c_out, 1)
        self.conv4 = nn.Conv2d(self.rel_channels, c_out, 1)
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
        return torch.einsum('ncuv,nctv->nctu', x1, x3)


class unit_tcn(nn.Module):
    def __init__(self, c_in, c_out, kernel_size=9, stride=1):
        super().__init__()
        pad = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(c_in, c_out, (kernel_size, 1), (stride, 1), (pad, 0))
        self.bn = nn.BatchNorm2d(c_out)
        conv_init(self.conv)
        bn_init(self.bn, 1)

    def forward(self, x):
        return self.bn(self.conv(x))


class unit_gcn(nn.Module):
    def __init__(self, c_in, c_out, A, adaptive=True, residual=True):
        super().__init__()
        self.adaptive = adaptive
        self.num_subset = A.shape[0]
        self.convs = nn.ModuleList([CTRGC(c_in, c_out) for _ in range(self.num_subset)])
        if residual:
            if c_in != c_out:
                self.down = nn.Sequential(nn.Conv2d(c_in, c_out, 1),
                                          nn.BatchNorm2d(c_out))
            else:
                self.down = lambda x: x
        else:
            self.down = lambda x: 0
        if adaptive:
            self.PA = nn.Parameter(torch.from_numpy(A.astype(np.float32)))
        else:
            self.register_buffer("A_buf", torch.from_numpy(A.astype(np.float32)))
        self.alpha = nn.Parameter(torch.zeros(1))
        self.bn = nn.BatchNorm2d(c_out)
        self.relu = nn.ReLU(inplace=True)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                conv_init(m)
            elif isinstance(m, nn.BatchNorm2d):
                bn_init(m, 1)
        bn_init(self.bn, 1e-6)

    def forward(self, x):
        A = self.PA if self.adaptive else self.A_buf
        y = None
        for i in range(self.num_subset):
            z = self.convs[i](x, A[i], self.alpha)
            y = z + y if y is not None else z
        y = self.relu(self.bn(y) + self.down(x))
        return y


class TCN_GCN_unit(nn.Module):
    def __init__(self, c_in, c_out, A, stride=1, residual=True, adaptive=True):
        super().__init__()
        self.gcn1 = unit_gcn(c_in, c_out, A, adaptive=adaptive)
        self.tcn1 = MultiScale_TemporalConv(c_out, c_out, 5, stride, (1, 2))
        self.relu = nn.ReLU(inplace=True)
        if not residual:
            self.residual = lambda x: 0
        elif c_in == c_out and stride == 1:
            self.residual = lambda x: x
        else:
            self.residual = unit_tcn(c_in, c_out, 1, stride)

    def forward(self, x):
        return self.relu(self.tcn1(self.gcn1(x)) + self.residual(x))


class CTRGCN(nn.Module):
    """CTR-GCN with base width 64; ``features()`` gives the 256-dimensional representation."""

    def __init__(self, num_class, c_in=3, num_point=25, num_person=2,
                 drop_out=0, adaptive=True, feat_dim=FEATURE_DIM):
        super().__init__()
        assert feat_dim == FEATURE_DIM, "CTR-GCN with base width 64 yields 256-dimensional features"
        A = ntu_spatial_graph()
        self.num_point = num_point
        self.data_bn = nn.BatchNorm1d(num_person * c_in * num_point)
        b = 64
        self.layers = nn.ModuleList([
            TCN_GCN_unit(c_in, b, A, residual=False, adaptive=adaptive),
            TCN_GCN_unit(b, b, A, adaptive=adaptive),
            TCN_GCN_unit(b, b, A, adaptive=adaptive),
            TCN_GCN_unit(b, b, A, adaptive=adaptive),
            TCN_GCN_unit(b, 2 * b, A, stride=2, adaptive=adaptive),
            TCN_GCN_unit(2 * b, 2 * b, A, adaptive=adaptive),
            TCN_GCN_unit(2 * b, 2 * b, A, adaptive=adaptive),
            TCN_GCN_unit(2 * b, 4 * b, A, stride=2, adaptive=adaptive),
            TCN_GCN_unit(4 * b, 4 * b, A, adaptive=adaptive),
            TCN_GCN_unit(4 * b, 4 * b, A, adaptive=adaptive)])
        self.fc = nn.Linear(4 * b, num_class)
        self.feat_dim = 4 * b
        nn.init.normal_(self.fc.weight, 0, math.sqrt(2. / num_class))
        bn_init(self.data_bn, 1)
        self.drop_out = nn.Dropout(drop_out) if drop_out else (lambda x: x)

    def features(self, x):
        """(N, C, T, V, M) -> (N, 256): global average pooling over time and joints, then the mean over persons."""
        N, C, T, V, M = x.size()
        x = x.permute(0, 4, 3, 1, 2).contiguous().view(N, M * V * C, T)
        x = self.data_bn(x)
        x = x.view(N, M, V, C, T).permute(0, 1, 3, 4, 2).contiguous().view(N * M, C, T, V)
        for layer in self.layers:
            x = layer(x)
        c_new = x.size(1)
        x = x.view(N, M, c_new, -1).mean(3).mean(1)
        return x

    def forward(self, x):
        return self.fc(self.drop_out(self.features(x)))


def build_ctrgcn(num_class):
    """The configuration used for every CTR-GCN encoder trained by the authors (no dropout, adaptive graph)."""
    return CTRGCN(num_class=num_class, feat_dim=FEATURE_DIM, drop_out=0)
