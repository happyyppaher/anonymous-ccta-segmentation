import torch.nn as nn
from models.common import UnetEncoder3D, UnetDecoder3D_Att


class CS2Net(nn.Module):
    """
    CS2-Net (Curvilinear Structure Segmentation Network) 复现版
    核心架构: 3D Encoder + 3D Attention Decoder (CBAM)
    """

    def __init__(self, n_classes):
        super().__init__()
        # 使用你 common.py 里现成的 3D Encoder
        self.encoder = UnetEncoder3D(in_channels=2)

        # 使用你 common.py 里现成的带 Attention 的 Decoder
        # UnetDecoder3D_Att 内部已经集成了 CBAM (Channel + Spatial Attention)
        self.decoder = UnetDecoder3D_Att(n_classes)

    def forward(self, x):
        # 1. 编码 (Encoder)
        features = self.encoder(x)

        # 2. 解码 + 注意力 (Decoder with CBAM)
        # features 是一个列表 [x0, x1, x2, x3, x4]
        out = self.decoder(features)

        return out