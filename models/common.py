import torch
import torch.nn as nn
from .models_blocks import CNeXtBlock, CNeXtStem, CNeXtDownSample, ResBlock, ConvNormAct, ResBlockDP, TransformerBlock, \
    SPPF, C3, UnetBlock, UnetDown, UnetUpBlock, UnetBlock3D, UnetDown3D, UnetUpBlock3D, CNeXtUpSample
from .utility_blocks import SelfAttentionModule, PatchMerging, PatchExpanding, LayerNorm, SelfAttentionModuleFC, \
    SelfAttentionModuleLin


# ==========================================================================================
# 1. 辅助类 (Dummy)
# ==========================================================================================
class Dummy(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = ConvNormAct(3, 64, 6, 2, 2)
        self.a = ConvNormAct(64, 128, 6, 2, 2)
        self.b = ConvNormAct(128, 256, 6, 2, 2)
        self.start_h = (80 - 64) // 2  # 8
        self.start_w = (80 - 64) // 2  # 8

    def forward(self, x):
        x = self.b(self.a(self.stem(x)))
        return x[:, :, self.start_h:self.start_h + 64, self.start_w:self.start_w + 64]


# ==========================================================================================
# 2. 新增模块：双重注意力机制 (Res-CBAM - 3D Version)
#    🌟 关键修改：加入了残差连接，防止训练初期特征崩塌
# ==========================================================================================

class ChannelAttention(nn.Module):
    """通道注意力：让网络自动判断哪些 Channel 是血管特征，哪些是噪声"""

    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.max_pool = nn.AdaptiveMaxPool3d(1)

        self.fc1 = nn.Conv3d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv3d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    """空间注意力：让网络自动聚焦于血管的空间位置，忽略背景"""

    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv3d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv1(x))


class CBAM(nn.Module):
    """Convolutional Block Attention Module (3D)"""

    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        # 1. 计算通道注意力
        out = x * self.ca(x)
        # 2. 计算空间注意力
        result = out * self.sa(out)

        # 🌟 [关键修改]：返回 x + result (残差连接)
        # 这样即使 attention 初始化不好，原始特征 x 也能传过去
        return x + result


# ==========================================================================================
# 3. 原有基础模块 (UnetEncoder, UnetDecoder, UNet)
# ==========================================================================================

class UnetEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.in_ch = 2
        self.ch_dims = [32, 64, 128, 256, 512]
        self.dropout = [0.05, 0.1, 0.2, 0.3, 0.5]
        self.stem = UnetBlock(self.in_ch, self.ch_dims[0], self.dropout[0])
        self.down1 = UnetDown(self.ch_dims[0], self.ch_dims[1], self.dropout[0])
        self.down2 = UnetDown(self.ch_dims[1], self.ch_dims[2], self.dropout[0])
        self.down3 = UnetDown(self.ch_dims[2], self.ch_dims[3], self.dropout[0])
        self.down4 = UnetDown(self.ch_dims[3], self.ch_dims[4], self.dropout[0])

    def forward(self, x):
        x0 = self.stem(x)
        x1 = self.down1(x0)
        x2 = self.down2(x1)
        x3 = self.down3(x2)
        x4 = self.down4(x3)
        return x0, x1, x2, x3, x4


class UnetDecoder(nn.Module):
    def __init__(self, n_classes=3):
        super().__init__()
        self.ch_dims = [32, 64, 128, 256, 512]
        self.n_classes = n_classes
        self.up1 = UnetUpBlock(self.ch_dims[4], self.ch_dims[3], dropout_p=0.0)
        self.up2 = UnetUpBlock(self.ch_dims[3], self.ch_dims[2], dropout_p=0.0)
        self.up3 = UnetUpBlock(self.ch_dims[2], self.ch_dims[1], dropout_p=0.0)
        self.up4 = UnetUpBlock(self.ch_dims[1], self.ch_dims[0], dropout_p=0.0)
        self.out_conv = nn.Conv2d(self.ch_dims[0], self.n_classes, 1, 1)

    def forward(self, features):
        x0, x1, x2, x3, x4 = features
        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        x = self.up4(x, x0)
        out = self.out_conv(x)
        return out


class UNet(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.encoder = UnetEncoder()
        self.decoder = UnetDecoder(n_classes)

    def forward(self, x):
        features = self.encoder(x)
        out = self.decoder(features)
        return out


# ==========================================================================================
# 4. 3D 模块 (Encoder 和 带 Attention 的 Decoder)
# ==========================================================================================

class UnetEncoder3D(nn.Module):
    def __init__(self, in_channels=2):
        super().__init__()
        self.in_ch = in_channels
        self.ch_dims = [32, 64, 128, 256, 512]
        self.dropout = [0.05, 0.1, 0.2, 0.3, 0.5]
        self.stem = UnetBlock3D(self.in_ch, self.ch_dims[0], self.dropout[0])
        self.down1 = UnetDown3D(self.ch_dims[0], self.ch_dims[1], self.dropout[0])
        self.down2 = UnetDown3D(self.ch_dims[1], self.ch_dims[2], self.dropout[0])
        self.down3 = UnetDown3D(self.ch_dims[2], self.ch_dims[3], self.dropout[0])
        self.down4 = UnetDown3D(self.ch_dims[3], self.ch_dims[4], self.dropout[0])

    def forward(self, x):
        x0 = self.stem(x)
        x1 = self.down1(x0)
        x2 = self.down2(x1)
        x3 = self.down3(x2)
        x4 = self.down4(x3)
        return x0, x1, x2, x3, x4


class UnetDecoder3D(nn.Module):
    """原始 Decoder，保留以备不时之需"""

    def __init__(self, n_classes=3):
        super().__init__()
        self.ch_dims = [32, 64, 128, 256, 512]
        self.n_classes = n_classes
        self.up1 = UnetUpBlock3D(self.ch_dims[4], self.ch_dims[3], dropout_p=0.0)
        self.up2 = UnetUpBlock3D(self.ch_dims[3], self.ch_dims[2], dropout_p=0.0)
        self.up3 = UnetUpBlock3D(self.ch_dims[2], self.ch_dims[1], dropout_p=0.0)
        self.up4 = UnetUpBlock3D(self.ch_dims[1], self.ch_dims[0], dropout_p=0.0)
        self.out_conv = nn.Conv3d(self.ch_dims[0], self.n_classes, 1, 1)

    def forward(self, features):
        x0, x1, x2, x3, x4 = features
        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        x = self.up4(x, x0)
        out = self.out_conv(x)
        return out


class UnetDecoder3D_Att(nn.Module):
    """
    带 CBAM 注意力机制的 Decoder
    """

    def __init__(self, n_classes=3):
        super().__init__()
        self.ch_dims = [32, 64, 128, 256, 512]
        self.n_classes = n_classes

        # 上采样模块
        self.up1 = UnetUpBlock3D(self.ch_dims[4], self.ch_dims[3], dropout_p=0.0)
        self.up2 = UnetUpBlock3D(self.ch_dims[3], self.ch_dims[2], dropout_p=0.0)
        self.up3 = UnetUpBlock3D(self.ch_dims[2], self.ch_dims[1], dropout_p=0.0)
        self.up4 = UnetUpBlock3D(self.ch_dims[1], self.ch_dims[0], dropout_p=0.0)

        # 🌟 新增：CBAM 注意力模块
        self.att1 = CBAM(self.ch_dims[3])  # 256
        self.att2 = CBAM(self.ch_dims[2])  # 128
        self.att3 = CBAM(self.ch_dims[1])  # 64
        self.att4 = CBAM(self.ch_dims[0])  # 32

        self.out_conv = nn.Conv3d(self.ch_dims[0], self.n_classes, 1, 1)

    def forward(self, features):
        x0, x1, x2, x3, x4 = features
        # 1. 第一层上采样 + 注意力残差修正
        x = self.up1(x4, x3)
        x = self.att1(x)

        # 2. 第二层
        x = self.up2(x, x2)
        x = self.att2(x)

        # 3. 第三层
        x = self.up3(x, x1)
        x = self.att3(x)

        # 4. 第四层
        x = self.up4(x, x0)
        x = self.att4(x)

        out = self.out_conv(x)
        return out


# ==========================================================================================
# 5. 补回丢失的 UNetBig, ConvBlock, ConvNeXt 等类 (解决 ImportError)
# ==========================================================================================

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ConvBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.conv1(x);
        x = self.bn1(x);
        x = self.relu(x)
        x = self.conv2(x);
        x = self.bn2(x);
        x = self.relu(x)
        return x


class UNetBig(nn.Module):
    def __init__(self, n_classes=2, features=[64, 128, 256, 512]):
        super().__init__()
        in_channels = 2
        self.name = 'UnetBig'
        self.encoder = nn.ModuleList();
        self.decoder = nn.ModuleList();
        self.dw = nn.ModuleList()
        self.stem = ConvBlock(in_channels, features[0])
        for feature in features:
            self.encoder.append(ConvBlock(feature, feature))
            self.dw.append(nn.Conv2d(feature, 2 * feature, 3, 2, 1))
        self.bottleneck = ConvBlock(features[-1] * 2, features[-1] * 2)
        for feature in reversed(features):
            self.decoder.append(nn.ConvTranspose2d(feature * 2, feature, kernel_size=2, stride=2))
            self.decoder.append(ConvBlock(feature * 2, feature))
        self.final_conv = nn.Conv2d(features[0], n_classes, kernel_size=1)

    def forward(self, x):
        encodings = []
        x = self.stem(x)
        for layer, dw in zip(self.encoder, self.dw):
            x = layer(x) + x;
            encodings.append(x);
            x = dw(x)
        x = self.bottleneck(x)
        for i in range(0, len(self.decoder), 2):
            x = self.decoder[i](x)
            enc = encodings[-(i // 2 + 1)]
            x = torch.cat((enc, x), dim=1)
            x = self.decoder[i + 1](x)
        return self.final_conv(x)


class ConvNeXtEncoder(nn.Module):
    def __init__(self, model_type='T', drop_path=0.1, layer_scale_init_value=1e-6):
        super().__init__()
        if model_type == 'T':
            self.B = [3, 3, 9, 3];
            self.C = [96, 192, 384, 768]
        else:
            self.B = [3, 3, 27, 3]
        if model_type == 'S':
            self.C = [96, 192, 384, 768]
        elif model_type == 'B':
            self.C = [128, 385, 768, 1024]
        elif model_type == 'L':
            self.C = [192, 384, 768, 1536]
        elif model_type == 'XL':
            self.C = [256, 512, 1024, 2048]
        self.stem = CNeXtStem(2, self.C[0], k=2, s=2)
        self.norm = nn.ModuleList([LayerNorm(self.C[i]) for i in range(3)])
        self.S = nn.ModuleList(
            [nn.Sequential(*(CNeXtBlock(self.C[i], drop_path=drop_path, layer_scale_init_value=layer_scale_init_value)
                             for _ in range(self.B[i]))) for i in range(4)])
        self.DownSample = nn.ModuleList([CNeXtDownSample(self.C[i], self.C[i + 1], 2, 2, 0) for i in range(3)])

    def forward(self, x):
        x = self.stem(x);
        x = self.S[0](x);
        x0 = self.norm[0](x)
        x = self.DownSample[0](x0);
        x = self.S[1](x);
        x1 = self.norm[1](x)
        x = self.DownSample[1](x1);
        x = self.S[2](x);
        x2 = self.norm[2](x)
        x = self.DownSample[2](x2);
        x = self.S[3](x)
        return x, x2, x1, x0


class ConvNeXtDecoder(nn.Module):
    def __init__(self, n_classes=2, model_type='T', drop_path=0., layer_scale_init_value=1e-6):
        super().__init__()
        if model_type == 'T':
            self.B = [3, 3, 3, 3];
            self.C = list(reversed([96, 192, 384, 768]))
        else:
            self.B = list(reversed([3, 3, 27, 3]))
        if model_type == 'S':
            self.C = list(reversed([96, 192, 384, 768]))
        elif model_type == 'B':
            self.C = list(reversed([128, 385, 768, 1024]))
        elif model_type == 'L':
            self.C = list(reversed([192, 384, 768, 1536]))
        elif model_type == 'XL':
            self.C = list(reversed([256, 512, 1024, 2048]))
        self.S = nn.ModuleList(
            [nn.Sequential(*(CNeXtBlock(self.C[i], drop_path=drop_path, layer_scale_init_value=layer_scale_init_value)
                             for _ in range(self.B[i]))) for i in range(1, 4, 1)])
        self.Up = nn.ModuleList([CNeXtUpSample(self.C[i], self.C[i + 1], 2, 2, 0) for i in range(0, 3, 1)])
        self.head = nn.Sequential(LayerNorm(self.C[-1]),
                                  nn.ConvTranspose2d(self.C[-1], self.C[-1] // 4, 2, 2, 0, bias=False),
                                  CNeXtBlock(self.C[-1] // 4, drop_path=drop_path,
                                             layer_scale_init_value=layer_scale_init_value),
                                  LayerNorm(self.C[-1] // 4), nn.Conv2d(self.C[-1] // 4, n_classes, kernel_size=1))

    def forward(self, x):
        x, x2, x1, x0 = x
        x = self.Up[0]((x, x2));
        x = self.S[0](x)
        x = self.Up[1]((x, x1));
        x = self.S[1](x)
        x = self.Up[2]((x, x0));
        x = self.S[2](x)
        return self.head(x)


class ConvNeXtUnet(nn.Module):
    def __init__(self, n_classes=2, model_type='T', drop_path=0., layer_scale_init_value=1e-6):
        super().__init__()
        self.name = 'ConvNeXtUnet'
        self.encoder = ConvNeXtEncoder(model_type, drop_path=0.1, layer_scale_init_value=layer_scale_init_value)
        self.decoder = ConvNeXtDecoder(n_classes, model_type, drop_path, layer_scale_init_value)

    def forward(self, x):
        return self.decoder(self.encoder(x))


# ==========================================================================================
# 6. 主模型：多任务 + 注意力机制 (UNet3D_MTL) & UNet3D
# ==========================================================================================

class UNet3D_MTL(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.name = 'Unet3D_MTL'
        self.encoder = UnetEncoder3D(in_channels=2)

        # =====================================================================
        # 💡 切换开关：通过注释/取消注释以下两行，来控制是否加入注意力机制！
        # =====================================================================

        # 【选项 A：纯多任务 (无注意力)】 -> 测表格第 2 行 "Multi-Task" 时打开这个
        #self.decoder = UnetDecoder3D(n_classes)

        # 【Option B: multi-task + dual attention】 -> enable this for the core method "Res-DAMT"
        self.decoder = UnetDecoder3D_Att(n_classes)

        # =====================================================================

        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.cls_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, 2)
        )

    def forward(self, x):
        features = self.encoder(x)
        bottleneck = features[-1]
        seg_out = self.decoder(features)
        cls_feat = self.avgpool(bottleneck)
        cls_out = self.cls_head(cls_feat)
        return seg_out, cls_out


class UNet3D(nn.Module):
    def __init__(self, n_classes, in_channels=2):
        super().__init__()
        self.name = 'Unet'
        self.encoder = UnetEncoder3D(in_channels=in_channels)
        self.decoder = UnetDecoder3D(n_classes)  # 普通 UNet3D 用普通 Decoder 即可，也可换 Att

    def forward(self, x):
        features = self.encoder(x)
        out = self.decoder(features)
        return out