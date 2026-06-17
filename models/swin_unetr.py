import torch.nn as nn
import monai
from monai.networks.nets import SwinUNETR as MonaiSwinUNETR
import inspect

print(f"Current MONAI version: {monai.__version__}")


class SwinUNETR(nn.Module):
    def __init__(self, n_classes, img_size=128, in_channels=2):
        super().__init__()

        # 1. 准备所有可能的参数
        # 注意：loaders.py 默认 crop_depth=32，所以 input_size 是 (32, 128, 128)
        input_size = (32, img_size, img_size)

        # Candidate arguments and possible alternative names
        candidate_args = {
            "img_size": input_size,
            "spatial_size": input_size,  # 某些版本可能叫 spatial_size
            "in_channels": in_channels,
            "out_channels": n_classes,
            "n_classes": n_classes,  # 某些版本可能叫 n_classes
            "feature_size": 24,
            "use_checkpoint": True,
            "spatial_dims": 3
        }

        # 2. 获取当前环境 SwinUNETR 真正支持的参数列表
        sig = inspect.signature(MonaiSwinUNETR.__init__)
        valid_keys = list(sig.parameters.keys())

        # 打印出来看看它的真面目
        print(f"DEBUG: Real arguments of your SwinUNETR: {valid_keys}")

        # 3. 动态过滤：只传它支持的参数
        final_kwargs = {}
        for key, value in candidate_args.items():
            if key in valid_keys:
                final_kwargs[key] = value

        # 4. 初始化
        print(f"DEBUG: Initializing with: {final_kwargs.keys()}")
        try:
            self.swin = MonaiSwinUNETR(**final_kwargs)
        except TypeError as e:
            # 如果自动匹配还是失败（极小概率），尝试最原始的位置参数强行初始化
            print(f"Auto-init failed ({e}), trying positional fallback...")
            # 盲猜顺序：in_channels, out_channels, img_size
            self.swin = MonaiSwinUNETR(in_channels, n_classes, input_size, feature_size=24, use_checkpoint=True,
                                       spatial_dims=3)

    def forward(self, x):
        return self.swin(x)