import os
import numpy as np
import random
import warnings
import torch
from pathlib import Path
import json
import logging
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm


# Logger and utility functions are kept in this file.
# The following implementation provides the complete training wrapper.

def init_logger():
    logger = logging.getLogger("my_new_logger")
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter("")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False
    return logger


my_logger = init_logger()
TQDM_BAR_FORMAT = '{l_bar}{bar:10}{r_bar}'


def random_state(seed=36):
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['MPLCONFIGDIR'] = os.getcwd() + '/configs/'
    warnings.simplefilter(action='ignore', category=UserWarning)
    warnings.simplefilter(action='ignore', category=FutureWarning)
    warnings.simplefilter(action='ignore', category=Warning)
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def integer_division(a: int, b: int, floor=False):
    if floor:
        return a // b
    else:
        return a // b + 1


def increment_path(folder="runs", name="exp", exist_ok=False, sep=''):
    path = Path(folder) / name
    if path.exists() and not exist_ok:
        path, suffix = (path.with_suffix(''), path.suffix) if path.is_file() else (path, '')
        for n in range(2, 9999):
            p = f'{path}{sep}{n}{suffix}'
            if not os.path.exists(p): break
        path = Path(p)
    if not os.path.isdir(path): os.mkdir(path)
    print(f"saving folder is {path}")
    return path


def json_from_parser(parser_args, save_path, name="arguments.json"):
    args_dict = vars(parser_args)
    save_path = save_path / name
    with open(save_path, 'w') as json_file:
        json.dump(args_dict, json_file, indent=2)


def check_load_model(model, backbone_weights, my_logger):
    assert isinstance(model, nn.Module)

    if not backbone_weights:
        return model
    else:
        my_logger.info(f'loading pretrained weights from {backbone_weights}')
        # [修复] 添加 weights_only=False 以兼容 PyTorch 2.6+
        old = torch.load(backbone_weights, map_location='cpu', weights_only=False)

        # 提取 state_dict
        if isinstance(old, nn.Module):
            old_state = old.state_dict()
        elif isinstance(old, dict) and 'state_dict' in old:
            old_state = old['state_dict']
        elif isinstance(old, dict) and 'model' in old:
            old_state = old['model']
        else:
            old_state = old

        # 过滤不匹配的键
        model_state = model.state_dict()
        filtered_state_dict = {
            k: v for k, v in old_state.items()
            if k in model_state and v.shape == model_state[k].shape
        }

        model.load_state_dict(filtered_state_dict, strict=False)
        return model


class ModelClass(nn.Module):
    def __init__(self, model, loaders, device='cpu', callbacks=None, loss_fn=None, optimizer=None, sched=None,
                 metrics=None, loggers=None, AMP=True, freeze=None, info_log=None, grad_clip=None):
        super().__init__()
        self.model = model
        self.loaders = loaders
        if device == 'gpu':
            self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        elif device == 'cpu':
            self.device = 'cpu'
        else:
            self.device = device
        self.callbacks = callbacks
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.sched = sched
        self.metrics = metrics
        self.loggers = loggers
        self.AMP = AMP
        self.freeze = freeze
        self.my_logger = info_log
        self.grad_clip = grad_clip
        self.scaler = GradScaler(enabled=AMP)
        if self.device != 'cpu':
            self.model.to(self.device)
            self.loss_fn.to(self.device)

    def train_one_epoch(self, epoch_index, tot_epochs):
        self.model.train()
        self.loss_fn.reset()

        # [Stage 2 配置]
        # 1. 关闭 A1 (避免干扰)
        lambda_cls = 0.0
        cls_criterion = nn.CrossEntropyLoss().to(self.device)

        description = f"Epoch {epoch_index}/{tot_epochs}"
        pbar_loader = tqdm(self.loaders[0], total=len(self.loaders[0]), desc=description, bar_format=TQDM_BAR_FORMAT)

        for batch, data in enumerate(pbar_loader):
            inputs, seg_labs, cls_labs = data
            inputs = inputs.to(self.device)
            seg_labs = seg_labs.to(self.device)
            cls_labs = cls_labs.to(self.device).long()

            # 2. 开启 A2 (温和版几何 Loss)
            centerline = inputs[:, 1:2, ...]
            # kernel=3, padding=1, weight=3x (1+2)
            centerline_dilated = F.max_pool3d(centerline, kernel_size=3, stride=1, padding=1).squeeze(1)
            spatial_weights = 1.0 + 2.0 * centerline_dilated

            self.optimizer.zero_grad()

            with autocast(enabled=self.AMP):
                output = self.model(inputs)
                loss_cls = 0.0
                if isinstance(output, tuple):
                    seg_logits, cls_logits = output
                    if lambda_cls > 0: loss_cls = cls_criterion(cls_logits, cls_labs)
                else:
                    seg_logits = output

                # 计算 A2 Loss
                loss_seg = self.loss_fn(seg_logits, seg_labs, spatial_weights=spatial_weights)
                loss = loss_seg + lambda_cls * loss_cls

                self.scaler.scale(loss).backward()
                if self.grad_clip:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()

            self.metrics.on_train_batch_end(seg_logits.float(), seg_labs, batch)
            self.callbacks.on_train_batch_end(seg_logits.float(), seg_labs, batch)
            pbar_loader.set_postfix(self._get_postfix_dict(loss.item()))
        self.metrics.on_train_end(num_batches=len(self.loaders[0]))

    def val_loop(self, epoch_index):
        self.model.eval()
        self.loss_fn.reset()
        self.metrics.on_val_start()
        lambda_cls = 0.0  # 验证时保持一致
        cls_criterion = nn.CrossEntropyLoss().to(self.device)
        pbar_loader = tqdm(self.loaders[1], total=len(self.loaders[1]), desc=f"Validation", bar_format=TQDM_BAR_FORMAT)

        with torch.no_grad():
            for batch, data in enumerate(pbar_loader):
                inputs, seg_labs, cls_labs = data
                inputs = inputs.to(self.device)
                seg_labs = seg_labs.to(self.device)
                cls_labs = cls_labs.to(self.device).long()

                with autocast(enabled=self.AMP):
                    output = self.model(inputs)
                    loss_cls = 0.0
                    if isinstance(output, tuple):
                        seg_logits, cls_logits = output
                        if lambda_cls > 0: loss_cls = cls_criterion(cls_logits, cls_labs)
                    else:
                        seg_logits = output

                    # 验证时用普通 Loss 即可
                    loss_seg = self.loss_fn(seg_logits, seg_labs)
                    loss = loss_seg + lambda_cls * loss_cls

                self.metrics.on_val_batch_end(seg_logits.float(), seg_labs, batch)
                self.callbacks.on_val_batch_end(seg_logits.float(), seg_labs, batch)
                pbar_loader.set_postfix(self._get_postfix_dict(loss.item(), mode='val'))

        self.metrics.on_val_end(num_batches=len(self.loaders[1]), epoch=epoch_index)
        self.callbacks.on_val_end(self.metrics.dict, epoch=epoch_index)

    # ... (train_loop, check_freeze, _get_postfix_dict 等函数保持原样) ...
    def train_loop(self, num_epochs):
        for epoch in range(num_epochs):
            torch.cuda.empty_cache()
            self.metrics.on_epoch_start()
            self.loggers.on_epoch_start(epoch=epoch, max_epoch=num_epochs)
            self.check_freeze()
            self.train_one_epoch(epoch, num_epochs)
            self.val_loop(epoch)
            self.loggers.on_epoch_end(epoch)
            if self.sched: self.sched.step()
            self.metrics.on_epoch_end()
            try:
                self.callbacks.on_epoch_end(epoch)
            except StopIteration:
                self.my_logger.info(f"early stopping at epoch {epoch}")
                break
        self.loggers.on_end()
        self.callbacks.on_end()

    def check_freeze(self):
        if self.freeze:
            for name, param in self.model.named_parameters():
                if any(layer_name in name for layer_name in self.freeze):
                    param.requires_grad = False
                else:
                    param.requires_grad = True
        else:
            self.model.train(True)

    def _get_postfix_dict(self, loss_val, mode='train'):
        pf = {'loss': f"{loss_val:.4f}"}
        if self.metrics:
            try:
                if mode == 'train':
                    pf['A'] = f"{self.metrics.A.t_value_mean:.2f}"
                    pf['Dice'] = f"{self.metrics.Dice.t_value_mean:.2f}"
                else:
                    pf['A'] = f"{self.metrics.A.v_value_mean:.2f}"
                    pf['Dice'] = f"{self.metrics.Dice.v_value_mean:.2f}"
            except Exception:
                pass
        return pf


