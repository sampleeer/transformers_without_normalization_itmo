"""Собственная реализация уравнения (2) статьи Zhu et al., CVPR 2025.

Авторский файл хранится отдельно в third_party/DyT/dynamic_tanh.py.
Здесь используются собственные имена параметров и проверка размерности.
"""
import torch
from torch import nn


class DyT(nn.Module):
    """y_c = scale_c * tanh(alpha * x_c) + shift_c.

    alpha — один обучаемый скаляр на слой; scale и shift — векторы каналов.
    channels_last=True: [..., C], False: [B, C, ...].
    Статистики активаций и состояние running_mean/running_var не вычисляются.
    """

    def __init__(self, channels: int, alpha_init: float = 0.5,
                 channels_last: bool = True):
        super().__init__()
        if channels <= 0:
            raise ValueError("channels must be positive")
        self.channels = channels
        self.channels_last = channels_last
        self.alpha = nn.Parameter(torch.tensor([float(alpha_init)]))
        self.scale = nn.Parameter(torch.ones(channels))
        self.shift = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        channel_axis = -1 if self.channels_last else 1
        if x.ndim < 2 or x.shape[channel_axis] != self.channels:
            raise ValueError(f"Expected {self.channels} channels, got {tuple(x.shape)}")
        shape = [1] * x.ndim
        shape[channel_axis] = self.channels
        bounded = torch.tanh(x * self.alpha)
        return bounded * self.scale.view(shape) + self.shift.view(shape)


def replace_layer_norm(module: nn.Module, alpha_init: float = 0.5) -> nn.Module:
    """Заменить все LayerNorm по последней размерности в данном TinyViT.

    Функция предназначена для обучения новой модели, а не для сохранения
    предсказаний уже обученной сети после её преобразования.
    """
    if isinstance(module, nn.LayerNorm):
        if len(module.normalized_shape) != 1:
            raise ValueError("Only one-dimensional normalized_shape is supported")
        return DyT(module.normalized_shape[0], alpha_init)
    for name, child in list(module.named_children()):
        setattr(module, name, replace_layer_norm(child, alpha_init))
    return module
