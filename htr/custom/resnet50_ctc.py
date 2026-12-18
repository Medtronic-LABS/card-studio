"""A ResNet-50 reader for one card cell (an experiment: is a large ImageNet-style backbone worth its cost on a phone?).

torchvision's ResNet-50 bottleneck stages, adapted to a 1 x 48 x 192 cell: one grey input channel, no max-pool, and the later stages
stride only in height so the width keeps enough time steps for CTC (192 / 4 = 48 steps, enough for "120/80" or "10/8/25"). Height
collapses with a fixed MaxPool2d((3, 1)), as htr.nn.layers.collapse does, so the legacy ONNX exporter can trace it. About 23.5M
parameters in the backbone; a linear CTC head over 2048 features. Follows the HTRArchitecture contract:
forward(images, input_lengths=None) -> (logits [T, B, V], output_lengths).
"""
import torch.nn as nn
from torchvision.models.resnet import Bottleneck


def _stage(inplanes, planes, blocks, stride):
    down = None
    if stride != (1, 1) or inplanes != planes * Bottleneck.expansion:
        down = nn.Sequential(nn.Conv2d(inplanes, planes * Bottleneck.expansion, 1, stride, bias=False), nn.BatchNorm2d(planes * Bottleneck.expansion))
    layers = [Bottleneck(inplanes, planes, stride, down)]
    layers += [Bottleneck(planes * Bottleneck.expansion, planes) for _ in range(1, blocks)]
    return nn.Sequential(*layers)


class _ResNet50CTC(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.width_stride = 4
        self.stem = nn.Sequential(nn.Conv2d(1, 64, 3, 2, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))   # 48x192 -> 24x96
        self.layer1 = _stage(64, 64, 3, (1, 1))          # 24 x 96
        self.layer2 = _stage(256, 128, 4, (2, 2))        # 12 x 48
        self.layer3 = _stage(512, 256, 6, (2, 1))        # 6 x 48
        self.layer4 = _stage(1024, 512, 3, (2, 1))       # 3 x 48
        self.collapse = nn.MaxPool2d((3, 1))             # 1 x 48
        self.drop = nn.Dropout(0.2)
        self.fc = nn.Linear(2048, n_classes)

    def forward(self, images, input_lengths=None):
        f = self.collapse(self.layer4(self.layer3(self.layer2(self.layer1(self.stem(images))))))
        f = f.squeeze(2).permute(0, 2, 1)                 # [B, T, C]
        logits = self.fc(self.drop(f)).permute(1, 0, 2)   # [T, B, V]
        if input_lengths is None: return logits, None
        return logits, (input_lengths // self.width_stride).clamp(max=logits.shape[0])


def build(n_classes):
    return _ResNet50CTC(n_classes)
