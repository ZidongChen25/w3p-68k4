from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
N_CLS = 13
N_FKP = 12
N_POSE = 6
TIP_SCALE = 16.0
STRIDE = 4
IN_H, IN_W = (384, 640)
OUT_H, OUT_W = (90, 160)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
HM_CH = N_CLS + 1 + N_FKP

def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

class PerceptionNet(nn.Module):

    def __init__(self, width: int=128, depth: int=34) -> None:
        super().__init__()
        from .backbones import ResidualBlock
        depths = {18: (2, 2, 2, 2), 34: (3, 4, 6, 3)}[depth]
        self.stem = nn.Sequential(nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(3, stride=2, padding=1))
        chans = (64, 128, 256, 512)
        cin = 64
        for stage, (cout, count) in enumerate(zip(chans, depths), 1):
            blocks = [ResidualBlock(cin, cout, 1 if stage == 1 else 2)]
            blocks.extend((ResidualBlock(cout, cout, 1) for _ in range(count - 1)))
            self.add_module(f'l{stage}', nn.Sequential(*blocks))
            cin = cout
        self.lat = nn.ModuleList([nn.Conv2d(c, width, 1) for c in chans])
        self.smooth = nn.ModuleList([_block(width, width) for _ in chans])
        self.fuse = nn.Sequential(_block(width, width), _block(width, width))

        def head(cout: int, bias: float=0.0) -> nn.Sequential:
            h = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(width, cout, 1))
            nn.init.constant_(h[-1].bias, bias)
            return h
        self.hm = head(HM_CH, -2.19)
        self.off = head(2)
        self.tip = head(2)
        self.pose = head(N_POSE)
        self.ang = head(2)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        c1 = self.l1(self.stem(x))
        c2 = self.l2(c1)
        c3 = self.l3(c2)
        c4 = self.l4(c3)
        feats = [c1, c2, c3, c4]
        p = self.lat[3](c4)
        p = self.smooth[3](p)
        for i in (2, 1, 0):
            p = F.interpolate(p, size=feats[i].shape[-2:], mode='bilinear', align_corners=False) + self.lat[i](feats[i])
            p = self.smooth[i](p)
        p = self.fuse(p)
        p = p[..., :OUT_H, :]
        return {'hm': self.hm(p), 'off': self.off(p), 'tip': self.tip(p), 'pose': self.pose(p), 'ang': self.ang(p)}

def preprocess(rgb_uint8: torch.Tensor) -> torch.Tensor:
    x = rgb_uint8.permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    x = (x - mean) / std
    return F.pad(x, (0, 0, 0, IN_H - x.shape[2]))
