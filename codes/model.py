"""model.py — 模型架構

一句話：把圖縮小抽特徵（ResNet），再一步步放大回原圖大小（U-Net 式），
每個像素輸出分數。

兩種模式共用同一個骨幹，只差輸出幾張圖：
- contour：輸出 2 張。第 0 張是前景圖（這格是不是物件），第 1 張是邊界圖（這格是不是邊界）。
- region ：輸出 1 張前景圖。這是對照組。

輸出的是還沒過 sigmoid 的分數（logits），大小和輸入一樣。

驗證模型（輸出形狀、數值範圍、梯度有沒有傳到每一層）：
    python model.py
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

BACKBONES = {
    # 名稱: (建構函式, 預訓練權重, 五層特徵的通道數)
    "resnet18": (torchvision.models.resnet18, "IMAGENET1K_V1", (64, 64, 128, 256, 512)),
    "resnet34": (torchvision.models.resnet34, "IMAGENET1K_V1", (64, 64, 128, 256, 512)),
    "resnet50": (torchvision.models.resnet50, "IMAGENET1K_V2", (64, 256, 512, 1024, 2048)),
}


class Up(nn.Module):
    """放大 2 倍，接上同樣大小的淺層特徵，再做兩次 3x3 卷積。"""

    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if skip is not None:
            x = torch.cat([x, skip], 1)
        return self.conv(x)


class BoundaryNet(nn.Module):
    def __init__(self, mode="contour", backbone="resnet34", pretrained=True):
        super().__init__()
        assert mode in ("contour", "region")
        self.mode = mode
        ctor, weights, ch = BACKBONES[backbone]
        net = ctor(weights=weights if pretrained else None)
        # 編碼器：每往下一層，長寬各縮一半
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)   # 1/2
        self.layer1 = nn.Sequential(net.maxpool, net.layer1)       # 1/4
        self.layer2, self.layer3, self.layer4 = net.layer2, net.layer3, net.layer4  # 1/8, 1/16, 1/32
        # 解碼器：每往上一層，長寬各放大一倍
        self.up4 = Up(ch[4], ch[3], 256)   # 1/16
        self.up3 = Up(256, ch[2], 128)     # 1/8
        self.up2 = Up(128, ch[1], 64)      # 1/4
        self.up1 = Up(64, ch[0], 64)       # 1/2
        self.up0 = Up(64, 0, 32)           # 1/1
        out_ch = 2 if mode == "contour" else 1
        self.head = nn.Conv2d(32, out_ch, 1)
        # 邊界很少，讓邊界那張圖一開始就猜「大多不是邊界」（約 5%），訓練比較穩
        if mode == "contour":
            nn.init.constant_(self.head.bias[1], -math.log((1 - 0.05) / 0.05))

    def forward(self, x):
        f1 = self.stem(x)
        f2 = self.layer1(f1)
        f3 = self.layer2(f2)
        f4 = self.layer3(f3)
        f5 = self.layer4(f4)
        y = self.up4(f5, f4)
        y = self.up3(y, f3)
        y = self.up2(y, f2)
        y = self.up1(y, f1)
        y = self.up0(y)
        return self.head(y)


def build_model(mode="contour", backbone="resnet34", pretrained=True):
    return BoundaryNet(mode, backbone, pretrained)


def _verify():
    """驗證 forward 是對的。"""
    torch.manual_seed(0)
    x = torch.randn(2, 3, 512, 512)
    for mode, c in (("contour", 2), ("region", 1)):
        m = build_model(mode, "resnet18", pretrained=False)
        y = m(x)
        n_param = sum(p.numel() for p in m.parameters()) / 1e6
        print(f"[{mode}] 輸入 {tuple(x.shape)} → 輸出 {tuple(y.shape)}，參數 {n_param:.1f} M")
        assert y.shape == (2, c, 512, 512), "輸出大小要和輸入一樣"
        assert torch.isfinite(y).all(), "輸出不能有 nan／inf"
        p = torch.sigmoid(y)
        print(f"   sigmoid 後範圍 {p.min().item():.3f} ~ {p.max().item():.3f}，"
              f"各張平均 {[round(v, 3) for v in p.mean((0, 2, 3)).tolist()]}")
        y.mean().backward()
        no_grad = [n for n, p_ in m.named_parameters() if p_.grad is None or p_.grad.abs().sum() == 0]
        print(f"   沒收到梯度的參數：{len(no_grad)} 個")
        assert not no_grad, no_grad[:5]
    # 輸入大小不是 32 的倍數時也要能跑嗎？這裡明確要求是 32 的倍數
    print("通過（輸入的長寬要是 32 的倍數）")


if __name__ == "__main__":
    _verify()
