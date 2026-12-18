"""loss.py — 損失函數

問題：邊界像素只佔整張圖的幾 %。如果每格都一樣重，模型全猜「不是邊界」損失就很低，
等於沒學（和 Part I 找中心的 BCE 是同一種問題）。

做法：BCE 裡把「答案是 1 的格子」的損失乘上一個權重。
- w_bd：邊界圖的正樣本權重（例如 10，代表漏掉一格邊界的代價是誤報一格的 10 倍）。
- w_fg：前景圖的正樣本權重。
兩個都是消融實驗要調的。

另外可以加 Dice 損失（dice > 0）：直接看「預測的邊界和答案重疊多少」，不受背景很多的影響。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _weighted_bce(logit, target, valid, pos_weight, pixw=None):
    w = torch.as_tensor(pos_weight, dtype=logit.dtype, device=logit.device)
    loss = F.binary_cross_entropy_with_logits(logit, target, pos_weight=w, reduction="none")
    if pixw is not None:  # 逐像素權重（小物件加權、相黏處加權）
        loss = loss * pixw
    return (loss * valid).sum() / valid.sum().clamp(min=1)


def _dice(logit, target, valid, eps=1.0):
    p = torch.sigmoid(logit) * valid
    t = target * valid
    inter = (p * t).sum((1, 2))
    return (1 - (2 * inter + eps) / (p.sum((1, 2)) + t.sum((1, 2)) + eps)).mean()


class SegLoss(nn.Module):
    """total = 前景損失 + lam_bd ×（邊界 BCE + dice × 邊界 Dice）

    logits [B,C,H,W]：contour 模式 C=2（前景、邊界），region 模式 C=1（前景）
    target [B,2,H,W]：前景圖、邊界圖
    valid  [B,H,W]  ：0 的地方不算損失
    pixw   [B,H,W]  ：逐像素權重（可省略；dataset.py 的 size_weight、contact_weight）
    """

    def __init__(self, mode="contour", w_fg=1.0, w_bd=10.0, dice=0.0, lam_bd=1.0):
        super().__init__()
        self.mode, self.w_fg, self.w_bd, self.dice, self.lam_bd = mode, w_fg, w_bd, dice, lam_bd

    def forward(self, logits, target, valid, pixw=None):
        logits = logits.float()
        parts = {"fg": _weighted_bce(logits[:, 0], target[:, 0], valid, self.w_fg, pixw)}
        total = parts["fg"]
        if self.mode == "contour":
            parts["bd"] = _weighted_bce(logits[:, 1], target[:, 1], valid, self.w_bd, pixw)
            total = total + self.lam_bd * parts["bd"]
            if self.dice > 0:
                parts["bd_dice"] = _dice(logits[:, 1], target[:, 1], valid)
                total = total + self.lam_bd * self.dice * parts["bd_dice"]
        return total, {k: v.item() for k, v in parts.items()}
