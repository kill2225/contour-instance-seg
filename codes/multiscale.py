"""multiscale.py — 多尺度推論合併（12/19）

物理意義：
    同一個模型看「原尺寸」和「放大 2 倍」的圖各一次。
    小物件（例如桌上的杯子）在原尺寸只有十幾格寬，模型常常沒看到；放大後變成二三十格寬，就看得到了。
    大物件（例如整張桌子）放大後超出模型一眼能看的範圍，反而被切碎。
    12/18 的診斷實驗已經量到這件事：放大 2 倍時小物件找到 13% → 19%，大物件 54% → 44%。
    所以兩次結果各取所長：大物件用原尺寸的結果，小物件從放大的結果補進來。

合併規則（全部在 512 的標註大小上做）：
    1. 先放原尺寸的所有物件（lab1）。
    2. 放大版（lab2，已縮回 512）裡面積小於 ms_area 的物件，由大到小一個一個看：
       - 和原尺寸某個物件 IoU > 0.5：原尺寸已經找到它了，跳過（不重複算）。
       - 否則：carve=False 時，只把它落在背景的部分補上（不動原尺寸的物件），
               而且落在背景的部分要至少佔一半，不然當成「大物件被放大版切下來的碎片」不要；
               carve=True 時，直接畫在最上面（像標註那樣：小物件蓋在大物件上），
               這會從原尺寸的大物件挖出一塊，用來救「杯子被併進桌子」那種錯誤。
               但只有「比它所在的物件小很多」（不到 1/4）才挖；
               半張桌子這種和所在物件差不多大的，是放大版把大物件切碎的碎片，照 carve=False 的規則處理。
    3. 太小（< min_area）的物件丟掉，重新編號。

放大版的「種子最小面積」要另外設（ms_seed，用 512 的像素數表示）：
原尺寸調到的 min_seed=256 等於「內部不到 16×16 就丟掉」，小物件會全被丟光，那就白放大了。

這裡完全不會用到標註。
"""
import numpy as np


def merge_scales(lab1, lab2, ms_area=1024, carve=False, min_area=64):
    """lab1：原尺寸的物件編號圖；lab2：放大版縮回同大小的物件編號圖。回傳合併後的編號圖。"""
    out = lab1.astype(np.int32).copy()
    n2 = int(lab2.max())
    if n2 == 0:
        return out
    area2 = np.bincount(lab2.ravel(), minlength=n2 + 1)
    area1 = np.bincount(out.ravel(), minlength=int(out.max()) + 1)
    nxt = int(out.max()) + 1
    for j in sorted(range(1, n2 + 1), key=lambda k: -area2[k]):
        a = int(area2[j])
        if a == 0 or a >= ms_area:
            continue
        m = lab2 == j
        under = out[m]
        hit = np.bincount(under, minlength=len(area1))
        hit[0] = 0
        host = 0
        if hit.any():
            k = int(hit.argmax())
            inter = int(hit[k])
            if inter / (a + int(area1[k]) - inter) > 0.5:  # 原尺寸已經找到
                continue
            host = int(area1[k])
        if carve and (host == 0 or a < 0.25 * host):
            if host:
                area1[k] -= int(((out == k) & m).sum())  # 被挖走的部分不再算在大物件裡（12/19 neon）
            out[m] = nxt
        else:
            free = m & (out == 0)
            if free.sum() < 0.5 * a:  # 大半落在原尺寸的物件上：當成碎片
                continue
            out[free] = nxt
        nxt += 1
        if nxt >= len(area1):
            area1 = np.concatenate([area1, np.zeros(nxt + 1 - len(area1), area1.dtype)])

    areas = np.bincount(out.ravel(), minlength=nxt)
    keep = areas >= min_area
    keep[0] = False
    remap = np.zeros(len(areas), np.int32)
    remap[keep] = np.arange(1, int(keep.sum()) + 1)
    return remap[out]


def _verify():
    """小例子：一張大桌子（原尺寸找到）、桌上一個杯子（原尺寸沒找到、放大版找到）。"""
    lab1 = np.zeros((40, 40), np.int32)
    lab1[5:35, 5:35] = 1                       # 桌子，原尺寸把杯子併進去了
    lab2 = np.zeros((40, 40), np.int32)
    lab2[5:35, 5:20] = 1                       # 放大版把桌子切成兩半（碎片）
    lab2[5:35, 20:35] = 2
    lab2[15:23, 15:23] = 3                     # 杯子 8×8 = 64 格
    lab2[0:5, 0:20] = 4                        # 原尺寸沒看到的小東西（在背景上），100 格
    a = merge_scales(lab1, lab2, ms_area=1024, carve=False)
    b = merge_scales(lab1, lab2, ms_area=1024, carve=True)
    print("carve=False：物件數", a.max(), "（桌子＋背景上的小東西；杯子在桌子上，不挖）")
    print("carve=True ：物件數", b.max(), "（桌子＋杯子＋小東西；桌子被挖掉 64 格）")
    assert a.max() == 2 and (a == 1).sum() == 900
    # 放大版的半張桌子（約 400 格）也小於 ms_area，但它是桌子的一半、不是「小很多」，所以不會被挖出來
    assert b.max() == 3 and (b == 1).sum() == 900 - 64, (b.max(), (b == 1).sum())
    print("通過")


if __name__ == "__main__":
    _verify()
