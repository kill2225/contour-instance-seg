"""postprocess.py — 把模型輸出的圖變成「一個一個物件」和輪廓

contour 模式（我們的方法）：
  1. 內部 = 是前景、而且不是邊界 的像素。
  2. 對內部做連通元件標號：連在一起的算同一塊，一塊就是一個物件（種子）。
  3. 每一塊同時往外長，一次長 1 格，只能長進前景裡，直到沒地方可長。
     這一步把剛才被挖掉的邊界還給各自的物件。
  4. 還有前景沒被任何一塊長到（整個物件都被當成邊界的小東西），自己算一個物件。
  5. 沿著每個物件的外圍走一圈，得到封閉輪廓。

region 模式（對照組）：直接對前景做連通元件。相黏的物件會被算成同一個。

這裡完全不會用到標註。
"""
import cv2
import numpy as np
from scipy import ndimage

_CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


def _components(mask, conn, min_size):
    """連通元件標號，丟掉小於 min_size 的，回傳 (編號圖 uint16, 數量)。"""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=conn)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_size
    keep[0] = False
    remap = np.zeros(n, np.uint16)
    remap[keep] = np.arange(1, int(keep.sum()) + 1)
    return remap[lab], int(keep.sum())


def instances_from_region(p_fg, t_fg=0.5, conn=8, min_area=64):
    lab, _ = _components(p_fg > t_fg, conn, min_area)
    return lab.astype(np.int32)


def instances_from_contour(p_fg, p_bd, t_fg=0.5, t_bd=0.5, conn=4,
                           min_seed=8, min_area=64, max_grow=64):
    fg = p_fg > t_fg
    interior = fg & (p_bd < t_bd)
    lab, k = _components(interior, conn, min_seed)       # 步驟 1、2

    for _ in range(max_grow):                            # 步驟 3
        grown = cv2.dilate(lab, _CROSS)
        new = (lab == 0) & fg & (grown > 0)
        if not new.any():
            break
        lab[new] = grown[new]

    rest = fg & (lab == 0)                               # 步驟 4
    if rest.any():
        extra, n_extra = _components(rest, 8, min_area)
        lab[extra > 0] = extra[extra > 0] + k
        k += n_extra

    # 太小的不算物件（和標註用同一個門檻）
    areas = np.bincount(lab.ravel(), minlength=k + 1)
    keep = areas >= min_area
    keep[0] = False
    remap = np.zeros(k + 1, np.int32)
    remap[keep] = np.arange(1, int(keep.sum()) + 1)
    return remap[lab]


def to_instances(prob, mode, **pp):
    """prob：模型輸出過 sigmoid 後的 numpy 陣列 [C,H,W]。回傳物件編號圖 [H,W]。"""
    if mode == "contour":
        keys = ("t_fg", "t_bd", "conn", "min_seed", "min_area", "max_grow")
        return instances_from_contour(prob[0], prob[1], **{k: pp[k] for k in keys if k in pp})
    keys = ("t_fg", "min_area")
    kw = {k: pp[k] for k in keys if k in pp}
    return instances_from_region(prob[0], conn=pp.get("region_conn", 8), **kw)


def extract_contours(lab):
    """每個物件回傳一串輪廓（通常只有一條）。每條是 [點數,2] 的 (x,y) 座標。"""
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is None:
            continue
        piece = (lab[sl] == i).astype(np.uint8)
        cs, _ = cv2.findContours(piece, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE,
                                 offset=(sl[1].start, sl[0].start))
        out.append([c.reshape(-1, 2) for c in cs])
    return out
