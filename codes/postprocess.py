"""postprocess.py — 把模型輸出的圖變成「一個一個物件」和輪廓

contour 模式（我們的方法）：
  1. 內部 = 是前景、而且不是邊界 的像素。
  2. 對內部做連通元件標號：連在一起的算同一塊，一塊就是一個物件（種子）。
  3. 每一塊同時往外長，一次長 1 格，只能長進前景裡，一直長到沒地方可長為止。
     這一步把剛才被挖掉的邊界還給各自的物件。
     12/18 修正：原本最多只長 64 步（max_grow=64），邊界帶太寬時長不滿，
     剩下的前景會在步驟 4 被算成新物件，造成多算。neon 和 astra 第一輪審查都抓到這個 bug。
     現在 max_grow 預設 0 = 不設上限；想重現修正前的結果就設 max_grow=64。
     另有 grow="watershed"（沿著邊界機率低的地方淹水），結果較細緻但每張要多約 30 ms，預設不用。
     已知小缺點：兩塊同時長到同一格時，編號大的那塊拿走（只影響交界的 1 格）。
  4. 還有前景沒被任何一塊淹到（整個物件都被當成邊界的小東西），自己算一個物件。
  5. 沿著每個物件的外圍走一圈，得到封閉輪廓。

region 模式（對照組）：直接對前景做連通元件。相黏的物件會被算成同一個。
  region_split="distance"（12/18 依 neon 建議加的第二個對照組）：課本的傳統做法，
  先算每個前景像素離背景多遠（距離轉換），每個「離背景最遠的山頂」當一個種子，
  再用分水嶺把前景分給最近的山頂。不用訓練，只靠形狀把相黏物件切開。
  用來回答「邊界圖是不是比傳統分水嶺更會切」。

物件信心分數（12/19，neon 建議）：每個物件內部前景機率的平均。
  真的小物件（清楚的杯子）前景機率通常很高；背景紋理或大物件碎片誤切出來的小塊，前景機率常常只是剛過門檻。
  t_score > 0 時，平均前景機率低於 t_score 的物件丟掉。用「信心」而不是「面積」篩，小物件才不會被一刀切掉。
  t_score = 0（預設）等於不篩，和 12/19 以前的結果完全一樣。

這裡完全不會用到標註。
"""
import cv2
import numpy as np
from scipy import ndimage
from skimage.segmentation import watershed

_CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


def _keep(lab, k, min_area, p_fg=None, t_score=0.0):
    """丟掉面積 < min_area、或平均前景機率 < t_score 的物件，重新編號。"""
    areas = np.bincount(lab.ravel(), minlength=k + 1)
    keep = areas >= min_area
    if t_score > 0 and p_fg is not None:
        score = np.bincount(lab.ravel(), weights=p_fg.ravel(), minlength=k + 1) / np.maximum(areas, 1)
        keep &= score >= t_score
    keep[0] = False
    remap = np.zeros(len(areas), np.int32)
    remap[keep] = np.arange(1, int(keep.sum()) + 1)
    return remap[lab]


def _components(mask, conn, min_size):
    """連通元件標號，丟掉小於 min_size 的，回傳 (編號圖 uint16, 數量)。"""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=conn)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_size
    keep[0] = False
    remap = np.zeros(n, np.uint16)
    remap[keep] = np.arange(1, int(keep.sum()) + 1)
    return remap[lab], int(keep.sum())


def instances_from_region(p_fg, t_fg=0.5, conn=8, min_area=64, split="none", min_dist=10, t_score=0.0):
    fg = p_fg > t_fg
    if split == "distance":
        from skimage.feature import peak_local_max
        dist = cv2.distanceTransform(fg.astype(np.uint8), cv2.DIST_L2, 5)
        comp, _ = _components(fg, conn, 1)
        peaks = peak_local_max(dist, min_distance=min_dist, labels=comp.astype(np.int32), exclude_border=False)
        markers = np.zeros(fg.shape, np.int32)
        markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
        lab = watershed(-dist, markers, mask=fg, connectivity=1 if conn == 4 else 2)
        return _keep(lab, int(lab.max()), min_area, p_fg, t_score)
    lab, k = _components(fg, conn, min_area)
    return _keep(lab.astype(np.int32), k, min_area, p_fg, t_score)


def instances_from_contour(p_fg, p_bd, t_fg=0.5, t_bd=0.5, conn=4,
                           min_seed=8, min_area=64, max_grow=0, grow="dilate", t_score=0.0):
    fg = p_fg > t_fg
    interior = fg & (p_bd < t_bd)
    lab, k = _components(interior, conn, min_seed)       # 步驟 1、2

    if grow == "watershed":                              # 步驟 3
        if k > 0:
            lab = watershed(p_bd.astype(np.float32), markers=lab.astype(np.int32),
                            mask=fg, connectivity=1).astype(np.uint16)
    else:
        steps = max_grow if max_grow > 0 else lab.shape[0] + lab.shape[1]
        for _ in range(steps):
            grown = cv2.dilate(lab, _CROSS)
            new = (lab == 0) & fg & (grown > 0)
            if not new.any():
                break
            lab[new] = grown[new]

    rest = fg & (lab == 0)                               # 步驟 4
    if rest.any():
        extra, n_extra = _components(rest, conn, min_area)  # 和種子用同一種連通性（astra 建議）
        lab[extra > 0] = extra[extra > 0] + k
        k += n_extra

    # 太小的不算物件（和標註用同一個門檻）；t_score > 0 時再丟掉信心低的
    return _keep(lab.astype(np.int32), k, min_area, p_fg, t_score)


def to_instances(prob, mode, **pp):
    """prob：模型輸出過 sigmoid 後的 numpy 陣列 [C,H,W]。回傳物件編號圖 [H,W]。"""
    if mode == "contour":
        keys = ("t_fg", "t_bd", "conn", "min_seed", "min_area", "max_grow", "grow", "t_score")
        return instances_from_contour(prob[0], prob[1], **{k: pp[k] for k in keys if k in pp})
    keys = ("t_fg", "min_area", "min_dist", "t_score")
    kw = {k: pp[k] for k in keys if k in pp}
    return instances_from_region(prob[0], conn=pp.get("region_conn", 8),
                                 split=pp.get("region_split", "none"), **kw)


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
