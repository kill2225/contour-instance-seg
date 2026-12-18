"""metrics.py — 評估指標

四類指標，全部是「一個一個物件」的層級，不是只看前景像素：

1. 分割品質
   - 配對：預測物件和標註物件的 IoU > 0.5 就算找到（IoU > 0.5 時配對一定是一對一）。
   - P（預測的有幾成是對的）、R（標註的有幾成被找到）、F1。
   - SQ：配對成功的那些，平均 IoU。
   - PQ = 配對成功的 IoU 總和 ÷（找到 + 0.5×多報 + 0.5×漏掉）。一個數字同時看找得到和畫得準。
   - fgIoU：不分物件、只看前景像素的 IoU（region 類方法的傳統指標，拿來對照）。
2. 邊界品質：邊界 F1。預測的邊界像素，2 像素內有標註邊界就算對，反過來也算一次。
3. 計數：每張圖「預測個數 − 標註個數」。
   - count_mae：平均差幾個；count_acc：完全答對的比例；count_bias：平均多算（正）或少算（負）。
   - 另外把圖分成「有相黏物件」和「沒有相黏物件」兩組分開看。
4. 依物件大小看 R：小（< 32²）、中、大（> 96²），單位是 512×512 圖上的像素。
5. 和 Part I 對照的平均 IoU（12/18 加）：
   - mIoU_largest：每張圖只看最大的那個標註物件，找和它 IoU 最高的預測物件，沒有就算 0，再對所有圖平均。
     Part I 每張圖只取最大物件、算遮罩 IoU 再平均，這個最接近 Part I 簡報的「平均 IoU」。
   - mIoU_obj：同樣做法，但每個標註物件都算（小物件也算），再對所有物件平均。
"""
import cv2
import numpy as np

from boundary import IGNORE, boundary_map


def iou_matrix(gt, pred):
    """gt、pred 是編號圖（0 是背景，編號連續）。回傳 [標註數, 預測數] 的 IoU 表。"""
    g, p = int(gt.max()), int(pred.max())
    pair = gt.astype(np.int64).ravel() * (p + 1) + pred.astype(np.int64).ravel()
    inter = np.bincount(pair, minlength=(g + 1) * (p + 1)).reshape(g + 1, p + 1)
    area_g, area_p = inter.sum(1), inter.sum(0)
    union = area_g[:, None] + area_p[None, :] - inter
    return inter[1:, 1:] / np.maximum(union[1:, 1:], 1), area_g[1:], area_p[1:]


def has_touching(gt):
    """這張圖有沒有兩個不同物件貼在一起（上下或左右相鄰）。"""
    a, b = gt[:, :-1], gt[:, 1:]
    c, d = gt[:-1, :], gt[1:, :]
    return bool(((a > 0) & (b > 0) & (a != b)).any() or ((c > 0) & (d > 0) & (c != d)).any())


def _boundary_hits(a, b, tol):
    """a 的邊界像素裡，有幾格在 b 的邊界 tol 像素內。"""
    if a.sum() == 0:
        return 0
    if b.sum() == 0:
        return 0
    dist = cv2.distanceTransform((1 - b).astype(np.uint8), cv2.DIST_L2, 3)
    return int((dist[a > 0] <= tol).sum())


class Evaluator:
    def __init__(self, tol=2, thresholds=(0.5, 0.75)):
        self.tol, self.thr = tol, thresholds
        self.tp = {t: 0 for t in thresholds}
        self.iou_sum = {t: 0.0 for t in thresholds}
        self.n_gt = self.n_pred = 0
        self.fg_inter = self.fg_union = 0
        self.b_hit_p = self.b_n_p = self.b_hit_g = self.b_n_g = 0
        self.count_err, self.touch = [], []
        self.size_gt = np.zeros(3, np.int64)
        self.size_tp = np.zeros(3, np.int64)
        self.obj_iou_sum = 0.0
        self.largest_iou = []

    def update(self, gt_raw, pred_raw):
        """gt_raw：標註的編號圖（含 IGNORE）；pred_raw：預測的編號圖。"""
        valid = gt_raw != IGNORE
        gt = np.where(valid, gt_raw, 0).astype(np.int32)
        # 不計分區域的處理（12/18 照 astra 的審查意見修正，做法同 COCO）：
        # 1. 預測只看有效區域內的像素，用它和標註配對。
        # 2. 沒配對到的預測，如果一半以上落在不計分區域，就不算誤報、也不算進預測個數。
        #    （修正前是「一半以上在不計分區域」就先整個丟掉，連配對成功的也丟。）
        pred = np.where(valid, pred_raw, 0).astype(np.int32)
        if pred_raw.max() > 0:
            full = np.bincount(pred_raw.ravel(), minlength=pred_raw.max() + 1)
            left = np.bincount(pred.ravel(), minlength=pred_raw.max() + 1)
            keep = left > 0
            keep[0] = False
            remap = np.zeros(len(full), np.int32)
            remap[keep] = np.arange(1, int(keep.sum()) + 1)
            pred = remap[pred]
            mostly_ignored = (left * 2 <= full)[keep]       # 依新編號排列
        else:
            mostly_ignored = np.zeros(0, bool)

        g = int(gt.max())
        iou = None
        if g > 0 and pred.max() > 0:
            iou, _, _ = iou_matrix(gt, pred)
            matched = iou.max(0) > 0.5
            drop = mostly_ignored & ~matched
            if drop.any():  # 拿掉「沒配對到、又大多在不計分區域」的預測
                remap = np.zeros(len(drop) + 1, np.int32)
                remap[1:][~drop] = np.arange(1, int((~drop).sum()) + 1)
                pred = remap[pred]
                iou = iou[:, ~drop]
        elif pred.max() > 0:
            remap = np.zeros(len(mostly_ignored) + 1, np.int32)
            remap[1:][~mostly_ignored] = np.arange(1, int((~mostly_ignored).sum()) + 1)
            pred = remap[pred]

        p = int(pred.max())
        self.n_gt += g
        self.n_pred += p
        self.count_err.append(p - g)
        self.touch.append(has_touching(gt))

        if g > 0:
            area_g = np.bincount(gt.ravel(), minlength=g + 1)[1:]
            size_bin = np.digitize(area_g, [32 * 32, 96 * 96])
            self.size_gt += np.bincount(size_bin, minlength=3)
        if g > 0 and p > 0:
            best = iou.max(1)
            for t in self.thr:
                hit = best > t
                self.tp[t] += int(hit.sum())
                self.iou_sum[t] += float(best[hit].sum())
            self.size_tp += np.bincount(size_bin[best > 0.5], minlength=3)
        if g > 0:  # 和 Part I 對照的平均 IoU：沒有預測就算 0
            best_any = iou.max(1) if p > 0 else np.zeros(g)
            self.obj_iou_sum += float(best_any.sum())
            self.largest_iou.append(float(best_any[int(np.argmax(area_g))]))

        fg_g, fg_p = gt > 0, pred > 0
        self.fg_inter += int((fg_g & fg_p).sum())
        self.fg_union += int((fg_g | fg_p).sum())

        # 邊界 F1：離不計分區域太近的邊界不算
        near_ignore = cv2.dilate((~valid).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        bg_ = boundary_map(gt, 4) & ~near_ignore
        bp_ = boundary_map(pred, 4) & ~near_ignore
        self.b_n_p += int(bp_.sum())
        self.b_n_g += int(bg_.sum())
        self.b_hit_p += _boundary_hits(bp_, bg_, self.tol)
        self.b_hit_g += _boundary_hits(bg_, bp_, self.tol)

    def summary(self):
        r = {"images": len(self.count_err), "n_gt": self.n_gt, "n_pred": self.n_pred}
        for t in self.thr:
            tp = self.tp[t]
            fp, fn = self.n_pred - tp, self.n_gt - tp
            tag = f"@{t}"
            r["P" + tag] = tp / max(self.n_pred, 1)
            r["R" + tag] = tp / max(self.n_gt, 1)
            r["F1" + tag] = 2 * tp / max(2 * tp + fp + fn, 1)
            if t == 0.5:
                r["SQ"] = self.iou_sum[t] / max(tp, 1)
                r["PQ"] = self.iou_sum[t] / max(tp + 0.5 * fp + 0.5 * fn, 1e-9)
        r["fgIoU"] = self.fg_inter / max(self.fg_union, 1)
        r["mIoU_obj"] = self.obj_iou_sum / max(self.n_gt, 1)
        r["mIoU_largest"] = float(np.mean(self.largest_iou)) if self.largest_iou else 0.0
        bp = self.b_hit_p / max(self.b_n_p, 1)
        br = self.b_hit_g / max(self.b_n_g, 1)
        r["bP"], r["bR"], r["bF1"] = bp, br, 2 * bp * br / max(bp + br, 1e-9)
        err = np.array(self.count_err)
        touch = np.array(self.touch, bool)
        r["count_mae"] = float(np.abs(err).mean())
        r["count_acc"] = float((err == 0).mean())
        r["count_bias"] = float(err.mean())
        for name, sel in (("touch", touch), ("apart", ~touch)):
            r[f"images_{name}"] = int(sel.sum())
            r[f"count_mae_{name}"] = float(np.abs(err[sel]).mean()) if sel.any() else float("nan")
            r[f"count_bias_{name}"] = float(err[sel].mean()) if sel.any() else float("nan")
        for i, name in enumerate(("small", "medium", "large")):
            r[f"R@0.5_{name}"] = float(self.size_tp[i] / self.size_gt[i]) if self.size_gt[i] else float("nan")
            r[f"n_gt_{name}"] = int(self.size_gt[i])
        return r
